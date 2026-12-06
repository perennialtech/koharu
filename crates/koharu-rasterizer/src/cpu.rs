//! Headless CPU frame rasterizer backed by Vello CPU.
//!
//! Renders [`Frame`]s without initializing Vulkan/WGPU so server workers keep
//! GPU memory dedicated to ML inference.

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result as AnyResult};
use image::RgbaImage;
use vello::{
    Glyph as VelloGlyph, Scene,
    kurbo::{Affine, Join, Rect, Stroke},
    peniko::{Color, Extend, Fill, FontData, ImageAlphaType, ImageQuality, ImageSampler},
};
use vello_cpu::{
    Glyph, Image, ImageSource, PixelMetadata, Pixmap, RasterizerSettings, RenderContext,
    RenderMode, Resources, TargetInit, color::PremulRgba8,
};

use crate::{
    Error, FillRule, Frame, PreparedGlyph, PreparedGlyphRun, PreparedSceneCommand, Raster,
    RasterImage, RasterOptions, Result,
    frame::{PreparedVector, compile_path},
    native::finish_raster,
};

struct ReusableContext {
    ctx: RenderContext,
    resources: Resources,
}

/// CPU frame rasterizer using SIMD-accelerated multithreaded Vello CPU.
///
/// Reuses its internal `RenderContext` (and worker thread pool) plus glyph
/// cache across frames to avoid per-page thread-pool teardown.
#[derive(Clone, Default)]
pub struct CpuRasterizer {
    state: Arc<Mutex<Option<ReusableContext>>>,
}

impl std::fmt::Debug for CpuRasterizer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CpuRasterizer")
            .finish_non_exhaustive()
    }
}

impl CpuRasterizer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn rasterize(&self, frame: &Frame, options: RasterOptions) -> Result<Raster> {
        let (width, height) = frame.size();
        let (left, top) = frame.origin();
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let image = match rasterize_frame_inner(&mut guard, frame, width, height, options) {
            Ok(image) => image,
            Err(err) => {
                if let Some(entry) = guard.as_mut() {
                    entry.ctx.reset();
                }
                return Err(Error::backend(err));
            }
        };
        Ok(Raster { image, left, top })
    }
}

fn ensure_context(
    slot: &mut Option<ReusableContext>,
    target_w: u16,
    target_h: u16,
) -> (&mut RenderContext, &mut Resources) {
    let entry = slot.get_or_insert_with(|| ReusableContext {
        ctx: RenderContext::new(target_w, target_h),
        resources: Resources::new(),
    });
    if entry.ctx.width() != target_w || entry.ctx.height() != target_h {
        entry.ctx.reset_and_resize(target_w, target_h);
    } else {
        entry.ctx.reset();
    }
    (&mut entry.ctx, &mut entry.resources)
}

fn rasterize_frame_inner(
    slot: &mut Option<ReusableContext>,
    frame: &Frame,
    width: u32,
    height: u32,
    options: RasterOptions,
) -> AnyResult<RgbaImage> {
    let surface = options.surface(width, height)?;
    let target_w =
        u16::try_from(surface.raster_width).context("CPU render surface width exceeds u16::MAX")?;
    let target_h = u16::try_from(surface.raster_height)
        .context("CPU render surface height exceeds u16::MAX")?;

    let outer = Affine::scale(f64::from(surface.scale)) * frame.normalization();
    let mut target = Pixmap::new(target_w, target_h);
    let mut target_untouched = true;
    let mut prepared_ctx = false;
    let mut pending_draws = false;

    for layer in frame.layers() {
        let presentation = layer.presentation();
        if !presentation.visible || !presentation.opacity.is_finite() || presentation.opacity <= 0.0
        {
            continue;
        }
        let opacity = presentation.opacity.clamp(0.0, 1.0);
        let placement = outer * layer.placement();

        if let Some(image) = layer.raster_image() {
            let pixels = image.pixels().ok_or_else(|| {
                Error::invalid(format!(
                    "native raster source {} is not installed",
                    image.source()
                ))
            })?;
            if let Some((offset_x, offset_y)) = integer_translation(placement) {
                if pending_draws {
                    if let Some(entry) = slot.as_mut() {
                        flush_into(&mut entry.ctx, &mut target, &mut entry.resources);
                    }
                    pending_draws = false;
                }
                composite_aligned_raster(
                    &mut target,
                    &mut target_untouched,
                    image,
                    pixels,
                    offset_x,
                    offset_y,
                    opacity,
                );
            } else {
                let (render_ctx, _) = if !prepared_ctx {
                    prepared_ctx = true;
                    ensure_context(slot, target_w, target_h)
                } else {
                    let entry = slot.as_mut().expect("context initialized");
                    (&mut entry.ctx, &mut entry.resources)
                };
                draw_transformed_raster(render_ctx, image, pixels, placement, opacity)?;
                pending_draws = true;
                target_untouched = false;
            }
        } else if let Some(prepared) = layer.prepared_vector() {
            let (render_ctx, resources) = if !prepared_ctx {
                prepared_ctx = true;
                ensure_context(slot, target_w, target_h)
            } else {
                let entry = slot.as_mut().expect("context initialized");
                (&mut entry.ctx, &mut entry.resources)
            };
            draw_vector_layer(render_ctx, resources, prepared, placement, opacity);
            pending_draws = true;
            target_untouched = false;
        }
    }

    if pending_draws && let Some(entry) = slot.as_mut() {
        flush_into(&mut entry.ctx, &mut target, &mut entry.resources);
    }

    let pixels = target.take_rgba8(ImageAlphaType::Alpha);
    finish_raster(pixels, surface, options.downsample_filter)
}

fn flush_into(render_ctx: &mut RenderContext, target: &mut Pixmap, resources: &mut Resources) {
    render_ctx.flush();
    render_ctx.render_with(
        target,
        resources,
        RasterizerSettings {
            render_mode: RenderMode::OptimizeSpeed,
            target_init: TargetInit::SrcOver,
            ..Default::default()
        },
    );
    render_ctx.reset();
}

fn integer_translation(transform: Affine) -> Option<(i32, i32)> {
    let [a, b, c, d, e, f] = transform.as_coeffs();
    if a == 1.0 && b == 0.0 && c == 0.0 && d == 1.0 && e.fract() == 0.0 && f.fract() == 0.0 {
        let tx = e as i64;
        let ty = f as i64;
        Some((i32::try_from(tx).ok()?, i32::try_from(ty).ok()?))
    } else {
        None
    }
}

fn composite_aligned_raster(
    target: &mut Pixmap,
    target_untouched: &mut bool,
    image: &RasterImage,
    pixels: &[u8],
    offset_x: i32,
    offset_y: i32,
    opacity: f32,
) {
    let (src_w, src_h) = image.size();
    let dst_w = i32::from(target.width());
    let dst_h = i32::from(target.height());

    let x0 = offset_x.max(0);
    let y0 = offset_y.max(0);
    let x1 = (i64::from(offset_x) + i64::from(src_w)).min(i64::from(dst_w)) as i32;
    let y1 = (i64::from(offset_y) + i64::from(src_h)).min(i64::from(dst_h)) as i32;
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let opacity_u16 = (opacity * 255.0).round().clamp(0.0, 255.0) as u16;
    if opacity_u16 == 0 {
        return;
    }

    // Fast path: full-frame coverage onto an untouched target uses Vello CPU's
    // SIMD premultiply directly without an extra blend loop.
    if *target_untouched
        && offset_x == 0
        && offset_y == 0
        && src_w == u32::from(target.width())
        && src_h == u32::from(target.height())
        && opacity_u16 == 255
    {
        *target = Pixmap::from_parts(
            pixels.to_vec(),
            target.width(),
            target.height(),
            PixelMetadata {
                alpha_type: ImageAlphaType::Alpha,
                may_have_transparency: true,
            },
        );
        *target_untouched = false;
        return;
    }

    let copy_w = (x1 - x0) as usize;
    let src_x0 = (x0 - offset_x) as usize;
    let src_stride = src_w as usize;
    let dst_stride = target.width() as usize;
    let mut any_transparent = target.may_have_transparency();
    let dst_buf = target.data_mut();

    for dst_y in y0..y1 {
        let src_y = (dst_y - offset_y) as usize;
        let src_row_start = (src_y * src_stride + src_x0) * 4;
        let src_row = &pixels[src_row_start..src_row_start + copy_w * 4];
        let dst_row_start = dst_y as usize * dst_stride + x0 as usize;
        let dst_row = &mut dst_buf[dst_row_start..dst_row_start + copy_w];

        if opacity_u16 == 255 {
            for (dst, src) in dst_row.iter_mut().zip(src_row.as_chunks::<4>().0) {
                let sa = src[3];
                if sa == 0 {
                    continue;
                }
                if sa == 255 {
                    *dst = PremulRgba8 {
                        r: src[0],
                        g: src[1],
                        b: src[2],
                        a: 255,
                    };
                    continue;
                }
                let a = u16::from(sa);
                let inv = 255 - a;
                let sr = (u16::from(src[0]) * a + 127) / 255;
                let sg = (u16::from(src[1]) * a + 127) / 255;
                let sb = (u16::from(src[2]) * a + 127) / 255;
                dst.r = (sr + (u16::from(dst.r) * inv + 127) / 255).min(255) as u8;
                dst.g = (sg + (u16::from(dst.g) * inv + 127) / 255).min(255) as u8;
                dst.b = (sb + (u16::from(dst.b) * inv + 127) / 255).min(255) as u8;
                dst.a = (a + (u16::from(dst.a) * inv + 127) / 255).min(255) as u8;
                any_transparent |= dst.a != 255;
            }
        } else {
            for (dst, src) in dst_row.iter_mut().zip(src_row.as_chunks::<4>().0) {
                let eff_a = (u16::from(src[3]) * opacity_u16 + 127) / 255;
                if eff_a == 0 {
                    continue;
                }
                let inv = 255 - eff_a;
                let sr = (u16::from(src[0]) * eff_a + 127) / 255;
                let sg = (u16::from(src[1]) * eff_a + 127) / 255;
                let sb = (u16::from(src[2]) * eff_a + 127) / 255;
                dst.r = (sr + (u16::from(dst.r) * inv + 127) / 255).min(255) as u8;
                dst.g = (sg + (u16::from(dst.g) * inv + 127) / 255).min(255) as u8;
                dst.b = (sb + (u16::from(dst.b) * inv + 127) / 255).min(255) as u8;
                dst.a = (eff_a + (u16::from(dst.a) * inv + 127) / 255).min(255) as u8;
                any_transparent |= dst.a != 255;
            }
        }
    }
    target.set_may_have_transparency(any_transparent);
    *target_untouched = false;
}

fn draw_transformed_raster(
    ctx: &mut RenderContext,
    image: &RasterImage,
    pixels: &[u8],
    placement: Affine,
    opacity: f32,
) -> AnyResult<()> {
    let (width, height) = image.size();
    let w = u16::try_from(width).context("raster image width exceeds u16::MAX")?;
    let h = u16::try_from(height).context("raster image height exceeds u16::MAX")?;
    let pixmap = Pixmap::from_parts(
        pixels.to_vec(),
        w,
        h,
        PixelMetadata {
            alpha_type: ImageAlphaType::Alpha,
            may_have_transparency: true,
        },
    );
    ctx.set_transform(placement);
    ctx.reset_paint_transform();
    ctx.set_paint(Image {
        image: ImageSource::Pixmap(Arc::new(pixmap)),
        sampler: ImageSampler {
            x_extend: Extend::Pad,
            y_extend: Extend::Pad,
            quality: ImageQuality::Medium,
            alpha: opacity,
        },
    });
    ctx.fill_rect(&Rect::from_origin_size(
        (0.0, 0.0),
        (f64::from(width), f64::from(height)),
    ));
    Ok(())
}

fn draw_vector_layer(
    ctx: &mut RenderContext,
    resources: &mut Resources,
    prepared: &PreparedVector,
    placement: Affine,
    opacity: f32,
) {
    if opacity < 1.0 {
        ctx.set_transform(Affine::IDENTITY);
        ctx.push_opacity_layer(opacity);
    }
    for command in &prepared.scene.commands {
        match command {
            PreparedSceneCommand::FillPath(path) => {
                let bez = compile_path(path);
                ctx.set_fill_rule(match path.fill {
                    FillRule::NonZero => Fill::NonZero,
                    FillRule::EvenOdd => Fill::EvenOdd,
                });
                ctx.set_transform(placement * Affine::new(path.transform));
                ctx.reset_paint_transform();
                ctx.set_paint(rgba(path.color));
                ctx.fill_path(&bez);
            }
            PreparedSceneCommand::GlyphRun(run) => {
                if let Some(blob) = prepared.fonts.get(&run.font) {
                    let font = FontData::new(blob.clone(), run.font_index);
                    draw_glyph_run(ctx, resources, run, &font, placement);
                }
            }
        }
    }
    if opacity < 1.0 {
        ctx.pop_layer();
    }
}

fn draw_glyph_run(
    ctx: &mut RenderContext,
    resources: &mut Resources,
    run: &PreparedGlyphRun,
    font: &FontData,
    placement: Affine,
) {
    let color = rgba(run.color);
    let transform = placement * Affine::new(run.transform);
    let radius = run.embolden[0].max(run.embolden[1]);
    if radius == 0.0 {
        fill_glyphs(ctx, resources, run, font, transform, color, &run.glyphs);
        return;
    }

    // Match the GPU frame compiler's outline-vs-color split so emboldening
    // strokes only outline glyphs and preserves COLR/bitmap glyphs unchanged.
    let mut probe = Scene::new();
    probe
        .draw_glyphs(font)
        .font_size(run.font_size)
        .transform(Affine::new(run.transform))
        .glyph_transform(run.glyph_transform.map(Affine::new))
        .hint(run.hint)
        .normalized_coords(&run.normalized_coords)
        .brush(color)
        .draw(
            Fill::NonZero,
            run.glyphs.iter().map(|glyph| VelloGlyph {
                id: glyph.id,
                x: glyph.x,
                y: glyph.y,
            }),
        );
    let encoded = &probe.encoding().resources;
    if encoded.glyphs.is_empty() {
        fill_glyphs(ctx, resources, run, font, transform, color, &run.glyphs);
        return;
    }

    let stroke = Stroke::new(2.0 * f64::from(radius)).with_join(Join::Round);
    let alpha = color.components[3];
    let opaque = color.with_alpha(1.0);
    let mut remaining = run.glyphs.as_slice();

    for outline_run in &encoded.glyph_runs {
        let outlines = &encoded.glyphs[outline_run.glyphs.clone()];
        let color_count = remaining
            .iter()
            .take_while(|glyph| glyph.id != outlines[0].id)
            .count();
        let (colors, rest) = remaining.split_at(color_count);
        let (outline_slice, tail) = rest.split_at(outlines.len());
        remaining = tail;

        if !colors.is_empty() {
            fill_glyphs(ctx, resources, run, font, transform, color, colors);
        }
        if alpha < 1.0 {
            ctx.set_transform(Affine::IDENTITY);
            ctx.push_opacity_layer(alpha);
        }
        fill_glyphs(ctx, resources, run, font, transform, opaque, outline_slice);
        stroke_glyphs(
            ctx,
            resources,
            run,
            font,
            transform,
            opaque,
            &stroke,
            outline_slice,
        );
        if alpha < 1.0 {
            ctx.pop_layer();
        }
    }
    if !remaining.is_empty() {
        fill_glyphs(ctx, resources, run, font, transform, color, remaining);
    }
}

fn fill_glyphs(
    ctx: &mut RenderContext,
    resources: &mut Resources,
    run: &PreparedGlyphRun,
    font: &FontData,
    transform: Affine,
    color: Color,
    glyphs: &[PreparedGlyph],
) {
    if glyphs.is_empty() {
        return;
    }
    ctx.set_transform(transform);
    ctx.reset_paint_transform();
    ctx.set_fill_rule(Fill::NonZero);
    ctx.set_paint(color);
    let mut builder = ctx
        .glyph_run(resources, font)
        .font_size(run.font_size)
        .hint(run.hint)
        .normalized_coords(&run.normalized_coords);
    if let Some(glyph_transform) = run.glyph_transform {
        builder = builder.glyph_transform(Affine::new(glyph_transform));
    }
    let _ = builder.fill_glyphs(glyphs.iter().map(|glyph| Glyph {
        id: glyph.id,
        x: glyph.x,
        y: glyph.y,
    }));
}

#[allow(clippy::too_many_arguments)]
fn stroke_glyphs(
    ctx: &mut RenderContext,
    resources: &mut Resources,
    run: &PreparedGlyphRun,
    font: &FontData,
    transform: Affine,
    color: Color,
    stroke: &Stroke,
    glyphs: &[PreparedGlyph],
) {
    if glyphs.is_empty() {
        return;
    }
    ctx.set_transform(transform);
    ctx.reset_paint_transform();
    ctx.set_paint(color);
    ctx.set_stroke(stroke.clone());
    let mut builder = ctx
        .glyph_run(resources, font)
        .font_size(run.font_size)
        .hint(run.hint)
        .normalized_coords(&run.normalized_coords);
    if let Some(glyph_transform) = run.glyph_transform {
        builder = builder.glyph_transform(Affine::new(glyph_transform));
    }
    let _ = builder.stroke_glyphs(glyphs.iter().map(|glyph| Glyph {
        id: glyph.id,
        x: glyph.x,
        y: glyph.y,
    }));
}

fn rgba([r, g, b, a]: [u8; 4]) -> Color {
    Color::from_rgba8(r, g, b, a)
}
