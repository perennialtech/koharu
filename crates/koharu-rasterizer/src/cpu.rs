//! Headless CPU frame rasterizer backed by Vello CPU.
//!
//! Renders [`Frame`]s without initializing Vulkan/WGPU so server workers keep
//! GPU memory dedicated to ML inference.

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result as AnyResult};
use image::RgbaImage;
use vello::{
    kurbo::{Affine, Rect, Stroke},
    peniko::{Color, Extend, Fill, FontData, ImageAlphaType, ImageQuality, ImageSampler},
};
use vello_cpu::{
    Glyph, Image, ImageSource, PixelMetadata, Pixmap, RasterizerSettings, RenderContext,
    RenderMode, Resources,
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
        let image = match rasterize_frame(&mut guard, frame, width, height, options) {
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

fn rasterize_frame(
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

    let entry = slot.get_or_insert_with(|| ReusableContext {
        ctx: RenderContext::new(target_w, target_h),
        resources: Resources::new(),
    });
    if entry.ctx.width() != target_w || entry.ctx.height() != target_h {
        entry.ctx.reset_and_resize(target_w, target_h);
    } else {
        entry.ctx.reset();
    }

    let outer = Affine::scale(f64::from(surface.scale)) * frame.normalization();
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
            draw_raster(&mut entry.ctx, image, pixels, placement, opacity)?;
        } else if let Some(prepared) = layer.prepared_vector() {
            draw_vector_layer(
                &mut entry.ctx,
                &mut entry.resources,
                prepared,
                placement,
                opacity,
            );
        }
    }

    let mut target = Pixmap::new(target_w, target_h);
    entry.ctx.flush();
    entry.ctx.render_with(
        &mut target,
        &mut entry.resources,
        RasterizerSettings {
            render_mode: RenderMode::OptimizeSpeed,
            ..Default::default()
        },
    );
    entry.ctx.reset();

    finish_raster(
        target.take_rgba8(ImageAlphaType::Alpha),
        surface,
        options.downsample_filter,
    )
}

fn draw_raster(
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
    let [a, b, c, d, e, f] = placement.as_coeffs();
    let aligned =
        a == 1.0 && b == 0.0 && c == 0.0 && d == 1.0 && e.fract() == 0.0 && f.fract() == 0.0;
    ctx.set_transform(placement);
    ctx.reset_paint_transform();
    ctx.set_paint(Image {
        image: ImageSource::Pixmap(Arc::new(pixmap)),
        sampler: ImageSampler {
            x_extend: Extend::Pad,
            y_extend: Extend::Pad,
            quality: if aligned {
                ImageQuality::Low
            } else {
                ImageQuality::Medium
            },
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
                ctx.set_fill_rule(match path.fill {
                    FillRule::NonZero => Fill::NonZero,
                    FillRule::EvenOdd => Fill::EvenOdd,
                });
                ctx.set_transform(placement * Affine::new(path.transform));
                ctx.reset_paint_transform();
                ctx.set_paint(rgba(path.color));
                ctx.fill_path(&compile_path(path));
            }
            PreparedSceneCommand::GlyphRun(run) => {
                if let Some(blob) = prepared.fonts.get(&run.font) {
                    let font = FontData::new(blob.clone(), run.font_index);
                    let color = rgba(run.color);
                    let alpha = color.components[3];
                    let opaque = color.with_alpha(1.0);
                    let transform = placement * Affine::new(run.transform);
                    run.for_each_span(&font, |glyphs, stroke| {
                        if let Some(stroke) = stroke {
                            if alpha < 1.0 {
                                ctx.set_transform(Affine::IDENTITY);
                                ctx.push_opacity_layer(alpha);
                            }
                            draw_glyphs(
                                ctx,
                                resources,
                                run,
                                &font,
                                transform,
                                (opaque, None),
                                glyphs,
                            );
                            draw_glyphs(
                                ctx,
                                resources,
                                run,
                                &font,
                                transform,
                                (opaque, Some(stroke)),
                                glyphs,
                            );
                            if alpha < 1.0 {
                                ctx.pop_layer();
                            }
                        } else {
                            draw_glyphs(
                                ctx,
                                resources,
                                run,
                                &font,
                                transform,
                                (color, None),
                                glyphs,
                            );
                        }
                    });
                }
            }
        }
    }
    if opacity < 1.0 {
        ctx.pop_layer();
    }
}

fn draw_glyphs(
    ctx: &mut RenderContext,
    resources: &mut Resources,
    run: &PreparedGlyphRun,
    font: &FontData,
    transform: Affine,
    (color, stroke): (Color, Option<&Stroke>),
    glyphs: &[PreparedGlyph],
) {
    if glyphs.is_empty() {
        return;
    }
    ctx.set_transform(transform);
    ctx.reset_paint_transform();
    ctx.set_paint(color);
    let iter = glyphs.iter().map(|glyph| Glyph {
        id: glyph.id,
        x: glyph.x,
        y: glyph.y,
    });
    if let Some(stroke) = stroke {
        ctx.set_stroke(stroke.clone());
    } else {
        ctx.set_fill_rule(Fill::NonZero);
    }
    let mut builder = ctx
        .glyph_run(resources, font)
        .font_size(run.font_size)
        .hint(run.hint)
        .normalized_coords(&run.normalized_coords);
    if let Some(glyph_transform) = run.glyph_transform {
        builder = builder.glyph_transform(Affine::new(glyph_transform));
    }
    if stroke.is_some() {
        let _ = builder.stroke_glyphs(iter);
    } else {
        let _ = builder.fill_glyphs(iter);
    }
}

fn rgba([r, g, b, a]: [u8; 4]) -> Color {
    Color::from_rgba8(r, g, b, a)
}
