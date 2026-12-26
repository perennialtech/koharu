//! Headless Vello CPU rasterization and minimal-channel PNG encoding.

use std::{
    borrow::Cow,
    sync::{Arc, Mutex},
};

use anyhow::{Context, Result, bail};
use kurbo::{Affine, Join, Rect, Stroke};
use peniko::{Color, Extend, Fill, FontData, ImageAlphaType, ImageQuality, ImageSampler};
use skrifa::{FontRef, GlyphId, MetadataProvider, instance::Size};
use vello_cpu::{
    Glyph, Image, ImageSource, PixelMetadata, Pixmap, RasterizerSettings, RenderContext,
    RenderMode, Resources,
};

pub(crate) const MAX_SURFACE_DIMENSION: u32 = 32_768;
pub(crate) const MAX_SURFACE_PIXELS: u64 = 268_435_456;

pub(crate) fn validate_surface(width: u32, height: u32) -> Result<()> {
    if width == 0
        || height == 0
        || width > MAX_SURFACE_DIMENSION
        || height > MAX_SURFACE_DIMENSION
        || u64::from(width) * u64::from(height) > MAX_SURFACE_PIXELS
    {
        bail!("surface {width}x{height} exceeds renderer limits");
    }
    Ok(())
}

pub(crate) struct GlyphRun {
    pub(crate) font: FontData,
    pub(crate) font_size: f32,
    pub(crate) normalized_coords: Vec<i16>,
    pub(crate) transform: Affine,
    pub(crate) glyph_transform: Option<Affine>,
    pub(crate) hint: bool,
    pub(crate) embolden: f32,
    pub(crate) color: [u8; 4],
    pub(crate) glyphs: Vec<Glyph>,
}

struct ReusableContext {
    ctx: RenderContext,
    resources: Resources,
}

/// Reusable multithreaded Vello CPU rasterizer keeping its worker thread pool
/// and glyph cache warm across pages.
#[derive(Default)]
pub(crate) struct CpuRasterizer {
    state: Mutex<Option<ReusableContext>>,
}

impl CpuRasterizer {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn rasterize_png(
        &self,
        width: u32,
        height: u32,
        pixels: &[u8],
        has_alpha: bool,
        runs: &[GlyphRun],
    ) -> Result<Vec<u8>> {
        let channels = if has_alpha { 4usize } else { 3usize };
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(channels))
            .context("surface byte size overflow")?;
        if pixels.len() != expected {
            bail!(
                "pixel buffer length {} does not match {}x{}x{}",
                pixels.len(),
                width,
                height,
                channels
            );
        }

        // Fast path: when there are no glyphs to draw, encode the raw base pixels
        // directly without allocating or running a Vello CPU surface pass.
        if runs.is_empty() {
            return encode_minimal_png(pixels, width, height, has_alpha);
        }

        let target_w = u16::try_from(width).context("CPU render surface width exceeds u16::MAX")?;
        let target_h =
            u16::try_from(height).context("CPU render surface height exceeds u16::MAX")?;
        let rgba_in = if has_alpha {
            pixels.to_vec()
        } else {
            let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
            for &[r, g, b] in pixels.as_chunks::<3>().0 {
                out.extend_from_slice(&[r, g, b, u8::MAX]);
            }
            out
        };

        let rgba = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.get_or_insert_with(|| ReusableContext {
                ctx: RenderContext::new(target_w, target_h),
                resources: Resources::new(),
            });
            if entry.ctx.width() != target_w || entry.ctx.height() != target_h {
                entry.ctx.reset_and_resize(target_w, target_h);
            } else {
                entry.ctx.reset();
            }

            draw_rgba(&mut entry.ctx, rgba_in, target_w, target_h, has_alpha);
            for run in runs {
                draw_glyph_run(&mut entry.ctx, &mut entry.resources, run, run.transform);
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
            target.take_rgba8(ImageAlphaType::Alpha)
        };

        encode_minimal_png(&rgba, width, height, true)
    }

    /// Rasterizes isolated glyph runs onto a transparent `(left, top, width, height)` canvas.
    pub(crate) fn rasterize_layer(
        &self,
        left: i32,
        top: i32,
        width: u32,
        height: u32,
        runs: &[GlyphRun],
    ) -> Result<Vec<u8>> {
        if width == 0 || height == 0 || runs.is_empty() {
            return Ok(Vec::new());
        }
        validate_surface(width, height)?;
        let target_w = u16::try_from(width).context("CPU layer surface width exceeds u16::MAX")?;
        let target_h =
            u16::try_from(height).context("CPU layer surface height exceeds u16::MAX")?;
        let shift = Affine::translate((-f64::from(left), -f64::from(top)));

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.get_or_insert_with(|| ReusableContext {
            ctx: RenderContext::new(target_w, target_h),
            resources: Resources::new(),
        });
        if entry.ctx.width() != target_w || entry.ctx.height() != target_h {
            entry.ctx.reset_and_resize(target_w, target_h);
        } else {
            entry.ctx.reset();
        }
        for run in runs {
            draw_glyph_run(
                &mut entry.ctx,
                &mut entry.resources,
                run,
                shift * run.transform,
            );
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
        Ok(target.take_rgba8(ImageAlphaType::Alpha))
    }
}

fn draw_rgba(
    ctx: &mut RenderContext,
    rgba: Vec<u8>,
    width: u16,
    height: u16,
    may_have_transparency: bool,
) {
    let pixmap = Pixmap::from_parts(
        rgba,
        width,
        height,
        PixelMetadata {
            alpha_type: ImageAlphaType::Alpha,
            may_have_transparency,
        },
    );
    ctx.set_transform(Affine::IDENTITY);
    ctx.reset_paint_transform();
    ctx.set_paint(Image {
        image: ImageSource::Pixmap(Arc::new(pixmap)),
        sampler: ImageSampler {
            x_extend: Extend::Pad,
            y_extend: Extend::Pad,
            quality: ImageQuality::Low,
            alpha: 1.0,
        },
    });
    ctx.fill_rect(&Rect::from_origin_size(
        (0.0, 0.0),
        (f64::from(width), f64::from(height)),
    ));
}

fn draw_glyph_run(
    ctx: &mut RenderContext,
    resources: &mut Resources,
    run: &GlyphRun,
    transform: Affine,
) {
    let [r, g, b, a] = run.color;
    let color = Color::from_rgba8(r, g, b, a);
    let alpha = color.components[3];
    let opaque = color.with_alpha(1.0);
    for_each_span(run, |glyphs, stroke| {
        if let Some(stroke) = stroke {
            if alpha < 1.0 {
                ctx.set_transform(Affine::IDENTITY);
                ctx.push_opacity_layer(alpha);
            }
            draw_glyphs(ctx, resources, run, transform, (opaque, None), glyphs);
            draw_glyphs(
                ctx,
                resources,
                run,
                transform,
                (opaque, Some(stroke)),
                glyphs,
            );
            if alpha < 1.0 {
                ctx.pop_layer();
            }
        } else {
            draw_glyphs(ctx, resources, run, transform, (color, None), glyphs);
        }
    });
}

/// Splits `run.glyphs` into plain fill spans (`None`, e.g. COLR or bitmap
/// glyphs) and emboldened outline spans (`Some(stroke)`).
fn for_each_span(run: &GlyphRun, mut on_span: impl FnMut(&[Glyph], Option<&Stroke>)) {
    if run.embolden == 0.0 || run.glyphs.is_empty() {
        on_span(&run.glyphs, None);
        return;
    }
    let Ok(face) = FontRef::from_index(run.font.data.as_ref(), run.font.index) else {
        on_span(&run.glyphs, None);
        return;
    };
    let color_glyphs = face.color_glyphs();
    let bitmap_strikes = face.bitmap_strikes();
    let has_bitmaps = !bitmap_strikes.is_empty();
    let size = Size::new(run.font_size);
    let stroke = Stroke::new(2.0 * f64::from(run.embolden)).with_join(Join::Round);

    let is_outline = |glyph_id: u32| -> bool {
        let gid = GlyphId::new(glyph_id);
        color_glyphs.get(gid).is_none()
            && (!has_bitmaps || bitmap_strikes.glyph_for_size(size, gid).is_none())
    };

    let mut start = 0;
    let mut current = is_outline(run.glyphs[0].id);
    for idx in 1..run.glyphs.len() {
        let outline = is_outline(run.glyphs[idx].id);
        if outline != current {
            on_span(
                &run.glyphs[start..idx],
                if current { Some(&stroke) } else { None },
            );
            start = idx;
            current = outline;
        }
    }
    on_span(
        &run.glyphs[start..],
        if current { Some(&stroke) } else { None },
    );
}

fn draw_glyphs(
    ctx: &mut RenderContext,
    resources: &mut Resources,
    run: &GlyphRun,
    transform: Affine,
    (color, stroke): (Color, Option<&Stroke>),
    glyphs: &[Glyph],
) {
    if glyphs.is_empty() {
        return;
    }
    ctx.set_transform(transform);
    ctx.reset_paint_transform();
    ctx.set_paint(color);
    if let Some(stroke) = stroke {
        ctx.set_stroke(stroke.clone());
    } else {
        ctx.set_fill_rule(Fill::NonZero);
    }
    let mut builder = ctx
        .glyph_run(resources, &run.font)
        .font_size(run.font_size)
        .hint(run.hint)
        .normalized_coords(&run.normalized_coords);
    if let Some(glyph_transform) = run.glyph_transform {
        builder = builder.glyph_transform(glyph_transform);
    }
    if stroke.is_some() {
        let _ = builder.stroke_glyphs(glyphs.iter().copied());
    } else {
        let _ = builder.fill_glyphs(glyphs.iter().copied());
    }
}

/// Encodes an RGB8 or RGBA8 buffer as PNG in the fewest channels that hold it
/// losslessly (`Grayscale`, `GrayscaleAlpha`, `Rgb`, or `Rgba`).
fn encode_minimal_png(raw: &[u8], width: u32, height: u32, has_alpha: bool) -> Result<Vec<u8>> {
    let (encoded, color): (Cow<'_, [u8]>, png::ColorType) = if !has_alpha {
        let pixels = raw.as_chunks::<3>().0;
        if pixels.iter().all(|&[r, g, b]| r == g && g == b) {
            (
                Cow::Owned(pixels.iter().map(|&[r, _, _]| r).collect()),
                png::ColorType::Grayscale,
            )
        } else {
            (Cow::Borrowed(raw), png::ColorType::Rgb)
        }
    } else {
        let pixels = raw.as_chunks::<4>().0;
        let (mut opaque, mut gray) = (true, true);
        for &[r, g, b, a] in pixels {
            opaque &= a == u8::MAX;
            gray &= r == g && g == b;
            if !opaque && !gray {
                break;
            }
        }
        match (opaque, gray) {
            (true, true) => (
                Cow::Owned(pixels.iter().map(|&[r, _, _, _]| r).collect()),
                png::ColorType::Grayscale,
            ),
            (true, false) => {
                let mut packed = Vec::with_capacity(pixels.len() * 3);
                for &[r, g, b, _] in pixels {
                    packed.extend_from_slice(&[r, g, b]);
                }
                (Cow::Owned(packed), png::ColorType::Rgb)
            }
            (false, true) => {
                let mut packed = Vec::with_capacity(pixels.len() * 2);
                for &[r, _, _, a] in pixels {
                    packed.extend_from_slice(&[r, a]);
                }
                (Cow::Owned(packed), png::ColorType::GrayscaleAlpha)
            }
            (false, false) => (Cow::Borrowed(raw), png::ColorType::Rgba),
        }
    };

    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    encoder.set_filter(png::Filter::Sub);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&encoded)?;
    writer.finish()?;
    Ok(out)
}
