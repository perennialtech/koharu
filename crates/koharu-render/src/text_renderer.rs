//! Text layout and direct Vello glyph-run recording.

use anyhow::{Result, bail};
use kurbo::Affine;
use vello_cpu::Glyph;

use crate::{
    fonts::{Font, Fonts, font_key},
    layout::{HyphenationPolicy, LayoutRun, TextLayout, WritingMode, largest_fitting_font_size},
    raster::GlyphRun,
    script::is_chinese_or_japanese_text,
    types::{Bounds, TextAlign},
};
use kurbo::Point;

const LINE_HEIGHT: f32 = 1.2;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TextNodeDescriptor {
    pub(crate) text: String,
    pub(crate) language: Option<String>,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) balloon_contour: Option<Vec<(f32, f32)>>,
    pub(crate) font_families: Vec<String>,
    /// Em size of the lettering this text replaces, when it is known.
    pub(crate) source_font_size: Option<f32>,
    /// Area of the lettering free text replaces, when it is known.
    pub(crate) source_area: Option<f32>,
    pub(crate) minimum_font_size: f32,
    pub(crate) alignment: TextAlign,
    pub(crate) writing_mode: WritingMode,
    pub(crate) foreground_color: [u8; 4],
    pub(crate) stroke: Option<StrokeOptions>,
    pub(crate) setting: TextSetting,
}

/// All page-dependent choices that affect a text node's layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TextSetting {
    pub(crate) size: Option<f32>,
    pub(crate) exact: bool,
    pub(crate) margin: f32,
    pub(crate) breaking: HyphenationPolicy,
    pub(crate) room: Option<Bounds>,
    pub(crate) wrap_width: Option<f32>,
}

impl Default for TextSetting {
    fn default() -> Self {
        Self {
            size: None,
            exact: false,
            margin: 1.0,
            breaking: HyphenationPolicy::LastResort,
            room: None,
            wrap_width: None,
        }
    }
}

pub(crate) struct PositionedText<'a> {
    pub(crate) run: LayoutRun<'a>,
    pub(crate) x: f32,
    pub(crate) y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StrokeOptions {
    pub(crate) color: [u8; 4],
    pub(crate) width_px: f32,
}

pub(crate) struct RenderedLayer {
    pub(crate) font_size: f32,
    pub(crate) missing_glyph: bool,
    pub(crate) bounds: Option<(f64, f64, f64, f64)>,
    pub(crate) runs: Vec<GlyphRun>,
}

/// Shapes text and emits Vello `GlyphRun`s directly.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TextRenderer;

impl TextRenderer {
    pub(crate) fn render_descriptor(
        &self,
        descriptor: &TextNodeDescriptor,
        fonts: &Fonts,
        placement: Affine,
    ) -> Result<Vec<GlyphRun>> {
        Ok(self
            .render_descriptor_detailed(descriptor, fonts, placement)?
            .runs)
    }

    pub(crate) fn render_descriptor_detailed(
        &self,
        descriptor: &TextNodeDescriptor,
        fonts: &Fonts,
        placement: Affine,
    ) -> Result<RenderedLayer> {
        let fonts = descriptor.resolve_fonts(fonts)?;
        let PositionedText {
            run: layout, x, y, ..
        } = descriptor.position(&fonts, descriptor.setting)?;
        let transform = placement * Affine::translate((f64::from(x), f64::from(y)));
        let stroke = descriptor.stroke_at(layout.font_size);
        let mut runs = Vec::new();
        // The border is drawn first as an outward-only dilation of the glyph outline,
        // then the ordinary fill is drawn on top in the foreground color.
        if let Some(stroke) = stroke.filter(|s| s.width_px > 0.0 && s.color[3] > 0) {
            draw_layout(&mut runs, &layout, transform, stroke.color, stroke.width_px);
        }
        draw_layout(
            &mut runs,
            &layout,
            transform,
            descriptor.foreground_color,
            0.0,
        );
        let mut glyph_count = 0usize;
        let mut has_notdef = false;
        for line in &layout.lines {
            glyph_count += line.glyphs.len();
            if line.glyphs.iter().any(|g| g.glyph_id == 0) {
                has_notdef = true;
            }
        }
        let raw_bounds = TextLayout::ink_bounds(layout.font_size, &layout.lines)
            .map(|(x0, y0, x1, y1)| (f64::from(x0), f64::from(y0), f64::from(x1), f64::from(y1)))
            .or_else(|| {
                (glyph_count > 0).then_some((
                    0.0,
                    0.0,
                    f64::from(layout.width),
                    f64::from(layout.height),
                ))
            });
        let bounds = raw_bounds.map(|(x0, y0, x1, y1)| {
            let stroke_pad = stroke.map_or(0.0, |s| f64::from(s.width_px));
            let pad = stroke_pad + f64::from(layout.font_size) * 0.25 + 4.0;
            let corners = [
                Point::new(x0 - pad, y0 - pad),
                Point::new(x1 + pad, y0 - pad),
                Point::new(x1 + pad, y1 + pad),
                Point::new(x0 - pad, y1 + pad),
            ]
            .map(|p| transform * p);
            let min_x = corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
            let min_y = corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
            let max_x = corners
                .iter()
                .map(|p| p.x)
                .fold(f64::NEG_INFINITY, f64::max);
            let max_y = corners
                .iter()
                .map(|p| p.y)
                .fold(f64::NEG_INFINITY, f64::max);
            (min_x, min_y, max_x, max_y)
        });
        Ok(RenderedLayer {
            font_size: layout.font_size,
            missing_glyph: glyph_count == 0 || has_notdef,
            bounds,
            runs,
        })
    }

    /// Lays free text out so its block covers at most `area` inside `bounds`.
    fn budgeted_layout<'a>(
        &self,
        layout: &TextLayout<'a>,
        text: &str,
        bounds: Bounds,
        area: f32,
        [minimum, maximum]: [f32; 2],
    ) -> Result<Option<LayoutRun<'a>>> {
        const STEPS: u8 = 8;
        let narrowest = area / bounds.height;
        if narrowest >= bounds.width {
            return Ok(None);
        }
        let ratio = bounds.width / narrowest;
        let widths =
            (0..=STEPS).map(|step| narrowest * ratio.powf(f32::from(step) / f32::from(STEPS)));
        layout.fit_with_word_breaks(text, minimum, maximum, |layout, low, high| {
            let mut best: Option<LayoutRun<'a>> = None;
            for width in widths.clone() {
                let wrapped = layout.clone().with_max_width(width);
                let fits = |run: &LayoutRun<'_>| {
                    run.fits()
                        && run.width <= width
                        && run.height <= bounds.height
                        && run.width * run.height <= area
                };
                let Some(run) = largest_fitting_font_size(
                    low,
                    high,
                    |size| wrapped.clone().with_font_size(size).run(text),
                    fits,
                )?
                else {
                    continue;
                };
                if best
                    .as_ref()
                    .is_none_or(|best| run.font_size.floor() > best.font_size.floor())
                {
                    best = Some(run);
                }
            }
            Ok(best)
        })
    }
}

impl TextNodeDescriptor {
    fn stroke_at(&self, em: f32) -> Option<StrokeOptions> {
        let source = self.source_font_size.unwrap_or(self.minimum_font_size);
        self.stroke.map(|stroke| StrokeOptions {
            width_px: (stroke.width_px * (em / source)).min(em / 8.0),
            ..stroke
        })
    }

    pub(crate) fn resolve_fonts(&self, fonts: &Fonts) -> Result<Vec<Font>> {
        fonts.resolve(&self.font_families, &self.text, self.language.as_deref())
    }

    pub(crate) fn position<'a>(
        &self,
        fonts: &'a [Font],
        setting: TextSetting,
    ) -> Result<PositionedText<'a>> {
        let is_bubble_text = self.balloon_contour.is_some();
        let frame = setting.room.unwrap_or(Bounds {
            x: 0.0,
            y: 0.0,
            width: self.width,
            height: self.height,
        });
        let bounds = if is_bubble_text {
            frame
        } else {
            let em = self.source_font_size.unwrap_or(self.minimum_font_size);
            let outline = self
                .stroke_at(em.min(frame.width.min(frame.height)))
                .map_or(0.0, |stroke| stroke.width_px);
            inset(frame, outline.min(frame.width.min(frame.height) * 0.25))
        };
        if bounds.width <= 0.0 || bounds.height <= 0.0 {
            bail!("text inset leaves no layout area");
        }
        let maximum = setting
            .size
            .unwrap_or_else(|| automatic_maximum(self, bounds, is_bubble_text));
        let minimum = self.minimum_font_size.min(maximum);
        let mut layout = TextLayout::new(&fonts[0])
            .with_fallback_fonts(&fonts[1..])
            .with_writing_mode(self.writing_mode)
            .with_alignment(self.alignment)
            .with_hyphenation_policy(setting.breaking)
            .with_line_height(LINE_HEIGHT)
            .with_max_width(setting.wrap_width.unwrap_or(bounds.width))
            .with_max_height(bounds.height)
            .with_cjk_punctuation_layout(
                is_chinese_or_japanese_text(&self.text)
                    || self
                        .language
                        .as_deref()
                        .is_some_and(is_chinese_or_japanese_language),
            );
        if let Some(contour) = &self.balloon_contour {
            layout = layout
                .with_comic_balloon(bounds.width, bounds.height, contour.clone(), 0.0)
                .with_balloon_margin(setting.margin);
        }
        if let Some(language) = self.language.as_deref() {
            layout = layout.with_hyphenation_language_tag(language);
        }
        let layout = if setting.exact {
            layout.with_font_size(maximum)
        } else {
            layout
                .with_max_font_size(maximum)
                .with_min_font_size(minimum)
        };
        let fit = || -> Result<_> {
            if setting.exact && (setting.wrap_width.is_some() || is_bubble_text) {
                return layout.run(&self.text);
            }
            if let Some(area) = self
                .source_area
                .filter(|a| *a < bounds.width * bounds.height)
            {
                let fit = |low, high| {
                    TextRenderer.budgeted_layout(&layout, &self.text, bounds, area, [low, high])
                };
                if let Some(run) = fit(if setting.exact { maximum } else { minimum }, maximum)? {
                    return Ok(run);
                }
                if !setting.exact
                    && let Some(run) = fit(1.0_f32.min(minimum), minimum)?
                {
                    return Ok(run);
                }
            }
            let run = layout.run(&self.text)?;
            if setting.exact || !run.overflowed() {
                return Ok(run);
            }
            let low = if is_bubble_text { 0.5 } else { 1.0 };
            layout
                .with_max_font_size(minimum)
                .with_min_font_size(low)
                .run(&self.text)
        };
        let layout = fit()?;
        let (mut x, mut y) = placement(bounds, layout.width, layout.height);
        x += layout.placement_offset_x();
        y += layout.placement_offset_y();
        Ok(PositionedText { run: layout, x, y })
    }
}

fn automatic_maximum(descriptor: &TextNodeDescriptor, bounds: Bounds, is_bubble_text: bool) -> f32 {
    if is_bubble_text {
        if descriptor.writing_mode.is_vertical() {
            bounds.height
        } else {
            bounds.width
        }
    } else {
        descriptor
            .source_font_size
            .unwrap_or_else(|| bounds.width.min(bounds.height))
    }
}

fn is_chinese_or_japanese_language(language: &str) -> bool {
    language
        .split(['-', '_'])
        .next()
        .is_some_and(|primary| matches!(primary.to_ascii_lowercase().as_str(), "ja" | "zh"))
}

fn inset(rect: Bounds, margin: f32) -> Bounds {
    Bounds {
        x: rect.x + margin,
        y: rect.y + margin,
        width: (rect.width - 2.0 * margin).max(0.0),
        height: (rect.height - 2.0 * margin).max(0.0),
    }
}

fn placement(rect: Bounds, width: f32, height: f32) -> (f32, f32) {
    let x = rect.x + (rect.width - width) * 0.5;
    let y = rect.y + (rect.height - height) * 0.5;
    (x, y)
}

fn draw_layout(
    runs: &mut Vec<GlyphRun>,
    layout: &LayoutRun<'_>,
    transform: Affine,
    color: [u8; 4],
    dilation_px: f32,
) {
    for line in &layout.lines {
        let (baseline_x, baseline_y) = line.baseline;
        let mut pen_x = 0.0;
        let mut pen_y = 0.0;
        let mut start = 0;

        while start < line.glyphs.len() {
            let font = line.glyphs[start].font;
            let key = font_key(font);
            let rotated = line.glyphs[start].rotated;
            let mut end = start + 1;
            while end < line.glyphs.len()
                && font_key(line.glyphs[end].font) == key
                && line.glyphs[end].rotated == rotated
            {
                end += 1;
            }

            let mut glyphs = Vec::with_capacity(end - start);
            for glyph in &line.glyphs[start..end] {
                glyphs.push(Glyph {
                    id: glyph.glyph_id,
                    x: baseline_x + pen_x + glyph.x_offset,
                    y: baseline_y + pen_y - glyph.y_offset,
                });
                pen_x += glyph.x_advance;
                pen_y -= glyph.y_advance;
            }

            let skew = font
                .synthetic_skew()
                .map(|angle| Affine::skew(-(angle.to_radians().tan() as f64), 0.0));
            let glyph_transform = match (rotated, skew) {
                (false, None) => None,
                (false, Some(skew)) => Some(skew),
                (true, None) => Some(Affine::rotate(std::f64::consts::FRAC_PI_2)),
                (true, Some(skew)) => Some(Affine::rotate(std::f64::consts::FRAC_PI_2) * skew),
            };
            let synthetic_bold = if font.synthetic_bold() { 1.0 } else { 0.0 };
            runs.push(GlyphRun {
                font: font.font_data(),
                font_size: layout.font_size,
                normalized_coords: font.normalized_coords().to_vec(),
                transform,
                glyph_transform,
                hint: dilation_px == 0.0,
                embolden: synthetic_bold + dilation_px,
                color,
                glyphs,
            });
            start = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fonts::FontSystem;

    fn descriptor() -> TextNodeDescriptor {
        TextNodeDescriptor {
            text: "Hi".to_owned(),
            language: None,
            width: 240.0,
            height: 120.0,
            balloon_contour: None,
            font_families: vec!["Arial".to_owned()],
            source_font_size: None,
            source_area: None,
            minimum_font_size: 9.0,
            alignment: TextAlign::Center,
            writing_mode: WritingMode::Horizontal,
            foreground_color: [0, 0, 0, 255],
            stroke: None,
            setting: TextSetting::default(),
        }
    }

    #[test]
    fn small_final_ems_get_subpixel_outlines() {
        let mut text = descriptor();
        text.source_font_size = Some(40.0);
        text.stroke = Some(StrokeOptions {
            color: [255; 4],
            width_px: 20.0,
        });
        assert_eq!(text.stroke_at(4.0).unwrap().width_px, 0.5);
        text.stroke.as_mut().unwrap().width_px = 2.0;
        assert_eq!(text.stroke_at(4.0).unwrap().width_px, 0.2);
    }

    #[test]
    fn automatic_size_follows_the_source_lettering_and_balloon_extent() {
        let mut descriptor = descriptor();
        let bounds = Bounds {
            x: 0.0,
            y: 0.0,
            width: 240.0,
            height: 120.0,
        };

        assert_eq!(automatic_maximum(&descriptor, bounds, false), 120.0);
        assert_eq!(automatic_maximum(&descriptor, bounds, true), 240.0);
        descriptor.source_font_size = Some(80.0);
        assert_eq!(automatic_maximum(&descriptor, bounds, false), 80.0);
    }

    #[test]
    fn free_text_in_a_wide_room_keeps_the_area_of_its_source() {
        let font = FontSystem::new().first_font().unwrap();
        let layout = TextLayout::new(&font)
            .with_max_width(1000.0)
            .with_max_height(1000.0)
            .with_max_font_size(200.0)
            .with_min_font_size(9.0);
        let text = "I'm looking after this temple while the head priest is away.";
        let bounds = Bounds {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 1000.0,
        };
        let area = 250.0 * 1000.0;

        let room = layout.run(text).unwrap();
        let budgeted = TextRenderer
            .budgeted_layout(&layout, text, bounds, area, [9.0, 200.0])
            .unwrap()
            .unwrap();

        assert!(room.width * room.height > area);
        assert!(budgeted.width * budgeted.height <= area);
        assert!(budgeted.font_size >= 9.0);
    }
}
