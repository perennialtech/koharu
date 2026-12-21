//! Text layout and portable glyph recording.

use std::sync::Arc;

use anyhow::Result;
use koharu_rasterizer::{
    PreparedGlyph, PreparedGlyphRun, PreparedResource, PreparedScene, PreparedSceneCommand,
};
use vello::kurbo::Affine;

use crate::{
    Error, FontStyle, HyphenationPolicy, LayoutRun, RenderBounds, RenderDiagnostic,
    Result as RenderResult, TextAlign, TextLayout, WritingMode,
    fonts::{Font, Fonts, font_key},
    layout::largest_fitting_font_size,
    script::is_chinese_or_japanese_text,
};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TextNodeDescriptor {
    pub(crate) entity: koharu_scene::EntityId,
    pub(crate) text: String,
    pub(crate) language: Option<koharu_scene::LanguageTag>,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) balloon_contour: Option<Vec<(f32, f32)>>,
    pub(crate) preferred_font: Option<String>,
    pub(crate) font_families: Vec<String>,
    pub(crate) font_weight: Option<u16>,
    pub(crate) font_style: Option<FontStyle>,
    pub(crate) font_size: Option<f32>,
    /// Em size of the lettering this text replaces, when it is known.
    pub(crate) source_font_size: Option<f32>,
    /// Area of the lettering free text replaces, when it is known. The
    /// translation is set no larger than this so it carries the visual weight
    /// of the source rather than of the room around it.
    pub(crate) source_area: Option<f32>,
    pub(crate) minimum_font_size: f32,
    pub(crate) auto_fit: bool,
    pub(crate) alignment: TextAlign,
    pub(crate) writing_mode: WritingMode,
    pub(crate) foreground_color: [u8; 4],
    pub(crate) stroke: Option<StrokeOptions>,
    pub(crate) line_height: f32,
    pub(crate) letter_spacing: f32,
    pub(crate) word_spacing: f32,
    pub(crate) text_inset: [f32; 4],
    pub(crate) setting: TextSetting,
    pub(crate) point_text: bool,
}

/// All page-dependent choices that affect a retained glyph node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TextSetting {
    pub(crate) size: Option<f32>,
    pub(crate) exact: bool,
    pub(crate) margin: f32,
    pub(crate) breaking: HyphenationPolicy,
    pub(crate) room: Option<RenderBounds>,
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
    pub(crate) bounds: RenderBounds,
    pub(crate) x: f32,
    pub(crate) y: f32,
}

pub(crate) struct RenderedTextNode {
    pub(crate) scene: Arc<PreparedScene>,
    pub(crate) resources: Arc<[PreparedResource]>,
    pub(crate) local_bounds: RenderBounds,
    pub(crate) metadata: RenderedTextMetadata,
    pub(crate) diagnostics: Vec<RenderDiagnostic>,
}

pub(crate) struct RenderedTextMetadata {
    pub(crate) rendered_bounds: RenderBounds,
    pub(crate) layout_bounds: RenderBounds,
    pub(crate) post_script_fonts: Vec<String>,
    pub(crate) font_size: f32,
    pub(crate) color: [u8; 4],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StrokeOptions {
    pub color: [u8; 4],
    pub width_px: f32,
}

/// Paint options used when recording one laid-out text run into a Vello scene.
#[derive(Debug, Clone)]
pub(crate) struct TextRenderOptions {
    pub color: [u8; 4],
    pub hint_glyphs: bool,
    pub padding: f32,
    pub baseline_shift: f32,
    pub stroke: Option<StrokeOptions>,
}

impl Default for TextRenderOptions {
    fn default() -> Self {
        Self {
            color: [0, 0, 0, 255],
            hint_glyphs: true,
            padding: 0.0,
            baseline_shift: 0.0,
            stroke: None,
        }
    }
}

/// Shapes text and records the resulting glyphs into vector scenes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TextRenderer;

impl TextRenderer {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    pub(crate) fn layout<'a>(&self, builder: &TextLayout<'a>, text: &str) -> Result<LayoutRun<'a>> {
        builder.run(text)
    }

    pub(crate) fn render(
        &self,
        scene: &mut PreparedScene,
        resources: &mut Vec<PreparedResource>,
        layout: &LayoutRun<'_>,
        writing_mode: WritingMode,
        options: &TextRenderOptions,
        transform: Affine,
    ) {
        // The border is drawn first as an outward-only dilation of the glyph outline (see
        // `draw_layout`), then the ordinary fill is drawn on top in the foreground color. Unlike a
        // centered stroke, a dilation never grows inward, so it can't punch a hole through small
        // features (e.g. dots) once the border width exceeds their radius.
        if let Some(stroke) = options
            .stroke
            .filter(|stroke| stroke.width_px > 0.0 && stroke.color[3] > 0)
        {
            draw_layout(
                scene,
                resources,
                layout,
                writing_mode,
                options,
                transform,
                GlyphPaint {
                    color: stroke.color,
                    dilation_px: stroke.width_px,
                },
            );
        }
        draw_layout(
            scene,
            resources,
            layout,
            writing_mode,
            options,
            transform,
            GlyphPaint {
                color: options.color,
                dilation_px: 0.0,
            },
        );
    }

    pub(crate) fn render_descriptor(
        &self,
        descriptor: &TextNodeDescriptor,
        fonts: &Fonts,
    ) -> RenderResult<RenderedTextNode> {
        let fonts = descriptor.resolve_fonts(fonts)?;
        let PositionedText {
            run: layout,
            bounds,
            x,
            y,
        } = descriptor.position(&fonts, descriptor.setting)?;
        let transform = Affine::translate((f64::from(x), f64::from(y)));
        let color = descriptor.foreground_color;
        let options = TextRenderOptions {
            color,
            stroke: descriptor.stroke_at(layout.font_size),
            ..TextRenderOptions::default()
        };
        let mut scene = PreparedScene::default();
        let mut resources = Vec::new();
        self.render(
            &mut scene,
            &mut resources,
            &layout,
            descriptor.writing_mode,
            &options,
            transform,
        );
        let mut diagnostics = Vec::new();
        if layout.font_size + f32::EPSILON < descriptor.minimum_font_size {
            diagnostics.push(RenderDiagnostic::TextBelowReadableSize {
                entity: descriptor.entity,
                font_size: layout.font_size,
                minimum_font_size: descriptor.minimum_font_size,
            });
        }
        if layout.overflowed() {
            diagnostics.push(RenderDiagnostic::TextOverflow {
                entity: descriptor.entity,
                available: bounds,
                actual_width: layout.width,
                actual_height: layout.height,
                font_size: layout.font_size,
            });
        }
        let rendered_bounds = RenderBounds {
            x,
            y,
            width: layout.width,
            height: layout.height,
        };
        let stroke_padding = options
            .stroke
            .map_or(0.0, |stroke| stroke.width_px.max(0.0));
        Ok(RenderedTextNode {
            scene: Arc::new(scene),
            resources: resources.into(),
            local_bounds: RenderBounds {
                x: rendered_bounds.x - stroke_padding,
                y: rendered_bounds.y - stroke_padding,
                width: rendered_bounds.width + stroke_padding * 2.0,
                height: rendered_bounds.height + stroke_padding * 2.0,
            },
            metadata: RenderedTextMetadata {
                rendered_bounds,
                layout_bounds: if descriptor.point_text {
                    rendered_bounds
                } else {
                    bounds
                },
                post_script_fonts: fonts
                    .iter()
                    .map(|font| font.post_script_name().to_owned())
                    .collect(),
                font_size: layout.font_size,
                color,
            },
            diagnostics,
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

    pub(crate) fn resolve_fonts(&self, fonts: &Fonts) -> RenderResult<Vec<Font>> {
        fonts
            .resolve(
                self.preferred_font.as_deref(),
                self.font_weight,
                self.font_style,
                &self.font_families,
                &self.text,
                self.language
                    .as_ref()
                    .map(koharu_scene::LanguageTag::as_str),
            )
            .map_err(|source| Error::Font {
                entity: self.entity,
                source,
            })
    }

    pub(crate) fn position<'a>(
        &self,
        fonts: &'a [Font],
        setting: TextSetting,
    ) -> RenderResult<PositionedText<'a>> {
        let is_bubble_text = self.balloon_contour.is_some();
        let frame = setting.room.unwrap_or(RenderBounds {
            x: 0.0,
            y: 0.0,
            width: self.width,
            height: self.height,
        });
        // Free text has no balloon to keep its outline off neighbouring
        // artwork and text, so the outline stays inside the frame.
        let bounds = if is_bubble_text {
            inset(frame, self.text_inset)
        } else {
            let em = self
                .source_font_size
                .or(self.font_size)
                .unwrap_or(self.minimum_font_size);
            let outline = self
                .stroke_at(em.min(frame.width.min(frame.height)))
                .map_or(0.0, |stroke| stroke.width_px);
            inset(
                frame,
                [outline.min(frame.width.min(frame.height) * 0.25); 4],
            )
        };
        if bounds.width <= 0.0 || bounds.height <= 0.0 {
            return Err(Error::invalid(format!(
                "text inset leaves no layout area for entity {}",
                self.entity
            )));
        }
        let automatic_maximum = || automatic_maximum(self, bounds, is_bubble_text);
        let maximum = if let Some(size) = setting.size {
            size
        } else if self.auto_fit {
            automatic_maximum()
        } else {
            self.font_size.unwrap_or_else(automatic_maximum)
        };
        let minimum = self.minimum_font_size.min(maximum);
        let mut layout = TextLayout::new(&fonts[0])
            .with_fallback_fonts(&fonts[1..])
            .with_writing_mode(self.writing_mode)
            .with_alignment(self.alignment)
            .with_hyphenation_policy(setting.breaking)
            .with_line_height(self.line_height)
            .with_spacing(self.letter_spacing, self.word_spacing)
            .with_cjk_punctuation_layout(
                is_chinese_or_japanese_text(&self.text)
                    || self
                        .language
                        .as_ref()
                        .is_some_and(|language| is_chinese_or_japanese_language(language.as_str())),
            );
        if !self.point_text {
            layout = layout
                .with_max_width(setting.wrap_width.unwrap_or(bounds.width))
                .with_max_height(bounds.height);
        }
        if let Some(contour) = &self.balloon_contour {
            let [top, _, _, left] = self.text_inset;
            let contour = contour.iter().map(|&(x, y)| (x - left, y - top)).collect();
            layout = layout.with_comic_balloon(
                bounds.width,
                bounds.height,
                contour,
                self.text_inset.into_iter().fold(0.0, f32::max),
            );
        }
        if is_bubble_text {
            layout = layout.with_balloon_margin(setting.margin);
        }
        if let Some(language) = &self.language {
            layout = layout.with_hyphenation_language_tag(language.as_str());
        }
        let layout = if self.auto_fit && !self.point_text && !setting.exact {
            layout
                .with_max_font_size(maximum)
                .with_min_font_size(minimum)
        } else {
            layout.with_font_size(setting.size.or(self.font_size).unwrap_or(maximum))
        };
        let fit = || -> Result<_> {
            if !self.auto_fit
                || self.point_text
                || (setting.exact && (setting.wrap_width.is_some() || is_bubble_text))
            {
                return layout.run(&self.text);
            }
            if let Some(area) = self
                .source_area
                .filter(|a| *a < bounds.width * bounds.height)
            {
                let fit = |low, high| {
                    TextRenderer::new().budgeted_layout(
                        &layout,
                        &self.text,
                        bounds,
                        area,
                        [low, high],
                    )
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
            // A below-floor setting is a final fallback. The descriptor's
            // readable size still governs the diagnostic for the chosen run.
            let low = if is_bubble_text { 0.5 } else { 1.0 };
            layout
                .with_max_font_size(minimum)
                .with_min_font_size(low)
                .run(&self.text)
        };
        let layout = fit().map_err(|source| Error::Layout {
            entity: self.entity,
            source,
        })?;
        let (mut x, mut y) = if self.point_text {
            (bounds.x, bounds.y)
        } else {
            placement(bounds, layout.width, layout.height)
        };
        x += layout.placement_offset_x();
        y += layout.placement_offset_y();
        Ok(PositionedText {
            run: layout,
            bounds,
            x,
            y,
        })
    }
}

impl TextRenderer {
    /// Lays free text out so its block covers at most `area` inside `bounds`,
    /// the room it may move into. Wrap widths from the narrowest that
    /// `bounds` allows to its full width each get the largest size whose
    /// block fits the area, and the largest of those wins; among sizes less
    /// than a pixel apart, the narrowest wrap wins. The block area is
    /// measured on the laid-out lines, so a short phrase can take one line
    /// while a long one stays a block of the source's size. Compare whole
    /// words across all wraps before trying hyphens. Returns `None` when `bounds` is no
    /// larger than `area` or nothing fits at `minimum`.
    fn budgeted_layout<'a>(
        &self,
        layout: &TextLayout<'a>,
        text: &str,
        bounds: RenderBounds,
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
                    |size| self.layout(&wrapped.clone().with_font_size(size), text),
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

fn automatic_maximum(
    descriptor: &TextNodeDescriptor,
    bounds: RenderBounds,
    is_bubble_text: bool,
) -> f32 {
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

fn inset(rect: RenderBounds, [top, right, bottom, left]: [f32; 4]) -> RenderBounds {
    RenderBounds {
        x: rect.x + left,
        y: rect.y + top,
        width: (rect.width - left - right).max(0.0),
        height: (rect.height - top - bottom).max(0.0),
    }
}

fn placement(rect: RenderBounds, width: f32, height: f32) -> (f32, f32) {
    let x = rect.x + (rect.width - width) * 0.5;
    let remaining = rect.height - height;
    let y = rect.y + remaining * 0.5;
    (x, y)
}

/// Color and outward dilation for one glyph draw pass (border or ordinary fill).
struct GlyphPaint {
    color: [u8; 4],
    dilation_px: f32,
}

fn draw_layout(
    scene: &mut PreparedScene,
    resources: &mut Vec<PreparedResource>,
    layout: &LayoutRun<'_>,
    writing_mode: WritingMode,
    options: &TextRenderOptions,
    transform: Affine,
    paint: GlyphPaint,
) {
    for line in &layout.lines {
        let (baseline_x, baseline_y) = match writing_mode {
            WritingMode::Horizontal | WritingMode::VerticalRl => line.baseline,
        };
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
                glyphs.push(PreparedGlyph {
                    id: glyph.glyph_id,
                    x: options.padding + baseline_x + pen_x + glyph.x_offset,
                    y: options.padding + baseline_y + pen_y
                        - glyph.y_offset
                        - options.baseline_shift,
                });
                pen_x += glyph.x_advance;
                pen_y -= glyph.y_advance;
            }

            let resource = font.resource();
            let font_id = resource.id();
            if !resources.iter().any(|candidate| candidate.id() == font_id) {
                resources.push(resource.clone());
            }
            let skew = font
                .synthetic_skew()
                .map(|angle| Affine::skew(-(angle.to_radians().tan() as f64), 0.0));
            let glyph_transform = match (rotated, skew) {
                (false, None) => None,
                (false, Some(skew)) => Some(skew.as_coeffs()),
                (true, None) => Some(Affine::rotate(std::f64::consts::FRAC_PI_2).as_coeffs()),
                (true, Some(skew)) => {
                    Some((Affine::rotate(std::f64::consts::FRAC_PI_2) * skew).as_coeffs())
                }
            };
            let synthetic_bold = if font.synthetic_bold() { 1.0 } else { 0.0 };
            scene
                .commands
                .push(PreparedSceneCommand::GlyphRun(PreparedGlyphRun {
                    font: font_id,
                    font_index: font.index(),
                    font_size: layout.font_size,
                    normalized_coords: font.normalized_coords().to_vec(),
                    transform: transform.as_coeffs(),
                    glyph_transform,
                    // Hinting folds a uniform zoom into `font_size` for crisp fill text, but a
                    // border needs the real transform so its dilation amount stays proportional
                    // to that same zoom instead of being rendered at a fixed pixel size.
                    hint: options.hint_glyphs && paint.dilation_px == 0.0,
                    embolden: [synthetic_bold + paint.dilation_px; 2],
                    color: paint.color,
                    glyphs,
                }));
            start = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use koharu_rasterizer::{
        Bounds, CompositionCommand, LayerId, LayerKind as PreparedLayerKind, Point,
        PreparedContent, PreparedFrame, PreparedFrameBundle, PreparedFrameManifest, PreparedLayer,
        PreparedResourcePacket, PreparedResourceStore, Presentation, Revision,
    };
    use koharu_scene::EntityId;

    use super::*;
    use crate::fonts::FontSystem;

    fn descriptor() -> TextNodeDescriptor {
        TextNodeDescriptor {
            entity: EntityId::new(),
            text: "Hi".to_owned(),
            language: None,
            width: 240.0,
            height: 120.0,
            balloon_contour: None,
            preferred_font: Some("Arial".to_owned()),
            font_families: vec!["Arial".to_owned()],
            font_weight: None,
            font_style: None,
            font_size: Some(6.0),
            source_font_size: None,
            source_area: None,
            minimum_font_size: 9.0,
            auto_fit: true,
            alignment: TextAlign::Center,
            writing_mode: WritingMode::Horizontal,
            foreground_color: [0, 0, 0, 255],
            stroke: None,
            line_height: 1.2,
            letter_spacing: 0.0,
            word_spacing: 0.0,
            text_inset: [0.0; 4],
            setting: TextSetting::default(),
            point_text: false,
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
        let bounds = RenderBounds {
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

    #[tokio::test]
    async fn automatic_balloon_fits_below_the_floor_and_reports_its_final_size() {
        let family = FontSystem::new()
            .first_font()
            .unwrap()
            .family_name()
            .to_owned();
        let fonts = Fonts::new();
        fonts
            .prepare(&[crate::fonts::FontRequest {
                family: family.clone(),
                weight: None,
                style: None,
            }])
            .await
            .unwrap();
        let mut descriptor = TextNodeDescriptor {
            text: "Wide\nWide\nWide".to_owned(),
            width: 80.0,
            height: 60.0,
            balloon_contour: Some(vec![(0.0, 0.0), (80.0, 0.0), (80.0, 60.0), (0.0, 60.0)]),
            minimum_font_size: 36.0,
            font_size: Some(36.0),
            preferred_font: Some(family),
            ..descriptor()
        };
        let render = |desc: &TextNodeDescriptor| {
            TextRenderer::new().render_descriptor(desc, &fonts).unwrap()
        };
        let automatic = render(&descriptor);
        assert!(matches!(automatic.diagnostics.as_slice(),
            [RenderDiagnostic::TextBelowReadableSize { font_size, minimum_font_size, .. }]
            if *font_size == automatic.metadata.font_size && *font_size < *minimum_font_size));
        descriptor.auto_fit = false;
        let fixed = render(&descriptor);
        assert_eq!(fixed.metadata.font_size, 36.0);
        assert!(matches!(
            fixed.diagnostics.as_slice(),
            [RenderDiagnostic::TextOverflow { .. }]
        ));

        descriptor.auto_fit = true;
        descriptor.text_inset = [4.0; 4];
        descriptor.balloon_contour = Some(vec![(0.0, 0.0), (5.0, 0.0), (5.0, 60.0), (0.0, 60.0)]);
        let impossible = render(&descriptor);
        assert!(matches!(
            impossible.diagnostics.as_slice(),
            [
                RenderDiagnostic::TextBelowReadableSize { .. },
                RenderDiagnostic::TextOverflow { .. }
            ]
        ));

        descriptor.point_text = true;
        descriptor.balloon_contour = None;
        let point = render(&descriptor);
        assert_eq!(point.metadata.font_size, 36.0);
        assert!(point.diagnostics.is_empty());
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
        let bounds = RenderBounds {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 1000.0,
        };
        let area = 250.0 * 1000.0;
        let renderer = TextRenderer::new();

        let room = renderer.layout(&layout, text).unwrap();
        let budgeted = renderer
            .budgeted_layout(&layout, text, bounds, area, [9.0, 200.0])
            .unwrap()
            .unwrap();

        assert!(room.width * room.height > area);
        assert!(budgeted.width * budgeted.height <= area);
        assert!(budgeted.font_size >= 9.0);
    }

    #[test]
    fn rendered_text_survives_prepared_packet_round_trip() {
        let font = FontSystem::new().first_font().unwrap();
        let layout = TextLayout::new(&font)
            .with_font_size(24.0)
            .run("Koharu")
            .unwrap();
        let mut scene = PreparedScene::default();
        let mut resources = Vec::new();
        TextRenderer::new().render(
            &mut scene,
            &mut resources,
            &layout,
            WritingMode::Horizontal,
            &TextRenderOptions::default(),
            Affine::IDENTITY,
        );
        assert_eq!(resources.len(), 1);
        assert!(matches!(
            &resources[0],
            PreparedResource::Font { bytes, .. } if !bytes.is_empty()
        ));

        let layer = LayerId::from_bytes([2; 16]);
        let bundle = PreparedFrameBundle {
            frame: PreparedFrame {
                revision: Revision::new(7),
                page: LayerId::from_bytes([1; 16]),
                width: 160,
                height: 48,
                origin: (0, 0),
                normalization: Affine::IDENTITY.as_coeffs(),
                layers: vec![PreparedLayer {
                    id: layer,
                    geometry: vec![
                        Point { x: 0.0, y: 0.0 },
                        Point { x: 160.0, y: 0.0 },
                        Point { x: 160.0, y: 48.0 },
                        Point { x: 0.0, y: 48.0 },
                    ],
                    bounds: Bounds {
                        x: 0.0,
                        y: 0.0,
                        width: 160.0,
                        height: 48.0,
                    },
                    local_bounds: Bounds {
                        x: 0.0,
                        y: 0.0,
                        width: 160.0,
                        height: 48.0,
                    },
                    presentation: Presentation {
                        visible: true,
                        opacity: 1.0,
                    },
                    kind: PreparedLayerKind::Text,
                    placement: Affine::IDENTITY.as_coeffs(),
                    content: PreparedContent::Vector(scene.into()),
                    element_frame: None,
                }],
            },
            resources,
        };

        let encoded = bundle.manifest().unwrap().encode().unwrap();
        let manifest = PreparedFrameManifest::decode(&encoded).unwrap();
        let mut resources = PreparedResourceStore::default();
        for reference in manifest.required_resources() {
            let encoded = bundle
                .resource_packet(reference.id)
                .unwrap()
                .encode()
                .unwrap();
            resources.insert(PreparedResourcePacket::decode(&encoded).unwrap());
        }
        let compiled = manifest.compile(&resources).unwrap();
        assert_eq!(compiled.revision(), Revision::new(7));
        assert_eq!(compiled.layers()[0].id(), layer);
        assert!(matches!(
            compiled.composition_commands(1).as_slice(),
            [CompositionCommand::Vector(_)]
        ));
    }
}
