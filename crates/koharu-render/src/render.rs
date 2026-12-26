//! Synchronous manga page compilation, lettering coordination, and PNG rasterization.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use anyhow::{Result, bail};
use icu_properties::{
    CodePointMapData,
    props::{GeneralCategory, GeneralCategoryGroup},
};
use kurbo::Affine;
use rayon::prelude::*;

use crate::{
    bubble::{GeometryFrame, contour, flow_cells, geometry_bounds, geometry_frame, page_polygon},
    fonts::{FontResolver, Fonts},
    layout::WritingMode,
    lettering::{self, BalloonOutline},
    raster::{CpuRasterizer, GlyphRun, validate_surface},
    script::is_chinese_or_japanese_text,
    text_renderer::{StrokeOptions, TextNodeDescriptor, TextRenderer, TextSetting},
    types::{Bounds, RenderSceneInput, TextAlign, TextDirection, TypographyInput},
};

const MINIMUM_FONT_SIZE: f32 = 9.0;
const MINIMUM_FONT_SIZE_PER_PAGE_SIDE: f32 = 1.0 / 180.0;
const FREE_TEXT_GAP: f32 = 4.0;
const DEFAULT_FONT_FAMILIES: &[&str] = &["CCWildWords", "Adobe 黑体 Std"];

#[derive(Clone, Default)]
pub(crate) struct LetteringIntent {
    pub(crate) balloon: Option<usize>,
    pub(crate) original_room: Option<Bounds>,
    pub(crate) share: Option<FlowShare>,
}

#[derive(Clone)]
pub(crate) struct FlowShare {
    pub(crate) frame: GeometryFrame,
    pub(crate) wall: Arc<[(f32, f32)]>,
    pub(crate) cell: Vec<(f32, f32)>,
}

pub(crate) struct TextDraft {
    pub(crate) text_index: usize,
    pub(crate) geometry: Vec<[f64; 2]>,
    pub(crate) frame: GeometryFrame,
    pub(crate) descriptor: TextNodeDescriptor,
    pub(crate) intent: LetteringIntent,
}

/// Isolated rasterized text layer produced after page-level lettering coordination.
pub struct RenderedTextLayer {
    pub text_index: usize,
    pub font_size: f32,
    pub missing_glyph: bool,
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub(crate) struct CompiledPage {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) texts: Vec<TextDraft>,
    pub(crate) balloons: Vec<(usize, BalloonOutline)>,
}

/// Reusable synchronous headless page renderer backed by HarfRust/Skrifa/Vello CPU.
pub struct PageRenderer {
    fonts: Fonts,
    font_families: Vec<String>,
    rasterizer: CpuRasterizer,
}

impl Default for PageRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl PageRenderer {
    pub fn new() -> Self {
        Self::with_resolver(None)
    }

    pub fn with_resolver(resolver: Option<FontResolver>) -> Self {
        let font_families = DEFAULT_FONT_FAMILIES
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        Self {
            fonts: Fonts::with_resolver(resolver),
            font_families,
            rasterizer: CpuRasterizer::new(),
        }
    }

    fn coordinate(&self, scene: &RenderSceneInput) -> Result<Vec<TextDraft>> {
        validate_surface(scene.width, scene.height)?;
        let compiled = self.compile(scene)?;
        if compiled.texts.is_empty() {
            return Ok(Vec::new());
        }
        self.fonts
            .prepare(self.font_families.first().map(String::as_str))?;
        Ok(lettering::coordinate(compiled, &self.fonts)?.texts)
    }

    pub fn render_page(
        &self,
        pixels: &[u8],
        has_alpha: bool,
        scene: &RenderSceneInput,
    ) -> Result<Vec<u8>> {
        let glyph_runs: Vec<GlyphRun> = self
            .coordinate(scene)?
            .par_iter()
            .map(|draft| {
                let placement = text_placement(draft.frame);
                Ok(TextRenderer
                    .render_descriptor(&draft.descriptor, &self.fonts, placement, false)?
                    .runs)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();

        self.rasterizer
            .rasterize_png(scene.width, scene.height, pixels, has_alpha, &glyph_runs)
    }

    /// Runs page-level lettering coordination and returns each text layer rasterized in isolation.
    pub fn render_layers(&self, scene: &RenderSceneInput) -> Result<Vec<RenderedTextLayer>> {
        let shaped = self
            .coordinate(scene)?
            .par_iter()
            .map(|draft| {
                let placement = text_placement(draft.frame);
                Ok((
                    draft.text_index,
                    TextRenderer.render_descriptor(
                        &draft.descriptor,
                        &self.fonts,
                        placement,
                        true,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        shaped
            .into_iter()
            .map(|(text_index, layer)| {
                let (left, top, width, height, rgba) = if let Some(rect) = layer.bounds {
                    let left = rect.x0.floor() as i32;
                    let top = rect.y0.floor() as i32;
                    let width = u32::try_from((rect.x1.ceil() as i32).saturating_sub(left).max(0))
                        .unwrap_or(0);
                    let height = u32::try_from((rect.y1.ceil() as i32).saturating_sub(top).max(0))
                        .unwrap_or(0);
                    let rgba = if width == 0 || height == 0 || layer.runs.is_empty() {
                        Vec::new()
                    } else {
                        self.rasterizer.rasterize_rgba(
                            width,
                            height,
                            None,
                            Affine::translate((-f64::from(left), -f64::from(top))),
                            &layer.runs,
                        )?
                    };
                    (left, top, width, height, rgba)
                } else {
                    (0, 0, 0, 0, Vec::new())
                };
                Ok(RenderedTextLayer {
                    text_index,
                    font_size: layer.font_size,
                    missing_glyph: layer.missing_glyph,
                    left,
                    top,
                    width,
                    height,
                    rgba,
                })
            })
            .collect()
    }

    fn compile(&self, scene: &RenderSceneInput) -> Result<CompiledPage> {
        let mut bubble_by_id: HashMap<usize, usize> = HashMap::with_capacity(scene.bubbles.len());
        let mut valid_bubbles: Vec<(usize, &[[f64; 2]])> = Vec::with_capacity(scene.bubbles.len());
        for bubble in &scene.bubbles {
            if bubble.points.len() < 3 {
                continue;
            }
            let idx = valid_bubbles.len();
            bubble_by_id.insert(bubble.id, idx);
            valid_bubbles.push((idx, &bubble.points));
        }

        let valid_panels: Vec<Bounds> = scene
            .panels
            .iter()
            .filter(|p| p.points.len() >= 3)
            .filter_map(|p| geometry_bounds(&p.points))
            .collect();
        let valid_bubble_bounds: Vec<Bounds> = valid_bubbles
            .iter()
            .filter_map(|(_, pts)| geometry_bounds(pts))
            .collect();
        let valid_text_bounds: Vec<(usize, Bounds)> = scene
            .texts
            .iter()
            .enumerate()
            .filter(|(_, t)| t.points.len() >= 3)
            .filter_map(|(i, t)| geometry_bounds(&t.points).map(|b| (i, b)))
            .collect();

        // Group translated balloon flows by bubble index (matching insertion order).
        let mut flow_groups: BTreeMap<usize, Vec<FlowSeed>> = BTreeMap::new();
        for (text_idx, text) in scene.texts.iter().enumerate() {
            if text.points.len() < 3 {
                continue;
            }
            let Some(translated) = text.translation.as_deref() else {
                continue;
            };
            if translated.trim().is_empty() {
                continue;
            }
            let Some(bubble_idx) = text.bubble_id.and_then(|id| bubble_by_id.get(&id).copied())
            else {
                continue;
            };
            let anchor =
                geometry_bounds(&text.points).map(|b| (b.x + b.width * 0.5, b.y + b.height * 0.5));
            flow_groups
                .entry(bubble_idx)
                .or_default()
                .push(FlowSeed { text_idx, anchor });
        }

        let mut balloon_placements: HashMap<usize, ResolvedPlacement> = HashMap::new();
        for (bubble_idx, seeds) in flow_groups {
            let bubble_pts = valid_bubbles[bubble_idx].1;
            let Some(frame) = geometry_frame(bubble_pts, None) else {
                continue;
            };
            let balloon_contour = contour(bubble_pts, frame);
            let center = (
                frame.bounds.x + frame.bounds.width * 0.5,
                frame.bounds.y + frame.bounds.height * 0.5,
            );
            let anchors: Vec<_> = seeds.iter().map(|s| s.anchor.unwrap_or(center)).collect();
            let cells = (seeds.len() > 1).then(|| flow_cells(frame, &balloon_contour, &anchors));
            let wall: Arc<[_]> = balloon_contour.into();
            for (seed_i, seed) in seeds.into_iter().enumerate() {
                let share = cells.as_ref().map(|cells| FlowShare {
                    frame,
                    wall: wall.clone(),
                    cell: cells[seed_i].clone(),
                });
                let geometry = share
                    .as_ref()
                    .map_or_else(|| bubble_pts.to_vec(), |s| page_polygon(frame, &s.cell));
                let Some(cell_frame) = geometry_frame(&geometry, Some(frame.angle_degrees)) else {
                    continue;
                };
                balloon_placements.insert(
                    seed.text_idx,
                    ResolvedPlacement {
                        balloon_contour: Some(contour(&geometry, cell_frame)),
                        intent: LetteringIntent {
                            balloon: Some(bubble_idx),
                            share,
                            original_room: None,
                        },
                        geometry,
                        frame: cell_frame,
                    },
                );
            }
        }

        let minimum_font_size = readable_font_size(scene.width, scene.height);
        let page_rect = Bounds {
            x: 0.0,
            y: 0.0,
            width: scene.width as f32,
            height: scene.height as f32,
        };
        let mut texts = Vec::new();
        for (text_idx, text) in scene.texts.iter().enumerate() {
            if text.points.len() < 3 {
                continue;
            }
            let Some(translated) = text.translation.as_deref() else {
                continue;
            };
            if translated.trim().is_empty() {
                continue;
            }
            let typo_writing_mode = text
                .typography
                .as_ref()
                .and_then(|t| t.writing_mode.as_deref())
                .map(parse_writing_mode)
                .transpose()?;
            let direction = if let Some(dir) = text.direction.as_deref() {
                Some(parse_direction(dir)?)
            } else {
                typo_writing_mode.map(|m| match m {
                    WritingMode::VerticalRl => TextDirection::Vertical,
                    WritingMode::Horizontal => TextDirection::Horizontal,
                })
            };

            let source_bounds = geometry_frame(&text.points, None).map(|f| f.bounds);
            let raw_font_size = text.typography.as_ref().and_then(|t| t.size);
            let punctuation_em = source_bounds.and_then(|bounds| {
                punctuation_source_em(
                    &text.source,
                    bounds,
                    direction.unwrap_or(TextDirection::Auto),
                    minimum_font_size,
                    raw_font_size,
                )
            });
            let font_size = raw_font_size.map(|size| punctuation_em.unwrap_or(size));
            let source_font_size = font_size.or(punctuation_em).or_else(|| {
                source_bounds.and_then(|bounds| source_glyph_size(&text.source, bounds))
            });

            let placement = if let Some(p) = balloon_placements.remove(&text_idx) {
                Some(p)
            } else {
                fit_free_text(
                    text_idx,
                    &text.points,
                    source_font_size,
                    page_rect,
                    &valid_panels,
                    &valid_bubble_bounds,
                    &valid_text_bounds,
                )
            };
            let Some(placement) = placement else {
                continue;
            };
            let writing_mode = resolve_writing_mode(
                translated,
                placement
                    .intent
                    .original_room
                    .unwrap_or(placement.frame.bounds),
                typo_writing_mode,
                direction,
            );
            let alignment = if writing_mode.is_vertical() {
                TextAlign::Left
            } else {
                TextAlign::Center
            };
            let is_bubble = placement.balloon_contour.is_some();
            let source_area = source_bounds
                .or(placement.intent.original_room)
                .filter(|_| !is_bubble)
                .map(|b| b.width * b.height);
            let foreground_color = neutral_fill(
                text.typography
                    .as_ref()
                    .and_then(|v| v.color)
                    .unwrap_or([0, 0, 0, 255]),
            );
            let source_em = source_font_size.unwrap_or(minimum_font_size);
            let stroke = resolve_stroke(text.typography.as_ref(), foreground_color).or_else(|| {
                Some(StrokeOptions {
                    color: contrast_color(foreground_color),
                    width_px: source_em / 8.0,
                })
            });

            let descriptor = TextNodeDescriptor {
                text: translated.to_owned(),
                language: text.target_language.clone(),
                width: placement.frame.bounds.width,
                height: placement.frame.bounds.height,
                balloon_contour: placement.balloon_contour,
                font_families: self.font_families.clone(),
                source_font_size,
                source_area,
                minimum_font_size,
                alignment,
                writing_mode,
                foreground_color,
                stroke,
                setting: TextSetting::default(),
            };
            texts.push(TextDraft {
                text_index: text_idx,
                geometry: placement.geometry,
                frame: placement.frame,
                descriptor,
                intent: placement.intent,
            });
        }

        let balloons = if texts.is_empty() {
            Vec::new()
        } else {
            valid_bubbles
                .iter()
                .map(|&(idx, pts)| (idx, BalloonOutline::from_points(pts)))
                .collect()
        };

        Ok(CompiledPage {
            width: scene.width,
            height: scene.height,
            texts,
            balloons,
        })
    }
}

struct FlowSeed {
    text_idx: usize,
    anchor: Option<(f32, f32)>,
}

struct ResolvedPlacement {
    geometry: Vec<[f64; 2]>,
    frame: GeometryFrame,
    balloon_contour: Option<Vec<(f32, f32)>>,
    intent: LetteringIntent,
}

fn fit_free_text(
    text_idx: usize,
    points: &[[f64; 2]],
    source_font_size: Option<f32>,
    page: Bounds,
    panels: &[Bounds],
    bubbles: &[Bounds],
    all_texts: &[(usize, Bounds)],
) -> Option<ResolvedPlacement> {
    let frame = geometry_frame(points, None)?;
    let gap = source_font_size.map_or(FREE_TEXT_GAP, |size| (size * 0.5).max(FREE_TEXT_GAP));
    let mut obstacles = Vec::with_capacity(bubbles.len() + all_texts.len());
    for &b in bubbles {
        obstacles.push(Obstacle {
            bounds: b,
            shared: false,
        });
    }
    for &(idx, b) in all_texts {
        if idx != text_idx {
            obstacles.push(Obstacle {
                bounds: b,
                shared: true,
            });
        }
    }
    let column = frame.bounds;
    let width = column.width.max(column.height.min(2.5 * column.width));
    let widened = grow_horizontal(column, panels, page, &obstacles, gap, width);
    let height = column
        .height
        .max(3.0 * source_font_size.unwrap_or(column.width.min(column.height)));
    let transpose = |r: Bounds| Bounds {
        x: r.y,
        y: r.x,
        width: r.height,
        height: r.width,
    };
    let bounds = transpose(grow_horizontal(
        transpose(widened),
        &panels.iter().copied().map(transpose).collect::<Vec<_>>(),
        transpose(page),
        &obstacles
            .into_iter()
            .map(|o| Obstacle {
                bounds: transpose(o.bounds),
                ..o
            })
            .collect::<Vec<_>>(),
        gap,
        height,
    ));
    let room = Bounds {
        x: bounds.x - frame.bounds.x,
        y: bounds.y - frame.bounds.y,
        ..bounds
    };
    let geometry = page_polygon(frame, &room.corners());
    let widened_frame = geometry_frame(&geometry, Some(frame.angle_degrees))?;
    Some(ResolvedPlacement {
        geometry,
        frame: widened_frame,
        balloon_contour: None,
        intent: LetteringIntent {
            original_room: Some(Bounds {
                x: frame.bounds.x - bounds.x,
                y: frame.bounds.y - bounds.y,
                ..frame.bounds
            }),
            ..Default::default()
        },
    })
}

struct Obstacle {
    bounds: Bounds,
    shared: bool,
}

fn grow_horizontal(
    column: Bounds,
    panels: &[Bounds],
    page: Bounds,
    obstacles: &[Obstacle],
    gap: f32,
    desired_width: f32,
) -> Bounds {
    let center_x = column.x + column.width * 0.5;
    let center_y = column.y + column.height * 0.5;
    let container = panels
        .iter()
        .filter(|panel| {
            panel.x <= center_x
                && center_x <= panel.x + panel.width
                && panel.y <= center_y
                && center_y <= panel.y + panel.height
        })
        .min_by(|left, right| (left.width * left.height).total_cmp(&(right.width * right.height)))
        .copied()
        .unwrap_or(page);
    let column_right = column.x + column.width;
    let column_bottom = column.y + column.height;
    let mut left = container.x.max(page.x) + gap;
    let mut right = (container.x + container.width).min(page.x + page.width) - gap;
    for Obstacle { bounds, shared } in obstacles {
        if bounds.y >= column_bottom || bounds.y + bounds.height <= column.y {
            continue;
        }
        let bounds_right = bounds.x + bounds.width;
        if bounds_right <= column.x {
            let edge = if *shared {
                (bounds_right + column.x + gap) * 0.5
            } else {
                bounds_right + gap
            };
            left = left.max(edge);
        } else if bounds.x >= column_right {
            let edge = if *shared {
                (bounds.x + column_right - gap) * 0.5
            } else {
                bounds.x - gap
            };
            right = right.min(edge);
        }
    }
    let left_room = (column.x - left).max(0.0);
    let right_room = (right - column_right).max(0.0);
    let extra = (desired_width - column.width).min(left_room + right_room);
    if extra <= 0.0 {
        return column;
    }
    let grow_right = (extra * 0.5).min(right_room).max(extra - left_room);
    let grow_left = extra - grow_right;
    Bounds {
        x: column.x - grow_left,
        y: column.y,
        width: column.width + extra,
        height: column.height,
    }
}

pub(crate) fn text_placement(geometry: GeometryFrame) -> Affine {
    let frame = geometry.bounds;
    Affine::translate((
        f64::from(frame.x + frame.width * 0.5),
        f64::from(frame.y + frame.height * 0.5),
    )) * Affine::rotate(f64::from(geometry.angle_degrees).to_radians())
        * Affine::translate((
            -f64::from(frame.width * 0.5),
            -f64::from(frame.height * 0.5),
        ))
}

fn parse_writing_mode(value: &str) -> Result<WritingMode> {
    match value {
        "horizontal" => Ok(WritingMode::Horizontal),
        "vertical" => Ok(WritingMode::VerticalRl),
        other => bail!("unknown writing_mode '{other}'"),
    }
}

fn parse_direction(value: &str) -> Result<TextDirection> {
    match value {
        "horizontal" => Ok(TextDirection::Horizontal),
        "vertical" => Ok(TextDirection::Vertical),
        "auto" => Ok(TextDirection::Auto),
        other => bail!("unknown direction '{other}'"),
    }
}

fn readable_font_size(width: u32, height: u32) -> f32 {
    (width.min(height) as f32 * MINIMUM_FONT_SIZE_PER_PAGE_SIDE).max(MINIMUM_FONT_SIZE)
}

fn source_glyph_size(text: &str, bounds: Bounds) -> Option<f32> {
    let glyphs = text.chars().filter(|value| !value.is_whitespace()).count();
    if glyphs == 0 || bounds.width <= 0.0 || bounds.height <= 0.0 {
        return None;
    }
    Some(
        (bounds.width * bounds.height / glyphs as f32)
            .sqrt()
            .min(bounds.width.min(bounds.height)),
    )
}

fn punctuation_source_em(
    text: &str,
    bounds: Bounds,
    direction: TextDirection,
    page_minimum: f32,
    measured: Option<f32>,
) -> Option<f32> {
    let vertical = match direction {
        TextDirection::Horizontal => false,
        TextDirection::Vertical => true,
        TextDirection::Auto => bounds.height > bounds.width,
    };
    let length = if vertical {
        bounds.height
    } else {
        bounds.width
    };
    let categories = CodePointMapData::<GeneralCategory>::new();
    let mut longest_advance = 0.0_f32;
    let mut count = 0;
    let mut has_dot = false;
    let mut has_narrow_mark = false;
    for line in text.lines() {
        let mut advance = 0.0;
        for ch in line.chars().filter(|ch| !ch.is_whitespace()) {
            let category = categories.get(ch);
            if !GeneralCategoryGroup::Punctuation.contains(category) {
                return None;
            }
            count += 1;
            let dot = matches!(ch, '.' | '・' | '･' | '·' | '。' | '．');
            has_dot |= dot;
            has_narrow_mark |=
                dot || matches!(ch, '…' | '‥') || category == GeneralCategory::DashPunctuation;
            advance += match ch {
                _ if vertical => 1.0,
                '.' => 0.25,
                ch if ch.is_ascii() || ch == '･' => 0.5,
                _ => 1.0,
            };
        }
        longest_advance = longest_advance.max(advance);
    }
    if count == 0 {
        return None;
    }
    let inferred = if count == 1 && has_dot {
        page_minimum
    } else {
        (length / longest_advance).max(page_minimum)
    };
    measured
        .is_none_or(|size| has_narrow_mark && size < 0.5 * inferred)
        .then_some(inferred)
}

fn resolve_writing_mode(
    text: &str,
    bounds: Bounds,
    typography_mode: Option<WritingMode>,
    direction: Option<TextDirection>,
) -> WritingMode {
    if !is_chinese_or_japanese_text(text) {
        return WritingMode::Horizontal;
    }
    if let Some(mode) = typography_mode {
        return mode;
    }
    match direction {
        Some(TextDirection::Vertical) => WritingMode::VerticalRl,
        Some(TextDirection::Horizontal) => WritingMode::Horizontal,
        Some(TextDirection::Auto) | None if bounds.height > bounds.width => WritingMode::VerticalRl,
        Some(TextDirection::Auto) | None => WritingMode::Horizontal,
    }
}

fn neutral(color: [u8; 4]) -> bool {
    let [r, g, b, _] = color;
    r.max(g).max(b) - r.min(g).min(b) < 26
}

fn relative_luminance([r, g, b, _]: [u8; 4]) -> f32 {
    let linear = |c: u8| {
        let c = f32::from(c) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
}

fn contrast_color(color: [u8; 4]) -> [u8; 4] {
    let value = if relative_luminance(color) > 0.1791 {
        0
    } else {
        255
    };
    [value, value, value, 255]
}

fn neutral_fill(color: [u8; 4]) -> [u8; 4] {
    if !neutral(color) {
        return color;
    }
    let value = if relative_luminance(color) > 0.5 {
        255
    } else {
        0
    };
    [value, value, value, color[3]]
}

fn resolve_stroke(typography: Option<&TypographyInput>, fill: [u8; 4]) -> Option<StrokeOptions> {
    let typography = typography?;
    let width_px = typography.stroke_width.filter(|width| *width > 0.0)?;
    let mut color = typography
        .stroke_color
        .unwrap_or_else(|| contrast_color(fill));
    if neutral(color) {
        let [v, _, _, _] = contrast_color(fill);
        color = [v, v, v, color[3]];
    }
    Some(StrokeOptions { color, width_px })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::types::{BubbleInput, PanelInput, TextInput};

    #[test]
    fn free_columns_widen_inside_their_panel_and_stop_at_neighbours() {
        let rect = |x, y, width, height| Bounds {
            x,
            y,
            width,
            height,
        };
        let page = rect(0.0, 0.0, 1000.0, 1000.0);
        let column = rect(500.0, 100.0, 40.0, 200.0);
        let panel = rect(300.0, 50.0, 500.0, 400.0);
        assert_eq!(
            grow_horizontal(column, &[panel], page, &[], 4.0, column.height),
            rect(420.0, 100.0, 200.0, 200.0)
        );
        let balloon = Obstacle {
            bounds: rect(560.0, 150.0, 100.0, 100.0),
            shared: false,
        };
        assert_eq!(
            grow_horizontal(column, &[panel], page, &[balloon], 4.0, column.height),
            rect(356.0, 100.0, 200.0, 200.0)
        );
        let narrow = rect(480.0, 50.0, 100.0, 400.0);
        assert_eq!(
            grow_horizontal(column, &[narrow, panel], page, &[], 4.0, column.height),
            rect(484.0, 100.0, 92.0, 200.0)
        );
    }

    #[test]
    fn contrast_color_and_resolve_stroke_preserve_wcag_contrast() {
        assert_eq!(contrast_color([130, 130, 130, 255]), [0, 0, 0, 255]);
        assert_eq!(contrast_color([110, 110, 110, 255]), [255, 255, 255, 255]);
        let make_typo = |stroke_color: [u8; 4]| TypographyInput {
            size: Some(24.0),
            color: Some([240, 220, 100, 255]),
            stroke_color: Some(stroke_color),
            stroke_width: Some(2.0),
            writing_mode: None,
        };
        let dark_blue_stroke =
            resolve_stroke(Some(&make_typo([10, 10, 10, 255])), [30, 50, 75, 255]).unwrap();
        assert_eq!(dark_blue_stroke.color, [255, 255, 255, 255]);
        assert_eq!(dark_blue_stroke.width_px, 2.0);
        let yellow_stroke =
            resolve_stroke(Some(&make_typo([250, 250, 250, 255])), [240, 220, 100, 255]).unwrap();
        assert_eq!(yellow_stroke.color, [0, 0, 0, 255]);
    }

    #[test]
    fn page_renderer_renders_dialogue_bubble_and_textless_fast_path() {
        let rgb = vec![255u8; 160 * 120 * 3];
        let renderer = PageRenderer::new();

        let empty_scene = RenderSceneInput {
            width: 160,
            height: 120,
            panels: vec![],
            bubbles: vec![],
            texts: vec![],
        };
        let empty_png = renderer.render_page(&rgb, false, &empty_scene).unwrap();
        let decoder = png::Decoder::new(Cursor::new(&empty_png));
        let reader = decoder.read_info().unwrap();
        assert_eq!((reader.info().width, reader.info().height), (160, 120));
        assert_eq!(reader.info().color_type, png::ColorType::Grayscale);

        let scene = RenderSceneInput {
            width: 160,
            height: 120,
            panels: vec![PanelInput {
                points: vec![[0.0, 0.0], [160.0, 0.0], [160.0, 120.0], [0.0, 120.0]],
            }],
            bubbles: vec![BubbleInput {
                id: 0,
                points: vec![[20.0, 20.0], [140.0, 20.0], [140.0, 100.0], [20.0, 100.0]],
            }],
            texts: vec![TextInput {
                points: vec![[40.0, 35.0], [120.0, 35.0], [120.0, 85.0], [40.0, 85.0]],
                bubble_id: Some(0),
                source: "こんにちは".to_owned(),
                translation: Some("Hello!".to_owned()),
                target_language: Some("en-US".to_owned()),
                direction: Some("horizontal".to_owned()),
                typography: Some(TypographyInput {
                    size: Some(20.0),
                    color: Some([0, 0, 0, 255]),
                    stroke_color: None,
                    stroke_width: None,
                    writing_mode: Some("horizontal".to_owned()),
                }),
            }],
        };

        let rendered = renderer.render_page(&rgb, false, &scene).unwrap();
        let decoder = png::Decoder::new(Cursor::new(&rendered));
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height), (160, 120));
        assert!(buf[..info.buffer_size()].iter().any(|&v| v < 128));

        assert!(renderer.render_layers(&empty_scene).unwrap().is_empty());
        let layers = renderer.render_layers(&scene).unwrap();
        assert_eq!(layers.len(), 1);
        let layer = &layers[0];
        assert_eq!(layer.text_index, 0);
        assert!(layer.font_size > 0.0);
        assert!(!layer.missing_glyph);
        assert_eq!(layer.rgba.len(), (layer.width * layer.height * 4) as usize);
        assert!(layer.rgba.chunks_exact(4).any(|px| px[3] > 16));
    }
}
