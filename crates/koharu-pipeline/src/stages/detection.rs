use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{Arc, Mutex},
};

use anyhow::{Context as _, Result, anyhow, bail};
use async_trait::async_trait;
use image::{
    ExtendedColorType, GrayImage, ImageEncoder as _, Luma, RgbImage,
    codecs::png::{CompressionType, FilterType, PngEncoder},
};
use imageproc::{
    distance_transform::Norm, geometry::convex_hull, morphology::dilate, point::Point as ImgPoint,
};
use koharu_ml::{
    comic_text_bubble_detector::{
        ComicTextBubbleDetection, ComicTextBubbleDetector, ComicTextBubbleLabel,
    },
    koharu_layout_3::{
        KoharuLayout3, KoharuLayout3Options, KoharuLayout3Thresholds, KoharuLayoutDetection,
        KoharuLayoutDetections, KoharuLayoutMask,
    },
    manga_panel_detector::{MangaPanelDetection, MangaPanelDetector},
};
use koharu_scene::{
    AssetInput, AssetMetadata, AssetRole, At, BubbleRegion, DetectionAnalysis, DetectionLabel,
    EntityId, EntityOrigin, FitsTo, FlowsIn, Generation, Geometry, Inside, OcrAnalysis, Origin,
    PanelRegion, Point, RecognizedFrom, Region, RegionKind, RegionSpec, RemovePolicy,
    TextDirection, TextLayout, TextLayoutKind, TextRegion, TextRole, Typography, WritingMode,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{StageInput, StageProcessor, finish, generation};
use crate::{DetectionModel, ModelCell};

const MODEL_ID: &str = "perennialtech/koharu-layout-3-onnx+forkger/manga-panel-rfdetr+ogkalu/comic-text-and-bubble-detector";
const MODEL_NAME: &str = "koharu-layout-3";
const PRODUCER: &str = "dev.koharu.pipeline.detection";
/// A region-local, Luma8 PNG. Its x and y attributes locate its top-left page pixel.
pub(super) const GLYPH_MASK: &str = "glyph-mask";
const COLOR_SNAP_DARK: u8 = 88;
const COLOR_SNAP_LIGHT: u8 = 191;
const DUPLICATE_IOU: f32 = 0.5;
const DIALOGUE_MASK_CONTAINMENT_THRESHOLD: f32 = 0.9;
const MERGE_CONTAINER_CONTAINMENT_THRESHOLD: f32 = 0.6;
/// Largest gap, in line thicknesses, between lines of one text block.
const TEXT_BLOCK_GAP: f32 = 0.6;
const NEIGHBOURING_LINE_MIN_SHARED: f32 = 0.5;
const SAME_TEXT_MIN_CONTAINMENT: f32 = 0.5;
/// Share of a text block a bubble must hold to be joined with the rest of a
/// split balloon.
const SPLIT_BUBBLE_MIN_SHARE: f32 = 0.2;

// Classical interior flood-fill bubble refiner constants locked with
// `koharu-lab/projects/manga-inpaint/src/koharu_manga_inpaint/apexm7_pipeline.py`.
const CLASSICAL_BUBBLE_PAPER_TOL: f32 = 24.0;
const CLASSICAL_BUBBLE_MAX_Q75: f32 = 18.0;
const CLASSICAL_BUBBLE_MAX_BORDER_TOUCH: f32 = 0.65;
const CLASSICAL_BUBBLE_MIN_GROWN_ELLIPSE_SHARE: f32 = 0.25;
const CLASSICAL_BUBBLE_CORE_RADIUS_SQ: f32 = 0.36;

/// A fully processed detection page in production scene order. Layout items
/// index `detections`, and `inferred` is parallel to `layout`.
pub struct ReplayedDetectionPage {
    pub detections: Vec<KoharuLayoutDetection>,
    pub layout: Vec<LayoutItem>,
    pub inferred: Vec<Option<InferredTypography>>,
    pub page_text_mask: GrayImage,
}

impl ReplayedDetectionPage {
    /// Materialize the replay's regions and lettering layers using the stage's
    /// scene writer. The caller provides the page and commits the returned patch.
    pub fn region_patch(
        &self,
        scene: koharu_scene::Snapshot,
        page: EntityId,
    ) -> Result<koharu_scene::Patch> {
        let input = StageInput::new(scene, page);
        let generation = generation(PRODUCER, MODEL_ID)?;
        let mut edit = input.scene.edit_as(generation.clone());
        edit.observe_subtree(page)?;
        write_regions(&input, &mut edit, self, &generation)?;
        finish(edit)
    }
}

/// Replay the production detection stage from detector outputs for this RGB page.
pub fn replay_detection_page(
    image: &RgbImage,
    layout: KoharuLayoutDetections,
    panels: &[MangaPanelDetection],
    comic: &[ComicTextBubbleDetection],
    bubble_threshold: f32,
) -> ReplayedDetectionPage {
    let detections = combine_detections(image, layout, panels, comic, bubble_threshold);
    let mut replay = postprocess_page(image, detections, None);
    let mut indices = vec![0; replay.layout.len()];
    for (position, item) in replay.layout.iter().enumerate() {
        indices[item.index] = position;
    }
    replay.detections = replay
        .layout
        .iter()
        .map(|item| replay.detections[item.index].clone())
        .collect();
    for item in &mut replay.layout {
        item.index = indices[item.index];
        item.bubble = item.bubble.map(|index| indices[index]);
    }
    replay
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KoharuLayout3Config {
    /// Explicit acceptance of Meta's DINOv3 License required to download or
    /// load `koharu-layout-3` weights. Defaults to `false`.
    pub accept_dinov3_license: bool,
    pub text_threshold: Option<f32>,
    pub onomatopoeia_threshold: Option<f32>,
    /// Applies to the comic bubble detector (`ogkalu`), which supplies every bubble box.
    pub bubble_threshold: Option<f32>,
    /// Applies to the manga panel detector (`forkger`).
    pub panel_threshold: Option<f32>,
}

pub(super) struct Processor {
    config: DetectionModel,
    device: koharu_ml::Device,
    model: ModelCell<Model>,
}

impl Processor {
    pub(super) fn new(mut config: DetectionModel, device: koharu_ml::Device) -> Self {
        let DetectionModel::KoharuLayout3(settings) = &mut config;
        for (name, value) in [
            ("text", &mut settings.text_threshold),
            ("onomatopoeia", &mut settings.onomatopoeia_threshold),
            ("bubble", &mut settings.bubble_threshold),
            ("panel", &mut settings.panel_threshold),
        ] {
            // A stored threshold is only a preference; refusing to start over one
            // leaves the application unusable until the file is edited by hand.
            if let Some(threshold) = *value
                && !(threshold.is_finite() && (0.0..=1.0).contains(&threshold))
            {
                tracing::warn!(
                    label = name,
                    threshold = %threshold,
                    "confidence threshold is not between zero and one; using the model default"
                );
                *value = None;
            }
        }

        Self {
            config,
            device,
            model: ModelCell::new(),
        }
    }
}

#[async_trait]
impl StageProcessor for Processor {
    fn model(&self) -> &'static str {
        MODEL_NAME
    }

    fn skip(&self, input: &StageInput) -> Result<bool> {
        for entity in input.scene.descendants(input.page)? {
            let id = entity.id();
            if input.contains_entity(id)?
                && entity
                    .component::<Region>()?
                    .is_some_and(|region| region.kind == TextRegion::kind())
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn unload(&self) -> bool {
        self.model.unload()
    }

    async fn load(&self) -> Result<()> {
        self.model
            .ensure(|| Model::load(self.device, &self.config))
            .await
    }

    async fn process(&self, input: &StageInput) -> Result<koharu_scene::Patch> {
        self.model
            .lock()
            .await
            .as_ref()
            .ok_or_else(|| anyhow!("detection model is not loaded"))?
            .run(input)
            .await
    }
}

/// `koharu-layout-3` (`apexM7`) supplies text/onomatopoeia boxes and pixel-accurate
/// stroke/outline masks. `forkger/manga-panel-rfdetr` supplies panels for reading
/// order, and `ogkalu` + classical interior flood-fill supplies balloon polygons.
struct Model {
    layout: Arc<Mutex<KoharuLayout3>>,
    panels: Arc<Mutex<MangaPanelDetector>>,
    bubbles: Arc<Mutex<ComicTextBubbleDetector>>,
    layout_thresholds: KoharuLayout3Thresholds,
    panel_threshold: f32,
    bubble_threshold: f32,
}

impl Model {
    async fn load(device: koharu_ml::Device, config: &DetectionModel) -> Result<Self> {
        let DetectionModel::KoharuLayout3(config) = config;
        // Load KoharuLayout3 first so the DINOv3 license acceptance gate fails
        // closed before resolving any model artifact.
        let layout = KoharuLayout3::load(
            device,
            KoharuLayout3Options {
                accept_dinov3_license: config.accept_dinov3_license,
            },
        )
        .await?;
        let panels = MangaPanelDetector::load(device).await?;
        let bubbles = ComicTextBubbleDetector::load(device).await?;

        let mut layout_thresholds = layout.recommended_thresholds();
        if let Some(text) = config.text_threshold {
            layout_thresholds.text = text;
        }
        if let Some(ono) = config.onomatopoeia_threshold {
            layout_thresholds.onomatopoeia = ono;
        }
        Ok(Self {
            layout: Arc::new(Mutex::new(layout)),
            panels: Arc::new(Mutex::new(panels)),
            bubbles: Arc::new(Mutex::new(bubbles)),
            layout_thresholds,
            panel_threshold: config
                .panel_threshold
                .unwrap_or(MangaPanelDetector::RECOMMENDED_PANEL_THRESHOLD),
            bubble_threshold: config
                .bubble_threshold
                .unwrap_or(ComicTextBubbleDetector::RECOMMENDED_BUBBLE_THRESHOLD),
        })
    }

    async fn run(&self, input: &StageInput) -> Result<koharu_scene::Patch> {
        let image = input.require_page_image().await?;
        let (layout, panels, comic) = self.detect(image.clone()).await?;
        let converted;
        let rgb = match image.as_ref() {
            image::DynamicImage::ImageRgb8(rgb) => rgb,
            other => {
                converted = other.to_rgb8();
                &converted
            }
        };
        let detections = combine_detections(rgb, layout, &panels, &comic, self.bubble_threshold);
        build_patch(input, rgb, detections, &generation(PRODUCER, MODEL_ID)?).await
    }

    async fn detect(
        &self,
        image: Arc<image::DynamicImage>,
    ) -> Result<(
        KoharuLayoutDetections,
        Vec<MangaPanelDetection>,
        Vec<ComicTextBubbleDetection>,
    )> {
        let layout = self.layout.clone();
        let panels = self.panels.clone();
        let bubbles = self.bubbles.clone();
        let layout_thresholds = self.layout_thresholds;
        let panel_threshold = self.panel_threshold;
        let bubble_threshold = self.bubble_threshold;
        tokio_rayon::spawn(move || {
            let layout_out = layout
                .lock()
                .map_err(|_| anyhow!("layout model lock is poisoned"))?
                .inference(&image, layout_thresholds)?;
            let panel_out = panels
                .lock()
                .map_err(|_| anyhow!("panel model lock is poisoned"))?
                .inference(&image, panel_threshold)?;
            let comic_out = bubbles
                .lock()
                .map_err(|_| anyhow!("bubble model lock is poisoned"))?
                .inference(&image, bubble_threshold)?;
            Ok((layout_out, panel_out, comic_out))
        })
        .await
    }
}

/// Combines `koharu-layout-3` text/onomatopoeia detections, `manga-panel-rfdetr`
/// panel boxes, and `ogkalu` bubble boxes refined with the deterministic classical
/// interior flood-fill + convex-hull refiner.
fn combine_detections(
    image: &RgbImage,
    layout: KoharuLayoutDetections,
    panels: &[MangaPanelDetection],
    comic: &[ComicTextBubbleDetection],
    bubble_threshold: f32,
) -> Vec<KoharuLayoutDetection> {
    let page = [
        0.0,
        0.0,
        layout.image_width as f32,
        layout.image_height as f32,
    ];
    let mut combined: Vec<KoharuLayoutDetection> = layout
        .detections
        .into_iter()
        .filter(|d| intersection_area(d.bbox, page) > 0.0)
        .collect();

    for panel in panels {
        let bbox = clip_bounds(panel.bbox, page);
        if area(bbox) < 1.0 {
            continue;
        }
        // Panels only ever use axis-aligned bounding boxes (layout order & free-text widening).
        combined.push(KoharuLayoutDetection {
            label: "panel".to_owned(),
            score: panel.score,
            bbox,
            area: 0,
            mask: KoharuLayoutMask::default().into(),
            stroke_mask: None,
            outline_mask: None,
        });
    }

    let mut bubble_detections = Vec::new();
    for bubble in comic.iter().filter(|bubble| {
        bubble.label == ComicTextBubbleLabel::Bubble && bubble.score > bubble_threshold
    }) {
        let bbox = clip_bounds(bubble.bbox, page);
        if area(bbox) < 1.0 {
            continue;
        }
        let mask = classical_bubble_contour(image, bbox, &combined);
        bubble_detections.push(KoharuLayoutDetection {
            label: "bubble".to_owned(),
            score: bubble.score,
            bbox,
            area: mask.pixels.iter().filter(|value| **value != 0).count() as u32,
            mask: mask.into(),
            stroke_mask: None,
            outline_mask: None,
        });
    }
    combined.extend(bubble_detections);
    combined
}

/// Deterministic classical interior flood-fill + convex-hull bubble refiner
/// inside an `ogkalu` bubble box, matching `apexm7_pipeline.py::classical_bubble_contour`.
///
/// Recovers rectangular narration/caption box corners (`0.9745` mean IoU on
/// non-elliptical boxes, `0.9715` Western segm AP50, 100% flat-fill parity) while
/// falling back unconditionally to the inscribed ellipse + enclosed text convex
/// hull on translucent/textured or open-wall balloons.
fn classical_bubble_contour(
    image: &RgbImage,
    bbox: [f32; 4],
    detections: &[KoharuLayoutDetection],
) -> KoharuLayoutMask {
    let (img_w, img_h) = image.dimensions();
    let x0 = (bbox[0].floor().max(0.0) as u32).min(img_w);
    let y0 = (bbox[1].floor().max(0.0) as u32).min(img_h);
    let x1 = (bbox[2].ceil().max(0.0) as u32).min(img_w);
    let y1 = (bbox[3].ceil().max(0.0) as u32).min(img_h);
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw == 0 || bh == 0 {
        return KoharuLayoutMask::default();
    }

    let len = (bw * bh) as usize;
    let rx = (bw as f32 * 0.5).max(1e-6);
    let ry = (bh as f32 * 0.5).max(1e-6);
    let mut base = vec![0u8; len];
    let mut core = vec![false; len];
    let mut ell_count = 0usize;
    for ly in 0..bh {
        let dy = (ly as f32 + 0.5 - ry) / ry;
        let dy2 = dy * dy;
        let row = (ly * bw) as usize;
        for lx in 0..bw {
            let dx = (lx as f32 + 0.5 - rx) / rx;
            let r2 = dx * dx + dy2;
            if r2 <= 1.0 {
                base[row + lx as usize] = u8::MAX;
                ell_count += 1;
                if r2 <= CLASSICAL_BUBBLE_CORE_RADIUS_SQ {
                    core[row + lx as usize] = true;
                }
            }
        }
    }

    // Stamp any overlapping text ink masks directly into the local [x0..x1, y0..y1] crop.
    let mut text_crop_img = GrayImage::new(bw, bh);
    for text in detections.iter().filter(|d| d.label == "text") {
        let m = &text.mask;
        if m.width > 0
            && m.height > 0
            && m.x < x1
            && m.x.saturating_add(m.width) > x0
            && m.y < y1
            && m.y.saturating_add(m.height) > y0
        {
            stamp_mask(&mut text_crop_img, m, x0, y0);
        }
    }
    let mut has_text_ink = false;
    for (&t, dst) in text_crop_img.as_raw().iter().zip(base.iter_mut()) {
        if t != 0 {
            *dst = u8::MAX;
            has_text_ink = true;
        }
    }

    if bh < 12 || bw < 12 {
        return convex_hull_mask(x0, y0, bw, bh, &base);
    }

    let ink_dil = if has_text_ink {
        dilate(&text_crop_img, Norm::LInf, 1).into_raw()
    } else {
        vec![0u8; len]
    };

    let mut core_rgb = Vec::new();
    for ly in 0..bh {
        let row = (ly * bw) as usize;
        for lx in 0..bw {
            let idx = row + lx as usize;
            if core[idx] && ink_dil[idx] == 0 {
                core_rgb.push(image.get_pixel(x0 + lx, y0 + ly).0);
            }
        }
    }
    if core_rgb.len() < 16 {
        return convex_hull_mask(x0, y0, bw, bh, &base);
    }

    let med: [f32; 3] = std::array::from_fn(|c| {
        let mut ch: Vec<f32> = core_rgb.iter().map(|rgb| f32::from(rgb[c])).collect();
        percentile_linear(&mut ch, 50.0)
    });
    let mut dist_core: Vec<f32> = core_rgb
        .iter()
        .map(|&[r, g, b]| {
            (f32::from(r) - med[0])
                .abs()
                .max((f32::from(g) - med[1]).abs())
                .max((f32::from(b) - med[2]).abs())
        })
        .collect();
    let q75 = percentile_linear(&mut dist_core, 75.0);
    if q75 > CLASSICAL_BUBBLE_MAX_Q75 {
        return convex_hull_mask(x0, y0, bw, bh, &base);
    }

    let tol = CLASSICAL_BUBBLE_PAPER_TOL.max(q75 * 2.5 + 10.0);
    let mut passable = vec![false; len];
    let mut grown = vec![false; len];
    let mut queue = VecDeque::new();
    for ly in 0..bh {
        let row = (ly * bw) as usize;
        for lx in 0..bw {
            let idx = row + lx as usize;
            let [r, g, b] = image.get_pixel(x0 + lx, y0 + ly).0;
            let d = (f32::from(r) - med[0])
                .abs()
                .max((f32::from(g) - med[1]).abs())
                .max((f32::from(b) - med[2]).abs());
            let near_paper = d <= tol;
            passable[idx] = near_paper || ink_dil[idx] != 0;
            if core[idx] && near_paper {
                grown[idx] = true;
                queue.push_back((lx, ly));
            }
        }
    }
    if queue.is_empty() {
        return convex_hull_mask(x0, y0, bw, bh, &base);
    }

    // 4-connected BFS across passable pixels from core paper seeds.
    let mut grown_count = queue.len();
    while let Some((lx, ly)) = queue.pop_front() {
        let neighbours = [
            lx.checked_sub(1).map(|nx| (nx, ly)),
            (lx + 1 < bw).then_some((lx + 1, ly)),
            ly.checked_sub(1).map(|ny| (lx, ny)),
            (ly + 1 < bh).then_some((lx, ly + 1)),
        ];
        for (nx, ny) in neighbours.into_iter().flatten() {
            let nidx = (ny * bw + nx) as usize;
            if passable[nidx] && !grown[nidx] {
                grown[nidx] = true;
                grown_count += 1;
                queue.push_back((nx, ny));
            }
        }
    }

    let mut border_grown = 0usize;
    for lx in 0..bw {
        border_grown += usize::from(grown[lx as usize]);
        border_grown += usize::from(grown[((bh - 1) * bw + lx) as usize]);
    }
    for ly in 0..bh {
        border_grown += usize::from(grown[(ly * bw) as usize]);
        border_grown += usize::from(grown[(ly * bw + bw - 1) as usize]);
    }
    let border_total = 2 * (bw as usize + bh as usize);
    let border_touch = border_grown as f32 / border_total as f32;
    if border_touch > CLASSICAL_BUBBLE_MAX_BORDER_TOUCH
        || (grown_count as f32) < CLASSICAL_BUBBLE_MIN_GROWN_ELLIPSE_SHARE * ell_count as f32
    {
        return convex_hull_mask(x0, y0, bw, bh, &base);
    }

    for (dst, &g) in base.iter_mut().zip(&grown) {
        if g {
            *dst = u8::MAX;
        }
    }
    convex_hull_mask(x0, y0, bw, bh, &base)
}

fn percentile_linear(values: &mut [f32], q: f32) -> f32 {
    values.sort_unstable_by(f32::total_cmp);
    let n = values.len();
    if n == 1 {
        return values[0];
    }
    let pos = (q / 100.0) * (n - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - lo as f32;
    values[lo] * (1.0 - frac) + values[hi] * frac
}

/// Computes the exact convex hull of all foreground pixels in `pixels` (`bw x bh`)
/// directly from per-row leftmost/rightmost foreground extrema (no contour tracing
/// or padded `GrayImage` copies).
fn mask_convex_hull(bw: u32, bh: u32, pixels: &[u8]) -> Vec<ImgPoint<i32>> {
    if bw == 0 || bh == 0 || pixels.len() != (bw * bh) as usize {
        return Vec::new();
    }
    let mut extrema = Vec::new();
    for (y, row) in pixels.chunks_exact(bw as usize).enumerate() {
        if let Some(first) = row.iter().position(|&v| v != 0) {
            let last = row.iter().rposition(|&v| v != 0).unwrap();
            extrema.push(ImgPoint::new(first as i32, y as i32));
            if last != first {
                extrema.push(ImgPoint::new(last as i32, y as i32));
            }
        }
    }
    convex_hull(extrema)
}

/// Fills the convex hull of foreground pixels in `pixels` (`bw x bh`) cleanly.
fn convex_hull_mask(x: u32, y: u32, bw: u32, bh: u32, pixels: &[u8]) -> KoharuLayoutMask {
    let hull = mask_convex_hull(bw, bh, pixels);
    if hull.len() < 3 {
        return KoharuLayoutMask {
            x,
            y,
            width: bw,
            height: bh,
            pixels: pixels.to_vec(),
        };
    }

    // Exact scanline fill of the convex hull polygon in local [0..bw, 0..bh] coords.
    let vertices: Vec<(f32, f32)> = hull.into_iter().map(|p| (p.x as f32, p.y as f32)).collect();
    let mut filled = vec![0u8; (bw * bh) as usize];
    for ly in 0..bh {
        let yf = ly as f32;
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let n = vertices.len();
        for i in 0..n {
            let (x1, y1) = vertices[i];
            let (x2, y2) = vertices[(i + 1) % n];
            if (y1 - y2).abs() < 1e-6 {
                if (yf - y1).abs() < 0.5 {
                    min_x = min_x.min(x1).min(x2);
                    max_x = max_x.max(x1).max(x2);
                }
            } else if (yf >= y1.min(y2)) && (yf <= y1.max(y2)) {
                let t = (yf - y1) / (y2 - y1);
                let xi = x1 + t * (x2 - x1);
                min_x = min_x.min(xi);
                max_x = max_x.max(xi);
            }
        }
        if min_x <= max_x {
            let start = (min_x.floor().max(0.0) as u32).min(bw.saturating_sub(1));
            let end = (max_x.ceil().max(0.0) as u32).min(bw.saturating_sub(1));
            let row = (ly * bw) as usize;
            filled[row + start as usize..=row + end as usize].fill(u8::MAX);
        }
    }
    KoharuLayoutMask {
        x,
        y,
        width: bw,
        height: bh,
        pixels: filled,
    }
}

fn clip_bounds(bounds: [f32; 4], page: [f32; 4]) -> [f32; 4] {
    [
        bounds[0].clamp(page[0], page[2]),
        bounds[1].clamp(page[1], page[3]),
        bounds[2].clamp(page[0], page[2]),
        bounds[3].clamp(page[1], page[3]),
    ]
}

fn covering_pixels([left, top, right, bottom]: [f64; 4]) -> [u32; 4] {
    [
        left.floor() as u32,
        top.floor() as u32,
        right.ceil() as u32,
        bottom.ceil() as u32,
    ]
}

fn scope_pixels(scope: crate::Bounds) -> [u32; 4] {
    covering_pixels([
        scope.x,
        scope.y,
        scope.x + scope.width,
        scope.y + scope.height,
    ])
}

fn clip_mask(mask: &KoharuLayoutMask, bounds: [u32; 4]) -> KoharuLayoutMask {
    let left = bounds[0].max(mask.x);
    let top = bounds[1].max(mask.y);
    let right = bounds[2].min(mask.x + mask.width);
    let bottom = bounds[3].min(mask.y + mask.height);
    if left >= right || top >= bottom {
        return KoharuLayoutMask {
            x: left,
            y: top,
            width: 0,
            height: 0,
            pixels: Vec::new(),
        };
    }
    let pixels = (top..bottom)
        .flat_map(|y| {
            let row = ((y - mask.y) * mask.width) as usize;
            mask.pixels[row + (left - mask.x) as usize..row + (right - mask.x) as usize]
                .iter()
                .copied()
        })
        .collect();
    KoharuLayoutMask {
        x: left,
        y: top,
        width: right - left,
        height: bottom - top,
        pixels,
    }
}

enum RegionOutput {
    Bubble(EntityId),
    TextLayer(EntityId),
    Other,
}

#[derive(Clone, Copy)]
struct ImageSize {
    width: u32,
    height: u32,
}

async fn build_patch(
    input: &StageInput,
    image: &RgbImage,
    detections: Vec<KoharuLayoutDetection>,
    generation: &Generation,
) -> Result<koharu_scene::Patch> {
    let page = input.page;
    let mut edit = input.scene.edit_as(generation.clone());
    edit.observe_subtree(page)?;
    write_page(input, &mut edit, page, image, detections, generation)
        .await
        .context("failed to write detection output")?;
    finish(edit)
}

fn remove_previous_regions(
    input: &StageInput,
    edit: &mut koharu_scene::Edit,
    generation: &Generation,
) -> Result<Vec<(EntityId, [f32; 4])>> {
    let scene = &input.scene;
    let mut remove = BTreeSet::new();
    let mut balloons = Vec::new();
    for entity in scene.descendants(input.page)? {
        let Some(region) = entity.component::<Region>()? else {
            continue;
        };
        let owned = entity.component::<EntityOrigin>()?.is_some_and(|origin| {
            matches!(origin.origin, Origin::Generated(ref owner) if owner.producer == generation.producer)
        });
        if !owned
            || entity
                .component::<OcrAnalysis>()?
                .is_some_and(|analysis| analysis.origin == Origin::User)
        {
            continue;
        }
        let id = entity.id();
        if input.contains_entity(id)? {
            remove.insert(id);
        }
        if input.region.is_some() && region.kind == BubbleRegion::kind() {
            balloons.push(id);
        }
    }

    let mut preserved = Vec::new();
    for id in balloons {
        if remove.contains(&id) && !balloon_has_preserved_text(input, id, &remove)? {
            continue;
        }
        remove.remove(&id);
        let geometry = scene.analysis_region(id)?.geometry()?;
        preserved.push((id, balloon_bounds(&geometry)));
    }
    for id in remove {
        edit.remove_entity(id, RemovePolicy::Cascade)?;
    }
    Ok(preserved)
}

fn balloon_has_preserved_text(
    input: &StageInput,
    balloon: EntityId,
    remove: &BTreeSet<EntityId>,
) -> Result<bool> {
    let scene = &input.scene;
    if scene
        .relations_to_as::<Inside>(balloon)
        .any(|inside| !remove.contains(&inside.value().source))
    {
        return Ok(true);
    }
    // A layer can flow into a balloon independently of its source region's Inside relation.
    for flow in scene.relations_to_as::<FlowsIn>(balloon) {
        let layer = flow.value().source;
        if let Some(frame) = scene.component::<Geometry>(layer)?
            && input
                .region
                .is_some_and(|selection| !selection.intersects(&frame))
        {
            return Ok(true);
        }
        if scene
            .text_layer(layer)?
            .content()?
            .source_region()?
            .is_none_or(|region| !remove.contains(&region.id()))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn balloon_bounds(geometry: &Geometry) -> [f32; 4] {
    let (left, top, right, bottom) =
        crate::scope::geometry_extents(geometry).expect("balloon geometry has vertices");
    [left, top, right, bottom].map(|v| v as f32)
}

async fn write_page(
    input: &StageInput,
    edit: &mut koharu_scene::Edit,
    page: EntityId,
    image: &RgbImage,
    detections: Vec<KoharuLayoutDetection>,
    generation: &Generation,
) -> Result<()> {
    let mut replay = postprocess_page(image, detections, input.region);
    write_regions(input, edit, &replay, generation).context("failed to write detected regions")?;
    let mask = &mut replay.page_text_mask;
    if let Some(bounds) = input.region {
        preserve_mask_outside_region(input, page, "text-mask", bounds, mask).await?;
    }
    edit.set_asset(
        page,
        &AssetRole::new("text-mask")?,
        mask_asset(mask.as_raw(), mask.width(), mask.height(), None)?,
    )?;
    edit.remove_asset(page, &AssetRole::new("bubble-mask")?)?;
    Ok(())
}

fn postprocess_page(
    image: &RgbImage,
    mut detections: Vec<KoharuLayoutDetection>,
    selection: Option<crate::Bounds>,
) -> ReplayedDetectionPage {
    non_maximum_suppression(&mut detections, DUPLICATE_IOU);
    // A text block can join two balloon lobes even when only one lobe is in scope.
    merge_text_blocks(&mut detections);
    join_split_bubbles(&mut detections);
    suppress_nested_bubbles(&mut detections);
    if let Some(region) = selection {
        detections.retain(|detection| intersects(detection.bbox, region));
    }
    let layout = layout_order(&detections);
    let inferred = layout
        .par_iter()
        .map(|item| {
            let detection = &detections[item.index];
            (detection.label == "text")
                .then(|| infer_typography(image, detection))
                .flatten()
        })
        .collect();
    let size = ImageSize {
        width: image.width(),
        height: image.height(),
    };
    let page_text_mask = mask_for(&detections, "text", size);
    ReplayedDetectionPage {
        detections,
        layout,
        inferred,
        page_text_mask,
    }
}

fn write_regions(
    input: &StageInput,
    edit: &mut koharu_scene::Edit,
    replay: &ReplayedDetectionPage,
    generation: &Generation,
) -> Result<()> {
    let mut preserved_balloons = remove_previous_regions(input, edit, generation)
        .context("failed to replace the previous detection regions")?;
    let snapshot = &input.scene;
    let page = input.page;
    let detections = &replay.detections;
    let text_group = snapshot.page(page)?.text_group()?;
    let managed_text_group = if let Some(group) = text_group {
        snapshot
            .component::<EntityOrigin>(group.id())?
            .is_some_and(|origin| origin.origin != Origin::User)
            .then_some(group.id())
    } else {
        None
    };
    let mut bubble_entities = vec![None; detections.len()];
    for (item, &inferred) in replay.layout.iter().zip(&replay.inferred) {
        let detection = &detections[item.index];
        let bubble = item
            .bubble
            .map(|index| bubble_entities[index].expect("balloon precedes its text"));
        match write_region(
            edit,
            input,
            detection,
            inferred,
            bubble,
            generation,
            &mut preserved_balloons,
        )
        .with_context(|| {
            format!(
                "failed to write {} detection {}",
                detection.label, item.index
            )
        })? {
            RegionOutput::Bubble(entity) => bubble_entities[item.index] = Some(entity),
            RegionOutput::TextLayer(layer) => {
                if let Some(group) = managed_text_group {
                    edit.move_entity(layer, Some(group), At::End)
                        .context("failed to place the detected text layer in its group")?;
                }
            }
            RegionOutput::Other => {}
        }
    }
    Ok(())
}

fn write_region(
    edit: &mut koharu_scene::Edit,
    input: &StageInput,
    detection: &KoharuLayoutDetection,
    inferred: Option<InferredTypography>,
    bubble: Option<EntityId>,
    generation: &Generation,
    preserved_balloons: &mut Vec<(EntityId, [f32; 4])>,
) -> Result<RegionOutput> {
    let page = input.page;
    let selection = input.region;
    let kind = region_kind(&detection.label)?;
    let geometry = if detection.label == "bubble" {
        let geometry =
            mask_geometry(&detection.mask).unwrap_or_else(|| rectangle_geometry(detection.bbox));
        if !preserved_balloons.is_empty() {
            let bounds = balloon_bounds(&geometry);
            let best = preserved_balloons
                .iter()
                .enumerate()
                .map(|(index, (_, existing))| (index, intersection_over_union(*existing, bounds)))
                .filter(|(_, overlap)| *overlap >= DUPLICATE_IOU)
                .max_by(|(_, left), (_, right)| left.total_cmp(right));
            if let Some((index, _)) = best {
                return Ok(RegionOutput::Bubble(
                    preserved_balloons.swap_remove(index).0,
                ));
            }
        }
        geometry
    } else if detection.label == "text" {
        let angle = inferred.map(|typography| typography.angle_degrees);
        let Some(geometry) = text_geometry(detection, angle, selection) else {
            return Ok(RegionOutput::Other);
        };
        geometry
    } else {
        rectangle_geometry(detection.bbox)
    };
    let entity = edit
        .add_entity(page, At::End)
        .context("failed to create a detected region")?;
    edit.set(entity, &geometry)
        .context("failed to set detected region geometry")?;
    edit.set(
        entity,
        &Region {
            origin: Origin::Generated(generation.clone()),
            kind: kind.clone(),
            label: Some(detection.label.clone()),
        },
    )
    .context("failed to set detected region metadata")?;
    edit.set(
        entity,
        &DetectionAnalysis {
            origin: Origin::Generated(generation.clone()),
            labels: vec![DetectionLabel {
                kind,
                confidence: detection.score,
            }],
        },
    )
    .context("failed to set detection analysis")?;
    if detection.label != "text" {
        return Ok(if detection.label == "bubble" {
            RegionOutput::Bubble(entity)
        } else {
            RegionOutput::Other
        });
    }

    let clipped = selection.map(|bounds| clip_mask(&detection.mask, scope_pixels(bounds)));
    let mask = clipped.as_ref().unwrap_or(&detection.mask);
    // A fully occluded text still owns an explicit empty mask. PNG has no
    // zero-sized image, so encode a single transparent-to-cleanup pixel.
    let asset = if mask.width == 0 || mask.height == 0 {
        mask_asset(
            &[0],
            1,
            1,
            Some([detection.bbox[0] as u32, detection.bbox[1] as u32]),
        )?
    } else {
        mask_asset(
            &mask.pixels,
            mask.width,
            mask.height,
            Some([mask.x, mask.y]),
        )?
    };
    edit.set_asset(entity, &AssetRole::new(GLYPH_MASK)?, asset)?;
    if let Some(typography) = inferred {
        edit.set(
            entity,
            &OcrAnalysis {
                origin: Origin::Generated(generation.clone()),
                direction: if typography.writing_mode == WritingMode::Vertical {
                    TextDirection::Vertical
                } else {
                    TextDirection::Horizontal
                },
                confidence: None,
                line_boundaries: Vec::new(),
            },
        )?;
    }
    let content = edit.add_text_content(page, At::End)?;
    let layer = edit.add_text_layer(
        page,
        At::End,
        content,
        &TextLayout {
            origin: Origin::Generated(generation.clone()),
            kind: TextLayoutKind::Paragraph,
            angle_degrees: None,
        },
    )?;
    edit.set(
        layer,
        &Typography {
            origin: Origin::Generated(generation.clone()),
            preferred_font: None,
            font_weight: None,
            font_style: None,
            size: inferred.map(|value| value.size),
            auto_fit: true,
            color: inferred.map(|value| [value.color[0], value.color[1], value.color[2], u8::MAX]),
            stroke_color: inferred
                .and_then(|value| value.stroke_color)
                .map(|color| [color[0], color[1], color[2], u8::MAX]),
            stroke_width: inferred.and_then(|value| value.stroke_width),
            alignment: None,
            writing_mode: inferred.map(|value| value.writing_mode),
            extensions: Default::default(),
        },
    )
    .context("failed to set detected typography")?;
    edit.relate::<RecognizedFrom>(content, entity)
        .context("failed to associate detected text content with its region")?;

    let role = if let Some(bubble) = bubble {
        edit.relate::<Inside>(entity, bubble)?;
        edit.relate::<FlowsIn>(layer, bubble)?;
        "dev.koharu.text.dialogue"
    } else {
        edit.relate::<FitsTo>(layer, entity)?;
        "dev.koharu.text.free-text"
    };
    edit.set(
        content,
        &TextRole {
            origin: Origin::Generated(generation.clone()),
            role: role.to_owned(),
        },
    )?;
    Ok(RegionOutput::TextLayer(layer))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InferredTypography {
    pub size: f32,
    pub color: [u8; 3],
    pub paper_color: [u8; 3],
    pub stroke_color: Option<[u8; 3]>,
    pub stroke_width: Option<f32>,
    pub angle_degrees: f32,
    pub writing_mode: WritingMode,
}

fn infer_typography(
    image: &RgbImage,
    detection: &KoharuLayoutDetection,
) -> Option<InferredTypography> {
    let measured = detection.mask.typography(
        image,
        detection.stroke_mask.as_deref(),
        detection.outline_mask.as_deref(),
    )?;
    let paper_color = measured.paper.unwrap_or([u8::MAX; 3]);
    let raw_ink = measured.ink.unwrap_or([0; 3]);
    let color = normalize_text_color(raw_ink);
    let outline = measured.outline.filter(|outline| {
        normalize_text_color(outline.color) != color
            && !color_lies_between(outline.color, raw_ink, paper_color)
    });
    Some(InferredTypography {
        size: measured.size,
        color,
        paper_color,
        stroke_color: outline.map(|o| normalize_text_color(o.color)),
        stroke_width: outline.map(|o| o.width),
        angle_degrees: measured.tilt,
        writing_mode: if measured.vertical {
            WritingMode::Vertical
        } else {
            WritingMode::Horizontal
        },
    })
}

fn color_lies_between(candidate: [u8; 3], start: [u8; 3], end: [u8; 3]) -> bool {
    let start = start.map(f64::from);
    let end = end.map(f64::from);
    let candidate = candidate.map(f64::from);
    let direction = std::array::from_fn::<_, 3, _>(|channel| end[channel] - start[channel]);
    let length_squared = direction.iter().map(|value| value * value).sum::<f64>();
    if length_squared <= f64::EPSILON {
        return false;
    }
    let projection = candidate
        .iter()
        .zip(start)
        .zip(direction)
        .map(|((&candidate, start), direction)| (candidate - start) * direction)
        .sum::<f64>()
        / length_squared;
    if !(0.0..=1.0).contains(&projection) {
        return false;
    }
    candidate
        .iter()
        .zip(start)
        .zip(direction)
        .map(|((&candidate, start), direction)| {
            let difference = candidate - (start + direction * projection);
            difference * difference
        })
        .sum::<f64>()
        <= 24.0_f64.powi(2) * 3.0
}

fn normalize_text_color(color: [u8; 3]) -> [u8; 3] {
    if color.into_iter().max().unwrap() <= COLOR_SNAP_DARK {
        [0, 0, 0]
    } else if color.into_iter().min().unwrap() >= COLOR_SNAP_LIGHT {
        [u8::MAX; 3]
    } else {
        color
    }
}

/// Clips a polygon against the four sides of the rectangle. An edge or
/// corner touching the rectangle on its own has no area to recognize.
pub(super) fn clip_polygon(points: &[Point], bounds: crate::Bounds) -> Option<Cow<'_, [Point]>> {
    let mut polygon = Cow::Borrowed(points);
    for (vertical, edge, lower) in [
        (true, bounds.x, true),
        (true, bounds.x + bounds.width, false),
        (false, bounds.y, true),
        (false, bounds.y + bounds.height, false),
    ] {
        let distance = |p: Point| {
            let coordinate = if vertical { p.x } else { p.y };
            if lower {
                coordinate - edge
            } else {
                edge - coordinate
            }
        };
        if polygon.iter().all(|&p| distance(p) >= 0.0) {
            continue;
        }
        let mut clipped = Vec::new();
        let mut previous = *polygon.last()?;
        for &current in polygon.iter() {
            let (a, b) = (distance(previous), distance(current));
            if (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0) {
                let t = a / (a - b);
                clipped.push(if vertical {
                    Point {
                        x: edge,
                        y: previous.y + t * (current.y - previous.y),
                    }
                } else {
                    Point {
                        x: previous.x + t * (current.x - previous.x),
                        y: edge,
                    }
                });
            }
            if b >= 0.0 {
                clipped.push(current);
            }
            previous = current;
        }
        polygon = Cow::Owned(clipped);
    }
    let origin = polygon.first()?;
    let twice_area: f64 = polygon
        .windows(2)
        .map(|pair| {
            let [a, b] = [pair[0], pair[1]];
            (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x)
        })
        .sum();
    (twice_area.abs() > 0.0).then_some(polygon)
}

fn rectangle_geometry([left, top, right, bottom]: [f32; 4]) -> Geometry {
    Geometry::rectangle(
        f64::from(left),
        f64::from(top),
        f64::from((right - left).max(1.0)),
        f64::from((bottom - top).max(1.0)),
    )
}

pub(super) fn rotated_rectangle_geometry(
    detection: &KoharuLayoutDetection,
    angle_degrees: f32,
) -> Geometry {
    let mask = &detection.mask;
    let mut rows = mask
        .pixels
        .chunks_exact(mask.width.max(1) as usize)
        .enumerate()
        .filter_map(|(row, pixels)| {
            let first = pixels.iter().position(|p| *p != 0)?;
            let last = pixels.iter().rposition(|p| *p != 0).unwrap();
            let x = f64::from(mask.x);
            let y = f64::from(mask.y) + row as f64;
            Some([x + first as f64, y, x + last as f64 + 1., y + 1.])
        })
        .peekable();
    let fallback = rows
        .peek()
        .is_none()
        .then_some(detection.bbox.map(f64::from));
    let corners = rows.chain(fallback).flat_map(|[left, top, right, bottom]| {
        [(left, top), (right, top), (right, bottom), (left, bottom)]
    });
    oriented_rectangle(corners, angle_degrees)
}

pub(super) fn text_geometry(
    detection: &KoharuLayoutDetection,
    angle_degrees: Option<f32>,
    selection: Option<crate::Bounds>,
) -> Option<Geometry> {
    let mut geometry = angle_degrees.map_or_else(
        || rectangle_geometry(detection.bbox),
        |angle| rotated_rectangle_geometry(detection, angle),
    );
    let Some(selection) = selection else {
        return Some(geometry);
    };
    let angle = angle_degrees.unwrap_or(0.0);
    if angle == 0.0 {
        for point in &mut geometry.points {
            point.x = point.x.clamp(selection.x, selection.x + selection.width);
            point.y = point.y.clamp(selection.y, selection.y + selection.height);
        }
        let (first, opposite) = (geometry.points[0], geometry.points[2]);
        return (first.x < opposite.x && first.y < opposite.y).then_some(geometry);
    }
    let Cow::Owned(clipped) = clip_polygon(&geometry.points, selection)? else {
        return Some(geometry);
    };
    let count = clipped.len() as f64;
    let cx = clipped.iter().map(|p| p.x).sum::<f64>() / count;
    let cy = clipped.iter().map(|p| p.y).sum::<f64>() / count;
    let mut frame = oriented_rectangle(clipped.into_iter().map(|p| (p.x, p.y)), angle);
    let (left, top, right, bottom) = crate::scope::geometry_extents(&frame)?;
    let (x1, y1) = (
        selection.x + selection.width,
        selection.y + selection.height,
    );
    let scale = 1.0_f64
        .min((cx - selection.x) / (cx - left))
        .min((cy - selection.y) / (cy - top))
        .min((x1 - cx) / (right - cx))
        .min((y1 - cy) / (bottom - cy));
    for p in &mut frame.points {
        p.x = (cx + scale * (p.x - cx)).clamp(selection.x, x1);
        p.y = (cy + scale * (p.y - cy)).clamp(selection.y, y1);
    }
    Some(frame)
}

fn oriented_rectangle(points: impl Iterator<Item = (f64, f64)>, angle_degrees: f32) -> Geometry {
    let (sin, cos) = f64::from(angle_degrees).to_radians().sin_cos();
    let (mut u0, mut v0, mut u1, mut v1) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for (x, y) in points {
        let (u, v) = (x * cos + y * sin, y * cos - x * sin);
        u0 = u0.min(u);
        v0 = v0.min(v);
        u1 = u1.max(u);
        v1 = v1.max(v);
    }
    Geometry {
        origin: Origin::User,
        points: [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            .map(|(u, v)| Point {
                x: u * cos - v * sin,
                y: u * sin + v * cos,
            })
            .into(),
    }
}

fn mask_geometry(mask: &KoharuLayoutMask) -> Option<Geometry> {
    let points = mask_convex_hull(mask.width, mask.height, &mask.pixels)
        .into_iter()
        .map(|point| Point {
            x: f64::from(point.x) + f64::from(mask.x),
            y: f64::from(point.y) + f64::from(mask.y),
        })
        .collect::<Vec<_>>();
    (points.len() >= 3).then_some(Geometry {
        origin: Origin::User,
        points,
    })
}

fn mask_asset(
    pixels: &[u8],
    width: u32,
    height: u32,
    origin: Option<[u32; 2]>,
) -> Result<AssetInput> {
    let mut bytes = Vec::new();
    PngEncoder::new_with_quality(&mut bytes, CompressionType::Fast, FilterType::NoFilter)
        .write_image(pixels, width, height, ExtendedColorType::L8)?;
    let attributes = origin
        .map(|[x, y]| {
            BTreeMap::from([
                ("x".to_owned(), x.to_string()),
                ("y".to_owned(), y.to_string()),
            ])
        })
        .unwrap_or_default();
    Ok(AssetInput::new(
        bytes,
        "image/png",
        AssetMetadata {
            width: Some(width),
            height: Some(height),
            attributes,
        },
    ))
}

async fn preserve_mask_outside_region(
    input: &StageInput,
    page: EntityId,
    role: &str,
    bounds: crate::Bounds,
    mask: &mut GrayImage,
) -> Result<()> {
    let previous = input
        .images
        .get(&input.scene, page, role)
        .await?
        .map(|image| image.to_luma8());
    if previous
        .as_ref()
        .is_some_and(|image| image.dimensions() != mask.dimensions())
    {
        bail!("existing {role} dimensions do not match page {page}");
    }
    let [left, top, right, bottom] = scope_pixels(bounds);
    for (x, y, pixel) in mask.enumerate_pixels_mut() {
        if x < left || y < top || x >= right || y >= bottom {
            *pixel = previous
                .as_ref()
                .map_or(Luma([0]), |image| *image.get_pixel(x, y));
        }
    }
    Ok(())
}

fn region_kind(label: &str) -> Result<RegionKind> {
    RegionKind::new(match label {
        "text" => TextRegion::KIND,
        "bubble" => BubbleRegion::KIND,
        "panel" => PanelRegion::KIND,
        _ => "dev.koharu.region.unknown",
    })
    .map_err(Into::into)
}

fn mask_for(detections: &[KoharuLayoutDetection], label: &str, size: ImageSize) -> GrayImage {
    let mut mask = GrayImage::new(size.width, size.height);
    for detection in detections.iter().filter(|value| value.label == label) {
        stamp_mask(&mut mask, &detection.mask, 0, 0);
    }
    mask
}

fn valid_mask(mask: &KoharuLayoutMask) -> bool {
    mask.width
        .checked_mul(mask.height)
        .and_then(|count| usize::try_from(count).ok())
        == Some(mask.pixels.len())
}

fn stamp_mask(target: &mut GrayImage, mask: &KoharuLayoutMask, origin_x: u32, origin_y: u32) {
    if !valid_mask(mask) {
        return;
    }
    for local_y in 0..mask.height {
        let Some(page_y) = mask.y.checked_add(local_y) else {
            continue;
        };
        let Some(target_y) = page_y.checked_sub(origin_y) else {
            continue;
        };
        if target_y >= target.height() {
            continue;
        }
        let row = local_y as usize * mask.width as usize;
        for local_x in 0..mask.width {
            let Some(page_x) = mask.x.checked_add(local_x) else {
                continue;
            };
            let Some(target_x) = page_x.checked_sub(origin_x) else {
                continue;
            };
            if target_x < target.width() && mask.pixels[row + local_x as usize] != 0 {
                target.put_pixel(target_x, target_y, Luma([u8::MAX]));
            }
        }
    }
}

fn union_bounds(left: [u32; 4], right: [u32; 4]) -> [u32; 4] {
    [
        left[0].min(right[0]),
        left[1].min(right[1]),
        left[2].max(right[2]),
        left[3].max(right[3]),
    ]
}

fn intersects([left, top, right, bottom]: [f32; 4], region: crate::Bounds) -> bool {
    f64::from(left) < region.x + region.width
        && f64::from(right) > region.x
        && f64::from(top) < region.y + region.height
        && f64::from(bottom) > region.y
}

fn detection_order(left: &KoharuLayoutDetection, right: &KoharuLayoutDetection) -> Ordering {
    left.bbox[1]
        .total_cmp(&right.bbox[1])
        .then_with(|| right.bbox[0].total_cmp(&left.bbox[0]))
        .then_with(|| left.label.cmp(&right.label))
}

fn non_maximum_suppression(detections: &mut Vec<KoharuLayoutDetection>, threshold: f32) {
    detections.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| detection_order(left, right))
    });
    let mut kept = Vec::with_capacity(detections.len());
    for detection in detections.drain(..) {
        // Text overlaps are resolved by merging their boxes and masks.
        let suppressed = detection.label != "text"
            && kept.iter().any(|existing: &KoharuLayoutDetection| {
                existing.label == detection.label
                    && intersection_over_union(existing.bbox, detection.bbox) >= threshold
            });
        if !suppressed {
            kept.push(detection);
        }
    }
    *detections = kept;
}

fn merge_text_blocks(detections: &mut Vec<KoharuLayoutDetection>) {
    let texts = indices_with_label(detections, "text");
    let bubbles = indices_with_label(detections, "bubble")
        .into_iter()
        .map(|index| (index, foreground_mask(&detections[index].mask)))
        .collect::<Vec<_>>();
    let container = texts
        .iter()
        .map(|&index| {
            let text = &detections[index];
            let text_mask = MaskWindow::new(&text.mask, text.bbox);
            bubbles
                .iter()
                .map(|&(bubble, mask)| {
                    let share = match (mask, text_mask.as_ref()) {
                        (Some(mask), Some(text)) => mask_containment(mask, text),
                        _ => containment(detections[bubble].bbox, text.bbox),
                    };
                    (bubble, share)
                })
                .filter(|&(_, share)| share >= MERGE_CONTAINER_CONTAINMENT_THRESHOLD)
                .max_by(|&(left, left_share), &(right, right_share)| {
                    left_share.total_cmp(&right_share).then_with(|| {
                        area(detections[right].bbox).total_cmp(&area(detections[left].bbox))
                    })
                })
                .map(|(bubble, _)| bubble)
        })
        .collect::<Vec<_>>();
    let mut parent = (0..texts.len()).collect::<Vec<_>>();
    fn root(parent: &mut [usize], mut index: usize) -> usize {
        while parent[index] != index {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        index
    }
    for first in 0..texts.len() {
        for second in first + 1..texts.len() {
            let (first_bounds, second_bounds) = (
                detections[texts[first]].bbox,
                detections[texts[second]].bbox,
            );
            let same_text_allowed = match (container[first], container[second]) {
                (Some(a), Some(b)) if a != b => {
                    let (ba, bb) = (detections[a].bbox, detections[b].bbox);
                    containment(ba, bb) >= 0.5 || containment(bb, ba) >= 0.5
                }
                _ => true,
            };
            if (same_text_allowed && same_text(first_bounds, second_bounds))
                || (container[first] == container[second]
                    && neighbouring_lines(first_bounds, second_bounds))
            {
                let (first, second) = (root(&mut parent, first), root(&mut parent, second));
                parent[second] = first;
            }
        }
    }
    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    for (index, &text) in texts.iter().enumerate() {
        groups
            .entry(root(&mut parent, index))
            .or_default()
            .push(text);
    }
    let groups = groups
        .into_values()
        .filter(|group| group.len() > 1)
        .collect::<Vec<_>>();
    replace_with_unions(detections, &groups);
}

fn join_split_bubbles(detections: &mut Vec<KoharuLayoutDetection>) {
    let bubbles = indices_with_label(detections, "bubble");
    let bubble_masks = bubbles
        .iter()
        .filter_map(|&bubble| foreground_mask(&detections[bubble].mask))
        .collect::<Vec<_>>();
    let mut used = vec![false; detections.len()];
    let mut groups = Vec::new();
    for text in indices_with_label(detections, "text") {
        let text = &detections[text];
        let Some(text_mask) = MaskWindow::new(&text.mask, text.bbox) else {
            continue;
        };
        let contains =
            |bubble| mask_containment(bubble, &text_mask) >= DIALOGUE_MASK_CONTAINMENT_THRESHOLD;
        if bubble_masks.iter().copied().any(contains) {
            continue;
        }
        let parts = bubbles
            .iter()
            .copied()
            .filter(|&bubble| {
                !used[bubble]
                    && containment(detections[bubble].bbox, text.bbox) >= SPLIT_BUBBLE_MIN_SHARE
            })
            .collect::<Vec<_>>();
        if parts.len() < 2 {
            continue;
        }
        let union = union_detection(detections, &parts);
        if !contains(&union.mask) {
            continue;
        }
        for &part in &parts {
            used[part] = true;
        }
        groups.push(parts);
    }
    replace_with_unions(detections, &groups);
}

fn suppress_nested_bubbles(detections: &mut Vec<KoharuLayoutDetection>) {
    const NESTED_CONTAINMENT: f32 = 0.85;
    let bubbles = indices_with_label(detections, "bubble");
    if bubbles.len() < 2 {
        return;
    }
    let text_masks: Vec<(usize, MaskWindow<'_>)> = indices_with_label(detections, "text")
        .into_iter()
        .filter_map(|i| MaskWindow::new(&detections[i].mask, detections[i].bbox).map(|m| (i, m)))
        .collect();
    let bubble_texts = |bubble: usize| -> Vec<usize> {
        let Some(mask) = foreground_mask(&detections[bubble].mask) else {
            return Vec::new();
        };
        text_masks
            .iter()
            .filter(|(_, text)| mask_containment(mask, text) >= DIALOGUE_MASK_CONTAINMENT_THRESHOLD)
            .map(|&(i, _)| i)
            .collect()
    };
    let ellipse_nested = |outer_bbox: [f32; 4], inner_bbox: [f32; 4]| -> bool {
        let orx = (outer_bbox[2] - outer_bbox[0]) * 0.5;
        let ory = (outer_bbox[3] - outer_bbox[1]) * 0.5;
        let irx = (inner_bbox[2] - inner_bbox[0]) * 0.5;
        let iry = (inner_bbox[3] - inner_bbox[1]) * 0.5;
        if orx <= 0.0 || ory <= 0.0 || irx <= 0.0 || iry <= 0.0 {
            return false;
        }
        let (ocx, ocy) = (outer_bbox[0] + orx, outer_bbox[1] + ory);
        let (icx, icy) = (inner_bbox[0] + irx, inner_bbox[1] + iry);
        let x0 = inner_bbox[0].floor() as i32;
        let y0 = inner_bbox[1].floor() as i32;
        let x1 = inner_bbox[2].ceil() as i32;
        let y1 = inner_bbox[3].ceil() as i32;
        let mut total = 0usize;
        let mut covered = 0usize;
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            let idy = (py - icy) / iry;
            let ody = (py - ocy) / ory;
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let idx = (px - icx) / irx;
                if idx * idx + idy * idy > 1.0 {
                    continue;
                }
                total += 1;
                let odx = (px - ocx) / orx;
                if odx * odx + ody * ody <= 1.0 {
                    covered += 1;
                }
            }
        }
        total > 0 && covered as f32 / total as f32 >= NESTED_CONTAINMENT
    };
    let mut drop = vec![false; detections.len()];
    let mut ordered = bubbles.clone();
    ordered.sort_by(|&a, &b| area(detections[b].bbox).total_cmp(&area(detections[a].bbox)));
    for &outer in &ordered {
        if drop[outer] {
            continue;
        }
        let outer_mask = foreground_mask(&detections[outer].mask);
        let inners: Vec<usize> = bubbles
            .iter()
            .copied()
            .filter(|&inner| {
                inner != outer
                    && !drop[inner]
                    && area(detections[inner].bbox) < area(detections[outer].bbox)
                    && containment(detections[outer].bbox, detections[inner].bbox)
                        >= NESTED_CONTAINMENT
                    && ellipse_nested(detections[outer].bbox, detections[inner].bbox)
                    && match (
                        outer_mask,
                        MaskWindow::new(&detections[inner].mask, detections[inner].bbox),
                    ) {
                        (Some(outer_m), Some(inner_m)) => {
                            mask_containment(outer_m, &inner_m) >= NESTED_CONTAINMENT
                        }
                        _ => true,
                    }
            })
            .collect();
        if inners.is_empty() {
            continue;
        }
        let outer_texts: BTreeSet<usize> = bubble_texts(outer).into_iter().collect();
        let inner_text_sets: Vec<(usize, Vec<usize>)> = inners
            .iter()
            .map(|&inner| (inner, bubble_texts(inner)))
            .collect();
        let inner_texts: BTreeSet<usize> = inner_text_sets
            .iter()
            .flat_map(|(_, texts)| texts.iter().copied())
            .collect();
        let outer_only = outer_texts.iter().any(|t| !inner_texts.contains(t));
        if !outer_only && !inner_texts.is_empty() {
            drop[outer] = true;
        } else {
            for (inner, texts) in inner_text_sets {
                if !texts.is_empty() && texts.iter().all(|t| outer_texts.contains(t)) {
                    drop[inner] = true;
                }
            }
        }
    }
    if !drop.iter().any(|&d| d) {
        return;
    }
    let mut index = 0;
    detections.retain(|_| {
        index += 1;
        !drop[index - 1]
    });
}

fn replace_with_unions(detections: &mut Vec<KoharuLayoutDetection>, groups: &[Vec<usize>]) {
    let mut absorbed = vec![false; detections.len()];
    let mut merged = Vec::new();
    for group in groups {
        merged.push(union_detection(detections, group));
        for &index in group {
            absorbed[index] = true;
        }
    }
    let mut index = 0;
    detections.retain(|_| {
        index += 1;
        !absorbed[index - 1]
    });
    detections.extend(merged);
}

fn union_masks<'a>(
    masks: impl Iterator<Item = &'a KoharuLayoutMask> + Clone,
) -> Option<KoharuLayoutMask> {
    let [x, y, right, bottom] = masks
        .clone()
        .filter(|mask| mask.width != 0 && mask.height != 0)
        .map(|mask| [mask.x, mask.y, mask.x + mask.width, mask.y + mask.height])
        .reduce(union_bounds)?;
    let (width, height) = (right - x, bottom - y);
    let mut image = GrayImage::new(width, height);
    for mask in masks {
        stamp_mask(&mut image, mask, x, y);
    }
    Some(KoharuLayoutMask {
        x,
        y,
        width,
        height,
        pixels: image.into_raw(),
    })
}

fn union_detection(detections: &[KoharuLayoutDetection], group: &[usize]) -> KoharuLayoutDetection {
    let bbox = group
        .iter()
        .fold(detections[group[0]].bbox, |bounds, &index| {
            let value = detections[index].bbox;
            [
                bounds[0].min(value[0]),
                bounds[1].min(value[1]),
                bounds[2].max(value[2]),
                bounds[3].max(value[3]),
            ]
        });
    let mask =
        union_masks(group.iter().map(|&index| detections[index].mask.as_ref())).unwrap_or_default();
    let stroke_mask = union_masks(
        group
            .iter()
            .filter_map(|&index| detections[index].stroke_mask.as_deref()),
    )
    .map(Arc::new);
    let outline_mask = union_masks(
        group
            .iter()
            .filter_map(|&index| detections[index].outline_mask.as_deref()),
    )
    .map(Arc::new);
    let area = mask.pixels.iter().filter(|value| **value != 0).count() as u32;
    KoharuLayoutDetection {
        label: detections[group[0]].label.clone(),
        score: group
            .iter()
            .map(|&index| detections[index].score)
            .fold(0.0, f32::max),
        bbox,
        area,
        mask: mask.into(),
        stroke_mask,
        outline_mask,
    }
}

fn same_text(first: [f32; 4], second: [f32; 4]) -> bool {
    intersection_area(first, second) >= area(first).min(area(second)) * SAME_TEXT_MIN_CONTAINMENT
}

fn neighbouring_lines(first: [f32; 4], second: [f32; 4]) -> bool {
    let width = |bounds: [f32; 4]| bounds[2] - bounds[0];
    let height = |bounds: [f32; 4]| bounds[3] - bounds[1];
    let vertical = |bounds: [f32; 4]| height(bounds) > width(bounds);
    let (across, along) = match (vertical(first), vertical(second)) {
        (true, true) => (0, 1),
        (false, false) => (1, 0),
        _ => return false,
    };
    let line = (first[across + 2] - first[across]).min(second[across + 2] - second[across]);
    let gap = first[across].max(second[across]) - first[across + 2].min(second[across + 2]);
    let shared = first[along + 2].min(second[along + 2]) - first[along].max(second[along]);
    let shorter = (first[along + 2] - first[along]).min(second[along + 2] - second[along]);
    gap <= line * TEXT_BLOCK_GAP && shared >= shorter * NEIGHBOURING_LINE_MIN_SHARED
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutItem {
    pub index: usize,
    /// The glyph-mask parent, visited before this text so its scene ID is available.
    pub bubble: Option<usize>,
}

fn layout_order(detections: &[KoharuLayoutDetection]) -> Vec<LayoutItem> {
    let panels = indices_with_label(detections, "panel");
    let bubbles = indices_with_label(detections, "bubble")
        .into_iter()
        .filter_map(|index| foreground_mask(&detections[index].mask).map(|mask| (index, mask)))
        .collect::<Vec<_>>();
    let mut children = vec![Vec::new(); detections.len()];
    let mut roots = Vec::new();
    let mut other_regions = Vec::new();
    for (index, detection) in detections.iter().enumerate() {
        let bbox = detection.bbox;
        let parent = match detection.label.as_str() {
            "panel" => panels
                .iter()
                .copied()
                .filter(|&outer| {
                    let outer = detections[outer].bbox;
                    area(outer) > area(bbox) && containment(outer, bbox) >= 0.9
                })
                .min_by(|&a, &b| area(detections[a].bbox).total_cmp(&area(detections[b].bbox))),
            "text" => {
                let bubble_match = MaskWindow::new(&detection.mask, bbox).and_then(|text_mask| {
                    bubbles
                        .iter()
                        .map(|&(bubble, mask)| (bubble, mask_containment(mask, &text_mask)))
                        .filter(|&(_, share)| share >= DIALOGUE_MASK_CONTAINMENT_THRESHOLD)
                        .max_by(|&(a, a_share), &(b, b_share)| {
                            a_share
                                .total_cmp(&b_share)
                                .then_with(|| detections[b].area.cmp(&detections[a].area))
                        })
                        .map(|(bubble, _)| bubble)
                });
                bubble_match.or_else(|| holding_panel(detections, bbox, &panels))
            }
            "bubble" => holding_panel(detections, bbox, &panels),
            _ => {
                other_regions.push(LayoutItem {
                    index,
                    bubble: None,
                });
                continue;
            }
        };
        if let Some(parent) = parent {
            children[parent].push(index);
        } else {
            roots.push(index);
        }
    }
    let mut order = Vec::with_capacity(detections.len());
    read_siblings(detections, roots, &mut children, None, &mut order);
    order.extend(other_regions);
    order
}

fn indices_with_label(detections: &[KoharuLayoutDetection], label: &str) -> Vec<usize> {
    detections
        .iter()
        .enumerate()
        .filter_map(|(index, detection)| (detection.label == label).then_some(index))
        .collect()
}

fn holding_panel(
    detections: &[KoharuLayoutDetection],
    bbox: [f32; 4],
    panels: &[usize],
) -> Option<usize> {
    let holding = panels
        .iter()
        .map(|&panel| (panel, containment(detections[panel].bbox, bbox)))
        .filter(|&(_, share)| share >= 0.25)
        .max_by(|&(a, a_share), &(b, b_share)| {
            a_share
                .total_cmp(&b_share)
                .then_with(|| area(detections[b].bbox).total_cmp(&area(detections[a].bbox)))
        });
    if let Some((panel, _)) = holding {
        return Some(panel);
    }
    let distance = |panel: usize| {
        let other = detections[panel].bbox;
        let dx = (other[0] - bbox[2]).max(bbox[0] - other[2]).max(0.0);
        let dy = (other[1] - bbox[3]).max(bbox[1] - other[3]).max(0.0);
        dx.hypot(dy)
    };
    let spanned = |panel: usize| {
        let other = detections[panel].bbox;
        (other[3].min(bbox[3]) - other[1].max(bbox[1])) / (bbox[3] - bbox[1]).max(f32::EPSILON)
    };
    let nearest = |a: &usize, b: &usize| distance(*a).total_cmp(&distance(*b));
    if spanned(panels.iter().copied().min_by(nearest)?) <= 0.0 {
        return None;
    }
    panels
        .iter()
        .copied()
        .filter(|&panel| {
            let other = detections[panel].bbox;
            spanned(panel) >= 0.5 && distance(panel) <= (bbox[2] - bbox[0]).min(other[2] - other[0])
        })
        .min_by(nearest)
}

fn read_siblings(
    detections: &[KoharuLayoutDetection],
    items: Vec<usize>,
    children: &mut [Vec<usize>],
    bubble: Option<usize>,
    order: &mut Vec<LayoutItem>,
) {
    for index in gutter_order(detections, items) {
        order.push(LayoutItem { index, bubble });
        let nested = std::mem::take(&mut children[index]);
        if !nested.is_empty() {
            let bubble = (detections[index].label == "bubble").then_some(index);
            read_siblings(detections, nested, children, bubble, order);
        }
    }
}

fn gutter_order(detections: &[KoharuLayoutDetection], mut items: Vec<usize>) -> Vec<usize> {
    if items.len() < 2 {
        return items;
    }
    for axis in [1, 0] {
        let mut sorted = items.clone();
        sorted.sort_by(|&a, &b| detections[a].bbox[axis].total_cmp(&detections[b].bbox[axis]));
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut end = f32::NEG_INFINITY;
        for index in sorted {
            let bbox = detections[index].bbox;
            match groups.last_mut() {
                Some(group) if bbox[axis] < end => group.push(index),
                _ => groups.push(vec![index]),
            }
            end = end.max(bbox[axis + 2]);
        }
        if groups.len() > 1 {
            if axis == 0 {
                groups.reverse();
            }
            return groups
                .into_iter()
                .flat_map(|group| gutter_order(detections, group))
                .collect();
        }
    }

    let mut unread: Vec<_> = items
        .iter()
        .map(|&index| {
            let earlier = items
                .iter()
                .filter(|&&other| {
                    other != index && reads_before(detections[other].bbox, detections[index].bbox)
                })
                .count();
            (index, earlier)
        })
        .collect();
    for next in &mut items {
        let position = (0..unread.len())
            .min_by(|&a, &b| {
                let ((a, a_count), (b, b_count)) = (unread[a], unread[b]);
                let (left, right) = (detections[a].bbox, detections[b].bbox);
                a_count
                    .cmp(&b_count)
                    .then_with(|| (left[1] + left[3]).total_cmp(&(right[1] + right[3])))
                    .then_with(|| (right[0] + right[2]).total_cmp(&(left[0] + left[2])))
                    .then_with(|| a.cmp(&b))
            })
            .expect("one unread item per remaining slot");
        *next = unread.swap_remove(position).0;
        for (other, earlier) in &mut unread {
            *earlier -= usize::from(reads_before(
                detections[*next].bbox,
                detections[*other].bbox,
            ));
        }
    }
    items
}

fn reads_before(a: [f32; 4], b: [f32; 4]) -> bool {
    for erosion in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5] {
        let erode = |[x1, y1, x2, y2]: [f32; 4]| {
            let dx = (x2 - x1).max(0.0) * erosion;
            let dy = (y2 - y1).max(0.0) * erosion;
            [x1 + dx, y1 + dy, x2 - dx, y2 - dy]
        };
        let (a, b) = (erode(a), erode(b));
        if a[3] <= b[1] || b[3] <= a[1] {
            return a[3] <= b[1];
        }
        if a[0] >= b[2] || b[0] >= a[2] {
            return a[0] >= b[2];
        }
    }
    (a[1] + a[3])
        .total_cmp(&(b[1] + b[3]))
        .then_with(|| (b[0] + b[2]).total_cmp(&(a[0] + a[2])))
        .is_lt()
}

fn containment(container: [f32; 4], value: [f32; 4]) -> f32 {
    let value_area = area(value);
    if value_area <= 0.0 {
        return 0.0;
    }
    intersection_area(container, value) / value_area
}

fn foreground_mask(mask: &KoharuLayoutMask) -> Option<&KoharuLayoutMask> {
    (valid_mask(mask) && mask.pixels.iter().any(|&pixel| pixel != 0)).then_some(mask)
}

struct MaskWindow<'a> {
    mask: &'a KoharuLayoutMask,
    bounds: [u32; 4],
    foreground: usize,
}

impl<'a> MaskWindow<'a> {
    fn new(mask: &'a KoharuLayoutMask, bounds: [f32; 4]) -> Option<Self> {
        if !valid_mask(mask) {
            return None;
        }
        let [left, top, right, bottom] = covering_pixels(bounds.map(f64::from));
        let left = left.max(mask.x);
        let top = top.max(mask.y);
        let right = right.min(mask.x.saturating_add(mask.width));
        let bottom = bottom.min(mask.y.saturating_add(mask.height));
        if left >= right || top >= bottom {
            return None;
        }
        let foreground = (top..bottom)
            .map(|y| {
                mask_row(mask, y, left, right)
                    .iter()
                    .filter(|&&p| p != 0)
                    .count()
            })
            .sum();
        (foreground != 0).then_some(Self {
            mask,
            bounds: [left, top, right, bottom],
            foreground,
        })
    }
}

fn mask_row(mask: &KoharuLayoutMask, y: u32, left: u32, right: u32) -> &[u8] {
    let row = (y - mask.y) as usize * mask.width as usize;
    &mask.pixels[row + (left - mask.x) as usize..row + (right - mask.x) as usize]
}

fn mask_containment(container: &KoharuLayoutMask, text: &MaskWindow<'_>) -> f32 {
    let [left, top, right, bottom] = text.bounds;
    let left = left.max(container.x);
    let top = top.max(container.y);
    let right = right.min(container.x.saturating_add(container.width));
    let bottom = bottom.min(container.y.saturating_add(container.height));
    if left >= right || top >= bottom {
        return 0.0;
    }
    let intersection: usize = (top..bottom)
        .map(|y| {
            mask_row(text.mask, y, left, right)
                .iter()
                .zip(mask_row(container, y, left, right))
                .filter(|&(&text, &bubble)| text != 0 && bubble != 0)
                .count()
        })
        .sum();
    intersection as f32 / text.foreground as f32
}

fn intersection_over_union(left: [f32; 4], right: [f32; 4]) -> f32 {
    let intersection = intersection_area(left, right);
    let union = area(left) + area(right) - intersection;
    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

fn intersection_area(left: [f32; 4], right: [f32; 4]) -> f32 {
    (left[2].min(right[2]) - left[0].max(right[0])).max(0.0)
        * (left[3].min(right[3]) - left[1].max(right[1])).max(0.0)
}

fn area(bounds: [f32; 4]) -> f32 {
    (bounds[2] - bounds[0]).max(0.0) * (bounds[3] - bounds[1]).max(0.0)
}

#[cfg(test)]
mod tests {
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use koharu_ml::{
        comic_text_bubble_detector::{ComicTextBubbleDetection, ComicTextBubbleLabel},
        koharu_layout_3::{KoharuLayoutDetection, KoharuLayoutDetections, KoharuLayoutMask},
        manga_panel_detector::MangaPanelDetection,
    };
    use koharu_scene::{
        At, Geometry, Inside, PageDraft, Session, TextRegion, Typography, WritingMode,
    };

    use super::{
        DIALOGUE_MASK_CONTAINMENT_THRESHOLD, DetectionModel, ImageSize, KoharuLayout3Config,
        MaskWindow, Processor, RegionOutput, StageInput, StageProcessor, classical_bubble_contour,
        generation, infer_typography, layout_order, mask_containment, mask_for, mask_geometry,
        non_maximum_suppression, normalize_text_color, write_region,
    };

    fn detection(label: &str, score: f32, bbox: [f32; 4]) -> KoharuLayoutDetection {
        KoharuLayoutDetection {
            label: label.to_owned(),
            score,
            bbox,
            area: 0,
            mask: KoharuLayoutMask {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
                pixels: vec![0],
            }
            .into(),
            stroke_mask: None,
            outline_mask: None,
        }
    }

    fn full_mask(x: u32, y: u32, width: u32, height: u32) -> KoharuLayoutMask {
        KoharuLayoutMask {
            x,
            y,
            width,
            height,
            pixels: vec![u8::MAX; (width * height) as usize],
        }
    }

    fn box_mask(bbox: [f32; 4]) -> KoharuLayoutMask {
        let x = bbox[0].floor() as u32;
        let y = bbox[1].floor() as u32;
        let width = (bbox[2].ceil() as u32).saturating_sub(x).max(1);
        let height = (bbox[3].ceil() as u32).saturating_sub(y).max(1);
        full_mask(x, y, width, height)
    }

    fn ellipse_mask(bbox: [f32; 4]) -> KoharuLayoutMask {
        let x = bbox[0].floor() as u32;
        let y = bbox[1].floor() as u32;
        let width = (bbox[2].ceil() as u32).saturating_sub(x).max(1);
        let height = (bbox[3].ceil() as u32).saturating_sub(y).max(1);
        let (rx, ry) = ((bbox[2] - bbox[0]) / 2.0, (bbox[3] - bbox[1]) / 2.0);
        let (cx, cy) = (bbox[0] + rx, bbox[1] + ry);
        let mask = GrayImage::from_fn(width, height, |lx, ly| {
            let dx = (x as f32 + lx as f32 + 0.5 - cx) / rx;
            let dy = (y as f32 + ly as f32 + 0.5 - cy) / ry;
            Luma([if dx * dx + dy * dy <= 1.0 { u8::MAX } else { 0 }])
        });
        KoharuLayoutMask {
            x,
            y,
            width,
            height,
            pixels: mask.into_raw(),
        }
    }

    fn boxed_detection(label: &str, score: f32, bbox: [f32; 4]) -> KoharuLayoutDetection {
        let mask = box_mask(bbox);
        KoharuLayoutDetection {
            area: mask.width * mask.height,
            mask: mask.into(),
            ..detection(label, score, bbox)
        }
    }

    fn comic(label: ComicTextBubbleLabel, bbox: [f32; 4]) -> ComicTextBubbleDetection {
        ComicTextBubbleDetection {
            label,
            score: 0.9,
            bbox,
        }
    }

    #[test]
    fn out_of_range_thresholds_fall_back_to_the_model_defaults() {
        let processor = Processor::new(
            DetectionModel::KoharuLayout3(KoharuLayout3Config {
                accept_dinov3_license: false,
                text_threshold: Some(15.0),
                onomatopoeia_threshold: Some(-0.2),
                bubble_threshold: Some(f32::NAN),
                panel_threshold: Some(0.45),
            }),
            koharu_ml::Device::Cpu,
        );

        let DetectionModel::KoharuLayout3(settings) = &processor.config;
        assert_eq!(settings.text_threshold, None);
        assert_eq!(settings.onomatopoeia_threshold, None);
        assert_eq!(settings.bubble_threshold, None);
        assert_eq!(settings.panel_threshold, Some(0.45));
    }

    #[tokio::test]
    async fn detection_load_fails_closed_without_dinov3_license() {
        let processor = Processor::new(
            DetectionModel::KoharuLayout3(KoharuLayout3Config::default()),
            koharu_ml::Device::Cpu,
        );
        let error = processor
            .load()
            .await
            .expect_err("detection stage must refuse to load without DINOv3 license acceptance");
        assert!(error.to_string().contains("--accept-dinov3-license"));
    }

    #[tokio::test]
    async fn detection_skips_a_page_with_existing_text() {
        let mut session = Session::memory().await.unwrap();
        let mut page = None;
        let patch = session
            .snapshot()
            .patch(|edit| {
                let id = edit.add_page(PageDraft::new("page", 100.0, 100.0), At::End)?;
                edit.add_analysis_region::<TextRegion>(
                    id,
                    At::End,
                    &Geometry::rectangle(10.0, 10.0, 20.0, 20.0),
                    None,
                )?;
                page = Some(id);
                Ok(())
            })
            .unwrap();
        let snapshot = session.commit(patch).await.unwrap().snapshot;
        let page = page.unwrap();
        let input = StageInput::new(snapshot, page);
        let processor = Processor::new(
            DetectionModel::KoharuLayout3(KoharuLayout3Config::default()),
            koharu_ml::Device::Cpu,
        );

        assert!(processor.skip(&input).unwrap());
    }

    #[test]
    fn classical_bubble_contour_recovers_rectangular_caption_corners_and_falls_back_on_art() {
        // White rectangular narration box with black border on gray page background.
        let mut rect_page = RgbImage::from_pixel(120, 100, Rgb([140, 140, 140]));
        for y in 12..88 {
            for x in 12..108 {
                let on_border = x < 14 || x >= 106 || y < 14 || y >= 86;
                rect_page.put_pixel(
                    x,
                    y,
                    Rgb(if on_border {
                        [0, 0, 0]
                    } else {
                        [252, 252, 252]
                    }),
                );
            }
        }
        let rect_mask = classical_bubble_contour(&rect_page, [10., 10., 110., 90.], &[]);
        // Corner well outside the inscribed ellipse is recovered.
        assert!(rect_mask.contains(16, 16));
        assert!(rect_mask.contains(103, 83));

        // Highly textured translucent balloon falls back to inscribed ellipse (corners excluded).
        let noisy_page = RgbImage::from_fn(120, 100, |x, y| {
            let v = if (x + y) % 2 == 0 { 40 } else { 220 };
            Rgb([v, 255 - v, v])
        });
        let fallback_mask = classical_bubble_contour(&noisy_page, [10., 10., 110., 90.], &[]);
        assert!(fallback_mask.contains(60, 50));
        assert!(!fallback_mask.contains(12, 12));
    }

    #[test]
    fn combine_detections_adds_panels_and_bubbles_without_touching_layout_text() {
        let mut text = detection("text", 0.92, [20., 20., 40., 80.]);
        text.mask = full_mask(20, 20, 20, 60).into();
        text.area = 1200;
        let layout = KoharuLayoutDetections {
            image_width: 200,
            image_height: 120,
            detections: vec![text],
        };
        let panels = [MangaPanelDetection {
            score: 0.95,
            bbox: [0., 0., 200., 120.],
        }];
        let comic = [
            comic(ComicTextBubbleLabel::Bubble, [10., 10., 55., 90.]),
            // Comic text detections are intentionally ignored; koharu-layout-3 owns lettering.
            comic(ComicTextBubbleLabel::TextFree, [150., 10., 180., 60.]),
        ];
        let image = RgbImage::from_pixel(200, 120, Rgb([255, 255, 255]));
        let replayed = super::replay_detection_page(&image, layout, &panels, &comic, 0.50);
        let counts = |label: &str| {
            replayed
                .detections
                .iter()
                .filter(|d| d.label == label)
                .count()
        };
        assert_eq!(counts("text"), 1);
        assert_eq!(counts("bubble"), 1);
        assert_eq!(counts("panel"), 1);
    }

    #[tokio::test]
    async fn reading_order_and_flow_use_the_balloon_holding_the_glyphs() -> anyhow::Result<()> {
        let mut left = detection("bubble", 0.75, [5.0, 10.0, 65.0, 90.0]);
        left.mask = full_mask(5, 10, 45, 80).into();
        left.area = 45 * 80;
        let mut right = detection("bubble", 0.85, [55.0, 11.0, 95.0, 91.0]);
        right.mask = full_mask(55, 11, 40, 80).into();
        right.area = 40 * 80;
        let mut text = detection("text", 0.65, [10.0, 30.0, 65.0, 60.0]);
        text.mask = full_mask(61, 35, 3, 10).into();
        text.area = 3 * 10;
        let mut caption = detection("text", 0.55, [5.0, 93.0, 24.0, 99.0]);
        caption.mask = full_mask(5, 93, 19, 6).into();
        caption.area = 19 * 6;

        let mut session = Session::memory().await?;
        let mut page = None;
        let create = session.snapshot().patch(|edit| {
            page = Some(edit.add_page(PageDraft::new("page", 100.0, 100.0), At::End)?);
            Ok(())
        })?;
        let snapshot = session.commit(create).await?.snapshot;
        let page = page.unwrap();
        let input = StageInput::new(snapshot, page);
        let patch = super::build_patch(
            &input,
            &RgbImage::new(100, 100),
            vec![caption, left, text, right],
            &generation(super::PRODUCER, super::MODEL_ID)?,
        )
        .await?;
        let snapshot = session.commit(patch).await?.snapshot;
        let regions: Vec<_> = snapshot
            .children(page)?
            .filter_map(|id| snapshot.analysis_region(id).ok())
            .collect();
        let scores: Vec<_> = regions
            .iter()
            .map(|region| region.detection().unwrap().unwrap().labels[0].confidence)
            .collect();
        assert_eq!(scores, [0.85, 0.65, 0.75, 0.55]);

        let layers: Vec<_> = snapshot
            .page(page)?
            .text_group()?
            .unwrap()
            .text_layers()?
            .collect();
        let [dialogue, free] = layers[..] else {
            panic!("expected two text layers")
        };
        assert_eq!(
            dialogue.content()?.source_region()?.unwrap().id(),
            regions[1].id()
        );
        assert_eq!(dialogue.balloon_target()?.unwrap().id(), regions[0].id());
        assert!(dialogue.fit_target()?.is_none());
        assert_eq!(
            snapshot
                .relations_from_as::<Inside>(regions[1].id())
                .next()
                .unwrap()
                .value()
                .target,
            regions[0].id()
        );
        assert_eq!(free.fit_target()?.unwrap().id(), regions[3].id());
        assert!(free.balloon_target()?.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn production_replay_matches_written_scene_and_page_mask() -> anyhow::Result<()> {
        let (image, text) = outlined_text(3, [0, 0, 0], [255, 255, 255]);
        let panels = [MangaPanelDetection {
            score: 0.9,
            bbox: [1., 1., 95., 95.],
        }];
        let raw = KoharuLayoutDetections {
            image_width: image.width(),
            image_height: image.height(),
            detections: vec![text],
        };
        let comic = [comic(ComicTextBubbleLabel::Bubble, [5., 8., 91., 88.])];
        let replay = super::replay_detection_page(&image, raw.clone(), &panels, &comic, 0.5);
        assert_eq!(replay.layout.len(), 3);

        let mut session = Session::memory().await?;
        let mut edit = session.snapshot().edit();
        let page = edit.add_page(PageDraft::new("page", 96., 96.), At::End)?;
        let snapshot = session.commit(edit.finish()?).await?.snapshot;
        let input = StageInput::new(snapshot, page);
        let combined = super::combine_detections(&image, raw, &panels, &comic, 0.5);
        let patch = super::build_patch(
            &input,
            &image,
            combined,
            &generation(super::PRODUCER, super::MODEL_ID)?,
        )
        .await?;
        let scene = session.commit(patch).await?.snapshot;
        let regions: Vec<_> = scene
            .children(page)?
            .filter_map(|id| scene.analysis_region(id).ok())
            .collect();
        assert_eq!(regions.len(), replay.layout.len());
        let written = input.images.get(&scene, page, "text-mask").await?.unwrap();
        assert_eq!(written.to_luma8(), replay.page_text_mask);
        assert!(replay.page_text_mask.pixels().any(|pixel| pixel[0] != 0));
        Ok(())
    }

    #[tokio::test]
    async fn detection_rerun_preserves_a_manual_direction() -> anyhow::Result<()> {
        use koharu_scene::{EntityOrigin, OcrAnalysis, Origin, TextDirection};
        let mut session = Session::memory().await?;
        let mut create = session.snapshot().edit();
        let page = create.add_page(PageDraft::new("page", 100., 80.), At::End)?;
        let snapshot = session.commit(create.finish()?).await?.snapshot;
        let mut input = StageInput::new(snapshot, page);
        let detector = generation(super::PRODUCER, super::MODEL_ID)?;
        let image = RgbImage::from_fn(100, 80, |x, y| {
            let first = (14..24).contains(&y) && ((12..17).contains(&x) || (22..27).contains(&x));
            let second = (54..64).contains(&y) && ((62..67).contains(&x) || (74..79).contains(&x));
            Rgb([if first || second { 10 } else { 245 }; 3])
        });
        let detections = vec![
            boxed_detection("text", 0.9, [10., 10., 30., 30.]),
            boxed_detection("text", 0.9, [60., 50., 85., 70.]),
        ];
        let patch = super::build_patch(&input, &image, detections, &detector).await?;
        let snapshot = session.commit(patch).await?.snapshot;
        let regions: Vec<_> = snapshot
            .children(page)?
            .filter(|id| snapshot.analysis_region(*id).is_ok())
            .collect();
        let [edited, untouched] = regions[..] else {
            panic!("expected two text regions")
        };
        let mut correction = snapshot.component::<OcrAnalysis>(edited)?.unwrap();
        assert!(matches!(correction.origin, Origin::Generated(_)));
        assert_eq!(correction.direction, TextDirection::Horizontal);
        correction.origin = Origin::User;
        correction.direction = TextDirection::Vertical;
        let change = snapshot.patch(|e| e.set(edited, &correction))?;
        input.scene = session.commit(change).await?.snapshot;
        assert!(matches!(
            input
                .scene
                .component::<EntityOrigin>(edited)?
                .unwrap()
                .origin,
            Origin::Generated(_)
        ));
        let patch = super::build_patch(&input, &image, vec![], &detector).await?;
        let snapshot = session.commit(patch).await?.snapshot;
        assert_eq!(snapshot.component::<OcrAnalysis>(edited)?, Some(correction));
        assert!(snapshot.entity(untouched).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn adjacent_scoped_detections_share_the_balloon_for_both_texts() -> anyhow::Result<()> {
        check_scoped_balloon_reuse(&[
            boxed_detection("bubble", 0.9, [5., 5., 95., 75.]),
            boxed_detection("text", 0.8, [15., 30., 35., 45.]),
            boxed_detection("text", 0.8, [65., 30., 85., 45.]),
        ])
        .await
    }

    #[tokio::test]
    async fn adjacent_scoped_detections_reuse_balloons_joined_by_out_of_scope_text()
    -> anyhow::Result<()> {
        check_scoped_balloon_reuse(&[
            boxed_detection("bubble", 0.9, [2., 5., 42., 75.]),
            boxed_detection("bubble", 0.9, [31., 25., 96., 50.]),
            boxed_detection("text", 0.8, [22., 36., 49., 44.]),
            boxed_detection("text", 0.8, [65., 36., 85., 44.]),
        ])
        .await
    }

    async fn check_scoped_balloon_reuse(
        detections: &[KoharuLayoutDetection],
    ) -> anyhow::Result<()> {
        let mut session = Session::memory().await?;
        let mut create = session.snapshot().edit();
        let page = create.add_page(PageDraft::new("page", 100., 80.), At::End)?;
        let snapshot = session.commit(create.finish()?).await?.snapshot;
        let mut input = StageInput::new(snapshot, page);
        let image = RgbImage::new(100, 80);
        let detector = generation(super::PRODUCER, super::MODEL_ID)?;
        let mut original_balloon = None;
        for (run, x) in [0., 50.].into_iter().enumerate() {
            input.region = Some(crate::Bounds {
                x,
                y: 35.,
                width: 50.,
                height: 30.,
            });
            let patch = super::build_patch(&input, &image, detections.to_vec(), &detector).await?;
            input.scene = session.commit(patch).await?.snapshot;
            let snapshot = &input.scene;
            let group = snapshot.page(page)?.text_group()?.unwrap();
            let layers: Vec<_> = group.text_layers()?.collect();
            assert_eq!(layers.len(), run + 1);
            assert_eq!(
                snapshot.entities_with::<super::Region>()?.count(),
                layers.len() + 1,
                "all text regions share one balloon"
            );
            for (layer, left) in layers.iter().zip([0., 50.]) {
                let balloon = layer.balloon_target()?.unwrap().id();
                assert_eq!(balloon, *original_balloon.get_or_insert(balloon));
                let region = layer.content()?.source_region()?.unwrap();
                assert!(
                    region
                        .geometry()?
                        .points
                        .iter()
                        .all(|p| (left..=left + 50.).contains(&p.x))
                );
                let inside = snapshot
                    .relations_from_as::<Inside>(region.id())
                    .map(|relation| relation.value().target)
                    .collect::<Vec<_>>();
                assert_eq!(inside, [balloon]);
            }
        }
        Ok(())
    }

    #[test]
    fn scoped_text_clips_keep_the_original_rectangle_axes() {
        let text = boxed_detection("text", 0.8, [20., 20., 80., 60.]);
        for ([x, y, width, height], [left, top, right, bottom]) in [
            ([0., 0., 100., 45.], [20., 20., 80., 45.]),
            ([0., 35., 100., 45.], [20., 35., 80., 60.]),
            ([30., 0., 70., 80.], [30., 20., 80., 60.]),
            ([0., 0., 70., 80.], [20., 20., 70., 60.]),
        ] {
            let selection = crate::Bounds {
                x,
                y,
                width,
                height,
            };
            for angle in [None, Some(0.)] {
                let clipped = super::text_geometry(&text, angle, Some(selection)).unwrap();
                let points: Vec<_> = clipped.points.iter().map(|p| (p.x, p.y)).collect();
                assert_eq!(
                    points,
                    [(left, top), (right, top), (right, bottom), (left, bottom)]
                );
            }
        }
    }

    #[test]
    fn scoped_tilted_text_fits_inside_the_selection_on_its_original_axes() {
        let text = boxed_detection("text", 0.8, [20., 20., 80., 60.]);
        let selection = crate::Bounds {
            x: 46.,
            y: 36.,
            width: 8.,
            height: 8.,
        };
        for (angle, expected) in [
            (45., [(50., 36.), (54., 40.), (50., 44.), (46., 40.)]),
            (-45., [(46., 40.), (50., 36.), (54., 40.), (50., 44.)]),
        ] {
            let clipped = super::text_geometry(&text, Some(angle), Some(selection)).unwrap();
            assert_eq!(clipped.points.len(), 4);
            for (p, (x, y)) in clipped.points.iter().zip(expected) {
                assert!((p.x - x).hypot(p.y - y) < 1e-9);
            }
        }
    }

    #[tokio::test]
    async fn adjacent_scoped_detections_preserve_tilted_text_in_both_selections()
    -> anyhow::Result<()> {
        let (image, text) = masked_text(52., 12., 12., [24, 80, 160]);
        let mut session = Session::memory().await?;
        let mut create = session.snapshot().edit();
        let page = create.add_page(PageDraft::new("page", 96., 96.), At::End)?;
        let snapshot = session.commit(create.finish()?).await?.snapshot;
        let mut input = StageInput::new(snapshot, page);
        let detector = Processor::new(
            DetectionModel::KoharuLayout3(Default::default()),
            koharu_ml::Device::Cpu,
        );
        let generation = generation(super::PRODUCER, super::MODEL_ID)?;
        for x in [46., 54.] {
            input.region = Some(crate::Bounds {
                x,
                y: 44.,
                width: 8.,
                height: 8.,
            });
            assert!(!detector.skip(&input)?);
            let patch = super::build_patch(&input, &image, vec![text.clone()], &generation).await?;
            input.scene = session.commit(patch).await?.snapshot;
            assert!(detector.skip(&input)?);
        }

        let group = input.scene.page(page)?.text_group()?.unwrap();
        let layers: Vec<_> = group.text_layers()?.collect();
        assert_eq!(layers.len(), 2);
        for (layer, x) in layers.iter().zip([46., 54.]) {
            let geometry = layer.content()?.source_region()?.unwrap().geometry()?;
            let [a, b, c, d] = geometry.points.as_slice() else {
                panic!("expected a rectangular OCR and free-text frame");
            };
            assert!(
                geometry
                    .points
                    .iter()
                    .all(|p| (x..=x + 8.).contains(&p.x) && (44.0..=52.0).contains(&p.y))
            );
            let top = (b.y - a.y).atan2(b.x - a.x).to_degrees();
            let side = (d.y - a.y).atan2(d.x - a.x).to_degrees();
            assert!((top - 12.).abs() < 1., "first edge has angle {top}");
            assert!((side - top - 90.).abs() < 1e-6);
            assert!((c.x - b.x - d.x + a.x).hypot(c.y - b.y - d.y + a.y) < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn bubble_geometry_follows_the_instance_mask_polygon() {
        let width = 9;
        let height = 9;
        let mut pixels = vec![0; width * height];
        for y in 0..height {
            for x in 0..width {
                if x.abs_diff(4) + y.abs_diff(4) <= 4 {
                    pixels[y * width + x] = u8::MAX;
                }
            }
        }

        let geometry = mask_geometry(&KoharuLayoutMask {
            x: 10,
            y: 20,
            width: width as u32,
            height: height as u32,
            pixels,
        })
        .unwrap();

        assert!(geometry.points.len() >= 4);
        assert!(
            geometry
                .points
                .iter()
                .all(|point| !(point.x == 10.0 && point.y == 20.0))
        );
        assert!(
            geometry
                .points
                .iter()
                .any(|point| point.x == 14.0 && point.y == 20.0)
        );
    }

    #[test]
    fn bubble_geometry_fills_notches_in_the_mask() {
        let (width, height) = (40, 60);
        let mut pixels = vec![u8::MAX; width * height];
        for y in 10..60 {
            for x in 18..22 {
                pixels[y * width + x] = 0;
            }
        }

        let geometry = mask_geometry(&KoharuLayoutMask {
            x: 0,
            y: 0,
            width: width as u32,
            height: height as u32,
            pixels,
        })
        .unwrap();

        let xs = geometry.points.iter().map(|point| point.x);
        let ys = geometry.points.iter().map(|point| point.y);
        assert_eq!(geometry.points.len(), 4);
        assert_eq!(xs.clone().fold(f64::MAX, f64::min), 0.0);
        assert_eq!(xs.fold(f64::MIN, f64::max), 39.0);
        assert_eq!(ys.fold(f64::MIN, f64::max), 59.0);
    }

    fn masked_text(
        local_width: f64,
        local_height: f64,
        angle_degrees: f64,
        color: [u8; 3],
    ) -> (RgbImage, KoharuLayoutDetection) {
        let width = 96;
        let height = 96;
        let center_x = f64::from(width) * 0.5;
        let center_y = f64::from(height) * 0.5;
        let (sin, cos) = angle_degrees.to_radians().sin_cos();
        let mut image = RgbImage::from_pixel(width, height, Rgb([200, 180, 160]));
        let mut pixels = vec![0; width as usize * height as usize];
        for y in 0..height {
            for x in 0..width {
                let dx = f64::from(x) + 0.5 - center_x;
                let dy = f64::from(y) + 0.5 - center_y;
                let local_x = dx * cos + dy * sin;
                let local_y = -dx * sin + dy * cos;
                if local_x.abs() <= local_width * 0.5 && local_y.abs() <= local_height * 0.5 {
                    pixels[y as usize * width as usize + x as usize] = u8::MAX;
                    image.put_pixel(x, y, Rgb(color));
                }
            }
        }
        (
            image,
            KoharuLayoutDetection {
                label: "text".to_owned(),
                score: 1.0,
                bbox: [0.0, 0.0, width as f32, height as f32],
                area: pixels.iter().filter(|value| **value != 0).count() as u32,
                mask: KoharuLayoutMask {
                    x: 0,
                    y: 0,
                    width,
                    height,
                    pixels,
                }
                .into(),
                stroke_mask: None,
                outline_mask: None,
            },
        )
    }

    fn outlined_text(
        stroke_width: u32,
        fill: [u8; 3],
        stroke: [u8; 3],
    ) -> (RgbImage, KoharuLayoutDetection) {
        outlined_text_on_background(stroke_width, fill, stroke, [16, 24, 88])
    }

    fn outlined_text_on_background(
        stroke_width: u32,
        fill: [u8; 3],
        stroke: [u8; 3],
        background: [u8; 3],
    ) -> (RgbImage, KoharuLayoutDetection) {
        let width = 96;
        let height = 96;
        let [left, top, right, bottom] = [20, 38, 76, 58];
        let mut image = RgbImage::from_pixel(width, height, Rgb(background));
        let mut pixels = vec![0; width as usize * height as usize];
        let mut stroke_pixels = vec![0; width as usize * height as usize];
        let mut outline_pixels = vec![0; width as usize * height as usize];
        for y in top..bottom {
            for x in left..right {
                let idx = y as usize * width as usize + x as usize;
                pixels[idx] = u8::MAX;
                let is_fill = x >= left + stroke_width
                    && x < right - stroke_width
                    && y >= top + stroke_width
                    && y < bottom - stroke_width;
                if is_fill {
                    stroke_pixels[idx] = u8::MAX;
                    image.put_pixel(x, y, Rgb(fill));
                } else {
                    outline_pixels[idx] = u8::MAX;
                    image.put_pixel(x, y, Rgb(stroke));
                }
            }
        }
        (
            image,
            KoharuLayoutDetection {
                label: "text".to_owned(),
                score: 1.0,
                bbox: [left as f32, top as f32, right as f32, bottom as f32],
                area: pixels.iter().filter(|value| **value != 0).count() as u32,
                mask: KoharuLayoutMask {
                    x: 0,
                    y: 0,
                    width,
                    height,
                    pixels,
                }
                .into(),
                stroke_mask: Some(
                    KoharuLayoutMask {
                        x: 0,
                        y: 0,
                        width,
                        height,
                        pixels: stroke_pixels,
                    }
                    .into(),
                ),
                outline_mask: Some(
                    KoharuLayoutMask {
                        x: 0,
                        y: 0,
                        width,
                        height,
                        pixels: outline_pixels,
                    }
                    .into(),
                ),
            },
        )
    }

    #[tokio::test]
    async fn detected_typography_preserves_the_measured_outline() {
        let mut session = Session::memory().await.unwrap();
        let mut page = None;
        let create = session
            .snapshot()
            .patch(|edit| {
                page = Some(edit.add_page(PageDraft::new("page", 96.0, 96.0), At::End)?);
                Ok(())
            })
            .unwrap();
        let snapshot = session.commit(create).await.unwrap().snapshot;
        let page = page.unwrap();
        let (image, detection) = outlined_text(3, [0, 0, 0], [255, 255, 255]);
        let inferred = infer_typography(&image, &detection);
        let generation = generation(super::PRODUCER, super::MODEL_ID).unwrap();
        let input = StageInput::new(snapshot.clone(), page);
        let mut layer = None;
        let patch = snapshot
            .patch(|edit| {
                let output = write_region(
                    edit,
                    &input,
                    &detection,
                    inferred,
                    None,
                    &generation,
                    &mut Vec::new(),
                )
                .unwrap();
                let RegionOutput::TextLayer(entity) = output else {
                    panic!("expected a text region");
                };
                layer = Some(entity);
                Ok(())
            })
            .unwrap();
        let snapshot = session.commit(patch).await.unwrap().snapshot;
        let typography = snapshot
            .component::<Typography>(layer.unwrap())
            .unwrap()
            .unwrap();

        assert_eq!(typography.color, Some([0, 0, 0, 255]));
        assert_eq!(typography.stroke_color, Some([255, 255, 255, 255]));
        assert_eq!(typography.stroke_width, Some(3.0));
    }

    #[test]
    fn columns_of_one_paragraph_merge_into_a_block() {
        let column = |bbox: [f32; 4]| {
            let [left, top, right, bottom] = bbox.map(|value| value as u32);
            KoharuLayoutDetection {
                mask: full_mask(left, top, right - left, bottom - top).into(),
                ..detection("text", 0.9, bbox)
            }
        };
        let mut detections = vec![
            column([2713.0, 369.0, 2906.0, 1479.0]),
            column([2480.0, 376.0, 2906.0, 1706.0]),
            column([2499.0, 393.0, 2654.0, 1726.0]),
            column([3837.0, 822.0, 4030.0, 2069.0]),
            column([4050.0, 839.0, 4243.0, 2000.0]),
            column([4321.0, 640.0, 4476.0, 1486.0]),
            column([448.0, 411.0, 617.0, 1644.0]),
            column([4520.0, 830.0, 4640.0, 1400.0]),
            detection("bubble", 0.9, [4500.0, 800.0, 4700.0, 1500.0]),
            column([474.0, 3435.0, 1094.0, 4740.0]),
            column([939.0, 3452.0, 1094.0, 4754.0]),
            detection("bubble", 0.9, [367.0, 3271.0, 1259.0, 4924.0]),
            detection("bubble", 0.9, [860.0, 3281.0, 1289.0, 4894.0]),
        ];

        super::merge_text_blocks(&mut detections);

        let mut texts = detections
            .iter()
            .filter(|detection| detection.label == "text")
            .map(|detection| detection.bbox)
            .collect::<Vec<_>>();
        texts.sort_by(|left, right| left[0].total_cmp(&right[0]));
        assert_eq!(
            texts,
            [
                [448.0, 411.0, 617.0, 1644.0],
                [474.0, 3435.0, 1094.0, 4754.0],
                [2480.0, 369.0, 2906.0, 1726.0],
                [3837.0, 640.0, 4476.0, 2069.0],
                [4520.0, 830.0, 4640.0, 1400.0],
            ]
        );
        let block = detections
            .iter()
            .find(|detection| detection.bbox[0] == 3837.0)
            .unwrap();
        assert!(block.mask.contains(3900, 1000) && block.mask.contains(4400, 1000));
        assert!(!block.mask.contains(4280, 1000));
    }

    #[test]
    fn bubbles_split_across_one_text_block_join() {
        let masked = |label: &str, bbox: [f32; 4]| {
            let [left, top, right, bottom] = bbox.map(|value| value as u32);
            KoharuLayoutDetection {
                mask: full_mask(left, top, right - left, bottom - top).into(),
                ..detection(label, 0.9, bbox)
            }
        };
        let mut detections = vec![
            masked("bubble", [4380.0, 4876.0, 4782.0, 6045.0]),
            masked("bubble", [3808.0, 4894.0, 4513.0, 6630.0]),
            masked("text", [3967.0, 5052.0, 4628.0, 6543.0]),
            masked("bubble", [0.0, 0.0, 180.0, 400.0]),
            masked("bubble", [170.0, 0.0, 250.0, 400.0]),
            masked("text", [100.0, 100.0, 300.0, 300.0]),
        ];

        super::join_split_bubbles(&mut detections);

        let mut bubbles = detections
            .iter()
            .filter(|detection| detection.label == "bubble")
            .map(|detection| detection.bbox)
            .collect::<Vec<_>>();
        bubbles.sort_by(|left, right| left[0].total_cmp(&right[0]));
        assert_eq!(
            bubbles,
            [
                [0.0, 0.0, 180.0, 400.0],
                [170.0, 0.0, 250.0, 400.0],
                [3808.0, 4876.0, 4782.0, 6630.0],
            ]
        );
    }

    #[test]
    fn overlapping_text_keeps_both_masks_while_nms_suppresses_duplicate_bubbles() {
        let mut detections = vec![
            KoharuLayoutDetection {
                mask: full_mask(110, 10, 30, 80).into(),
                ..detection("text", 0.8, [0.0, 0.0, 150.0, 100.0])
            },
            KoharuLayoutDetection {
                mask: full_mask(10, 10, 80, 80).into(),
                ..detection("text", 0.9, [0.0, 0.0, 100.0, 100.0])
            },
            detection("bubble", 0.7, [0.0, 0.0, 100.0, 100.0]),
            detection("bubble", 0.5, [5.0, 5.0, 105.0, 105.0]),
            detection("text", 0.6, [200.0, 0.0, 250.0, 50.0]),
        ];

        non_maximum_suppression(&mut detections, 0.5);
        super::merge_text_blocks(&mut detections);

        let text = detections
            .iter()
            .filter(|detection| detection.label == "text")
            .collect::<Vec<_>>();
        assert_eq!(text.len(), 2);
        let paragraph = text
            .iter()
            .find(|detection| detection.score == 0.9)
            .unwrap();
        assert_eq!(paragraph.bbox, [0.0, 0.0, 150.0, 100.0]);
        assert!(paragraph.mask.contains(20, 20));
        assert!(paragraph.mask.contains(120, 20));
        let bubble_scores = detections
            .iter()
            .filter(|detection| detection.label == "bubble")
            .map(|detection| detection.score)
            .collect::<Vec<_>>();
        assert_eq!(bubble_scores, [0.7]);
    }

    #[test]
    fn text_mask_excludes_onomatopoeia() {
        let mk = |label: &str, x: u32, value: u8| KoharuLayoutDetection {
            label: label.to_owned(),
            score: 1.0,
            bbox: [x as f32, 0.0, x as f32 + 1.0, 1.0],
            area: u32::from(value != 0),
            mask: KoharuLayoutMask {
                x,
                y: 0,
                width: 1,
                height: 1,
                pixels: vec![value],
            }
            .into(),
            stroke_mask: None,
            outline_mask: None,
        };
        let detections = vec![
            mk("bubble", 0, 0),
            mk("onomatopoeia", 0, 255),
            mk("text", 1, 255),
            mk("onomatopoeia", 3, 255),
        ];

        let mask = mask_for(
            &detections,
            "text",
            ImageSize {
                width: 4,
                height: 1,
            },
        );

        assert_eq!(mask.as_raw(), &[0, 255, 0, 0]);
    }

    #[test]
    fn bubble_membership_uses_detected_ink_instead_of_text_box_corners() {
        let mask = |pixels| KoharuLayoutMask {
            x: 0,
            y: 0,
            width: 5,
            height: 5,
            pixels,
        };
        let bubble = mask(vec![
            0, 0, 1, 0, 0, //
            0, 1, 1, 1, 0, //
            1, 1, 1, 1, 1, //
            0, 1, 1, 1, 0, //
            0, 0, 1, 0, 0,
        ]);
        let dialogue = mask(vec![
            0, 0, 0, 0, 0, //
            0, 0, 1, 0, 0, //
            0, 1, 0, 1, 0, //
            0, 0, 1, 0, 0, //
            0, 0, 0, 0, 0,
        ]);
        let crossing = mask(vec![
            0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, //
            0, 0, 0, 1, 1, //
            0, 0, 0, 1, 1, //
            0, 0, 0, 1, 1,
        ]);

        let bounds = [0.0, 0.0, 5.0, 5.0];
        assert_eq!(
            mask_containment(&bubble, &MaskWindow::new(&dialogue, bounds).unwrap()),
            1.0
        );
        assert!(
            mask_containment(&bubble, &MaskWindow::new(&crossing, bounds).unwrap())
                < DIALOGUE_MASK_CONTAINMENT_THRESHOLD
        );
    }

    #[test]
    fn layout_order_follows_panels_then_bubbles_then_their_text() {
        let detections = vec![
            boxed_detection("text", 0.63, [20.0, 30.0, 70.0, 70.0]),
            boxed_detection("bubble", 0.7, [10.0, 20.0, 80.0, 80.0]),
            boxed_detection("panel", 0.9, [100.0, 0.0, 200.0, 200.0]),
            boxed_detection("text", 0.62, [130.0, 110.0, 180.0, 150.0]),
            boxed_detection("bubble", 0.8, [120.0, 20.0, 190.0, 80.0]),
            boxed_detection("panel", 0.9, [0.0, 0.0, 95.0, 200.0]),
            boxed_detection("text", 0.61, [130.0, 30.0, 180.0, 70.0]),
            boxed_detection("bubble", 0.7, [120.0, 100.0, 190.0, 160.0]),
        ];

        let text_scores = layout_order(&detections)
            .into_iter()
            .filter_map(|item| {
                let detection = &detections[item.index];
                (detection.label == "text").then_some(detection.score)
            })
            .collect::<Vec<_>>();

        assert_eq!(text_scores, [0.61, 0.62, 0.63]);
    }

    #[test]
    fn typography_comes_from_horizontal_and_vertical_text_masks() {
        let (image, h_det) = masked_text(52.0, 12.0, 12.0, [24, 80, 160]);
        let h_typo = infer_typography(&image, &h_det).unwrap();
        assert!((h_typo.angle_degrees - 12.0).abs() < 1.0);
        assert_eq!(h_typo.color, [24, 80, 160]);
        assert_eq!(h_typo.stroke_color, None);
        assert_eq!(h_typo.writing_mode, WritingMode::Horizontal);

        let (v_img, v_det) = masked_text(12.0, 52.0, 9.0, [120, 80, 40]);
        let v_typo = infer_typography(&v_img, &v_det).unwrap();
        assert!((v_typo.angle_degrees - 9.0).abs() < 1.0);
        assert_eq!(v_typo.writing_mode, WritingMode::Vertical);
    }

    #[test]
    fn text_colors_snap_only_near_black_or_white() {
        assert_eq!(normalize_text_color([20, 31, 24]), [0, 0, 0]);
        assert_eq!(normalize_text_color([230, 240, 250]), [255, 255, 255]);
        assert_eq!(normalize_text_color([255, 0, 0]), [255, 0, 0]);
        assert_eq!(normalize_text_color([20, 115, 235]), [20, 115, 235]);
    }

    #[test]
    fn outlined_text_uses_neural_stroke_and_outline_channels() {
        for stroke_width in [2, 3, 5] {
            let (image, detection) = outlined_text(stroke_width, [0, 0, 0], [255, 255, 255]);
            let inferred = infer_typography(&image, &detection).unwrap();
            assert_eq!(inferred.color, [0, 0, 0]);
            assert_eq!(inferred.stroke_color, Some([255, 255, 255]));
            assert_eq!(inferred.stroke_width, Some(stroke_width as f32));
        }

        // Tightly cropped stroke/outline masks (as emitted by koharu-layout-3's trim_mask)
        // must still sample true background paper rather than mistaking the outline for paper.
        let (image, mut detection) =
            outlined_text_on_background(3, [255, 255, 255], [0, 0, 0], [32, 96, 180]);
        let crop_mask = |m: &KoharuLayoutMask, x: u32, y: u32, w: u32, h: u32| KoharuLayoutMask {
            x,
            y,
            width: w,
            height: h,
            pixels: (y..y + h)
                .flat_map(|py| (x..x + w).map(move |px| u8::from(m.contains(px, py)) * u8::MAX))
                .collect(),
        };
        detection.mask = crop_mask(&detection.mask, 20, 38, 56, 20).into();
        detection.stroke_mask =
            Some(crop_mask(detection.stroke_mask.as_ref().unwrap(), 23, 41, 50, 14).into());
        detection.outline_mask =
            Some(crop_mask(detection.outline_mask.as_ref().unwrap(), 20, 38, 56, 20).into());
        let inferred = infer_typography(&image, &detection).unwrap();
        assert_eq!(inferred.color, [255, 255, 255]);
        assert_eq!(inferred.stroke_color, Some([0, 0, 0]));
        assert_eq!(inferred.stroke_width, Some(3.0));
        assert_eq!(inferred.paper_color, [32, 96, 180]);
    }

    #[test]
    fn merge_text_blocks_keeps_diagonal_bubbles_separate_by_mask() {
        let b1_box = [100.0, 100.0, 260.0, 280.0];
        let b2_box = [180.0, 180.0, 340.0, 360.0];
        let t1 = KoharuLayoutDetection {
            mask: full_mask(150, 140, 45, 95).into(),
            ..detection("text", 0.9, [150.0, 140.0, 195.0, 235.0])
        };
        let t2 = KoharuLayoutDetection {
            mask: full_mask(210, 210, 45, 95).into(),
            ..detection("text", 0.9, [210.0, 210.0, 255.0, 305.0])
        };
        let b1 = KoharuLayoutDetection {
            mask: ellipse_mask(b1_box).into(),
            ..detection("bubble", 0.9, b1_box)
        };
        let b2 = KoharuLayoutDetection {
            mask: ellipse_mask(b2_box).into(),
            ..detection("bubble", 0.9, b2_box)
        };
        let mut detections = vec![b1, b2, t1, t2];
        super::merge_text_blocks(&mut detections);
        let texts: Vec<_> = detections.iter().filter(|d| d.label == "text").collect();
        assert_eq!(texts.len(), 2);
    }

    #[test]
    fn nested_bubble_dedup_drops_redundant_wrapper_or_inner_lobe() {
        let outer = KoharuLayoutDetection {
            area: 200 * 200,
            mask: full_mask(50, 50, 200, 200).into(),
            ..detection("bubble", 0.9, [50.0, 50.0, 250.0, 250.0])
        };
        let inner_a = KoharuLayoutDetection {
            area: 80 * 160,
            mask: full_mask(60, 70, 80, 160).into(),
            ..detection("bubble", 0.9, [60.0, 70.0, 140.0, 230.0])
        };
        let inner_b = KoharuLayoutDetection {
            area: 80 * 160,
            mask: full_mask(160, 70, 80, 160).into(),
            ..detection("bubble", 0.9, [160.0, 70.0, 240.0, 230.0])
        };
        let text_a = KoharuLayoutDetection {
            area: 40 * 100,
            mask: full_mask(80, 90, 40, 100).into(),
            ..detection("text", 0.9, [80.0, 90.0, 120.0, 190.0])
        };
        let text_b = KoharuLayoutDetection {
            area: 40 * 100,
            mask: full_mask(180, 90, 40, 100).into(),
            ..detection("text", 0.9, [180.0, 90.0, 220.0, 190.0])
        };
        let mut detections = vec![
            outer.clone(),
            inner_a.clone(),
            inner_b,
            text_a.clone(),
            text_b,
        ];
        super::suppress_nested_bubbles(&mut detections);
        let bubbles: Vec<_> = detections.iter().filter(|d| d.label == "bubble").collect();
        assert_eq!(bubbles.len(), 2);

        let text_outer = KoharuLayoutDetection {
            area: 40 * 100,
            mask: full_mask(180, 90, 40, 100).into(),
            ..detection("text", 0.9, [180.0, 90.0, 220.0, 190.0])
        };
        let mut detections2 = vec![outer, inner_a, text_a, text_outer];
        super::suppress_nested_bubbles(&mut detections2);
        let bubbles2: Vec<_> = detections2.iter().filter(|d| d.label == "bubble").collect();
        assert_eq!(bubbles2.len(), 1);
        assert_eq!(bubbles2[0].bbox, [50.0, 50.0, 250.0, 250.0]);
    }
}
