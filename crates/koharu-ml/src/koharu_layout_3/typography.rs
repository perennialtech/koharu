//! Lightweight typography measurement directly on lettering masks.
//!
//! Computes writing direction, clockwise tilt, line breadth (em size),
//! ink/paper color, and outline color/width directly on `koharu-layout-3`'s
//! neural `strokes` (`ch 0`) and `outline` (`ch 1`) masks.

use std::collections::HashMap;

use image::{GrayImage, Luma, RgbImage, imageops};
use imageproc::{
    distance_transform::{Norm, distance_transform, euclidean_squared_distance_transform},
    morphology::dilate,
    region_labelling::{Connectivity, connected_components},
};
use serde::Serialize;

use super::KoharuLayoutMask as Mask;

const MIN_TILT_GAIN_OVER_UPRIGHT: f64 = 1.035;
const MIN_TILT_GAIN_OVER_MEAN: f64 = 1.15;
const UPRIGHT: f32 = 3.0;

/// What a detection's lettering shows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Typography {
    pub vertical: bool,
    pub tilt: f32,
    pub size: f32,
    pub ink: Option<[u8; 3]>,
    pub paper: Option<[u8; 3]>,
    pub outline: Option<Outline>,
}

/// A lettering's outline band around its glyphs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Outline {
    pub color: [u8; 3],
    pub width: f32,
}

impl Mask {
    /// Measures typography directly on `koharu-layout-3`'s neural `strokes`
    /// (`ch 0`) and `outline` (`ch 1`) masks when provided. `self` is the
    /// combined lettering mask (`strokes | outline`) used to exclude all
    /// lettering pixels when sampling background paper color.
    pub fn typography(
        &self,
        page: &RgbImage,
        strokes: Option<&Mask>,
        neural_outline: Option<&Mask>,
    ) -> Option<Typography> {
        if self.width == 0 || self.height == 0 || page.width() == 0 || page.height() == 0 {
            return None;
        }
        let primary = strokes
            .filter(|m| m.width > 0 && m.height > 0)
            .unwrap_or(self);
        let left = primary.x.min(page.width().saturating_sub(1));
        let top = primary.y.min(page.height().saturating_sub(1));
        let right = (primary.x + primary.width).min(page.width());
        let bottom = (primary.y + primary.height).min(page.height());
        if right <= left || bottom <= top {
            return None;
        }
        let (width, height) = (right - left, bottom - top);
        let crop = imageops::crop_imm(page, left, top, width, height).to_image();

        // When neural strokes are provided or the mask already resolves stroke
        // shapes (has foreground and background), use it directly. Only split
        // tones via Otsu when given a solid rectangular mask.
        let mut raw_fg = 0usize;
        let mask_ink = GrayImage::from_fn(width, height, |x, y| {
            let fg = primary.contains(left + x, top + y);
            raw_fg += usize::from(fg);
            Luma([u8::from(fg) * 255])
        });
        if raw_fg == 0 {
            return None;
        }
        let is_solid_box = strokes.is_none() && raw_fg == (width * height) as usize;
        let ink = if is_solid_box {
            solid_box_ink(&crop, page, [left, top, right, bottom])
        } else {
            mask_ink
        };
        let mut points: Vec<(f32, f32)> = ink
            .enumerate_pixels()
            .filter(|&(_, _, p)| p[0] != 0)
            .map(|(x, y, _)| (x as f32, y as f32))
            .collect();
        let ink_count = points.len();
        if ink_count == 0 {
            return None;
        }
        if points.len() > 4096 {
            let total = points.len() as u64;
            points = (0..4096u64)
                .map(|i| points[(i * total / 4096) as usize])
                .collect();
        }
        let max_dim = (width.max(height) as f32).max(1.0);
        let bin_size = (max_dim / 256.0).max(1.0);
        let projection_energy = |deg: f32| -> f64 {
            if points.is_empty() {
                return 0.0;
            }
            let (sin, cos) = deg.to_radians().sin_cos();
            let (mut min_u, mut max_u) = (f32::MAX, f32::MIN);
            let (mut min_v, mut max_v) = (f32::MAX, f32::MIN);
            for &(x, y) in &points {
                let u = x * cos + y * sin;
                let v = y * cos - x * sin;
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let len_u = (((max_u - min_u) / bin_size).floor() as usize) + 2;
            let len_v = (((max_v - min_v) / bin_size).floor() as usize) + 2;
            let mut hist_u = vec![0.0f64; len_u];
            let mut hist_v = vec![0.0f64; len_v];
            for &(x, y) in &points {
                let fu = ((x * cos + y * sin) - min_u) / bin_size;
                let iu = (fu.floor() as usize).min(len_u - 2);
                let tu = f64::from((fu - iu as f32).clamp(0.0, 1.0));
                hist_u[iu] += 1.0 - tu;
                hist_u[iu + 1] += tu;
                let fv = ((y * cos - x * sin) - min_v) / bin_size;
                let iv = (fv.floor() as usize).min(len_v - 2);
                let tv = f64::from((fv - iv as f32).clamp(0.0, 1.0));
                hist_v[iv] += 1.0 - tv;
                hist_v[iv + 1] += tv;
            }
            let eu: f64 = hist_u.iter().map(|&c| c * c).sum();
            let ev: f64 = hist_v.iter().map(|&c| c * c).sum();
            eu + ev
        };
        let zero_energy = projection_energy(0.0);
        let mut best_deg = 0.0f32;
        let mut best_energy = zero_energy;
        let mut sum_energy = 0.0f64;
        for step in -45..45 {
            let deg = step as f32;
            let e = projection_energy(deg);
            sum_energy += e;
            if e > best_energy {
                best_energy = e;
                best_deg = deg;
            }
        }
        let coarse = best_deg;
        for q in -4..=4 {
            let deg = coarse + q as f32 * 0.25;
            let folded = (deg + 45.0).rem_euclid(90.0) - 45.0;
            let e = projection_energy(folded);
            if e > best_energy {
                best_energy = e;
                best_deg = folded;
            }
        }
        let mean_energy = sum_energy / 90.0;
        let angle = if best_energy <= zero_energy * MIN_TILT_GAIN_OVER_UPRIGHT
            || best_energy <= mean_energy * MIN_TILT_GAIN_OVER_MEAN
        {
            0.0
        } else {
            best_deg
        };

        let (sin, cos) = angle.to_radians().sin_cos();
        let (mut along_x, mut along_y) = ((f32::MAX, f32::MIN), (f32::MAX, f32::MIN));
        for &(x, y) in &points {
            let (u, v) = (x * cos + y * sin, y * cos - x * sin);
            along_x = (along_x.0.min(u), along_x.1.max(u));
            along_y = (along_y.0.min(v), along_y.1.max(v));
        }
        let (extent_x, extent_y) = (along_x.1 - along_x.0 + 1.0, along_y.1 - along_y.0 + 1.0);
        let longer_down = if (extent_x - extent_y).abs() < 1.0 {
            height > width
        } else {
            extent_y > extent_x
        };
        let upright = if angle.abs() < UPRIGHT { 0.0 } else { angle };
        let down = 2.0 * extent_y >= extent_x && separated_lines(&ink, upright, true);
        let across = 2.0 * extent_x >= extent_y && separated_lines(&ink, upright, false);
        let vertical = if down == across { longer_down } else { down };
        let solid = ink_count as f32 > 0.8 * extent_x * extent_y;
        let length = if vertical { extent_y } else { extent_x };
        let stroke_width = find_stroke_width(&ink, 0.15);
        let resolution = (stroke_width.unwrap_or(1.0) / length).atan().to_degrees();
        let tilt = if angle.abs() < UPRIGHT || (!solid && angle.abs() < resolution) {
            0.0
        } else {
            angle
        };
        let size = breadth(&ink, vertical, tilt);

        // Exclude both strokes and neural outline when sampling background paper
        // so tightly cropped outlined text never mistakes its outline band for paper.
        let paper_color = sample_paper(
            &crop,
            &ink,
            (!is_solid_box).then_some(self),
            page,
            [left, top, right, bottom],
        );
        let ink_color = sample_ink(&crop, &ink, paper_color);
        let measured_outline = neural_outline.and_then(|ol| {
            measure_neural_outline(page, &ink, [left, top], ol, ink_color, paper_color)
        });

        Some(Typography {
            vertical,
            tilt,
            size,
            ink: ink_color,
            paper: paper_color,
            outline: measured_outline,
        })
    }
}

/// Simple single-pass Otsu split used only when `typography` is called on a
/// solid rectangular mask without stroke cutouts (e.g. synthetic unit tests).
fn solid_box_ink(
    crop: &RgbImage,
    page: &RgbImage,
    [left, top, right, bottom]: [u32; 4],
) -> GrayImage {
    let gray = imageops::grayscale(crop);
    let mut hist = [0.0f32; 256];
    for p in gray.pixels() {
        hist[usize::from(p[0])] += 1.0;
    }
    let threshold = otsu_midpoint(&hist);
    let mut border_luma = Vec::new();
    let x0 = left.saturating_sub(2);
    let y0 = top.saturating_sub(2);
    let x1 = (right + 2).min(page.width());
    let y1 = (bottom + 2).min(page.height());
    for y in y0..y1 {
        for x in x0..x1 {
            if x < left || x >= right || y < top || y >= bottom {
                let [r, g, b] = page[(x, y)].0;
                border_luma.push(
                    ((u32::from(r) * 54 + u32::from(g) * 183 + u32::from(b) * 19) / 256) as u8,
                );
            }
        }
    }
    let dark_is_ink = if border_luma.is_empty() {
        let dark = gray.as_raw().iter().filter(|&&v| v < threshold).count();
        dark <= gray.as_raw().len() / 2
    } else {
        border_luma.sort_unstable();
        border_luma[border_luma.len() / 2] >= threshold
    };
    let ink = GrayImage::from_fn(gray.width(), gray.height(), |x, y| {
        let v = gray[(x, y)][0];
        let is_ink = if dark_is_ink {
            v < threshold
        } else {
            v >= threshold
        };
        Luma([u8::from(is_ink) * 255])
    });
    if ink.as_raw().iter().any(|&p| p != 0) {
        ink
    } else {
        GrayImage::from_pixel(gray.width(), gray.height(), Luma([255]))
    }
}

fn otsu_midpoint(histogram: &[f32; 256]) -> u8 {
    let total: f64 = histogram.iter().map(|&c| f64::from(c)).sum();
    let moment: f64 = histogram
        .iter()
        .enumerate()
        .map(|(t, &c)| t as f64 * f64::from(c))
        .sum();
    let (mut below, mut low_moment) = (0.0, 0.0);
    let (mut best, mut midpoint) = (0.0, 128.0);
    for (tone, &count) in histogram.iter().enumerate().filter(|&(_, &c)| c > 0.0) {
        below += f64::from(count);
        low_moment += tone as f64 * f64::from(count);
        let above = total - below;
        if above == 0.0 {
            break;
        }
        let dark = low_moment / below;
        let light = (moment - low_moment) / above;
        let score = below * above * (light - dark).powi(2);
        if score > best {
            best = score;
            midpoint = (dark + light) / 2.0;
        }
    }
    midpoint.ceil() as u8
}

fn sample_paper(
    crop: &RgbImage,
    ink: &GrayImage,
    combined: Option<&Mask>,
    page: &RgbImage,
    [left, top, right, bottom]: [u32; 4],
) -> Option<[u8; 3]> {
    let sparse = ink.as_raw().iter().filter(|&&p| p != 0).take(129).count() <= 128;
    let edges = sparse.then(|| dilate(ink, Norm::LInf, 2));
    let mut bins = HashMap::<[u8; 3], (u32, [u64; 3])>::new();
    for (x, y, pixel) in crop.enumerate_pixels() {
        let outside_combined = combined.is_none_or(|mask| !mask.contains(left + x, top + y));
        let outside_ink = edges
            .as_ref()
            .map_or_else(|| ink[(x, y)][0] == 0, |e| e[(x, y)][0] == 0);
        if outside_combined && outside_ink {
            let (count, sum) = bins.entry(pixel.0.map(|v| v / 16)).or_default();
            *count += 1;
            for (s, c) in sum.iter_mut().zip(pixel.0) {
                *s += u64::from(c);
            }
        }
    }
    bins.into_iter()
        .map(|(bin, (count, sum))| (count, bin, sum.map(|v| (v / u64::from(count)) as u8)))
        .max_by_key(|&(count, bin, _)| (count, bin))
        .map(|(_, _, color)| color)
        .or_else(|| {
            let [b_left, b_top, b_right, b_bottom] =
                combined.map_or([left, top, right, bottom], |m| {
                    [
                        m.x.min(page.width()),
                        m.y.min(page.height()),
                        (m.x + m.width).min(page.width()),
                        (m.y + m.height).min(page.height()),
                    ]
                });
            let samples: Vec<_> = (b_top.saturating_sub(3)..(b_bottom + 3).min(page.height()))
                .flat_map(|y| {
                    (b_left.saturating_sub(3)..(b_right + 3).min(page.width())).map(move |x| (x, y))
                })
                .filter(|&(x, y)| {
                    (x + 2 < b_left || x >= b_right + 2 || y + 2 < b_top || y >= b_bottom + 2)
                        && combined.is_none_or(|mask| !mask.contains(x, y))
                })
                .map(|(x, y)| page[(x, y)].0)
                .collect();
            (!samples.is_empty()).then(|| color_median(&samples))
        })
}

fn sample_ink(crop: &RgbImage, ink: &GrayImage, paper: Option<[u8; 3]>) -> Option<[u8; 3]> {
    let contrast = |rgb: [u8; 3]| {
        paper.map_or(0, |p| {
            (0..3).map(|c| rgb[c].abs_diff(p[c])).max().unwrap_or(0)
        })
    };
    let peak = ink
        .enumerate_pixels()
        .filter(|&(_, _, p)| p[0] != 0)
        .map(|(x, y, _)| contrast(crop[(x, y)].0))
        .max()
        .unwrap_or(0);
    let mut bins = HashMap::<[u8; 3], (u32, [u64; 3])>::new();
    for (x, y, pixel) in crop.enumerate_pixels() {
        if ink[(x, y)][0] != 0 && u16::from(contrast(pixel.0)) * 4 >= u16::from(peak) * 3 {
            let (count, sum) = bins.entry(pixel.0.map(|v| v / 16)).or_default();
            *count += 1;
            for (s, c) in sum.iter_mut().zip(pixel.0) {
                *s += u64::from(c);
            }
        }
    }
    bins.into_iter()
        .map(|(bin, (count, sum))| (count, bin, sum.map(|v| (v / u64::from(count)) as u8)))
        .max_by_key(|&(count, bin, color)| (count, contrast(color), bin))
        .map(|(_, _, color)| color)
}

/// Measures outline color and pixel width directly from `koharu-layout-3`'s
/// neural outline mask (`ch 1`) around `strokes` (`ch 0`).
fn measure_neural_outline(
    page: &RgbImage,
    strokes: &GrayImage,
    [left, top]: [u32; 2],
    outline: &Mask,
    ink_color: Option<[u8; 3]>,
    paper_color: Option<[u8; 3]>,
) -> Option<Outline> {
    if outline.width == 0 || outline.height == 0 {
        return None;
    }
    let mut colors = Vec::new();
    for ly in 0..outline.height {
        let py = outline.y + ly;
        if py >= page.height() {
            continue;
        }
        let row = (ly * outline.width) as usize;
        for lx in 0..outline.width {
            let px = outline.x + lx;
            if px < page.width() && outline.pixels[row + lx as usize] != 0 {
                colors.push(page[(px, py)].0);
            }
        }
    }
    if colors.len() < 16 {
        return None;
    }
    let color = color_median(&colors);
    let diff = |a: [u8; 3], b: [u8; 3]| (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
    if ink_color.is_some_and(|ink| diff(color, ink) <= 48) {
        return None;
    }
    if paper_color.is_some_and(|paper| diff(color, paper) <= 32) {
        return None;
    }

    // Measure radial thickness from stroke pixels to outer boundary of outline mask.
    let x0 = left.min(outline.x);
    let y0 = top.min(outline.y);
    let x1 = (left + strokes.width()).max(outline.x + outline.width);
    let y1 = (top + strokes.height()).max(outline.y + outline.height);
    let (w, h) = (x1 - x0, y1 - y0);
    let mut stroke_canvas = GrayImage::new(w, h);
    for (x, y, p) in strokes.enumerate_pixels() {
        if p[0] != 0 {
            stroke_canvas.put_pixel(left + x - x0, top + y - y0, Luma([255]));
        }
    }
    let dist_sq = euclidean_squared_distance_transform(&stroke_canvas);
    let mut widths = Vec::new();
    for ly in 0..outline.height {
        let py = outline.y + ly;
        for lx in 0..outline.width {
            let px = outline.x + lx;
            if !outline.contains(px, py) {
                continue;
            }
            let touches_outside = lx == 0
                || ly == 0
                || lx + 1 == outline.width
                || ly + 1 == outline.height
                || !outline.contains(px - 1, py)
                || !outline.contains(px + 1, py)
                || !outline.contains(px, py - 1)
                || !outline.contains(px, py + 1);
            if touches_outside {
                let d = dist_sq[(px - x0, py - y0)][0].sqrt();
                if d >= 1.0 {
                    widths.push(d as f32);
                }
            }
        }
    }
    if widths.len() < 8 {
        return None;
    }
    widths.sort_unstable_by(f32::total_cmp);
    let width = widths[widths.len() / 2].round().max(1.0);
    Some(Outline { color, width })
}

fn color_median(colors: &[[u8; 3]]) -> [u8; 3] {
    let mut hist = [[0u32; 256]; 3];
    for color in colors {
        for (h, ch) in hist.iter_mut().zip(*color) {
            h[usize::from(ch)] += 1;
        }
    }
    let count = colors.len();
    let pick = |h: &[u32; 256], mut rank: usize| -> u8 {
        for (v, &c) in h.iter().enumerate() {
            if rank < c as usize {
                return v as u8;
            }
            rank -= c as usize;
        }
        u8::MAX
    };
    std::array::from_fn(|c| {
        let lo = pick(&hist[c], (count - 1) / 2);
        let hi = pick(&hist[c], count / 2);
        ((u16::from(lo) + u16::from(hi)) / 2) as u8
    })
}

fn breadth(ink: &GrayImage, vertical: bool, tilt: f32) -> f32 {
    let lines = lines(ink, vertical, tilt);
    let middle = median(&lines).expect("the profile's peak is a run").breadth;
    let broad: Vec<Line> = lines
        .into_iter()
        .filter(|line| line.breadth >= middle)
        .collect();
    median(&broad).expect("the median line is broad").breadth as f32
}

struct Line {
    start: usize,
    breadth: usize,
    length: f32,
    ink: u32,
}

fn lines(ink: &GrayImage, vertical: bool, tilt: f32) -> Vec<Line> {
    let (sin, cos) = tilt.to_radians().sin_cos();
    let points: Vec<(f32, f32, u32, u32)> = ink
        .enumerate_pixels()
        .filter(|(_, _, pixel)| pixel.0[0] != 0)
        .map(|(x, y, _)| {
            let (fx, fy) = (x as f32, y as f32);
            let (u, v) = (fx * cos + fy * sin, fy * cos - fx * sin);
            if vertical { (u, v, x, y) } else { (v, u, x, y) }
        })
        .collect();
    let low = points
        .iter()
        .map(|&(across, ..)| across)
        .fold(f32::MAX, f32::min);
    let mut profile = Vec::<u32>::new();
    for &(across, ..) in &points {
        let bin = (across - low) as usize;
        if profile.len() <= bin {
            profile.resize(bin + 1, 0);
        }
        profile[bin] += 1;
    }
    let peak = profile.iter().copied().max().unwrap_or(0);
    let runs = |gap| {
        let mut lines = Vec::new();
        let mut start = None;
        for (bin, &count) in profile.iter().chain([&0]).enumerate() {
            match (count > gap, start) {
                (true, None) => start = Some(bin),
                (false, Some(from)) => {
                    lines.push(Line {
                        start: from,
                        breadth: bin - from,
                        length: 0.0,
                        ink: profile[from..bin].iter().sum(),
                    });
                    start = None;
                }
                _ => {}
            }
        }
        lines
    };
    let measure_lengths = |lines: &mut [Line]| {
        let mut line_of = vec![None; profile.len()];
        for (index, line) in lines.iter().enumerate() {
            line_of[line.start..line.start + line.breadth].fill(Some(index));
        }
        let mut reach = vec![(f32::MAX, f32::MIN); lines.len()];
        for &(across, along, ..) in &points {
            if let Some(index) = line_of[(across - low) as usize] {
                reach[index] = (reach[index].0.min(along), reach[index].1.max(along));
            }
        }
        for (line, (first, last)) in lines.iter_mut().zip(reach) {
            line.length = last - first + 1.0;
        }
    };
    let merge_connected = |lines: Vec<Line>, max_valley: Option<usize>, gap: u32| -> Vec<Line> {
        let bridgeable = |left: &Line, right: &Line| {
            let valley = &profile[left.start + left.breadth..right.start];
            max_valley.is_none_or(|limit| valley.len() <= limit)
                && valley.iter().all(|&n| 2 * n > gap)
        };
        if !lines.windows(2).any(|pair| bridgeable(&pair[0], &pair[1])) {
            return lines;
        }
        let labels = connected_components(ink, Connectivity::Eight, Luma([0]));
        let count = labels.pixels().map(|label| label[0]).max().unwrap_or(0) as usize;
        let mut spans = vec![(usize::MAX, 0); count + 1];
        let mut in_bin = vec![Vec::new(); profile.len()];
        for &(across, along, x, y) in &points {
            let bin = (across - low) as usize;
            let label = labels[(x, y)][0] as usize;
            in_bin[bin].push((label, along.round() as i32));
            let (first, last) = &mut spans[label];
            *first = (*first).min(bin);
            *last = (*last).max(bin);
        }
        let merge: Vec<_> = lines
            .windows(2)
            .map(|pair| {
                let [left, right] = [&pair[0], &pair[1]];
                if !bridgeable(left, right) {
                    return false;
                }
                let left_end = left.start + left.breadth;
                let side_shared = |line: &Line| {
                    let shared = in_bin[line.start..line.start + line.breadth]
                        .iter()
                        .flatten()
                        .filter(|&&(label, _)| {
                            let (first, last) = spans[label];
                            first < left_end && last >= right.start
                        })
                        .count();
                    if 2 * shared < line.ink as usize {
                        return false;
                    }
                    if max_valley.is_some() {
                        return true;
                    }
                    let (mut min_row, mut max_row) = (i32::MAX, i32::MIN);
                    let mut shared_rows = Vec::new();
                    for &(label, row) in in_bin[line.start..line.start + line.breadth]
                        .iter()
                        .flatten()
                    {
                        min_row = min_row.min(row);
                        max_row = max_row.max(row);
                        let (first, last) = spans[label];
                        if first < left_end && last >= right.start {
                            shared_rows.push(row);
                        }
                    }
                    shared_rows.sort_unstable();
                    shared_rows.dedup();
                    let line_span = (max_row - min_row + 1).max(1) as usize;
                    2 * shared_rows.len() >= line_span
                };
                if max_valley.is_some() {
                    [left, right].into_iter().any(side_shared)
                } else {
                    [left, right].into_iter().all(side_shared)
                }
            })
            .collect();
        let mut merged: Vec<Line> = Vec::with_capacity(lines.len());
        for (line, join) in lines.into_iter().zip(std::iter::once(false).chain(merge)) {
            if join {
                let previous = merged.last_mut().expect("the valley follows a run");
                let end = previous.start + previous.breadth;
                previous.breadth = line.start + line.breadth - previous.start;
                previous.ink += line.ink + profile[end..line.start].iter().sum::<u32>();
            } else {
                merged.push(line);
            }
        }
        merged
    };
    let mut gap = peak / 8;
    let mut lines = runs(gap);
    if lines.iter().any(|line| 2 * line.breadth > profile.len()) {
        let stronger_gap = peak / 4;
        let mut tighter = merge_connected(runs(stronger_gap), None, stronger_gap);
        measure_lengths(&mut tighter);
        let breadth = median(&tighter).expect("the peak is a run").breadth;
        let long = tighter.iter().filter(|line| {
            2 * line.breadth > breadth
                && line.breadth < 2 * breadth
                && line.length >= 3.0 * breadth as f32
        });
        if long.take(3).count() == 3 {
            lines = tighter;
            gap = stronger_gap;
        }
    }
    lines = merge_connected(lines, Some(4), gap);
    if let Some(first) = lines.first_mut() {
        let end = first.start + first.breadth;
        let start = (0..first.start)
            .rev()
            .take_while(|&i| 2 * profile[i] > gap)
            .last()
            .unwrap_or(first.start);
        first.ink += profile[start..first.start].iter().sum::<u32>();
        first.start = start;
        first.breadth = end - start;
    }
    if let Some(last) = lines.last_mut() {
        let end = last.start + last.breadth;
        let tail = profile[end..].iter().take_while(|&&n| 2 * n > gap);
        for &n in tail {
            last.breadth += 1;
            last.ink += n;
        }
    }
    measure_lengths(&mut lines);
    lines
}

fn median(lines: &[Line]) -> Option<&Line> {
    let mut ordered: Vec<&Line> = lines.iter().collect();
    ordered.sort_unstable_by_key(|line| (line.breadth, line.ink));
    let total: u32 = lines.iter().map(|line| line.ink).sum();
    let mut seen = 0;
    ordered.into_iter().find(|line| {
        seen += line.ink;
        2 * seen >= total
    })
}

fn separated_lines(ink: &GrayImage, tilt: f32, vertical: bool) -> bool {
    let broad = |lines: Vec<Line>| -> Vec<Line> {
        let Some(middle) = median(&lines).map(|line| line.breadth) else {
            return lines;
        };
        lines
            .into_iter()
            .filter(|line| 2 * line.breadth > middle)
            .collect()
    };
    let (along, across) = (
        broad(lines(ink, vertical, tilt)),
        broad(lines(ink, !vertical, tilt)),
    );
    let Some(line) = median(&along) else {
        return false;
    };
    let between = |lines: &[Line]| {
        let mut gaps: Vec<f32> = lines
            .windows(2)
            .map(|pair| (pair[1].start - pair[0].start - pair[0].breadth) as f32)
            .collect();
        gaps.sort_unstable_by(f32::total_cmp);
        match gaps.len() {
            0 => 0.0,
            count if count % 2 == 0 => (gaps[count / 2 - 1] + gaps[count / 2]) / 2.0,
            count => gaps[count / 2],
        }
    };
    let (line_gap, glyph_gap) = (between(&along), between(&across));
    let glyphs = if along.len() >= 3 { 2.5 } else { 3.0 };
    line.length >= glyphs * line.breadth as f32
        && line_gap > glyph_gap
        && line_gap >= 1.5 * glyph_gap
}

fn find_stroke_width(ink: &GrayImage, threshold: f32) -> Option<f32> {
    let mut background = GrayImage::from_pixel(ink.width() + 2, ink.height() + 2, Luma([255]));
    for (x, y, pixel) in ink.enumerate_pixels() {
        background.put_pixel(x + 1, y + 1, Luma([u8::from(pixel[0] == 0) * 255]));
    }
    let distances = distance_transform(&background, Norm::LInf);
    let mut histogram = [0usize; 256];
    for distance in distances.pixels() {
        histogram[usize::from(distance[0])] += 1;
    }
    let area: usize = histogram[1..].iter().sum();
    let boundary = histogram[1];
    if boundary < 2 {
        return None;
    }
    let deepest = (1..256).rfind(|&d| histogram[d] as f32 > threshold * boundary as f32)?;
    let last = histogram[deepest] + histogram.get(deepest + 1).copied().unwrap_or(0);
    let distance_width = 2.0 * (deepest as f32 - 1.0 + last as f32 / boundary as f32);
    Some((area as f32 / (boundary / 2) as f32 + distance_width) * 0.5)
}
