//! Page-level lettering coordination: room allocation, page median sizing,
//! sibling matching, and collision clearance against neighboring text and balloon walls.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use kurbo::{Affine, Point, Rect};
use rayon::prelude::*;

use crate::{
    bubble::{GeometryFrame, contour, expanded_cell, geometry_frame, page_polygon},
    fonts::{Font, Fonts},
    layout::{HyphenationPolicy, TextLayout},
    render::{CompiledPage, FlowShare, LetteringIntent, TextDraft, text_placement},
    text_renderer::{TextNodeDescriptor, TextSetting},
    types::Bounds,
};

const MARGINS: [f32; 3] = [1.0, 0.875, 0.75];
const NEAR: f32 = 0.9;
const ROOMY: f32 = 1.15;
const ALIKE: f32 = 0.85;

/// Axial bounds reject distant obstacles before clipping their actual polygons.
pub(crate) struct Polygon<P> {
    points: P,
    bounds: Rect,
}

type InkBox = Polygon<[Point; 4]>;
pub(crate) type BalloonOutline = Polygon<Vec<Point>>;

impl<P: AsRef<[Point]>> Polygon<P> {
    fn new(points: P) -> Self {
        let vertices = points.as_ref();
        let bounds = vertices
            .iter()
            .fold(Rect::from_points(vertices[0], vertices[0]), |r, &p| {
                r.union_pt(p)
            });
        Self { points, bounds }
    }
}

impl BalloonOutline {
    pub(crate) fn from_points(points: &[[f64; 2]]) -> Self {
        Self::new(points.iter().map(|&[x, y]| Point::new(x, y)).collect())
    }
}

impl InkBox {
    fn from_rect(rect: Rect, onto: Affine) -> Self {
        Self::new(
            [
                Point::new(rect.x0, rect.y0),
                Point::new(rect.x1, rect.y0),
                Point::new(rect.x1, rect.y1),
                Point::new(rect.x0, rect.y1),
            ]
            .map(|p| onto * p),
        )
    }

    fn area(&self) -> f64 {
        let [a, b, _, d] = self.points;
        (b - a).cross(d - a)
    }

    /// Clip the obstacle against the four inward half-planes of the ink box.
    fn overlap(&self, obstacle: &Polygon<impl AsRef<[Point]>>) -> f64 {
        if self.bounds.intersect(obstacle.bounds).is_zero_area() {
            return 0.0;
        }
        let mut polygon = obstacle.points.as_ref().to_vec();
        let mut clipped = Vec::with_capacity(polygon.len() + 4);
        for (a, b) in self.points.iter().zip(self.points.iter().cycle().skip(1)) {
            let Some(mut prev) = polygon.last().copied() else {
                return 0.0;
            };
            let side = |p: Point| (*b - *a).cross(p - *a);
            let mut before = side(prev);
            for &point in &polygon {
                let after = side(point);
                if (before < 0.0) != (after < 0.0) {
                    clipped.push(prev.lerp(point, before / (before - after)));
                }
                if after >= 0.0 {
                    clipped.push(point);
                }
                prev = point;
                before = after;
            }
            std::mem::swap(&mut polygon, &mut clipped);
            clipped.clear();
        }
        polygon
            .windows(2)
            .map(|edge| (edge[0] - polygon[0]).cross(edge[1] - polygon[0]))
            .sum::<f64>()
            .abs()
            * 0.5
    }
}

struct Measured {
    setting: TextSetting,
    size: f32,
    overflow: bool,
    empty: bool,
    ink: Vec<InkBox>,
}

struct Lettering {
    index: usize,
    fonts: Vec<Font>,
    measured: Measured,
    floor: Option<f32>,
}

fn measure(
    text: &TextNodeDescriptor,
    frame: GeometryFrame,
    fonts: &[Font],
    setting: TextSetting,
) -> Result<Measured> {
    let positioned = text.position(fonts, setting)?;
    let run = positioned.run;
    let onto = text_placement(frame)
        * Affine::translate((f64::from(positioned.x), f64::from(positioned.y)));
    let air = f64::from(run.font_size) / 8.0;
    let ink = run
        .lines
        .iter()
        .filter_map(|line| {
            let (x0, y0, x1, y1) =
                TextLayout::ink_bounds(run.font_size, std::slice::from_ref(line))?;
            Some(InkBox::from_rect(
                Rect::new(x0.into(), y0.into(), x1.into(), y1.into()).inflate(air, air),
                onto,
            ))
        })
        .collect();
    let empty = if text.writing_mode.is_vertical() {
        run.width < text.width * 0.5
    } else {
        run.height < text.height * 0.5
    };
    Ok(Measured {
        setting: TextSetting {
            size: Some(run.font_size),
            exact: true,
            breaking: run.breaking,
            wrap_width: run.wrap_width,
            ..setting
        },
        size: run.font_size,
        overflow: !run.fits()
            || text
                .source_area
                .is_some_and(|area| run.width * run.height > area),
        empty,
        ink,
    })
}

impl FlowShare {
    fn geometry(&self, reach: f32) -> (Vec<[f64; 2]>, GeometryFrame) {
        let points = expanded_cell(&self.wall, &self.cell, reach);
        let geometry = page_polygon(self.frame, &points);
        let frame = geometry_frame(&geometry, Some(self.frame.angle_degrees))
            .expect("a flow cell has positive extent");
        (geometry, frame)
    }
}

fn set_room(text: &mut TextNodeDescriptor, geometry: &[[f64; 2]], frame: GeometryFrame) {
    text.width = frame.bounds.width;
    text.height = frame.bounds.height;
    text.balloon_contour = Some(contour(geometry, frame));
}

pub(crate) fn coordinate(mut page: CompiledPage, fonts: &Fonts) -> Result<CompiledPage> {
    let mut jobs = page
        .texts
        .par_iter()
        .enumerate()
        .map(|(index, draft)| -> Result<Lettering> {
            let text = &draft.descriptor;
            let fonts = text.resolve_fonts(fonts)?;
            let setting = TextSetting {
                size: text
                    .balloon_contour
                    .is_none()
                    .then_some(text.width.min(text.height)),
                breaking: HyphenationPolicy::Disabled,
                ..Default::default()
            };
            let measured = measure(text, draft.frame, &fonts, setting)?;
            Ok(Lettering {
                index,
                fonts,
                measured,
                floor: None,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let page_size = dialogue_size(&jobs, &page);

    for job in &jobs {
        let draft = &mut page.texts[job.index];
        if let (Some(share), Some(size)) = (&draft.intent.share, page_size) {
            let (geometry, frame) = share.geometry(size * 0.5);
            set_room(&mut draft.descriptor, &geometry, frame);
            draft.geometry = geometry;
            draft.frame = frame;
        }
    }
    jobs.par_iter_mut().try_for_each(|job| -> Result<()> {
        let draft = &page.texts[job.index];
        let text = &draft.descriptor;
        let at = |setting| measure(text, draft.frame, &job.fonts, setting);
        if text.balloon_contour.is_some() {
            let target = page_size.unwrap_or(job.measured.size);
            (job.measured, job.floor) = balloon(text, target, at)?;
        } else {
            job.measured = free(text, &draft.intent, page_size, at)?;
            job.floor =
                Some((job.measured.size * 0.5).max(text.minimum_font_size.min(job.measured.size)));
        }
        Ok(())
    })?;
    let groups = together(&mut jobs, &page)?;
    clear(&mut jobs, &page, groups)?;
    for job in jobs {
        let draft = &mut page.texts[job.index];
        draft.descriptor.setting = job.measured.setting;
        if let Some(room) = draft.descriptor.setting.room.take() {
            draft.geometry = page_polygon(draft.frame, &room.corners());
            draft.frame = geometry_frame(&draft.geometry, Some(draft.frame.angle_degrees))
                .context("free text room has no extent")?;
            draft.descriptor.width = room.width;
            draft.descriptor.height = room.height;
        }
    }
    Ok(page)
}

fn visible(draft: &TextDraft) -> bool {
    let text = &draft.descriptor;
    text.foreground_color[3] > 0
        || text
            .stroke
            .is_some_and(|stroke| stroke.width_px > 0.0 && stroke.color[3] > 0)
}

fn dialogue_size(jobs: &[Lettering], page: &CompiledPage) -> Option<f32> {
    let candidates = jobs
        .iter()
        .filter(|j| visible(&page.texts[j.index]) && !j.measured.ink.is_empty());
    let balloons = candidates
        .clone()
        .any(|j| page.texts[j.index].intent.balloon.is_some());
    let mut sizes: Vec<_> = candidates
        .filter(|j| !balloons || page.texts[j.index].intent.balloon.is_some())
        .map(|j| j.measured.size)
        .collect();
    sizes.sort_by(f32::total_cmp);
    sizes.get(sizes.len() / 2).copied()
}

fn balloon(
    text: &TextNodeDescriptor,
    page: f32,
    at: impl Fn(TextSetting) -> Result<Measured>,
) -> Result<(Measured, Option<f32>)> {
    let mut whole = None;
    for margin in MARGINS {
        let trial = at(TextSetting {
            margin,
            breaking: HyphenationPolicy::Disabled,
            ..Default::default()
        })?;
        let roomy = trial.size >= ROOMY * page && !trial.overflow;
        if whole
            .as_ref()
            .is_none_or(|best: &Measured| best.overflow || trial.size >= best.size)
        {
            whole = Some(trial);
        }
        if roomy {
            break;
        }
    }
    let mut best = whole.expect("there is a default margin");
    if best.size < NEAR * page || best.overflow {
        let words = best.size;
        for margin in MARGINS {
            let trial = at(TextSetting {
                size: Some(page),
                margin,
                ..Default::default()
            })?;
            if !trial.overflow
                && (best.overflow || (trial.size >= 1.1 * words && trial.size > best.size))
            {
                best = trial;
                if best.size >= 0.999 * page {
                    break;
                }
            }
        }
    }
    let held = best.size;
    let mut floor = None;
    if best.overflow || best.size < NEAR * page {
        best = at(TextSetting {
            size: Some(page),
            exact: true,
            margin: 0.75,
            ..Default::default()
        })?;
        floor = Some(held.min(page));
    }
    if let Some(source) = text.source_font_size.filter(|size| *size > best.size)
        && best.empty
    {
        for margin in MARGINS {
            let source_fit = at(TextSetting {
                size: Some(source),
                exact: true,
                margin,
                breaking: HyphenationPolicy::Disabled,
                ..Default::default()
            })?;
            if !source_fit.overflow {
                return Ok((source_fit, Some(best.size)));
            }
        }
        let mut low = best.size;
        let mut high = source;
        let setting = TextSetting {
            exact: true,
            margin: 0.75,
            ..Default::default()
        };
        let mut grown = at(TextSetting {
            size: Some(high),
            ..setting
        })?;
        if !grown.empty {
            for _ in 0..8 {
                let middle = (low + high) * 0.5;
                let trial = at(TextSetting {
                    size: Some(middle),
                    ..setting
                })?;
                if trial.empty {
                    low = middle;
                } else {
                    high = middle;
                    grown = trial;
                }
            }
        }
        floor = Some(floor.unwrap_or(best.size));
        best = grown;
    }
    Ok((best, floor))
}

fn free(
    text: &TextNodeDescriptor,
    intent: &LetteringIntent,
    page: Option<f32>,
    at: impl Fn(TextSetting) -> Result<Measured>,
) -> Result<Measured> {
    let source = text.source_font_size;
    let size = page.into_iter().chain(source).reduce(f32::max);
    let setting = TextSetting {
        size,
        ..Default::default()
    };
    let Some(own) = intent.original_room else {
        return at(setting);
    };
    if text.writing_mode.is_vertical() {
        return at(TextSetting {
            room: Some(own),
            ..setting
        });
    }
    let widest = Bounds {
        x: 0.0,
        y: 0.0,
        width: text.width,
        height: text.height,
    };
    let mut rooms = Vec::new();
    for across in 0..=4 {
        for along in 0..=16 {
            let x = along as f32 / 16.0;
            let y = across as f32 / 4.0;
            let room = Bounds {
                x: own.x * (1.0 - x),
                y: own.y * (1.0 - y),
                width: own.width + (widest.width - own.width) * x,
                height: own.height + (widest.height - own.height) * y,
            };
            if rooms.last() != Some(&room) && (along == 0 || own.width != widest.width) {
                rooms.push(room);
            }
        }
        if own.height == widest.height {
            break;
        }
    }
    let target = size.unwrap_or(own.width.min(own.height));
    let clean = TextSetting {
        breaking: HyphenationPolicy::Disabled,
        ..setting
    };
    for &room in &rooms {
        let trial = at(TextSetting {
            size: Some(target),
            exact: true,
            room: Some(room),
            ..clean
        })?;
        if !trial.overflow {
            return Ok(trial);
        }
    }
    let mut held = at(TextSetting {
        room: Some(widest),
        ..clean
    })?;
    if held.size < NEAR * target || held.overflow {
        let broken = at(TextSetting {
            room: Some(widest),
            ..setting
        })?;
        if !broken.overflow && (held.overflow || broken.size >= 1.1 * held.size) {
            held = broken;
        }
    }
    for room in rooms {
        let trial = at(TextSetting {
            size: Some(held.size),
            exact: true,
            breaking: held.setting.breaking,
            room: Some(room),
            ..setting
        })?;
        if !trial.overflow {
            return Ok(trial);
        }
    }
    Ok(held)
}

fn coverage<'a>(
    mut trials: impl Iterator<Item = &'a Measured> + Clone,
    sheet: &InkBox,
    obstacles: &[&InkBox],
    walls: &[&BalloonOutline],
) -> f64 {
    let mut score = 0.0;
    while let Some(trial) = trials.next() {
        for line in &trial.ink {
            if !sheet.bounds.contains_rect(line.bounds) {
                score += (line.area() - line.overlap(sheet)).max(0.0);
            }
            let siblings = trials.clone().flat_map(|next| &next.ink);
            score += obstacles
                .iter()
                .copied()
                .chain(siblings)
                .map(|other| line.overlap(other))
                .sum::<f64>();
            score += walls.iter().map(|wall| line.overlap(wall)).sum::<f64>();
        }
    }
    score
}

fn clear(
    jobs: &mut [Lettering],
    page: &CompiledPage,
    mut groups: Vec<(Vec<usize>, bool)>,
) -> Result<()> {
    let sheet = InkBox::from_rect(
        Rect::new(0.0, 0.0, page.width.into(), page.height.into()),
        Affine::IDENTITY,
    );
    let rank = |j: &Lettering| {
        if page.texts[j.index].intent.balloon.is_none() {
            1
        } else {
            2
        }
    };
    groups.sort_by(|(a, _), (b, _)| {
        rank(&jobs[a[0]]).cmp(&rank(&jobs[b[0]])).then_with(|| {
            let area = |group: &[usize]| {
                group
                    .iter()
                    .flat_map(|&i| &jobs[i].measured.ink)
                    .map(InkBox::area)
                    .sum::<f64>()
            };
            area(b).total_cmp(&area(a))
        })
    });
    for (group, check_walls) in groups {
        let first = &jobs[group[0]];
        let draft = &page.texts[first.index];
        let text = &draft.descriptor;
        let intent = &draft.intent;
        let obstacles: Vec<_> = jobs
            .iter()
            .enumerate()
            .filter(|(i, j)| !group.contains(i) && visible(&page.texts[j.index]))
            .flat_map(|(_, j)| &j.measured.ink)
            .collect();
        let all_walls: Vec<_> = page
            .balloons
            .iter()
            .filter(|(id, _)| Some(*id) != intent.balloon)
            .map(|(_, wall)| wall)
            .collect();
        let initial_walls: &[&BalloonOutline] = if check_walls { &all_walls } else { &[] };
        let mut score = coverage(
            group.iter().map(|&i| &jobs[i].measured),
            &sheet,
            &obstacles,
            initial_walls,
        );
        if score <= 0.000001 {
            continue;
        }
        let trial_walls: Vec<_> = if check_walls {
            all_walls
        } else {
            all_walls
                .into_iter()
                .filter(|wall| {
                    group.iter().all(|&i| {
                        jobs[i]
                            .measured
                            .ink
                            .iter()
                            .all(|line| line.overlap(wall) <= 0.000001)
                    })
                })
                .collect()
        };
        let high = first.measured.size;
        let low = group
            .iter()
            .filter_map(|&i| jobs[i].floor)
            .reduce(f32::max)
            .unwrap_or(text.minimum_font_size)
            .min(high);
        let at = |em| -> Result<Vec<Measured>> {
            group
                .iter()
                .map(|&i| {
                    let job = &jobs[i];
                    let draft = &page.texts[job.index];
                    let text = &draft.descriptor;
                    measure(
                        text,
                        draft.frame,
                        &job.fonts,
                        TextSetting {
                            size: Some(em),
                            exact: text.balloon_contour.is_some(),
                            wrap_width: None,
                            ..job.measured.setting
                        },
                    )
                })
                .collect()
        };
        let cost = |trial: &[Measured]| coverage(trial.iter(), &sheet, &obstacles, &trial_walls);
        let hits_guarded_wall = |trial: &[Measured]| -> bool {
            !check_walls
                && trial.iter().any(|measured| {
                    measured
                        .ink
                        .iter()
                        .any(|line| trial_walls.iter().any(|wall| line.overlap(wall) > 0.000001))
                })
        };
        let mut best = None;
        for step in 1..=8 {
            let em = high - (high - low) * step as f32 / 8.0;
            let trial = at(em)?;
            if hits_guarded_wall(&trial) {
                continue;
            }
            let covered = cost(&trial);
            if covered < score {
                score = covered;
                best = Some(trial);
                if covered <= 0.000001 {
                    let (mut l, mut h) = (em, em + (high - low) / 8.0);
                    for _ in 0..8 {
                        let middle = (l + h) * 0.5;
                        let trial = at(middle)?;
                        if !hits_guarded_wall(&trial) && cost(&trial) <= 0.000001 {
                            l = middle;
                            best = Some(trial);
                        } else {
                            h = middle;
                        }
                    }
                    break;
                }
            }
        }
        if let Some(best) = best {
            for (i, measured) in group.into_iter().zip(best) {
                jobs[i].measured = measured;
            }
        }
    }
    Ok(())
}

fn together(jobs: &mut [Lettering], page: &CompiledPage) -> Result<Vec<(Vec<usize>, bool)>> {
    let mut movable = Vec::new();
    let mut balloons = BTreeMap::<usize, Vec<(usize, f32)>>::new();
    for (i, job) in jobs.iter().enumerate() {
        let draft = &page.texts[job.index];
        if !visible(draft) {
            continue;
        }
        let text = &draft.descriptor;
        if let Some(id) = draft.intent.balloon {
            balloons
                .entry(id)
                .or_default()
                .push((i, text.source_font_size.unwrap_or(text.minimum_font_size)));
        } else if job.floor.is_some() {
            movable.push((vec![i], true));
        }
    }
    for members in balloons.values_mut() {
        members.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut rest = members.as_slice();
        while let Some(&(_, largest)) = rest.first() {
            let end = rest.partition_point(|&(_, source)| source >= largest * ALIKE);
            let (group, next) = rest.split_at(end);
            rest = next;
            let least = group
                .iter()
                .map(|&(i, _)| jobs[i].measured.size)
                .fold(f32::INFINITY, f32::min);
            let check_walls = group
                .iter()
                .any(|&(i, _)| jobs[i].floor.is_some() || jobs[i].measured.size > least);
            movable.push((group.iter().map(|&(i, _)| i).collect(), check_walls));
            for &(i, _) in group {
                let job = &mut jobs[i];
                if job.measured.size > least {
                    let draft = &page.texts[job.index];
                    job.floor = job.floor.filter(|&floor| floor <= least);
                    job.measured = measure(
                        &draft.descriptor,
                        draft.frame,
                        &job.fonts,
                        TextSetting {
                            size: Some(least),
                            exact: true,
                            wrap_width: None,
                            ..job.measured.setting
                        },
                    )?;
                }
            }
        }
    }
    Ok(movable)
}
