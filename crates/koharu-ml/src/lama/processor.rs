//! IOPaint-compatible LaMa preprocessing, crop orchestration, and postprocessing.
//!
//! Original implementations:
//! https://github.com/Sanster/IOPaint/blob/61a759fb3f332bacdce8b2813f4837495c9b86e0/iopaint/model/base.py#L57-L192
//! https://github.com/Sanster/IOPaint/blob/61a759fb3f332bacdce8b2813f4837495c9b86e0/iopaint/helper.py#L187-L267

use anyhow::{Context, Result, anyhow, ensure};
use fast_image_resize::{
    FilterType, ResizeAlg, ResizeOptions,
    pixels::{U8, U8x3},
};
use image::{DynamicImage, GrayImage, Luma, RgbImage};
use imageproc::{
    contours::{BorderType, find_contours_with_threshold},
    distance_transform::Norm,
    morphology::dilate,
};
use koharu_torch::{Device, Kind, Tensor};

use super::{
    config::{HDStrategy, InpaintRequest},
    model::Model,
};

const HALO_RING_RADIUS: u8 = 6;
const SIGNED_DIST_MAX: f32 = 64.0;

#[derive(Debug)]
pub(super) struct InpaintModel {
    device: Device,
}

/// IOPaint's HD strategies around `forward`, which inpaints one crop.
pub(super) fn inpaint(
    image: &DynamicImage,
    mask: &GrayImage,
    config: &InpaintRequest,
    mut forward: impl FnMut(&RgbImage, &GrayImage) -> Result<RgbImage>,
) -> Result<RgbImage> {
    let image = image.to_rgb8();
    ensure!(
        image.dimensions() == mask.dimensions(),
        "image and mask dimensions differ: image={:?}, mask={:?}",
        image.dimensions(),
        mask.dimensions()
    );
    ensure!(
        image.width() > 0 && image.height() > 0,
        "image dimensions must be non-zero"
    );

    match config.hd_strategy {
        HDStrategy::Crop
            if image.width().max(image.height()) > config.hd_strategy_crop_trigger_size =>
        {
            let boxes = boxes_from_mask(mask);
            let mut crop_results = Vec::with_capacity(boxes.len());
            for bounding_box in boxes {
                let crop_box = crop_box(
                    image.width(),
                    image.height(),
                    bounding_box,
                    config.hd_strategy_crop_margin,
                );
                let [left, top, right, bottom] = crop_box;
                let crop_image =
                    image::imageops::crop_imm(&image, left, top, right - left, bottom - top)
                        .to_image();
                let crop_mask =
                    image::imageops::crop_imm(mask, left, top, right - left, bottom - top)
                        .to_image();
                crop_results.push((forward(&crop_image, &crop_mask)?, crop_box));
            }

            let mut result = image;
            for (crop_result, [left, top, _, _]) in crop_results {
                image::imageops::replace(&mut result, &crop_result, left.into(), top.into());
            }
            Ok(result)
        }
        HDStrategy::Resize
            if image.width().max(image.height()) > config.hd_strategy_resize_limit =>
        {
            let (width, height) = resize_dimensions(
                image.width(),
                image.height(),
                config.hd_strategy_resize_limit,
            );
            let resized_image = resize_rgb(&image, width, height)?;
            let resized_mask = resize_gray(mask, width, height)?;
            let resized_result = forward(&resized_image, &resized_mask)?;
            let mut result = resize_rgb(&resized_result, image.width(), image.height())?;
            let binary_mask = GrayImage::from_fn(mask.width(), mask.height(), |x, y| {
                Luma([if mask.get_pixel(x, y)[0] >= 127 {
                    255
                } else {
                    0
                }])
            });
            let keep_ring = dilate(&binary_mask, Norm::L1, HALO_RING_RADIUS);
            for (index, value) in keep_ring.as_raw().iter().enumerate() {
                if *value == 0 {
                    let offset = index * 3;
                    result.as_flat_samples_mut().samples[offset..offset + 3]
                        .copy_from_slice(&image.as_raw()[offset..offset + 3]);
                }
            }
            Ok(result)
        }
        _ => forward(&image, mask),
    }
}

impl InpaintModel {
    pub(super) fn new(device: Device) -> Self {
        Self { device }
    }

    pub(super) fn pad_forward(
        &self,
        model: &Model,
        image: &RgbImage,
        mask: &GrayImage,
    ) -> Result<RgbImage> {
        let width = image.width();
        let height = image.height();
        let pad_width = ceil_modulo(width, 8);
        let pad_height = ceil_modulo(height, 8);
        let image_tensor = Tensor::from_slice(image.as_raw())
            .view([i64::from(height), i64::from(width), 3])
            .to_device(self.device)
            .permute([2, 0, 1])
            .unsqueeze(0)
            .contiguous();
        let mask_pixels = mask.as_raw();
        let mut padded_mask = vec![0f32; pad_width as usize * pad_height as usize];
        for y in 0..pad_height as usize {
            let src_row = symmetric_index(y as u32, height) as usize * width as usize;
            let dst_row = y * pad_width as usize;
            for x in 0..pad_width as usize {
                let src_x = symmetric_index(x as u32, width) as usize;
                padded_mask[dst_row + x] = if mask_pixels[src_row + src_x] > 0 {
                    1.0
                } else {
                    0.0
                };
            }
        }
        let sdist = signed_distance(&padded_mask, pad_width as usize, pad_height as usize);
        let model_image = pad_img_to_modulo(image_tensor.to_kind(Kind::Float) / 255.0, 8);
        let model_mask = Tensor::from_slice(&padded_mask)
            .view([1, 1, i64::from(pad_height), i64::from(pad_width)])
            .to_device(self.device);
        let model_sdist = Tensor::from_slice(&sdist)
            .view([1, 1, i64::from(pad_height), i64::from(pad_width)])
            .to_device(self.device);
        let output = (model
            .forward(&model_image, &model_mask, &model_sdist)
            .narrow(2, 0, i64::from(height))
            .narrow(3, 0, i64::from(width))
            .clamp(0.0, 1.0)
            * 255.0)
            .round()
            .to_kind(Kind::Uint8);
        post_process(&output, width, height)
    }
}

/// Exact normalized 2D Euclidean signed distance matching
/// `clip((edt(mask) - edt(!mask)) / 64.0, -1.0, 1.0)` in `scipy.ndimage`.
pub(super) fn signed_distance(mask: &[f32], width: usize, height: usize) -> Vec<f32> {
    let n = width * height;
    debug_assert_eq!(mask.len(), n);
    let inside_count = mask.iter().filter(|&&v| v > 0.5).count();
    if inside_count == 0 {
        return vec![-1.0; n];
    }
    if inside_count == n {
        return vec![1.0; n];
    }
    let d_in = edt_2d(mask, width, height, true);
    let d_out = edt_2d(mask, width, height, false);
    d_in.into_iter()
        .zip(d_out)
        .map(|(inside, outside)| ((inside - outside) / SIGNED_DIST_MAX).clamp(-1.0, 1.0))
        .collect()
}

fn edt_2d(mask: &[f32], width: usize, height: usize, foreground: bool) -> Vec<f32> {
    // 1e12 fits well below f64's 2^53 exact integer limit while exceeding any
    // squared pixel distance on manga pages.
    const INF: f64 = 1e12;
    let mut grid = vec![0.0f64; width * height];
    for (dst, &val) in grid.iter_mut().zip(mask) {
        let is_fg = if foreground { val > 0.5 } else { val <= 0.5 };
        *dst = if is_fg { INF } else { 0.0 };
    }
    let max_dim = width.max(height);
    let mut f = vec![0.0f64; max_dim];
    let mut d = vec![0.0f64; max_dim];
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0f64; max_dim + 1];

    // Pass 1: columns
    for x in 0..width {
        for y in 0..height {
            f[y] = grid[y * width + x];
        }
        edt_1d(&f[..height], &mut d[..height], &mut v, &mut z);
        for y in 0..height {
            grid[y * width + x] = d[y];
        }
    }
    // Pass 2: rows
    let mut out = vec![0.0f32; width * height];
    for y in 0..height {
        let row = y * width;
        f[..width].copy_from_slice(&grid[row..row + width]);
        edt_1d(&f[..width], &mut d[..width], &mut v, &mut z);
        for x in 0..width {
            out[row + x] = d[x].sqrt() as f32;
        }
    }
    out
}

/// Linear-time 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, 2012).
fn edt_1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let qf = q as f64;
        loop {
            let vk = v[k] as f64;
            let s = ((f[q] + qf * qf) - (f[v[k]] + vk * vk)) / (2.0 * (qf - vk));
            if s <= z[k] {
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }
    let mut k = 0usize;
    for (q, dst) in d.iter_mut().enumerate().take(n) {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let dx = qf - v[k] as f64;
        *dst = dx * dx + f[v[k]];
    }
}

pub(super) fn resize_dimensions(width: u32, height: u32, size_limit: u32) -> (u32, u32) {
    let ratio = size_limit as f64 / width.max(height) as f64;
    (
        (width as f64 * ratio + 0.5) as u32,
        (height as f64 * ratio + 0.5) as u32,
    )
}

pub(super) fn resize_rgb(image: &RgbImage, width: u32, height: u32) -> Result<RgbImage> {
    let mut output = RgbImage::new(width, height);
    crate::resize_image::<U8x3>(
        image,
        &mut output,
        &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom)),
    )
    .map_err(|error| anyhow!("failed to resize LaMa RGB image: {error}"))?;
    Ok(output)
}

pub(super) fn resize_gray(image: &GrayImage, width: u32, height: u32) -> Result<GrayImage> {
    let mut output = GrayImage::new(width, height);
    crate::resize_image::<U8>(
        image,
        &mut output,
        &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom)),
    )
    .map_err(|error| anyhow!("failed to resize LaMa mask: {error}"))?;
    Ok(output)
}

fn boxes_from_mask(mask: &GrayImage) -> Vec<[u32; 4]> {
    let width = mask.width();
    let mut left = width;
    let mut top = mask.height();
    let mut right = 0;
    let mut bottom = 0;
    for y in 0..mask.height() {
        let row = &mask.as_raw()[y as usize * width as usize..(y + 1) as usize * width as usize];
        let Some(row_left) = row.iter().position(|value| *value > 127) else {
            continue;
        };
        let row_right = row
            .iter()
            .rposition(|value| *value > 127)
            .expect("masked row must have a right edge");
        left = left.min(row_left as u32);
        top = top.min(y);
        right = right.max(row_right as u32 + 1);
        bottom = y + 1;
    }
    if right <= left || bottom <= top {
        return Vec::new();
    }

    let cropped_width = right - left;
    let cropped_height = bottom - top;
    let padded_width = cropped_width + 2;
    let mut padded = GrayImage::new(padded_width, cropped_height + 2);
    for y in 0..cropped_height as usize {
        let source_start = (top as usize + y) * width as usize + left as usize;
        let target_start = (y + 1) * padded_width as usize + 1;
        padded.as_flat_samples_mut().samples[target_start..target_start + cropped_width as usize]
            .copy_from_slice(&mask.as_raw()[source_start..source_start + cropped_width as usize]);
    }

    find_contours_with_threshold::<u32>(&padded, 127)
        .into_iter()
        .filter(|contour| contour.border_type == BorderType::Outer && contour.parent.is_none())
        .filter_map(|contour| {
            let mut points = contour.points.into_iter();
            let first = points.next()?;
            let mut contour_left = first.x;
            let mut contour_top = first.y;
            let mut contour_right = first.x;
            let mut contour_bottom = first.y;
            for point in points {
                contour_left = contour_left.min(point.x);
                contour_top = contour_top.min(point.y);
                contour_right = contour_right.max(point.x);
                contour_bottom = contour_bottom.max(point.y);
            }
            Some([
                left + contour_left.saturating_sub(1),
                top + contour_top.saturating_sub(1),
                (left + contour_right).min(mask.width()),
                (top + contour_bottom).min(mask.height()),
            ])
        })
        .filter(|[left, top, right, bottom]| right > left && bottom > top)
        .collect()
}

fn crop_box(
    image_width: u32,
    image_height: u32,
    [left, top, right, bottom]: [u32; 4],
    margin: u32,
) -> [u32; 4] {
    let image_width = i64::from(image_width);
    let image_height = i64::from(image_height);
    let crop_width = i64::from(right - left) + i64::from(margin) * 2;
    let crop_height = i64::from(bottom - top) + i64::from(margin) * 2;
    let center_x = (i64::from(left) + i64::from(right)) / 2;
    let center_y = (i64::from(top) + i64::from(bottom)) / 2;

    let raw_left = center_x - crop_width / 2;
    let raw_right = center_x + crop_width / 2;
    let raw_top = center_y - crop_height / 2;
    let raw_bottom = center_y + crop_height / 2;

    let mut left = raw_left.max(0);
    let mut right = raw_right.min(image_width);
    let mut top = raw_top.max(0);
    let mut bottom = raw_bottom.min(image_height);

    if raw_left < 0 {
        right += -raw_left;
    }
    if raw_right > image_width {
        left -= raw_right - image_width;
    }
    if raw_top < 0 {
        bottom += -raw_top;
    }
    if raw_bottom > image_height {
        top -= raw_bottom - image_height;
    }

    [
        left.clamp(0, image_width) as u32,
        top.clamp(0, image_height) as u32,
        right.clamp(0, image_width) as u32,
        bottom.clamp(0, image_height) as u32,
    ]
}

fn post_process(tensor: &Tensor, width: u32, height: u32) -> Result<RgbImage> {
    let tensor = tensor
        .squeeze_dim(0)
        .permute([1, 2, 0])
        .contiguous()
        .to_device(Device::Cpu)
        .view([-1]);
    let rgb = Vec::<u8>::try_from(&tensor)?;
    RgbImage::from_raw(width, height, rgb).context("failed to convert LaMa tensor to RGB image")
}

fn pad_img_to_modulo(tensor: Tensor, modulo: u32) -> Tensor {
    let height = tensor.size()[2] as u32;
    let width = tensor.size()[3] as u32;
    let out_height = ceil_modulo(height, modulo);
    let out_width = ceil_modulo(width, modulo);
    let height_indices = symmetric_indices(height, out_height, tensor.device());
    let width_indices = symmetric_indices(width, out_width, tensor.device());
    tensor
        .index_select(2, &height_indices)
        .index_select(3, &width_indices)
}

fn ceil_modulo(value: u32, modulo: u32) -> u32 {
    if value.is_multiple_of(modulo) {
        value
    } else {
        (value / modulo + 1) * modulo
    }
}

fn symmetric_indices(length: u32, output_length: u32, device: Device) -> Tensor {
    if !device.is_cuda() {
        let indices = (0..output_length)
            .map(|index| i64::from(symmetric_index(index, length)))
            .collect::<Vec<_>>();
        return Tensor::from_slice(&indices).to_device(device);
    }
    let length = i64::from(length);
    let period = length * 2;
    let indices = Tensor::arange(i64::from(output_length), (Kind::Int64, device));
    let indices = &indices - indices.floor_divide_scalar(period) * period;
    indices.where_self(&indices.lt(length), &(period - &indices - 1))
}

pub(super) fn symmetric_index(index: u32, length: u32) -> u32 {
    let index = index % (length * 2);
    if index < length {
        index
    } else {
        length * 2 - index - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_distance_matches_exact_l2_edt() {
        // 5x5 mask with a single center pixel at (2, 2).
        let mut mask = vec![0.0f32; 25];
        mask[2 * 5 + 2] = 1.0;
        let sd = signed_distance(&mask, 5, 5);
        // Inside pixel (2,2): d_in = 1.0 (nearest 0 is 1px away), d_out = 0.0 -> +1/64.
        assert!((sd[2 * 5 + 2] - 1.0 / 64.0).abs() < 1e-6);
        // Orthogonal neighbor (2,1): d_in = 0, d_out = 1.0 -> -1/64.
        assert!((sd[5 + 2] - (-1.0 / 64.0)).abs() < 1e-6);
        // Diagonal neighbor (1,1): d_in = 0, d_out = sqrt(2) -> -sqrt(2)/64.
        assert!((sd[5 + 1] - (-2.0f32.sqrt() / 64.0)).abs() < 1e-6);
        // Corner (0,0): d_in = 0, d_out = sqrt(8) -> -sqrt(8)/64.
        assert!((sd[0] - (-8.0f32.sqrt() / 64.0)).abs() < 1e-6);

        // Degenerate all-empty and all-full masks match Python's constants.
        assert_eq!(signed_distance(&vec![0.0; 9], 3, 3), vec![-1.0; 9]);
        assert_eq!(signed_distance(&vec![1.0; 9], 3, 3), vec![1.0; 9]);
    }
}
