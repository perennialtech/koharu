//! Hayai OCR v2.7 Supernova on TensorRT-RTX (BF16).
//!
//! Runs two strongly typed ONNX graphs exported by
//! `koharu-lab/exports/koharu-onnx/hayai-ocr/export.py` (`hayai-ocr-vision-bf16.onnx`
//! and `hayai-ocr-decoder-bf16.onnx`) with CPU-resident embedding tables
//! (`hayai-ocr-tables.safetensors`) and transient per-batch GPU buffers.

use std::{path::Path, sync::Mutex};

use anyhow::{Context, Result, anyhow, ensure};
use koharu_tensorrt::{Binding, DeviceBuffer, Session, ShapeRange, Stream};
use safetensors::{Dtype, SafeTensors};

use super::{
    config::{HayaiConfig, decoder, siglip2},
    processor::{HostImageInput, Tokenizer, dual_causal_mask_planes, gather_blocks, mix_indices},
};

crate::model_repository!("perennialtech/hayai-ocr-v2.7-supernova-zh" @ "19eb33e5238b4ae68aa6355dd1679da412995039" {
    VISION = "onnx/hayai-ocr-vision-bf16.onnx",
    DECODER = "onnx/hayai-ocr-decoder-bf16.onnx",
    TABLES = "onnx/hayai-ocr-tables.safetensors",
});

pub(super) const MAX_BATCH: usize = 12;
const MAX_NEW_TOKENS: usize = 256;
const MAX_PATCHES: i64 = 1024;
const MAX_MERGED: i64 = 512;
const MAX_PREFILL_Q: i64 = MAX_MERGED + 1;
const MAX_PAST: i64 = 1 + MAX_PREFILL_Q + MAX_NEW_TOKENS as i64;
const MAX_TOTAL: i64 = MAX_PAST + MAX_PREFILL_Q;

const SIGLIP_HIDDEN: usize = siglip2::HIDDEN_SIZE as usize;
const POS_GRID: usize = siglip2::POSITION_EMBEDDING_SIZE as usize;
const D_MODEL: usize = 512;
const N_LAYERS: usize = 12;
const KV_HEADS: usize = decoder::KEY_VALUE_HEADS as usize;
const HEAD_DIM: usize = decoder::HEAD_DIM as usize;
const ROPE_HALF: usize = HEAD_DIM / 2;
const ROPE_AXIS_FREQS: usize = ROPE_HALF / 2;
const FLOW_HEADS: usize = decoder::FLOW_HEADS as usize;

const BF16: usize = std::mem::size_of::<u16>();
const F32: usize = std::mem::size_of::<f32>();
const I64: usize = std::mem::size_of::<i64>();

pub(super) struct Network {
    state: Mutex<State>,
    position_embedding: Vec<f32>,
    token_embeddings: Vec<u16>,
    vocab_size: usize,
    inv_freq: [f32; ROPE_AXIS_FREQS],
    text_rope_cos: Vec<[f32; ROPE_HALF]>,
    text_rope_sin: Vec<[f32; ROPE_HALF]>,
    bos_token_id: i64,
    eos_token_id: i64,
    pad_token_id: i64,
    device: u32,
}

struct State {
    vision: Session,
    decoder: Session,
    stream: Stream,
}

impl std::fmt::Debug for Network {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Network").finish_non_exhaustive()
    }
}

fn sr<'a>(name: &'a str, min: &'a [i64], opt: &'a [i64], max: &'a [i64]) -> ShapeRange<'a> {
    ShapeRange {
        name,
        min,
        opt,
        max,
    }
}

impl Network {
    pub(super) async fn load(
        device: u32,
        config: &HayaiConfig,
        tokenizer: &Tokenizer,
    ) -> Result<Self> {
        ensure!(
            config.d_model as usize == D_MODEL
                && config.n_layers == N_LAYERS
                && config.d_vision as usize == SIGLIP_HIDDEN,
            "Hayai OCR TensorRT export expects d_model={D_MODEL}, n_layers={N_LAYERS}, d_vision={SIGLIP_HIDDEN}"
        );
        let (vision_path, decoder_path, tables_path) =
            tokio::try_join!(VISION.resolve(), DECODER.resolve(), TABLES.resolve())
                .context("failed to resolve Hayai OCR TensorRT artifacts")?;

        let vocab_size = usize::try_from(config.vocab_size)?;
        let (bos_token_id, eos_token_id, pad_token_id) = (
            tokenizer.bos_token_id(),
            tokenizer.eos_token_id(),
            tokenizer.pad_token_id(),
        );

        tokio_rayon::spawn(move || {
            let (position_embedding, token_embeddings) = load_tables(&tables_path, vocab_size)?;
            let (b_opt, b_max) = (8.min(MAX_BATCH as i64), MAX_BATCH as i64);
            let (h, dm, nl) = (SIGLIP_HIDDEN as i64, D_MODEL as i64, N_LAYERS as i64);
            let (kvh, hd, rh, fh) = (
                KV_HEADS as i64,
                HEAD_DIM as i64,
                ROPE_HALF as i64,
                FLOW_HEADS as i64,
            );
            let stream = Stream::new(device)?;
            let vision = crate::backend::tensorrt_session(
                device,
                &vision_path,
                "hayai-ocr-vision",
                false,
                &[
                    sr(
                        "pixel_values",
                        &[1, 1, h],
                        &[b_opt, 256, h],
                        &[b_max, MAX_PATCHES, h],
                    ),
                    sr(
                        "pos_embeds",
                        &[1, 1, h],
                        &[b_opt, 256, h],
                        &[b_max, MAX_PATCHES, h],
                    ),
                    sr(
                        "vision_attn_mask",
                        &[1, 1, 1, 1],
                        &[b_opt, 1, 1, 256],
                        &[b_max, 1, 1, MAX_PATCHES],
                    ),
                    sr(
                        "gather_blocks",
                        &[1, 1, 4],
                        &[b_opt, 64, 4],
                        &[b_max, MAX_MERGED, 4],
                    ),
                    sr(
                        "mix_indices",
                        &[1, 1, 9],
                        &[b_opt, 64, 9],
                        &[b_max, MAX_MERGED, 9],
                    ),
                    sr(
                        "dual_causal_mask",
                        &[1, fh, 1, 1],
                        &[b_opt, fh, 64, 64],
                        &[b_max, fh, MAX_MERGED, MAX_MERGED],
                    ),
                ],
            )?;
            let decoder = crate::backend::tensorrt_session(
                device,
                &decoder_path,
                "hayai-ocr-decoder",
                false,
                &[
                    sr(
                        "hidden_in",
                        &[1, 1, dm],
                        &[b_opt, 1, dm],
                        &[b_max, MAX_PREFILL_Q, dm],
                    ),
                    sr(
                        "depth_residuals",
                        &[nl, 1, 1, dm],
                        &[nl, b_opt, 1, dm],
                        &[nl, b_max, MAX_PREFILL_Q, dm],
                    ),
                    sr(
                        "cos",
                        &[1, 1, rh],
                        &[b_opt, 1, rh],
                        &[b_max, MAX_PREFILL_Q, rh],
                    ),
                    sr(
                        "sin",
                        &[1, 1, rh],
                        &[b_opt, 1, rh],
                        &[b_max, MAX_PREFILL_Q, rh],
                    ),
                    sr(
                        "attn_mask",
                        &[1, 1, 1, 2],
                        &[b_opt, 1, 1, 128],
                        &[b_max, 1, MAX_PREFILL_Q, MAX_TOTAL],
                    ),
                    sr(
                        "past_k",
                        &[nl, 1, kvh, 1, hd],
                        &[nl, b_opt, kvh, 127, hd],
                        &[nl, b_max, kvh, MAX_PAST, hd],
                    ),
                    sr(
                        "past_v",
                        &[nl, 1, kvh, 1, hd],
                        &[nl, b_opt, kvh, 127, hd],
                        &[nl, b_max, kvh, MAX_PAST, hd],
                    ),
                ],
            )?;

            let inv_freq = compute_inv_freq();
            let (text_rope_cos, text_rope_sin) = compute_text_rope(&inv_freq);
            Ok(Self {
                state: Mutex::new(State {
                    vision,
                    decoder,
                    stream,
                }),
                position_embedding,
                token_embeddings,
                vocab_size,
                inv_freq,
                text_rope_cos,
                text_rope_sin,
                bos_token_id,
                eos_token_id,
                pad_token_id,
                device,
            })
        })
        .await
    }

    pub(super) fn generate(&self, inputs: &[&HostImageInput]) -> Result<Vec<Vec<i64>>> {
        let rows = inputs.len();
        ensure!(
            (1..=MAX_BATCH).contains(&rows),
            "Hayai OCR TensorRT batch size must be in 1..={MAX_BATCH}, got {rows}"
        );

        let spatial_shapes: Vec<[i64; 2]> = inputs.iter().map(|i| i.spatial_shape).collect();
        let patches = spatial_shapes
            .iter()
            .map(|&[h, w]| h * w)
            .max()
            .unwrap_or(1);
        ensure!(
            (1..=MAX_PATCHES).contains(&patches),
            "Hayai OCR patch count {patches} exceeds TensorRT profile limit {MAX_PATCHES}"
        );
        let r = decoder::DOWNSCALE;
        let merged_shapes: Vec<[i64; 2]> = spatial_shapes
            .iter()
            .map(|&[h, w]| [(h + r - 1) / r, (w + r - 1) / r])
            .collect();
        let m_vision = merged_shapes
            .iter()
            .map(|&[h, w]| h * w)
            .max()
            .unwrap_or(1)
            .max(1);
        ensure!(
            (1..=MAX_MERGED).contains(&m_vision),
            "Hayai OCR merged token count {m_vision} exceeds TensorRT profile limit {MAX_MERGED}"
        );

        let (p_usize, m_usize) = (patches as usize, m_vision as usize);
        let mut pixel_values_host = vec![0.0f32; rows * p_usize * SIGLIP_HIDDEN];
        let mut pos_embeds_host = vec![0.0f32; rows * p_usize * SIGLIP_HIDDEN];
        let mut vision_mask_host = vec![0.0f32; rows * p_usize];
        for (row, (input, &[h, w])) in inputs.iter().zip(&spatial_shapes).enumerate() {
            let valid_p = (h * w) as usize;
            let dst = row * p_usize * SIGLIP_HIDDEN;
            pixel_values_host[dst..dst + valid_p * SIGLIP_HIDDEN]
                .copy_from_slice(&input.pixel_values);
            let interp =
                interpolate_pos_embeddings(&self.position_embedding, h as usize, w as usize);
            pos_embeds_host[dst..dst + valid_p * SIGLIP_HIDDEN].copy_from_slice(&interp);
            vision_mask_host[row * p_usize + valid_p..(row + 1) * p_usize].fill(f32::NEG_INFINITY);
        }

        let gather_host = gather_blocks(&spatial_shapes, &merged_shapes, patches, m_vision);
        let mix_host = mix_indices(&merged_shapes, m_vision);
        let dual_causal_host = expand_dual_causal_mask(&merged_shapes, m_vision);

        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow!("Hayai OCR TensorRT state lock is poisoned"))?;
        let State {
            vision,
            decoder,
            stream,
        } = &mut *state;

        // 1. Vision + Projector + DepthFusion (input buffers drop right after).
        let q_prefill = m_usize + 1;
        let prefill_hidden = DeviceBuffer::new(self.device, rows * q_prefill * D_MODEL * BF16)?;
        let depth_residuals =
            DeviceBuffer::new(self.device, N_LAYERS * rows * q_prefill * D_MODEL * BF16)?;
        let b = rows as i64;
        {
            let pv_buf = DeviceBuffer::from_slice(self.device, &pixel_values_host, stream)?;
            let pe_buf = DeviceBuffer::from_slice(self.device, &pos_embeds_host, stream)?;
            let vm_buf = DeviceBuffer::from_slice(self.device, &vision_mask_host, stream)?;
            let gb_buf = DeviceBuffer::from_slice(self.device, &gather_host, stream)?;
            let mi_buf = DeviceBuffer::from_slice(self.device, &mix_host, stream)?;
            let dc_buf = DeviceBuffer::from_slice(self.device, &dual_causal_host, stream)?;
            vision.run(
                &[
                    Binding::input("pixel_values", &pv_buf, &[b, patches, SIGLIP_HIDDEN as i64]),
                    Binding::input("pos_embeds", &pe_buf, &[b, patches, SIGLIP_HIDDEN as i64]),
                    Binding::input("vision_attn_mask", &vm_buf, &[b, 1, 1, patches]),
                    Binding::input("gather_blocks", &gb_buf, &[b, m_vision, 4]),
                    Binding::input("mix_indices", &mi_buf, &[b, m_vision, 9]),
                    Binding::input(
                        "dual_causal_mask",
                        &dc_buf,
                        &[b, FLOW_HEADS as i64, m_vision, m_vision],
                    ),
                    Binding::output("prefill_hidden", &prefill_hidden),
                    Binding::output("depth_residuals", &depth_residuals),
                ],
                stream,
            )?;
        }

        // 2. Decoder prefill + autoregressive loop with ping-pong KV buffers.
        let max_kv_len = 1 + q_prefill + (MAX_NEW_TOKENS - 1);
        let kv_bytes = N_LAYERS * rows * KV_HEADS * max_kv_len * HEAD_DIM * BF16;
        let mut k_a = DeviceBuffer::new(self.device, kv_bytes)?;
        let mut v_a = DeviceBuffer::new(self.device, kv_bytes)?;
        let k_b = DeviceBuffer::new(self.device, kv_bytes)?;
        let v_b = DeviceBuffer::new(self.device, kv_bytes)?;
        // Dummy initial KV slot (length 1, masked out by attn_mask[:, :, :, 0] = -inf).
        let dummy_kv = vec![0u16; N_LAYERS * rows * KV_HEADS * HEAD_DIM];
        k_a.upload(&dummy_kv, stream)?;
        v_a.upload(&dummy_kv, stream)?;

        let (prefill_cos, prefill_sin) = self.build_prefill_rope(&merged_shapes, m_usize);
        let prefill_mask = build_prefill_mask(&merged_shapes, m_usize);
        let mut cos_buf = DeviceBuffer::from_slice(self.device, &prefill_cos, stream)?;
        let mut sin_buf = DeviceBuffer::from_slice(self.device, &prefill_sin, stream)?;
        let mut mask_buf =
            DeviceBuffer::new(self.device, prefill_mask.len().max(rows * max_kv_len) * F32)?;
        mask_buf.upload(&prefill_mask, stream)?;
        let next_id_buf = DeviceBuffer::new(self.device, rows * I64)?;

        let mut decode = |q_len: i64,
                          past_len: i64,
                          hidden: &DeviceBuffer,
                          depth: &DeviceBuffer,
                          cos: &DeviceBuffer,
                          sin: &DeviceBuffer,
                          mask: &DeviceBuffer,
                          (past_k, past_v): (&DeviceBuffer, &DeviceBuffer),
                          (present_k, present_v): (&DeviceBuffer, &DeviceBuffer)|
         -> Result<()> {
            let kv_shape = [
                N_LAYERS as i64,
                b,
                KV_HEADS as i64,
                past_len,
                HEAD_DIM as i64,
            ];
            decoder.run(
                &[
                    Binding::input("hidden_in", hidden, &[b, q_len, D_MODEL as i64]),
                    Binding::input(
                        "depth_residuals",
                        depth,
                        &[N_LAYERS as i64, b, q_len, D_MODEL as i64],
                    ),
                    Binding::input("cos", cos, &[b, q_len, ROPE_HALF as i64]),
                    Binding::input("sin", sin, &[b, q_len, ROPE_HALF as i64]),
                    Binding::input("attn_mask", mask, &[b, 1, q_len, past_len + q_len]),
                    Binding::input("past_k", past_k, &kv_shape),
                    Binding::input("past_v", past_v, &kv_shape),
                    Binding::output("next_token_id", &next_id_buf),
                    Binding::output("present_k", present_k),
                    Binding::output("present_v", present_v),
                ],
                stream,
            )
        };

        decode(
            q_prefill as i64,
            1,
            &prefill_hidden,
            &depth_residuals,
            &cos_buf,
            &sin_buf,
            &mask_buf,
            (&k_a, &v_a),
            (&k_b, &v_b),
        )?;
        drop(prefill_hidden);
        drop(depth_residuals);

        let mut next_ids = vec![0i64; rows];
        next_id_buf.download(&mut next_ids, stream)?;
        let stops = |token: i64| token == self.eos_token_id || token == self.pad_token_id;
        let mut finished: Vec<bool> = next_ids.iter().map(|&tok| stops(tok)).collect();
        let mut tokens: Vec<Vec<i64>> = next_ids
            .iter()
            .zip(&finished)
            .map(|(&tok, &done)| if done { Vec::new() } else { vec![tok] })
            .collect();
        if finished.iter().all(|&done| done) {
            return Ok(tokens);
        }

        let mut step_hidden = DeviceBuffer::new(self.device, rows * D_MODEL * BF16)?;
        let zero_depth =
            DeviceBuffer::from_slice(self.device, &vec![0u16; N_LAYERS * rows * D_MODEL], stream)?;
        let mut step_embed_host = vec![0u16; rows * D_MODEL];
        let mut step_cos_host = vec![0.0f32; rows * ROPE_HALF];
        let mut step_sin_host = vec![0.0f32; rows * ROPE_HALF];
        let mut step_mask_host = Vec::with_capacity(rows * max_kv_len);
        let valid_ms: Vec<usize> = merged_shapes
            .iter()
            .map(|&[h, w]| (h * w) as usize)
            .collect();

        let mut use_b_as_past = true;
        for step in 1..MAX_NEW_TOKENS {
            if finished.iter().all(|&done| done) {
                break;
            }
            for (row, &tok) in next_ids.iter().enumerate() {
                let id = usize::try_from(tok)
                    .ok()
                    .filter(|&id| id < self.vocab_size)
                    .unwrap_or(self.bos_token_id as usize);
                step_embed_host[row * D_MODEL..(row + 1) * D_MODEL]
                    .copy_from_slice(&self.token_embeddings[id * D_MODEL..(id + 1) * D_MODEL]);
            }
            step_hidden.upload(&step_embed_host, stream)?;

            for row in 0..rows {
                step_cos_host[row * ROPE_HALF..(row + 1) * ROPE_HALF]
                    .copy_from_slice(&self.text_rope_cos[step]);
                step_sin_host[row * ROPE_HALF..(row + 1) * ROPE_HALF]
                    .copy_from_slice(&self.text_rope_sin[step]);
            }
            cos_buf.upload(&step_cos_host, stream)?;
            sin_buf.upload(&step_sin_host, stream)?;

            let past_len = m_usize + 1 + step;
            let total_len = past_len + 1;
            step_mask_host.clear();
            for &valid_m in &valid_ms {
                step_mask_host.push(f32::NEG_INFINITY);
                for k in 0..m_usize {
                    step_mask_host.push(if k < valid_m { 0.0 } else { f32::NEG_INFINITY });
                }
                step_mask_host.resize(step_mask_host.len() + (total_len - 1 - m_usize), 0.0);
            }
            mask_buf.upload(&step_mask_host, stream)?;

            let (past, present) = if use_b_as_past {
                ((&k_b, &v_b), (&k_a, &v_a))
            } else {
                ((&k_a, &v_a), (&k_b, &v_b))
            };
            decode(
                1,
                past_len as i64,
                &step_hidden,
                &zero_depth,
                &cos_buf,
                &sin_buf,
                &mask_buf,
                past,
                present,
            )?;
            use_b_as_past = !use_b_as_past;

            next_id_buf.download(&mut next_ids, stream)?;
            for (row, &tok) in next_ids.iter().enumerate() {
                if !finished[row] {
                    if stops(tok) {
                        finished[row] = true;
                    } else {
                        tokens[row].push(tok);
                        if let Some(keep_len) = super::detect_repetition_loop(&tokens[row]) {
                            tokens[row].truncate(keep_len);
                            finished[row] = true;
                        }
                    }
                }
            }
        }
        Ok(tokens)
    }

    fn build_prefill_rope(
        &self,
        merged_shapes: &[[i64; 2]],
        m_vision: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let q = m_vision + 1;
        let mut cos = vec![1.0f32; merged_shapes.len() * q * ROPE_HALF];
        let mut sin = vec![0.0f32; merged_shapes.len() * q * ROPE_HALF];
        for (row, &[h, w]) in merged_shapes.iter().enumerate() {
            let base = row * q * ROPE_HALF;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let off = base + (y * w as usize + x) * ROPE_HALF;
                    for k in 0..ROPE_AXIS_FREQS {
                        let (ay, ax) = (y as f32 * self.inv_freq[k], x as f32 * self.inv_freq[k]);
                        (cos[off + k], sin[off + k]) = (ay.cos(), ay.sin());
                        (
                            cos[off + ROPE_AXIS_FREQS + k],
                            sin[off + ROPE_AXIS_FREQS + k],
                        ) = (ax.cos(), ax.sin());
                    }
                }
            }
            let bos = base + m_vision * ROPE_HALF;
            cos[bos..bos + ROPE_HALF].copy_from_slice(&self.text_rope_cos[0]);
            sin[bos..bos + ROPE_HALF].copy_from_slice(&self.text_rope_sin[0]);
        }
        (cos, sin)
    }
}

fn load_tables(path: &Path, vocab_size: usize) -> Result<(Vec<f32>, Vec<u16>)> {
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let tensors = SafeTensors::deserialize(&bytes)
        .with_context(|| format!("failed to parse {}", path.display()))?;

    let pos = tensors
        .tensor("position_embedding")
        .context("missing position_embedding table")?;
    ensure!(
        pos.dtype() == Dtype::F32 && pos.shape() == [POS_GRID * POS_GRID, SIGLIP_HIDDEN],
        "unexpected position_embedding tensor: {:?} {:?}",
        pos.dtype(),
        pos.shape()
    );
    let tok = tensors
        .tensor("token_embeddings")
        .context("missing token_embeddings table")?;
    ensure!(
        tok.dtype() == Dtype::BF16 && tok.shape() == [vocab_size, D_MODEL],
        "unexpected token_embeddings tensor: {:?} {:?}, expected BF16 [{vocab_size}, {D_MODEL}]",
        tok.dtype(),
        tok.shape()
    );
    let pos_vec = pos
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let tok_vec = tok
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    Ok((pos_vec, tok_vec))
}

fn compute_inv_freq() -> [f32; ROPE_AXIS_FREQS] {
    let ln_theta = decoder::ROPE_THETA.ln();
    std::array::from_fn(|k| (-((k * 2) as f64 / ROPE_HALF as f64) * ln_theta).exp() as f32)
}

fn compute_text_rope(
    inv_freq: &[f32; ROPE_AXIS_FREQS],
) -> (Vec<[f32; ROPE_HALF]>, Vec<[f32; ROPE_HALF]>) {
    (0..=MAX_NEW_TOKENS)
        .map(|step| {
            let pos = step as f32 + decoder::TEXT_ROPE_OFFSET as f32;
            let (mut c, mut s) = ([0.0f32; ROPE_HALF], [0.0f32; ROPE_HALF]);
            for k in 0..ROPE_AXIS_FREQS {
                let (sv, cv) = (pos * inv_freq[k]).sin_cos();
                (c[k], c[ROPE_AXIS_FREQS + k]) = (cv, cv);
                (s[k], s[ROPE_AXIS_FREQS + k]) = (sv, sv);
            }
            (c, s)
        })
        .unzip()
}

/// 1D antialiased bilinear filter weights matching PyTorch's
/// `_upsample_bilinear2d_aa(..., align_corners=False)`.
fn aa_bilinear_weights(in_size: usize, out_size: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = in_size as f64 / out_size as f64;
    let support = scale.max(1.0);
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    (0..out_size)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
            let xmax =
                (((center + support + 0.5).floor() as isize).min(in_size as isize)).max(0) as usize;
            let taps: Vec<(usize, f64)> = (xmin..xmax)
                .filter_map(|x| {
                    let w = (1.0 - ((x as f64 + 0.5 - center) * invscale).abs()).max(0.0);
                    (w > 0.0).then_some((x, w))
                })
                .collect();
            let inv = 1.0 / taps.iter().map(|&(_, w)| w).sum::<f64>().max(f64::EPSILON);
            taps.into_iter()
                .map(|(x, w)| (x, (w * inv) as f32))
                .collect()
        })
        .collect()
}

fn interpolate_pos_embeddings(table: &[f32], height: usize, width: usize) -> Vec<f32> {
    if height == POS_GRID && width == POS_GRID {
        return table.to_vec();
    }
    let wx = aa_bilinear_weights(POS_GRID, width);
    let wy = aa_bilinear_weights(POS_GRID, height);

    let mut horiz = vec![0.0f32; POS_GRID * width * SIGLIP_HIDDEN];
    for y in 0..POS_GRID {
        for (ox, taps) in wx.iter().enumerate() {
            let dst =
                &mut horiz[(y * width + ox) * SIGLIP_HIDDEN..(y * width + ox + 1) * SIGLIP_HIDDEN];
            for &(ix, w) in taps {
                let src = &table
                    [(y * POS_GRID + ix) * SIGLIP_HIDDEN..(y * POS_GRID + ix + 1) * SIGLIP_HIDDEN];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += s * w;
                }
            }
        }
    }

    let mut out = vec![0.0f32; height * width * SIGLIP_HIDDEN];
    for (oy, taps) in wy.iter().enumerate() {
        let dst = &mut out[oy * width * SIGLIP_HIDDEN..(oy + 1) * width * SIGLIP_HIDDEN];
        for &(iy, w) in taps {
            let src = &horiz[iy * width * SIGLIP_HIDDEN..(iy + 1) * width * SIGLIP_HIDDEN];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s * w;
            }
        }
    }
    out
}

fn expand_dual_causal_mask(merged: &[[i64; 2]], length: i64) -> Vec<f32> {
    let planes = dual_causal_mask_planes(merged, length);
    let plane = (length * length) as usize;
    let half = FLOW_HEADS / 2;
    let mut mask = Vec::with_capacity(merged.len() * FLOW_HEADS * plane);
    for row_planes in planes.chunks_exact(2 * plane) {
        let (horiz, vert) = row_planes.split_at(plane);
        for _ in 0..half {
            mask.extend_from_slice(horiz);
        }
        for _ in 0..half {
            mask.extend_from_slice(vert);
        }
    }
    mask
}

fn build_prefill_mask(merged: &[[i64; 2]], m_vision: usize) -> Vec<f32> {
    let q = m_vision + 1;
    let mut mask = Vec::with_capacity(merged.len() * q * (q + 1));
    for &[h, w] in merged {
        let valid = (h * w) as usize;
        for query in 0..q {
            mask.push(f32::NEG_INFINITY); // dummy past slot
            for key in 0..m_vision {
                mask.push(if key < valid { 0.0 } else { f32::NEG_INFINITY });
            }
            mask.push(if query == m_vision {
                0.0
            } else {
                f32::NEG_INFINITY
            });
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aa_bilinear_weights_are_normalized_and_identity_at_base_size() {
        let id = aa_bilinear_weights(16, 16);
        assert_eq!(id.len(), 16);
        for (i, taps) in id.iter().enumerate() {
            assert_eq!(taps.len(), 1);
            assert_eq!(taps[0].0, i);
            assert!((taps[0].1 - 1.0).abs() < 1e-6);
        }
        for out in [1, 4, 6, 8, 12, 20, 32] {
            for taps in aa_bilinear_weights(16, out) {
                let sum: f32 = taps.iter().map(|&(_, w)| w).sum();
                assert!((sum - 1.0).abs() < 1e-5, "out={out} sum={sum}");
            }
        }
    }
}
