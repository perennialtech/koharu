//! Hayai OCR v2.7 Supernova on TensorRT-RTX (BF16).
//!
//! Runs two strongly typed ONNX graphs exported by
//! `koharu-lab/exports/koharu-onnx/hayai-ocr/export.py` (`hayai-ocr-vision-bf16.onnx`
//! and `hayai-ocr-decoder-static-bf16.onnx`) with CPU-resident embedding tables
//! (`hayai-ocr-tables.safetensors`) and lazily-grown pooled fixed-capacity KV
//! buffers updated via `ScatterElements`.

use std::{
    path::Path,
    sync::{Arc, LazyLock, Mutex, Weak},
};

use anyhow::{Context, Result, anyhow, ensure};
use koharu_tensorrt::{Binding, DeviceBuffer, Element, PinnedBuffer, Session, ShapeRange, Stream};
use safetensors::{Dtype, SafeTensors};

use super::{
    config::{HayaiConfig, decoder, siglip2},
    processor::{HostImageInput, Tokenizer, dual_causal_mask_planes, gather_blocks, mix_indices},
};

crate::model_repository!("perennialtech/hayai-ocr-v2.7-supernova-zh" @ "8c7905b9a7adb0d8e4cfefeca6b0c367d901bab1" {
    VISION = "onnx/hayai-ocr-vision-bf16.onnx",
    DECODER = "onnx/hayai-ocr-decoder-static-bf16.onnx",
    TABLES = "onnx/hayai-ocr-tables.safetensors",
});

pub(super) const MAX_BATCH: usize = 12;
const MAX_NEW_TOKENS: usize = 256;
const MAX_PATCHES: i64 = 1024;
const MAX_MERGED: i64 = 512;
const MAX_PREFILL_Q: i64 = MAX_MERGED + 1;
const MIN_CAP: usize = 64;
const MAX_CAP: usize = 768;

// TensorRT-RTX 1.7.1 (version 10701; major * 10000 + minor * 100 + patch)
// corrupts subsequent B > 1 inferences in the same dynamic-batch session when
// the first inference uses B = 1 (fixed in TensorRT-RTX 1.8.0 / 10800).
const B1_FIRST_BUG_FIXED_VERSION: i32 = 10800;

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

type StateEntry = (u32, Weak<Mutex<State>>);

static STATES: LazyLock<Mutex<Vec<StateEntry>>> = LazyLock::new(Default::default);

/// Releases lazily-grown pooled GPU and pinned buffers held by live Hayai OCR
/// TensorRT networks on `device`.
pub(super) fn release_scratch(device: u32) {
    let mut states = STATES.lock().unwrap_or_else(|error| error.into_inner());
    states.retain(|(state_device, weak)| {
        let Some(state) = weak.upgrade() else {
            return false;
        };
        if *state_device == device
            && let Ok(mut guard) = state.try_lock()
        {
            guard.pool.clear();
        }
        true
    });
}

pub(super) struct Network {
    state: Arc<Mutex<State>>,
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
    decoder_prefill: Session,
    decoder_step: Session,
    pool: BufferPool,
    stream: Stream,
}

impl Drop for State {
    fn drop(&mut self) {
        // Drain any pending stream work before dropping pooled pinned/device
        // buffers and sessions.
        let _ = self.stream.synchronize();
    }
}

/// Lazily-grown device and page-locked host buffers reused across Hayai OCR
/// batches and cleared when idle or unloaded.
#[derive(Default)]
struct BufferPool {
    pv: Option<DeviceBuffer>,
    pe: Option<DeviceBuffer>,
    vm: Option<DeviceBuffer>,
    gb: Option<DeviceBuffer>,
    mi: Option<DeviceBuffer>,
    dc: Option<DeviceBuffer>,
    prefill_hidden: Option<DeviceBuffer>,
    depth_residuals: Option<DeviceBuffer>,
    k_a: Option<DeviceBuffer>,
    v_a: Option<DeviceBuffer>,
    k_b: Option<DeviceBuffer>,
    v_b: Option<DeviceBuffer>,
    cos: Option<DeviceBuffer>,
    sin: Option<DeviceBuffer>,
    mask: Option<DeviceBuffer>,
    wp: Option<DeviceBuffer>,
    step_hidden: Option<DeviceBuffer>,
    zero_depth: Option<DeviceBuffer>,
    next_id: Option<DeviceBuffer>,
    step_embed_pin: Option<PinnedBuffer<u16>>,
    step_cos_pin: Option<PinnedBuffer<f32>>,
    step_sin_pin: Option<PinnedBuffer<f32>>,
    step_mask_pin: Option<PinnedBuffer<f32>>,
    step_wp_pin: Option<PinnedBuffer<i64>>,
    next_id_pin: Option<PinnedBuffer<i64>>,
}

impl BufferPool {
    fn clear(&mut self) {
        *self = Self::default();
    }
}

fn ensure_device(
    slot: &mut Option<DeviceBuffer>,
    device: u32,
    needed: usize,
) -> Result<&mut DeviceBuffer> {
    if slot.as_ref().is_none_or(|buf| buf.len() < needed) {
        // Drop the smaller buffer first so peak VRAM never holds both.
        *slot = None;
        *slot = Some(DeviceBuffer::new(device, needed)?);
    }
    Ok(slot.as_mut().expect("device buffer allocated"))
}

fn ensure_pinned<T: Element>(
    slot: &mut Option<PinnedBuffer<T>>,
    device: u32,
    needed: usize,
) -> Result<&mut PinnedBuffer<T>> {
    if slot.as_ref().is_none_or(|buf| buf.len() < needed) {
        *slot = None;
        *slot = Some(PinnedBuffer::new(device, needed)?);
    }
    Ok(slot.as_mut().expect("pinned buffer allocated"))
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

fn select_cap(m_vision: usize) -> usize {
    if m_vision <= 64 {
        320
    } else if m_vision <= 256 {
        512
    } else {
        MAX_CAP
    }
}

fn needs_b1_first_warmup(library_version: i32) -> bool {
    library_version < B1_FIRST_BUG_FIXED_VERSION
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
            let (b_opt, b_max) = (4.min(MAX_BATCH as i64), MAX_BATCH as i64);
            let (h, dm, nl) = (SIGLIP_HIDDEN as i64, D_MODEL as i64, N_LAYERS as i64);
            let (kvh, hd, rh, fh) = (
                KV_HEADS as i64,
                HEAD_DIM as i64,
                ROPE_HALF as i64,
                FLOW_HEADS as i64,
            );
            let (min_cap, max_cap) = (MIN_CAP as i64, MAX_CAP as i64);
            let stream = Stream::new(device)?;
            let mut vision = crate::backend::tensorrt_session(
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
            let mut decoder_prefill = crate::backend::tensorrt_session(
                device,
                &decoder_path,
                "hayai-ocr-decoder-static-prefill",
                false,
                &[
                    sr(
                        "hidden_in",
                        &[1, 1, dm],
                        &[b_opt, 65, dm],
                        &[b_max, MAX_PREFILL_Q, dm],
                    ),
                    sr(
                        "depth_residuals",
                        &[nl, 1, 1, dm],
                        &[nl, b_opt, 65, dm],
                        &[nl, b_max, MAX_PREFILL_Q, dm],
                    ),
                    sr(
                        "cos",
                        &[1, 1, rh],
                        &[b_opt, 65, rh],
                        &[b_max, MAX_PREFILL_Q, rh],
                    ),
                    sr(
                        "sin",
                        &[1, 1, rh],
                        &[b_opt, 65, rh],
                        &[b_max, MAX_PREFILL_Q, rh],
                    ),
                    sr(
                        "attn_mask",
                        &[1, 1, 1, min_cap],
                        &[b_opt, 1, 65, 320],
                        &[b_max, 1, MAX_PREFILL_Q, max_cap],
                    ),
                    sr(
                        "past_k",
                        &[nl, 1, kvh, min_cap, hd],
                        &[nl, b_opt, kvh, 320, hd],
                        &[nl, b_max, kvh, max_cap, hd],
                    ),
                    sr(
                        "past_v",
                        &[nl, 1, kvh, min_cap, hd],
                        &[nl, b_opt, kvh, 320, hd],
                        &[nl, b_max, kvh, max_cap, hd],
                    ),
                    sr("write_pos", &[1, 1], &[b_opt, 65], &[b_max, MAX_PREFILL_Q]),
                ],
            )?;
            let mut decoder_step = crate::backend::tensorrt_session(
                device,
                &decoder_path,
                "hayai-ocr-decoder-static-step",
                false,
                &[
                    sr("hidden_in", &[1, 1, dm], &[b_opt, 1, dm], &[b_max, 1, dm]),
                    sr(
                        "depth_residuals",
                        &[nl, 1, 1, dm],
                        &[nl, b_opt, 1, dm],
                        &[nl, b_max, 1, dm],
                    ),
                    sr("cos", &[1, 1, rh], &[b_opt, 1, rh], &[b_max, 1, rh]),
                    sr("sin", &[1, 1, rh], &[b_opt, 1, rh], &[b_max, 1, rh]),
                    sr(
                        "attn_mask",
                        &[1, 1, 1, min_cap],
                        &[b_opt, 1, 1, 320],
                        &[b_max, 1, 1, max_cap],
                    ),
                    sr(
                        "past_k",
                        &[nl, 1, kvh, min_cap, hd],
                        &[nl, b_opt, kvh, 320, hd],
                        &[nl, b_max, kvh, max_cap, hd],
                    ),
                    sr(
                        "past_v",
                        &[nl, 1, kvh, min_cap, hd],
                        &[nl, b_opt, kvh, 320, hd],
                        &[nl, b_max, kvh, max_cap, hd],
                    ),
                    sr("write_pos", &[1, 1], &[b_opt, 1], &[b_max, 1]),
                ],
            )?;

            if needs_b1_first_warmup(koharu_tensorrt::version()?) {
                warmup_dynamic_batch_sessions(
                    device,
                    &stream,
                    &mut vision,
                    &mut decoder_prefill,
                    &mut decoder_step,
                )?;
            }

            let inv_freq = compute_inv_freq();
            let (text_rope_cos, text_rope_sin) = compute_text_rope(&inv_freq);
            let state = Arc::new(Mutex::new(State {
                vision,
                decoder_prefill,
                decoder_step,
                pool: BufferPool::default(),
                stream,
            }));
            {
                let mut states = STATES.lock().unwrap_or_else(|error| error.into_inner());
                states.retain(|(_, weak)| weak.strong_count() > 0);
                states.push((device, Arc::downgrade(&state)));
            }
            Ok(Self {
                state,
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
        let cap = select_cap(m_usize);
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
            decoder_prefill,
            decoder_step,
            pool,
            stream,
        } = &mut *state;

        // 1. Vision + Projector + DepthFusion using lazily-grown pooled buffers.
        let q_prefill = m_usize + 1;
        let b = rows as i64;
        let pv_buf = ensure_device(&mut pool.pv, self.device, pixel_values_host.len() * F32)?;
        pv_buf.upload(&pixel_values_host, stream)?;
        let pe_buf = ensure_device(&mut pool.pe, self.device, pos_embeds_host.len() * F32)?;
        pe_buf.upload(&pos_embeds_host, stream)?;
        let vm_buf = ensure_device(&mut pool.vm, self.device, vision_mask_host.len() * F32)?;
        vm_buf.upload(&vision_mask_host, stream)?;
        let gb_buf = ensure_device(&mut pool.gb, self.device, gather_host.len() * I64)?;
        gb_buf.upload(&gather_host, stream)?;
        let mi_buf = ensure_device(&mut pool.mi, self.device, mix_host.len() * I64)?;
        mi_buf.upload(&mix_host, stream)?;
        let dc_buf = ensure_device(&mut pool.dc, self.device, dual_causal_host.len() * F32)?;
        dc_buf.upload(&dual_causal_host, stream)?;
        let prefill_hidden = ensure_device(
            &mut pool.prefill_hidden,
            self.device,
            rows * q_prefill * D_MODEL * BF16,
        )?;
        let depth_residuals = ensure_device(
            &mut pool.depth_residuals,
            self.device,
            N_LAYERS * rows * q_prefill * D_MODEL * BF16,
        )?;
        vision.run(
            &[
                Binding::input("pixel_values", pv_buf, &[b, patches, SIGLIP_HIDDEN as i64]),
                Binding::input("pos_embeds", pe_buf, &[b, patches, SIGLIP_HIDDEN as i64]),
                Binding::input("vision_attn_mask", vm_buf, &[b, 1, 1, patches]),
                Binding::input("gather_blocks", gb_buf, &[b, m_vision, 4]),
                Binding::input("mix_indices", mi_buf, &[b, m_vision, 9]),
                Binding::input(
                    "dual_causal_mask",
                    dc_buf,
                    &[b, FLOW_HEADS as i64, m_vision, m_vision],
                ),
                Binding::output("prefill_hidden", prefill_hidden),
                Binding::output("depth_residuals", depth_residuals),
            ],
            stream,
        )?;

        // 2. Static-KV decoder prefill + autoregressive loop with pooled
        // fixed-capacity ping-pong KV buffers (`cap` in {320, 512, 768}),
        // device-side `cudaMemsetAsync` zeroing, and 1 sync per decode step.
        let kv_bytes = N_LAYERS * rows * KV_HEADS * cap * HEAD_DIM * BF16;
        let k_a = ensure_device(&mut pool.k_a, self.device, kv_bytes)?;
        let v_a = ensure_device(&mut pool.v_a, self.device, kv_bytes)?;
        let k_b = ensure_device(&mut pool.k_b, self.device, kv_bytes)?;
        let v_b = ensure_device(&mut pool.v_b, self.device, kv_bytes)?;
        k_a.zero_async(kv_bytes, stream)?;
        v_a.zero_async(kv_bytes, stream)?;

        let (prefill_cos, prefill_sin) = self.build_prefill_rope(&merged_shapes, m_usize);
        let prefill_mask = build_prefill_mask(&merged_shapes, m_usize, cap);
        let mut prefill_write_pos = Vec::with_capacity(rows * q_prefill);
        for _ in 0..rows {
            prefill_write_pos.extend(0..q_prefill as i64);
        }
        let cos_buf = ensure_device(&mut pool.cos, self.device, prefill_cos.len() * F32)?;
        cos_buf.upload(&prefill_cos, stream)?;
        let sin_buf = ensure_device(&mut pool.sin, self.device, prefill_sin.len() * F32)?;
        sin_buf.upload(&prefill_sin, stream)?;
        let mask_buf = ensure_device(&mut pool.mask, self.device, prefill_mask.len() * F32)?;
        mask_buf.upload(&prefill_mask, stream)?;
        let wp_buf = ensure_device(&mut pool.wp, self.device, prefill_write_pos.len() * I64)?;
        wp_buf.upload(&prefill_write_pos, stream)?;
        let next_id_buf = ensure_device(&mut pool.next_id, self.device, MAX_BATCH * I64)?;
        let next_id_pin = ensure_pinned(&mut pool.next_id_pin, self.device, MAX_BATCH)?;

        let kv_shape = [
            N_LAYERS as i64,
            b,
            KV_HEADS as i64,
            cap as i64,
            HEAD_DIM as i64,
        ];
        decoder_prefill.run_and_download(
            &[
                Binding::input(
                    "hidden_in",
                    prefill_hidden,
                    &[b, q_prefill as i64, D_MODEL as i64],
                ),
                Binding::input(
                    "depth_residuals",
                    depth_residuals,
                    &[N_LAYERS as i64, b, q_prefill as i64, D_MODEL as i64],
                ),
                Binding::input("cos", cos_buf, &[b, q_prefill as i64, ROPE_HALF as i64]),
                Binding::input("sin", sin_buf, &[b, q_prefill as i64, ROPE_HALF as i64]),
                Binding::input("attn_mask", mask_buf, &[b, 1, q_prefill as i64, cap as i64]),
                Binding::input("past_k", k_a, &kv_shape),
                Binding::input("past_v", v_a, &kv_shape),
                Binding::input("write_pos", wp_buf, &[b, q_prefill as i64]),
                Binding::output("next_token_id", next_id_buf),
                Binding::output("present_k", k_b),
                Binding::output("present_v", v_b),
            ],
            next_id_buf,
            next_id_pin,
            rows,
            stream,
        )?;

        let mut next_ids = next_id_pin.as_slice()[..rows].to_vec();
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

        let step_hidden = ensure_device(
            &mut pool.step_hidden,
            self.device,
            MAX_BATCH * D_MODEL * BF16,
        )?;
        let zero_depth_bytes = N_LAYERS * MAX_BATCH * D_MODEL * BF16;
        let zero_depth_fresh = pool
            .zero_depth
            .as_ref()
            .is_none_or(|buf| buf.len() < zero_depth_bytes);
        let zero_depth = ensure_device(&mut pool.zero_depth, self.device, zero_depth_bytes)?;
        if zero_depth_fresh {
            zero_depth.zero_async(zero_depth_bytes, stream)?;
        }
        let step_embed_pin =
            ensure_pinned(&mut pool.step_embed_pin, self.device, MAX_BATCH * D_MODEL)?;
        let step_cos_pin =
            ensure_pinned(&mut pool.step_cos_pin, self.device, MAX_BATCH * ROPE_HALF)?;
        let step_sin_pin =
            ensure_pinned(&mut pool.step_sin_pin, self.device, MAX_BATCH * ROPE_HALF)?;
        let step_mask_pin =
            ensure_pinned(&mut pool.step_mask_pin, self.device, MAX_BATCH * MAX_CAP)?;
        let step_wp_pin = ensure_pinned(&mut pool.step_wp_pin, self.device, MAX_BATCH)?;

        {
            let step_mask = &mut step_mask_pin.as_mut_slice()[..rows * cap];
            step_mask.fill(f32::NEG_INFINITY);
            for (row, &[h, w]) in merged_shapes.iter().enumerate() {
                let valid_m = (h * w) as usize;
                let base = row * cap;
                step_mask[base..base + valid_m].fill(0.0);
                step_mask[base + m_usize] = 0.0; // BOS
            }
        }

        let mut use_b_as_past = true;
        for step in 1..MAX_NEW_TOKENS {
            if finished.iter().all(|&done| done) {
                break;
            }
            {
                let embed_slice = step_embed_pin.as_mut_slice();
                for (row, &tok) in next_ids.iter().enumerate() {
                    let id = usize::try_from(tok)
                        .ok()
                        .filter(|&id| id < self.vocab_size)
                        .unwrap_or(self.bos_token_id as usize);
                    embed_slice[row * D_MODEL..(row + 1) * D_MODEL]
                        .copy_from_slice(&self.token_embeddings[id * D_MODEL..(id + 1) * D_MODEL]);
                }
            }
            {
                let cos_slice = step_cos_pin.as_mut_slice();
                let sin_slice = step_sin_pin.as_mut_slice();
                for row in 0..rows {
                    cos_slice[row * ROPE_HALF..(row + 1) * ROPE_HALF]
                        .copy_from_slice(&self.text_rope_cos[step]);
                    sin_slice[row * ROPE_HALF..(row + 1) * ROPE_HALF]
                        .copy_from_slice(&self.text_rope_sin[step]);
                }
            }

            let slot = m_usize + step;
            {
                let mask_slice = step_mask_pin.as_mut_slice();
                for row in 0..rows {
                    mask_slice[row * cap + slot] = 0.0;
                }
            }
            step_wp_pin.as_mut_slice()[..rows].fill(slot as i64);

            let ((past_k, past_v), (present_k, present_v)) = if use_b_as_past {
                ((&*k_b, &*v_b), (&*k_a, &*v_a))
            } else {
                ((&*k_a, &*v_a), (&*k_b, &*v_b))
            };
            let step_result = (|| -> Result<()> {
                step_hidden.upload_pinned_async(step_embed_pin, rows * D_MODEL, stream)?;
                cos_buf.upload_pinned_async(step_cos_pin, rows * ROPE_HALF, stream)?;
                sin_buf.upload_pinned_async(step_sin_pin, rows * ROPE_HALF, stream)?;
                mask_buf.upload_pinned_async(step_mask_pin, rows * cap, stream)?;
                wp_buf.upload_pinned_async(step_wp_pin, rows, stream)?;
                decoder_step.run_and_download(
                    &[
                        Binding::input("hidden_in", step_hidden, &[b, 1, D_MODEL as i64]),
                        Binding::input(
                            "depth_residuals",
                            zero_depth,
                            &[N_LAYERS as i64, b, 1, D_MODEL as i64],
                        ),
                        Binding::input("cos", cos_buf, &[b, 1, ROPE_HALF as i64]),
                        Binding::input("sin", sin_buf, &[b, 1, ROPE_HALF as i64]),
                        Binding::input("attn_mask", mask_buf, &[b, 1, 1, cap as i64]),
                        Binding::input("past_k", past_k, &kv_shape),
                        Binding::input("past_v", past_v, &kv_shape),
                        Binding::input("write_pos", wp_buf, &[b, 1]),
                        Binding::output("next_token_id", next_id_buf),
                        Binding::output("present_k", present_k),
                        Binding::output("present_v", present_v),
                    ],
                    next_id_buf,
                    next_id_pin,
                    rows,
                    stream,
                )
            })();
            if let Err(error) = step_result {
                // Drain any already-enqueued async H2D copies before pinned
                // buffers can be reused or dropped.
                let _ = stream.synchronize();
                return Err(error);
            }
            use_b_as_past = !use_b_as_past;

            next_ids.copy_from_slice(&next_id_pin.as_slice()[..rows]);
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

/// Runs a single synthetic `B = 2` pass through every dynamic-batch Hayai
/// session so cold `.jit` caches and newly created execution contexts never see
/// `B = 1` as their first inference on TensorRT-RTX < 1.8.0.
fn warmup_dynamic_batch_sessions(
    device: u32,
    stream: &Stream,
    vision: &mut Session,
    decoder_prefill: &mut Session,
    decoder_step: &mut Session,
) -> Result<()> {
    const B: usize = 2;
    const PATCHES: usize = 4;
    const MERGED: usize = 1;
    const Q_PRE: usize = MERGED + 1;
    const CAP: usize = MIN_CAP;

    let spatial = [[2i64, 2i64]; B];
    let merged = [[1i64, 1i64]; B];
    let pv_buf =
        DeviceBuffer::from_slice(device, &vec![0.0f32; B * PATCHES * SIGLIP_HIDDEN], stream)?;
    let pe_buf =
        DeviceBuffer::from_slice(device, &vec![0.0f32; B * PATCHES * SIGLIP_HIDDEN], stream)?;
    let vm_buf = DeviceBuffer::from_slice(device, &[0.0f32; B * PATCHES], stream)?;
    let gb_buf = DeviceBuffer::from_slice(
        device,
        &gather_blocks(&spatial, &merged, PATCHES as i64, MERGED as i64),
        stream,
    )?;
    let mi_buf = DeviceBuffer::from_slice(device, &mix_indices(&merged, MERGED as i64), stream)?;
    let dc_buf = DeviceBuffer::from_slice(
        device,
        &expand_dual_causal_mask(&merged, MERGED as i64),
        stream,
    )?;
    let prefill_hidden = DeviceBuffer::new(device, B * Q_PRE * D_MODEL * BF16)?;
    let depth_residuals = DeviceBuffer::new(device, N_LAYERS * B * Q_PRE * D_MODEL * BF16)?;
    vision.run(
        &[
            Binding::input(
                "pixel_values",
                &pv_buf,
                &[B as i64, PATCHES as i64, SIGLIP_HIDDEN as i64],
            ),
            Binding::input(
                "pos_embeds",
                &pe_buf,
                &[B as i64, PATCHES as i64, SIGLIP_HIDDEN as i64],
            ),
            Binding::input(
                "vision_attn_mask",
                &vm_buf,
                &[B as i64, 1, 1, PATCHES as i64],
            ),
            Binding::input("gather_blocks", &gb_buf, &[B as i64, MERGED as i64, 4]),
            Binding::input("mix_indices", &mi_buf, &[B as i64, MERGED as i64, 9]),
            Binding::input(
                "dual_causal_mask",
                &dc_buf,
                &[B as i64, FLOW_HEADS as i64, MERGED as i64, MERGED as i64],
            ),
            Binding::output("prefill_hidden", &prefill_hidden),
            Binding::output("depth_residuals", &depth_residuals),
        ],
        stream,
    )?;

    let kv_elems = N_LAYERS * B * KV_HEADS * CAP * HEAD_DIM;
    let zero_kv = vec![0u16; kv_elems];
    let k_a = DeviceBuffer::from_slice(device, &zero_kv, stream)?;
    let v_a = DeviceBuffer::from_slice(device, &zero_kv, stream)?;
    let k_b = DeviceBuffer::new(device, kv_elems * BF16)?;
    let v_b = DeviceBuffer::new(device, kv_elems * BF16)?;
    let kv_shape = [
        N_LAYERS as i64,
        B as i64,
        KV_HEADS as i64,
        CAP as i64,
        HEAD_DIM as i64,
    ];
    let cos_buf = DeviceBuffer::from_slice(device, &[1.0f32; B * Q_PRE * ROPE_HALF], stream)?;
    let sin_buf = DeviceBuffer::from_slice(device, &[0.0f32; B * Q_PRE * ROPE_HALF], stream)?;
    let pre_mask = build_prefill_mask(&merged, MERGED, CAP);
    let mask_buf = DeviceBuffer::from_slice(device, &pre_mask, stream)?;
    let wp_pre = DeviceBuffer::from_slice(device, &[0i64, 1, 0, 1], stream)?;
    let next_id_buf = DeviceBuffer::new(device, B * I64)?;

    decoder_prefill.run(
        &[
            Binding::input(
                "hidden_in",
                &prefill_hidden,
                &[B as i64, Q_PRE as i64, D_MODEL as i64],
            ),
            Binding::input(
                "depth_residuals",
                &depth_residuals,
                &[N_LAYERS as i64, B as i64, Q_PRE as i64, D_MODEL as i64],
            ),
            Binding::input("cos", &cos_buf, &[B as i64, Q_PRE as i64, ROPE_HALF as i64]),
            Binding::input("sin", &sin_buf, &[B as i64, Q_PRE as i64, ROPE_HALF as i64]),
            Binding::input(
                "attn_mask",
                &mask_buf,
                &[B as i64, 1, Q_PRE as i64, CAP as i64],
            ),
            Binding::input("past_k", &k_a, &kv_shape),
            Binding::input("past_v", &v_a, &kv_shape),
            Binding::input("write_pos", &wp_pre, &[B as i64, Q_PRE as i64]),
            Binding::output("next_token_id", &next_id_buf),
            Binding::output("present_k", &k_b),
            Binding::output("present_v", &v_b),
        ],
        stream,
    )?;

    let step_hidden = DeviceBuffer::from_slice(device, &vec![0u16; B * D_MODEL], stream)?;
    let zero_depth = DeviceBuffer::from_slice(device, &vec![0u16; N_LAYERS * B * D_MODEL], stream)?;
    let mut step_mask = vec![f32::NEG_INFINITY; B * CAP];
    for row in 0..B {
        step_mask[row * CAP..row * CAP + 3].fill(0.0);
    }
    let step_mask_buf = DeviceBuffer::from_slice(device, &step_mask, stream)?;
    let wp_step = DeviceBuffer::from_slice(device, &[2i64; B], stream)?;
    decoder_step.run(
        &[
            Binding::input("hidden_in", &step_hidden, &[B as i64, 1, D_MODEL as i64]),
            Binding::input(
                "depth_residuals",
                &zero_depth,
                &[N_LAYERS as i64, B as i64, 1, D_MODEL as i64],
            ),
            Binding::input("cos", &cos_buf, &[B as i64, 1, ROPE_HALF as i64]),
            Binding::input("sin", &sin_buf, &[B as i64, 1, ROPE_HALF as i64]),
            Binding::input("attn_mask", &step_mask_buf, &[B as i64, 1, 1, CAP as i64]),
            Binding::input("past_k", &k_b, &kv_shape),
            Binding::input("past_v", &v_b, &kv_shape),
            Binding::input("write_pos", &wp_step, &[B as i64, 1]),
            Binding::output("next_token_id", &next_id_buf),
            Binding::output("present_k", &k_a),
            Binding::output("present_v", &v_a),
        ],
        stream,
    )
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

fn build_prefill_mask(merged: &[[i64; 2]], m_vision: usize, cap: usize) -> Vec<f32> {
    let q = m_vision + 1;
    let mut mask = vec![f32::NEG_INFINITY; merged.len() * q * cap];
    for (row, &[h, w]) in merged.iter().enumerate() {
        let valid = (h * w) as usize;
        for query in 0..q {
            let base = (row * q + query) * cap;
            mask[base..base + valid].fill(0.0);
            if query == m_vision {
                mask[base + m_vision] = 0.0;
            }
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

    #[test]
    fn select_cap_covers_prefill_and_max_new_tokens() {
        for m in [1, 16, 64, 65, 128, 256, 257, 512] {
            let cap = select_cap(m);
            assert!(cap >= MIN_CAP && cap <= MAX_CAP, "m={m} cap={cap}");
            assert!(
                m + MAX_NEW_TOKENS <= cap,
                "m={m} + {MAX_NEW_TOKENS} exceeds cap={cap}"
            );
        }
        assert_eq!(select_cap(64), 320);
        assert_eq!(select_cap(65), 512);
        assert_eq!(select_cap(256), 512);
        assert_eq!(select_cap(257), 768);
    }

    #[test]
    fn b1_first_warmup_triggers_on_tensorrt_rtx_1_7_1_and_skips_1_8() {
        assert!(needs_b1_first_warmup(10700));
        assert!(needs_b1_first_warmup(10701));
        assert!(!needs_b1_first_warmup(10800));
        assert!(!needs_b1_first_warmup(10802));
    }

    #[test]
    fn static_prefill_mask_omits_dummy_slot_and_masks_padding_and_future_cap() {
        let mask = build_prefill_mask(&[[2, 2], [1, 2]], 4, 8);
        // Row 0: valid=4, q=5 (0..=4), cap=8.
        for query in 0..5 {
            let row0 = &mask[query * 8..(query + 1) * 8];
            assert_eq!(&row0[..4], &[0.0; 4]);
            assert_eq!(row0[4], if query == 4 { 0.0 } else { f32::NEG_INFINITY });
            assert!(
                row0[5..]
                    .iter()
                    .all(|v| v.is_infinite() && v.is_sign_negative())
            );
        }
        // Row 1: valid=2, visual slots 2..4 masked, BOS attends to 0..2 and slot 4.
        let bos_row1 = &mask[(5 + 4) * 8..(5 + 5) * 8];
        assert_eq!(bos_row1[0], 0.0);
        assert_eq!(bos_row1[1], 0.0);
        assert!(bos_row1[2].is_infinite() && bos_row1[2].is_sign_negative());
        assert!(bos_row1[3].is_infinite() && bos_row1[3].is_sign_negative());
        assert_eq!(bos_row1[4], 0.0);
        assert!(
            bos_row1[5..]
                .iter()
                .all(|v| v.is_infinite() && v.is_sign_negative())
        );
    }
}
