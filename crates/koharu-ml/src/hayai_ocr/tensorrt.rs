//! Hayai OCR v2.7 Supernova on TensorRT-RTX.
//!
//! Runs two strongly typed BF16 ONNX graphs exported by
//! `koharu-lab/exports/koharu-onnx/hayai-ocr/export.py`:
//!   1. `hayai-ocr-vision-bf16.onnx`: SigLIP2 NaFlex encoder + streamed 2x2
//!      `StaticDepthFusion` + `DSCProjector` + `VisualCausalFlow`, producing
//!      `<bos>`-appended prefill hidden states and depth residuals directly in
//!      device memory.
//!   2. `hayai-ocr-decoder-bf16.onnx`: unified 12-layer GQA decoder handling
//!      both prefill and autoregressive decode steps with on-GPU greedy argmax.
//!
//! Position and token embedding tables live in CPU RAM (`hayai-ocr-tables.safetensors`)
//! and per-batch device buffers are allocated transiently for each batch, leaving
//! zero persistent I/O VRAM between calls.

use std::{path::Path, sync::Mutex};

use anyhow::{Context, Result, anyhow, bail, ensure};
use koharu_tensorrt::{Binding, DeviceBuffer, Session, ShapeRange, Stream};
use safetensors::{Dtype, SafeTensors};

use super::{
    config::{HayaiConfig, decoder, siglip2},
    processor::{HostImageInput, Tokenizer},
};

crate::model_repository!("8q0sb/koharu-onnx" @ "29d4c41b59b0194385b65985586f4cd4095ba086" {
    VISION = "hayai-ocr/hayai-ocr-vision-bf16.onnx",
    DECODER = "hayai-ocr/hayai-ocr-decoder-bf16.onnx",
    TABLES = "hayai-ocr/hayai-ocr-tables.safetensors",
});

pub(super) const MAX_BATCH: usize = 12;
const MAX_NEW_TOKENS: usize = 128;
const MAX_PATCHES: i64 = 512;
const MAX_MERGED: i64 = 256;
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
const DOWNSCALE: i64 = decoder::DOWNSCALE;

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
        let bos_token_id = tokenizer.bos_token_id();
        let eos_token_id = tokenizer.eos_token_id();
        let pad_token_id = tokenizer.pad_token_id();

        tokio_rayon::spawn(move || {
            Self::open(
                device,
                &vision_path,
                &decoder_path,
                &tables_path,
                vocab_size,
                bos_token_id,
                eos_token_id,
                pad_token_id,
            )
        })
        .await
    }

    #[allow(clippy::too_many_arguments)]
    fn open(
        device: u32,
        vision_path: &Path,
        decoder_path: &Path,
        tables_path: &Path,
        vocab_size: usize,
        bos_token_id: i64,
        eos_token_id: i64,
        pad_token_id: i64,
    ) -> Result<Self> {
        let (position_embedding, token_embeddings) = load_tables(tables_path, vocab_size)?;
        let max_b = MAX_BATCH as i64;
        let opt_b = 8.min(max_b);
        let hidden = SIGLIP_HIDDEN as i64;
        let d_model = D_MODEL as i64;
        let n_layers = N_LAYERS as i64;
        let kv_heads = KV_HEADS as i64;
        let head_dim = HEAD_DIM as i64;
        let rope_half = ROPE_HALF as i64;
        let flow_heads = FLOW_HEADS as i64;

        let stream = Stream::new(device)?;
        let vision = crate::backend::tensorrt_session(
            device,
            vision_path,
            "hayai-ocr-vision",
            false,
            &[
                ShapeRange {
                    name: "pixel_values",
                    min: &[1, 1, hidden],
                    opt: &[opt_b, 256, hidden],
                    max: &[max_b, MAX_PATCHES, hidden],
                },
                ShapeRange {
                    name: "pos_embeds",
                    min: &[1, 1, hidden],
                    opt: &[opt_b, 256, hidden],
                    max: &[max_b, MAX_PATCHES, hidden],
                },
                ShapeRange {
                    name: "vision_attn_mask",
                    min: &[1, 1, 1, 1],
                    opt: &[opt_b, 1, 1, 256],
                    max: &[max_b, 1, 1, MAX_PATCHES],
                },
                ShapeRange {
                    name: "gather_blocks",
                    min: &[1, 1, 4],
                    opt: &[opt_b, 64, 4],
                    max: &[max_b, MAX_MERGED, 4],
                },
                ShapeRange {
                    name: "mix_indices",
                    min: &[1, 1, 9],
                    opt: &[opt_b, 64, 9],
                    max: &[max_b, MAX_MERGED, 9],
                },
                ShapeRange {
                    name: "dual_causal_mask",
                    min: &[1, flow_heads, 1, 1],
                    opt: &[opt_b, flow_heads, 64, 64],
                    max: &[max_b, flow_heads, MAX_MERGED, MAX_MERGED],
                },
            ],
        )?;
        let decoder = crate::backend::tensorrt_session(
            device,
            decoder_path,
            "hayai-ocr-decoder",
            false,
            &[
                ShapeRange {
                    name: "hidden_in",
                    min: &[1, 1, d_model],
                    opt: &[opt_b, 1, d_model],
                    max: &[max_b, MAX_PREFILL_Q, d_model],
                },
                ShapeRange {
                    name: "depth_residuals",
                    min: &[n_layers, 1, 1, d_model],
                    opt: &[n_layers, opt_b, 1, d_model],
                    max: &[n_layers, max_b, MAX_PREFILL_Q, d_model],
                },
                ShapeRange {
                    name: "cos",
                    min: &[1, 1, rope_half],
                    opt: &[opt_b, 1, rope_half],
                    max: &[max_b, MAX_PREFILL_Q, rope_half],
                },
                ShapeRange {
                    name: "sin",
                    min: &[1, 1, rope_half],
                    opt: &[opt_b, 1, rope_half],
                    max: &[max_b, MAX_PREFILL_Q, rope_half],
                },
                ShapeRange {
                    name: "attn_mask",
                    min: &[1, 1, 1, 2],
                    opt: &[opt_b, 1, 1, 128],
                    max: &[max_b, 1, MAX_PREFILL_Q, MAX_TOTAL],
                },
                ShapeRange {
                    name: "past_k",
                    min: &[n_layers, 1, kv_heads, 1, head_dim],
                    opt: &[n_layers, opt_b, kv_heads, 127, head_dim],
                    max: &[n_layers, max_b, kv_heads, MAX_PAST, head_dim],
                },
                ShapeRange {
                    name: "past_v",
                    min: &[n_layers, 1, kv_heads, 1, head_dim],
                    opt: &[n_layers, opt_b, kv_heads, 127, head_dim],
                    max: &[n_layers, max_b, kv_heads, MAX_PAST, head_dim],
                },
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
    }

    pub(super) fn generate(&self, inputs: &[&HostImageInput]) -> Result<Vec<Vec<i64>>> {
        let rows = inputs.len();
        ensure!(
            (1..=MAX_BATCH).contains(&rows),
            "Hayai OCR TensorRT batch size must be in 1..={MAX_BATCH}, got {rows}"
        );

        let spatial_shapes: Vec<[i64; 2]> = inputs.iter().map(|i| i.spatial_shape).collect();
        let lengths: Vec<i64> = spatial_shapes.iter().map(|&[h, w]| h * w).collect();
        let patches = lengths.iter().copied().max().unwrap_or(1);
        ensure!(
            (1..=MAX_PATCHES).contains(&patches),
            "Hayai OCR patch count {patches} exceeds TensorRT profile limit {MAX_PATCHES}"
        );
        let merged_shapes: Vec<[i64; 2]> = spatial_shapes
            .iter()
            .map(|&[h, w]| {
                [
                    (h + DOWNSCALE - 1) / DOWNSCALE,
                    (w + DOWNSCALE - 1) / DOWNSCALE,
                ]
            })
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

        let p_usize = patches as usize;
        let m_usize = m_vision as usize;

        // Pack host vision inputs.
        let mut pixel_values_host = vec![0.0f32; rows * p_usize * SIGLIP_HIDDEN];
        let mut pos_embeds_host = vec![0.0f32; rows * p_usize * SIGLIP_HIDDEN];
        let mut vision_mask_host = vec![0.0f32; rows * p_usize];
        for (row, (input, &[h, w])) in inputs.iter().zip(&spatial_shapes).enumerate() {
            let valid_p = (h * w) as usize;
            let dst_base = row * p_usize * SIGLIP_HIDDEN;
            pixel_values_host[dst_base..dst_base + valid_p * SIGLIP_HIDDEN]
                .copy_from_slice(&input.pixel_values);
            let interp =
                interpolate_pos_embeddings(&self.position_embedding, h as usize, w as usize);
            pos_embeds_host[dst_base..dst_base + valid_p * SIGLIP_HIDDEN].copy_from_slice(&interp);
            for p in valid_p..p_usize {
                vision_mask_host[row * p_usize + p] = f32::NEG_INFINITY;
            }
        }

        let gather_blocks_host =
            build_gather_blocks(&spatial_shapes, &merged_shapes, patches, m_vision);
        let mix_indices_host = build_mix_indices(&merged_shapes, m_vision);
        let dual_causal_host = build_dual_causal_mask(&merged_shapes, m_vision);

        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow!("Hayai OCR TensorRT state lock is poisoned"))?;
        let State {
            vision,
            decoder,
            stream,
        } = &mut *state;

        // 1. Vision + Projector + DepthFusion pass (all input buffers drop right after).
        let q_prefill = m_usize + 1;
        let prefill_hidden = DeviceBuffer::new(self.device, rows * q_prefill * D_MODEL * BF16)?;
        let depth_residuals =
            DeviceBuffer::new(self.device, N_LAYERS * rows * q_prefill * D_MODEL * BF16)?;
        {
            let mut pv_buf = DeviceBuffer::new(self.device, pixel_values_host.len() * F32)?;
            let mut pe_buf = DeviceBuffer::new(self.device, pos_embeds_host.len() * F32)?;
            let mut vm_buf = DeviceBuffer::new(self.device, vision_mask_host.len() * F32)?;
            let mut gb_buf = DeviceBuffer::new(self.device, gather_blocks_host.len() * I64)?;
            let mut mi_buf = DeviceBuffer::new(self.device, mix_indices_host.len() * I64)?;
            let mut dc_buf = DeviceBuffer::new(self.device, dual_causal_host.len() * F32)?;

            pv_buf.upload(&pixel_values_host, stream)?;
            pe_buf.upload(&pos_embeds_host, stream)?;
            vm_buf.upload(&vision_mask_host, stream)?;
            gb_buf.upload(&gather_blocks_host, stream)?;
            mi_buf.upload(&mix_indices_host, stream)?;
            dc_buf.upload(&dual_causal_host, stream)?;

            let b = rows as i64;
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

        // 2. Decoder prefill + autoregressive decode loop with ping-pong KV buffers.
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

        let (prefill_cos_host, prefill_sin_host) = self.build_prefill_rope(&merged_shapes, m_usize);
        let prefill_total = 1 + q_prefill;
        let prefill_mask_host = build_prefill_mask(&merged_shapes, m_usize);

        let mut cos_buf = DeviceBuffer::new(self.device, rows * q_prefill * ROPE_HALF * F32)?;
        let mut sin_buf = DeviceBuffer::new(self.device, rows * q_prefill * ROPE_HALF * F32)?;
        let mask_elems = (rows * q_prefill * prefill_total).max(rows * max_kv_len);
        let mut mask_buf = DeviceBuffer::new(self.device, mask_elems * F32)?;
        let next_id_buf = DeviceBuffer::new(self.device, rows * I64)?;

        cos_buf.upload(&prefill_cos_host, stream)?;
        sin_buf.upload(&prefill_sin_host, stream)?;
        mask_buf.upload(&prefill_mask_host, stream)?;

        let b = rows as i64;
        decoder.run(
            &[
                Binding::input(
                    "hidden_in",
                    &prefill_hidden,
                    &[b, q_prefill as i64, D_MODEL as i64],
                ),
                Binding::input(
                    "depth_residuals",
                    &depth_residuals,
                    &[N_LAYERS as i64, b, q_prefill as i64, D_MODEL as i64],
                ),
                Binding::input("cos", &cos_buf, &[b, q_prefill as i64, ROPE_HALF as i64]),
                Binding::input("sin", &sin_buf, &[b, q_prefill as i64, ROPE_HALF as i64]),
                Binding::input(
                    "attn_mask",
                    &mask_buf,
                    &[b, 1, q_prefill as i64, prefill_total as i64],
                ),
                Binding::input(
                    "past_k",
                    &k_a,
                    &[N_LAYERS as i64, b, KV_HEADS as i64, 1, HEAD_DIM as i64],
                ),
                Binding::input(
                    "past_v",
                    &v_a,
                    &[N_LAYERS as i64, b, KV_HEADS as i64, 1, HEAD_DIM as i64],
                ),
                Binding::output("next_token_id", &next_id_buf),
                Binding::output("present_k", &k_b),
                Binding::output("present_v", &v_b),
            ],
            stream,
        )?;
        // Free prefill hidden states and depth residuals before decoding steps.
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
        let mut zero_depth = DeviceBuffer::new(self.device, N_LAYERS * rows * D_MODEL * BF16)?;
        zero_depth.upload(&vec![0u16; N_LAYERS * rows * D_MODEL], stream)?;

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
                let src = &self.token_embeddings[id * D_MODEL..(id + 1) * D_MODEL];
                step_embed_host[row * D_MODEL..(row + 1) * D_MODEL].copy_from_slice(src);
            }
            step_hidden.upload(&step_embed_host, stream)?;

            let cos_row = &self.text_rope_cos[step];
            let sin_row = &self.text_rope_sin[step];
            for row in 0..rows {
                step_cos_host[row * ROPE_HALF..(row + 1) * ROPE_HALF].copy_from_slice(cos_row);
                step_sin_host[row * ROPE_HALF..(row + 1) * ROPE_HALF].copy_from_slice(sin_row);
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

            let (past_k, past_v, present_k, present_v) = if use_b_as_past {
                (&k_b, &v_b, &k_a, &v_a)
            } else {
                (&k_a, &v_a, &k_b, &v_b)
            };
            decoder.run(
                &[
                    Binding::input("hidden_in", &step_hidden, &[b, 1, D_MODEL as i64]),
                    Binding::input(
                        "depth_residuals",
                        &zero_depth,
                        &[N_LAYERS as i64, b, 1, D_MODEL as i64],
                    ),
                    Binding::input("cos", &cos_buf, &[b, 1, ROPE_HALF as i64]),
                    Binding::input("sin", &sin_buf, &[b, 1, ROPE_HALF as i64]),
                    Binding::input("attn_mask", &mask_buf, &[b, 1, 1, total_len as i64]),
                    Binding::input(
                        "past_k",
                        past_k,
                        &[
                            N_LAYERS as i64,
                            b,
                            KV_HEADS as i64,
                            past_len as i64,
                            HEAD_DIM as i64,
                        ],
                    ),
                    Binding::input(
                        "past_v",
                        past_v,
                        &[
                            N_LAYERS as i64,
                            b,
                            KV_HEADS as i64,
                            past_len as i64,
                            HEAD_DIM as i64,
                        ],
                    ),
                    Binding::output("next_token_id", &next_id_buf),
                    Binding::output("present_k", present_k),
                    Binding::output("present_v", present_v),
                ],
                stream,
            )?;
            use_b_as_past = !use_b_as_past;

            next_id_buf.download(&mut next_ids, stream)?;
            for (row, &tok) in next_ids.iter().enumerate() {
                if finished[row] {
                    continue;
                }
                if stops(tok) {
                    finished[row] = true;
                } else {
                    tokens[row].push(tok);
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
        let rows = merged_shapes.len();
        let q = m_vision + 1;
        let mut cos = vec![1.0f32; rows * q * ROPE_HALF];
        let mut sin = vec![0.0f32; rows * q * ROPE_HALF];
        for (row, &[h, w]) in merged_shapes.iter().enumerate() {
            let base = row * q * ROPE_HALF;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let token = y * w as usize + x;
                    let off = base + token * ROPE_HALF;
                    for k in 0..ROPE_AXIS_FREQS {
                        let ay = y as f32 * self.inv_freq[k];
                        let ax = x as f32 * self.inv_freq[k];
                        cos[off + k] = ay.cos();
                        sin[off + k] = ay.sin();
                        cos[off + ROPE_AXIS_FREQS + k] = ax.cos();
                        sin[off + ROPE_AXIS_FREQS + k] = ax.sin();
                    }
                }
            }
            // Last slot is <bos> at text step 0.
            let bos_off = base + m_vision * ROPE_HALF;
            cos[bos_off..bos_off + ROPE_HALF].copy_from_slice(&self.text_rope_cos[0]);
            sin[bos_off..bos_off + ROPE_HALF].copy_from_slice(&self.text_rope_sin[0]);
        }
        (cos, sin)
    }
}

fn load_tables(path: &Path, vocab_size: usize) -> Result<(Vec<f32>, Vec<u16>)> {
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let tensors = SafeTensors::deserialize(&bytes)
        .with_context(|| format!("failed to parse {}", path.display()))?;

    let pos_view = tensors
        .tensor("position_embedding")
        .context("missing position_embedding table")?;
    ensure!(
        pos_view.dtype() == Dtype::F32 && pos_view.shape() == [POS_GRID * POS_GRID, SIGLIP_HIDDEN],
        "unexpected position_embedding tensor: {:?} {:?}",
        pos_view.dtype(),
        pos_view.shape()
    );
    let position_embedding: Vec<f32> = pos_view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();

    let tok_view = tensors
        .tensor("token_embeddings")
        .context("missing token_embeddings table")?;
    if tok_view.dtype() != Dtype::BF16 || tok_view.shape() != [vocab_size, D_MODEL] {
        bail!(
            "unexpected token_embeddings tensor: {:?} {:?}, expected BF16 [{vocab_size}, {D_MODEL}]",
            tok_view.dtype(),
            tok_view.shape()
        );
    }
    let token_embeddings: Vec<u16> = tok_view
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();

    Ok((position_embedding, token_embeddings))
}

fn compute_inv_freq() -> [f32; ROPE_AXIS_FREQS] {
    let d_axis = ROPE_HALF as f64;
    let ln_theta = decoder::ROPE_THETA.ln();
    let mut inv_freq = [0.0f32; ROPE_AXIS_FREQS];
    for (k, slot) in inv_freq.iter_mut().enumerate() {
        let dim = (k * 2) as f64;
        *slot = (-(dim / d_axis) * ln_theta).exp() as f32;
    }
    inv_freq
}

fn compute_text_rope(
    inv_freq: &[f32; ROPE_AXIS_FREQS],
) -> (Vec<[f32; ROPE_HALF]>, Vec<[f32; ROPE_HALF]>) {
    let mut cos = Vec::with_capacity(MAX_NEW_TOKENS + 1);
    let mut sin = Vec::with_capacity(MAX_NEW_TOKENS + 1);
    for step in 0..=MAX_NEW_TOKENS {
        let pos = step as f32 + decoder::TEXT_ROPE_OFFSET as f32;
        let mut c = [0.0f32; ROPE_HALF];
        let mut s = [0.0f32; ROPE_HALF];
        for k in 0..ROPE_AXIS_FREQS {
            let angle = pos * inv_freq[k];
            let cv = angle.cos();
            let sv = angle.sin();
            c[k] = cv;
            c[ROPE_AXIS_FREQS + k] = cv;
            s[k] = sv;
            s[ROPE_AXIS_FREQS + k] = sv;
        }
        cos.push(c);
        sin.push(s);
    }
    (cos, sin)
}

/// 1D antialiased bilinear filter weights matching PyTorch's
/// `_upsample_bilinear2d_aa(..., align_corners=False)`.
fn aa_bilinear_weights(in_size: usize, out_size: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = in_size as f64 / out_size as f64;
    let support = scale.max(1.0);
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut rows = Vec::with_capacity(out_size);
    for i in 0..out_size {
        let center = scale * (i as f64 + 0.5);
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax =
            (((center + support + 0.5).floor() as isize).min(in_size as isize)).max(0) as usize;
        let mut weights = Vec::with_capacity(xmax.saturating_sub(xmin));
        let mut total = 0.0f64;
        for x in xmin..xmax {
            let d = ((x as f64 + 0.5 - center) * invscale).abs();
            let w = (1.0 - d).max(0.0);
            if w > 0.0 {
                weights.push((x, w));
                total += w;
            }
        }
        let inv_total = if total > 0.0 { 1.0 / total } else { 0.0 };
        rows.push(
            weights
                .into_iter()
                .map(|(x, w)| (x, (w * inv_total) as f32))
                .collect(),
        );
    }
    rows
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
        let dst_row = &mut out[oy * width * SIGLIP_HIDDEN..(oy + 1) * width * SIGLIP_HIDDEN];
        for &(iy, w) in taps {
            let src_row = &horiz[iy * width * SIGLIP_HIDDEN..(iy + 1) * width * SIGLIP_HIDDEN];
            for (d, &s) in dst_row.iter_mut().zip(src_row) {
                *d += s * w;
            }
        }
    }
    out
}

fn build_gather_blocks(
    spatial_shapes: &[[i64; 2]],
    merged: &[[i64; 2]],
    patches: i64,
    length: i64,
) -> Vec<i64> {
    let r = DOWNSCALE;
    let mut index = Vec::with_capacity(spatial_shapes.len() * (length * r * r) as usize);
    for (row, (&[height, width], &[_, merged_width])) in
        spatial_shapes.iter().zip(merged).enumerate()
    {
        let merged_width = merged_width.max(1);
        for token in 0..length {
            let (y, x) = (token / merged_width, token % merged_width);
            for dy in 0..r {
                for dx in 0..r {
                    let source_y = (y * r + dy).min(height - 1).max(0);
                    let source_x = (x * r + dx).min(width - 1).max(0);
                    index.push(row as i64 * patches + source_y * width + source_x);
                }
            }
        }
    }
    index
}

fn build_mix_indices(merged: &[[i64; 2]], length: i64) -> Vec<i64> {
    let mut index = Vec::with_capacity(merged.len() * (length * 9) as usize);
    for (row, &[height, width]) in merged.iter().enumerate() {
        let (last_y, last_x) = ((height - 1).max(0), (width - 1).max(0));
        let stride = width.max(1);
        for token in 0..length {
            let (y, x) = (token / stride, token % stride);
            let ys = [(y - 1).max(0), y.min(last_y), (y + 1).min(last_y)];
            let xs = [(x - 1).max(0), x.min(last_x), (x + 1).min(last_x)];
            for source_y in ys {
                for source_x in xs {
                    index.push(row as i64 * length + source_y * width + source_x);
                }
            }
        }
    }
    index
}

fn build_dual_causal_mask(merged: &[[i64; 2]], length: i64) -> Vec<f32> {
    let len = length as usize;
    let plane = len * len;
    let half = FLOW_HEADS / 2;
    let mut mask = vec![0.0f32; merged.len() * FLOW_HEADS * plane];
    let mut horiz = vec![0.0f32; plane];
    let mut vert = vec![0.0f32; plane];
    for (row, &[height, width]) in merged.iter().enumerate() {
        let (height, width) = (height.max(1), width.max(1));
        let valid = height * width;
        let rank = |token: i64| (width - 1 - token % width) * height + token / width;
        for query in 0..length {
            for key in 0..length {
                let idx = query as usize * len + key as usize;
                let seen_h = (query >= key && key < valid) || (query >= valid && key == 0);
                let seen_v =
                    (rank(query) >= rank(key) && key < valid) || (query >= valid && key == 0);
                horiz[idx] = if seen_h { 0.0 } else { f32::NEG_INFINITY };
                vert[idx] = if seen_v { 0.0 } else { f32::NEG_INFINITY };
            }
        }
        let base = row * FLOW_HEADS * plane;
        for h in 0..half {
            mask[base + h * plane..base + (h + 1) * plane].copy_from_slice(&horiz);
            mask[base + (half + h) * plane..base + (half + h + 1) * plane].copy_from_slice(&vert);
        }
    }
    mask
}

fn build_prefill_mask(merged: &[[i64; 2]], m_vision: usize) -> Vec<f32> {
    let q = m_vision + 1;
    let total = q + 1; // slot 0 = dummy past slot, 1..=m_vision = vision, m_vision+1 = <bos>
    let mut mask = Vec::with_capacity(merged.len() * q * total);
    for &[h, w] in merged {
        let valid = (h * w) as usize;
        for query in 0..q {
            mask.push(f32::NEG_INFINITY); // dummy past slot
            for key in 0..m_vision {
                mask.push(if key < valid { 0.0 } else { f32::NEG_INFINITY });
            }
            // Block-causal: vision queries cannot attend to <bos>; <bos> attends to itself.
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
            let weights = aa_bilinear_weights(16, out);
            assert_eq!(weights.len(), out);
            for taps in weights {
                let sum: f32 = taps.iter().map(|&(_, w)| w).sum();
                assert!((sum - 1.0).abs() < 1e-5, "out={out} sum={sum}");
            }
        }
    }
}
