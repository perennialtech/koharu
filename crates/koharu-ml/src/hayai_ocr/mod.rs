//! Hayai OCR v2.7 Supernova: crop-level OCR for Japanese, Chinese, Korean,
//! and English text. A SigLIP2 NaFlex encoder's 2x2 patch blocks are merged
//! into one token each by a projector that also reads them in both writing
//! directions, then a small GQA transformer decoder reads them over a shared
//! visual and textual prefix, with every encoder depth fused into its visual
//! tokens, block-causal attention, and 2D multimodal RoPE.
//!
//! Upstream base architecture and tokenizer:
//! https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/tree/b00317ed69fccee5f787187d913fcf8a96f37f65
//! Fine-tuned weights (`a085_v085` WiSE-FT merge for Chinese manga OCR with
//! JA/KO/EN non-regression):
//! https://huggingface.co/8q0sb/koharu-lab/tree/47f1049aa5692a88e4a5522b9e1b3b720530d876/hayai-ocr-v27-zh-ft-v1/wise_ft/a085_v085

mod config;
mod model;
mod processor;
mod tensorrt;

use crate::backend::torch_device;
use anyhow::{Context, Result, ensure};
use image::DynamicImage;
use koharu_torch::Device;
use rayon::prelude::*;

use self::{config::HayaiConfig, model::Model, processor::Tokenizer};

crate::model_repository!("JustANormalTinkerer/hayai-ocr-v2.7-supernova" @ "b00317ed69fccee5f787187d913fcf8a96f37f65" {
    CONFIG = "config.json",
    TOKENIZER = "tokenizer.json",
});

crate::model_repository!("8q0sb/koharu-lab" @ "47f1049aa5692a88e4a5522b9e1b3b720530d876" {
    WEIGHTS = "hayai-ocr-v27-zh-ft-v1/wise_ft/a085_v085/model.safetensors",
});

// Each crop is padded to the largest patch grid in the batch. Cap the
// number of simultaneous vision activations and decoder KV caches per page.
const MAX_BATCH: usize = 24;

#[derive(Debug)]
pub struct HayaiOcr {
    network: Network,
    tokenizer: Tokenizer,
}

#[derive(Debug)]
enum Network {
    Torch { device: Device, model: Box<Model> },
    TensorRt(Box<tensorrt::Network>),
}

impl HayaiOcr {
    pub async fn load(device: crate::Device) -> Result<Self> {
        let (config_path, tokenizer_path) = tokio::try_join!(CONFIG.resolve(), TOKENIZER.resolve())
            .context("failed to resolve Hayai OCR config and tokenizer")?;
        let config: HayaiConfig = serde_json::from_slice(&std::fs::read(config_path)?)?;
        config.validate()?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path)?;
        ensure!(
            tokenizer.len() == config.vocab_size as usize,
            "Hayai OCR vocabulary has {} entries but the decoder has {} outputs",
            tokenizer.len(),
            config.vocab_size
        );

        if let Some(index) = crate::backend::tensorrt_device(device, 80) {
            let network = tensorrt::Network::load(index, &config, &tokenizer)
                .await
                .context("failed to load Hayai OCR on TensorRT-RTX")?;
            return Ok(Self {
                network: Network::TensorRt(Box::new(network)),
                tokenizer,
            });
        }

        let (device, kind) = torch_device(device);
        let weights = WEIGHTS
            .resolve()
            .await
            .context("failed to resolve Hayai OCR's weights")?;
        let _guard = koharu_torch::no_grad_guard();
        let mut model = Model::new(&config, &tokenizer, device, kind)?;
        model.load(&weights)?;
        Ok(Self {
            network: Network::Torch {
                device,
                model: Box::new(model),
            },
            tokenizer,
        })
    }

    /// The text of each crop, the crops decoded together.
    pub fn inference(&self, images: &[DynamicImage]) -> Result<Vec<String>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        match &self.network {
            Network::TensorRt(network) => {
                let preprocessed = images
                    .par_iter()
                    .map(processor::preprocess_host)
                    .collect::<Result<Vec<_>>>()?;
                // Group crops with similar patch counts to minimize batch padding.
                let mut order: Vec<usize> = (0..preprocessed.len()).collect();
                order.sort_by_key(|&idx| {
                    let [h, w] = preprocessed[idx].spatial_shape;
                    h * w
                });
                let mut texts = vec![String::new(); images.len()];
                for chunk in order.chunks(tensorrt::MAX_BATCH) {
                    let batch: Vec<_> = chunk.iter().map(|&idx| &preprocessed[idx]).collect();
                    let token_ids = network.generate(&batch)?;
                    for (&orig_idx, ids) in chunk.iter().zip(&token_ids) {
                        texts[orig_idx] = self.tokenizer.decode(ids)?;
                    }
                }
                Ok(texts)
            }
            Network::Torch { device, model } => recognize_batches(images, |images| {
                let _guard = koharu_torch::no_grad_guard();
                let inputs = images
                    .iter()
                    .map(|image| processor::preprocess(image, *device))
                    .collect::<Result<Vec<_>>>()?;
                let token_ids = model.generate(&inputs, &self.tokenizer, *device)?;
                token_ids
                    .iter()
                    .map(|token_ids| self.tokenizer.decode(token_ids))
                    .collect()
            }),
        }
    }
}

fn recognize_batches(
    images: &[DynamicImage],
    mut recognize: impl FnMut(&[DynamicImage]) -> Result<Vec<String>>,
) -> Result<Vec<String>> {
    let mut texts = Vec::with_capacity(images.len());
    for batch in images.chunks(MAX_BATCH) {
        texts.extend(recognize(batch)?);
    }
    Ok(texts)
}

/// Detects a degenerate autoregressive repetition loop at the tail of `tokens`
/// and returns the truncated length to keep before halting that sequence.
///
/// Thresholds are deliberately conservative for Byte-Level BPE (where a single
/// CJK character may span 1-3 tokens) so legitimate manga repetitions such as
/// laughter, screams, ellipses, or repeated short exclamations are never
/// truncated, while runaway loops on dense walls of text terminate early.
pub(super) fn detect_repetition_loop(tokens: &[i64]) -> Option<usize> {
    const MAX_PERIOD: usize = 24;
    let len = tokens.len();
    for period in 1..=MAX_PERIOD {
        let (min_repeats, keep_copies) = match period {
            1 => (16, 3),
            2..=3 => (11, 1),
            4..=5 => (8, 1),
            _ => (7, 1),
        };
        if len < period * min_repeats {
            continue;
        }
        let unit = &tokens[len - period..];
        let mut repeats = 1;
        let mut pos = len - period;
        while pos >= period && &tokens[pos - period..pos] == unit {
            repeats += 1;
            pos -= period;
        }
        if repeats >= min_repeats {
            return Some(len - (repeats - keep_copies) * period);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_crops_skip_inference() -> Result<()> {
        assert!(recognize_batches(&[], |_| unreachable!())?.is_empty());
        Ok(())
    }

    #[test]
    fn bounded_batches_keep_crop_order() -> Result<()> {
        let images: Vec<_> = (1..=50).map(|w| DynamicImage::new_rgb8(w, 1)).collect();
        let mut sizes = Vec::new();
        let texts = recognize_batches(&images, |batch| {
            sizes.push(batch.len());
            Ok(batch.iter().map(|crop| crop.width().to_string()).collect())
        })?;
        assert_eq!(sizes, [24, 24, 2]);
        assert_eq!(texts, (1..=50).map(|w| w.to_string()).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn repetition_loop_breaker_preserves_legitimate_repetitions() {
        // 15 single-token repeats (e.g. long laughter/scream) stay untouched.
        assert_eq!(detect_repetition_loop(&vec![42; 15]), None);
        // 10 repeats of a 2-token or 3-token CJK glyph stay untouched.
        let ten_two_tok: Vec<i64> = [101, 202].repeat(10);
        assert_eq!(detect_repetition_loop(&ten_two_tok), None);
        let ten_three_tok: Vec<i64> = [101, 202, 303].repeat(10);
        assert_eq!(detect_repetition_loop(&ten_three_tok), None);
        // 7 repeats of a 4-token phrase and 6 repeats of a 7-token phrase stay untouched.
        let seven_four_tok: Vec<i64> = [10, 20, 30, 40].repeat(7);
        assert_eq!(detect_repetition_loop(&seven_four_tok), None);
        let six_seven_tok: Vec<i64> = [1, 2, 3, 4, 5, 6, 7].repeat(6);
        assert_eq!(detect_repetition_loop(&six_seven_tok), None);
    }

    #[test]
    fn repetition_loop_breaker_halts_and_trims_runaway_tails() {
        let mut seq = vec![7, 8, 9];
        seq.extend([101, 202].repeat(11));
        assert_eq!(detect_repetition_loop(&seq), Some(5));

        let mut single = vec![5];
        single.extend(std::iter::repeat_n(99, 16));
        assert_eq!(detect_repetition_loop(&single), Some(4));

        let mut phrase = vec![1, 2];
        phrase.extend([10, 11, 12, 13, 14, 15].repeat(7));
        assert_eq!(detect_repetition_loop(&phrase), Some(8));
    }

    #[tokio::test]
    #[ignore = "requires LibTorch, the checkpoint, and upstream benches/fixtures/ocr/title.png"]
    async fn checkpoint_matches_upstream_character_sequence() -> anyhow::Result<()> {
        let input =
            std::env::var_os("KOHARU_HAYAI_TITLE_FIXTURE").context(
                "set KOHARU_HAYAI_TITLE_FIXTURE to upstream crates/koharu-ml/benches/fixtures/ocr/title.png",
            )?;
        let crop = image::open(input)?;
        crate::init(&[crate::Feature::Torch]).await?;
        let device = crate::device(false);
        let model = HayaiOcr::load(device).await?;
        let text = model.inference(&[crop])?;
        // Verified against the pinned upstream `HayaiModel.generate` in greedy
        // mode on the identical fixture crop.
        assert_eq!(text, ["対策委員会です!"]);
        Ok(())
    }
}
