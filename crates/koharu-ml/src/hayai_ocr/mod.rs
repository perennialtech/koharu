//! Hayai OCR v2.7 Supernova: crop-level OCR for Japanese, Chinese, Korean,
//! and English text. A SigLIP2 NaFlex encoder's 2x2 patch blocks are merged
//! into one token each by a projector that also reads them in both writing
//! directions, then a small GQA transformer decoder reads them over a shared
//! visual and textual prefix, with every encoder depth fused into its visual
//! tokens, block-causal attention, and 2D multimodal RoPE.
//!
//! Upstream:
//! https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/tree/b00317ed69fccee5f787187d913fcf8a96f37f65

mod config;
mod model;
mod processor;
mod tensorrt;

use crate::backend::TryIntoDevice;
use anyhow::{Context, Result, ensure};
use image::DynamicImage;
use koharu_runtime::Backend;
use koharu_torch::{Device, Kind};
use rayon::prelude::*;

use self::{
    config::HayaiConfig,
    model::Model,
    processor::{ImageProcessor, Tokenizer},
};

crate::model_repository!("JustANormalTinkerer/hayai-ocr-v2.7-supernova" @ "b00317ed69fccee5f787187d913fcf8a96f37f65" {
    CONFIG = "config.json",
    WEIGHTS = "model.safetensors",
    TOKENIZER = "tokenizer.json",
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
    Torch {
        device: Device,
        model: Box<Model>,
        processor: ImageProcessor,
    },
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

        if device.backend == Backend::Cuda
            && device.compute_capability() >= 80
            && crate::initialized(crate::Feature::TensorRt)
        {
            let network =
                tensorrt::Network::load(u32::try_from(device.index)?, &config, &tokenizer)
                    .await
                    .context("failed to load Hayai OCR on TensorRT-RTX")?;
            return Ok(Self {
                network: Network::TensorRt(Box::new(network)),
                tokenizer,
            });
        }

        let kind = if device.backend == Backend::Cuda && device.compute_capability() >= 80 {
            Kind::BFloat16
        } else {
            Kind::Float
        };
        let device: Device = device.try_into_device()?;
        let weights = WEIGHTS
            .resolve()
            .await
            .context("failed to resolve Hayai OCR's weights")?;
        let _guard = koharu_torch::no_grad_guard();
        let processor = ImageProcessor::new(device);
        let mut model = Model::new(&config, &tokenizer, device, kind)?;
        model.load(&weights)?;
        Ok(Self {
            network: Network::Torch {
                device,
                model: Box::new(model),
                processor,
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
            Network::Torch {
                device,
                model,
                processor,
            } => recognize_batches(images, |images| {
                let _guard = koharu_torch::no_grad_guard();
                let inputs = images
                    .iter()
                    .map(|image| processor.preprocess(image))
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
