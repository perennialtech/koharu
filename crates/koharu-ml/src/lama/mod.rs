//! LaMa inference with IOPaint-compatible orchestration.

mod config;
mod model;
mod processor;
mod tensorrt;

use anyhow::{Context, Result};
use image::{DynamicImage, GrayImage, RgbImage};
use koharu_runtime::Backend;
use koharu_torch::Device;

use crate::backend::TryIntoDevice;

pub use self::config::{HDStrategy, InpaintRequest};
use self::{config::FFCResNetGeneratorConfig, model::Model, processor::InpaintModel};

crate::model_repository!("8q0sb/koharu-lab" @ "4d2d827c179118892f12b90e221f7e6e4d0f3619" {
    WEIGHTS = "manga-inpaint/runs/v12_tpu_v11bb_s4khalo/best_val_ema.safetensors"
});

#[derive(Debug)]
pub struct LaMa {
    network: Network,
}

#[derive(Debug)]
enum Network {
    Torch {
        model: Box<Model>,
        processor: InpaintModel,
    },
    TensorRt(Box<tensorrt::Network>),
}

impl LaMa {
    pub async fn load(device: crate::Device) -> Result<Self> {
        if device.backend == Backend::Cuda
            && device.compute_capability() >= 80
            && crate::initialized(crate::Feature::TensorRt)
        {
            let network = tensorrt::Network::load(u32::try_from(device.index)?)
                .await
                .context("failed to load LaMa-Halo on TensorRT-RTX")?;
            return Ok(Self {
                network: Network::TensorRt(Box::new(network)),
            });
        }
        let device: Device = device.try_into_device()?;
        let weights_path = WEIGHTS
            .resolve()
            .await
            .context("failed to resolve LaMa-Halo weights")?;
        let mut model = Model::new(&FFCResNetGeneratorConfig::default(), device);
        model
            .load(&weights_path)
            .context("failed to load LaMa-Halo safetensors")?;
        Ok(Self {
            network: Network::Torch {
                model: Box::new(model),
                processor: InpaintModel::new(device),
            },
        })
    }

    /// The (width, height) the network runs a `width` x `height` crop at,
    /// when it runs at fixed shapes. A caller with more image around the crop
    /// can grow the crop to it; otherwise the crop is mirrored out to it.
    pub fn crop_size(&self, width: u32, height: u32) -> Option<(u32, u32)> {
        match &self.network {
            Network::Torch { .. } => None,
            Network::TensorRt(_) => tensorrt::crop_size(width, height),
        }
    }

    pub fn inference(
        &self,
        image: &DynamicImage,
        mask: &GrayImage,
        config: &InpaintRequest,
    ) -> Result<RgbImage> {
        match &self.network {
            Network::Torch { model, processor } => koharu_torch::no_grad(|| {
                processor::inpaint(image, mask, config, |image, mask| {
                    processor.pad_forward(model, image, mask)
                })
            }),
            Network::TensorRt(network) => processor::inpaint(image, mask, config, |image, mask| {
                network.forward(image, mask)
            }),
        }
    }
}
