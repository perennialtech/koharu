//! LaMa inference with IOPaint-compatible orchestration.

mod config;
mod model;
mod processor;
mod tensorrt;

use anyhow::{Context, Result};
use image::{DynamicImage, GrayImage, RgbImage};

use crate::backend::torch_device;

pub use self::config::{HDStrategy, InpaintRequest};
use self::{config::FFCResNetGeneratorConfig, model::Model};

crate::model_repository!("perennialtech/lama-halo" @ "1f49b078a2619229ce7f1d398c24689e58e778be" {
    WEIGHTS = "model.safetensors"
});

#[derive(Debug)]
pub struct LaMa {
    network: Network,
}

#[derive(Debug)]
enum Network {
    Torch {
        model: Box<Model>,
        device: koharu_torch::Device,
    },
    TensorRt(Box<tensorrt::Network>),
}

impl LaMa {
    pub async fn load(device: crate::Device) -> Result<Self> {
        if let Some(index) = crate::backend::tensorrt_device(device, 80) {
            let network = tensorrt::Network::load(index)
                .await
                .context("failed to load LaMa-Halo on TensorRT-RTX")?;
            return Ok(Self {
                network: Network::TensorRt(Box::new(network)),
            });
        }
        let (device, kind) = torch_device(device);
        let weights_path = WEIGHTS
            .resolve()
            .await
            .context("failed to resolve LaMa-Halo weights")?;
        let _guard = koharu_torch::no_grad_guard();
        let mut model = Model::new(&FFCResNetGeneratorConfig::default(), device, kind);
        model
            .load(&weights_path)
            .context("failed to load LaMa-Halo safetensors")?;
        Ok(Self {
            network: Network::Torch {
                model: Box::new(model),
                device,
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
            Network::Torch { model, device } => koharu_torch::no_grad(|| {
                processor::inpaint(image, mask, config, |image, mask| {
                    processor::pad_forward(model, *device, image, mask)
                })
            }),
            Network::TensorRt(network) => processor::inpaint(image, mask, config, |image, mask| {
                network.forward(image, mask)
            }),
        }
    }
}
