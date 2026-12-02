//! Inference-only port of LaMa-Halo (`HaloDetectorUNet` + Big-LaMa FFC generator).
//!
//! Backbone:
//! https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/saicinpainting/training/modules/ffc.py#L49-L369
//! Pre-masking halo detector and deterministic monochrome lock:
//! `koharu-lab/projects/manga-inpaint/src/koharu_manga_inpaint/lama_halo_torch.py`

use std::path::Path;

use anyhow::{Result, anyhow, ensure};
use koharu_torch::{
    Device, Kind, Tensor,
    nn::{self, Module, ModuleT},
};

use super::config::FFCResNetGeneratorConfig;

const HALO_RING_RADIUS: i64 = 6;
const HALO_THR_PRE: f64 = 0.60;
const HALO_THR_COMP: f64 = 0.65;

#[derive(Debug)]
pub struct Model {
    /// Kept strictly in FP32 so hard `HALO_THR_PRE`/`HALO_THR_COMP` thresholding matches ONNX/PyTorch.
    halo_vs: nn::VarStore,
    backbone_vs: nn::VarStore,
    halo_net: HaloDetectorUNet,
    generator: FFCResNetGenerator,
    diamond6: Tensor,
}

impl Model {
    pub fn new(config: &FFCResNetGeneratorConfig, device: Device) -> Self {
        let mut halo_vs = nn::VarStore::new(device);
        let mut backbone_vs = nn::VarStore::new(device);
        crate::backend::set_precision(&mut backbone_vs);
        let halo_net = HaloDetectorUNet::new(&(halo_vs.root() / "halo_net"));
        let generator = FFCResNetGenerator::new(&(backbone_vs.root() / "backbone"), config);
        halo_vs.freeze();
        backbone_vs.freeze();
        let diamond6 = diamond_kernel(HALO_RING_RADIUS, device);
        Self {
            halo_vs,
            backbone_vs,
            halo_net,
            generator,
            diamond6,
        }
    }

    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let mut parameters = self.halo_vs.variables();
        parameters.extend(self.backbone_vs.variables());
        for (name, source) in Tensor::read_safetensors(path)? {
            let mut target = parameters
                .remove(&name)
                .ok_or_else(|| anyhow!("unexpected LaMa-Halo weight {name}"))?;
            ensure!(
                source.size() == target.size(),
                "LaMa-Halo weight {name} has shape {:?}, expected {:?}",
                source.size(),
                target.size()
            );
            target.f_copy_(&source)?;
        }
        ensure!(
            parameters.is_empty(),
            "missing LaMa-Halo weights: {:?}",
            parameters.keys().collect::<Vec<_>>()
        );
        Ok(())
    }

    pub fn forward(&self, image: &Tensor, mask: &Tensor, signed_dist: &Tensor) -> Tensor {
        let image_fp32 = image.to_kind(Kind::Float);
        let mask_fp32 = mask.to_kind(Kind::Float);
        let sdist_fp32 = signed_dist.to_kind(Kind::Float);

        let img_m11 = &image_fp32 * 2.0 - 1.0;
        let masked_m11 = &img_m11 * (mask_fp32.ones_like() - &mask_fp32);
        let x5 = Tensor::cat(
            &[
                masked_m11,
                mask_fp32.shallow_clone(),
                sdist_fp32.shallow_clone(),
            ],
            1,
        );

        let alpha_logit = self.halo_net.forward(&x5);
        let ring6 = mask_fp32
            .conv2d(
                &self.diamond6,
                None::<&Tensor>,
                [1, 1],
                [HALO_RING_RADIUS, HALO_RING_RADIUS],
                [1, 1],
                1,
            )
            .gt(0.5)
            .logical_and(&mask_fp32.lt(0.5))
            .to_kind(Kind::Float);
        let aext = alpha_logit.sigmoid() * &ring6;
        let aext_pre = aext.max_pool2d([3, 3], [1, 1], [1, 1], [1, 1], false) * &ring6;
        let mask_pre = &mask_fp32 + aext_pre.ge(HALO_THR_PRE).to_kind(Kind::Float);
        let alpha_eff = &mask_fp32 + aext.ge(HALO_THR_COMP).to_kind(Kind::Float);

        let masked_01 = &image_fp32 * (mask_pre.ones_like() - &mask_pre);
        let x4_01 = Tensor::cat(&[masked_01, mask_pre], 1).to_kind(self.backbone_vs.kind());
        let mut rgb_01 = self
            .generator
            .forward(&x4_01)
            .to_kind(Kind::Float)
            .clamp(0.0, 1.0);

        // Lock monochrome manga pages to pure luma inside painted pixels while
        // keeping pixels outside `alpha_eff` bit-exact with `image`.
        let unmasked = mask_fp32.ones_like() - &mask_fp32;
        let max_ch = image_fp32.amax([1], true);
        let min_ch = image_fp32.amin([1], true);
        let spread = max_ch - min_ch;
        let chroma_count = (spread.gt(14.0 / 255.0).to_kind(Kind::Float) * &unmasked)
            .sum_dim_intlist([1, 2, 3].as_slice(), true, Kind::Float);
        let unmasked_count = unmasked
            .sum_dim_intlist([1, 2, 3].as_slice(), true, Kind::Float)
            .clamp_min(1.0);
        let is_mono = (chroma_count / unmasked_count)
            .le(0.01)
            .to_kind(Kind::Float);
        let luma = rgb_01.narrow(1, 0, 1) * 0.299
            + rgb_01.narrow(1, 1, 1) * 0.587
            + rgb_01.narrow(1, 2, 1) * 0.114;
        rgb_01 = &is_mono * luma.expand_as(&rgb_01) + (is_mono.ones_like() - &is_mono) * rgb_01;

        &alpha_eff * rgb_01 + (alpha_eff.ones_like() - &alpha_eff) * image_fp32
    }
}

fn diamond_kernel(radius: i64, device: Device) -> Tensor {
    let side = (2 * radius + 1) as usize;
    let mut values = vec![0f32; side * side];
    for y in 0..side {
        for x in 0..side {
            let dy = (y as i64 - radius).abs();
            let dx = (x as i64 - radius).abs();
            if dx + dy <= radius {
                values[y * side + x] = 1.0;
            }
        }
    }
    Tensor::from_slice(&values)
        .view([1, 1, side as i64, side as i64])
        .to_device(device)
}

#[derive(Debug)]
struct GnConv {
    conv: nn::Conv2D,
    gn: nn::GroupNorm,
}

impl GnConv {
    fn new(path: &nn::Path<'_>, in_ch: i64, out_ch: i64, stride: i64) -> Self {
        let conv = nn::conv2d(
            &(path / 0),
            in_ch,
            out_ch,
            3,
            nn::ConvConfig {
                stride,
                padding: 1,
                bias: false,
                ..Default::default()
            },
        );
        let gn = nn::group_norm(&(path / 1), 8, out_ch, Default::default());
        Self { conv, gn }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.gn.forward(&self.conv.forward(x)).silu()
    }
}

#[derive(Debug)]
struct HaloDetectorUNet {
    e0_0: GnConv,
    e0_1: GnConv,
    e1_0: GnConv,
    e1_1: GnConv,
    e2_0: GnConv,
    e2_1: GnConv,
    bot_0: GnConv,
    bot_1: GnConv,
    d2: GnConv,
    d1: GnConv,
    d0: GnConv,
    out: nn::Conv2D,
}

impl HaloDetectorUNet {
    fn new(path: &nn::Path<'_>) -> Self {
        Self {
            e0_0: GnConv::new(&(path / "e0" / 0), 5, 24, 1),
            e0_1: GnConv::new(&(path / "e0" / 1), 24, 24, 1),
            e1_0: GnConv::new(&(path / "e1" / 0), 24, 48, 2),
            e1_1: GnConv::new(&(path / "e1" / 1), 48, 48, 1),
            e2_0: GnConv::new(&(path / "e2" / 0), 48, 64, 2),
            e2_1: GnConv::new(&(path / "e2" / 1), 64, 64, 1),
            bot_0: GnConv::new(&(path / "bot" / 0), 64, 96, 2),
            bot_1: GnConv::new(&(path / "bot" / 1), 96, 96, 1),
            d2: GnConv::new(&(path / "d2"), 96 + 64, 64, 1),
            d1: GnConv::new(&(path / "d1"), 64 + 48, 48, 1),
            d0: GnConv::new(&(path / "d0"), 48 + 24, 24, 1),
            out: nn::conv2d(
                &(path / "out"),
                24,
                1,
                3,
                nn::ConvConfig {
                    padding: 1,
                    bias: true,
                    ..Default::default()
                },
            ),
        }
    }

    fn forward(&self, x5: &Tensor) -> Tensor {
        let s0 = self.e0_1.forward(&self.e0_0.forward(x5));
        let s1 = self.e1_1.forward(&self.e1_0.forward(&s0));
        let s2 = self.e2_1.forward(&self.e2_0.forward(&s1));
        let h = self.bot_1.forward(&self.bot_0.forward(&s2));
        let h = self.d2.forward(&Tensor::cat(
            &[
                h.upsample_nearest2d([s2.size()[2], s2.size()[3]], None, None),
                s2,
            ],
            1,
        ));
        let h = self.d1.forward(&Tensor::cat(
            &[
                h.upsample_nearest2d([s1.size()[2], s1.size()[3]], None, None),
                s1,
            ],
            1,
        ));
        let h = self.d0.forward(&Tensor::cat(
            &[
                h.upsample_nearest2d([s0.size()[2], s0.size()[3]], None, None),
                s0,
            ],
            1,
        ));
        self.out.forward(&h).to_kind(Kind::Float)
    }
}

#[derive(Debug)]
struct FFCResNetGenerator {
    initial: FFC_BN_ACT,
    downsample: Vec<FFC_BN_ACT>,
    blocks: Vec<FFCResnetBlock>,
    concat_tuple: ConcatTupleLayer,
    upsample: nn::SequentialT,
    final_conv: nn::Conv2D,
}

impl FFCResNetGenerator {
    fn new(path: &nn::Path<'_>, config: &FFCResNetGeneratorConfig) -> Self {
        let initial = FFC_BN_ACT::new(
            &(path / "model" / 1),
            config.input_nc,
            config.ngf,
            7,
            1,
            0,
            config.init_conv_kwargs.ratio_gin,
            config.init_conv_kwargs.ratio_gout,
        );

        let downsample = (0..config.n_downsampling)
            .map(|idx| {
                let multiplier = 1_i64 << idx;
                let ratio_gout = if idx + 1 == config.n_downsampling {
                    config.resnet_conv_kwargs.ratio_gin
                } else {
                    config.downsample_conv_kwargs.ratio_gout
                };
                FFC_BN_ACT::new(
                    &(path / "model" / (idx + 2)),
                    config.max_features.min(config.ngf * multiplier),
                    config.max_features.min(config.ngf * multiplier * 2),
                    3,
                    2,
                    1,
                    config.downsample_conv_kwargs.ratio_gin,
                    ratio_gout,
                )
            })
            .collect();
        let bottleneck_channels = config
            .max_features
            .min(config.ngf * (1_i64 << config.n_downsampling));
        let blocks = (0..config.n_blocks)
            .map(|idx| {
                FFCResnetBlock::new(
                    &(path / "model" / (2 + config.n_downsampling + idx)),
                    bottleneck_channels,
                    config.resnet_conv_kwargs.ratio_gin,
                    config.resnet_conv_kwargs.ratio_gout,
                )
            })
            .collect();

        let first_upsample_index = 3 + config.n_downsampling + config.n_blocks;
        let mut upsample = nn::seq_t();
        for idx in 0..config.n_downsampling {
            let multiplier = 1_i64 << (config.n_downsampling - idx);
            let in_channels = config.max_features.min(config.ngf * multiplier);
            let out_channels = config.max_features.min(config.ngf * multiplier / 2);
            let module_index = first_upsample_index + idx * 3;
            upsample = upsample
                .add(nn::conv_transpose2d(
                    &(path / "model" / module_index),
                    in_channels,
                    out_channels,
                    3,
                    nn::ConvTransposeConfig {
                        stride: 2,
                        padding: 1,
                        output_padding: 1,
                        bias: true,
                        ..Default::default()
                    },
                ))
                .add(nn::batch_norm2d(
                    &(path / "model" / (module_index + 1)),
                    out_channels,
                    Default::default(),
                ))
                .add_fn(|input| input.relu());
        }
        let final_conv_index = first_upsample_index + config.n_downsampling * 3 + 1;
        let final_conv = nn::conv2d(
            &(path / "model" / final_conv_index),
            config.ngf,
            config.output_nc,
            7,
            nn::ConvConfig {
                bias: true,
                ..Default::default()
            },
        );

        Self {
            initial,
            downsample,
            blocks,
            concat_tuple: ConcatTupleLayer,
            upsample,
            final_conv,
        }
    }

    fn forward(&self, input: &Tensor) -> Tensor {
        let input = input.reflection_pad2d([3, 3, 3, 3]);
        let mut pair = self.initial.forward((input, None));
        for layer in &self.downsample {
            pair = layer.forward(pair);
        }
        for block in &self.blocks {
            pair = block.forward(pair);
        }

        let x = self.concat_tuple.forward(pair);
        let x = self.upsample.forward_t(&x, false);
        self.final_conv
            .forward(&x.reflection_pad2d([3, 3, 3, 3]))
            .sigmoid()
    }
}

#[derive(Debug)]
struct FFCResnetBlock {
    conv1: FFC_BN_ACT,
    conv2: FFC_BN_ACT,
}

impl FFCResnetBlock {
    fn new(path: &nn::Path<'_>, channels: i64, ratio_gin: f64, ratio_gout: f64) -> Self {
        Self {
            conv1: FFC_BN_ACT::new(
                &(path / "conv1"),
                channels,
                channels,
                3,
                1,
                1,
                ratio_gin,
                ratio_gout,
            ),
            conv2: FFC_BN_ACT::new(
                &(path / "conv2"),
                channels,
                channels,
                3,
                1,
                1,
                ratio_gin,
                ratio_gout,
            ),
        }
    }

    fn forward(&self, input: (Tensor, Option<Tensor>)) -> (Tensor, Option<Tensor>) {
        let id_l = input.0.shallow_clone();
        let id_g = input.1.as_ref().map(Tensor::shallow_clone);
        let output = self.conv2.forward(self.conv1.forward(input));
        (
            output.0 + id_l,
            match (output.1, id_g) {
                (Some(output), Some(id)) => Some(output + id),
                (Some(output), None) => Some(output),
                (None, Some(id)) => Some(id),
                (None, None) => None,
            },
        )
    }
}

#[allow(non_camel_case_types)]
#[derive(Debug)]
struct FFC_BN_ACT {
    ffc: FFC,
    bn_l: Option<nn::BatchNorm>,
    bn_g: Option<nn::BatchNorm>,
    act_l: bool,
    act_g: bool,
}

impl FFC_BN_ACT {
    #[allow(clippy::too_many_arguments)]
    fn new(
        path: &nn::Path<'_>,
        in_channels: i64,
        out_channels: i64,
        kernel: i64,
        stride: i64,
        padding: i64,
        ratio_gin: f64,
        ratio_gout: f64,
    ) -> Self {
        let global_channels = (out_channels as f64 * ratio_gout) as i64;
        let local_channels = out_channels - global_channels;
        let ffc = FFC::new(
            &(path / "ffc"),
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            ratio_gin,
            ratio_gout,
        );
        let bn_l = (ratio_gout != 1.0)
            .then(|| nn::batch_norm2d(&(path / "bn_l"), local_channels, Default::default()));
        let bn_g = (ratio_gout != 0.0)
            .then(|| nn::batch_norm2d(&(path / "bn_g"), global_channels, Default::default()));
        Self {
            ffc,
            bn_l,
            bn_g,
            act_l: ratio_gout != 1.0,
            act_g: ratio_gout != 0.0,
        }
    }

    fn forward(&self, input: (Tensor, Option<Tensor>)) -> (Tensor, Option<Tensor>) {
        let output = self.ffc.forward(input);
        let local = self
            .bn_l
            .as_ref()
            .map(|bn| bn.forward_t(&output.0, false))
            .unwrap_or(output.0);
        let local = if self.act_l { local.relu() } else { local };

        let global = match (output.1, self.bn_g.as_ref()) {
            (Some(global), Some(bn)) => {
                let global = bn.forward_t(&global, false);
                Some(if self.act_g { global.relu() } else { global })
            }
            (Some(global), None) => Some(global),
            (None, _) => None,
        };

        (local, global)
    }
}

#[allow(clippy::upper_case_acronyms)]
#[derive(Debug)]
struct FFC {
    convl2l: Option<nn::Conv2D>,
    convl2g: Option<nn::Conv2D>,
    convg2l: Option<nn::Conv2D>,
    convg2g: Option<SpectralTransform>,
}

impl FFC {
    #[allow(clippy::too_many_arguments)]
    fn new(
        path: &nn::Path<'_>,
        in_channels: i64,
        out_channels: i64,
        kernel: i64,
        stride: i64,
        padding: i64,
        ratio_gin: f64,
        ratio_gout: f64,
    ) -> Self {
        let in_cg = (in_channels as f64 * ratio_gin) as i64;
        let in_cl = in_channels - in_cg;
        let out_cg = (out_channels as f64 * ratio_gout) as i64;
        let out_cl = out_channels - out_cg;
        let convolution_config = nn::ConvConfig {
            stride,
            padding,
            bias: false,
            padding_mode: nn::PaddingMode::Reflect,
            ..Default::default()
        };

        let convl2l = (in_cl != 0 && out_cl != 0).then(|| {
            nn::conv2d(
                &(path / "convl2l"),
                in_cl,
                out_cl,
                kernel,
                convolution_config,
            )
        });
        let convl2g = (in_cl != 0 && out_cg != 0).then(|| {
            nn::conv2d(
                &(path / "convl2g"),
                in_cl,
                out_cg,
                kernel,
                convolution_config,
            )
        });
        let convg2l = (in_cg != 0 && out_cl != 0).then(|| {
            nn::conv2d(
                &(path / "convg2l"),
                in_cg,
                out_cl,
                kernel,
                convolution_config,
            )
        });
        let convg2g = (in_cg != 0 && out_cg != 0)
            .then(|| SpectralTransform::new(&(path / "convg2g"), in_cg, out_cg, stride));

        Self {
            convl2l,
            convl2g,
            convg2l,
            convg2g,
        }
    }

    fn forward(&self, input: (Tensor, Option<Tensor>)) -> (Tensor, Option<Tensor>) {
        let local_from_local = self.convl2l.as_ref().map(|conv| conv.forward(&input.0));
        let local_from_global = match (self.convg2l.as_ref(), input.1.as_ref()) {
            (Some(conv), Some(global)) => Some(conv.forward(global)),
            _ => None,
        };
        let global_from_local = self.convl2g.as_ref().map(|conv| conv.forward(&input.0));
        let global_from_global = match (self.convg2g.as_ref(), input.1.as_ref()) {
            (Some(conv), Some(global)) => Some(conv.forward(global)),
            _ => None,
        };

        let local = match (local_from_local, local_from_global) {
            (Some(left), Some(right)) => left + right,
            (Some(output), None) | (None, Some(output)) => output,
            (None, None) => panic!("FFC local output is empty"),
        };
        let global = match (global_from_local, global_from_global) {
            (Some(left), Some(right)) => Some(left + right),
            (Some(output), None) | (None, Some(output)) => Some(output),
            (None, None) => None,
        };
        (local, global)
    }
}

#[derive(Debug)]
struct SpectralTransform {
    stride: i64,
    conv1: nn::Conv2D,
    bn1: nn::BatchNorm,
    fu: FourierUnit,
    conv2: nn::Conv2D,
}

impl SpectralTransform {
    fn new(path: &nn::Path<'_>, in_channels: i64, out_channels: i64, stride: i64) -> Self {
        let hidden_channels = out_channels / 2;
        Self {
            stride,
            conv1: nn::conv2d(
                &(path / "conv1" / 0),
                in_channels,
                hidden_channels,
                1,
                nn::ConvConfig {
                    bias: false,
                    ..Default::default()
                },
            ),
            bn1: nn::batch_norm2d(&(path / "conv1" / 1), hidden_channels, Default::default()),
            fu: FourierUnit::new(&(path / "fu"), hidden_channels, hidden_channels),
            conv2: nn::conv2d(
                &(path / "conv2"),
                hidden_channels,
                out_channels,
                1,
                nn::ConvConfig {
                    bias: false,
                    ..Default::default()
                },
            ),
        }
    }

    fn forward(&self, input: &Tensor) -> Tensor {
        let input = if self.stride == 2 {
            input.avg_pool2d([2, 2], [2, 2], [0, 0], false, true, None)
        } else {
            input.shallow_clone()
        };
        let x = self
            .bn1
            .forward_t(&self.conv1.forward(&input), false)
            .relu();
        let output = self.fu.forward(&x);
        self.conv2.forward(&(x + output))
    }
}

#[derive(Debug)]
struct FourierUnit {
    conv_layer: nn::Conv2D,
    bn: nn::BatchNorm,
}

impl FourierUnit {
    fn new(path: &nn::Path<'_>, in_channels: i64, out_channels: i64) -> Self {
        Self {
            conv_layer: nn::conv2d(
                &(path / "conv_layer"),
                in_channels * 2,
                out_channels * 2,
                1,
                nn::ConvConfig {
                    bias: false,
                    ..Default::default()
                },
            ),
            bn: nn::batch_norm2d(&(path / "bn"), out_channels * 2, Default::default()),
        }
    }

    fn forward(&self, input: &Tensor) -> Tensor {
        let size = input.size();
        let batch = size[0];
        let height = size[2];
        let width = size[3];
        let model_kind = input.kind();

        // The FFC unit treats real and imaginary FFT components as channels for
        // a learned 1x1 convolution, then reconstructs the complex spectrum.
        // https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/saicinpainting/training/modules/ffc.py#L76-L114
        let fft_dims = [-2, -1];
        // torch.fft does not support BF16. Keep only the FFT boundary in FP32;
        // the learned convolution and batch normalization remain in the model dtype.
        let ffted = input
            .to_kind(Kind::Float)
            .fft_rfftn(None::<&[i64]>, &fft_dims[..], "ortho");
        let ffted = Tensor::stack(&[ffted.real(), ffted.imag()], -1)
            .permute([0, 1, 4, 2, 3])
            .contiguous()
            .to_kind(model_kind);
        let ffted_size = ffted.size();
        let ffted = ffted.view([batch, -1, ffted_size[3], ffted_size[4]]);

        let ffted = self
            .bn
            .forward_t(&self.conv_layer.forward(&ffted), false)
            .relu();
        let ffted_size = ffted.size();
        let ffted = ffted
            .view([batch, -1, 2, ffted_size[2], ffted_size[3]])
            .permute([0, 1, 3, 4, 2])
            .contiguous();
        let ffted = ffted.to_kind(Kind::Float);
        let ffted = Tensor::complex(&ffted.select(-1, 0), &ffted.select(-1, 1));
        let output_size = [height, width];
        ffted
            .fft_irfftn(&output_size[..], &fft_dims[..], "ortho")
            .to_kind(model_kind)
    }
}

#[derive(Debug)]
struct ConcatTupleLayer;

impl ConcatTupleLayer {
    fn forward(&self, input: (Tensor, Option<Tensor>)) -> Tensor {
        match input.1 {
            Some(global) => Tensor::cat(&[input.0, global], 1),
            None => input.0,
        }
    }
}
