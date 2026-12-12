mod cuda;
pub use cuda::cuda_memory;

use std::path::{Path, PathBuf};

use crate::{
    Store,
    source::{SHARED_LIBRARIES, Wheel, install_archive},
};
use anyhow::{Context, Result, ensure};
use cuda::Cuda;

const TENSORRT_WHEEL: Wheel = Wheel {
    project: "tensorrt-rtx-cu13-libs",
    version: "1.7.1.116",
    platform: "manylinux_2_28_x86_64",
};

/// Native runtimes requested by the model backends.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Feature {
    Torch,
    OnnxRuntime,
    TensorRt,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Package {
    Cuda(Cuda),
    Backend(Feature),
}

fn packages(features: &[Feature]) -> Vec<Package> {
    let mut packages = Vec::new();
    for &feature in features {
        let dependencies: &[Cuda] = match feature {
            Feature::Torch => &[
                Cuda::Runtime13,
                Cuda::JitLink13,
                Cuda::Rtc13,
                Cuda::Blas13,
                Cuda::Fft12,
                Cuda::Rand10,
                Cuda::Sparse12,
                Cuda::Solver12,
                Cuda::Dnn925,
            ],
            Feature::OnnxRuntime => &[
                Cuda::Runtime13,
                Cuda::Rtc13,
                Cuda::Blas13,
                Cuda::Rand10,
                Cuda::Dnn925,
            ],
            Feature::TensorRt => &[Cuda::Runtime13],
        };
        for package in dependencies
            .iter()
            .copied()
            .map(Package::Cuda)
            .chain([Package::Backend(feature)])
        {
            if !packages.contains(&package) {
                packages.push(package);
            }
        }
    }
    packages
}

struct Backend {
    target: PathBuf,
    url: String,
    root: &'static str,
    libraries: &'static [&'static str],
}

impl Feature {
    fn backend(self) -> Backend {
        match self {
            Feature::Torch => {
                const RELEASE: &str = "v2.13.0.7";
                Backend {
                    target: Store::root().join("torch").join(RELEASE).join("cuda"),
                    url: format!(
                        "https://github.com/koharu-rs/torch/releases/download/{RELEASE}/x86_64-unknown-linux-gnu-cuda.tar.gz"
                    ),
                    root: "",
                    libraries: &[
                        "libc10.so",
                        "libc10_cuda.so",
                        "libcaffe2_nvrtc.so",
                        "libtorch_global_deps.so",
                        "libtorch_cpu.so",
                        "libtorch_cuda.so",
                        "libtorch.so",
                        "libkoharu-torch.so",
                    ],
                }
            }
            Feature::OnnxRuntime => {
                const RELEASE: &str = "1.31.1";
                const PACKAGE: &str = "microsoft.ml.onnxruntime.gpu.linux";
                Backend {
                    target: Store::root()
                        .join("onnxruntime")
                        .join(RELEASE)
                        .join("cuda13"),
                    url: format!(
                        "https://api.nuget.org/v3-flatcontainer/{PACKAGE}/{RELEASE}/{PACKAGE}.{RELEASE}.nupkg"
                    ),
                    root: "runtimes/linux-x64/native",
                    libraries: &[
                        "libonnxruntime.so",
                        "libonnxruntime_providers_shared.so",
                        "libonnxruntime_providers_cuda.so",
                    ],
                }
            }
            Feature::TensorRt => Backend {
                target: Store::root()
                    .join("tensorrt")
                    .join(TENSORRT_WHEEL.directory()),
                url: TENSORRT_WHEEL.url(),
                root: "tensorrt_rtx_libs",
                // The parser opens the core library by soname, so the core loads first.
                libraries: &["libtensorrt_rtx.so.1", "libtensorrt_onnxparser_rtx.so.1"],
            },
        }
    }
}

/// Activates the requested runtimes in order. ONNX Runtime consumers need the
/// installed library path to construct their execution environment.
pub async fn initialize(features: &[Feature]) -> Result<Option<PathBuf>> {
    ensure!(
        !features.contains(&Feature::TensorRt) || crate::gpu().is_some(),
        "TensorRT requires a supported CUDA device"
    );
    let mut onnx_library = None;
    for package in packages(features) {
        let feature = match package {
            Package::Cuda(cuda) => {
                cuda.activate().await?;
                continue;
            }
            Package::Backend(feature) => feature,
        };
        let Backend {
            target,
            url,
            root,
            libraries,
        } = feature.backend();
        let directory = Store::directory(
            target,
            |path| {
                let directory = path.join(root);
                libraries.iter().all(|name| directory.join(name).is_file())
            },
            |stage| async move {
                if feature == Feature::Torch {
                    install_archive(&url, stage, SHARED_LIBRARIES).await
                } else {
                    let patterns = libraries.iter().map(|name| format!("{root}/{name}"));
                    install_archive(&url, stage, patterns).await
                }
            },
        )
        .await?
        .join(root);
        for name in libraries {
            let path = directory.join(name);
            std::mem::forget(load_library(&path)?);
            if feature == Feature::OnnxRuntime {
                // ONNX Runtime opens the adjacent execution providers itself.
                onnx_library = Some(path);
                break;
            }
        }
    }
    Ok(onnx_library)
}

fn load_library(path: impl AsRef<Path>) -> Result<libloading::Library> {
    use libloading::os::unix::{Library, RTLD_LAZY, RTLD_LOCAL};

    let path = path.as_ref().canonicalize()?;
    // The process keeps native runtimes resident while model threads use them.
    let library = unsafe { Library::open(Some(&path), RTLD_LAZY | RTLD_LOCAL) }
        .with_context(|| format!("failed to activate {}", path.display()))?;
    Ok(library.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_the_linux_wheel_url() {
        assert_eq!(
            TENSORRT_WHEEL.url(),
            "https://files.pythonhosted.org/packages/py3/t/tensorrt-rtx-cu13-libs/tensorrt_rtx_cu13_libs-1.7.1.116-py3-none-manylinux_2_28_x86_64.whl"
        );
    }

    #[test]
    fn cuda_dependencies_are_shared_and_ordered() {
        let order = packages(&[Feature::OnnxRuntime, Feature::Torch, Feature::TensorRt]);
        for cuda in [Cuda::Runtime13, Cuda::Rtc13, Cuda::Blas13] {
            assert_eq!(
                order
                    .iter()
                    .filter(|&&package| package == Package::Cuda(cuda))
                    .count(),
                1
            );
        }
        let position = |package| order.iter().position(|&p| p == package).unwrap();
        assert!(position(Package::Cuda(Cuda::Rtc13)) < position(Package::Cuda(Cuda::Blas13)));
        assert!(
            position(Package::Cuda(Cuda::Blas13))
                < position(Package::Backend(Feature::OnnxRuntime))
        );
        assert!(position(Package::Cuda(Cuda::Sparse12)) < position(Package::Cuda(Cuda::Solver12)));
        assert!(
            position(Package::Backend(Feature::OnnxRuntime))
                < position(Package::Backend(Feature::Torch))
        );
    }
}
