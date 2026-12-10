mod cuda;
pub use cuda::cuda_memory;
mod onnx;
mod tensorrt;
mod torch;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use cuda::Cuda;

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
        let dependencies = match feature {
            Feature::Torch => torch::CUDA,
            Feature::OnnxRuntime => onnx::CUDA,
            Feature::TensorRt => tensorrt::CUDA,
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

/// Activates the requested runtimes in order. ONNX Runtime consumers need the
/// installed library path to construct their execution environment.
pub async fn initialize(features: &[Feature]) -> Result<Option<PathBuf>> {
    ensure!(
        !features.contains(&Feature::TensorRt) || crate::gpu().is_some(),
        "TensorRT requires a supported CUDA device"
    );
    let mut onnx_library = None;
    for package in packages(features) {
        match package {
            Package::Cuda(cuda) => cuda.activate().await?,
            Package::Backend(Feature::Torch) => torch::activate().await?,
            Package::Backend(Feature::TensorRt) => tensorrt::activate().await?,
            Package::Backend(Feature::OnnxRuntime) => onnx_library = Some(onnx::activate().await?),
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
