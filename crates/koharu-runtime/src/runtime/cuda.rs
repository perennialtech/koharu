use std::{
    ffi::c_int,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use anyhow::{Context, Result, ensure};
use walkdir::WalkDir;

use crate::{
    Store,
    runtime::load_library,
    source::{SHARED_LIBRARIES, Wheel, install_archive},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Cuda {
    Runtime13,
    Blas13,
    Fft12,
    Rand10,
    Dnn925,
    Rtc13,
    JitLink13,
    Sparse12,
    Solver12,
}

impl Cuda {
    fn package(self) -> (Wheel, &'static [&'static str]) {
        const LINUX_217: &str = "manylinux2014_x86_64.manylinux_2_17_x86_64";
        const LINUX_212: &str = "manylinux2010_x86_64.manylinux_2_12_x86_64";
        const LINUX_227: &str = "manylinux_2_27_x86_64";
        let (project, version, platform, libraries): (_, _, _, &[&str]) = match self {
            Self::Runtime13 => (
                "nvidia-cuda-runtime",
                "13.3.29",
                LINUX_217,
                &["libcudart.so.13"],
            ),
            Self::Blas13 => (
                "nvidia-cublas",
                "13.6.0.2",
                LINUX_227,
                &["libcublasLt.so.13", "libcublas.so.13"],
            ),
            Self::Fft12 => ("nvidia-cufft", "12.3.0.29", LINUX_217, &["libcufft.so.12"]),
            Self::Rand10 => (
                "nvidia-curand",
                "10.4.3.29",
                LINUX_227,
                &["libcurand.so.10"],
            ),
            Self::Dnn925 => (
                "nvidia-cudnn-cu13",
                "9.25.1.1",
                LINUX_227,
                &[
                    "libcudnn.so.9",
                    "libcudnn_adv.so.9",
                    "libcudnn_cnn.so.9",
                    "libcudnn_engines_precompiled.so.9",
                    "libcudnn_engines_runtime_compiled.so.9",
                    "libcudnn_engines_tensor_ir.so.9",
                    "libcudnn_ext.so.9",
                    "libcudnn_graph.so.9",
                    "libcudnn_heuristic.so.9",
                    "libcudnn_ops.so.9",
                ],
            ),
            Self::Rtc13 => (
                "nvidia-cuda-nvrtc",
                "13.3.33",
                LINUX_212,
                &["libnvrtc-builtins.so.13.3", "libnvrtc.so.13"],
            ),
            Self::JitLink13 => (
                "nvidia-nvjitlink",
                "13.3.33",
                LINUX_212,
                &["libnvJitLink.so.13"],
            ),
            Self::Sparse12 => (
                "nvidia-cusparse",
                "12.8.2.51",
                LINUX_217,
                &["libcusparse.so.12"],
            ),
            Self::Solver12 => (
                "nvidia-cusolver",
                "12.2.6.9",
                LINUX_227,
                &["libcusolver.so.12", "libcusolverMg.so.12"],
            ),
        };
        (
            Wheel {
                project,
                version,
                platform,
            },
            libraries,
        )
    }

    fn library_paths(self, root: &Path) -> Result<Vec<PathBuf>> {
        let (_, names) = self.package();
        let mut paths = vec![None; names.len()];
        for entry in WalkDir::new(root) {
            let entry = entry?;
            if !entry.file_type().is_file() {
                continue;
            }
            if let Some(index) = names
                .iter()
                .position(|name| entry.file_name() == std::ffi::OsStr::new(name))
            {
                paths[index] = Some(entry.into_path());
            }
        }
        names
            .iter()
            .zip(paths)
            .map(|(name, path)| path.with_context(|| format!("missing CUDA library {name}")))
            .collect()
    }

    async fn install(self) -> Result<PathBuf> {
        let (wheel, _) = self.package();
        let target = Store::root().join("cuda").join(wheel.directory());
        Store::directory(
            target,
            move |path| self.library_paths(path).is_ok(),
            move |stage| async move {
                let url = wheel.url();
                install_archive(&url, stage, SHARED_LIBRARIES).await
            },
        )
        .await
    }

    pub(super) async fn activate(self) -> Result<()> {
        let directory = self.install().await?;
        for library in self.library_paths(&directory)? {
            let library = load_library(library)?;
            if self == Self::Runtime13 {
                let _ = CUDART.set(library);
            } else {
                std::mem::forget(library);
            }
        }
        Ok(())
    }
}

static CUDART: OnceLock<libloading::Library> = OnceLock::new();

/// Samples free and total bytes on a CUDA device after runtime activation.
pub fn cuda_memory(device: u32) -> Result<(usize, usize)> {
    let runtime = CUDART.get().context("CUDA runtime is not active")?;
    let device = c_int::try_from(device)?;
    let (mut free, mut total) = (0, 0);
    // The handle owns these CUDA runtime API symbols for the process lifetime.
    // Device selection and the query must execute on the same thread.
    unsafe {
        let select = runtime.get::<unsafe extern "C" fn(c_int) -> c_int>(b"cudaSetDevice\0")?;
        let query = runtime
            .get::<unsafe extern "C" fn(*mut usize, *mut usize) -> c_int>(b"cudaMemGetInfo\0")?;
        let status = select(device);
        ensure!(status == 0, "cudaSetDevice failed with status {status}");
        let status = query(&mut free, &mut total);
        ensure!(status == 0, "cudaMemGetInfo failed with status {status}");
    }
    Ok((free, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_the_linux_wheel_url() {
        assert_eq!(
            Cuda::Rtc13.package().0.url(),
            "https://files.pythonhosted.org/packages/py3/n/nvidia-cuda-nvrtc/nvidia_cuda_nvrtc-13.3.33-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"
        );
    }
}
