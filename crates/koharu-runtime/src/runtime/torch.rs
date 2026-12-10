use std::path::PathBuf;

use anyhow::Result;

use crate::{
    Store,
    runtime::{cuda::Cuda, load_library},
    source::{SHARED_LIBRARIES, install_archive},
};

const RELEASE: &str = "v2.13.0.7";
const ASSET: &str = "x86_64-unknown-linux-gnu-cuda.tar.gz";
const LIBRARIES: [&str; 8] = [
    "libc10.so",
    "libc10_cuda.so",
    "libcaffe2_nvrtc.so",
    "libtorch_global_deps.so",
    "libtorch_cpu.so",
    "libtorch_cuda.so",
    "libtorch.so",
    "libkoharu-torch.so",
];

pub(super) const CUDA: &[Cuda] = &[
    Cuda::Runtime13,
    Cuda::JitLink13,
    Cuda::Rtc13,
    Cuda::Blas13,
    Cuda::Fft12,
    Cuda::Rand10,
    Cuda::Sparse12,
    Cuda::Solver12,
    Cuda::Dnn925,
];

async fn install() -> Result<PathBuf> {
    let path = Store::root().join("torch").join(RELEASE).join("cuda");

    Store::directory(
        path,
        |path| LIBRARIES.iter().all(|name| path.join(name).is_file()),
        move |stage| async move {
            let url =
                format!("https://github.com/koharu-rs/torch/releases/download/{RELEASE}/{ASSET}");
            install_archive(&url, stage, SHARED_LIBRARIES).await
        },
    )
    .await
}

pub(super) async fn activate() -> Result<()> {
    let directory = install().await?;
    for library in LIBRARIES {
        std::mem::forget(load_library(directory.join(library))?);
    }
    Ok(())
}
