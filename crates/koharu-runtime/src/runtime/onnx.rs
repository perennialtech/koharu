use std::path::PathBuf;

use anyhow::Result;

use crate::{
    Store,
    runtime::{cuda::Cuda, load_library},
    source::install_archive,
};

const RELEASE: &str = "1.31.1";
const PACKAGE: &str = "microsoft.ml.onnxruntime.gpu.linux";
const ROOT: &str = "runtimes/linux-x64/native";
const LIBRARY: &str = "libonnxruntime.so";
// ONNX Runtime loads its execution providers from the directory that holds
// the core library, so they are extracted beside it but never loaded here.
const LIBRARIES: [&str; 3] = [
    LIBRARY,
    "libonnxruntime_providers_shared.so",
    "libonnxruntime_providers_cuda.so",
];

pub(super) const CUDA: &[Cuda] = &[
    Cuda::Runtime13,
    Cuda::Rtc13,
    Cuda::Blas13,
    Cuda::Rand10,
    Cuda::Dnn925,
];

async fn install() -> Result<PathBuf> {
    let target = Store::root()
        .join("onnxruntime")
        .join(RELEASE)
        .join("cuda13");
    Store::directory(
            target,
            |path| LIBRARIES.iter().all(|name| path.join(ROOT).join(name).is_file()),
            move |stage| async move {
                let url = format!(
                    "https://api.nuget.org/v3-flatcontainer/{PACKAGE}/{RELEASE}/{PACKAGE}.{RELEASE}.nupkg"
                );
                let patterns = LIBRARIES.map(|name| format!("{ROOT}/{name}"));
                install_archive(&url, stage, patterns).await
            },
        )
        .await
}

pub(super) async fn activate() -> Result<PathBuf> {
    let library = install().await?.join(ROOT).join(LIBRARY);
    std::mem::forget(load_library(&library)?);
    Ok(library)
}
