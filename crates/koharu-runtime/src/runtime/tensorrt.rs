use std::path::PathBuf;

use anyhow::Result;

use crate::{
    Store,
    runtime::{cuda::Cuda, load_library},
    source::{Wheel, install_archive},
};

const WHEEL: Wheel = Wheel {
    project: "tensorrt-rtx-cu13-libs",
    version: "1.7.1.116",
    platform: "manylinux_2_28_x86_64",
};
const ROOT: &str = "tensorrt_rtx_libs";
// The ONNX parser opens the core library by soname, so the core loads first.
const LIBRARIES: [&str; 2] = ["libtensorrt_rtx.so.1", "libtensorrt_onnxparser_rtx.so.1"];

pub(super) const CUDA: &[Cuda] = &[Cuda::Runtime13];

async fn install() -> Result<PathBuf> {
    let target = Store::root().join("tensorrt").join(WHEEL.directory());
    Store::directory(
        target,
        |path| {
            LIBRARIES
                .iter()
                .all(|name| path.join(ROOT).join(name).is_file())
        },
        move |stage| async move {
            let url = WHEEL.url();
            let patterns = LIBRARIES.map(|name| format!("{ROOT}/{name}"));
            install_archive(&url, stage, patterns).await
        },
    )
    .await
}

pub(super) async fn activate() -> Result<()> {
    let directory = install().await?.join(ROOT);
    for library in LIBRARIES {
        std::mem::forget(load_library(directory.join(library))?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_the_linux_wheel_url() {
        assert_eq!(
            WHEEL.url(),
            "https://files.pythonhosted.org/packages/py3/t/tensorrt-rtx-cu13-libs/tensorrt_rtx_cu13_libs-1.7.1.116-py3-none-manylinux_2_28_x86_64.whl"
        );
    }
}
