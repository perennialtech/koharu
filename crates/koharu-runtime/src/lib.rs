#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("koharu-runtime requires Linux x86_64 with CUDA");

mod hardware;
mod network;
mod runtime;
mod source;
mod store;

pub mod download;

pub use hardware::gpu;
pub use network::http as http_client;
pub use runtime::{Feature, cuda_memory, initialize};
pub use source::HuggingFaceFile;
pub use store::Store;

/// The target of a model invocation. CUDA indices are process-local ordinals.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Device {
    #[default]
    Cpu,
    Cuda {
        index: u32,
        compute_capability: u32,
    },
}

impl Device {
    #[must_use]
    pub fn compute_capability(self) -> u32 {
        match self {
            Self::Cpu => 0,
            Self::Cuda {
                compute_capability, ..
            } => compute_capability,
        }
    }
}
