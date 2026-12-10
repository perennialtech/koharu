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
