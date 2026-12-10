mod cuda;

use std::{cmp::Reverse, sync::OnceLock};

use crate::Device;

/// Selects a supported GPU without loading any managed runtime.
pub fn gpu() -> Option<&'static Device> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            cuda::probe().into_iter().min_by_key(|device| {
                (
                    device.is_integrated(),
                    Reverse(device.memory_total),
                    Reverse(device.compute_capability),
                    device.index,
                )
            })
        })
        .as_ref()
}
