use anyhow::{Context, ensure};
use tokio::sync::OnceCell;

mod backend;

pub mod comic_text_bubble_detector;
pub mod hayai_ocr;
pub mod koharu_layout_rfdetr_seg_2xl;
pub mod lama;

pub use koharu_runtime::{Device, Feature, cuda_memory};

struct Initialized {
    onnx: Option<ort::environment::Environment>,
    features: Vec<Feature>,
}

static READY: OnceCell<Initialized> = OnceCell::const_new();

/// Initializes the native runtimes required by this process.
///
/// Concurrent callers share the first initialization; later callers may
/// request only capabilities included in that initial selection.
#[tracing::instrument(skip_all)]
pub async fn init(features: &[Feature]) -> anyhow::Result<()> {
    let initialized = READY
        .get_or_try_init(|| async {
            let library = koharu_runtime::initialize(features)
                .await
                .context("failed to initialize runtimes")?;
            let onnx = library
                .map(|library| {
                    ort::init_from(&library)
                        .with_context(|| format!("failed to load {}", library.display()))?
                        .with_name("koharu")
                        .with_telemetry(false)
                        .build()
                        .context("failed to initialize ONNX Runtime")
                })
                .transpose()?;
            Ok::<Initialized, anyhow::Error>(Initialized {
                onnx,
                features: features.to_vec(),
            })
        })
        .await?;
    ensure!(
        features
            .iter()
            .all(|feature| initialized.features.contains(feature)),
        "the requested runtime was not included in process initialization"
    );
    Ok(())
}

/// Returns the runtime-owned device selected for every model backend.
#[must_use]
pub fn device(cpu: bool) -> Device {
    if cpu {
        Device::Cpu
    } else if let Some((device, _)) = koharu_runtime::gpu() {
        device
    } else {
        tracing::warn!("GPU is not available, falling back to CPU");
        Device::Cpu
    }
}

/// Whether process initialization included `feature`.
pub(crate) fn initialized(feature: Feature) -> bool {
    READY
        .get()
        .is_some_and(|ready| ready.features.contains(&feature))
}

/// Returns the process-wide ONNX Runtime environment.
pub(crate) fn onnx_environment() -> anyhow::Result<&'static ort::environment::Environment> {
    READY
        .get()
        .and_then(|initialized| initialized.onnx.as_ref())
        .context("ONNX Runtime was not included in process initialization")
}

/// Releases the shared TensorRT-RTX activation scratch buffer and pooled
/// TensorRT inference buffers on `device`, if TensorRT-RTX was initialized on
/// a CUDA device.
pub fn release_scratch(device: &Device) {
    if let Device::Cuda { index, .. } = *device
        && initialized(Feature::TensorRt)
    {
        koharu_tensorrt::release_scratch(index);
        hayai_ocr::release_scratch(index);
    }
}

macro_rules! model_repository {
    ($repository:literal @ $revision:literal { $($name:ident = $filename:literal),+ $(,)? }) => {
        $(
            const $name: koharu_runtime::HuggingFaceFile<'static> =
                koharu_runtime::HuggingFaceFile::pinned(
                    $repository,
                    $revision,
                    $filename,
                );
        )+
    };
}

pub(crate) use model_repository;

/// Resizes with the resampler instantiated for `P` only. The untyped
/// `Resizer::resize` dispatches on the runtime pixel type, so each call
/// monomorphizes every pixel type's resampler into this crate and costs
/// minutes of codegen in optimized builds.
pub(crate) fn resize_image<P: fast_image_resize::PixelTrait>(
    source: &impl fast_image_resize::IntoImageView,
    destination: &mut impl fast_image_resize::IntoImageViewMut,
    options: &fast_image_resize::ResizeOptions,
) -> Result<(), fast_image_resize::ResizeError> {
    let (Some(source), Some(mut destination)) =
        (source.image_view::<P>(), destination.image_view_mut::<P>())
    else {
        return Err(fast_image_resize::ResizeError::PixelTypesAreDifferent);
    };
    fast_image_resize::Resizer::new().resize_typed(&source, &mut destination, options)
}
