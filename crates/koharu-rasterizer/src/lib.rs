//! Portable prepared frames and shared Vello/WGPU composition.

mod compositor;
#[cfg(feature = "native")]
mod cpu;
mod error;
mod frame;
#[cfg(feature = "native")]
mod native;
mod prepared;

pub use compositor::{
    CompositionCommand, DEFAULT_RASTER_CACHE_BUDGET_BYTES, GpuCompositor, RasterDraw,
};
#[cfg(feature = "native")]
pub use cpu::CpuRasterizer;
pub use error::{Error, Result};
pub use frame::{Frame, Layer, RasterImage, RasterTile};
#[cfg(feature = "native")]
pub use native::{DownsampleFilter, Raster, RasterOptions, Rasterizer};
pub use prepared::{
    Bounds, FillRule, LayerId, LayerKind, MAX_SURFACE_DIMENSION, MAX_SURFACE_PIXELS,
    PREPARED_FRAME_MANIFEST_VERSION, PREPARED_RASTER_TILE_DIMENSION,
    PREPARED_RESOURCE_FORMAT_VERSION, PathElement, Point, PreparedContent, PreparedElementFrame,
    PreparedFrame, PreparedFrameBundle, PreparedFrameManifest, PreparedGlyph, PreparedGlyphRun,
    PreparedLayer, PreparedPath, PreparedRaster, PreparedRasterTile, PreparedResource,
    PreparedResourceKind, PreparedResourcePacket, PreparedResourceRef, PreparedResourceStore,
    PreparedScene, PreparedSceneCommand, Presentation, ResourceId, Revision, validate_surface,
};
