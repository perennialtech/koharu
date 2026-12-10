# Koharu renderer

A renderer turns a scene snapshot and page ID into an immutable frame. It
resolves layer order, visibility, geometry, images, and fonts, then shapes and
fits the translated text. OCR remains available as provenance. Only translated
text contributes glyphs.

Reuse a renderer across pages to share fonts, decoded images, and retained
nodes. For incremental rendering, pass the previous frame and the contiguous
scene change to `Renderer::update`. The resulting frame must match a full
render at the new revision.

```rust,ignore
let frame = renderer.render(&snapshot, page).await?;
let raster = rasterizer.rasterize(&frame.raster_frame()?, RasterOptions::default())?;
let png = raster.encode_png()?;
```

`Frame::cropped` isolates a visual layer with its page-space origin. Page and
layer exports use the same prepared content. The server uses the CPU
rasterizer so exporting a PNG does not require a second GPU context. The
render audit uses headless GPU readback.
