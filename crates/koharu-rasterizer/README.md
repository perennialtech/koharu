# Koharu rasterizer

A prepared frame describes ordered raster and vector layers. Fonts and encoded
images are content-addressed. The same display list feeds CPU rasterization
and Vello/WGPU composition. Raster tiles have 1,024-pixel logical edges and
one-pixel sampling gutters along interior boundaries.

For native rendering, compile a bundle with its decoded raster sources, then
pass the frame to `CpuRasterizer` or `Rasterizer` for GPU readback. Both
support supersampled export. For transport, encode a frame manifest and send
the resource packets missing from the receiver's store. Compiling the manifest
checks resource identity and dimensions.
