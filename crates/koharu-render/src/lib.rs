//! Synchronous manga typography layout, Vello CPU rasterization, and PyO3 bindings.

mod bubble;
mod fonts;
mod layout;
mod lettering;
mod raster;
mod render;
mod script;
mod segment;
mod shape;
mod text_renderer;
mod types;

pub use fonts::FontResolver;
pub use render::PageRenderer;
pub use types::{BubbleInput, PanelInput, RenderSceneInput, TextInput, TypographyInput};

#[cfg(feature = "python")]
mod py {
    use std::{path::PathBuf, sync::Arc};

    use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyBytes};

    use crate::{FontResolver, RenderSceneInput, render};

    /// Reusable synchronous headless page renderer backed by HarfRust/Skrifa and Vello CPU.
    #[pyclass]
    struct PageRenderer {
        inner: render::PageRenderer,
    }

    #[pymethods]
    impl PageRenderer {
        #[new]
        #[pyo3(signature = (font_resolver=None))]
        fn new(font_resolver: Option<Py<PyAny>>) -> PyResult<Self> {
            let resolver: Option<FontResolver> = font_resolver.map(|cb| -> FontResolver {
                Arc::new(move |repo: &str, rev: &str, filename: &str| {
                    Python::attach(|py| {
                        let path_obj = cb.bind(py).call1((repo, rev, filename))?;
                        let path_str: String = path_obj.extract()?;
                        Ok(PathBuf::from(path_str))
                    })
                })
            });
            Ok(Self {
                inner: render::PageRenderer::with_resolver(resolver),
            })
        }

        /// Renders one page from raw RGB/RGBA pixels and JSON scene specification, returning PNG bytes.
        #[pyo3(signature = (pixels, has_alpha, scene_json))]
        fn render_page<'py>(
            &self,
            py: Python<'py>,
            pixels: &[u8],
            has_alpha: bool,
            scene_json: &str,
        ) -> PyResult<Bound<'py, PyBytes>> {
            let raw = pixels.to_vec();
            let json = scene_json.to_owned();
            let png = py
                .detach(|| -> anyhow::Result<Vec<u8>> {
                    let scene: RenderSceneInput = serde_json::from_str(&json)?;
                    self.inner.render_page(&raw, has_alpha, &scene)
                })
                .map_err(|err| PyRuntimeError::new_err(format!("{err:#}")))?;
            Ok(PyBytes::new(py, &png))
        }
    }

    #[pymodule]
    fn _render(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PageRenderer>()?;
        Ok(())
    }
}
