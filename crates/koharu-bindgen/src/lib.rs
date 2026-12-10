mod rewrite;

use std::{fs, path::Path};

use anyhow::{Context, Result};

pub use rewrite::rewrite_bindings;

/// Writes top-level, lazily resolved functions for one dynamic library.
pub fn write_bindings(builder: bindgen::Builder, library: &str, output: &Path) -> Result<()> {
    let bindings = builder
        .formatter(bindgen::Formatter::None)
        .generate()
        .context("failed to run bindgen")?;
    let source = rewrite_bindings(&bindings.to_string(), library)?;
    if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    fs::write(output, source).with_context(|| format!("failed to write {}", output.display()))
}
