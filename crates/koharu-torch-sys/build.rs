use std::{env, path::PathBuf};

use anyhow::Result;

fn main() -> Result<()> {
    let output = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    for (stem, functions) in [
        ("torch_api", "^(at.*|get_and_reset_last_err)$"),
        ("torch_api_generated", "^atg_.*"),
    ] {
        let header = format!("libtch/{stem}.h");
        println!("cargo:rerun-if-changed={header}");
        let builder = bindgen::Builder::default()
            .header(header)
            .clang_arg("-Ilibtch")
            .layout_tests(false)
            .blocklist_type("^(tensor|scalar|optimizer|torch_module|ivalue)$")
            .blocklist_function("^at_autocast_(is_enabled|set_enabled)$")
            .allowlist_function(functions);
        koharu_bindgen::write_bindings(
            builder,
            "koharu-torch",
            &output.join(format!("{stem}.rs")),
        )?;
    }
    Ok(())
}
