// Compiles the C++ shim against the vendored TensorRT-RTX headers. Nothing
// from TensorRT-RTX or the CUDA toolkit is linked; the libraries come from
// koharu-runtime's package at run time.
fn main() {
    for path in ["build.rs", "shim", "include"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let output = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    bindgen::Builder::default()
        .header("shim/koharu_tensorrt.h")
        .allowlist_function("ktrt_.*")
        .blocklist_type("ktrt_entry_points|ktrt_log_fn")
        .layout_tests(false)
        .generate()
        .expect("generate TensorRT shim bindings")
        .write_to_file(output.join("shim.rs"))
        .expect("write TensorRT shim bindings");

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("shim/koharu_tensorrt.cpp")
        // The stub cuda_runtime_api.h in shim/ must win over a toolkit's.
        .include("shim")
        .include("include")
        .warnings(false)
        .compile("koharu_tensorrt_shim");
}
