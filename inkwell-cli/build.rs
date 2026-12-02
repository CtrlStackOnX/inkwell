//! Embed a transitive `$ORIGIN/lib` `DT_RPATH` in the `inkwell` binary on Linux
//! so the release layout (`versions/<v>/{inkwell,lib/}`) resolves both `libggml`
//! and unmodified bundled CUDA 12 libraries (`libcublas` -> `libcublasLt`)
//! without `LD_LIBRARY_PATH`.

fn main() {
    #[cfg(target_os = "linux")]
    {
        println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib");
    }
}
