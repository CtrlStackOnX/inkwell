//! Embed `$ORIGIN/lib` RUNPATH in the `inkwell` binary on Linux so the
//! release layout (`versions/<v>/{inkwell,lib/}`) runs without `LD_LIBRARY_PATH`.

fn main() {
    #[cfg(target_os = "linux")]
    {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib");
    }
}
