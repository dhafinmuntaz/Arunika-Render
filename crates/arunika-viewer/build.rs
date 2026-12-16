//! Linker flags for the viewer binary (update 22).
//!
//! OIDN is linked dynamically from the `bundled` binary package: `.so` / `.dll`
//! files are copied by the `oidn` crate's build script next to the exe. On Linux /
//! macOS, the loader does not search the exe directory by default —
//! an rpath of `$ORIGIN` / `@loader_path` lets the binary find
//! its own libraries. (On Windows this is unnecessary: the Windows loader
//! always searches the exe directory.)
//!
//! Emitted by the viewer's own build script: `cargo:rustc-link-arg`
//! from the `oidn` crate's build script never reaches the final link
//! of this binary (verified: the built binary has no
//! RUNPATH even though the oidn build script prints it).
//!
//! Linux uses `--disable-new-dtags` (DT_RPATH, NOT RUNPATH):
//! the `libOpenImageDenoise.so` dispatcher loads `*_core.so` via
//! DT_NEEDED, and the old-style RPATH is transitive while RUNPATH
//! only applies to the binary's direct dependencies — with
//! RUNPATH, the core lib is not found even though its file sits next to
//! the binary (the dispatcher itself has an RPATH of `$ORIGIN/../lib` for
//! the Intel package's bin/+lib/ layout, which does not match the
//! flat target/debug/ layout).

fn find_windows_rc() -> Option<std::path::PathBuf> {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let kits_bin = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = std::fs::read_dir(kits_bin) {
        let mut versions: Vec<std::path::PathBuf> = entries
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        for dir in versions.into_iter().rev() {
            let candidate = dir.join("x64").join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn main() {
    let target = std::env::var("TARGET").unwrap_or_default();
    if std::env::var("CARGO_FEATURE_DENOISE").is_ok() {
        if target.contains("linux") {
            println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,$ORIGIN");
        } else if target.contains("apple") {
            println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
        }
    }

    if target.contains("windows") {
        let manifest_dir = std::path::PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"),
        );
        let rc_path = manifest_dir.join("../../installer/arunika.rc");
        let ico_path = manifest_dir.join("../../installer/arunika.ico");
        println!("cargo:rerun-if-changed={}", rc_path.display());
        println!("cargo:rerun-if-changed={}", ico_path.display());
        if rc_path.is_file() && ico_path.is_file() {
            let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
            let res_path = out_dir.join("arunika.res");
            let rc_exe = find_windows_rc()
                .expect("Windows SDK rc.exe not found in PATH or Windows Kits 10 bin");
            let status = std::process::Command::new(&rc_exe)
                .arg("/nologo")
                .arg("/fo")
                .arg(&res_path)
                .arg(&rc_path)
                .status()
                .expect("failed to execute rc.exe");
            assert!(status.success(), "rc.exe failed with status {status}");
            println!("cargo:rustc-link-arg-bin=arunika-viewer={}", res_path.display());
        }
    }
}
