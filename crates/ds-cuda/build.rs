//! sm_86 오프라인 cubin 빌드 파이프라인.
//!
//! `kernels/sm86/*.cu`를 찾아 `nvcc -O3 -arch=sm_86 -cubin`으로 컴파일한다.
//! nvcc가 없으면 경고만 남기고 mock 모드(`DS_SM86_CUBIN_MOCK=1`)로 통과한다
//! (로컬 개발 PC에서 `cargo check`/`cargo test` 허용, Linux 서버 빌드 시 자동 활성).

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernel_dir = manifest_dir.join("../../kernels/sm86");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed={}", kernel_dir.display());
    println!("cargo:rerun-if-env-changed=NVCC");

    let cu_files = collect_cu_files(&kernel_dir);
    if cu_files.is_empty() {
        println!(
            "cargo:warning=sm_86 커널 소스가 없어 cubin 빌드를 건너뜁니다(mock 모드): {}",
            kernel_dir.display()
        );
        println!("cargo:rustc-env=DS_SM86_CUBIN_MOCK=1");
        println!("cargo:rustc-env=DS_SM86_CUBIN_MANIFEST=");
        return;
    }

    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    if !nvcc_available(&nvcc) {
        println!(
            "cargo:warning=nvcc를 찾을 수 없어 sm_86 cubin 빌드를 건너뜁니다(mock 모드): {nvcc}"
        );
        println!("cargo:rustc-env=DS_SM86_CUBIN_MOCK=1");
        println!("cargo:rustc-env=DS_SM86_CUBIN_MANIFEST=");
        return;
    }

    let mut manifest = String::new();
    for cu in &cu_files {
        println!("cargo:rerun-if-changed={}", cu.display());
        let stem = cu.file_stem().unwrap().to_string_lossy();
        let cubin = out_dir.join(format!("{stem}.cubin"));
        let status = Command::new(&nvcc)
            .args(["-O3", "-arch=sm_86", "-cubin"])
            .arg(format!("-I{}", kernel_dir.display()))
            .arg(cu)
            .arg("-o")
            .arg(&cubin)
            .status();
        match status {
            Ok(s) if s.success() => {
                println!(
                    "cargo:rustc-env=DS_SM86_CUBIN_{}={}",
                    stem.to_uppercase(),
                    cubin.display()
                );
                if !manifest.is_empty() {
                    manifest.push(';');
                }
                manifest.push_str(&format!("{}={}", stem, cubin.display()));
            }
            Ok(s) => panic!("nvcc cubin 컴파일 실패({}): exit {s}", cu.display()),
            Err(e) => panic!("nvcc 실행 실패({}): {e}", cu.display()),
        }
    }
    println!("cargo:rustc-env=DS_SM86_CUBIN_MOCK=0");
    println!("cargo:rustc-env=DS_SM86_CUBIN_MANIFEST={manifest}");
}

fn collect_cu_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cu"))
        .collect();
    files.sort();
    files
}

fn nvcc_available(nvcc: &str) -> bool {
    Command::new(nvcc)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}
