//! sm_86 오프라인 cubin 빌드 파이프라인.
//!
//! `kernels/sm86/*.cu`에 대응하는 cubin을 다음 순서로 준비한다.
//! 1. `DS_CUBIN_DIR`가 설정되면 NVCC 없이 해당 디렉터리의 `<stem>.cubin`을 사용한다
//!    (하나라도 누락/빈 파일이면 목록을 출력하며 빌드 실패).
//! 2. 아니면 `nvcc -O3 -arch=<DS_CUDA_ARCH> -cubin`으로 컴파일한다
//!    (`DS_CUDA_ARCH` 미설정 시 기본 `sm_86`, 예: `DS_CUDA_ARCH=sm_89`).
//!    Windows에서는 커널의 UTF-8 한글 주석이 코드페이지(949)에서 깨져
//!    식별자 undefined 오류가 나므로 `-Xcompiler /utf-8`를 함께 넘긴다.
//! 3. 둘 다 불가하면 경고 후 mock 모드(`DS_SM86_CUBIN_MOCK=1`)로 통과한다
//!    (로컬 개발 PC `cargo check`/`cargo test` 허용).
//!
//! 준비된 cubin은 `OUT_DIR/embedded_cubins.rs`에 `include_bytes!`로 내장되어
//! Windows MSVC 단일 바이너리·Docker에서도 외부 경로 없이 로드된다.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "src/cubin_dir.rs"]
mod cubin_dir;

fn build_avx2(out: &Path) {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
    {
        return;
    }
    println!("cargo:rerun-if-changed=csrc/hy41_avx2.c");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
    let obj = out.join("hy41_avx2.o");
    let status = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-O3", "-mavx2", "-mfma", "-mf16c", "-std=c99", "-Wall", "-Wextra",
               "-Werror", "-c", "csrc/hy41_avx2.c", "-o"])
        .arg(&obj).status().expect("Hy41 C 컴파일러 실행 실패");
    assert!(status.success(), "Hy41 AVX2 컴파일 실패");
    let status = Command::new(std::env::var_os("AR").unwrap_or_else(|| "ar".into()))
        .arg("crs").arg(out.join("libhy41_avx2.a")).arg(obj)
        .status().expect("Hy41 ar 실행 실패");
    assert!(status.success(), "Hy41 AVX2 정적 라이브러리 생성 실패");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=hy41_avx2");
    println!("cargo:rustc-link-lib=m");
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernel_dir = manifest_dir.join("../../kernels/sm86");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    build_avx2(&out_dir);
    println!("cargo:rerun-if-changed={}", kernel_dir.display());
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=DS_CUBIN_DIR");
    println!("cargo:rerun-if-env-changed=DS_CUDA_ARCH");

    let cu_files = collect_cu_files(&kernel_dir);
    if cu_files.is_empty() {
        println!(
            "cargo:warning=sm_86 커널 소스가 없어 cubin 빌드를 건너뜁니다(mock 모드): {}",
            kernel_dir.display()
        );
        finish_mock(&out_dir);
        return;
    }
    // 전체 .cu 자동 수집을 유지하되, 부분 복사로 Hy41 모듈이 빠지면 빌드 단계에서 알린다.
    for source in ["hy41_mla_sm86.cu", "hy41_indexer_sm86.cu", "hy41_moe_sm86.cu"] {
        assert!(cu_files.contains(&kernel_dir.join(source)), "필수 커널 누락: {source}");
    }
    let stems: Vec<String> = cu_files
        .iter()
        .map(|cu| cu.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();

    let cubin_dir = std::env::var("DS_CUBIN_DIR").ok().filter(|s| !s.trim().is_empty());
    let built: Vec<(String, PathBuf)> = if let Some(dir) = cubin_dir {
        prebuilt_from_dir(Path::new(&dir), &stems, &out_dir)
    } else {
        let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
        if !nvcc_available(&nvcc) {
            println!(
                "cargo:warning=nvcc를 찾을 수 없어 sm_86 cubin 빌드를 건너뜁니다(mock 모드): {nvcc} \
                 — GPU 실행이 필요하면 CUDA Toolkit(nvcc)을 설치하거나 사전 컴파일 cubin 디렉터리를 \
                 DS_CUBIN_DIR=<dir>(kernels/sm86/*.cu 대응 <stem>.cubin 전체)로 지정하세요"
            );
            finish_mock(&out_dir);
            return;
        }
        match std::env::var("DS_CUDA_ARCH").ok().filter(|s| !s.trim().is_empty()) {
            Some(arch) => compile_with_nvcc(&nvcc, &arch, &kernel_dir, &cu_files, &out_dir),
            // 미설정 시 sm_86 + sm_89 양쪽을 내장하고, 런타임 CC 감지로 선택한다.
            None => {
                let mut built = compile_with_nvcc(&nvcc, "sm_86", &kernel_dir, &cu_files, &out_dir);
                built.extend(compile_with_nvcc(&nvcc, "sm_89", &kernel_dir, &cu_files, &out_dir));
                built
            }
        }
    };

    let mut manifest = String::new();
    let mut embedded = String::from("pub static EMBEDDED_CUBINS: &[(&str, &[u8])] = &[\n");
    for (key, cubin) in &built {
        if let Some(stem) = key.strip_prefix("sm_86:") {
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
        embedded.push_str(&format!(
            "    ({:?}, include_bytes!({:?})),\n",
            key,
            cubin.to_string_lossy()
        ));
    }
    embedded.push_str("];\n");
    write_embedded(&out_dir, &embedded);
    println!("cargo:rustc-env=DS_SM86_CUBIN_MOCK=0");
    println!("cargo:rustc-env=DS_SM86_CUBIN_MANIFEST={manifest}");
}

fn finish_mock(out_dir: &Path) {
    write_embedded(
        out_dir,
        "pub static EMBEDDED_CUBINS: &[(&str, &[u8])] = &[];\n",
    );
    println!("cargo:rustc-env=DS_SM86_CUBIN_MOCK=1");
    println!("cargo:rustc-env=DS_SM86_CUBIN_MANIFEST=");
}

fn write_embedded(out_dir: &Path, body: &str) {
    std::fs::write(out_dir.join("embedded_cubins.rs"), body)
        .expect("embedded_cubins.rs 쓰기 실패");
}

/// `DS_CUBIN_DIR`의 사전 컴파일 cubin을 검증하고 `OUT_DIR`로 복사한다.
fn prebuilt_from_dir(dir: &Path, stems: &[String], out_dir: &Path) -> Vec<(String, PathBuf)> {
    let missing = cubin_dir::missing_cubins(dir, stems);
    if !missing.is_empty() {
        panic!(
            "DS_CUBIN_DIR={} 에 필요한 cubin이 누락/비어 있습니다({}개): {}",
            dir.display(),
            missing.len(),
            missing.join(", ")
        );
    }
    stems
        .iter()
        .map(|stem| {
            let src = dir.join(format!("{stem}.cubin"));
            println!("cargo:rerun-if-changed={}", src.display());
            let dst = out_dir.join(format!("{stem}.cubin"));
            std::fs::copy(&src, &dst)
                .unwrap_or_else(|e| panic!("cubin 복사 실패({}): {e}", src.display()));
            (format!("sm_86:{stem}"), dst)
        })
        .collect()
}

fn compile_with_nvcc(
    nvcc: &str,
    arch: &str,
    kernel_dir: &Path,
    cu_files: &[PathBuf],
    out_dir: &Path,
) -> Vec<(String, PathBuf)> {
    let mut built = Vec::new();
    for cu in cu_files {
        println!("cargo:rerun-if-changed={}", cu.display());
        let stem = cu.file_stem().unwrap().to_string_lossy().into_owned();
        let cubin = if arch == "sm_86" {
            out_dir.join(format!("{stem}.cubin"))
        } else {
            out_dir.join(format!("{stem}_{arch}.cubin"))
        };
        let mut cmd = Command::new(nvcc);
        cmd.args(["-O3", &format!("-arch={arch}"), "-cubin"]);
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
            // UTF-8 소스(한글 주석)를 MSVC 코드페이지(949) 대신 UTF-8로 파싱.
            cmd.args(["-Xcompiler", "/utf-8"]);
        }
        let status = cmd
            .arg(format!("-I{}", kernel_dir.display()))
            .arg(cu)
            .arg("-o")
            .arg(&cubin)
            .status();
        match status {
            Ok(s) if s.success() => built.push((format!("{arch}:{stem}"), cubin)),
            Ok(s) => panic!("nvcc cubin 컴파일 실패({}): exit {s}", cu.display()),
            Err(e) => panic!("nvcc 실행 실패({}): {e}", cu.display()),
        }
    }
    built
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
