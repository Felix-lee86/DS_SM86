//! `DS_CUBIN_DIR` 사전 컴파일 cubin 디렉터리 검증.
//!
//! `build.rs`(`#[path]`로 포함)와 라이브러리 단위 테스트가 같은 로직을 공유한다.
//! NVCC 없이 빌드할 때 `kernels/sm86/*.cu`에 대응하는 `<stem>.cubin`이
//! 모두 존재하고 비어 있지 않은지 확인한다.

use std::path::Path;

/// `dir`에서 누락되었거나 비어 있는 `<stem>.cubin` 파일명 목록을 반환한다.
pub fn missing_cubins<S: AsRef<str>>(dir: &Path, stems: &[S]) -> Vec<String> {
    stems
        .iter()
        .map(|stem| format!("{}.cubin", stem.as_ref()))
        .filter(|name| {
            std::fs::metadata(dir.join(name))
                .map(|m| !m.is_file() || m.len() == 0)
                .unwrap_or(true)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ds-cubin-dir-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reports_missing_and_empty_cubins() {
        let dir = temp_dir("partial");
        std::fs::write(dir.join("a.cubin"), b"ELF").unwrap();
        std::fs::write(dir.join("empty.cubin"), b"").unwrap();
        let missing = missing_cubins(&dir, &["a", "b", "empty"]);
        assert_eq!(missing, vec!["b.cubin".to_string(), "empty.cubin".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn complete_directory_has_no_missing() {
        let dir = temp_dir("full");
        for stem in ["x", "y"] {
            std::fs::write(dir.join(format!("{stem}.cubin")), b"ELF").unwrap();
        }
        assert!(missing_cubins(&dir, &["x", "y"]).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nonexistent_directory_reports_all() {
        let dir = std::env::temp_dir().join("ds-cubin-dir-does-not-exist-xyz");
        assert_eq!(missing_cubins(&dir, &["x"]), vec!["x.cubin".to_string()]);
    }
}
