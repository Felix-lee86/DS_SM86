//! 외부 사용자 경로 정규화 헬퍼(틸드 확장, 파일명 단독 지정 시 부모 디렉토리 폴백).

use std::path::Path;

/// `~/…`(또는 `~\…`)·`~` 단독을 `HOME`(없으면 `USERPROFILE`)으로 확장한다.
/// 홈 변수가 없거나 틸드로 시작하지 않으면 원문 그대로 돌려준다.
pub fn expand_tilde(raw: &str) -> String {
    let rest = match raw.strip_prefix('~') {
        Some(r) if r.is_empty() || r.starts_with('/') || r.starts_with('\\') => r,
        _ => return raw.to_string(),
    };
    match std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        Ok(home) if !home.is_empty() => format!("{}{rest}", home.trim_end_matches(['/', '\\'])),
        _ => raw.to_string(),
    }
}

/// `Path::parent()`와 같되, 파일명 단독 지정(`model.fitq`)으로 부모가 빈 경로이면 `.`을 돌려준다.
pub fn parent_or_cwd(path: &Path) -> Option<&Path> {
    path.parent()
        .map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_of_bare_file_name_is_cwd() {
        assert_eq!(parent_or_cwd(Path::new("fitq_manifest.json")), Some(Path::new(".")));
        assert_eq!(parent_or_cwd(Path::new("model.fitq")), Some(Path::new(".")));
        assert_eq!(parent_or_cwd(Path::new("a/model.fitq")), Some(Path::new("a")));
        assert_eq!(parent_or_cwd(Path::new("/")), None);
    }

    #[test]
    fn tilde_expands_to_home() {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .expect("테스트 환경에 HOME/USERPROFILE 필요");
        let home = home.trim_end_matches(['/', '\\']).to_string();
        assert_eq!(expand_tilde("~/models/x"), format!("{home}/models/x"));
        assert_eq!(expand_tilde("~\\models\\x"), format!("{home}\\models\\x"));
        assert_eq!(expand_tilde("~"), home);
        assert_eq!(expand_tilde("/abs/~/x"), "/abs/~/x");
        assert_eq!(expand_tilde("~user/x"), "~user/x");
        assert_eq!(expand_tilde("rel/x"), "rel/x");
    }
}
