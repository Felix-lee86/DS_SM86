//! 모델 팩(`.basalt` 등) 메타데이터 스텁.

use crate::error::{EngineError, Result};

/// 모델 팩 헤더 스텁.
///
/// Phase 0 이후 64KiB 헤더/SHA/정렬 검증 파서가 이 구조체를 채운다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackHeader {
    pub magic: [u8; 8],
    pub format_version: u32,
    pub arch: String,
    pub sha256: [u8; 32],
}

impl PackHeader {
    /// 할당 전에 헤더 형식과 SHA를 검증한다(스텁).
    pub fn validate(&self) -> Result<()> {
        if self.format_version == 0 || self.arch.is_empty() {
            return Err(EngineError::InvalidPack(
                "빈 arch 또는 format_version 0".into(),
            ));
        }
        Ok(())
    }
}
