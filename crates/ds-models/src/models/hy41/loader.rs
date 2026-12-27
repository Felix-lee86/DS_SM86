//! Hy4.1-flash Far 접근 정책 로더.
//!
//! DSA 12층 Compressed Indexer는 Near/Far KV 분리 매핑(`SparseMapped`)을 사용한다.
//! 기존 Qwen4 `KoGateRank1`(DSKG0001)은 Hy4.1-flash 아키텍처에 없는 선택 부가물이므로
//! 이 플러그인에는 포함하지 않는다.

use ds_core::{EngineError, Result};

use super::Hy41Meta;

/// Hy4.1-flash Far 접근 정책.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hy41FarAccessPolicy {
    /// DSA Top-2048 + Near/Far KV 분리 매핑.
    SparseMapped,
}

impl Hy41FarAccessPolicy {
    pub fn to_core(self) -> ds_core::FarAccessPolicy {
        match self {
            Self::SparseMapped => ds_core::FarAccessPolicy::SparseMapped,
        }
    }
}

pub const HY41_FAR_ACCESS_POLICY: Hy41FarAccessPolicy = Hy41FarAccessPolicy::SparseMapped;

pub fn far_access_policy(meta: &Hy41Meta) -> Result<Hy41FarAccessPolicy> {
    match meta.far_access_policy.as_str() {
        "SparseMapped" | "sparse_mapped" => Ok(Hy41FarAccessPolicy::SparseMapped),
        other => Err(EngineError::InvalidConfig(format!(
            "지원하지 않는 Hy41 FarAccessPolicy: {other}"
        ))),
    }
}
