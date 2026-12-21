//! Muse Glimmer 1.5 Far 접근 정책(FITQ 전용 런타임).

use ds_core::{EngineError, Result};

use super::MuseMeta;

/// Muse 전용 Far 접근 정책.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FarAccessPolicy {
    DenseStaged,
    SparseMapped,
    /// Muse Global Dense: 유효 `[far_at..max_pos+1)`만 Stage H2D.
    MuseStageH2D,
}

impl FarAccessPolicy {
    pub fn to_core(self) -> ds_core::FarAccessPolicy {
        match self {
            Self::DenseStaged | Self::MuseStageH2D => ds_core::FarAccessPolicy::DenseStaged,
            Self::SparseMapped => ds_core::FarAccessPolicy::SparseMapped,
        }
    }
}

pub const MUSE_FAR_ACCESS_POLICY: FarAccessPolicy = FarAccessPolicy::MuseStageH2D;

pub fn far_access_policy(meta: &MuseMeta) -> Result<FarAccessPolicy> {
    match meta.far_access_policy.as_str() {
        "MuseStageH2D" | "dense_staged" => Ok(FarAccessPolicy::MuseStageH2D),
        other => Err(EngineError::InvalidConfig(format!(
            "지원하지 않는 Muse FarAccessPolicy: {other}"
        ))),
    }
}
