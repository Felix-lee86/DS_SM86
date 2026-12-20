//! `ModelArch` Trait 스텁.
//!
//! 새 모델은 `models/<arch>/` 1폴더 + `models/mod.rs` `registry!` 1줄 등록으로 추가한다.

use ds_core::{
    CacheRestoreMode, CommittedWindow, EngineError, MemoryBudget, PackHeader,
};

/// 모델 아키텍처 정적 디스패치 계약.
pub trait ModelArch: Sized + Send + 'static {
    type Weights;
    type SessionState;
    type ExecutionPlan;

    const ARCH_ID: &'static str;

    /// 할당 전 정적 예산 산출.
    fn plan_memory(pack: &PackHeader) -> Result<MemoryBudget, EngineError>;

    /// 프리픽스/레고 KV 복원 훅(미지원 모델은 기본 0 토큰).
    fn try_restore_cache(
        _tokens: &[u32],
        _mode: CacheRestoreMode,
    ) -> Result<usize, EngineError> {
        Ok(0)
    }

    /// 디코드 1창 스텁.
    fn step_decode_window(
        _plan: &Self::ExecutionPlan,
        _state: &mut Self::SessionState,
    ) -> Result<CommittedWindow, EngineError>;
}
