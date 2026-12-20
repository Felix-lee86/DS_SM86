//! `ModelArch` Trait 및 모델 플러그인 정적 계약.
//!
//! 새 모델은 `models/<arch>/` 1폴더(5파일) + `models/mod.rs` `registry!` 1줄 등록으로 추가한다.
//! 런타임 `.so`/`dyn Trait` vtable 없이 컴파일 타임 단형화를 전제로 한다.

use ds_core::{
    CacheRestoreMode, CommittedWindow, EngineError, MemoryBudget, PackHeader,
};

/// 모델 로드/실행 시 1회 확정되는 런타임 설정.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// 세션 최대 컨텍스트 길이(토큰).
    pub max_context: u32,
    /// VRAM에 상주시킬 KV 셀 수(`--kv-resident`).
    pub kv_resident: u32,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            max_context: 1 << 20,
            kv_resident: 32_768,
        }
    }
}

/// 샘플러 설정(Phase 0 계약 스텁).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sampler {
    pub temperature_milli: u32,
}

/// 모델 아키텍처 정적 디스패치 계약.
///
/// `registry!`가 생성한 `ModelKind` → 단형화된 제네릭 루프 진입 시 1회만 분기한다.
pub trait ModelArch: Sized + Send + 'static {
    /// 모델 고유 상주 가중치 핸들 및 텐서 매핑 테이블.
    type Weights;
    /// 세션 확정 상태 + 창 임시 상태.
    type SessionState;
    /// 로드 시 1회 확정되는 실행 계획(메모리 예산·레이어 스케줄·그래프 버킷).
    type ExecutionPlan;

    const ARCH_ID: &'static str;

    /// 1. 할당 전 정적 예산 산출: 초과 시 할당 없이 즉시 거부한다.
    fn plan_memory(
        pack: &PackHeader,
        cfg: &RuntimeConfig,
    ) -> Result<MemoryBudget, EngineError>;

    /// 2. 가중치 매핑 검증 및 실행 계획/세션 상태 초기화(로드 시 1회).
    fn load(
        pack: &PackHeader,
        cfg: &RuntimeConfig,
    ) -> Result<(Self::Weights, Self::ExecutionPlan, Self::SessionState), EngineError>;

    /// 3. 프리픽스/레고 KV 복원 훅(미지원 모델은 기본 0토큰).
    fn try_restore_cache(
        _tokens: &[u32],
        _mode: CacheRestoreMode,
        _state: &mut Self::SessionState,
    ) -> Result<usize, EngineError> {
        Ok(0)
    }

    /// 4. 프롬프트 청크 프리필.
    fn forward_prefill_chunk(
        plan: &Self::ExecutionPlan,
        state: &mut Self::SessionState,
        chunk_tokens: &[u32],
        start_pos: u32,
    ) -> Result<(), EngineError>;

    /// 5. 디코드 1창: propose(spec) → verify(그래프 재생) → compact_commit.
    fn step_decode_window(
        plan: &Self::ExecutionPlan,
        state: &mut Self::SessionState,
        sampler: &mut Sampler,
    ) -> Result<CommittedWindow, EngineError>;

    /// 6. 요청 종료/취소 드레인 후 세션 상태 초기화(아레나 주소는 유지).
    fn reset_session(state: &mut Self::SessionState) -> Result<(), EngineError>;
}
