//! 추론 ABI 공용 타입.

/// KV Far 접근 정책 (Dense Staged vs Sparse Mapped).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FarAccessPolicy {
    /// Dense Global 레이어: 유효 구간을 VRAM으로 창당 1회 스테이징.
    DenseStaged,
    /// Sparse SDSA 레이어: 선택된 행만 Host Pinned Zero-Copy 직독.
    SparseMapped,
}

/// 캐시 복원 모드.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheRestoreMode {
    Exact,
    Approx,
}

/// 할당 전 정적 메모리 예산.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryBudget {
    pub vram_bytes: u64,
    pub pinned_bytes: u64,
    pub pageable_bytes: u64,
}

/// 로드 시점에 고정되는 아레나 주소 배치.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArenaLayout {
    pub weights: u64,
    pub kv_pages: u64,
    pub pinned_host: u64,
    pub scratch: u64,
    pub total_bytes: u64,
}

/// CUDA Graph 캡처 대상 스텝 메타데이터.
///
/// 커널 ABI(`extern "C"` + `#[repr(C, align(16))]`)와 1:1 대응한다.
/// Phase 0-1에서는 크기·정렬 불변식만 고정한다.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct StepParams {
    pub pos: [u32; 17],
    pub valid_rows: u32,
    pub max_pos: u32,
    pub tree_mask: [u32; 17],
}

/// 디코드 1창의 확정 결과.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommittedWindow {
    pub tokens: Vec<u32>,
    pub accepted_draft_tokens: u32,
    pub proposed_draft_tokens: u32,
}

const _: () = assert!(std::mem::size_of::<StepParams>() % 16 == 0);
const _: () = assert!(std::mem::align_of::<StepParams>() == 16);
