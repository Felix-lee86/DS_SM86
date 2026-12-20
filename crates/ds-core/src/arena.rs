//! 고정 주소 `GenerationArena` 인터페이스 스텁.
//!
//! 추론 루프 내 동적 할당(`cuMemAlloc`/`cuMemFree`) 0회를 목표로 한다.

use crate::error::Result;
use crate::types::{ArenaLayout, MemoryBudget};

/// GPU 메모리 실행 주체가 구현할 아레나 계약.
pub trait GenerationArena {
    /// 세대 번호. 아레나 재구성 시에만 증가한다.
    fn generation(&self) -> u32;

    /// 로드 전 정적 예산 검증. 초과 시 할당 없이 즉시 오류 반환.
    fn plan(&self, budget: MemoryBudget) -> Result<ArenaLayout>;

    /// 고정 주소 영역을 1회 선할당한다.
    fn allocate(&mut self, layout: ArenaLayout) -> Result<()>;

    /// 세션 전환 시 상태만 초기화하고 주소는 유지한다.
    fn reset(&mut self) -> Result<()>;
}
