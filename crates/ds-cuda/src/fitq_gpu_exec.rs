//! FITQ E2E GPU 실행 보조 상수/헬퍼.
//!
//! FITQ 커널 자체는 `muse_gpu_exec.rs`의 세션 디스패치(`fitq_enabled`)와
//! 드래프터 경로(`DFlashGpuState::fitq`)에서 호출된다. 본 모듈은
//! 타깃 모델의 LM-head 후처리 계약(Muse Glimmer `output_multiplier` × softcap)과
//! FITQ 드래프터 스크래치 오프셋 계산을 고정한다.

/// Muse Glimmer LM-head logit scale(`text_config.output_multiplier`).
pub const FITQ_LOGIT_SCALE: f32 = 0.196_116_14;
/// Muse Glimmer LM-head softcap(`text_config.final_logit_softcapping`).
pub const FITQ_LOGIT_SOFTCAP: f32 = 20.0;

/// FITQ 드래프터 스크래치 오프셋 `(a_i8, amax, sum_a, concat_bf16)`.
pub const fn fitq_drafter_scratch_offsets(
    max_rows: usize,
    max_k: usize,
) -> (u64, u64, u64, u64) {
    let a_bytes = ((max_rows * max_k + 255) & !255) as u64;
    (0, a_bytes, a_bytes + 256, a_bytes + 512)
}
