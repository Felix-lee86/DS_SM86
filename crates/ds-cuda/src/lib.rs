//! 전용 GPU 실행 OS 스레드 + 고정 주소 아레나 + `sm_86` 커널 팩 연동.
//!
//! - [`gpu_worker`]: 단일 OS 스레드 Primary Context 독점, `StepMeta` ABI,
//!   CUDA Graph 캡처/재생 상태 머신.
//! - [`arena`]: `GenerationArena` / `WindowKvScratch` 선할당 오프셋 계산기.
//! - [`e4m3`]: OCP E4M3 256-entry LUT 호스트 참조/검증.

pub mod arena;
pub mod e4m3;
pub mod gpu_worker;

pub use arena::{
    AddressRange, ArenaConfig, ArenaRegions, GenerationArena, WindowKvScratchLayout, DEVICE_ALIGN,
    HOST_ALIGN, WINDOW_ROWS,
};
pub use e4m3::{build_e4m3_lut, convert_e4m3_row_lut, e4m3_to_f32, E4M3_LUT_LEN};
pub use gpu_worker::{
    GpuCommand, GpuWorkerHandle, GraphBucket, GraphState, GraphStateMachine, GraphStatus, StepMeta,
    MAX_STEP_ROWS,
};
