//! 전용 GPU 실행 OS 스레드 + 고정 주소 아레나 + `sm_86` 커널 팩 연동.
//!
//! - [`gpu_worker`]: 단일 OS 스레드 Primary Context 독점, `StepMeta` ABI,
//!   CUDA Graph 캡처/재생 상태 머신.
//! - [`arena`]: `GenerationArena` / `WindowKvScratch` 선할당 오프셋 계산기.
//! - [`e4m3`]: OCP E4M3 256-entry LUT 호스트 참조/검증.
//! - [`kv_ref`]: `kv_stage.cu` KV 스트리밍·레고 KV 커널 CPU 참조.
//! - [`swiglu_ref`]: Fused SwiGLU 역양자화 + NVFP4→INT8 LUT 호스트 참조/검증.
//! - [`cubin_registry`]: 오프라인 `sm_86.cubin` 바이트 매니페스트·심볼 매핑·ELF 검증.
//! - [`nano_ref`]: Phase 1-4 Nano 95B SDSA Block-Max Top-K / Fused ReLU²+Q8_1 /
//!   GDP `cp.async` 스캔 커널 CPU 참조 및 런치 계산기.

pub mod arena;
pub mod cubin_registry;
pub mod e4m3;
pub mod gpu_worker;
pub mod kv_ref;
pub mod nano_ref;
pub mod ops_ref;
pub mod swiglu_ref;

pub use cubin_registry::{
    parse_build_manifest, validate_cubin, CubinError, CubinRegistry, KernelId, KernelSpec,
    BUILD_MANIFEST, ELFCLASS64, ELFDATA2LSB, ELF_HEADER_MIN_LEN, ELF_MAGIC, EM_CUDA,
    KERNEL_COUNT, KERNEL_SPECS,
};

pub use arena::{
    AddressRange, ArenaConfig, ArenaRegions, GenerationArena, WindowKvScratchLayout, DEVICE_ALIGN,
    HOST_ALIGN, WINDOW_ROWS,
};
pub use e4m3::{build_e4m3_lut, convert_e4m3_row_lut, e4m3_to_f32, E4M3_LUT_LEN};
pub use swiglu_ref::{
    bf16_bits_to_f32, build_e2m1_lut, e2m1_to_f32, f32_to_bf16_bits, nvfp4_dequant_ref,
    nvfp4_to_i8_lut_ref, silu_f32, swiglu_i8_dequant_bf16_ref, swiglu_i8_dequant_ref,
    ue4m3_to_f32, E2M1_LEN, NVFP4_GROUP,
};
pub use gpu_worker::{
    GpuCommand, GpuWorkerHandle, GraphBucket, GraphState, GraphStateMachine, GraphStatus, StepMeta,
    MAX_STEP_ROWS,
};
pub use nano_ref::{
    gdp_scan_prompt_sm86_launch, gdp_scan_prompt_sm86_ref, relu2_clamped_q8_1_launch,
    relu2_clamped_q8_1_ref, relu2_clamped_scalar, sdsa_blockmax_topk_launch,
    sdsa_blockmax_topk_ref, GdpScanOutput, Q8_1Output, TopKOutput, GDP_BLOCK_THREADS,
    GDP_LANES_PER_ROW, GDP_MAX_COLS_PER_LANE, GDP_MAX_SHARED_BYTES, GDP_MAX_WIDTH,
    GDP_ROWS_PER_BLOCK, RELU2_Q8_1_BLOCK, RELU2_Q8_1_BLOCK_THREADS,
    RELU2_Q8_1_WARPS_PER_BLOCK, SDSA_CAND_TILE_MULT, SDSA_MAX_TOPK, SDSA_TILE_KEYS,
    SDSA_TOPK_BLOCK_THREADS,
};
pub use kv_ref::{
    kv_append_int8_launch, kv_append_int8_ref, kv_stage_far_2d_launch, kv_stage_far_2d_ref,
    kv_stage_needed_cells, lego_swa_tail_rerope_launch, lego_swa_tail_rerope_ref, KvCellLayout,
    KvLaunch, KV_QUANT_MAX_ABS, KV_STAGE_BLOCK_THREADS, KV_STAGE_WARPS_PER_BLOCK,
    LEGO_SWA_TAIL_ROWS,
};
pub use ops_ref::{
    bf16_to_f32, f16_to_f32, f32_to_bf16_rne, f32_to_f16_rne, neox_rope_f16_launch,
    neox_rope_f16_ref, rmsnorm_bf16_launch, rmsnorm_bf16_ref, rmsnorm_to_i8_launch,
    rmsnorm_to_i8_ref, KernelError, KernelLaunch, RMSNORM_BLOCK_THREADS, RMSNORM_SHARED_BYTES,
    ROPE_BLOCK_THREADS, ROPE_DEFAULT_THETA,
};
