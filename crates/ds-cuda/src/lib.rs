//! 전용 GPU 실행 OS 스레드 + 고정 주소 아레나 + `sm_86` 커널 팩 연동.
//!
//! - [`gpu_worker`]: 단일 OS 스레드 Primary Context 독점, `StepMeta` ABI,
//!   CUDA Graph 캡처/재생 상태 머신.
//! - [`attn_ref`]: Muse SWA 2,048 링 / Global NoPE INT8 KV 어텐션 CPU 참조/검증.
//! - [`arena`]: `GenerationArena` / `WindowKvScratch` 선할당 오프셋 계산기.
//! - [`kv_ref`]: `kv_stage.cu` KV 스트리밍·레고 KV 커널 CPU 참조.
//! - [`cubin_registry`]: 오프라인 `sm_86.cubin` 바이트 매니페스트·심볼 매핑·ELF 검증.
//! - [`driver`]: `libloading` 기반 CUDA Driver API 동적 래퍼와 RAII 자원 관리.
//! - [`fitq_weights`]: FITQ 1.0(`.fitq`) 가중치 VRAM 로더.
//! - [`fitq2_weights`]: FITQ 2.0(`fitq_manifest.json` + sharded safetensors) 공용 GPU 아레나·호스트 테이블 로더.
//! - [`fitq2_exec`]: FITQ 2.0 SM86 공용 CUDA 커널(`fitq2_sm86.cubin` 7심볼) 안전 실행 래퍼.
//! - [`muse_gpu_exec`]: FITQ Muse-Glimmer 1.5 GPU 커널 디스패치·DFlash2 드래프터.
//! - [`vision`]: Muse-Glimmer 비전 ViT 제로-VRAM 스트리밍 인코더.
//! - [`embed_ref`]: BF16 임베딩 룩업 + LM-Head GEMV + 샘플링 CPU 참조.
//! - [`pp`]: 모델 비의존 2장 멀티 GPU Pipeline Parallel 계획·경계 전송기.

pub mod attn_ref;
pub mod arena;
pub mod cublas_bf16;
pub mod cubin_dir;
pub mod cubin_registry;
pub mod dflash_weights;
pub mod driver;
pub mod embed_ref;
pub mod fitq_gpu_exec;
pub mod fitq_t3_ref;
pub mod fitq_weights;
pub mod fitq2_exec;
pub mod fitq2_weights;
pub mod hy41_weights;
pub mod hy41_engram;
pub mod hy41_exec;
pub mod hy41_dfly;
pub mod hy41_vision;
pub mod hy41_hw_profile;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod hy41_cpu_avx2;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod hy41_expert_cache;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod hy41_fast_cache;
pub mod low_vram;
pub mod gpu_profile;
pub mod gpu_worker;
mod host_pool;
pub mod kv_ref;
pub mod l2_discard;
pub mod topk_gpu;
pub mod muse_gpu_exec;
pub mod muse_slots;
pub mod ops_ref;
pub mod pp;
pub mod qwen4_batch;
pub mod qwen4_chunk_prefill;
pub mod qwen4_cublas;
pub mod qwen4_dflash;
pub mod qwen4_dflash_ref;
mod qwen4_fitq2;
mod qwen4_fitq2_prefill;
pub mod qwen4_fitq_gpu;
pub mod qwen4_fitq_ref;
pub mod qwen4_forward_ref;
pub mod qwen4_gpu_exec;
pub mod qwen4_prefill;
pub mod qwen4_qsa;
pub mod qwen4_sampling;
pub mod qwen4_slots;
pub mod qwen4_tree;
pub mod qwen4_verify;
pub mod qwen4_vision;
pub mod qwen4_weights;
pub mod vision;

/// 프리필/디코드 중 요청 취소로 정상 중단될 때 사용하는 표준 오류 문구.
pub const CANCELLED_ERR: &str = "요청이 취소되었습니다";

/// CUDA 계층 오류 문자열이 요청 취소(`CANCELLED_ERR`)인지 판정한다.
pub fn is_cancelled_err(msg: &str) -> bool {
    msg.contains(CANCELLED_ERR)
}

pub use attn_ref::{
    attn_global_nope_i8_launch, attn_global_nope_i8_ref,
    attn_global_nope_i8_splitkv_ref, attn_splitkv_launch, attn_splitkv_split_range,
    attn_swa_decode_i8_launch, attn_swa_decode_i8_ref,
    attn_swa_decode_i8_splitkv_ref, flash_attn2_key_tile_range,
    flash_attn2_prefill_bf16_launch, flash_attn2_prefill_bf16_ref, write_i8_kv_cell,
    AttnLaunch, FlashAttn2Launch, FlashAttn2PrefillConfig, GlobalNopeConfig,
    I8KvCellLayout, SplitKvLaunch, SwaDecodeConfig,
    ATTN_MAX_HEAD_DIM, ATTN_MAX_ROWS, ATTN_SHARED_BYTES, ATTN_SPLITKV_HEAD_DIM,
    ATTN_SPLITKV_MAX_GROUP, ATTN_SPLITKV_MAX_Q_HEADS, ATTN_SPLITKV_MAX_ROWS,
    ATTN_SPLITKV_MIN_KV_LEN, ATTN_SPLITKV_O_FLOATS, ATTN_SPLITKV_SCRATCH_BYTES,
    ATTN_SPLITKV_SPLITS, ATTN_SPLITKV_STATS_FLOATS, FLASH_ATTN2_BC,
    FLASH_ATTN2_BLOCK_THREADS, FLASH_ATTN2_BR, FLASH_ATTN2_DYNAMIC_SHARED_BYTES,
    FLASH_ATTN2_HEAD_DIM, FLASH_ATTN2_SHARED_BYTES, FLASH_ATTN2_WARPS, MUSE_SWA_WINDOW,
};
pub use cubin_registry::{
    parse_build_manifest, validate_cubin, CubinError, CubinRegistry, KernelId, KernelSpec,
    BUILD_MANIFEST, ELFCLASS64, ELFDATA2LSB, ELF_HEADER_MIN_LEN, ELF_MAGIC, EM_CUDA,
    KERNEL_COUNT, KERNEL_SPECS,
};
pub use driver::{
    CudaDriver, CudaError, CudaEvent, CudaFunc, CudaGraph, CudaGraphExec, CudaModule,
    CudaResult, CudaStream, DeviceBuf, PinnedBuf, StreamCaptureMode, CU_MEMHOSTALLOC_DEVICEMAP,
    CU_MEMHOSTALLOC_PORTABLE, CU_MEMHOSTALLOC_WRITECOMBINED, CU_STREAM_NON_BLOCKING,
    query_gpu_telemetry, GpuTelemetry, CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED,
    CUDA_ERROR_PEER_ACCESS_UNSUPPORTED, OPTIONAL_PEER_SYMBOLS, REQUIRED_SYMBOLS,
};
pub use pp::{
    auto_split, chunk_spans, parse_pp_devices, parse_pp_split, resolve_split, select_transport,
    PpBridge, PpEndpoint, PpPlan, PpSide, PpSplitSpec, PpStats, PpTransport, PP_STAGING_BYTES,
};
pub use l2_discard::{align_inner_128b, parse_l2_discard_env, L2Discard, L2_DISCARD_MIN_BYTES};
pub use arena::{
    AddressRange, ArenaConfig, ArenaRegions, GenerationArena, WindowKvScratchLayout, DEVICE_ALIGN,
    HOST_ALIGN, WINDOW_ROWS,
};
pub use fitq_gpu_exec::{FITQ_LOGIT_SCALE, FITQ_LOGIT_SOFTCAP, fitq_drafter_scratch_offsets};
pub use low_vram::{low_vram_budget_mib, muse_scratch_rows, out2_layout, check_vram_budget, ddtree_default_off, weight_i8_n_split, set_auto_scratch_rows, parse_g12_auto_fit, g12_fit_avail_bytes, g12_auto_fit};
pub use fitq_weights::{
    fitq2_pack_has_exact_bf16_head, is_muse_vision_tensor, muse_v2_head_is_exact_bf16,
    FitqDrafterLayer, FitqDrafterWeights, FitqProjBinding, FitqVramWeights,
    FITQ_MODE_PLAIN8, FITQ_MODE_T2, FITQ_MODE_T3, FITQ_MODE_T4,
};
pub use fitq2_exec::{
    fitq2_a8_scratch_layout, fitq2_b128_epilogue_launch, fitq2_gemv_launch, fitq2_mma_launch,
    fitq2_moe_gemv_launch, fitq2_rht_quant_launch, fitq2_select_linear_path,
    fitq2_unpack_s8_launch, Fitq2Kernels, Fitq2LaunchConfig, Fitq2LinearPath, FITQ2_CUBIN_STEM,
    FITQ2_KERNEL_SYMBOLS, SYM_B128_EPILOGUE_F32, SYM_GEMV_F32, SYM_MMA_S8_B128, SYM_MOE_GEMV_F32,
    SYM_RHT_QUANT_BF16, SYM_RHT_QUANT_F32, SYM_UNPACK_S8,
};
pub use fitq2_weights::{
    plan_gpu_slabs, resolve_a8_block_size, Fitq2ArenaIndex, Fitq2ExpertSet, Fitq2GpuArena,
    Fitq2HostEncoding, Fitq2HostTable, Fitq2HostTables, Fitq2PartPlacement, Fitq2ProjBinding,
    Fitq2SlabPlan, Fitq2SlabSummary, FITQ2_GPU_ALIGN,
};
pub use embed_ref::{
    argmax_f32_batch_launch, argmax_f32_batch_ref, argmax_f32_batch_strided_ref,
    argmax_f32_launch, argmax_f32_ref, lm_head_gemv_bf16_f32_ref, lm_head_gemv_bf16_launch,
    draft_sample_q_ref, rejection_residual_probs_ref, sample_topkp_bitset_bytes,
    sample_topkp_verify_launch, sample_topkp_verify_pq_ref, sample_topkp_verify_ref,
    sample_topkp_verify_strided_ref, token_embd_lookup_bf16_launch,
    token_embd_lookup_bf16_ref, topkp_filtered_row_ref, topkp_filtered_row_strided_ref,
    topkp_finalize_launch, TopkpFilteredRow, TopkpVerifyRefOutput,
    ARGMAX_BLOCK_THREADS, ARGMAX_SHARED_BYTES, ARGMAX_WARPS_PER_BLOCK, DRAFT_Q_BUFFER_BYTES,
    DRAFT_Q_MAX_ROWS, DRAFT_Q_PAIR_BYTES, DRAFT_Q_RNG_ROW_TAG, DRAFT_Q_TOPK_MAX_K,
    EMBED_LOOKUP_BLOCK_THREADS, EMBED_LOOKUP_SHARED_BYTES, LM_HEAD_BLOCK_THREADS,
    LM_HEAD_SHARED_BYTES, LM_HEAD_VECTOR_WIDTH, LM_HEAD_WARPS,
    SAMPLE_ACCEPTED_COUNT_SLOT, SAMPLE_OUTPUT_BYTES, SAMPLE_OUTPUT_WORDS,
    SAMPLE_TOPK_BLOCK_THREADS, SAMPLE_TOPK_MAX_BITSET_BYTES, SAMPLE_TOPK_MAX_K,
    SAMPLE_TOPK_MAX_ROWS,
};
pub use dflash_weights::{
    DflashScratchLayout, DflashShapeSpec, DflashVramWeights, DflashWeightsError,
    DFLASH_BLOCK_SIZE, DFLASH_CAPTURE_ROWS, DFLASH_CONV_DYN_DIM, DFLASH_CONV_GROUP,
    DFLASH_CONV_KERNEL, DFLASH_HEAD_DIM, DFLASH_HIDDEN_SIZE, DFLASH_INTERMEDIATE_SIZE,
    DFLASH_KV_DIM, DFLASH_LAYERS, DFLASH_MASK_TOKEN_ID, DFLASH_MAX_ROWS,
    DFLASH_NUM_KV_HEADS, DFLASH_NUM_Q_HEADS, DFLASH_Q_DIM, DFLASH_RING_CELLS,
    DFLASH_RMS_EPS, DFLASH_ROPE_THETA, DFLASH_SELECTOR_RANK, DFLASH_SELECTOR_TOP_K,
    DFLASH_SLIDING_WINDOW, DFLASH_TARGET_LAYERS, DFLASH_VOCAB_SIZE, DFLASH_VRAM_BUDGET_BYTES,
};
pub use gpu_worker::{
    GpuCommand, GpuWorkerHandle, GraphBucket, GraphState, GraphStateMachine, GraphStatus, StepMeta,
    MAX_STEP_ROWS,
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
pub use muse_gpu_exec::{
    build_layer_dispatch_trace, build_layer_dispatch_trace_with_config,
    dflash_tap_index_for_layer,
    DflashDraftProposal, DflashDraftSampling, DflashGpuState, DflashRingSnapshot,
    DflashTreeCandidates,
    build_w8a8_prefill_trace, load_default_registry, muse_flash_attn2_enabled,
    near_sparse_decode_eligible, near_sparse_decode_enabled,
    muse_prefill_w8a8_enabled, muse_split_kv_enabled, muse_split_kv_enabled_from,
    muse_w8a8_two_stream_budget_ok, muse_w8a8_two_stream_enabled,
    muse_w8a8_two_stream_enabled_from,
    muse_w8a8_prefill_eligible, muse_w8a8_prefill_eligible_for,
    muse_m32_verify_isolated_from_w8a8, qgkv_attn_gate_binding,
    qgkv_projection_bindings, TreeVerifyMeta, TreeVerifyResult,
    MUSE_TREE_VERIFY_GRAPH_ROWS, TREE_TOPK_MAX_K, TREE_TOPK_MAX_ROWS,
    TREE_TOPK_SCRATCH_BYTES, TREE_VERIFY_RESULT_BYTES, TREE_VERIFY_RESULT_WORDS,
    TREE_VERIFY_PATH_OFFSET_BYTES, TREE_VERIFY_TOKENS_OFFSET_BYTES,
    TREE_VERIFY_MAX_ACCEPTED, TREE_VERIFY_META_BYTES,
    MuseArgSpec, MuseArgType, MuseBf16Stats, MuseExecConfig,
    MuseExecError, MuseGpuExecutor, MuseGpuSession, MuseKernelId, MuseLayerBindings,
    MuseLayerDispatchTrace, MuseLayerKind, MuseLayerPlan, MuseProjBinding, MuseProjection,
    MuseStepTag, MuseStepTrace, MAX_KERNEL_ARGS, MAX_LAYER_STEPS, MUSE_GLOBAL_LAYER_OFFSET,
    MUSE_GLOBAL_LAYER_STRIDE, MUSE_HEAD_DIM, MUSE_HIDDEN_SIZE, MUSE_INTERMEDIATE_SIZE,
    MUSE_KV_CELL_BYTES, MUSE_KV_META_BYTES, MUSE_MAX_CONTEXT, MUSE_NEAR_CELLS,
    MUSE_NUM_GLOBAL_LAYERS, MUSE_NUM_LAYERS, MUSE_NUM_KV_HEADS, MUSE_NUM_Q_HEADS,
    MUSE_NUM_SWA_LAYERS, MUSE_POST_NORM_EPS, MUSE_PREFILL_BATCH_ROWS,
    MUSE_VERIFY_GRAPH_ROWS,
    MUSE_PREFILL_MIN_BATCH_TOKENS, MUSE_PREFILL_W8A8_MIN_ROWS, MUSE_PROJECTION_COUNT,
    MUSE_Q_DIM, MUSE_ROPE_THETA, MUSE_RMSNORM_EPS, MUSE_LEGACY_PREFILL_ROWS,
    MUSE_ATTN_BF16_MAX_CTX, MUSE_ATTN_BF16_SCRATCH_BYTES,
    MUSE_W8A8_MAX_WEIGHT_BYTES, MUSE_W8A8_WORKSPACE_BYTES, NVFP4_BLOCK_THREADS,
    SWIGLU_BLOCK_X, MUSE_VOCAB_SIZE, MUSE_LOGICAL_VOCAB_SIZE, MUSE_VRAM_ALIGN,
    MUSE_VRAM_BUDGET_BYTES,
};
