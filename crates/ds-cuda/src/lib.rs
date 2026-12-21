//! 전용 GPU 실행 OS 스레드 + 고정 주소 아레나 + `sm_86` 커널 팩 연동.
//!
//! - [`gpu_worker`]: 단일 OS 스레드 Primary Context 독점, `StepMeta` ABI,
//!   CUDA Graph 캡처/재생 상태 머신.
//! - [`attn_ref`]: Muse SWA 2,048 링 / Global NoPE INT8 KV 어텐션 CPU 참조/검증.
//! - [`arena`]: `GenerationArena` / `WindowKvScratch` 선할당 오프셋 계산기.
//! - [`e4m3`]: OCP E4M3 256-entry LUT 호스트 참조/검증.
//! - [`kv_ref`]: `kv_stage.cu` KV 스트리밍·레고 KV 커널 CPU 참조.
//! - [`swiglu_ref`]: Fused SwiGLU 역양자화 + NVFP4→INT8 LUT 호스트 참조/검증.
//! - [`cubin_registry`]: 오프라인 `sm_86.cubin` 바이트 매니페스트·심볼 매핑·ELF 검증.
//! - [`driver`]: `libloading` 기반 CUDA Driver API 동적 래퍼와 RAII 자원 관리.
//! - [`nano_ref`]: Phase 1-4 Nano 95B SDSA Block-Max Top-K / Fused ReLU²+Q8_1 /
//!   GDP `cp.async` 스캔 커널 CPU 참조 및 런치 계산기.
//! - [`nano_gpu_exec`]: Phase 2-2 Nano 95B 40블록 GPU 커널 디스패치 트레이스,
//!   `FarAccessPolicy::NanoZeroCopy`, CPU 오프로드 전문가 동기화 이벤트 계획.
//! - [`muse_weights`]: Phase 3 Muse `.basalt` v2 가중치 VRAM 스트리밍 로더,
//!   순수 텐서 매퍼(`MuseTensorMap`)와 `MuseVramWeights`.
//! - [`embed_ref`]: Phase 3 Muse 임베딩 룩업 + LM-Head BF16 GEMV CPU 참조 및
//!   런치 파라미터 계산기.

pub mod attn_ref;
pub mod arena;
pub mod cublas_bf16;
pub mod cublaslt_w8a8;
pub mod cubin_registry;
pub mod dflash_weights;
pub mod driver;
pub mod e4m3;
pub mod embed_ref;
pub mod fitq_gpu_exec;
pub mod fitq_weights;
pub mod gemv_ref;
pub mod gpu_worker;
pub mod kv_ref;
pub mod muse_gpu_exec;
pub mod muse_weights;
pub mod nano_gpu_exec;
pub mod nano_ref;
pub mod ops_ref;
pub mod swiglu_ref;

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
pub use cublaslt_w8a8::{
    gemm_tn_i8_ref, CublasLtError, CublasLtW8A8, CUBLASLT_LIB_LINUX, CUBLASLT_LIB_WINDOWS,
    W8A8_ALIGN,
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
    REQUIRED_SYMBOLS,
};
pub use arena::{
    AddressRange, ArenaConfig, ArenaRegions, GenerationArena, WindowKvScratchLayout, DEVICE_ALIGN,
    HOST_ALIGN, WINDOW_ROWS,
};
pub use e4m3::{build_e4m3_lut, convert_e4m3_row_lut, e4m3_to_f32, E4M3_LUT_LEN};
pub use fitq_gpu_exec::{FITQ_LOGIT_SCALE, FITQ_LOGIT_SOFTCAP, fitq_drafter_scratch_offsets};
pub use fitq_weights::{
    FitqDrafterLayer, FitqDrafterWeights, FitqProjBinding, FitqVramWeights,
    FITQ_MODE_PLAIN8, FITQ_MODE_T2, FITQ_MODE_T4,
};
pub use embed_ref::{
    argmax_f32_batch_launch, argmax_f32_batch_ref, argmax_f32_batch_strided_ref,
    argmax_f32_launch, argmax_f32_ref, lm_head_gemv_bf16_f32_ref, lm_head_gemv_bf16_launch,
    draft_sample_q_ref, lm_head_gemv_nvfp4_f32_launch, lm_head_gemv_nvfp4_f32_ref,
    rejection_residual_probs_ref, sample_topkp_bitset_bytes, sample_topkp_verify_launch,
    sample_topkp_verify_pq_ref, sample_topkp_verify_ref, sample_topkp_verify_strided_ref,
    token_embd_lookup_bf16_launch, token_embd_lookup_bf16_ref,
    token_embd_lookup_nvfp4_launch, token_embd_lookup_nvfp4_ref,
    topkp_filtered_row_ref, topkp_filtered_row_strided_ref, topkp_finalize_launch,
    TopkpFilteredRow, TopkpVerifyRefOutput,
    ARGMAX_BLOCK_THREADS, ARGMAX_SHARED_BYTES, ARGMAX_WARPS_PER_BLOCK, DRAFT_Q_BUFFER_BYTES,
    DRAFT_Q_MAX_ROWS, DRAFT_Q_PAIR_BYTES, DRAFT_Q_RNG_ROW_TAG, DRAFT_Q_TOPK_MAX_K,
    EMBED_LOOKUP_BLOCK_THREADS, EMBED_LOOKUP_SHARED_BYTES, LM_HEAD_BLOCK_THREADS,
    LM_HEAD_SHARED_BYTES, LM_HEAD_VECTOR_WIDTH, LM_HEAD_WARPS, NVFP4_EMBED_BLOCK_THREADS,
    NVFP4_EMBED_SHARED_BYTES, NVFP4_LM_HEAD_BLOCK_THREADS, NVFP4_LM_HEAD_SHARED_BYTES,
    NVFP4_LM_HEAD_WARPS_PER_BLOCK, NVFP4_LM_HEAD_X_TILE_ELEMS,
    SAMPLE_ACCEPTED_COUNT_SLOT, SAMPLE_OUTPUT_BYTES, SAMPLE_OUTPUT_WORDS,
    SAMPLE_TOPK_BLOCK_THREADS, SAMPLE_TOPK_MAX_BITSET_BYTES, SAMPLE_TOPK_MAX_K,
    SAMPLE_TOPK_MAX_ROWS,
};
pub use gemv_ref::{
    e2m1_decode_bf16_branchless, e2m1_decode_bf16_f32, mma_m16n8k16_bf16_f32_ref,
    nvfp4_gemv_m1_lut_f32_ref, nvfp4_gemv_m1_lut_ref, nvfp4_mma_m16_bf16_f32_ref,
    nvfp4_mma_m16_f32_ref, nvfp4_verify_m17_lut_f32_ref, nvfp4_verify_m17_lut_ref,
    NVFP4_GEMV_BLOCK_THREADS, NVFP4_GEMV_GROUP, NVFP4_GEMV_M1_BLOCK_THREADS,
    NVFP4_GEMV_M1_SHARED_BYTES, NVFP4_GEMV_M1_WARPS_PER_BLOCK, NVFP4_GEMV_M1_X_TILE_ELEMS,
    NVFP4_GEMV_MAX_ROWS, NVFP4_MMA_M16_BLOCK_THREADS, NVFP4_MMA_M16_MAX_ROWS,
    NVFP4_MMA_M16_OUT_ROWS, NVFP4_MMA_M16_TOKEN_BLOCKS, NVFP4_MMA_M16_WARPS,
};
pub use swiglu_ref::{
    bf16_bits_to_f32, build_e2m1_lut, e2m1_to_f32, f32_to_bf16_bits, nvfp4_dequant_ref,
    nvfp4_to_i8_lut_ref, silu_f32, swiglu_i8_dequant_bf16_ref, swiglu_i8_dequant_ref,
    ue4m3_to_f32, E2M1_LEN, NVFP4_GROUP,
};
pub use gpu_worker::{
    GpuCommand, GpuWorkerHandle, GraphBucket, GraphState, GraphStateMachine, GraphStatus, StepMeta,
    MAX_STEP_ROWS,
};
pub use nano_gpu_exec::{
    build_nano_dispatch_trace, nano_block_kind_for_layer, nano_indexer_key_vram_bytes,
    plan_nano_block, FarAccessPolicy, NanoBlockKind, NanoBlockPlan, NanoDispatchOp,
    NanoDispatchStep, NanoDispatchTrace, NanoExecError, NanoOffloadSyncPlan, NanoStreamRole,
    NanoSyncEventSpec, NanoSyncRole, NANO_EXPERTS_PER_TOK, NANO_EXPERT_INTERMEDIATE_SIZE,
    NANO_FAR_ACCESS_POLICY, NANO_GDP_DEFAULT_STREAMS, NANO_HEAD_DIM, NANO_HIDDEN_SIZE,
    NANO_INDEXER_KEY_CELL_BYTES, NANO_INDEXER_KEY_VRAM_1M_BYTES, NANO_KV_RESIDENT_DEFAULT,
    NANO_MAX_CONTEXT, NANO_MAX_TRACE_OPS, NANO_NUM_ATTENTION_HEADS, NANO_NUM_EXPERTS,
    NANO_NUM_GDP_LAYERS, NANO_NUM_LAYERS, NANO_NUM_SDSA_LAYERS, NANO_OFFLOAD_MAX_THREADS,
    NANO_PINNED_MOE_RING_BYTES, NANO_RELU2_CLAMP, NANO_RMS_EPS, NANO_SDSA_DEFAULT_TOPK,
    NANO_SDSA_OFFSET, NANO_SDSA_STRIDE, NANO_SYNC_EVENT_SLOTS,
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
pub use muse_gpu_exec::{
    build_layer_dispatch_trace, build_layer_dispatch_trace_with_config,
    dflash_tap_index_for_layer,
    DflashDraftProposal, DflashDraftSampling, DflashGpuState, DflashTreeCandidates,
    build_w8a8_prefill_trace, load_default_registry, muse_flash_attn2_enabled,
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
    SWIGLU_BLOCK_X,};
pub use dflash_weights::{
    DflashGlobalBindings, DflashLayerBindings, DflashLayerRegions, DflashNvFp4Binding,
    DflashScratchLayout, DflashShapeSpec, DflashTensorMap, DflashTensorRegion,
    DflashTensorStorage, DflashVramWeights, DflashWeightRole, DflashWeightsError,
    DFLASH_BLOCK_SIZE, DFLASH_CAPTURE_ROWS, DFLASH_CONV_DYN_DIM, DFLASH_CONV_GROUP,
    DFLASH_CONV_KERNEL, DFLASH_HEAD_DIM, DFLASH_HIDDEN_SIZE, DFLASH_INTERMEDIATE_SIZE,
    DFLASH_KV_DIM, DFLASH_LAYERS, DFLASH_MASK_TOKEN_ID, DFLASH_MAX_ROWS,
    DFLASH_NUM_KV_HEADS, DFLASH_NUM_Q_HEADS, DFLASH_Q_DIM, DFLASH_RING_CELLS,
    DFLASH_RMS_EPS, DFLASH_ROPE_THETA, DFLASH_SELECTOR_RANK, DFLASH_SELECTOR_TOP_K,
    DFLASH_SLIDING_WINDOW, DFLASH_TARGET_LAYERS, DFLASH_VOCAB_SIZE, DFLASH_VRAM_BUDGET_BYTES,
};
pub use muse_weights::{
    MuseLayerTensors, MuseShapeSpec, MuseTensorMap, MuseTensorRegion, MuseTensorStorage,
    MuseVramWeights, MuseWeightRole, MuseWeightsError, MUSE_ATTN_Q_HEADS,
    MUSE_LOGICAL_VOCAB_SIZE, MUSE_SCALE_TILE_GROUPS, MUSE_SCALE_TILE_ROWS, MUSE_VOCAB_SIZE,
    MUSE_VRAM_ALIGN, MUSE_VRAM_BUDGET_BYTES, MUSE_VRAM_BUDGET_MIB, MUSE_WEIGHT_GROUP_SIZE,
};
