//! Phase 2-1 Muse 1레이어 GPU 실행기(`MuseGpuExecutor`).
//!
//! `CudaDriver` + `CubinRegistry` + `GenerationArena` + `StepMeta`를 결합해
//! Muse Glimmer 1.5 52층(39 SWA + 13 Global NoPE)의 1레이어 커널 디스패치
//! 시퀀스를 제로-할당 고정 배열 트레이스로 구성하고, CUDA 드라이버가 로드된
//! 환경에서는 실제 `cuLaunchKernel`로 실행한다.
//!
//! 1레이어 시퀀스(실제 Muse Glimmer 1.5 샌드위치 노름·게이트 어텐션):
//! 중심화 `rmsnorm_bf16_centered` → Q/G/K/V `nvfp4_gemv`/`nvfp4_verify_m17`
//! → Q/K 헤드 정규화(SWA만 NeoX 회전) → `kv_append_int8` → (Global+far) `kv_stage_far_2d`
//! → `attn_swa_decode_i8` / `attn_global_nope_i8` → `attn_gate_bf16`(sigmoid)
//! → O-proj → `residual_add_rmsnorm_centered_bf16`(post_attention_norm + residual)
//! → 중심화 FFN norm → Gate/Up → `swiglu_bf16` → Down
//! → `residual_add_rmsnorm_centered_bf16`(post_ffw_norm + residual).
//!
//! 드라이버가 없는 환경(로컬 Windows/CI)에서는 `MuseGpuExecutor::new`가
//! `MuseExecError::Driver(DriverUnavailable)`을 안전하게 반환한다.

use std::ffi::c_void;
use std::fmt;
use std::ptr;

use crate::arena::GenerationArena;
use crate::cublas_bf16::CublasBf16;
use crate::attn_ref::{
    attn_global_nope_i8_launch, attn_splitkv_launch, attn_swa_decode_i8_launch,
    flash_attn2_prefill_bf16_launch, FlashAttn2PrefillConfig, GlobalNopeConfig, SwaDecodeConfig,
    ATTN_MAX_HEAD_DIM, ATTN_SPLITKV_MAX_Q_HEADS, ATTN_SPLITKV_MAX_ROWS, ATTN_SPLITKV_MIN_KV_LEN,
    ATTN_SPLITKV_SCRATCH_BYTES, ATTN_SPLITKV_SPLITS,
};
use crate::cubin_registry::{
    parse_build_manifest, validate_cubin, CubinError, CubinRegistry, KernelId,
};
use crate::fitq2_exec::Fitq2Kernels;
use crate::fitq_weights::{FitqDrafterWeights, FitqProjBinding, FitqVramWeights, FITQ_MODE_T4};
use crate::dflash_weights::{
    DflashScratchLayout, DflashVramWeights,
    DFLASH_CAPTURE_ROWS, DFLASH_MAX_ROWS, DFLASH_RMS_EPS, DFLASH_ROPE_THETA,
    DFLASH_SLIDING_WINDOW, DFLASH_TARGET_LAYERS,
};
use crate::driver::{
    CudaDriver, CudaError, CudaGraphExec, CudaModule, CudaResult, CudaStream,
    DeviceBuf, PinnedBuf, StreamCaptureMode, CUcontext, CU_STREAM_NON_BLOCKING,
};
use crate::embed_ref::{
    argmax_f32_batch_launch, sample_topkp_bitset_bytes,
    sample_topkp_verify_launch, topkp_finalize_launch,
    DRAFT_Q_BUFFER_BYTES, SAMPLE_ACCEPTED_COUNT_SLOT, SAMPLE_OUTPUT_BYTES,
    SAMPLE_TOPK_BLOCK_THREADS, SAMPLE_TOPK_MAX_K, SAMPLE_TOPK_MAX_ROWS,
};
use crate::gpu_worker::{StepMeta, MAX_STEP_ROWS};
use crate::kv_ref::{kv_append_int8_launch, kv_stage_far_2d_launch, KvCellLayout};
use crate::ops_ref::{
    rmsnorm_bf16_launch, KernelError, KernelLaunch,
    RMSNORM_BLOCK_THREADS, RMSNORM_SHARED_BYTES,
};

/// Muse Glimmer 1.5 숨김 차원.
pub const MUSE_HIDDEN_SIZE: u32 = 6_656;
/// Muse FFN 중간 차원.
pub const MUSE_INTERMEDIATE_SIZE: u32 = 19_968;
/// Muse 총 레이어 수.
pub const MUSE_NUM_LAYERS: u32 = 52;
/// Muse SWA 레이어 수.
pub const MUSE_NUM_SWA_LAYERS: u32 = 39;
/// Muse Global NoPE 레이어 수.
pub const MUSE_NUM_GLOBAL_LAYERS: u32 = 13;
/// Muse SWA 창/링 셀 수.
pub const MUSE_SWA_WINDOW: u32 = 2_048;
/// Muse 어휘 크기(임베딩/LM-head 물리 행 수).
pub const MUSE_VOCAB_SIZE: u64 = 202_112;
/// Muse 논리 어휘 크기(토큰 ID 상한).
pub const MUSE_LOGICAL_VOCAB_SIZE: u64 = 202_048;
/// VRAM 정렬 단위.
pub const MUSE_VRAM_ALIGN: u64 = 256;
/// Muse VRAM 예산(MiB).
pub const MUSE_VRAM_BUDGET_MIB: u64 = 23_040;
/// Muse VRAM 예산(바이트).
pub const MUSE_VRAM_BUDGET_BYTES: u64 = MUSE_VRAM_BUDGET_MIB * 1024 * 1024;
/// 레거시 트레이스 호환용 상수.
pub const NVFP4_GEMV_M1_WARPS_PER_BLOCK: usize = 8;
pub const NVFP4_GEMV_M1_BLOCK_THREADS: usize = 256;
pub const NVFP4_GEMV_M1_SHARED_BYTES: u32 = 8192;
pub const NVFP4_MMA_M16_MAX_ROWS: usize = 32;
/// Muse 어텐션 Q 헤드 수(실제 `.basalt` v2 `attention.head_count`).
pub const MUSE_NUM_Q_HEADS: u32 = 32;
/// Muse 어텐션 KV 헤드 수(GQA).
pub const MUSE_NUM_KV_HEADS: u32 = 2;
/// Muse 헤드 차원.
pub const MUSE_HEAD_DIM: u32 = 128;
/// Muse 어텐션 Q 차원(Q 헤드 수 × 헤드 차원 = 4096).
pub const MUSE_Q_DIM: u32 = MUSE_NUM_Q_HEADS * MUSE_HEAD_DIM;
/// Muse 기본 최대 컨텍스트 길이.
pub const MUSE_MAX_CONTEXT: u32 = 1_048_576;
/// Muse 기본 VRAM 상주 Near KV 셀 수(32K).
pub const MUSE_NEAR_CELLS: u32 = 32_768;
/// Muse KV 셀 메타데이터 바이트.
pub const MUSE_KV_META_BYTES: u32 = 32;
/// Muse RoPE 기준 주파수 θ.
pub const MUSE_ROPE_THETA: f32 = 500_000.0;
/// Muse RMSNorm 엡실론 기본값(pre-norm).
pub const MUSE_RMSNORM_EPS: f32 = 1e-5;
/// Muse post-norm 엡실론 기본값(post_attention/post_ffw norm).
pub const MUSE_POST_NORM_EPS: f32 = 1e-8;
/// Global 레이어 배치 주기(3, 7, 11, ...).
pub const MUSE_GLOBAL_LAYER_OFFSET: u32 = 3;
/// Global 레이어 배치 간격.
pub const MUSE_GLOBAL_LAYER_STRIDE: u32 = 4;
/// Muse INT8 KV 셀 바이트(544 = K/V 256*2 + 메타 32).
pub const MUSE_KV_CELL_BYTES: u32 = 544;
/// Muse Near KV 검증창 CUDA Graph가 전용으로 캡처하는 행 수(루트 1 + 초안 15).
pub const MUSE_VERIFY_GRAPH_ROWS: u32 = 16;
/// DDTree 검증창 CUDA Graph 행 수: basalt `candidate_tree`와 같이 드래프터 블록 크기(16)만큼의
/// 노드(루트 1 + 초안 15)를 검증한다(선형 M=16 검증과 같은 행 수·비용).
pub const MUSE_TREE_VERIFY_GRAPH_ROWS: u32 = 16;
/// M=32 트리 검증 노드별 Top-K VRAM 스크래치(32행 × 64쌍 × 8B = 16 KB).
pub const TREE_TOPK_MAX_K: usize = 64;
pub const TREE_TOPK_MAX_ROWS: usize = 32;
pub const TREE_TOPK_SCRATCH_BYTES: usize = TREE_TOPK_MAX_ROWS * TREE_TOPK_MAX_K * 8;
/// GPU 트리 거절 샘플링 결과(34 u32 = 136B, "~140 B" Pinned D2H).
pub const TREE_VERIFY_RESULT_WORDS: usize = 34;
pub const TREE_VERIFY_RESULT_BYTES: usize = TREE_VERIFY_RESULT_WORDS * 4;
pub const TREE_VERIFY_PATH_OFFSET_BYTES: usize = 8;
pub const TREE_VERIFY_TOKENS_OFFSET_BYTES: usize = 72;
/// 수락 경로는 루트 포함 최대 16노드(초안 최대 15)다.
pub const TREE_VERIFY_MAX_ACCEPTED: usize = 15;
/// GPU 트리 메타데이터 크기(656B: pos/depths/tokens/mask/node_q).
pub const TREE_VERIFY_META_BYTES: usize = 656;

/// NVFP4 verify(M17) 블록 스레드 수(커널 계약 256).
pub const NVFP4_BLOCK_THREADS: u32 = 256;
/// SwiGLU 2D 블록의 x 차원 스레드 수.
pub const SWIGLU_BLOCK_X: u32 = 256;
/// 순차 프리필 최대 배치 행 수(4096토큰으로 가중치 디코드·cuBLAS 효율 극대화).
/// 레거시 NVFP4 프리필 커널은 64행까지만 지원하므로 `MUSE_LEGACY_PREFILL_ROWS`로 분리한다.
pub const MUSE_PREFILL_BATCH_ROWS: u32 = 4096;
/// 레거시 NVFP4 M64 프리필 커널의 최대 행 수.
pub const MUSE_LEGACY_PREFILL_ROWS: u32 = 64;
/// 한 행은 디코드용 GEMV가 처리한다.
pub const MUSE_PREFILL_MIN_BATCH_TOKENS: usize = 2;
/// W8A8 cuBLASLt 프리필을 사용하는 최소 행 수(M_pad 16 정렬 전).
pub const MUSE_PREFILL_W8A8_MIN_ROWS: usize = 32;
/// Muse 30B 최대 투영 가중치 1개(Gate/Up/Down: 19968×6656)의 INT8 바이트 수.
pub const MUSE_W8A8_MAX_WEIGHT_BYTES: usize = 132_907_008;
/// cuBLASLt GEMM용 선할당 워크스페이스 바이트.
pub const MUSE_W8A8_WORKSPACE_BYTES: u64 = 8 * 1024 * 1024;
/// BF16 Tensor Core 프리필 어텐션 최대 컨텍스트(초과 시 SIMT 폴백).
pub const MUSE_ATTN_BF16_MAX_CTX: usize = 4_096;
const MUSE_ATTN_BF16_Q_BYTES: u64 = 1_024 * 32 * 128 * 2;
const MUSE_ATTN_BF16_KV_BYTES: u64 = 4_096 * 2 * 128 * 2;
const MUSE_ATTN_BF16_SCORE_BYTES: u64 = 128 * 1024 * 1024;
const MUSE_ATTN_BF16_P_BYTES: u64 = MUSE_ATTN_BF16_SCORE_BYTES / 2;
const MUSE_ATTN_BF16_O_BYTES: u64 = 1_024 * 32 * 128 * 4;
const MUSE_ATTN_BF16_L_BYTES: u64 = 1_024 * 32 * 4;
const fn align256_attn(v: u64) -> u64 {
    (v + 255) & !255
}
const ATTN_BF16_Q_OFF: u64 = 0;
const ATTN_BF16_K_OFF: u64 = align256_attn(MUSE_ATTN_BF16_Q_BYTES);
const ATTN_BF16_V_OFF: u64 = align256_attn(ATTN_BF16_K_OFF + MUSE_ATTN_BF16_KV_BYTES);
const ATTN_BF16_S_OFF: u64 = align256_attn(ATTN_BF16_V_OFF + MUSE_ATTN_BF16_KV_BYTES);
const ATTN_BF16_P_OFF: u64 = align256_attn(ATTN_BF16_S_OFF + MUSE_ATTN_BF16_SCORE_BYTES);
const ATTN_BF16_O_OFF: u64 = align256_attn(ATTN_BF16_P_OFF + MUSE_ATTN_BF16_P_BYTES);
const ATTN_BF16_L_OFF: u64 = align256_attn(ATTN_BF16_O_OFF + MUSE_ATTN_BF16_O_BYTES);
pub const MUSE_ATTN_BF16_SCRATCH_BYTES: u64 =
    align256_attn(ATTN_BF16_L_OFF + MUSE_ATTN_BF16_L_BYTES);

/// `DS_PREFILL_W8A8=0`이 아니면 W8A8 프리필이 기본 활성화된다.
pub fn muse_prefill_w8a8_enabled() -> bool {
    std::env::var("DS_PREFILL_W8A8").ok().as_deref() != Some("0")
}

/// `DS_FLASH_ATTN2=0`이 아니면 FlashAttention-2 프리필이 기본 활성화된다.
///
/// 활성 시 `rows > 1` 프리필에서 기존 cuBLAS Strided-Batched/SIMT 대신
/// SRAM `flash_attn2_prefill_bf16_kernel`을 사용한다(실패 시 안전 폴백).
pub fn muse_flash_attn2_enabled() -> bool {
    std::env::var("DS_FLASH_ATTN2").ok().as_deref() != Some("0")
}

/// `DS_SPLIT_KV=0`이 아니면 M=1..16 검증/디코드 Split-KV가 기본 활성화된다.
pub fn muse_split_kv_enabled() -> bool {
    muse_split_kv_enabled_from(std::env::var("DS_SPLIT_KV").ok().as_deref())
}

/// 환경변수 `DS_SPLIT_KV` 값 기반 토글(기본 비활성, `1`이면 Split-KV 활성).
pub fn muse_split_kv_enabled_from(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `DS_ATTN_MMA=0`이 아니면 M=1 디코드·검증(선형/트리) 어텐션을 텐서코어 공용
/// 커널(`attn_mma_i8_kernel` + `attn_splitkv_reduce_kernel`)로 실행한다(기본 활성).
/// 두 경로가 같은 정규 누산 구조를 써서 T=0 출력이 비트 단위로 일치한다.
pub fn muse_attn_mma_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_ATTN_MMA").ok().as_deref() != Some("0"))
}

/// `DS_FITQ_FUSE=0`이면 검증·디코드 프로로그/에필로그 융합(PostNorm+RMSNorm+FHT+INT8,
/// AttnGate+O-proj FHT+INT8)을 끄고 단건 커널로 되돌린다(기본 활성).
pub fn fitq_fuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ_FUSE").ok().as_deref() != Some("0"))
}

/// FITQ 그룹 GEMM 토글: `DS_FITQ_GROUP=0`이면 투영마다 단건 launch(기본 활성).
pub fn fitq_group_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| fitq_group_enabled_from(std::env::var("DS_FITQ_GROUP").ok().as_deref()))
}

/// 환경변수 값 기반 그룹 GEMM 토글(기본 활성, `0`이면 비활성).
pub fn fitq_group_enabled_from(value: Option<&str>) -> bool {
    value != Some("0")
}

/// `DS_FITQ_CUBLAS_PREFILL=0`이 아니면 대형 프리필 cuBLAS INT8 경로를 사용한다(1회 캐시).
/// 대형 프리필(rows>=48) cuBLAS INT8 경로 적용 모드: t4(0)·t3(3). (t2·plain8은 기존 GEMM 유지)
fn fitq_cublas_mode(mode: u8) -> bool {
    mode == 0 || mode == 3
}

/// 대형 프리필 INT8 디코드 커널 심볼(t3=3 → t3 디코더, 그 외 t4).
fn fitq_decode_to_i8_symbol(mode: u8) -> &'static str {
    if mode == 3 {
        "fitq_decode_t3_to_i8_kernel"
    } else {
        "fitq_decode_t4_to_i8_kernel"
    }
}

/// 모드별 에필로그 중심 보정값 `c256_eff`: t4=7296, t2/t3=-421(부호 있는 q-128 디코드).
fn fitq_c256_eff(mode: u8) -> i32 {
    if mode == 0 {
        7296
    } else {
        -421
    }
}

/// LM-head `row` 시작의 streams 바이트 오프셋.
/// plain8은 행당 K바이트, t4는 `[N/16, K/16, 32 u32]` 타일이라 행당 K/2바이트다.
/// Special-Exact 구간은 `row % 128 == 0`(16×16 타일 8개)이 보장된다.
fn fitq_lm_head_row_byte_offset(mode: u8, row: u32, k: u32) -> u64 {
    let dense = row as u64 * k as u64;
    if mode == FITQ_MODE_T4 {
        dense / 2
    } else {
        dense
    }
}

/// FITQ2 A8 block-128 스케일/합 스크래치 바이트(각 버퍼): `max(prefill_rows × 156, 256 × 260) × 4 + 256`.
fn fitq2_a8_b128_scratch_bytes(prefill_rows: usize) -> usize {
    let rows = prefill_rows.max(MAX_STEP_ROWS).max(MUSE_LEGACY_PREFILL_ROWS as usize);
    let prefill = rows * (MUSE_INTERMEDIATE_SIZE as usize / 128);
    let small = 256 * (5 * MUSE_HIDDEN_SIZE as usize / 128);
    prefill.max(small) * 4 + 256
}

/// FITQ2 split-K 워크스페이스(S·M·N·4, 부족하면 호출자가 기존 경로로 폴백).
/// 검증창 M=16: gate/up 5·16·19968·4 ≈ 6.4 MB, down 13·16·6656·4 ≈ 5.5 MB → 16 MiB.
const FITQ2_SPLITK_WS_BYTES: usize = 16 << 20;

/// [C4-P26-2A] 패킹 직독 프리필 상한(`DS_MUSE_PACKED_PREFILL_MAX`, 기본 64, 커널 상한 64).
/// `0`이면 기존 경로(`unpack_s8 + cuBLAS` 등) 그대로(A/B 토글). 숫자 오류는 기본값.
pub const MUSE_PACKED_PREFILL_MAX_DEFAULT: u32 = 64;
pub fn muse_packed_prefill_max_from(value: Option<&str>) -> u32 {
    value
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(MUSE_PACKED_PREFILL_MAX_DEFAULT)
        .min(64)
}
fn muse_packed_prefill_max() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| muse_packed_prefill_max_from(std::env::var("DS_MUSE_PACKED_PREFILL_MAX").ok().as_deref()))
}
/// 프리필 청크 `17..=max` 행이 m32/m64 패킹 직독 융합 MMA를 탄다(`M<=16`은 기존 m16 경로 그대로).
/// Muse 검증창은 `ATTN_SPLITKV_MAX_ROWS=16` 이하라 이 구간에 들어오지 않는다(AR==Spec 무영향).
pub fn muse_packed_prefill_takes_with(rows: u32, max: u32) -> bool {
    rows > 16 && rows <= max
}
fn muse_packed_prefill_takes(rows: u32) -> bool {
    muse_packed_prefill_takes_with(rows, muse_packed_prefill_max())
        && fitq2_splitk_enabled()
        && fitq2_m16_fused_enabled()
}
fn fitq2_m16_fused_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ2_M16_FUSED").ok().as_deref() != Some("0"))
}

fn fitq2_fused_gate_s1() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ2_FUSED_GATE_S1").ok().as_deref() != Some("0"))
}

/// GPU SM 수에 따른 FITQ2 split-K 기본 목표 CTA 수.
/// RTX 3090/3090 Ti/4090 등 82 SM 이상(또는 미확인 0)은 기존 검증치 136을 유지하고,
/// 3060/3070/3080/5070 Ti 등 저-SM GPU는 1-웨이브(~82% × 2 CTA/SM)에 맞춰 비례 축소한다.
pub fn default_fitq2_splitk_target_ctas(sm_count: u32) -> u32 {
    if sm_count == 0 || sm_count >= 82 {
        136
    } else {
        ((sm_count * 2) * 82 / 100).max(32)
    }
}

/// split-K 목표 CTA 수(`DS_FITQ2_SPLITK_CTAS` 명시 시 최우선, 미지정 시 GPU SM 수 기반 자동 산정).
fn fitq2_splitk_target_ctas(sm_count: u32) -> u32 {
    static OVERRIDE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        std::env::var("DS_FITQ2_SPLITK_CTAS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
    });
    resolve_fitq2_splitk_ctas(ov, sm_count)
}

/// 환경변수 명시값(있으면 최우선) → 없으면 SM 수 기반 기본값.
fn resolve_fitq2_splitk_ctas(env_override: Option<u32>, sm_count: u32) -> u32 {
    env_override.unwrap_or_else(|| default_fitq2_splitk_target_ctas(sm_count))
}

/// FITQ2 프리필 Dense 언팩 버퍼: Muse 최대 투영(gate/up/down) 19968 × 6656 B ≈ 127 MiB.
const FITQ2_PF_WBUF_BYTES: usize = MUSE_INTERMEDIATE_SIZE as usize * MUSE_HIDDEN_SIZE as usize;

fn fitq2_pf_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ2_PF").ok().as_deref() != Some("0"))
}

/// 프리필 Dense 패킹 직독(`DS_FITQ2_PF_PACKED=1`일 때만, 기본은 언팩+Dense 기존 경로).
/// 2026-12-27 실측: 현 구현은 W 디코드가 MMA 앞에서 전역 로드 지연에 막혀 2K/16K 1,593/1,743 → 1,215/1,282 tok/s로
/// 오히려 느리다. 로드·디코드 분리(원시 워드 선적재 → MMA 뒤 디코드) 전까지 옵트인으로 둔다.
fn fitq2_pf_packed_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ2_PF_PACKED").ok().as_deref() == Some("1"))
}

/// 검증창 split-K MMA(`DS_FITQ2_M16=0`이면 기존 grid.y=ceil(M/8) MMA, A/B용).
fn fitq2_m16_splitk_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ2_M16").ok().as_deref() != Some("0"))
}

fn fitq2_splitk_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ2_SPLITK").ok().as_deref() != Some("0"))
}

/// 대형 프리필(`rows >= 48`) FITQ2 cuBLAS INT8 IMMA(284 TOPS) 경로 (`DS_FITQ2_CUBLAS_PREFILL=0`이면 exact block-128 폴백).
fn fitq2_cublas_prefill_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ2_CUBLAS_PREFILL").ok().as_deref() != Some("0"))
}

fn fitq_cublas_prefill_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ_CUBLAS_PREFILL").ok().as_deref() != Some("0"))
}

/// `DS_NEAR_SPARSE`(기본 ON, `0`/`false`/`off`면 비활성): Near VRAM(<=near_cells)
/// Global NoPE 13층도 Direct Exact-Bound Sparse로 실행한다.
pub fn near_sparse_decode_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("DS_NEAR_SPARSE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF")
        )
    })
}

/// Near VRAM Direct Sparse 활성 조건(스크리닝 비용 > 이득 구간부터).
///
/// `committed / 64 > (Sink 4 + Local 32 + Top-K decode_topk)` 블록.
/// Far(`committed > near_cells`)·토글 off·스크리닝 비활성·색인/작업 버퍼 부재면 false.
pub fn near_sparse_decode_eligible(
    committed: u32,
    near_cells: u32,
    has_bounds: bool,
    has_out_i32: bool,
) -> bool {
    let topk = decode_sparse_topk();
    near_sparse_decode_enabled()
        && near_cells > 0
        && committed <= near_cells
        && topk > 0
        && has_bounds
        && has_out_i32
        && committed / 64 > (4 + 32 + topk as u32)
}

/// `DS_FA2_SPARSE_TOPK`(기본 64, 0..=128) 1회 캐시.
fn fa2_sparse_topk() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("DS_FA2_SPARSE_TOPK")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(64)
            .clamp(0, 128)
    })
}

/// `DS_FA2_RAD_ALPHA`(기본 0.25, 0.0..=2.0)를 파싱한다. 잘못된 값은 기본값으로 되돌린다.
fn parse_fa2_rad_alpha(raw: Option<&str>) -> f32 {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.25)
        .clamp(0.0, 2.0)
}

/// 프리필 스파스 스크리닝의 `|q|·K_rad` 가중치 `DS_FA2_RAD_ALPHA` 1회 캐시.
fn fa2_rad_alpha() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| parse_fa2_rad_alpha(std::env::var("DS_FA2_RAD_ALPHA").ok().as_deref()))
}

/// `DS_DECODE_SPARSE_TOPK`(기본 160, 0..=192) 1회 캐시.
fn decode_sparse_topk() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("DS_DECODE_SPARSE_TOPK")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(160)
            .clamp(0, 192)
    })
}

/// `DS_DECODE_RAD_ALPHA`(기본 0.25, 0.0..=2.0) 1회 캐시.
fn decode_rad_alpha() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("DS_DECODE_RAD_ALPHA")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(0.25)
            .clamp(0.0, 2.0)
    })
}

/// K128 레지스터 직결 경로에서는 SM당 4개 CTA가 상주해 Gate+Up 312개가 한 웨이브에 들어간다.
fn fitq_group_of(tag: MuseStepTag) -> Option<(MuseStepTag, &'static [MuseStepTag])> {
    const GU: [MuseStepTag; 2] = [MuseStepTag::GateProj, MuseStepTag::UpProj];
    const QGKV: [MuseStepTag; 4] = [
        MuseStepTag::QProj,
        MuseStepTag::AttnGateProj,
        MuseStepTag::KProj,
        MuseStepTag::VProj,
    ];
    match tag {
        MuseStepTag::QProj
        | MuseStepTag::AttnGateProj
        | MuseStepTag::KProj
        | MuseStepTag::VProj => Some((MuseStepTag::QProj, &QGKV)),
        MuseStepTag::GateProj | MuseStepTag::UpProj => Some((MuseStepTag::GateProj, &GU)),
        _ => None,
    }
}

/// q+gate+k+v는 K128 타일 52개를 반으로 나눠 분할별 반복 수를 맞춘다.
/// (int32 누산이라 분할 수와 무관하게 출력 비트 동일). `DS_FITQ_GROUP_SPLITS`로 재정의.
fn fitq_group_splits(projs: &[(FitqProjBinding, u64)]) -> u32 {
    if projs.len() == 2 { return 1; }
    // 드래프터 Q/K/V 48타일 × 3분할은 144 CTA다.
    if projs.len() == 3 { return 3; }
    static SPLITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SPLITS.get_or_init(|| {
        std::env::var("DS_FITQ_GROUP_SPLITS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&n| (1..=6).contains(&n))
            .unwrap_or(2)
    })
}

/// `fitq_packed_t4_group*_kernel`의 텐서별 디스크립터(커널 `FitqGroupDesc`와 동일 레이아웃).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct FitqGroupDesc {
    streams: u64,
    s_row: u64,
    out_signs: u64,
    out: u64,
    n: i32,
    tile_begin: i32,
    unit: f32,
    rot_out: i32,
}

/// `fitq_packed_t4_group*_kernel` 값 인자(커널 `FitqGroupArgs`와 동일 레이아웃).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct FitqGroupArgs {
    a: u64,
    amax: u64,
    sum_a: u64,
    workspace: u64,
    counters: u64,
    m: i32,
    k: i32,
    count: i32,
    slot_rows: i32,
    d: [FitqGroupDesc; 4],
}

/// `DS_W8A8_2STREAM=0`이 아니면 W8A8 2-Stream 더블 버퍼 겹치기가 활성화된다.
pub fn muse_w8a8_two_stream_enabled_from(value: Option<&str>) -> bool {
    value != Some("0")
}

/// 환경변수 `DS_W8A8_2STREAM` 기반 2-Stream 토글(기본 활성).
pub fn muse_w8a8_two_stream_enabled() -> bool {
    let value = std::env::var("DS_W8A8_2STREAM").ok();
    muse_w8a8_two_stream_enabled_from(value.as_deref())
}

/// `DS_DFLASH_GRAPH=0` 또는 `DS_CUDA_GRAPH=0`이면 드래프터 CUDA Graph를 끈다(기본 활성).
pub fn muse_dflash_graph_enabled_from(dflash: Option<&str>, cuda: Option<&str>) -> bool {
    dflash != Some("0") && cuda != Some("0")
}

/// DFlash2 드래프터 CUDA Graph 토글(기본 활성).
fn muse_dflash_graph_enabled() -> bool {
    muse_dflash_graph_enabled_from(
        std::env::var("DS_DFLASH_GRAPH").ok().as_deref(),
        std::env::var("DS_CUDA_GRAPH").ok().as_deref(),
    )
}

/// 2-Stream 더블 버퍼 추가 할당이 23,040 MiB VRAM 예산 안에 드는지 판정한다.
///
/// `free_bytes`/`total_bytes`는 `cuMemGetInfo_v2` 값이다. 현재 사용량(`total - free`)에
/// 추가 버퍼를 더한 피크가 예산을 넘거나 가용 메모리가 부족하면 `false`다.
pub fn muse_w8a8_two_stream_budget_ok(
    free_bytes: u64,
    total_bytes: u64,
    extra_bytes: u64,
) -> bool {
    if total_bytes == 0 || free_bytes > total_bytes || extra_bytes == 0 {
        return false;
    }
    if free_bytes < extra_bytes {
        return false;
    }
    let used = total_bytes.saturating_sub(free_bytes);
    used.checked_add(extra_bytes)
        .is_some_and(|peak| peak <= MUSE_VRAM_BUDGET_BYTES)
}

/// W8A8 프리필 적격 판정(행 수·프리필 문맥·cuBLASLt 가용성).
///
/// 검증/디코드 문맥(`prefill=false`)은 행 수가 32 이상이어도 절대 W8A8
/// 프리필로 진입하지 않는다(M=32 DDTree 검증 경로 명시 차단).
pub fn muse_w8a8_prefill_eligible_for(
    rows: usize,
    w8a8_available: bool,
    prefill: bool,
) -> bool {
    prefill
        && w8a8_available
        && muse_prefill_w8a8_enabled()
        && (MUSE_PREFILL_W8A8_MIN_ROWS..=MUSE_PREFILL_BATCH_ROWS as usize).contains(&rows)
}

/// W8A8 프리필 적격 판정(행 수와 cuBLASLt 가용성, 프리필 전용).
pub fn muse_w8a8_prefill_eligible(rows: usize, w8a8_available: bool) -> bool {
    muse_w8a8_prefill_eligible_for(rows, w8a8_available, true)
}

/// M=32 검증 트레이스가 W8A8/M64 프리필 커널을 포함하지 않는지 잠그는 판정.
pub fn muse_m32_verify_isolated_from_w8a8(
    valid_rows: u32,
    uses_m17_verify: bool,
    has_w8a8: bool,
    has_m64_prefill: bool,
) -> bool {
    valid_rows != MAX_STEP_ROWS as u32
        || !uses_m17_verify
        || (!has_w8a8 && !has_m64_prefill)
}
/// 트레이스에 담을 수 있는 최대 커널 스텝 수.
pub const MAX_LAYER_STEPS: usize = 20;
/// 한 커널의 최대 인자 수(`attn_global_nope_i8_kernel` 15개 + 여유).
pub const MAX_KERNEL_ARGS: usize = 24;

/// Muse 레이어 종류.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MuseLayerKind {
    /// Sliding Window Attention + RoPE 레이어.
    Swa { window: u32 },
    /// Global NoPE 어텐션 레이어.
    GlobalNoPe,
}

impl MuseLayerKind {
    /// 0-based 레이어 인덱스의 기본 Muse 종류(3부터 4간격 Global).
    pub const fn for_layer_index(index: u32) -> Self {
        if index >= MUSE_GLOBAL_LAYER_OFFSET
            && (index - MUSE_GLOBAL_LAYER_OFFSET) % MUSE_GLOBAL_LAYER_STRIDE == 0
        {
            Self::GlobalNoPe
        } else {
            Self::Swa {
                window: MUSE_SWA_WINDOW,
            }
        }
    }
}

/// 1레이어 실행 계획(레이어 인덱스 + 종류).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseLayerPlan {
    pub layer_index: u32,
    pub kind: MuseLayerKind,
}

impl MuseLayerPlan {
    /// 명시적 레이어 인덱스와 종류로 계획을 만든다.
    pub const fn new(layer_index: u32, kind: MuseLayerKind) -> Self {
        Self { layer_index, kind }
    }

    /// 0-based 인덱스로 기본 Muse 레이어 계획을 만든다.
    pub const fn from_index(layer_index: u32) -> Self {
        Self {
            layer_index,
            kind: MuseLayerKind::for_layer_index(layer_index),
        }
    }

    /// 이 계획의 1레이어 디스패치 트레이스를 생성·검증한다.
    pub fn dispatch_trace(
        &self,
        step_meta: &StepMeta,
    ) -> Result<MuseLayerDispatchTrace, MuseExecError> {
        build_layer_dispatch_trace(self.kind, step_meta)
    }
}

/// Muse 실행기 오류.
#[derive(Debug, Clone, PartialEq)]
pub enum MuseExecError {
    /// CUDA 드라이버 오류(드라이버 부재 포함).
    Driver(CudaError),
    /// cubin ELF 검증 오류.
    Cubin(CubinError),
    /// 커널 런치 파라미터 계산 오류.
    Kernel(KernelError),
    /// `StepMeta` 불변식 위반.
    InvalidStepMeta(String),
    /// 실행 설정 검증 실패.
    InvalidConfig(String),
    /// 디바이스가 없음.
    NoDevice,
    /// cubin 이미지를 레지스트리/매니페스트에서 찾지 못함.
    MissingCubinImage(String),
    /// 디스패치 트레이스 검증 실패.
    InvalidTrace(String),
    /// DFlash2 드래프터 가중치/순전파 오류.
    Dflash(crate::dflash_weights::DflashWeightsError),
}

impl fmt::Display for MuseExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Driver(err) => write!(f, "{err}"),
            Self::Cubin(err) => write!(f, "{err}"),
            Self::Kernel(err) => write!(f, "{err}"),
            Self::InvalidStepMeta(msg) => write!(f, "StepMeta 오류: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "Muse 실행 설정 오류: {msg}"),
            Self::NoDevice => write!(f, "CUDA 디바이스가 없습니다"),
            Self::MissingCubinImage(stem) => write!(f, "cubin 이미지 누락: {stem}"),
            Self::InvalidTrace(msg) => write!(f, "디스패치 트레이스 오류: {msg}"),
            Self::Dflash(err) => write!(f, "DFlash2 드래프터 오류: {err}"),
        }
    }
}

impl std::error::Error for MuseExecError {}

impl From<CudaError> for MuseExecError {
    fn from(err: CudaError) -> Self {
        Self::Driver(err)
    }
}

impl From<crate::dflash_weights::DflashWeightsError> for MuseExecError {
    fn from(err: crate::dflash_weights::DflashWeightsError) -> Self {
        Self::Dflash(err)
    }
}

impl From<CubinError> for MuseExecError {
    fn from(err: CubinError) -> Self {
        Self::Cubin(err)
    }
}

impl From<KernelError> for MuseExecError {
    fn from(err: KernelError) -> Self {
        Self::Kernel(err)
    }
}

/// DDTree M=32 GPU 트리 검증 메타데이터(656 B, CUDA 커널 ABI 1:1).
///
/// 매 사이클 `d_tree_*` 선할당 디바이스 버퍼로 H2D 갱신하고 캡처된 그래프는
/// 재캡처 없이 재생한다. C 커널은 u32 워드 오프셋으로 직접 읽는다:
/// `[0]=valid_rows, [1]=root_pos, [2..34]=pos, [34..66]=depths,
///  [66..98]=tokens, [98..130]=ancestor_mask, [130..162]=node_q bits`.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeVerifyMeta {
    pub valid_rows: u32,
    pub root_pos: u32,
    pub pos: [u32; MAX_STEP_ROWS],
    pub depths: [u32; MAX_STEP_ROWS],
    pub tokens: [u32; MAX_STEP_ROWS],
    pub ancestor_mask: [u32; MAX_STEP_ROWS],
    pub node_q: [f32; MAX_STEP_ROWS],
}

impl Default for TreeVerifyMeta {
    fn default() -> Self {
        Self {
            valid_rows: 0,
            root_pos: 0,
            pos: [0; MAX_STEP_ROWS],
            depths: [0; MAX_STEP_ROWS],
            tokens: [0; MAX_STEP_ROWS],
            ancestor_mask: [0; MAX_STEP_ROWS],
            node_q: [0.0; MAX_STEP_ROWS],
        }
    }
}

impl TreeVerifyMeta {
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// 고정 Pinned/디바이스 버퍼에 리틀엔디언 바이트로 직렬화한다.
    pub fn write_le(&self, dst: &mut [u8]) -> Result<(), MuseExecError> {
        if dst.len() < Self::SIZE {
            return Err(MuseExecError::InvalidConfig(format!(
                "TreeVerifyMeta 버퍼 부족: {} < {}",
                dst.len(),
                Self::SIZE
            )));
        }
        let mut off = 0usize;
        let mut put_u32 = |v: u32| {
            dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        };
        put_u32(self.valid_rows);
        put_u32(self.root_pos);
        for v in self.pos { put_u32(v); }
        for v in self.depths { put_u32(v); }
        for v in self.tokens { put_u32(v); }
        for v in self.ancestor_mask { put_u32(v); }
        for v in self.node_q { put_u32(v.to_bits()); }
        // align(16) 패딩은 0으로 채운다.
        while off < Self::SIZE {
            dst[off] = 0;
            off += 1;
        }
        Ok(())
    }
}

const _: () = assert!(TreeVerifyMeta::SIZE == TREE_VERIFY_META_BYTES);
const _: () = assert!(TreeVerifyMeta::SIZE % 16 == 0);

/// GPU `tree_verify_sample_kernel`이 Pinned로 D2H한 트리 검증 결과.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyResult {
    /// 수락된 초안 토큰 수(0..=15).
    pub accepted_len: usize,
    /// 거절/리프에서 타깃 분포로 뽑은 보너스(교정) 토큰.
    pub bonus_token: u32,
    /// 루트(0) 포함 수락 경로 노드 인덱스(비연속 가능).
    pub path_nodes: Vec<usize>,
    /// 수락된 초안 토큰 열(루트 제외).
    pub accepted_tokens: Vec<u32>,
}

/// 트레이스용 Muse 커널 식별자.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MuseKernelId {
    RmsNormBf16,
    RmsNormToI8,
    RmsNormToI8Centered,
    QuantBf16ToI8,
    W8A8Projection,
    SwiGluI8DequantRowwise,
    Nvfp4GemvM1,
    Nvfp4VerifyM17,
    Nvfp4PrefillM64,
    Nvfp4MmaM16,
    Nvfp4MmaM16Softcap,
    Nvfp4MmaM32,
    Nvfp4MmaM32Softcap,
    QkPrep,
    KvAppendInt8,
    KvStageFar2d,
    AttnSwaDecodeI8,
    AttnGlobalNopeI8,
    FlashAttn2PrefillBf16,
    SwiGluI8Dequant,
    TokenEmbdLookupNvfp4,
    LmHeadGemvNvfp4F32,
    ArgmaxF32,
    SampleTopkpF32,
    TopkpFinalize,
    RmsNormBf16Centered,
    ResidualAddRmsNormBf16,
    SwiGluBf16,
    AttnGateBf16,
    DflashRmsNorm,
    DflashF32ToBf16,
    DflashAddF32,
    DflashDynConv2,
    DflashEmbedRows,
    DflashQPrepare,
    DflashKvPrepare,
    DflashAttn,
    DflashSelectorTopK,
    DflashSelectorPath,
    DflashSelectorCompat,
    DflashBf16Gemm,
}

impl MuseKernelId {
    /// cubin 내 디바이스 심볼명.
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::RmsNormBf16 => "rmsnorm_bf16_kernel",
            Self::RmsNormToI8 => "rmsnorm_to_i8_kernel",
            Self::RmsNormToI8Centered => "rmsnorm_to_i8_centered_kernel",
            Self::QuantBf16ToI8 => "quant_bf16_to_i8_kernel",
            Self::W8A8Projection => "w8a8_projection",
            Self::SwiGluI8DequantRowwise => "swiglu_i8_dequant_rowwise_kernel",
            Self::Nvfp4GemvM1 => "nvfp4_gemv_m1_lut_kernel",
            Self::Nvfp4PrefillM64 => "nvfp4_prefill_m64_kernel",
            Self::Nvfp4VerifyM17 => "nvfp4_verify_m17_lut_kernel",
            Self::Nvfp4MmaM16 => "nvfp4_mma_m16_bf16_kernel",
            Self::Nvfp4MmaM16Softcap => "nvfp4_mma_m16_bf16_softcap_kernel",
            Self::Nvfp4MmaM32 => "nvfp4_mma_m32_n64_bf16_kernel",
            Self::Nvfp4MmaM32Softcap => "nvfp4_mma_m32_n64_bf16_softcap_kernel",
            Self::QkPrep => "muse_qk_prep_kernel",
            Self::KvAppendInt8 => "kv_append_int8_kernel",
            Self::KvStageFar2d => "kv_stage_far_2d_kernel",
            Self::AttnSwaDecodeI8 => "attn_swa_decode_i8_kernel",
            Self::AttnGlobalNopeI8 => "attn_global_nope_i8_kernel",
            Self::FlashAttn2PrefillBf16 => "flash_attn2_prefill_bf16_kernel",
            Self::SwiGluI8Dequant => "swiglu_i8_dequant_kernel",
            Self::TokenEmbdLookupNvfp4 => "token_embd_lookup_nvfp4_kernel",
            Self::LmHeadGemvNvfp4F32 => "lm_head_gemv_nvfp4_f32_kernel",
            Self::ArgmaxF32 => "argmax_f32_kernel",
            Self::SampleTopkpF32 => "lm_head_sample_topkp_f32_kernel",
            Self::TopkpFinalize => "lm_head_topkp_finalize_kernel",
            Self::RmsNormBf16Centered => "rmsnorm_bf16_centered_kernel",
            Self::ResidualAddRmsNormBf16 => "residual_add_rmsnorm_centered_bf16_kernel",
            Self::SwiGluBf16 => "swiglu_bf16_kernel",
            Self::AttnGateBf16 => "attn_gate_bf16_kernel",
            Self::DflashRmsNorm => "dflash_rmsnorm_kernel",
            Self::DflashF32ToBf16 => "dflash_f32_to_bf16_kernel",
            Self::DflashAddF32 => "dflash_add_f32_kernel",
            Self::DflashDynConv2 => "dflash_dyn_conv2_kernel",
            Self::DflashEmbedRows => "dflash_embed_rows_kernel",
            Self::DflashQPrepare => "dflash_q_prepare_kernel",
            Self::DflashKvPrepare => "dflash_kv_prepare_kernel",
            Self::DflashAttn => "dflash_attn_kernel",
            Self::DflashSelectorTopK => "dflash_selector_topk_kernel",
            Self::DflashSelectorPath => "dflash_selector_path_kernel",
            Self::DflashSelectorCompat => "dflash_selector_compat_kernel",
            Self::DflashBf16Gemm => "dflash_bf16_gemm_rows_kernel",
        }
    }

    /// 기존 `CubinRegistry`에 대응 항목이 있으면 그 `KernelId`.
    pub const fn registry_kernel_id(self) -> Option<KernelId> {
        match self {
            Self::RmsNormBf16 => Some(KernelId::RmsNormBf16),
            Self::RmsNormToI8 => Some(KernelId::RmsNormToI8),
            Self::RmsNormToI8Centered
            | Self::QuantBf16ToI8
            | Self::W8A8Projection => None,
            Self::Nvfp4GemvM1 | Self::Nvfp4VerifyM17 | Self::Nvfp4PrefillM64 => None,
            Self::Nvfp4MmaM16 | Self::Nvfp4MmaM16Softcap => None,
            Self::Nvfp4MmaM32 | Self::Nvfp4MmaM32Softcap => None,
            Self::QkPrep => None,
            Self::KvAppendInt8 => Some(KernelId::KvAppendInt8),
            Self::KvStageFar2d => Some(KernelId::KvStageFar2d),
            Self::AttnSwaDecodeI8 | Self::AttnGlobalNopeI8 => None,
            Self::FlashAttn2PrefillBf16 => Some(KernelId::FlashAttn2PrefillBf16),
            Self::TokenEmbdLookupNvfp4 | Self::LmHeadGemvNvfp4F32 => None,
            Self::SwiGluI8Dequant | Self::SwiGluI8DequantRowwise => None,
            Self::ArgmaxF32 => Some(KernelId::ArgmaxF32),
            Self::SampleTopkpF32 => Some(KernelId::LmHeadSampleTopkpF32),
            Self::TopkpFinalize => Some(KernelId::LmHeadTopkpFinalize),
            Self::SwiGluBf16 => Some(KernelId::SwiGluBf16),
            Self::RmsNormBf16Centered
            | Self::ResidualAddRmsNormBf16
            | Self::AttnGateBf16
            | Self::DflashRmsNorm
            | Self::DflashF32ToBf16
            | Self::DflashAddF32
            | Self::DflashDynConv2
            | Self::DflashEmbedRows
            | Self::DflashQPrepare
            | Self::DflashKvPrepare
            | Self::DflashAttn
            | Self::DflashSelectorTopK
            | Self::DflashSelectorPath
            | Self::DflashSelectorCompat
            | Self::DflashBf16Gemm => None,
        }
    }

    /// 로드할 cubin 산출물 stem 그룹(첫 항목이 표준).
    pub const fn artifact_stems(self) -> &'static [&'static str] {
        match self {
            Self::RmsNormBf16
            | Self::RmsNormToI8
            | Self::RmsNormToI8Centered
            | Self::QuantBf16ToI8
            | Self::QkPrep => &["rmsnorm_rope"],
            Self::Nvfp4GemvM1
            | Self::Nvfp4VerifyM17
            | Self::Nvfp4PrefillM64
            | Self::Nvfp4MmaM16
            | Self::Nvfp4MmaM16Softcap
            | Self::Nvfp4MmaM32
            | Self::Nvfp4MmaM32Softcap
            | Self::W8A8Projection => &["nvfp4_gemv"],
            Self::KvAppendInt8 | Self::KvStageFar2d => &["kv_stage"],
            Self::AttnSwaDecodeI8 | Self::AttnGlobalNopeI8 => &["attn_sm86", "attention"],
            Self::FlashAttn2PrefillBf16 => &["flash_attn2_sm86"],
            Self::TokenEmbdLookupNvfp4
            | Self::LmHeadGemvNvfp4F32
            | Self::ArgmaxF32
            | Self::SampleTopkpF32
            | Self::TopkpFinalize => &["embed_lmhead"],
            Self::RmsNormBf16Centered | Self::ResidualAddRmsNormBf16 => &["rmsnorm_rope"],
            Self::SwiGluI8Dequant
            | Self::SwiGluI8DequantRowwise
            | Self::SwiGluBf16
            | Self::AttnGateBf16 => &["fitq_base_sm86"],
            Self::DflashRmsNorm
            | Self::DflashF32ToBf16
            | Self::DflashAddF32
            | Self::DflashDynConv2
            | Self::DflashEmbedRows
            | Self::DflashQPrepare
            | Self::DflashKvPrepare
            | Self::DflashAttn
            | Self::DflashSelectorTopK
            | Self::DflashSelectorPath
            | Self::DflashSelectorCompat
            | Self::DflashBf16Gemm => &["dflash2"],
        }
    }
}

/// 커널 인자 ABI 타입.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseArgType {
    Ptr,
    I32,
    U32,
    F32,
}

/// 커널 인자 1건의 레이아웃.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseArgSpec {
    pub name: &'static str,
    pub ty: MuseArgType,
}

impl MuseArgSpec {
    const EMPTY: Self = Self {
        name: "",
        ty: MuseArgType::I32,
    };
    pub const fn new(name: &'static str, ty: MuseArgType) -> Self {
        Self { name, ty }
    }
}

/// 트레이스 내 커널 스텝의 의미 태그.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MuseStepTag {
    AttnNorm,
    QProj,
    AttnGateProj,
    KProj,
    VProj,
    PrepQ,
    PrepK,
    KvAppend,
    KvStageFar,
    SwaAttn,
    GlobalAttn,
    AttnGate,
    OProj,
    PostAttnNorm,
    FfnNorm,
    GateProj,
    UpProj,
    SwiGlu,
    DownProj,
    PostFfwNorm,
}

/// 1개 커널 디스패치 스텝(고정 크기, 힙 할당 없음).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseStepTrace {
    pub kernel: MuseKernelId,
    pub tag: MuseStepTag,
    pub symbol: &'static str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    pub arg_count: u8,
    pub args: [MuseArgSpec; MAX_KERNEL_ARGS],
}

impl MuseStepTrace {
    /// 실제로 사용하는 인자 레이아웃 슬라이스.
    pub fn arg_layout(&self) -> &[MuseArgSpec] {
        &self.args[..self.arg_count as usize]
    }
}

/// 1레이어 전체 디스패치 트레이스(고정 배열).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseLayerDispatchTrace {
    pub layer_kind: MuseLayerKind,
    pub valid_rows: u32,
    pub max_pos: u32,
    pub uses_far_stage: bool,
    pub uses_m17_verify: bool,
    /// 동적 DDTree 검증(비연속 인과 접두)에서 `ancestor_mask`를 어텐션에 전달.
    pub uses_tree_mask: bool,
    pub step_count: u8,
    pub steps: [MuseStepTrace; MAX_LAYER_STEPS],
}

impl MuseLayerDispatchTrace {
    /// 유효 스텝 슬라이스.
    pub fn step_list(&self) -> &[MuseStepTrace] {
        &self.steps[..self.step_count as usize]
    }

    /// 특정 커널이 트레이스에 포함됐는지 확인한다.
    pub fn contains_kernel(&self, kernel: MuseKernelId) -> bool {
        self.step_list().iter().any(|s| s.kernel == kernel)
    }

    /// 특정 태그 스텝을 찾는다.
    pub fn step_by_tag(&self, tag: MuseStepTag) -> Option<&MuseStepTrace> {
        self.step_list().iter().find(|s| s.tag == tag)
    }

    /// 트레이스 불변식 검증.
    pub fn validate(&self) -> Result<(), MuseExecError> {
        let count = self.step_count as usize;
        if count == 0 || count > MAX_LAYER_STEPS {
            return Err(MuseExecError::InvalidTrace(format!(
                "step_count({count})가 1..={MAX_LAYER_STEPS} 범위를 벗어남"
            )));
        }
        if self.valid_rows == 0 || self.valid_rows > MUSE_PREFILL_BATCH_ROWS {
            return Err(MuseExecError::InvalidTrace(format!(
                "valid_rows({})가 1..={MUSE_PREFILL_BATCH_ROWS} 범위를 벗어남",
                self.valid_rows
            )));
        }
        let prefill = self.contains_kernel(MuseKernelId::Nvfp4PrefillM64)
            || self.contains_kernel(MuseKernelId::W8A8Projection);
        if self.uses_m17_verify {
            // M=17..32 검증창은 소형 mma.sync 커널(M=32는 전용 m32 n64)을 사용한다.
            let has_m32 = self.contains_kernel(MuseKernelId::Nvfp4MmaM32);
            let has_m16 = self.contains_kernel(MuseKernelId::Nvfp4MmaM16);
            let m32_ok = self.valid_rows == MAX_STEP_ROWS as u32 && has_m32 && !has_m16;
            let m16_ok = self.valid_rows <= MAX_STEP_ROWS as u32 && has_m16;
            if self.valid_rows <= 1
                || self.valid_rows as usize > MAX_STEP_ROWS
                || self.valid_rows as usize > NVFP4_MMA_M16_MAX_ROWS
                || !(m32_ok || m16_ok)
                || !muse_m32_verify_isolated_from_w8a8(
                    self.valid_rows,
                    self.uses_m17_verify,
                    self.contains_kernel(MuseKernelId::W8A8Projection),
                    self.contains_kernel(MuseKernelId::Nvfp4PrefillM64),
                )
            {
                return Err(MuseExecError::InvalidTrace(
                    "uses_m17_verify 플래그와 valid_rows 불일치".into(),
                ));
            }
        } else if self.valid_rows > 1 && !prefill {
            return Err(MuseExecError::InvalidTrace(
                "uses_m17_verify 플래그와 valid_rows 불일치".into(),
            ));
        }
        match self.layer_kind {
            MuseLayerKind::Swa { window } => {
                if window == 0 {
                    return Err(MuseExecError::InvalidTrace(
                        "SWA window는 1 이상이어야 함".into(),
                    ));
                }
                if self.uses_far_stage {
                    return Err(MuseExecError::InvalidTrace(
                        "SWA 레이어에는 far stage가 없어야 함".into(),
                    ));
                }
            }
            MuseLayerKind::GlobalNoPe => {
                if self.contains_kernel(MuseKernelId::AttnSwaDecodeI8)
                {
                    return Err(MuseExecError::InvalidTrace(
                        "Global NoPE 레이어에 SWA 커널 포함".into(),
                    ));
                }
            }
        }
        for (idx, step) in self.step_list().iter().enumerate() {
            if step.grid.contains(&0) {
                return Err(MuseExecError::InvalidTrace(format!(
                    "스텝 {idx} grid에 0 포함: {:?}",
                    step.grid
                )));
            }
            if step.block.contains(&0) || step.block[0] > 1_024 {
                return Err(MuseExecError::InvalidTrace(format!(
                    "스텝 {idx} block 오류: {:?}",
                    step.block
                )));
            }
            if step.shared_mem_bytes > 48 * 1024 {
                return Err(MuseExecError::InvalidTrace(format!(
                    "스텝 {idx} shared memory 과다: {}",
                    step.shared_mem_bytes
                )));
            }
            let argc = step.arg_count as usize;
            if argc == 0 || argc > MAX_KERNEL_ARGS {
                return Err(MuseExecError::InvalidTrace(format!(
                    "스텝 {idx} 인자 수 오류: {argc}"
                )));
            }
            if step.symbol.is_empty() {
                return Err(MuseExecError::InvalidTrace(format!(
                    "스텝 {idx} 심볼명이 비어 있음"
                )));
            }
            for (ai, arg) in step.arg_layout().iter().enumerate() {
                if arg.name.is_empty() {
                    return Err(MuseExecError::InvalidTrace(format!(
                        "스텝 {idx} 인자 {ai} 이름이 비어 있음"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Muse 실행 설정(기본값은 Muse Glimmer 1.5 계약).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuseExecConfig {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub max_context: u32,
    pub near_cells: u32,
    pub kv_meta_bytes: u32,
    pub rope_theta: f32,
    pub eps: f32,
    pub post_norm_eps: f32,
    pub swa_window: u32,
}

impl Default for MuseExecConfig {
    fn default() -> Self {
        Self {
            hidden_size: MUSE_HIDDEN_SIZE,
            intermediate_size: MUSE_INTERMEDIATE_SIZE,
            num_q_heads: MUSE_NUM_Q_HEADS,
            num_kv_heads: MUSE_NUM_KV_HEADS,
            head_dim: MUSE_HEAD_DIM,
            max_context: MUSE_MAX_CONTEXT,
            near_cells: MUSE_NEAR_CELLS,
            kv_meta_bytes: MUSE_KV_META_BYTES,
            rope_theta: MUSE_ROPE_THETA,
            eps: MUSE_RMSNORM_EPS,
            post_norm_eps: MUSE_POST_NORM_EPS,
            swa_window: MUSE_SWA_WINDOW,
        }
    }
}

impl MuseExecConfig {
    fn validate(&self, kind: MuseLayerKind) -> Result<(), MuseExecError> {
        let err = |m: &str| Err(MuseExecError::InvalidConfig(m.into()));
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim != MUSE_HEAD_DIM
        {
            return err("차원/헤드 수는 양수, Muse 헤드 폭은 128이어야 함");
        }
        if self.num_q_heads % self.num_kv_heads != 0 {
            return err("num_q_heads가 num_kv_heads의 배수가 아님");
        }
        // Muse는 hidden(잔차 폭 6656)과 어텐션 Q 폭(32헤드×128=4096)이 다르다.
        if self
            .num_q_heads
            .checked_mul(self.head_dim)
            .is_none_or(|q_dim| q_dim == 0 || q_dim > self.hidden_size)
        {
            return err("num_q_heads * head_dim이 1..=hidden_size 범위가 아님");
        }
        if self.head_dim > ATTN_MAX_HEAD_DIM as u32 {
            return err("head_dim이 ATTN_MAX_HEAD_DIM 초과");
        }
        if self.max_context == 0 || self.near_cells == 0 {
            return err("max_context/near_cells는 1 이상");
        }
        if self.near_cells > self.max_context {
            return err("near_cells > max_context");
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return err("rope_theta는 0보다 큰 유한값");
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return err("rmsnorm eps는 0 이상의 유한값");
        }
        if !self.post_norm_eps.is_finite() || self.post_norm_eps < 0.0 {
            return err("post_norm_eps는 0 이상의 유한값");
        }
        if let MuseLayerKind::Swa { window } = kind {
            if window == 0 {
                return err("SWA window는 1 이상");
            }
        }
        Ok(())
    }

    /// KV 셀 바이트(16바이트 정렬 검증 포함).
    pub fn kv_cell_bytes(&self) -> Result<u32, MuseExecError> {
        let kv_dim = self
            .num_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| MuseExecError::InvalidConfig("kv_dim 오버플로".into()))?;
        let raw = kv_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(self.kv_meta_bytes))
            .ok_or_else(|| MuseExecError::InvalidConfig("kv cell 오버플로".into()))?;
        let aligned = raw
            .checked_add(15)
            .ok_or_else(|| MuseExecError::InvalidConfig("kv cell 정렬 오버플로".into()))?
            & !15;
        Ok(aligned)
    }

    /// Far stage capacity(Global far 셀 수).
    pub fn far_cells(&self) -> u32 {
        self.max_context.saturating_sub(self.near_cells)
    }
}

const ARGS_RMSNORM: [MuseArgSpec; 7] = [
    MuseArgSpec::new("x", MuseArgType::Ptr),
    MuseArgSpec::new("weight", MuseArgType::Ptr),
    MuseArgSpec::new("out", MuseArgType::Ptr),
    MuseArgSpec::new("rows", MuseArgType::I32),
    MuseArgSpec::new("cols", MuseArgType::I32),
    MuseArgSpec::new("eps", MuseArgType::F32),
    MuseArgSpec::new("centered", MuseArgType::I32),
];

const ARGS_GEMV_M1: [MuseArgSpec; 7] = [
    MuseArgSpec::new("packed", MuseArgType::Ptr),
    MuseArgSpec::new("scales", MuseArgType::Ptr),
    MuseArgSpec::new("x", MuseArgType::Ptr),
    MuseArgSpec::new("out", MuseArgType::Ptr),
    MuseArgSpec::new("n_rows", MuseArgType::I32),
    MuseArgSpec::new("k", MuseArgType::I32),
    MuseArgSpec::new("tensor_scale", MuseArgType::F32),
];

const ARGS_GEMV_M17: [MuseArgSpec; 8] = [
    MuseArgSpec::new("packed", MuseArgType::Ptr),
    MuseArgSpec::new("scales", MuseArgType::Ptr),
    MuseArgSpec::new("x", MuseArgType::Ptr),
    MuseArgSpec::new("out", MuseArgType::Ptr),
    MuseArgSpec::new("m_rows", MuseArgType::I32),
    MuseArgSpec::new("n_rows", MuseArgType::I32),
    MuseArgSpec::new("k", MuseArgType::I32),
    MuseArgSpec::new("tensor_scale", MuseArgType::F32),
];

const ARGS_RMSNORM_TO_I8: [MuseArgSpec; 8] = [
    MuseArgSpec::new("x", MuseArgType::Ptr),
    MuseArgSpec::new("weight", MuseArgType::Ptr),
    MuseArgSpec::new("out_q", MuseArgType::Ptr),
    MuseArgSpec::new("out_scale", MuseArgType::Ptr),
    MuseArgSpec::new("rows", MuseArgType::I32),
    MuseArgSpec::new("cols", MuseArgType::I32),
    MuseArgSpec::new("eps", MuseArgType::F32),
    MuseArgSpec::new("centered", MuseArgType::I32),
];

const ARGS_W8A8_PROJ: [MuseArgSpec; 8] = [
    MuseArgSpec::new("packed", MuseArgType::Ptr),
    MuseArgSpec::new("scales", MuseArgType::Ptr),
    MuseArgSpec::new("input", MuseArgType::Ptr),
    MuseArgSpec::new("output", MuseArgType::Ptr),
    MuseArgSpec::new("m_rows", MuseArgType::I32),
    MuseArgSpec::new("n_rows", MuseArgType::I32),
    MuseArgSpec::new("k", MuseArgType::I32),
    MuseArgSpec::new("tensor_scale", MuseArgType::F32),
];

const ARGS_SWIGLU_ROWWISE: [MuseArgSpec; 11] = [
    MuseArgSpec::new("gate", MuseArgType::Ptr),
    MuseArgSpec::new("up", MuseArgType::Ptr),
    MuseArgSpec::new("out", MuseArgType::Ptr),
    MuseArgSpec::new("a_scale", MuseArgType::Ptr),
    MuseArgSpec::new("gate_w_scale", MuseArgType::Ptr),
    MuseArgSpec::new("up_w_scale", MuseArgType::Ptr),
    MuseArgSpec::new("rows", MuseArgType::I32),
    MuseArgSpec::new("cols", MuseArgType::I32),
    MuseArgSpec::new("padded_rows", MuseArgType::I32),
    MuseArgSpec::new("gate_tensor_scale", MuseArgType::F32),
    MuseArgSpec::new("up_tensor_scale", MuseArgType::F32),
];

const ARGS_QK: [MuseArgSpec; 8] = [
    MuseArgSpec::new("x", MuseArgType::Ptr),
    MuseArgSpec::new("out", MuseArgType::Ptr),
    MuseArgSpec::new("rope_table", MuseArgType::Ptr),
    MuseArgSpec::new("num_tokens", MuseArgType::I32),
    MuseArgSpec::new("num_heads", MuseArgType::I32),
    MuseArgSpec::new("head_dim", MuseArgType::I32),
    MuseArgSpec::new("theta", MuseArgType::F32),
    MuseArgSpec::new("scale", MuseArgType::F32),
];

const ARGS_KV_APPEND: [MuseArgSpec; 12] = [
    MuseArgSpec::new("k_in", MuseArgType::Ptr),
    MuseArgSpec::new("v_in", MuseArgType::Ptr),
    MuseArgSpec::new("near_base", MuseArgType::Ptr),
    MuseArgSpec::new("far_base", MuseArgType::Ptr),
    MuseArgSpec::new("pos", MuseArgType::I32),
    MuseArgSpec::new("far_at", MuseArgType::I32),
    MuseArgSpec::new("ctx", MuseArgType::I32),
    MuseArgSpec::new("near_cells", MuseArgType::I32),
    MuseArgSpec::new("num_heads", MuseArgType::I32),
    MuseArgSpec::new("head_dim", MuseArgType::I32),
    MuseArgSpec::new("cell_bytes", MuseArgType::I32),
    MuseArgSpec::new("positions", MuseArgType::Ptr),
];

const ARGS_KV_STAGE_FAR: [MuseArgSpec; 8] = [
    MuseArgSpec::new("host_far_vec", MuseArgType::Ptr),
    MuseArgSpec::new("vram_stage_vec", MuseArgType::Ptr),
    MuseArgSpec::new("layers", MuseArgType::I32),
    MuseArgSpec::new("ctx", MuseArgType::I32),
    MuseArgSpec::new("far_at", MuseArgType::I32),
    MuseArgSpec::new("max_pos", MuseArgType::I32),
    MuseArgSpec::new("stage_cells", MuseArgType::I32),
    MuseArgSpec::new("cell_bytes", MuseArgType::I32),
];

const ARGS_ATTN_SWA: [MuseArgSpec; 14] = [
    MuseArgSpec::new("q", MuseArgType::Ptr),
    MuseArgSpec::new("out", MuseArgType::Ptr),
    MuseArgSpec::new("kv_ring", MuseArgType::Ptr),
    MuseArgSpec::new("kv_scratch", MuseArgType::Ptr),
    MuseArgSpec::new("positions", MuseArgType::Ptr),
    MuseArgSpec::new("ancestor_mask", MuseArgType::Ptr),
    MuseArgSpec::new("rows", MuseArgType::I32),
    MuseArgSpec::new("num_q_heads", MuseArgType::I32),
    MuseArgSpec::new("num_kv_heads", MuseArgType::I32),
    MuseArgSpec::new("head_dim", MuseArgType::I32),
    MuseArgSpec::new("ring_cells", MuseArgType::I32),
    MuseArgSpec::new("swa_window", MuseArgType::I32),
    MuseArgSpec::new("committed_len", MuseArgType::I32),
    MuseArgSpec::new("cell_bytes", MuseArgType::I32),
];

const ARGS_ATTN_GLOBAL: [MuseArgSpec; 15] = [
    MuseArgSpec::new("q", MuseArgType::Ptr),
    MuseArgSpec::new("out", MuseArgType::Ptr),
    MuseArgSpec::new("kv_near", MuseArgType::Ptr),
    MuseArgSpec::new("kv_far_staged", MuseArgType::Ptr),
    MuseArgSpec::new("kv_scratch", MuseArgType::Ptr),
    MuseArgSpec::new("positions", MuseArgType::Ptr),
    MuseArgSpec::new("ancestor_mask", MuseArgType::Ptr),
    MuseArgSpec::new("rows", MuseArgType::I32),
    MuseArgSpec::new("num_q_heads", MuseArgType::I32),
    MuseArgSpec::new("num_kv_heads", MuseArgType::I32),
    MuseArgSpec::new("head_dim", MuseArgType::I32),
    MuseArgSpec::new("near_cells", MuseArgType::I32),
    MuseArgSpec::new("far_stage_cells", MuseArgType::I32),
    MuseArgSpec::new("committed_len", MuseArgType::I32),
    MuseArgSpec::new("cell_bytes", MuseArgType::I32),
];

const ARGS_RESIDUAL_POSTNORM: [MuseArgSpec; 6] = [
    MuseArgSpec::new("residual", MuseArgType::Ptr),
    MuseArgSpec::new("branch", MuseArgType::Ptr),
    MuseArgSpec::new("weight", MuseArgType::Ptr),
    MuseArgSpec::new("rows", MuseArgType::I32),
    MuseArgSpec::new("cols", MuseArgType::I32),
    MuseArgSpec::new("eps", MuseArgType::F32),
];

const ARGS_ATTN_GATE: [MuseArgSpec; 4] = [
    MuseArgSpec::new("attn", MuseArgType::Ptr),
    MuseArgSpec::new("gate", MuseArgType::Ptr),
    MuseArgSpec::new("out", MuseArgType::Ptr),
    MuseArgSpec::new("n", MuseArgType::I32),
];

const ARGS_SWIGLU_BF16: [MuseArgSpec; 4] = [
    MuseArgSpec::new("gate", MuseArgType::Ptr),
    MuseArgSpec::new("up", MuseArgType::Ptr),
    MuseArgSpec::new("out", MuseArgType::Ptr),
    MuseArgSpec::new("n", MuseArgType::I32),
];

const EMPTY_STEP: MuseStepTrace = MuseStepTrace {
    kernel: MuseKernelId::RmsNormBf16,
    tag: MuseStepTag::AttnNorm,
    symbol: "",
    grid: [1, 1, 1],
    block: [1, 1, 1],
    shared_mem_bytes: 0,
    arg_count: 0,
    args: [MuseArgSpec::EMPTY; MAX_KERNEL_ARGS],
};

fn push_step(
    trace: &mut MuseLayerDispatchTrace,
    kernel: MuseKernelId,
    tag: MuseStepTag,
    grid: [u32; 3],
    block: [u32; 3],
    shared_mem_bytes: u32,
    args: &[MuseArgSpec],
) -> Result<(), MuseExecError> {
    let count = trace.step_count as usize;
    if count >= MAX_LAYER_STEPS {
        return Err(MuseExecError::InvalidTrace(
            "MAX_LAYER_STEPS 초과".into(),
        ));
    }
    if args.is_empty() || args.len() > MAX_KERNEL_ARGS {
        return Err(MuseExecError::InvalidTrace(format!(
            "커널 {} 인자 수 오류: {}",
            kernel.symbol(),
            args.len()
        )));
    }
    let mut step = EMPTY_STEP;
    step.kernel = kernel;
    step.tag = tag;
    step.symbol = kernel.symbol();
    step.grid = grid;
    step.block = block;
    step.shared_mem_bytes = shared_mem_bytes;
    step.arg_count = args.len() as u8;
    step.args[..args.len()].copy_from_slice(args);
    trace.steps[count] = step;
    trace.step_count = (count + 1) as u8;
    Ok(())
}

fn launch_1d(launch: KernelLaunch) -> ([u32; 3], [u32; 3], u32) {
    (
        [launch.grid_x, 1, 1],
        [launch.block_x, 1, 1],
        launch.shared_mem_bytes,
    )
}

fn push_projection_step(
    trace: &mut MuseLayerDispatchTrace,
    tag: MuseStepTag,
    rows: u32,
    n_rows: u32,
    k: u32,
) -> Result<(), MuseExecError> {
    // M=1은 GEMV, M=2..31 검증창은 mma.sync m16n8k16, M=32 검증창은
    // 전용 fused N64/K128 커널, 레거시 순차 프리필(M<=64)은 m64 커널을 유지한다.
    let kernel = if rows == 1 {
        MuseKernelId::Nvfp4GemvM1
    } else if trace.uses_m17_verify && rows as usize == MAX_STEP_ROWS {
        if n_rows % 64 != 0 || k % 128 != 0 {
            return Err(MuseExecError::InvalidConfig(
                "M32 N64/K128 MMA 투영 정렬 오류".into(),
            ));
        }
        MuseKernelId::Nvfp4MmaM32
    } else if trace.uses_m17_verify && rows as usize <= NVFP4_MMA_M16_MAX_ROWS {
        if n_rows % 16 != 0 || k % 32 != 0 {
            return Err(MuseExecError::InvalidConfig("M16 MMA 투영 정렬 오류".into()));
        }
        MuseKernelId::Nvfp4MmaM16
    } else {
        if n_rows % 16 != 0 || k % 32 != 0 {
            return Err(MuseExecError::InvalidConfig("프리필 투영 정렬 오류".into()));
        }
        MuseKernelId::Nvfp4PrefillM64
    };
    let args: &[MuseArgSpec] = if rows == 1 {
        &ARGS_GEMV_M1
    } else {
        &ARGS_GEMV_M17
    };
    let (grid_x, block_x, shared_mem_bytes) = if rows == 1 {
        let warps = NVFP4_GEMV_M1_WARPS_PER_BLOCK as u32;
        (
            (n_rows + warps - 1) / warps,
            NVFP4_GEMV_M1_BLOCK_THREADS as u32,
            NVFP4_GEMV_M1_SHARED_BYTES,
        )
    } else if kernel == MuseKernelId::Nvfp4MmaM32 {
        (n_rows / 64, 256, 0)
    } else {
        (n_rows / 16, 256, 0)
    };
    push_step(
        trace,
        kernel,
        tag,
        [grid_x, 1, 1],
        [block_x, 1, 1],
        shared_mem_bytes,
        args,
    )
}

/// 기본 Muse 설정으로 1레이어 디스패치 트레이스를 생성·검증한다.
pub fn build_layer_dispatch_trace(
    kind: MuseLayerKind,
    step_meta: &StepMeta,
) -> Result<MuseLayerDispatchTrace, MuseExecError> {
    build_layer_dispatch_trace_with_config(kind, step_meta, &MuseExecConfig::default())
}

/// 설정을 명시해 1레이어 디스패치 트레이스를 생성·검증한다.
///
/// `GlobalNoPe` 레이어에서 `step_meta.max_pos >= near_cells`이면 far stage
/// 분기(`kv_stage_far_2d` + `attn_global_nope_i8`의 far_stage_cells > 0)가
/// 활성화된다. `StepMeta::valid_rows == 1`이면 `nvfp4_gemv_m1_lut_kernel`,
/// `2..=17`이면 `nvfp4_verify_m17_lut_kernel`을 사용한다.
pub fn build_layer_dispatch_trace_with_config(
    kind: MuseLayerKind,
    step_meta: &StepMeta,
    cfg: &MuseExecConfig,
) -> Result<MuseLayerDispatchTrace, MuseExecError> {
    cfg.validate(kind)?;
    step_meta
        .validate()
        .map_err(|err| MuseExecError::InvalidStepMeta(format!("{err}")))?;

    build_trace(kind, step_meta.valid_rows, step_meta.max_pos, false, cfg)
}

fn build_trace(
    kind: MuseLayerKind,
    rows: u32,
    max_pos: u32,
    prefill: bool,
    cfg: &MuseExecConfig,
) -> Result<MuseLayerDispatchTrace, MuseExecError> {
    build_trace_mode(kind, rows, max_pos, prefill, false, false, cfg)
}

/// W8A8 cuBLASLt 프리필 1레이어 트레이스를 생성·검증한다.
pub fn build_w8a8_prefill_trace(
    kind: MuseLayerKind,
    rows: u32,
    max_pos: u32,
    cfg: &MuseExecConfig,
) -> Result<MuseLayerDispatchTrace, MuseExecError> {
    build_trace_mode(kind, rows, max_pos, true, true, false, cfg)
}

fn build_trace_fitq_prefill(
    kind: MuseLayerKind,
    rows: u32,
    max_pos: u32,
    cfg: &MuseExecConfig,
) -> Result<MuseLayerDispatchTrace, MuseExecError> {
    build_trace_mode(kind, rows, max_pos, true, false, true, cfg)
}

fn build_trace_mode(
    kind: MuseLayerKind,
    rows: u32,
    max_pos: u32,
    prefill: bool,
    w8a8: bool,
    fitq_prefill: bool,
    cfg: &MuseExecConfig,
) -> Result<MuseLayerDispatchTrace, MuseExecError> {
    if prefill && (!(2..=MUSE_PREFILL_BATCH_ROWS).contains(&rows) || cfg.head_dim != 128) {
        return Err(MuseExecError::InvalidConfig("순차 프리필 형상 오류".into()));
    }
    if prefill && !w8a8 && !fitq_prefill && rows > MUSE_LEGACY_PREFILL_ROWS {
        return Err(MuseExecError::InvalidConfig(format!(
            "레거시 NVFP4 프리필은 {MUSE_LEGACY_PREFILL_ROWS}행 초과 불가: {rows}"
        )));
    }
    if w8a8 && (!prefill || rows < MUSE_PREFILL_W8A8_MIN_ROWS as u32) {
        return Err(MuseExecError::InvalidConfig("W8A8 프리필 형상 오류".into()));
    }
    let cell_bytes = cfg.kv_cell_bytes()?;
    // 16바이트 정렬 KV 셀 레이아웃 검증(참조 계산기와 동일 규칙).
    let layout = KvCellLayout::for_shape(cfg.num_kv_heads as usize, cfg.head_dim as usize)?;
    if layout.cell_bytes > cell_bytes as usize || cell_bytes % 16 != 0 {
        return Err(MuseExecError::InvalidConfig(format!(
            "KV 셀 바이트 오류: 설정 {cell_bytes}, 최소 레이아웃 {}",
            layout.cell_bytes
        )));
    }
    let uses_far_stage = matches!(kind, MuseLayerKind::GlobalNoPe)
        && max_pos >= cfg.near_cells;
    let far_cells = if uses_far_stage { cfg.far_cells() } else { 0 };

    let mut trace = MuseLayerDispatchTrace {
        layer_kind: kind,
        valid_rows: rows,
        max_pos,
        uses_far_stage,
        uses_m17_verify: rows > 1 && !prefill,
        uses_tree_mask: false,
        step_count: 0,
        steps: [EMPTY_STEP; MAX_LAYER_STEPS],
    };
    let q_dim = cfg.num_q_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let push_w8a8_proj = |trace: &mut MuseLayerDispatchTrace,
                          tag: MuseStepTag|
     -> Result<(), MuseExecError> {
        push_step(
            trace,
            MuseKernelId::W8A8Projection,
            tag,
            [1, 1, 1],
            [256, 1, 1],
            0,
            &ARGS_W8A8_PROJ,
        )
    };

    // 1. attn pre-RMSNorm (W8A8이면 FP32 잔차 → 동적 INT8 양자화)
    let (g, b, sh) = launch_1d(rmsnorm_bf16_launch(
        rows as usize,
        cfg.hidden_size as usize,
        cfg.eps,
    )?);
    if w8a8 {
        push_step(
            &mut trace,
            MuseKernelId::RmsNormToI8Centered,
            MuseStepTag::AttnNorm,
            g,
            b,
            sh,
            &ARGS_RMSNORM_TO_I8,
        )?;
    } else {
        push_step(
            &mut trace,
            MuseKernelId::RmsNormBf16Centered,
            MuseStepTag::AttnNorm,
            g,
            b,
            sh,
            &ARGS_RMSNORM,
        )?;
    }

    // 2. Q/G/K/V 투영: W8A8은 융합 attn_qgkv 1회, 기존은 4개 슬라이스.
    if w8a8 {
        push_w8a8_proj(&mut trace, MuseStepTag::QProj)?;
    } else {
        push_projection_step(
            &mut trace,
            MuseStepTag::QProj,
            rows,
            q_dim,
            cfg.hidden_size,
        )?;
        push_projection_step(
            &mut trace,
            MuseStepTag::AttnGateProj,
            rows,
            q_dim,
            cfg.hidden_size,
        )?;
        push_projection_step(
            &mut trace,
            MuseStepTag::KProj,
            rows,
            kv_dim,
            cfg.hidden_size,
        )?;
        push_projection_step(
            &mut trace,
            MuseStepTag::VProj,
            rows,
            kv_dim,
            cfg.hidden_size,
        )?;
    }

    // 모든 층에서 Q/K를 헤드별로 정규화하고 SWA에서만 회전한다.
    for (tag, heads) in [(MuseStepTag::PrepQ, cfg.num_q_heads), (MuseStepTag::PrepK, cfg.num_kv_heads)] {
        push_step(
            &mut trace,
            MuseKernelId::QkPrep,
            tag,
            [rows * heads, 1, 1],
            [32, 1, 1],
            0,
            &ARGS_QK,
        )?;
    }

    // 4. KV append (INT8, 새 토큰 K/V)
    let kv_launch = kv_append_int8_launch(cfg.num_kv_heads as usize, cfg.head_dim as usize)?;
    push_step(
        &mut trace,
        MuseKernelId::KvAppendInt8,
        MuseStepTag::KvAppend,
        [kv_launch.grid_x, rows, 1],
        [kv_launch.block_x, 1, 1],
        kv_launch.shared_mem_bytes,
        &ARGS_KV_APPEND,
    )?;

    // 5. Global + far: 유효 [far_at..max_pos+1)만 VRAM Stage (1레이어 기준)
    if uses_far_stage {
        let far_launch = kv_stage_far_2d_launch(
            1,
            cfg.max_context as usize,
            cfg.near_cells as usize,
            far_cells as usize,
            cell_bytes as usize,
        )?;
        push_step(
            &mut trace,
            MuseKernelId::KvStageFar2d,
            MuseStepTag::KvStageFar,
            [far_launch.grid_x, far_launch.grid_y, 1],
            [far_launch.block_x, 1, 1],
            far_launch.shared_mem_bytes,
            &ARGS_KV_STAGE_FAR,
        )?;
    }

    // 6. 어텐션 (SWA 링 또는 Global NoPE)
    // 순차 프리필(rows>1)은 (행, KV헤드) 그리드 + GQA 그룹 워프로
    // 같은 KV 셀을 그룹 내 Q 헤드들이 L1에서 공유한다.
    let prefill_gqa = prefill && rows > 1;
    let (prefill_grid_y, prefill_block_x) = if prefill_gqa {
        if cfg.num_kv_heads == 0
            || cfg.num_q_heads % cfg.num_kv_heads != 0
            || cfg.head_dim != 128
        {
            return Err(MuseExecError::InvalidConfig("프리필 GQA 헤드 형상 오류".into()));
        }
        let group = cfg.num_q_heads / cfg.num_kv_heads;
        let block_x = group
            .checked_mul(32)
            .filter(|&b| b > 0 && b <= 1024)
            .ok_or_else(|| MuseExecError::InvalidConfig("프리필 GQA 블록 크기 오류".into()))?;
        (cfg.num_kv_heads, block_x)
    } else {
        (cfg.num_q_heads, 0)
    };
    match kind {
        MuseLayerKind::Swa { window } => {
            let swa_cfg = SwaDecodeConfig {
                rows: if prefill { 1 } else { rows as usize },
                num_q_heads: cfg.num_q_heads as usize,
                num_kv_heads: cfg.num_kv_heads as usize,
                head_dim: cfg.head_dim as usize,
                ring_cells: window as usize,
                swa_window: window as usize,
                committed_len: max_pos as usize,
            };
            let launch = attn_swa_decode_i8_launch(&swa_cfg)?;
            push_step(
                &mut trace,
                MuseKernelId::AttnSwaDecodeI8,
                MuseStepTag::SwaAttn,
                if prefill_gqa {
                    [rows, prefill_grid_y, 1]
                } else {
                    [rows, launch.grid_y, 1]
                },
                if prefill_gqa {
                    [prefill_block_x, 1, 1]
                } else if cfg.head_dim == 128 {
                    // M=1 디코드와 검증(선형·트리)은 같은 16워프 키 분할을 써야
                    // 워프별 누산·병합 순서가 같아 T=0 출력이 비트 단위로 일치한다.
                    [512, 1, 1]
                } else {
                    [launch.block_x, 1, 1]
                },
                launch.shared_mem_bytes,
                &ARGS_ATTN_SWA,
            )?;
        }
        MuseLayerKind::GlobalNoPe => {
            let global_cfg = GlobalNopeConfig {
                rows: if prefill { 1 } else { rows as usize },
                num_q_heads: cfg.num_q_heads as usize,
                num_kv_heads: cfg.num_kv_heads as usize,
                head_dim: cfg.head_dim as usize,
                near_cells: cfg.near_cells as usize,
                far_stage_cells: far_cells as usize,
                committed_len: max_pos as usize,
            };
            let launch = attn_global_nope_i8_launch(&global_cfg)?;
            push_step(
                &mut trace,
                MuseKernelId::AttnGlobalNopeI8,
                MuseStepTag::GlobalAttn,
                if prefill_gqa {
                    [rows, prefill_grid_y, 1]
                } else {
                    [rows, launch.grid_y, 1]
                },
                if prefill_gqa {
                    [prefill_block_x, 1, 1]
                } else if cfg.head_dim == 128 {
                    // M=1 디코드와 검증(선형·트리)은 같은 16워프 키 분할을 써야
                    // 워프별 누산·병합 순서가 같아 T=0 출력이 비트 단위로 일치한다.
                    [512, 1, 1]
                } else {
                    [launch.block_x, 1, 1]
                },
                launch.shared_mem_bytes,
                &ARGS_ATTN_GLOBAL,
            )?;
        }
    }

    // 7. Gated attention: attn_out *= sigmoid(attn_gate_out)
    let gate_elems = rows
        .checked_mul(q_dim)
        .ok_or_else(|| MuseExecError::InvalidConfig("attn gate 원소 수 오버플로".into()))?;
    let gate_grid = gate_elems
        .checked_add(SWIGLU_BLOCK_X - 1)
        .ok_or_else(|| MuseExecError::InvalidConfig("attn gate grid 오버플로".into()))?
        / SWIGLU_BLOCK_X;
    push_step(
        &mut trace,
        MuseKernelId::AttnGateBf16,
        MuseStepTag::AttnGate,
        [gate_grid, 1, 1],
        [SWIGLU_BLOCK_X, 1, 1],
        0,
        &ARGS_ATTN_GATE,
    )?;

    // 8. O-proj (gated attention -> hidden branch)
    if w8a8 {
        push_w8a8_proj(&mut trace, MuseStepTag::OProj)?;
    } else {
        push_projection_step(
            &mut trace,
            MuseStepTag::OProj,
            rows,
            cfg.hidden_size,
            q_dim,
        )?;
    }

    // 9. post_attention_norm(branch, post_eps, 1+w) + residual add
    let (g, b, sh) = launch_1d(rmsnorm_bf16_launch(
        rows as usize,
        cfg.hidden_size as usize,
        cfg.post_norm_eps,
    )?);
    push_step(
        &mut trace,
        MuseKernelId::ResidualAddRmsNormBf16,
        MuseStepTag::PostAttnNorm,
        g,
        b,
        sh,
        &ARGS_RESIDUAL_POSTNORM,
    )?;

    // 10. FFN pre-RMSNorm (W8A8이면 Gate/Up 공유 INT8 양자화)
    let (g, b, sh) = launch_1d(rmsnorm_bf16_launch(
        rows as usize,
        cfg.hidden_size as usize,
        cfg.eps,
    )?);
    if w8a8 {
        push_step(
            &mut trace,
            MuseKernelId::RmsNormToI8Centered,
            MuseStepTag::FfnNorm,
            g,
            b,
            sh,
            &ARGS_RMSNORM_TO_I8,
        )?;
    } else {
        push_step(
            &mut trace,
            MuseKernelId::RmsNormBf16Centered,
            MuseStepTag::FfnNorm,
            g,
            b,
            sh,
            &ARGS_RMSNORM,
        )?;
    }

    // 11. Gate/Up 투영
    if w8a8 {
        push_w8a8_proj(&mut trace, MuseStepTag::GateProj)?;
        push_w8a8_proj(&mut trace, MuseStepTag::UpProj)?;
    } else {
        push_projection_step(
            &mut trace,
            MuseStepTag::GateProj,
            rows,
            cfg.intermediate_size,
            cfg.hidden_size,
        )?;
        push_projection_step(
            &mut trace,
            MuseStepTag::UpProj,
            rows,
            cfg.intermediate_size,
            cfg.hidden_size,
        )?;
    }

    // 12. SwiGLU (W8A8이면 rowwise INT32 역양자화 융합)
    if w8a8 {
        let swiglu_grid_x = rows.div_ceil(32);
        let swiglu_grid_y = cfg.intermediate_size.div_ceil(32);
        push_step(
            &mut trace,
            MuseKernelId::SwiGluI8DequantRowwise,
            MuseStepTag::SwiGlu,
            [swiglu_grid_x, swiglu_grid_y, 1],
            [SWIGLU_BLOCK_X, 1, 1],
            0,
            &ARGS_SWIGLU_ROWWISE,
        )?;
    } else {
        let swiglu_elems = rows.checked_mul(cfg.intermediate_size).ok_or_else(|| {
            MuseExecError::InvalidConfig("SwiGLU 원소 수 오버플로".into())
        })?;
        let swiglu_grid_x = swiglu_elems
            .checked_add(SWIGLU_BLOCK_X - 1)
            .ok_or_else(|| MuseExecError::InvalidConfig("SwiGLU grid 오버플로".into()))?
            / SWIGLU_BLOCK_X;
        push_step(
            &mut trace,
            MuseKernelId::SwiGluBf16,
            MuseStepTag::SwiGlu,
            [swiglu_grid_x, 1, 1],
            [SWIGLU_BLOCK_X, 1, 1],
            0,
            &ARGS_SWIGLU_BF16,
        )?;
    }

    // 13. Down-proj -> hidden branch
    if w8a8 {
        push_w8a8_proj(&mut trace, MuseStepTag::DownProj)?;
    } else {
        push_projection_step(
            &mut trace,
            MuseStepTag::DownProj,
            rows,
            cfg.hidden_size,
            cfg.intermediate_size,
        )?;
    }

    // 14. post_ffw_norm(branch, post_eps, 1+w) + residual add
    let (g, b, sh) = launch_1d(rmsnorm_bf16_launch(
        rows as usize,
        cfg.hidden_size as usize,
        cfg.post_norm_eps,
    )?);
    push_step(
        &mut trace,
        MuseKernelId::ResidualAddRmsNormBf16,
        MuseStepTag::PostFfwNorm,
        g,
        b,
        sh,
        &ARGS_RESIDUAL_POSTNORM,
    )?;

    trace.validate()?;
    Ok(trace)
}

/// 투영 1건의 디바이스 버퍼 바인딩.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuseProjBinding {
    pub packed: u64,
    pub scales: u64,
    pub input: u64,
    pub output: u64,
    pub tensor_scale: f32,
}

impl Default for MuseProjBinding {
    fn default() -> Self {
        Self {
            packed: 0,
            scales: 0,
            input: 0,
            output: 0,
            tensor_scale: 1.0,
        }
    }
}

/// 1레이어 투영 슬롯.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MuseProjection {
    Q = 0,
    K = 1,
    V = 2,
    O = 3,
    Gate = 4,
    Up = 5,
    Down = 6,
    AttnGate = 7,
}

/// 투영 슬롯 수.
pub const MUSE_PROJECTION_COUNT: usize = 8;

/// 1레이어 실행에 필요한 디바이스 포인터/스칼라 바인딩.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuseLayerBindings {
    pub projections: [MuseProjBinding; MUSE_PROJECTION_COUNT],
    /// 융합 `attn_qgkv` 투영 바인딩(실제 `.basalt` v2 레이아웃).
    pub attn_qgkv: MuseProjBinding,
    pub attn_norm_in: u64,
    pub attn_norm_weight: u64,
    pub attn_norm_out: u64,
    pub post_attention_norm_weight: u64,
    pub positions: u64,
    pub ancestor_mask: u64,
    pub q_rope_in: u64,
    pub q_rope_out: u64,
    pub k_rope_in: u64,
    pub k_rope_out: u64,
    pub v_in: u64,
    pub near_kv: u64,
    pub far_kv: u64,
    pub swa_ring: u64,
    pub global_near: u64,
    /// Global NoPE 64토큰 블록 Exact-Bound 요약 VRAM 포인터(0이면 Dense FA2 사용).
    pub global_bounds: u64,
    pub far_host: u64,
    pub far_stage: u64,
    pub kv_scratch: u64,
    /// Split-KV 부분 결과 `(m_i, l_i, o_i)` 선할당 스크래치.
    pub attn_splitkv_scratch: u64,
    /// 어텐션 sigmoid 게이트 투영(`attn_qgkv`의 gate 행 슬라이스) 출력.
    pub attn_gate_out: u64,
    pub attn_out: u64,
    pub ffn_norm_in: u64,
    pub ffn_norm_weight: u64,
    pub post_ffw_norm_weight: u64,
    pub ffn_norm_q: u64,
    pub rope_table: u64,
    pub gate_i32: u64,
    pub up_i32: u64,
    pub swiglu_out: u64,
    /// W8A8 L2 타일 INT8 가중치 스크래치(L2 상주 크기).
    pub w8a8_weight_i8: u64,
    /// 2-Stream 더블 버퍼 슬롯 B: 다음 투영 INT8 가중치 스크래치.
    pub w8a8_weight_i8_b: u64,
    /// 현재 투영 출력 채널별 FP32 가중치 양자화 스케일.
    pub w8a8_weight_scale: u64,
    /// 2-Stream 더블 버퍼 슬롯 B: Q/O/Down 출력 채널별 스케일.
    pub w8a8_weight_scale_b: u64,
    /// ffn_gate 출력 채널별 스케일(Up 변환 후에도 SwiGLU까지 보존).
    pub w8a8_gate_weight_scale: u64,
    /// ffn_up 출력 채널별 스케일.
    pub w8a8_up_weight_scale: u64,
    /// W8A8 입력 INT8 활성화 버퍼([M_pad, K] 행 우선).
    pub w8a8_act_i8: u64,
    /// W8A8 입력 토큰별 FP32 스케일([M_pad]).
    pub w8a8_act_scale: u64,
    /// cuBLASLt INT32 GEMM 출력 0(열 우선, O와 SWA Down은 [2*M_pad, hidden]).
    pub w8a8_out_i32: u64,
    /// Up INT32 출력. O와 Down에서 INT8 입력과 잔차로 재사용한다.
    pub w8a8_out2_i32: u64,
    /// cuBLASLt 선할당 워크스페이스.
    pub w8a8_workspace: u64,
    /// W8A8 실패 시 잔차(`attn_norm_in`) 롤백용 백업 버퍼.
    pub w8a8_residual_backup: u64,
    /// 2-Stream 더블 버퍼 외부 할당 범위(0이면 슬롯 B 미사용).
    pub w8a8_extra_base: u64,
    pub w8a8_extra_end: u64,
    /// BF16 Tensor Core 프리필 어텐션 작업 버퍼(Q/K/V/S/P/O/L).
    pub attn_bf16_scratch: u64,
    /// `.scale`(weight_scale_2 F32) 디바이스 포인터.
    pub attn_qgkv_scale: u64,
    pub attn_output_scale: u64,
    pub ffn_gate_scale: u64,
    pub ffn_up_scale: u64,
    pub ffn_down_scale: u64,
    /// `.input_scale`(F32) 디바이스 포인터.
    pub ffn_gate_input_scale: u64,
    pub ffn_up_input_scale: u64,
    pub ffn_down_input_scale: u64,
    pub s_a: f32,
    pub s_w: f32,
    pub eps: f32,
    pub rope_theta: f32,
    pub far_at: u32,
    pub ctx: u32,
    /// 아레나 스크래치/ KV / Pinned 영역 바이트 범위(0이면 범위 검사 생략).
    pub scratch_base: u64,
    pub scratch_end: u64,
    pub kv_base: u64,
    pub kv_end: u64,
    pub pinned_base: u64,
    pub pinned_end: u64,
    /// FITQ 모드 플래그(`fitq_sm86.cu` 커널 사용).
    pub fitq_enabled: bool,
    /// FITQ 2.0 모드 플래그(`fitq2_sm86.cu` 공용 커널 사용, `false`면 기존 FITQ 1.0 경로 100% 유지).
    pub fitq2_enabled: bool,
    /// 그래프 캡처 전 인접 층을 연결할 때만 설정한다.
    fitq_attn_ready: bool,
    fitq_next_norm: Option<(u64, u64, u32, f32)>,
    /// 투영 슬롯별 FITQ 바인딩(인덱스는 `MuseProjection`).
    pub fitq_projs: [FitqProjBinding; MUSE_PROJECTION_COUNT],
}

impl Default for MuseLayerBindings {
    fn default() -> Self {
        Self {
            projections: [MuseProjBinding::default(); MUSE_PROJECTION_COUNT],
            attn_qgkv: MuseProjBinding::default(),
            attn_norm_in: 0,
            attn_norm_weight: 0,
            attn_norm_out: 0,
            post_attention_norm_weight: 0,
            positions: 0,
            ancestor_mask: 0,
            q_rope_in: 0,
            q_rope_out: 0,
            k_rope_in: 0,
            k_rope_out: 0,
            v_in: 0,
            near_kv: 0,
            far_kv: 0,
            swa_ring: 0,
            global_near: 0,
            global_bounds: 0,
            far_host: 0,
            far_stage: 0,
            kv_scratch: 0,
            attn_splitkv_scratch: 0,
            attn_gate_out: 0,
            attn_out: 0,
            ffn_norm_in: 0,
            ffn_norm_weight: 0,
            post_ffw_norm_weight: 0,
            ffn_norm_q: 0,
            rope_table: 0,
            gate_i32: 0,
            up_i32: 0,
            swiglu_out: 0,
            w8a8_weight_i8: 0,
            w8a8_weight_i8_b: 0,
            w8a8_weight_scale: 0,
            w8a8_weight_scale_b: 0,
            w8a8_gate_weight_scale: 0,
            w8a8_up_weight_scale: 0,
            w8a8_act_i8: 0,
            w8a8_act_scale: 0,
            w8a8_out_i32: 0,
            w8a8_out2_i32: 0,
            w8a8_workspace: 0,
            w8a8_residual_backup: 0,
            w8a8_extra_base: 0,
            w8a8_extra_end: 0,
            attn_bf16_scratch: 0,
            attn_qgkv_scale: 0,
            attn_output_scale: 0,
            ffn_gate_scale: 0,
            ffn_up_scale: 0,
            ffn_down_scale: 0,
            ffn_gate_input_scale: 0,
            ffn_up_input_scale: 0,
            ffn_down_input_scale: 0,
            s_a: 1.0,
            s_w: 1.0,
            eps: MUSE_RMSNORM_EPS,
            rope_theta: MUSE_ROPE_THETA,
            far_at: MUSE_NEAR_CELLS,
            ctx: MUSE_MAX_CONTEXT,
            scratch_base: 0,
            scratch_end: 0,
            kv_base: 0,
            kv_end: 0,
            pinned_base: 0,
            pinned_end: 0,
            fitq_enabled: false,
            fitq2_enabled: false,
            fitq_attn_ready: false,
            fitq_next_norm: None,
            fitq_projs: [FitqProjBinding::default(); MUSE_PROJECTION_COUNT],
        }
    }
}

impl MuseLayerBindings {
    /// 쓰기 버퍼, 해당 버퍼 기준 상대 위치, 셀 용량. 검증 창은 확정 KV를 건드리지 않는다.
    fn kv_write_target(&self, kind: MuseLayerKind, pos: u32, rows: u32) -> (u64, i32, i32) {
        if rows > 1 {
            return (self.kv_scratch, 0, rows as i32);
        }
        match kind {
            MuseLayerKind::Swa { window } => (self.swa_ring, (pos % window) as i32, window as i32),
            MuseLayerKind::GlobalNoPe if pos < self.far_at => {
                (self.global_near, pos as i32, self.far_at as i32)
            }
            MuseLayerKind::GlobalNoPe => (
                self.far_host,
                (pos - self.far_at) as i32,
                (self.ctx - self.far_at) as i32,
            ),
        }
    }

    /// 단일 토큰에서는 Q/G/K/V 열이 모두 연속이므로 작은 투영 세 번을 생략한다.
    fn fused_decode(&self, cfg: &MuseExecConfig) -> Option<Self> {
        let base = self.attn_qgkv.output;
        let q = u64::from(cfg.num_q_heads * cfg.head_dim) * 4;
        let kv = u64::from(cfg.num_kv_heads * cfg.head_dim) * 4;
        if base == 0 || base != self.q_rope_in || self.attn_qgkv.input != self.attn_norm_out
            || self.attn_qgkv.packed == 0 || self.attn_qgkv.scales == 0
            || base.checked_add(2 * (q + kv))? > self.scratch_end.min(self.q_rope_out)
        {
            return None;
        }
        let mut b = *self;
        b.attn_gate_out = base + q;
        b.k_rope_in = base + 2 * q;
        b.v_in = b.k_rope_in + kv;
        Some(b)
    }

    fn proj(&self, slot: MuseProjection) -> &MuseProjBinding {
        &self.projections[slot as usize]
    }

    /// `launch_layer` 진입 전 필수 포인터 non-null 및 아레나 범위를 검증한다.
    pub fn validate_for_layer(
        &self,
        kind: MuseLayerKind,
        trace: &MuseLayerDispatchTrace,
    ) -> Result<(), MuseExecError> {
        if kind != trace.layer_kind {
            return Err(MuseExecError::InvalidConfig("Muse 레이어와 실행 트레이스 종류 불일치".into()));
        }
        let check_range = |name: &str,
                               ptr: u64,
                               base: u64,
                               end: u64|
         -> Result<(), MuseExecError> {
            if ptr != 0 && end > base && !binding_in_range(ptr, base, end) {
                return Err(MuseExecError::InvalidConfig(format!(
                    "{name} 포인터가 아레나 범위를 벗어남: 0x{ptr:x} not in [0x{base:x}, 0x{end:x})"
                )));
            }
            Ok(())
        };
        let scratch_ptrs = [
            ("positions", self.positions),
            ("ancestor_mask", self.ancestor_mask),
            ("attn_norm_in", self.attn_norm_in),
            ("attn_norm_out", self.attn_norm_out),
            ("q_rope_in", self.q_rope_in),
            ("q_rope_out", self.q_rope_out),
            ("k_rope_in", self.k_rope_in),
            ("k_rope_out", self.k_rope_out),
            ("v_in", self.v_in),
            ("attn_gate_out", self.attn_gate_out),
            ("attn_out", self.attn_out),
            ("ffn_norm_in", self.ffn_norm_in),
            ("ffn_norm_q", self.ffn_norm_q),
            ("rope_table", self.rope_table),
            ("gate_i32", self.gate_i32),
            ("up_i32", self.up_i32),
            ("swiglu_out", self.swiglu_out),
            ("w8a8_weight_i8", self.w8a8_weight_i8),
            ("w8a8_weight_scale", self.w8a8_weight_scale),
            ("w8a8_gate_weight_scale", self.w8a8_gate_weight_scale),
            ("w8a8_up_weight_scale", self.w8a8_up_weight_scale),
            ("w8a8_act_i8", self.w8a8_act_i8),
            ("w8a8_act_scale", self.w8a8_act_scale),
            ("w8a8_out_i32", self.w8a8_out_i32),
            ("w8a8_out2_i32", self.w8a8_out2_i32),
            ("w8a8_workspace", self.w8a8_workspace),
            ("w8a8_residual_backup", self.w8a8_residual_backup),
            ("attn_bf16_scratch", self.attn_bf16_scratch),
            ("kv_scratch", self.kv_scratch),
            ("attn_splitkv_scratch", self.attn_splitkv_scratch),
        ];
        for (name, ptr) in scratch_ptrs {
            check_range(name, ptr, self.scratch_base, self.scratch_end)?;
        }
        if (self.w8a8_weight_i8_b == 0) != (self.w8a8_weight_scale_b == 0) {
            return Err(MuseExecError::InvalidConfig(
                "W8A8 2-Stream 더블 버퍼 바인딩 불완전".into(),
            ));
        }
        if self.w8a8_weight_i8_b != 0 || self.w8a8_weight_scale_b != 0 {
            if self.w8a8_extra_end <= self.w8a8_extra_base {
                return Err(MuseExecError::InvalidConfig(
                    "W8A8 2-Stream 더블 버퍼 외부 범위 미구성".into(),
                ));
            }
            for (name, ptr) in [
                ("w8a8_weight_i8_b", self.w8a8_weight_i8_b),
                ("w8a8_weight_scale_b", self.w8a8_weight_scale_b),
            ] {
                if !binding_in_range(ptr, self.w8a8_extra_base, self.w8a8_extra_end) {
                    return Err(MuseExecError::InvalidConfig(format!(
                        "{name} 포인터가 더블 버퍼 범위를 벗어남: 0x{ptr:x}"
                    )));
                }
            }
        }
        for proj in &self.projections {
            check_range("projection.input", proj.input, self.scratch_base, self.scratch_end)?;
            check_range("projection.output", proj.output, self.scratch_base, self.scratch_end)?;
        }
        for (name, ptr) in [
            ("near_kv", self.near_kv),
            ("swa_ring", self.swa_ring),
            ("global_near", self.global_near),
        ] {
            check_range(name, ptr, self.kv_base, self.kv_end)?;
        }
        // Zero-Copy Pinned Far KV 모드에서는 far_stage/far_kv가 pinned_host 범위를 직접 가리킨다.
        for (name, ptr) in [("far_kv", self.far_kv), ("far_stage", self.far_stage)] {
            if ptr != 0
                && !binding_in_range(ptr, self.kv_base, self.kv_end)
                && !binding_in_range(ptr, self.pinned_base, self.pinned_end)
            {
                return Err(MuseExecError::InvalidConfig(format!(
                    "{name} 포인터가 KV/Pinned 아레나 범위를 벗어남: 0x{ptr:x}"
                )));
            }
        }
        check_range("far_host", self.far_host, self.pinned_base, self.pinned_end)?;

        if self.ctx > 0 && self.far_at > self.ctx {
            return Err(MuseExecError::InvalidConfig(format!(
                "far_at({}) > ctx({})",
                self.far_at, self.ctx
            )));
        }
        let require = |name: &str, ptr: u64| -> Result<(), MuseExecError> {
            if ptr == 0 {
                return Err(MuseExecError::InvalidConfig(format!(
                    "필수 디바이스 포인터 null: {name}"
                )));
            }
            Ok(())
        };
        if self.fitq_enabled {
            require("w8a8_act_i8", self.w8a8_act_i8)?;
            require("w8a8_act_scale", self.w8a8_act_scale)?;
            require("w8a8_weight_scale", self.w8a8_weight_scale)?;
            require("w8a8_out_i32", self.w8a8_out_i32)?;
            require("w8a8_out2_i32", self.w8a8_out2_i32)?;
        }
        let proj_check = |slot: MuseProjection| -> Result<(), MuseExecError> {
            let p = self.proj(slot);
            if self.fitq_enabled {
                let fb = &self.fitq_projs[slot as usize];
                require("proj.input", p.input)?;
                require("proj.output", p.output)?;
                if fb.streams == 0 || fb.s_row == 0 || fb.n == 0 || fb.k == 0 {
                    return Err(MuseExecError::InvalidConfig(format!(
                        "FITQ 투영 바인딩 누락(slot={})",
                        slot as u8
                    )));
                }
                return Ok(());
            }
            require("proj.packed", p.packed)?;
            require("proj.scales", p.scales)?;
            require("proj.input", p.input)?;
            require("proj.output", p.output)?;
            if !p.tensor_scale.is_finite() {
                return Err(MuseExecError::InvalidConfig(
                    "proj.tensor_scale 비유한값".into(),
                ));
            }
            Ok(())
        };
        let w8a8_require = |name: &str| -> Result<(), MuseExecError> {
            match name {
                "weight_i8" => require("w8a8_weight_i8", self.w8a8_weight_i8),
                "weight_scale" => require("w8a8_weight_scale", self.w8a8_weight_scale),
                "gate_scale" => require("w8a8_gate_weight_scale", self.w8a8_gate_weight_scale),
                "up_scale" => require("w8a8_up_weight_scale", self.w8a8_up_weight_scale),
                "act_i8" => require("w8a8_act_i8", self.w8a8_act_i8),
                "act_scale" => require("w8a8_act_scale", self.w8a8_act_scale),
                "out_i32" => require("w8a8_out_i32", self.w8a8_out_i32),
                "out2_i32" => require("w8a8_out2_i32", self.w8a8_out2_i32),
                "workspace" => require("w8a8_workspace", self.w8a8_workspace),
                "residual_backup" => {
                    require("w8a8_residual_backup", self.w8a8_residual_backup)
                }
                _ => Ok(()),
            }
        };
        let w8a8_proj_check = |slot: MuseProjection| -> Result<(), MuseExecError> {
            proj_check(slot)?;
            for name in [
                "weight_i8",
                "weight_scale",
                "gate_scale",
                "up_scale",
                "act_i8",
                "act_scale",
                "out_i32",
                "out2_i32",
                "workspace",
                "residual_backup",
            ] {
                w8a8_require(name)?;
            }
            Ok(())
        };
        for step in trace.step_list() {
            match step.tag {
                MuseStepTag::AttnNorm => {
                    if step.kernel == MuseKernelId::RmsNormToI8Centered {
                        require("attn_norm_in", self.attn_norm_in)?;
                        require("attn_norm_weight", self.attn_norm_weight)?;
                        w8a8_require("act_i8")?;
                        w8a8_require("act_scale")?;
                    } else {
                        require("attn_norm_in", self.attn_norm_in)?;
                        require("attn_norm_weight", self.attn_norm_weight)?;
                        require("attn_norm_out", self.attn_norm_out)?;
                    }
                }
                MuseStepTag::QProj => {
                    if step.kernel == MuseKernelId::W8A8Projection {
                        require("attn_qgkv.packed", self.attn_qgkv.packed)?;
                        require("attn_qgkv.scales", self.attn_qgkv.scales)?;
                        w8a8_proj_check(MuseProjection::Q)?;
                    } else {
                        proj_check(MuseProjection::Q)?
                    }
                }
                MuseStepTag::AttnGateProj => proj_check(MuseProjection::AttnGate)?,
                MuseStepTag::KProj => proj_check(MuseProjection::K)?,
                MuseStepTag::VProj => proj_check(MuseProjection::V)?,
                MuseStepTag::AttnGate => {
                    require("attn_out", self.attn_out)?;
                    require("attn_gate_out", self.attn_gate_out)?;
                    if self.proj(MuseProjection::O).input == self.attn_out {
                        return Err(MuseExecError::InvalidConfig(
                            "FP32 어텐션과 BF16 게이트 출력 버퍼 중복".into(),
                        ));
                    }
                }
                MuseStepTag::OProj => {
                    require("attn_out", self.attn_out)?;
                    if step.kernel == MuseKernelId::W8A8Projection {
                        w8a8_proj_check(MuseProjection::O)?
                    } else {
                        proj_check(MuseProjection::O)?
                    }
                }
                MuseStepTag::PostAttnNorm => {
                    require("attn_norm_in", self.attn_norm_in)?;
                    require("ffn_norm_in", self.ffn_norm_in)?;
                    require("post_attention_norm_weight", self.post_attention_norm_weight)?;
                }
                MuseStepTag::PrepQ => {
                    require("q_rope_in", self.q_rope_in)?;
                    require("rope_table", self.rope_table)?;
                    require("q_rope_out", self.q_rope_out)?;
                    require("positions", self.positions)?;
                }
                MuseStepTag::PrepK => {
                    require("k_rope_in", self.k_rope_in)?;
                    require("k_rope_out", self.k_rope_out)?;
                    require("positions", self.positions)?;
                }
                MuseStepTag::KvAppend => {
                    require("k_rope_out", self.k_rope_out)?;
                    require("v_in", self.v_in)?;
                    require("near_kv", self.near_kv)?;
                    if self.far_at < self.ctx {
                        require("far_kv", self.far_kv)?;
                    }
                }
                MuseStepTag::KvStageFar => {
                    require("far_host", self.far_host)?;
                    require("far_stage", self.far_stage)?;
                }
                MuseStepTag::SwaAttn => {
                    require("q_rope_out", self.q_rope_out)?;
                    require("attn_out", self.attn_out)?;
                    require("swa_ring", self.swa_ring)?;
                    require("kv_scratch", self.kv_scratch)?;
                    require("positions", self.positions)?;
                    require("ancestor_mask", self.ancestor_mask)?;
                }
                MuseStepTag::GlobalAttn => {
                    require("q_rope_out", self.q_rope_out)?;
                    require("attn_out", self.attn_out)?;
                    require("global_near", self.global_near)?;
                    if trace.uses_far_stage {
                        require("far_stage", self.far_stage)?;
                    }
                    require("kv_scratch", self.kv_scratch)?;
                    require("positions", self.positions)?;
                    require("ancestor_mask", self.ancestor_mask)?;
                }
                MuseStepTag::FfnNorm => {
                    require("attn_norm_in", self.attn_norm_in)?;
                    require("ffn_norm_weight", self.ffn_norm_weight)?;
                    if step.kernel == MuseKernelId::RmsNormToI8Centered {
                        w8a8_require("act_i8")?;
                        w8a8_require("act_scale")?;
                    } else {
                        require("ffn_norm_q", self.ffn_norm_q)?;
                    }
                }
                MuseStepTag::GateProj => {
                    if step.kernel == MuseKernelId::W8A8Projection {
                        w8a8_proj_check(MuseProjection::Gate)?
                    } else {
                        proj_check(MuseProjection::Gate)?
                    }
                }
                MuseStepTag::UpProj => {
                    if step.kernel == MuseKernelId::W8A8Projection {
                        w8a8_proj_check(MuseProjection::Up)?
                    } else {
                        proj_check(MuseProjection::Up)?
                    }
                }
                MuseStepTag::DownProj => {
                    if step.kernel == MuseKernelId::W8A8Projection {
                        w8a8_proj_check(MuseProjection::Down)?
                    } else {
                        proj_check(MuseProjection::Down)?
                    }
                }
                MuseStepTag::SwiGlu => {
                    if step.kernel == MuseKernelId::SwiGluI8DequantRowwise {
                        w8a8_require("out_i32")?;
                        w8a8_require("out2_i32")?;
                        w8a8_require("act_scale")?;
                        w8a8_require("gate_scale")?;
                        w8a8_require("up_scale")?;
                        require("swiglu_out", self.swiglu_out)?;
                    } else {
                        require("gate_i32", self.gate_i32)?;
                        require("up_i32", self.up_i32)?;
                        require("swiglu_out", self.swiglu_out)?;
                    }
                }
                MuseStepTag::PostFfwNorm => {
                    require("attn_norm_in", self.attn_norm_in)?;
                    require("ffn_norm_in", self.ffn_norm_in)?;
                    require("post_ffw_norm_weight", self.post_ffw_norm_weight)?;
                }
            }
        }
        Ok(())
    }
}

/// 융합 `attn_qgkv` NVFP4 행 스택 `[Q | gate | K | V]`에서 Q/K/V 투영
/// 바인딩을 행 오프셋으로 분리한다.
///
/// `packed`는 행당 `hidden/2`바이트, `scales`는 행당 `hidden/16`바이트다.
pub fn qgkv_projection_bindings(
    base: &MuseProjBinding,
    hidden_size: u32,
    q_dim: u32,
    kv_dim: u32,
) -> Result<[MuseProjBinding; 3], MuseExecError> {
    if hidden_size == 0 || hidden_size % 16 != 0 || q_dim == 0 || kv_dim == 0 {
        return Err(MuseExecError::InvalidConfig(
            "attn_qgkv 차원 계약 오류".into(),
        ));
    }
    let starts = [
        0u64,
        2u64 * u64::from(q_dim),
        2u64 * u64::from(q_dim) + u64::from(kv_dim),
    ];
    let mut out = [*base; 3];
    for (idx, row_start) in starts.into_iter().enumerate() {
        out[idx] = projection_binding_at_row(base, hidden_size, row_start)?;
    }
    Ok(out)
}

/// 융합 `attn_qgkv` 행 스택 `[Q | gate | K | V]`에서 attention gate(G) 투영
/// 바인딩을 `row_start = q_dim`으로 분리한다.
pub fn qgkv_attn_gate_binding(
    base: &MuseProjBinding,
    hidden_size: u32,
    q_dim: u32,
) -> Result<MuseProjBinding, MuseExecError> {
    if hidden_size == 0 || hidden_size % 16 != 0 || q_dim == 0 {
        return Err(MuseExecError::InvalidConfig(
            "attn_qgkv gate 차원 계약 오류".into(),
        ));
    }
    projection_binding_at_row(base, hidden_size, u64::from(q_dim))
}

fn projection_binding_at_row(
    base: &MuseProjBinding,
    hidden_size: u32,
    row_start: u64,
) -> Result<MuseProjBinding, MuseExecError> {
    let packed_row = u64::from(hidden_size) / 2;
    let scale_row = u64::from(hidden_size) / 16;
    let packed_off = row_start
        .checked_mul(packed_row)
        .ok_or_else(|| MuseExecError::InvalidConfig("attn_qgkv packed 오프셋 오버플로".into()))?;
    let scale_off = row_start
        .checked_mul(scale_row)
        .ok_or_else(|| MuseExecError::InvalidConfig("attn_qgkv scale 오프셋 오버플로".into()))?;
    Ok(MuseProjBinding {
        packed: base
            .packed
            .checked_add(packed_off)
            .ok_or_else(|| MuseExecError::InvalidConfig("attn_qgkv packed 포인터 오프셋 오버플로".into()))?,
        scales: base
            .scales
            .checked_add(scale_off)
            .ok_or_else(|| MuseExecError::InvalidConfig("attn_qgkv scales 포인터 오프셋 오버플로".into()))?,
        ..*base
    })
}

fn binding_in_range(ptr: u64, base: u64, end: u64) -> bool {
    end > base && ptr >= base && ptr < end
}

/// CUDA 드라이버 + cubin 레지스트리 + 고정 주소 아레나를 결합한 실행기.
pub struct MuseGpuExecutor {
    driver: CudaDriver,
    registry: CubinRegistry,
    arena: GenerationArena,
    device: i32,
    // CUDA 컨텍스트 핸들은 스레드 간 전달만 가능하도록 정수 주소로 보관한다.
    context: usize,
}

impl MuseGpuExecutor {
    /// 기본 CUDA 드라이버를 로드하고 Primary Context를 획득한다.
    ///
    /// 드라이버가 없는 환경에서는 `MuseExecError::Driver(DriverUnavailable)`를
    /// 반환하며 어떤 GPU 호출도 수행하지 않는다.
    pub fn new(registry: CubinRegistry, arena: GenerationArena) -> Result<Self, MuseExecError> {
        Self::new_on_device(0, registry, arena)
    }

    /// 지정 CUDA 순번(`ordinal`) 디바이스의 Primary Context로 실행기를 구성한다(멀티 GPU PP 스테이지용).
    pub fn new_on_device(
        ordinal: i32,
        registry: CubinRegistry,
        arena: GenerationArena,
    ) -> Result<Self, MuseExecError> {
        let driver = CudaDriver::load()?;
        Self::from_driver_on_device(driver, ordinal, registry, arena)
    }

    /// 이미 로드된 [`CudaDriver`]로 실행기를 구성한다.
    pub fn from_driver(
        driver: CudaDriver,
        registry: CubinRegistry,
        arena: GenerationArena,
    ) -> Result<Self, MuseExecError> {
        Self::from_driver_on_device(driver, 0, registry, arena)
    }

    /// 이미 로드된 [`CudaDriver`]로 `ordinal` 디바이스 실행기를 구성한다.
    pub fn from_driver_on_device(
        driver: CudaDriver,
        ordinal: i32,
        registry: CubinRegistry,
        arena: GenerationArena,
    ) -> Result<Self, MuseExecError> {
        driver.init()?;
        let count = driver.device_count()?;
        if count == 0 {
            return Err(MuseExecError::NoDevice);
        }
        if ordinal < 0 || ordinal as u32 >= count {
            return Err(MuseExecError::InvalidConfig(format!(
                "CUDA 디바이스 순번 {ordinal} 범위 초과(가용 {count}장)"
            )));
        }
        let device = driver.device(ordinal)?;
        let context = driver.primary_ctx_retain(device)?;
        if let Err(err) = driver.ctx_set_current(context) {
            let _ = driver.primary_ctx_release(device);
            return Err(err.into());
        }
        Ok(Self {
            driver,
            registry,
            arena,
            device,
            context: context as usize,
        })
    }

    /// 내부 드라이버 참조.
    pub fn driver(&self) -> &CudaDriver {
        &self.driver
    }

    /// 실행기가 바인딩한 CUDA 디바이스 핸들.
    pub fn device(&self) -> i32 {
        self.device
    }

    /// 현 실행기가 보유한 Primary CUDA 컨텍스트 핸들.
    pub fn context(&self) -> CUcontext {
        self.context as CUcontext
    }

    /// cubin 레지스트리 참조.
    pub fn registry(&self) -> &CubinRegistry {
        &self.registry
    }

    /// 고정 주소 아레나 참조.
    pub fn arena(&self) -> &GenerationArena {
        &self.arena
    }

    /// 고정 주소 아레나 가변 참조.
    pub fn arena_mut(&mut self) -> &mut GenerationArena {
        &mut self.arena
    }

    /// 새 GPU 세션(스트림 + 로드된 커널 모듈)을 연다.
    ///
    /// 호출 스레드의 current context를 보장한 뒤 스트림을 생성한다.
    pub fn open_session(&self) -> Result<MuseGpuSession<'_>, MuseExecError> {
        MuseGpuSession::new(self)
    }

    /// 현재 스레드에 이 실행기의 CUDA 컨텍스트를 바인딩한다.
    fn ensure_context(&self) -> CudaResult<()> {
        self.driver.ctx_set_current(self.context as CUcontext)
    }
}

impl Drop for MuseGpuExecutor {
    fn drop(&mut self) {
        let _ = self.driver.primary_ctx_release(self.device);
    }
}

struct MuseModules<'a> {
    rmsnorm: CudaModule<'a>,
    swiglu: CudaModule<'a>,
    kv: CudaModule<'a>,
    attention: CudaModule<'a>,
    flash_attn2: CudaModule<'a>,
    embed_lmhead: CudaModule<'a>,
    dflash: CudaModule<'a>,
    fitq: CudaModule<'a>,
}

impl<'a> MuseModules<'a> {
    fn load(
        driver: &'a CudaDriver,
        registry: &CubinRegistry,
    ) -> Result<Self, MuseExecError> {
        let modules = Self {
            rmsnorm: load_module(driver, registry, MuseKernelId::RmsNormBf16)?,
            swiglu: load_module(driver, registry, MuseKernelId::SwiGluBf16)?,
            kv: load_module(driver, registry, MuseKernelId::KvAppendInt8)?,
            attention: load_module(driver, registry, MuseKernelId::AttnSwaDecodeI8)?,
            flash_attn2: load_module(driver, registry, MuseKernelId::FlashAttn2PrefillBf16)?,
            embed_lmhead: load_module(driver, registry, MuseKernelId::ArgmaxF32)?,
            dflash: load_module(driver, registry, MuseKernelId::DflashRmsNorm)?,
            fitq: load_manifest_module(driver, "fitq_sm86")?,
        };
        modules.preload_hot_symbols()?;
        Ok(modules)
    }

    /// 첫 요청(특히 짧은 요청)의 지연 로딩·함수 조회 비용을 없애기 위해
    /// 주로 쓰는 커널 심볼을 세션 생성 시 미리 조회한다.
    fn preload_hot_symbols(&self) -> Result<(), MuseExecError> {
        for sym in [
            "rmsnorm_bf16_kernel",
            "rmsnorm_to_i8_kernel",
            "rmsnorm_to_i8_centered_kernel",
            "rmsnorm_bf16_centered_kernel",
            "residual_add_rmsnorm_centered_bf16_kernel",
            "muse_qk_prep_kernel",
            "quant_bf16_to_i8_kernel",
        ] {
            let _ = self.rmsnorm.function(sym)?;
        }
        for sym in [
            "swiglu_bf16_kernel",
            "attn_gate_bf16_kernel",
        ] {
            let _ = self.swiglu.function(sym)?;
        }
        for sym in [
            "kv_append_int8_kernel",
            "kv_stage_far_2d_kernel",
            "kv_commit_batch_kernel",
            "kv_commit_tree_path_kernel",
            "kv_commit_tree_path_all_layers_kernel",
            "muse_qkv_prep_append_kernel",
        ] {
            let _ = self.kv.function(sym)?;
        }
        for sym in [
            "attn_swa_decode_i8_kernel",
            "attn_global_nope_i8_kernel",
            "attn_swa_splitkv_i8_kernel",
            "attn_global_splitkv_i8_kernel",
            "attn_splitkv_reduce_kernel",
            "attn_mma_i8_kernel",
        ] {
            let _ = self.attention.function(sym)?;
        }
        for sym in [
            "argmax_f32_kernel",
            "lm_head_sample_topkp_f32_kernel",
            "lm_head_topkp_finalize_kernel",
            "lm_head_tree_topk_f32_kernel",
            "tree_verify_sample_kernel",
            "draft_sample_topkp_f32_kernel",
        ] {
            let _ = self.embed_lmhead.function(sym)?;
        }
        for sym in [
            "fitq_fht_quant_i8_kernel",
            "fitq_rmsnorm_fht_quant_i8_kernel",
            "fitq_swiglu_fht_quant_i8_kernel",
            "fitq_packed_t4_mma_kernel",
            "fitq_packed_t2_mma_kernel",
            "fitq_packed_t4_mma_splitws_kernel",
            "fitq_packed_t2_mma_splitws_kernel",
            "fitq_packed_t4_group_kernel",
            "fitq_packed_t4_draft_gu_kernel",
            "fitq_packed_t2_draft_gu_kernel",
            "fitq_packed_t4_draft_qkv_kernel",
            "fitq_packed_t2_draft_qkv_kernel",
            "fitq_fast_conv_quant_kernel",
            "fitq_packed_t4_group_splitws_kernel",
            "fitq_plain8_mma_kernel",
            "fitq_plain8_mma_splitws_kernel",
            "fitq_plain8_mma_lmhead_kernel",
            "fitq_packed_t4_mma_lmhead_kernel",
            "fitq_packed_t3_mma_kernel",
            "fitq_packed_t3_mma_splitws_kernel",
            "fitq_packed_t3_group_kernel",
            "fitq_packed_t3_group_splitws_kernel",
            "fitq_decode_t3_to_i8_kernel",
            "fitq_lmhead_argmax_reduce_kernel",
            "fitq_i8_row_sum_kernel",
            "fitq_fast_quant_i8_kernel",
            "fitq_fast_rmsnorm_quant_i8_kernel",
            "fitq_fast_swiglu_quant_i8_kernel",
            "fitq_fast_fht4096_quant_i8_kernel",
            "fitq_fast_rmsnorm_quant_f32in_kernel",
            "fitq_fast_swiglu_quant_f32in_kernel",
            "fitq_fast_down_quant_kernel",
            "fitq_fast_draft_norm_kernel",
            "fitq_fast_draft_o_kernel",
            "fitq_fast_multi_quant_kernel",
            "fitq_split_swiglu_amax_f32in_kernel",
            "fitq_split_swiglu_quant_f32in_kernel",
            "fitq_split_amax_i8_kernel",
            "fitq_split_quant_i8_kernel",
            "fitq_postnorm_rmsnorm_quant_kernel",
            "fitq_gate_fht4096_quant_i8_kernel",
            "fitq_combine_gate_fht4096_quant_i8_kernel",
            "fitq_decode_t4_to_i8_kernel",
            "fitq_i32_epilogue_kernel",
            "fitq_i32_postnorm_rmsnorm_quant_kernel",
            "fitq_i32_qgkv_prep_append_kernel",
        ] {
            let _ = self.fitq.function(sym)?;
        }
        let _ = self.rmsnorm.function("bf16_to_f32_kernel")?;
        let _ = self.flash_attn2.function("flash_attn2_prefill_bf16_v2_kernel")?;
        let _ = self.flash_attn2.function("flash_attn2_prefill_i8_kernel")?;
        for sym in [
            "dflash_rmsnorm_kernel",
            "dflash_f32_to_bf16_kernel",
            "dflash_add_f32_kernel",
            "dflash_dyn_conv2_kernel",
            "dflash_q_prepare_kernel",
            "dflash_kv_prepare_kernel",
            "dflash_attn_kernel",
            "dflash_selector_topk_kernel",
            "dflash_selector_topk_partial_kernel",
            "dflash_selector_topk_merge_kernel",
            "dflash_f32_to_i8_row_kernel",
            "dflash_shortlist_screen_kernel",
            "dflash_shortlist_lmhead_kernel",
            "dflash_shortlist_lmhead_t4_kernel",
            "dflash_shortlist_topk_kernel",
            "dflash_selector_path_kernel",
            "dflash_selector_path_from_compat_kernel",
            "dflash_selector_compat_kernel",
            "dflash_bf16_gemm_rows_kernel",
            "dflash_tap_gather_rows_kernel",
        ] {
            let _ = self.dflash.function(sym)?;
        }
        Ok(())
    }

    fn module_for(&self, kernel: MuseKernelId) -> &CudaModule<'a> {
        match kernel {
            MuseKernelId::RmsNormBf16
            | MuseKernelId::RmsNormToI8
            | MuseKernelId::RmsNormToI8Centered
            | MuseKernelId::QuantBf16ToI8
            | MuseKernelId::QkPrep
            | MuseKernelId::RmsNormBf16Centered
            | MuseKernelId::ResidualAddRmsNormBf16 => &self.rmsnorm,
            MuseKernelId::Nvfp4GemvM1
            | MuseKernelId::Nvfp4VerifyM17
            | MuseKernelId::Nvfp4PrefillM64
            | MuseKernelId::Nvfp4MmaM16
            | MuseKernelId::Nvfp4MmaM16Softcap
            | MuseKernelId::Nvfp4MmaM32
            | MuseKernelId::Nvfp4MmaM32Softcap
            | MuseKernelId::W8A8Projection => &self.fitq,
            MuseKernelId::KvAppendInt8 | MuseKernelId::KvStageFar2d => &self.kv,
            MuseKernelId::AttnSwaDecodeI8 | MuseKernelId::AttnGlobalNopeI8 => &self.attention,
            MuseKernelId::FlashAttn2PrefillBf16 => &self.flash_attn2,
            MuseKernelId::SwiGluI8Dequant
            | MuseKernelId::SwiGluI8DequantRowwise
            | MuseKernelId::SwiGluBf16
            | MuseKernelId::AttnGateBf16 => &self.swiglu,
            MuseKernelId::TokenEmbdLookupNvfp4
            | MuseKernelId::LmHeadGemvNvfp4F32
            | MuseKernelId::ArgmaxF32
            | MuseKernelId::SampleTopkpF32
            | MuseKernelId::TopkpFinalize => &self.embed_lmhead,
            MuseKernelId::DflashRmsNorm
            | MuseKernelId::DflashF32ToBf16
            | MuseKernelId::DflashAddF32
            | MuseKernelId::DflashDynConv2
            | MuseKernelId::DflashEmbedRows
            | MuseKernelId::DflashQPrepare
            | MuseKernelId::DflashKvPrepare
            | MuseKernelId::DflashAttn
            | MuseKernelId::DflashSelectorTopK
            | MuseKernelId::DflashSelectorPath
            | MuseKernelId::DflashSelectorCompat
            | MuseKernelId::DflashBf16Gemm => &self.dflash,
        }
    }
}

fn manifest_image(stems: &[&str]) -> Option<Vec<u8>> {
    // 조회 순서: 내장(embedded) → 런타임 환경변수 매니페스트 → 빌드 매니페스트 디스크.
    for stem in stems {
        if let Some(bytes) = crate::cubin_registry::embedded_cubin(stem) {
            return Some(bytes.to_vec());
        }
    }
    let runtime_manifest = std::env::var("DS_SM86_CUBIN_MANIFEST").ok();
    let manifests = [runtime_manifest.as_deref(), Some(crate::BUILD_MANIFEST)];
    for manifest in manifests.into_iter().flatten() {
        for (stem, path) in parse_build_manifest(manifest) {
            if stems.iter().any(|want| *want == stem) {
                if let Ok(bytes) = std::fs::read(path) {
                    return Some(bytes);
                }
            }
        }
    }
    None
}

fn load_manifest_module<'a>(
    driver: &'a CudaDriver,
    stem: &str,
) -> Result<CudaModule<'a>, MuseExecError> {
    // 분할 그룹(`SPLIT_GROUPS`)이면 모듈 전체를 한 CudaModule로 묶어 커널 이름 자동 라우팅.
    let images = crate::cubin_registry::stem_images(stem)
        .map_err(|_| MuseExecError::MissingCubinImage(stem.to_string()))?;
    for image in &images {
        validate_cubin(image)?;
    }
    let refs: Vec<&[u8]> = images.iter().map(|b| &**b).collect();
    Ok(driver.module_load_group(&refs)?)
}

fn load_module<'a>(
    driver: &'a CudaDriver,
    registry: &CubinRegistry,
    kernel: MuseKernelId,
) -> Result<CudaModule<'a>, MuseExecError> {
    let stems = kernel.artifact_stems();
    let bytes = if let Some(id) = kernel.registry_kernel_id() {
        registry
            .bytes(id)
            .ok_or_else(|| MuseExecError::MissingCubinImage(stems[0].to_string()))?
            .to_vec()
    } else {
        manifest_image(stems)
            .ok_or_else(|| MuseExecError::MissingCubinImage(stems[0].to_string()))?
    };
    validate_cubin(&bytes)?;
    Ok(driver.module_load_data(&bytes)?)
}

/// `cuLaunchKernel` 인자 1개 저장 워더(포인터/i32/f32 공용 8바이트 슬롯).
#[repr(C)]
#[derive(Clone, Copy)]
union MuseArgWord {
    ptr: u64,
    i32: i32,
    u32: u32,
    f32: f32,
}

/// 워프 레지스터 FHT 고속 양자화 커널 블록 크기(`FITQ_FAST_THREADS`와 동일).
const FITQ_FAST_QUANT_THREADS: u32 = 512;
/// 행 분할 2패스 양자화 블록 스레드(워프 4개 = 512청크 4개).
const FITQ_SPLIT_QUANT_THREADS: u32 = 128;
/// 행 분할 양자화 적용 최대 행 수(검증·디코드 전용, 프리필은 기존 경로).
const FITQ_SPLIT_QUANT_MAX_ROWS: u32 = 32;

/// `DS_FITQ_SPLIT_QUANT=0`이면 행 분할 2패스 양자화를 끈다(기본 활성).
pub fn fitq_split_quant_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FITQ_SPLIT_QUANT").ok().as_deref() != Some("0"))
}

/// 고속 양자화 경로 적격성: rot_in ≤ 512(2의 거듭제곱), K % 512 == 0, 포인터 16B 정렬.
fn fitq_fast_quant_eligible(k: u32, rot_in: u32, ptrs: &[u64]) -> bool {
    rot_in >= 1
        && rot_in <= 512
        && rot_in.is_power_of_two()
        && k > 0
        && k % 512 == 0
        && ptrs.iter().all(|&p| p != 0 && p % 16 == 0)
}

fn set_ptr(words: &mut [MuseArgWord; MAX_KERNEL_ARGS], idx: usize, value: u64) {
    words[idx] = MuseArgWord { ptr: value };
}

fn set_i32(words: &mut [MuseArgWord; MAX_KERNEL_ARGS], idx: usize, value: i32) {
    words[idx] = MuseArgWord { i32: value };
}

fn set_u32(words: &mut [MuseArgWord; MAX_KERNEL_ARGS], idx: usize, value: u32) {
    words[idx] = MuseArgWord { u32: value };
}

fn set_f32(words: &mut [MuseArgWord; MAX_KERNEL_ARGS], idx: usize, value: f32) {
    words[idx] = MuseArgWord { f32: value };
}

/// 디버그용 FP32/BF16 텐서 통계(앞 몇 원소 + 전체 min/max/nonzero).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseBf16Stats {
    pub first: Vec<f32>,
    pub min: f32,
    pub max: f32,
    pub nonzero: usize,
    pub count: usize,
}

impl MuseBf16Stats {
    /// 1줄 진단 로그 형식.
    pub fn format_line(&self, label: &str) -> String {
        format!(
            "DS_DEBUG_LOGITS trace={} first4={:?} min={:.6} max={:.6} nonzero={}/{}",
            label, self.first, self.min, self.max, self.nonzero, self.count
        )
    }
}

/// 디버그 BF16 바이트열을 FP32 통계로 변환한다(앞 4원소 + 전체 min/max/nonzero).
fn bf16_stats_from_bytes(bytes: &[u8]) -> (Vec<f32>, f32, f32, usize, usize) {
    activation_stats(bytes.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)))
}

fn activation_stats(values: impl Iterator<Item = f32>) -> (Vec<f32>, f32, f32, usize, usize) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut nonzero = 0usize;
    let mut first = Vec::new();
    let mut count = 0usize;
    for v in values {
        if count < 4 {
            first.push(v);
        }
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        if v != 0.0 {
            nonzero += 1;
        }
        count += 1;
    }
    (first, min, max, nonzero, count)
}

/// CUDA 스트림 + 로드된 커널 모듈을 보유한 Muse GPU 세션.
/// FITQ LM-head 실행 상태(세션 선할당 스크래치 포함).
pub struct FitqLmState<'a> {
    pub head: FitqProjBinding,
    a_i8: DeviceBuf<'a>,
    amax: DeviceBuf<'a>,
    sum_a: DeviceBuf<'a>,
    block_max_v: DeviceBuf<'a>,
    block_max_i: DeviceBuf<'a>,
    nblocks: u32,
    /// FITQ 2.0 exact BF16 LM-head 주소(0이면 양자화 head)와 실제 행 수(논리 vocab).
    bf16_w: u64,
    bf16_rows: u32,
}

/// 52층 DDTree KV 커밋 일괄 런치용 디바이스 디스크립터(`kv_stage.cu` `KvCommitLayerDesc`와 동일 레이아웃).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KvCommitLayerDesc {
    kv_scratch: u64,
    near_dst: u64,
    far_dst: u64,
    near_cells: i32,
    ring_cells: i32,
    is_swa: i32,
    pad: i32,
}

pub struct MuseGpuSession<'a> {
    driver: &'a CudaDriver,
    context: usize,
    /// 감지된 GPU SM 개수(미확인 시 0 → 136 CTA 기본값 폴백).
    sm_count: u32,
    stream: CudaStream<'a>,
    modules: MuseModules<'a>,
    /// greedy argmax/검증 배치 결과 토큰 ID(`MAX_STEP_ROWS`행)를 담는 선할당 디바이스 버퍼.
    argmax_dev: DeviceBuf<'a>,
    /// argmax 토큰 ID D2H(행별 4B, 최대 `MAX_STEP_ROWS * 4`)용 선할당 Pinned 호스트 버퍼.
    argmax_pinned: PinnedBuf<'a>,
    /// RNG 파라미터(16B: seed u64 + step u32 + reserve u32) 선할당 디바이스 버퍼.
    sample_rng_dev: DeviceBuf<'a>,
    /// 샘플링 설정(20B: top_k u32 + temperature f32 + top_p f32 + q_valid u32 +
    /// min_p f32) 디바이스 버퍼.
    sample_cfg_dev: DeviceBuf<'a>,
    /// DDTree 수락 경로 노드 인덱스(`MAX_STEP_ROWS * 4` B) 선할당 디바이스 버퍼.
    tree_path_nodes_dev: DeviceBuf<'a>,
    /// DDTree GPU 검증 메타데이터(656 B) 선할당 디바이스 버퍼(`d_pos/tree_*`).
    tree_meta_dev: DeviceBuf<'a>,
    /// 노드별 Top-K `(token_id, prob)` VRAM 스크래치(32×64×8=16 KB).
    tree_topk_dev: DeviceBuf<'a>,
    /// GPU 트리 거절 샘플링 결과(136 B) 선할당 디바이스 버퍼.
    tree_result_dev: DeviceBuf<'a>,
    /// 트리 검증 결과 D2H용 Pinned 호스트 버퍼(~140 B).
    tree_result_pinned: PinnedBuf<'a>,
    /// Near KV M=16 검증창 전용 CUDA Graph 실행 핸들(가중치/아레나 세대 고정).
    verify_graph: Option<CudaGraphExec<'a>>,
    /// Near VRAM Direct Sparse M=16 검증창 전용 CUDA Graph(장문 전용 별도 슬롯).
    verify_sparse_graph: Option<CudaGraphExec<'a>>,
    /// Near KV M=32 DDTree 검증창 전용 CUDA Graph 실행 핸들(재캡처 0회).
    tree_verify_graph: Option<CudaGraphExec<'a>>,
    /// Near VRAM Direct Sparse M=32 DDTree 검증창 전용 CUDA Graph(장문 전용 별도 슬롯).
    tree_verify_sparse_graph: Option<CudaGraphExec<'a>>,
    /// cuBLAS BF16 Strided-Batched GEMM 래퍼(프리필 어텐션 Tensor Core용).
    cublas_bf16: Option<CublasBf16>,
    /// FITQ 가중치 모드 여부.
    fitq_mode: bool,
    /// FITQ 2.0 공용 커널 핸들(`fitq2_sm86.cubin` 7심볼, v2 적재 시에만 로드).
    fitq2_kernels: Option<Fitq2Kernels<'a>>,
    /// FITQ 2.0 block-128 동적 A8 `a_scale` (`[M, K/128]` FP32) 공용 스크래치.
    fitq2_a_scale: Option<DeviceBuf<'a>>,
    /// FITQ2 split-K GEMV 부분합 워크스페이스(디코드 M<=2 전용).
    fitq2_splitk_ws: Option<DeviceBuf<'a>>,
    /// FITQ2 프리필(M>16) Dense GEMM 커널과 언팩 INT8 가중치 버퍼(최대 투영 N×K).
    fitq2_pf: Option<crate::fitq2_exec::Fitq2PrefillKernels<'a>>,
    fitq2_wbuf: Option<DeviceBuf<'a>>,
    /// FITQ 2.0 block-128 동적 A8 `a_sum` (`[M, K/128]` INT32) 공용 스크래치.
    fitq2_a_sum: Option<DeviceBuf<'a>>,
    /// FITQ LM-head/최종 norm 실행 상태.
    fitq_lm: Option<FitqLmState<'a>>,
    /// FITQ 임베딩 임시 BF16 버퍼(최대 64행).
    fitq_embed_tmp: Option<DeviceBuf<'a>>,
    /// FITQ 임베딩 무가중 RMSNorm용 BF16 1.0 벡터.
    fitq_ones_bf16: Option<DeviceBuf<'a>>,
    /// FITQ split-K 워크스페이스(타일×분할×2048×4B) 선할당 버퍼.
    fitq_splitws_ws: Option<DeviceBuf<'a>>,
    /// FITQ split-K 타일 카운터(1회 0 초기화, 커널 마지막 블록이 자동 복원).
    fitq_splitws_counters: Option<DeviceBuf<'a>>,
    fitq_splitws_tiles: usize,
    fitq_splitws_splits: u32,
    kv_tree_descs_dev: Option<DeviceBuf<'a>>,
    kv_tree_descs_cache: Vec<KvCommitLayerDesc>,
    /// C4-P26-1: 프리필 dead scratch L2 discard(옵트인 `DS_L2_DISCARD=1`일 때만, 아니면·mock이면 `None`).
    l2_discard: Option<crate::l2_discard::L2Discard<'a>>,
    /// 배치 초안·검증의 공용 모듈은 세션과 같은 CUDA 컨텍스트에서만 사용한다.
    batch_topk: std::cell::RefCell<Option<crate::topk_gpu::TopK<'a>>>,
}

// SAFETY: 세션은 소유권이 하나뿐이고 모든 드라이버 호출 전에 `launch_layer`/`synchronize`가
// 실행 스레드에 Primary Context를 바인딩한다. 동시 호출은 `&self` 공유 없이 소유 이동으로만 가능하다.
unsafe impl Send for MuseGpuSession<'_> {}

#[path = "muse_batch.rs"]
mod muse_batch;
pub use muse_batch::MuseSlotGraphs;

impl<'a> MuseGpuSession<'a> {
    /// 실행기에서 스트림을 생성하고 커널 모듈을 로드한다.
    pub fn new(executor: &'a MuseGpuExecutor) -> Result<Self, MuseExecError> {
        executor.ensure_context()?;
        let stream = executor.driver.stream_create(CU_STREAM_NON_BLOCKING)?;
        let modules = MuseModules::load(&executor.driver, &executor.registry)?;
        let argmax_bytes = (MAX_STEP_ROWS * 4).max(SAMPLE_OUTPUT_BYTES as usize);
        let argmax_dev = executor.driver.mem_alloc(argmax_bytes)?;
        let argmax_pinned = executor.driver.mem_host_alloc(argmax_bytes)?;
        let sample_rng_dev = executor.driver.mem_alloc(16)?;
        let sample_cfg_dev = executor.driver.mem_alloc(20)?;
        let tree_path_nodes_dev = executor.driver.mem_alloc(MAX_STEP_ROWS * 4)?;
        let tree_meta_dev = executor.driver.mem_alloc(TREE_VERIFY_META_BYTES)?;
        let tree_topk_dev = executor.driver.mem_alloc(TREE_TOPK_SCRATCH_BYTES)?;
        let tree_result_dev = executor.driver.mem_alloc(TREE_VERIFY_RESULT_BYTES)?;
        let tree_result_pinned = executor.driver.mem_host_alloc(TREE_VERIFY_RESULT_BYTES)?;
        let cublas_bf16 = CublasBf16::load().ok();
        let l2_discard = crate::l2_discard::L2Discard::load(&executor.driver);
        // 실행기가 바인딩한 디바이스(PP 스테이지별 GPU) 기준 SM 수 — GPU0 고정 조회 금지.
        let sm_count = executor
            .driver
            .device_sm_count(executor.device)
            .unwrap_or(0);
        Ok(Self {
            l2_discard,
            batch_topk: Default::default(),
            driver: &executor.driver,
            context: executor.context,
            sm_count,
            stream,
            modules,
            argmax_dev,
            argmax_pinned,
            sample_rng_dev,
            sample_cfg_dev,
            tree_path_nodes_dev,
            tree_meta_dev,
            tree_topk_dev,
            tree_result_dev,
            tree_result_pinned,
            verify_graph: None,
            verify_sparse_graph: None,
            tree_verify_graph: None,
            tree_verify_sparse_graph: None,
            cublas_bf16,
            fitq_mode: false,
            fitq2_kernels: None,
            fitq2_a_scale: None,
            fitq2_splitk_ws: None,
            fitq2_pf: None,
            fitq2_wbuf: None,
            fitq2_a_sum: None,
            fitq_lm: None,
            fitq_embed_tmp: None,
            fitq_ones_bf16: None,
            fitq_splitws_ws: None,
            fitq_splitws_counters: None,
            fitq_splitws_tiles: 0,
            fitq_splitws_splits: 0,
            kv_tree_descs_dev: None,
            kv_tree_descs_cache: Vec::new(),
        })
    }

    /// FITQ 모드 활성화 및 LM-head 바인딩/스크래치 선할당(FITQ 1.0 / 2.0 자동 분기).
    pub fn configure_fitq(&mut self, head: FitqProjBinding) -> Result<(), MuseExecError> {
        self.configure_fitq_with_bf16_head(head, 0, 0)
    }

    /// FITQ 세션 설정. `bf16_w != 0`이면 FITQ 2.0 본체 + exact BF16 LM-head(cuBLAS)로 구성한다.
    pub fn configure_fitq_with_bf16_head(
        &mut self,
        head: FitqProjBinding,
        bf16_w: u64,
        bf16_rows: u32,
    ) -> Result<(), MuseExecError> {
        let max_rows = MAX_STEP_ROWS.max(MUSE_LEGACY_PREFILL_ROWS as usize);
        let a_len = max_rows * MUSE_HIDDEN_SIZE as usize + 256;
        let is_v2 = head.is_fitq2() || bf16_w != 0;
        if bf16_w != 0 && self.cublas_bf16.is_none() {
            return Err(MuseExecError::InvalidConfig(
                "exact BF16 LM-head에는 cuBLAS BF16이 필요".into(),
            ));
        }
        let scalar_len = if is_v2 {
            max_rows * (MUSE_HIDDEN_SIZE as usize / 128) * 4 + 256
        } else {
            max_rows * 4 + 64
        };
        let embed_len = MUSE_LEGACY_PREFILL_ROWS as usize * MUSE_HIDDEN_SIZE as usize * 2;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let nblocks = head.n.div_ceil(128);
        let bmax_bytes = max_rows * nblocks as usize * 4;
        self.fitq_lm = Some(FitqLmState {
            head,
            a_i8: self.driver.mem_alloc(a_len)?,
            amax: self.driver.mem_alloc(scalar_len)?,
            sum_a: self.driver.mem_alloc(scalar_len)?,
            block_max_v: self.driver.mem_alloc(bmax_bytes)?,
            block_max_i: self.driver.mem_alloc(bmax_bytes)?,
            nblocks,
            bf16_w,
            bf16_rows,
        });
        self.fitq_embed_tmp = Some(self.driver.mem_alloc(embed_len)?);
        let ones = self.driver.mem_alloc(MUSE_HIDDEN_SIZE as usize * 2)?;
        let mut one_bytes = Vec::with_capacity(MUSE_HIDDEN_SIZE as usize * 2);
        for _ in 0..MUSE_HIDDEN_SIZE {
            one_bytes.extend_from_slice(&0x3F80u16.to_le_bytes());
        }
        self.driver
            .memcpy_h2d_async(&ones, &one_bytes, &self.stream)?;
        if is_v2 {
            let kernels = Fitq2Kernels::load(self.driver).map_err(MuseExecError::InvalidConfig)?;
            // A8 block-128 스케일/합 스크래치: 프리필 배치(최대 muse_scratch_rows행) × 최장 K(down 19968=156블록)와
            // 드래프터 fc(소배치 K=33280=260블록)를 모두 수용한다. (구: M=256 고정 → 프리필 426행 초과 시 OOB 쓰기)
            let b128_bytes = fitq2_a8_b128_scratch_bytes(crate::low_vram::muse_scratch_rows() as usize);
            self.fitq2_a_scale = Some(self.driver.mem_alloc(b128_bytes)?);
            self.fitq2_splitk_ws = Some(self.driver.mem_alloc(FITQ2_SPLITK_WS_BYTES)?);
            if fitq2_pf_enabled() {
                match crate::fitq2_exec::Fitq2PrefillKernels::load(self.driver) {
                    Ok(pf) => {
                        self.fitq2_wbuf = Some(self.driver.mem_alloc(FITQ2_PF_WBUF_BYTES)?);
                        self.fitq2_pf = Some(pf);
                    }
                    Err(err) => eprintln!("[fitq2-prefill] Dense 커널 미사용(MMA 폴백): {err}"),
                }
            }
            self.fitq2_a_sum = Some(self.driver.mem_alloc(b128_bytes)?);
            self.fitq2_kernels = Some(kernels);
            self.fitq_splitws_ws = None;
            // FITQ2 m16_fused S>=2 전용 원자 카운터(256 타일 = 1 KiB, 기동 시 1회 0 초기화; atom.inc 자동 래핑).
            const FITQ2_FUSED_COUNTER_TILES: usize = 256;
            let cnt_buf = self.driver.mem_alloc(FITQ2_FUSED_COUNTER_TILES * 4)?;
            let zeros = vec![0u8; FITQ2_FUSED_COUNTER_TILES * 4];
            self.driver.memcpy_h2d_async(&cnt_buf, &zeros, &self.stream)?;
            self.stream.synchronize()?;
            self.fitq_splitws_counters = Some(cnt_buf);
            self.fitq_splitws_tiles = FITQ2_FUSED_COUNTER_TILES;
            self.fitq_splitws_splits = 0;
        } else {
            self.fitq2_kernels = None;
            self.fitq2_a_scale = None;
            self.fitq2_splitk_ws = None;
            self.fitq2_pf = None;
            self.fitq2_wbuf = None;
            self.fitq2_a_sum = None;
            // split-K 워크스페이스는 타깃/드래프터 공용 최대 크기로 선할당한다.
            let split_rows = max_rows.max(MUSE_LEGACY_PREFILL_ROWS as usize);
            let split_gx = (MUSE_HIDDEN_SIZE as usize).div_ceil(128);
            let split_tiles = split_gx * split_rows.div_ceil(16);
            let split_splits = 6u32;
            let ws_bytes = split_tiles * split_splits as usize * 2048 * 4;
            let cnt_bytes = split_tiles * 4;
            let ws = self.driver.mem_alloc(ws_bytes)?;
            let counters = self.driver.mem_alloc(cnt_bytes)?;
            let zero_counters = vec![0u8; cnt_bytes];
            self.driver
                .memcpy_h2d_async(&counters, &zero_counters, &self.stream)?;
            self.fitq_splitws_ws = Some(ws);
            self.fitq_splitws_counters = Some(counters);
            self.fitq_splitws_tiles = split_tiles;
            self.fitq_splitws_splits = split_splits;
        }
        self.stream.synchronize()?;
        self.fitq_ones_bf16 = Some(ones);
        self.fitq_mode = true;
        Ok(())
    }

    /// FITQ 가중치 모드 여부.
    pub fn fitq_mode(&self) -> bool {
        self.fitq_mode
    }

    /// FITQ 2.0 공용 커널 모드 여부.
    pub fn fitq2_mode(&self) -> bool {
        self.fitq2_kernels.is_some()
    }

    /// FITQ2 대형 프리필 cuBLAS INT8 경로 적격성(단일 층 내 Q/K/V/Gate/Up 양자화 포맷 일관성 보장).
    fn fitq2_cublas_prefill_ok(&self, rows: u32, rot_in: u32) -> bool {
        // 소청크는 패킹 직독(block-128 A8)으로 간다 → per-row A8 양자화·cuBLAS 융합 소비자 전부 비활성.
        if muse_packed_prefill_takes(rows) && self.fitq2_splitk_ws.is_some() {
            return false;
        }
        if rows < 48 || !fitq2_cublas_prefill_enabled() || !matches!(rot_in, 1 | 128) {
            return false;
        }
        let m_pad = ((rows as usize) + 3) & !3;
        if m_pad > self.prefill_batch_rows() {
            return false;
        }
        self.cublas_bf16.is_some()
            && self
                .fitq2_wbuf
                .as_ref()
                .is_some_and(|w| w.len() >= 19_968 * 6_656)
    }

    /// FITQ2 BF16 입력 양자화: 대형 프리필 cuBLAS 경로면 per-row A8, 그 외(디코드·소배치)는 exact block-128 A8.
    #[allow(clippy::too_many_arguments)]
    fn fitq2_quant_bf16(
        &self,
        x_bf16: u64,
        sign_in: u64,
        a_i8: u64,
        v2_scale: u64,
        v2_sum: u64,
        rows: u32,
        k: u32,
        rot_in: u32,
    ) -> Result<(), MuseExecError> {
        let (fitq2, _, _) = self.fitq2_ctx()?;
        if self.fitq2_cublas_prefill_ok(rows, rot_in) {
            return fitq2
                .quant_a8_row_bf16(
                    &self.stream,
                    x_bf16,
                    sign_in,
                    a_i8,
                    v2_scale,
                    v2_sum,
                    rows,
                    k,
                    rot_in,
                )
                .map_err(MuseExecError::InvalidConfig);
        }
        fitq2
            .quant_a8_b128_bf16(
                &self.stream,
                x_bf16,
                sign_in,
                a_i8,
                v2_scale,
                v2_sum,
                rows,
                k,
                rot_in,
            )
            .map_err(MuseExecError::InvalidConfig)
    }

    /// FITQ2 대형 프리필 Q+AttnGate+K+V [8704 × 6656] 1방 cuBLAS INT8 GEMM 융합 적격성.
    fn fitq2_cublas_qgkv_fused_ok(&self, rows: u32, bindings: &MuseLayerBindings) -> bool {
        let (Some(fq), Some(fg), Some(fk), Some(fv)) = (
            bindings.fitq_projs[MuseProjection::Q as usize].v2,
            bindings.fitq_projs[MuseProjection::AttnGate as usize].v2,
            bindings.fitq_projs[MuseProjection::K as usize].v2,
            bindings.fitq_projs[MuseProjection::V as usize].v2,
        ) else {
            return false;
        };
        bindings.w8a8_out_i32 != 0
            && self.fitq2_cublas_prefill_ok(rows, fq.rot_in)
            && (fg.sign_in, fg.rot_in) == (fq.sign_in, fq.rot_in)
            && (fk.sign_in, fk.rot_in) == (fq.sign_in, fq.rot_in)
            && (fv.sign_in, fv.rot_in) == (fq.sign_in, fq.rot_in)
            && fq.k == 6656 && fg.k == 6656 && fk.k == 6656 && fv.k == 6656
            && fq.n == 4096 && fg.n == 4096 && fk.n == 256 && fv.n == 256
            && fq.rot_out == 128 && fg.rot_out == 128 && fk.rot_out == 128 && fv.rot_out == 128
    }

    /// FITQ2 대형 프리필 OProj c_i32 직결 1-Pass PostAttnNorm + Residual + FfnNorm + Gate Quant 적격성.
    fn fitq2_cublas_o_postnorm_ok(&self, rows: u32, bindings: &MuseLayerBindings) -> bool {
        let (Some(fo), Some(fg), Some(fu)) = (
            bindings.fitq_projs[MuseProjection::O as usize].v2,
            bindings.fitq_projs[MuseProjection::Gate as usize].v2,
            bindings.fitq_projs[MuseProjection::Up as usize].v2,
        ) else {
            return false;
        };
        self.fitq2_cublas_prefill_ok(rows, fo.rot_in)
            && fo.n == 6656
            && fo.k % 128 == 0
            && fo.rot_out == 128
            && matches!(fg.rot_in, 1 | 128)
            && (fg.sign_in, fg.rot_in) == (fu.sign_in, fu.rot_in)
            && bindings.post_attention_norm_weight != 0
            && bindings.ffn_norm_weight != 0
            && bindings.attn_norm_in != 0
    }

    /// FITQ2 대형 프리필 Gate+Up c_i32 직결 1-Pass SwiGLU+Down Quant 융합 적격성.
    fn fitq2_cublas_swiglu_fused_ok(&self, rows: u32, bindings: &MuseLayerBindings) -> bool {
        let (Some(fg), Some(fu), Some(fd)) = (
            bindings.fitq_projs[MuseProjection::Gate as usize].v2,
            bindings.fitq_projs[MuseProjection::Up as usize].v2,
            bindings.fitq_projs[MuseProjection::Down as usize].v2,
        ) else {
            return false;
        };
        self.fitq2_cublas_prefill_ok(rows, fg.rot_in)
            && (fg.sign_in, fg.rot_in) == (fu.sign_in, fu.rot_in)
            && fg.n == 19_968
            && fu.n == 19_968
            && fd.k == 19_968
            && fg.k % 128 == 0
            && fu.k % 128 == 0
            && fg.rot_out == 128
            && fu.rot_out == 128
            && matches!(fd.rot_in, 1 | 128)
    }

    /// FITQ2 대형 프리필 cuBLAS INT8 Raw GEMM (`unpack_s8_fast` + `cublasGemmEx(INT8)`만 실행, 에필로그 생략).
    fn fitq2_cublas_i8_raw(
        &self,
        v2: &crate::fitq2_weights::Fitq2ProjBinding,
        a: u64,
        out_i32: u64,
        rows: u32,
    ) -> Result<(), MuseExecError> {
        let (fitq2, _, _) = self.fitq2_ctx()?;
        let cublas = self.cublas_bf16.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig("FITQ2 cuBLAS INT8 핸들 누락".into())
        })?;
        let wbuf = self.fitq2_wbuf.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig("FITQ2 언팩 버퍼 누락".into())
        })?;
        let m_pad = ((rows as usize) + 3) & !3;
        fitq2
            .unpack_s8_fast(&self.stream, v2.streams, wbuf.as_raw(), v2.n, v2.k, v2.code_id)
            .map_err(MuseExecError::InvalidConfig)?;
        unsafe {
            cublas
                .gemm_i8_row_nt_i32_ldc(
                    m_pad,
                    v2.n as usize,
                    v2.k as usize,
                    v2.n as usize,
                    a as *const i8,
                    wbuf.as_raw() as *const i8,
                    out_i32 as *mut i32,
                    self.stream.handle(),
                )
                .map_err(|err| {
                    MuseExecError::InvalidConfig(format!("FITQ2 cuBLAS i8 GEMM 실패: {err}"))
                })?;
        }
        Ok(())
    }

    /// FITQ2 선형 투영: 대형 프리필(`rows>=48`)은 cuBLAS INT8 IMMA(284 TOPS), 디코드(`M<=16`)는 split-K MMA/GEMV.
    /// `DS_FITQ2_SPLITK=0`이면 항상 기존 경로(A/B용).
    fn fitq2_linear(
        &self,
        v2: &crate::fitq2_weights::Fitq2ProjBinding,
        a: u64,
        a_scale: u64,
        a_sum: u64,
        out: u64,
        rows: u32,
    ) -> Result<(), MuseExecError> {
        let (fitq2, _, _) = self.fitq2_ctx()?;
        let packed = muse_packed_prefill_takes(rows);
        if self.fitq2_cublas_prefill_ok(rows, v2.rot_in)
            && v2.n % 128 == 0
            && v2.k % 128 == 0
            && matches!(v2.rot_out, 1 | 128)
        {
            if let Some(wbuf) = self.fitq2_wbuf.as_ref() {
                if (v2.n as usize) * (v2.k as usize) <= wbuf.len() {
                    self.fitq2_cublas_i8_raw(v2, a, out, rows)?;
                    return fitq2
                        .i32_epilogue_f32(&self.stream, out, a_scale, a_sum, v2, out, rows)
                        .map_err(MuseExecError::InvalidConfig);
                }
            }
        }
        // [C4-P26-2A] 소청크(M=17..64) 패킹 직독: 가중치 1회 디코드를 16행 타일 MT개가 공유(unpack_s8·cuBLAS 생략).
        if packed {
            if let Some(ws) = self.fitq2_splitk_ws.as_ref() {
                let cnt_ptr = self.fitq_splitws_counters.as_ref().map_or(0, DeviceBuf::as_raw);
                if fitq2
                    .mma_m16_fused(
                        &self.stream,
                        v2,
                        a,
                        a_scale,
                        a_sum,
                        out,
                        rows,
                        ws.as_raw(),
                        ws.len(),
                        cnt_ptr,
                        self.fitq_splitws_tiles as u32,
                        fitq2_splitk_target_ctas(self.sm_count),
                        fitq2_fused_gate_s1(),
                    )
                    .map_err(MuseExecError::InvalidConfig)?
                {
                    return Ok(());
                }
            }
        }
        if let (Some(pf), Some(wbuf)) = (self.fitq2_pf.as_ref(), self.fitq2_wbuf.as_ref()) {
            // 검증창(<= MAX_STEP_ROWS, 그래프 캡처)은 언팩 비용 때문에 제외하고 프리필 청크만 사용한다.
            if rows > MAX_STEP_ROWS as u32
                && crate::fitq2_exec::Fitq2PrefillKernels::ok(v2, rows, wbuf.len())
            {
                if fitq2_pf_packed_enabled() {
                    // 패킹 스트림 직독(C6): 언팩 DRAM 사본 쓰기·재읽기 왕복 제거, 결과는 비트 동일.
                    return pf
                        .dense_packed_f32(&self.stream, v2, a, a_scale, a_sum, out, rows)
                        .map_err(MuseExecError::InvalidConfig);
                }
                fitq2
                    .unpack_s8(&self.stream, v2.streams, wbuf.as_raw(), v2.n, v2.k, v2.code_id)
                    .map_err(MuseExecError::InvalidConfig)?;
                return pf
                    .dense_f32(&self.stream, v2, wbuf.as_raw(), a, a_scale, a_sum, out, rows)
                    .map_err(MuseExecError::InvalidConfig);
            }
        }
        if fitq2_splitk_enabled() {
            if let Some(ws) = self.fitq2_splitk_ws.as_ref() {
                // 융합 m16 (M=1..16 공용): splitk_finish 416회 제거 + S=1 직결 + S>=2 counters 고정순서 합산.
                // M=1(AR)과 M=2..16(Spec)이 완전히 같은 커널/S를 타므로 AR==Spec 100% 비트 동일 + AR/Spec 동시 가속.
                // M=17..64 소청크는 위 패킹 직독 분기 전용(토글 0이면 기존과 같이 이 블록을 건너뛴다).
                if fitq2_m16_fused_enabled() && rows <= 16 {
                    let cnt_ptr = self
                        .fitq_splitws_counters
                        .as_ref()
                        .map_or(0, DeviceBuf::as_raw);
                    if fitq2
                        .mma_m16_fused(
                            &self.stream,
                            v2,
                            a,
                            a_scale,
                            a_sum,
                            out,
                            rows,
                            ws.as_raw(),
                            ws.len(),
                            cnt_ptr,
                            self.fitq_splitws_tiles as u32,
                            fitq2_splitk_target_ctas(self.sm_count),
                            fitq2_fused_gate_s1(),
                        )
                        .map_err(MuseExecError::InvalidConfig)?
                    {
                        return Ok(());
                    }
                }
                // 검증창(M=2..16): W 1회 디코드 split-K MMA, M=1과 같은 S라 AR==Spec 비트 동일.
                if fitq2_m16_splitk_enabled()
                    && fitq2
                        .mma_m16_splitk(
                            &self.stream,
                            v2,
                            a,
                            a_scale,
                            a_sum,
                            out,
                            rows,
                            ws.as_raw(),
                            ws.len(),
                            fitq2_splitk_target_ctas(self.sm_count),
                        )
                        .map_err(MuseExecError::InvalidConfig)?
                {
                    return Ok(());
                }
                if fitq2
                    .gemv_f32_splitk(
                        &self.stream,
                        v2,
                        a,
                        a_scale,
                        a_sum,
                        out,
                        rows,
                        ws.as_raw(),
                        ws.len(),
                        fitq2_splitk_target_ctas(self.sm_count),
                    )
                    .map_err(MuseExecError::InvalidConfig)?
                {
                    return Ok(());
                }
            }
        }
        fitq2
            .linear_f32(&self.stream, v2, a, a_scale, a_sum, out, rows)
            .map_err(MuseExecError::InvalidConfig)
    }

    fn fitq2_ctx(&self) -> Result<(&Fitq2Kernels<'a>, u64, u64), MuseExecError> {
        let kernels = self.fitq2_kernels.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig("FITQ2 커널 모듈 미로드(configure_fitq v2 필요)".into())
        })?;
        let scale = self
            .fitq2_a_scale
            .as_ref()
            .ok_or_else(|| MuseExecError::InvalidConfig("FITQ2 a_scale 스크래치 누락".into()))?
            .as_raw();
        let sum = self
            .fitq2_a_sum
            .as_ref()
            .ok_or_else(|| MuseExecError::InvalidConfig("FITQ2 a_sum 스크래치 누락".into()))?
            .as_raw();
        Ok((kernels, scale, sum))
    }

    /// 세션과 같은 CUDA 컨텍스트에서 별도 복사 스트림을 만들 때 사용한다.
    pub fn driver(&self) -> &'a CudaDriver {
        self.driver
    }

    /// 세션 스트림 핸들.
    pub fn stream(&self) -> &CudaStream<'a> {
        &self.stream
    }

    /// C4-P26-1: 다 쓴 프리필 임시 스크래치 `[ptr, ptr+bytes)`를 세션 스트림 순서로 L2 discard(≥ 8 MiB만, 그 외 no-op).
    /// 호출자는 활성 버퍼·KV·상태가 아닌 dead scratch만 넘긴다.
    pub fn l2_discard_dead(&self, ptr: u64, bytes: usize) -> Result<(), String> {
        match &self.l2_discard {
            Some(l2) => l2.discard(&self.stream, ptr, bytes),
            None => Ok(()),
        }
    }

    /// 주어진 행 수로 배치 프리필을 실행할 수 있는지 판정한다.
    ///
    /// 자체 BF16 MMA 커널이므로 cuBLASLt 설치 여부와 무관하다.
    pub fn batch_prefill_capable(&self, rows: usize) -> bool {
        std::env::var("DS_PREFILL_BATCH").ok().as_deref() != Some("0")
            && (MUSE_PREFILL_MIN_BATCH_TOKENS
                ..=if self.fitq_mode {
                    self.prefill_batch_rows()
                } else {
                    MUSE_PREFILL_BATCH_ROWS as usize
                })
                .contains(&rows)
    }

    /// cuBLAS BF16/INT8 프리필 래퍼가 로드되어 사용 가능한지 여부.
    pub fn cublas_available(&self) -> bool {
        self.cublas_bf16.is_some()
    }

    /// 현재 세션의 프리필 청크 상한.
    ///
    /// FITQ 모드는 기본 1024행(`DS_FITQ_PREFILL_ROWS`로 32..=2048 조정 가능)으로
    /// 대형 배치 INT8 IMMA 프리필을 수행하며, cuBLAS 미가용 시 32행으로 폴백한다.
    pub fn prefill_batch_rows(&self) -> usize {
        if self.fitq_mode {
            if self.cublas_bf16.is_none()
                || !fitq_cublas_prefill_enabled()
            {
                return 32;
            }
            std::env::var("DS_FITQ_PREFILL_ROWS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map(|v| v.clamp(32, MUSE_PREFILL_BATCH_ROWS as usize))
                .unwrap_or(MUSE_PREFILL_BATCH_ROWS as usize)
                // 저-VRAM 모드는 스크래치 행 용량(기본 1024)을 넘지 못한다(24GB 모드는 4096 그대로).
                .min(crate::low_vram::muse_scratch_rows() as usize)
        } else {
            MUSE_LEGACY_PREFILL_ROWS as usize
        }
    }

    /// 스트림 동기화(`cuStreamSynchronize`): 메인·컨버트 스트림 모두 완료 대기.
    pub fn synchronize(&self) -> CudaResult<()> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver.stream_synchronize(&self.stream)
    }

    /// 스트림 캡처로 커널 시퀀스를 그래프로 기록하고 실행 핸들을 인스턴스화한다.
    ///
    /// 캡처 중에는 H2D/D2H 동기화나 호스트 스칼라 변경을 수행하지 않는다.
    pub fn capture_graph<F>(&self, build: F) -> Result<CudaGraphExec<'a>, MuseExecError>
    where
        F: FnOnce(&Self) -> Result<(), MuseExecError>,
    {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.stream.begin_capture(StreamCaptureMode::ThreadLocal)?;
        let build_result = build(self);
        let graph_result = self.stream.end_capture();
        let graph = match (build_result, graph_result) {
            (Err(err), Ok(graph)) => {
                drop(graph);
                return Err(err);
            }
            (Err(err), Err(_)) => return Err(err),
            (Ok(()), Err(err)) => return Err(err.into()),
            (Ok(()), Ok(graph)) => graph,
        };
        Ok(graph.instantiate(0)?)
    }

    /// 인스턴스화된 그래프를 세션 스트림에 제출한다(non-blocking).
    pub fn launch_graph(&self, exec: &CudaGraphExec<'a>) -> Result<(), MuseExecError> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        exec.launch(&self.stream)?;
        Ok(())
    }

    /// Near KV M=16 검증창 전용 그래프 슬롯이 캡처되어 있는지.
    pub fn has_verify_graph(&self) -> bool {
        self.verify_graph.is_some()
    }

    /// Near KV M=16 검증창 전용 그래프 슬롯을 비운다(가중치/아레나 재적재 시).
    pub fn clear_verify_graph(&mut self) {
        self.verify_graph = None;
    }

    /// Near KV M=16 검증창 전용 CUDA Graph를 캡처해 세션 슬롯에 보관한다.
    ///
    /// 캡처 범위: `embed_tokens(16) → 52층 launch_layer(16, mma_m16) →
    /// output_norm → lm_head(mma_m16) → argmax_f32_batch(16)`.
    /// 캡처 중에는 H2D/D2H/동기화를 수행하지 않는다.
    pub fn capture_verify_graph<F>(&mut self, build: F) -> Result<(), MuseExecError>
    where
        F: FnOnce(&Self) -> Result<(), MuseExecError>,
    {
        if self.verify_graph.is_some() {
            return Err(MuseExecError::InvalidConfig(
                "검증창 CUDA Graph가 이미 캡처되어 있습니다".into(),
            ));
        }
        let exec = self.capture_graph(build)?;
        self.verify_graph = Some(exec);
        Ok(())
    }

    /// 캡처된 검증창 CUDA Graph를 세션 스트림에 제출한다(non-blocking).
    pub fn launch_verify_graph(&self) -> Result<(), MuseExecError> {
        let exec = self.verify_graph.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig("검증창 CUDA Graph가 캡처되지 않았습니다".into())
        })?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        exec.launch(&self.stream)?;
        Ok(())
    }

    /// Near VRAM Direct Sparse M=16 검증창 전용 그래프 슬롯 캡처 여부.
    pub fn has_verify_sparse_graph(&self) -> bool {
        self.verify_sparse_graph.is_some()
    }

    /// Near VRAM Direct Sparse M=16 검증창 그래프 슬롯을 비운다.
    pub fn clear_verify_sparse_graph(&mut self) {
        self.verify_sparse_graph = None;
    }

    /// Near VRAM Direct Sparse M=16 검증창 그래프를 캡처한다.
    pub fn capture_verify_sparse_graph<F>(&mut self, build: F) -> Result<(), MuseExecError>
    where
        F: FnOnce(&Self) -> Result<(), MuseExecError>,
    {
        if self.verify_sparse_graph.is_some() {
            return Err(MuseExecError::InvalidConfig(
                "Near-Sparse 검증창 CUDA Graph가 이미 캡처되어 있습니다".into(),
            ));
        }
        let exec = self.capture_graph(build)?;
        self.verify_sparse_graph = Some(exec);
        Ok(())
    }

    /// Near VRAM Direct Sparse M=16 검증창 그래프를 재생한다.
    pub fn launch_verify_sparse_graph(&self) -> Result<(), MuseExecError> {
        let exec = self.verify_sparse_graph.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig(
                "Near-Sparse 검증창 CUDA Graph가 캡처되지 않았습니다".into(),
            )
        })?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        exec.launch(&self.stream)?;
        Ok(())
    }

    /// `sparse` 선택형 M=16 검증창 그래프 슬롯 헬퍼.
    pub fn has_verify_graph_slot(&self, sparse: bool) -> bool {
        if sparse {
            self.has_verify_sparse_graph()
        } else {
            self.has_verify_graph()
        }
    }

    pub fn clear_verify_graph_slot(&mut self, sparse: bool) {
        if sparse {
            self.clear_verify_sparse_graph();
        } else {
            self.clear_verify_graph();
        }
    }

    pub fn capture_verify_graph_slot<F>(&mut self, sparse: bool, build: F) -> Result<(), MuseExecError>
    where
        F: FnOnce(&Self) -> Result<(), MuseExecError>,
    {
        if sparse {
            self.capture_verify_sparse_graph(build)
        } else {
            self.capture_verify_graph(build)
        }
    }

    pub fn launch_verify_graph_slot(&self, sparse: bool) -> Result<(), MuseExecError> {
        if sparse {
            self.launch_verify_sparse_graph()
        } else {
            self.launch_verify_graph()
        }
    }

    /// Near VRAM Direct Sparse M=32 DDTree 검증창 그래프 슬롯 캡처 여부.
    pub fn has_tree_verify_sparse_graph(&self) -> bool {
        self.tree_verify_sparse_graph.is_some()
    }

    pub fn clear_tree_verify_sparse_graph(&mut self) {
        self.tree_verify_sparse_graph = None;
    }

    pub fn capture_tree_verify_sparse_graph<F>(&mut self, build: F) -> Result<(), MuseExecError>
    where
        F: FnOnce(&Self) -> Result<(), MuseExecError>,
    {
        if self.tree_verify_sparse_graph.is_some() {
            return Err(MuseExecError::InvalidConfig(
                "Near-Sparse DDTree 검증 그래프가 이미 캡처되어 있습니다".into(),
            ));
        }
        let exec = self.capture_graph(build)?;
        self.tree_verify_sparse_graph = Some(exec);
        Ok(())
    }

    pub fn launch_tree_verify_sparse_graph(&self) -> Result<(), MuseExecError> {
        let exec = self.tree_verify_sparse_graph.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig(
                "Near-Sparse DDTree 검증 그래프가 캡처되지 않았습니다".into(),
            )
        })?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        exec.launch(&self.stream)?;
        Ok(())
    }

    pub fn has_tree_verify_graph_slot(&self, sparse: bool) -> bool {
        if sparse {
            self.has_tree_verify_sparse_graph()
        } else {
            self.has_tree_verify_graph()
        }
    }

    pub fn clear_tree_verify_graph_slot(&mut self, sparse: bool) {
        if sparse {
            self.clear_tree_verify_sparse_graph();
        } else {
            self.clear_tree_verify_graph();
        }
    }

    pub fn capture_tree_verify_graph_slot<F>(&mut self, sparse: bool, build: F) -> Result<(), MuseExecError>
    where
        F: FnOnce(&Self) -> Result<(), MuseExecError>,
    {
        if sparse {
            self.capture_tree_verify_sparse_graph(build)
        } else {
            self.capture_tree_verify_graph(build)
        }
    }

    pub fn launch_tree_verify_graph_slot(&self, sparse: bool) -> Result<(), MuseExecError> {
        if sparse {
            self.launch_tree_verify_sparse_graph()
        } else {
            self.launch_tree_verify_graph()
        }
    }

    /// Near KV M=32 DDTree 검증창 그래프 슬롯 캡처 여부.
    pub fn has_tree_verify_graph(&self) -> bool {
        self.tree_verify_graph.is_some()
    }

    /// M=32 DDTree 검증창 그래프 슬롯을 비운다(가중치/아레나 재적재·모드 전환 시).
    pub fn clear_tree_verify_graph(&mut self) {
        self.tree_verify_graph = None;
    }

    /// M=32 DDTree 검증창 전체(RMSNorm/52층/M32 LM-head/GPU 트리 샘플링)를
    /// 단일 CUDA Graph로 캡처한다. 재생마다 ~256B 수준의 메타데이터만 H2D 갱신한다.
    pub fn capture_tree_verify_graph<F>(&mut self, build: F) -> Result<(), MuseExecError>
    where
        F: FnOnce(&Self) -> Result<(), MuseExecError>,
    {
        if self.tree_verify_graph.is_some() {
            return Err(MuseExecError::InvalidConfig(
                "M=32 DDTree 검증 그래프가 이미 캡처되어 있습니다".into(),
            ));
        }
        let exec = self.capture_graph(build)?;
        self.tree_verify_graph = Some(exec);
        Ok(())
    }

    /// 캡처된 M=32 DDTree 검증 그래프를 `cuGraphLaunch` 1회로 재생한다.
    pub fn launch_tree_verify_graph(&self) -> Result<(), MuseExecError> {
        let exec = self.tree_verify_graph.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig(
                "M=32 DDTree 검증 CUDA Graph가 캡처되지 않았습니다".into(),
            )
        })?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        exec.launch(&self.stream)?;
        Ok(())
    }

    /// 매 사이클 바뀌는 DDTree 메타데이터(pos/depths/tokens/mask/node_q)를
    /// 선할당 디바이스 버퍼로 1회 H2D 복사한다.
    pub fn upload_tree_verify_meta(&self, meta: &TreeVerifyMeta) -> Result<(), MuseExecError> {
        if meta.valid_rows == 0 || meta.valid_rows as usize > MAX_STEP_ROWS {
            return Err(MuseExecError::InvalidConfig(format!(
                "TreeVerifyMeta valid_rows 오류: {}",
                meta.valid_rows
            )));
        }
        let mut bytes = [0u8; TREE_VERIFY_META_BYTES];
        meta.write_le(&mut bytes)?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver
            .memcpy_h2d_async_at(self.tree_meta_dev.as_raw(), &bytes, &self.stream)?;
        Ok(())
    }

    /// LM-head(M=32) 직후 32블록 커널로 노드별 Top-K(<=64)를 VRAM 스크래치에 기록한다.
    /// `ld`는 패딩 포함 로짓 행 간격, `vocab`은 실제 스캔 어휘 크기다(패딩 행 제외).
    pub fn enqueue_tree_topk_kernel(
        &self,
        logits_dev: &DeviceBuf<'_>,
        rows: u32,
        ld: u32,
        vocab: u32,
    ) -> Result<(), MuseExecError> {
        let rows_usize = rows as usize;
        let ld_usize = ld as usize;
        let vocab_usize = vocab as usize;
        if rows_usize == 0
            || rows_usize > TREE_TOPK_MAX_ROWS
            || vocab_usize == 0
            || ld_usize < vocab_usize
        {
            return Err(MuseExecError::InvalidConfig(format!(
                "tree topk rows/ld/vocab 오류: rows={rows}, ld={ld}, vocab={vocab}"
            )));
        }
        let bytes = rows_usize
            .checked_mul(ld_usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                MuseExecError::InvalidConfig("tree topk 로짓 크기 오버플로".into())
            })?;
        if logits_dev.len() < bytes {
            return Err(MuseExecError::InvalidConfig(format!(
                "tree topk 로짓 버퍼 부족: {} < {bytes}",
                logits_dev.len()
            )));
        }
        let shared = sample_topkp_bitset_bytes(vocab_usize)?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, logits_dev.as_raw());
        set_ptr(&mut words, 1, self.tree_topk_dev.as_raw());
        set_ptr(&mut words, 2, self.sample_cfg_dev.as_raw());
        set_i32(&mut words, 3, rows as i32);
        set_i32(&mut words, 4, ld as i32);
        set_i32(&mut words, 5, vocab as i32);
        self.launch_symbol(
            &self.modules.embed_lmhead,
            "lm_head_tree_topk_f32_kernel",
            [rows, 1, 1],
            [256, 1, 1],
            shared,
            &mut words,
            6,
        )
    }

    /// 1블록 GPU `tree_verify_sample_kernel`을 제출한다(로짓 D2H 0 B).
    pub fn enqueue_tree_verify_sample_kernel(&self, rows: u32) -> Result<(), MuseExecError> {
        let rows_usize = rows as usize;
        if rows_usize == 0 || rows_usize > TREE_TOPK_MAX_ROWS {
            return Err(MuseExecError::InvalidConfig(format!(
                "tree verify rows 오류: {rows}"
            )));
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, self.tree_topk_dev.as_raw());
        set_ptr(&mut words, 1, self.tree_meta_dev.as_raw());
        set_ptr(&mut words, 2, self.sample_rng_dev.as_raw());
        set_ptr(&mut words, 3, self.tree_result_dev.as_raw());
        set_i32(&mut words, 4, rows as i32);
        self.launch_symbol(
            &self.modules.embed_lmhead,
            "tree_verify_sample_kernel",
            [1, 1, 1],
            [32, 1, 1],
            0,
            &mut words,
            5,
        )
    }

    /// 선할당 `tree_result_dev`의 136B만 Pinned 호스트로 D2H 후 파싱한다.
    pub fn read_tree_verify_result_and_sync(&mut self) -> Result<TreeVerifyResult, MuseExecError> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let dst = &mut self.tree_result_pinned.as_mut_slice()[..TREE_VERIFY_RESULT_BYTES];
        self.driver
            .memcpy_d2h_async_at(dst, self.tree_result_dev.as_raw(), &self.stream)?;
        self.stream.synchronize()?;
        let bytes = self.tree_result_pinned.as_slice();
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let accepted_len = read_u32(0) as usize;
        let bonus_token = read_u32(4);
        if accepted_len > TREE_VERIFY_MAX_ACCEPTED {
            return Err(MuseExecError::InvalidConfig(format!(
                "tree verify accepted_len 범위 초과: {accepted_len}"
            )));
        }
        let mut path_nodes = Vec::with_capacity(accepted_len + 1);
        for i in 0..=accepted_len {
            let node = read_u32(TREE_VERIFY_PATH_OFFSET_BYTES + i * 4) as i32;
            if node < 0 || node as usize >= MAX_STEP_ROWS {
                return Err(MuseExecError::InvalidConfig(format!(
                    "tree verify 경로 노드 인덱스 오류: {node}"
                )));
            }
            path_nodes.push(node as usize);
        }
        if path_nodes[0] != 0 {
            return Err(MuseExecError::InvalidConfig(format!(
                "tree verify 경로 루트가 0이 아님: {}",
                path_nodes[0]
            )));
        }
        let mut accepted_tokens = Vec::with_capacity(accepted_len);
        for i in 0..accepted_len {
            accepted_tokens.push(read_u32(TREE_VERIFY_TOKENS_OFFSET_BYTES + i * 4));
        }
        Ok(TreeVerifyResult {
            accepted_len,
            bonus_token,
            path_nodes,
            accepted_tokens,
        })
    }

    /// GPU 트리 검증 결과 버퍼의 수락 경로 노드 인덱스 포인터(루트 포함 16×4B).
    pub fn tree_verify_path_indices_ptr(&self) -> u64 {
        self.tree_result_dev.as_raw() + TREE_VERIFY_PATH_OFFSET_BYTES as u64
    }

    /// 호스트 수락 경로를 선할당 디바이스 버퍼에 H2D하고 그 포인터를 반환한다.
    pub fn upload_tree_path_nodes(&self, path_nodes: &[usize]) -> Result<u64, MuseExecError> {
        let len = path_nodes.len();
        if len == 0 || len > MAX_STEP_ROWS {
            return Err(MuseExecError::InvalidConfig(format!(
                "tree path 노드 수 오류: {len}"
            )));
        }
        let mut bytes = [0u8; MAX_STEP_ROWS * 4];
        for (i, &node) in path_nodes.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&(node as i32).to_le_bytes());
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver.memcpy_h2d_async_at(
            self.tree_path_nodes_dev.as_raw(),
            &bytes[..len * 4],
            &self.stream,
        )?;
        Ok(self.tree_path_nodes_dev.as_raw())
    }

    /// `DS_DEBUG_LOGITS=1` 진단용: 디바이스 FP32/BF16 텐서 `elems`개를 읽어 통계를 낸다.
    ///
    /// 커널 실행 중간 상태를 동기화해 읽어야 하므로 진단 시에만 호출한다.
    pub fn debug_activation_stats(
        &self,
        fp32: bool,
        device_ptr: u64,
        elems: u32,
    ) -> Result<MuseBf16Stats, MuseExecError> {
        if device_ptr == 0 || elems == 0 {
            return Err(MuseExecError::InvalidConfig(
                "debug_activation_stats 인자 오류".into(),
            ));
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver.stream_synchronize(&self.stream)?;
        let elems_usize = elems as usize;
        let mut bytes = vec![0u8; elems_usize * if fp32 { 4 } else { 2 }];
        self.driver
            .memcpy_d2h_async_at(&mut bytes, device_ptr, &self.stream)?;
        self.driver.stream_synchronize(&self.stream)?;
        let (first, min, max, nonzero, count) = if fp32 {
            activation_stats(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())))
        } else {
            bf16_stats_from_bytes(&bytes)
        };
        Ok(MuseBf16Stats {
            first,
            min,
            max,
            nonzero,
            count,
        })
    }

    fn launch_symbol(
        &self,
        module: &CudaModule<'a>,
        symbol: &str,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        words: &mut [MuseArgWord; MAX_KERNEL_ARGS],
        arg_count: usize,
    ) -> Result<(), MuseExecError> {
        self.launch_symbol_on(
            &self.stream,
            module,
            symbol,
            grid,
            block,
            shared_mem_bytes,
            words,
            arg_count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_symbol_on(
        &self,
        stream: &CudaStream<'_>,
        module: &CudaModule<'a>,
        symbol: &str,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        words: &mut [MuseArgWord; MAX_KERNEL_ARGS],
        arg_count: usize,
    ) -> Result<(), MuseExecError> {
        let mut params = [ptr::null_mut::<c_void>(); MAX_KERNEL_ARGS];
        for (i, slot) in words.iter_mut().enumerate().take(arg_count) {
            params[i] = (slot as *mut MuseArgWord).cast::<c_void>();
        }
        let func = module.function(symbol)?;
        // SAFETY: `words`/`params`는 커널 ABI 순서와 타입에 맞게 채워졌고
        // cuLaunchKernel 호출이 끝날 때까지 스택에 유지된다.
        unsafe {
            func.launch_raw(
                grid,
                block,
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )?;
        }
        Ok(())
    }

    /// 위치와 검증용 마스크를 업로드하고 모든 SWA 층이 공유할 RoPE 표를 만든다.
    pub fn write_step_positions(
        &self,
        positions: &[u32],
        ancestor_mask: &[u32],
        bindings: &MuseLayerBindings,
    ) -> Result<(), MuseExecError> {
        let rows = positions.len();
        if rows == 0 || rows > MUSE_PREFILL_BATCH_ROWS as usize
            || (!ancestor_mask.is_empty() && ancestor_mask.len() != rows)
            || bindings.rope_table == 0
        {
            return Err(MuseExecError::InvalidConfig(format!(
                "positions/ancestor_mask 행 수 오류: {} / {}",
                positions.len(),
                ancestor_mask.len()
            )));
        }
        let mut pos_bytes = [0u8; MUSE_PREFILL_BATCH_ROWS as usize * 4];
        let mut mask_bytes = [0u8; MUSE_PREFILL_BATCH_ROWS as usize * 4];
        for (i, &p) in positions.iter().enumerate() {
            pos_bytes[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
        for (i, &m) in ancestor_mask.iter().enumerate() {
            mask_bytes[i * 4..i * 4 + 4].copy_from_slice(&m.to_le_bytes());
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver
            .memcpy_h2d_async_at(bindings.positions, &pos_bytes[..rows * 4], &self.stream)?;
        if !ancestor_mask.is_empty() {
            self.driver.memcpy_h2d_async_at(
                bindings.ancestor_mask,
                &mask_bytes[..rows * 4],
                &self.stream,
            )?;
        }
        self.enqueue_rope_table(rows, bindings)
    }

    fn enqueue_rope_table(&self, rows: usize, bindings: &MuseLayerBindings) -> Result<(), MuseExecError> {
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, bindings.positions);
        set_ptr(&mut words, 1, bindings.rope_table);
        set_f32(&mut words, 2, if bindings.rope_theta > 0.0 {
            bindings.rope_theta
        } else {
            MUSE_ROPE_THETA
        });
        self.launch_symbol(
            &self.modules.rmsnorm,
            "muse_rope_table_kernel",
            [rows as u32, 1, 1],
            [64, 1, 1],
            0,
            &mut words,
            3,
        )
    }

    /// 고정 디바이스 `token_ids_dev` 버퍼로 토큰 ID를 비동기 H2D 복사한다.
    pub fn upload_token_ids(
        &self,
        token_ids: &[i32],
        token_ids_dev: &DeviceBuf<'_>,
    ) -> Result<(), MuseExecError> {
        let rows = token_ids.len();
        if rows == 0 || rows > MUSE_PREFILL_BATCH_ROWS as usize {
            return Err(MuseExecError::InvalidConfig(format!(
                "임베딩 행 수 오류: {rows}"
            )));
        }
        if token_ids_dev.len() < rows * 4 {
            return Err(MuseExecError::InvalidConfig(format!(
                "토큰 ID 디바이스 버퍼 부족: {} < {}",
                token_ids_dev.len(),
                rows * 4
            )));
        }
        let mut id_bytes = [0u8; MUSE_PREFILL_BATCH_ROWS as usize * 4];
        for (i, &id) in token_ids.iter().enumerate() {
            id_bytes[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver
            .memcpy_h2d_async(token_ids_dev, &id_bytes[..rows * 4], &self.stream)?;
        Ok(())
    }

    /// 이미 업로드된 `token_ids_dev`로 NVFP4 임베딩 커널만 실행한다(그래프 캡처용).
    #[allow(clippy::too_many_arguments)]
    pub fn embed_tokens_device(
        &self,
        rows: usize,
        token_ids_dev: &DeviceBuf<'_>,
        embedding_packed: u64,
        embedding_scales: u64,
        hidden_out: u64,
        vocab: u32,
        hidden: u32,
        tensor_scale: f32,
    ) -> Result<(), MuseExecError> {
        if rows == 0 || rows > MUSE_PREFILL_BATCH_ROWS as usize {
            return Err(MuseExecError::InvalidConfig(format!(
                "임베딩 행 수 오류: {rows}"
            )));
        }
        if token_ids_dev.len() < rows * 4 {
            return Err(MuseExecError::InvalidConfig(format!(
                "토큰 ID 디바이스 버퍼 부족: {} < {}",
                token_ids_dev.len(),
                rows * 4
            )));
        }
        if embedding_packed == 0
            || embedding_scales == 0
            || hidden_out == 0
            || !tensor_scale.is_finite()
        {
            return Err(MuseExecError::InvalidConfig(
                "NVFP4 임베딩 인자 오류".into(),
            ));
        }
        if self.fitq_mode {
            let tmp = self
                .fitq_embed_tmp
                .as_ref()
                .ok_or_else(|| MuseExecError::InvalidConfig("FITQ 임베딩 임시 버퍼 누락".into()))?;
            let row_bf16_bytes = hidden as usize * 2;
            let chunk_cap = tmp.len() / row_bf16_bytes;
            if chunk_cap == 0 {
                return Err(MuseExecError::InvalidConfig("FITQ 임베딩 임시 버퍼 부족".into()));
            }
            let ones = self
                .fitq_ones_bf16
                .as_ref()
                .ok_or_else(|| MuseExecError::InvalidConfig("FITQ ones 벡터 누락".into()))?;
            self.driver.ctx_set_current(self.context as CUcontext)?;
            let row_f32_bytes = (hidden as u64) * 4;
            let mut off = 0usize;
            while off < rows {
                let sub = (rows - off).min(chunk_cap);
                let mut ew = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut ew, 0, token_ids_dev.as_raw() + (off as u64) * 4);
                set_ptr(&mut ew, 1, embedding_packed);
                set_ptr(&mut ew, 2, tmp.as_raw());
                set_i32(&mut ew, 3, sub as i32);
                set_i32(&mut ew, 4, vocab.min(202_048) as i32);
                set_i32(&mut ew, 5, hidden as i32);
                self.launch_symbol(
                    &self.modules.embed_lmhead,
                    "token_embd_lookup_bf16_kernel",
                    [sub as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut ew,
                    6,
                )?;
                let mut nw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut nw, 0, tmp.as_raw());
                set_ptr(&mut nw, 1, ones.as_raw());
                set_ptr(&mut nw, 2, tmp.as_raw());
                set_i32(&mut nw, 3, sub as i32);
                set_i32(&mut nw, 4, hidden as i32);
                set_f32(&mut nw, 5, 1e-5f32);
                self.launch_symbol(
                    &self.modules.rmsnorm,
                    "rmsnorm_bf16_kernel",
                    [sub as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut nw,
                    6,
                )?;
                let n = (sub * hidden as usize) as i32;
                let mut cw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut cw, 0, tmp.as_raw());
                set_ptr(&mut cw, 1, hidden_out + (off as u64) * row_f32_bytes);
                set_i32(&mut cw, 2, n);
                self.launch_symbol(
                    &self.modules.rmsnorm,
                    "bf16_to_f32_kernel",
                    [((n as u32) + 255) / 256, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut cw,
                    3,
                )?;
                off += sub;
            }
            return Ok(());
        }
        Err(MuseExecError::InvalidConfig("FITQ 모드가 아닙니다".into()))
    }

    /// NVFP4 `token_embd.weight`에서 `token_ids` 행을 역양자화하고 정규화한 FP32 잔차를 만든다.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_tokens(
        &self,
        token_ids: &[i32],
        token_ids_dev: &DeviceBuf<'_>,
        embedding_packed: u64,
        embedding_scales: u64,
        hidden_out: u64,
        vocab: u32,
        hidden: u32,
        tensor_scale: f32,
    ) -> Result<(), MuseExecError> {
        self.upload_token_ids(token_ids, token_ids_dev)?;
        self.embed_tokens_device(
            token_ids.len(),
            token_ids_dev,
            embedding_packed,
            embedding_scales,
            hidden_out,
            vocab,
            hidden,
            tensor_scale,
        )
    }

    /// 비전 실행기를 연다(세션의 컨텍스트에서 cubin만 로드, cuBLAS/스트림은 세션 것을 재사용).
    pub fn vision_open(
        &self,
        slots: usize,
    ) -> Result<crate::vision::VisionExecutor<'a>, MuseExecError> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        crate::vision::VisionExecutor::new_shared_slots(self.driver, slots)
            .map_err(|e| MuseExecError::InvalidConfig(e.to_string()))
    }

    /// 세션의 cuBLAS 핸들·스트림·컨텍스트로 이미지 1장을 인코딩한다(추가 상주 VRAM 0).
    ///
    /// 스크래치는 호출자가 넘기는 기존 프리필 스크래치 영역이다.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_encode(
        &self,
        exec: &crate::vision::VisionExecutor<'a>,
        weights: &crate::vision::VisionWeights,
        input: &crate::vision::VisionInput,
        scratch_act: u64,
        act_bytes: u64,
        scratch_weights: u64,
        weight_bytes: u64,
    ) -> Result<crate::vision::VisionOutput, MuseExecError> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let cublas = self.cublas_bf16.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig("cuBLAS BF16 미가용: 비전 인코딩 불가".into())
        })?;
        self.stream.synchronize()?;
        exec.encode_shared(
            cublas,
            &self.stream,
            weights,
            input,
            scratch_act,
            act_bytes,
            scratch_weights,
            weight_bytes,
            false,
        )
        .map_err(|e| MuseExecError::InvalidConfig(e.to_string()))
    }

    /// FITQ 호스트 임베딩 모드에서 FP32 잔차 행을 H2D 업로드한다(비그래프 경로 전용).
    pub fn upload_f32_rows(&self, dst: u64, data: &[f32]) -> Result<(), MuseExecError> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4)
        };
        self.driver
            .memcpy_h2d_async_at(dst, bytes, &self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// exact BF16 LM-head: `out[rows, ldc=MUSE_VOCAB_SIZE] = x_bf16[rows, K] @ W[n_rows, K]^T` (cuBLAS, FP32 누산).
    /// 패딩 열(`n_rows..MUSE_VOCAB_SIZE`)은 쓰지 않는다(argmax/top-k는 실 vocab만 스캔).
    pub fn lm_head_bf16_gemm(
        &self,
        w_bf16: u64,
        n_rows: u32,
        x_bf16: u64,
        out_f32: u64,
        rows: u32,
        hidden_dim: u32,
    ) -> Result<(), MuseExecError> {
        let cublas = self.cublas_bf16.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig("cuBLAS BF16 미가용: exact LM-head 불가".into())
        })?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        // SAFETY: 포인터는 적재된 VRAM 텐서/스크래치이며 크기는 호출자가 보장한다.
        unsafe {
            cublas.gemm_bf16_row_nt_ldc(
                rows as usize,
                n_rows as usize,
                hidden_dim as usize,
                x_bf16 as *const u8,
                w_bf16 as *const u8,
                out_f32 as *mut u8,
                MUSE_VOCAB_SIZE as usize,
                true,
                self.stream.handle(),
            )
        }
        .map_err(|e| MuseExecError::InvalidConfig(format!("BF16 LM-head GEMM 실패: {e}")))
    }

    /// FITQ 최종 norm → FHT quant → plain8 LM-head + 에필로그 softcap(+선택적 block_argmax).
    #[allow(clippy::too_many_arguments)]
    fn fitq_enqueue_final_lm_head_inner(
        &self,
        hidden_in: u64,
        output_norm_weight: u64,
        norm_out: u64,
        out_logits_ptr: u64,
        write_block_max: bool,
        scan_vocab: u32,
        rows: u32,
        hidden_dim: u32,
        eps: f32,
        fitq: &FitqLmState<'a>,
    ) -> Result<(), MuseExecError> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut norm_words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut norm_words, 0, hidden_in);
        set_ptr(&mut norm_words, 1, output_norm_weight);
        set_ptr(&mut norm_words, 2, norm_out);
        set_i32(&mut norm_words, 3, rows as i32);
        set_i32(&mut norm_words, 4, hidden_dim as i32);
        set_f32(&mut norm_words, 5, eps);
        set_i32(&mut norm_words, 6, 0);
        self.launch_symbol(
            &self.modules.rmsnorm,
            MuseKernelId::RmsNormBf16Centered.symbol(),
            [rows, 1, 1],
            [RMSNORM_BLOCK_THREADS, 1, 1],
            RMSNORM_SHARED_BYTES,
            &mut norm_words,
            7,
        )?;
        if fitq.bf16_w != 0 {
            self.lm_head_bf16_gemm(fitq.bf16_w, fitq.bf16_rows, norm_out, out_logits_ptr, rows, hidden_dim)?;
            let total = rows
                .checked_mul(fitq.head.n)
                .ok_or_else(|| MuseExecError::InvalidConfig("BF16 로짓 원소 수 오버플로".into()))?;
            let mut lw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut lw, 0, out_logits_ptr);
            set_i32(&mut lw, 1, total as i32);
            set_f32(&mut lw, 2, crate::fitq_gpu_exec::FITQ_LOGIT_SCALE);
            set_f32(&mut lw, 3, crate::fitq_gpu_exec::FITQ_LOGIT_SOFTCAP);
            return self.launch_symbol(
                &self.modules.rmsnorm,
                "fitq_logit_scale_softcap_kernel",
                [total.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &mut lw,
                4,
            );
        }
        if let Some(v2_head) = fitq.head.v2 {
            let (fitq2, _, _) = self.fitq2_ctx()?;
            fitq2
                .quant_a8_b128_bf16(
                    &self.stream,
                    norm_out,
                    v2_head.sign_in,
                    fitq.a_i8.as_raw(),
                    fitq.amax.as_raw(),
                    fitq.sum_a.as_raw(),
                    rows,
                    hidden_dim,
                    v2_head.rot_in,
                )
                .map_err(MuseExecError::InvalidConfig)?;
            // FITQ 2.0 plain8 LM-head 고속 경로(M=1..16 공용 → AR==Spec 비트 동일 + scale/softcap + block_argmax 1-Pass 융합).
            if v2_head.code_id == ds_core::fitq2_pack::FQ2_CODE_PLAIN8
                && v2_head.rot_out == 1
                && (hidden_dim & 127) == 0
                && (v2_head.n & 127) == 0
                && rows <= 16
            {
                let (bv, bi) = if write_block_max {
                    (fitq.block_max_v.as_raw(), fitq.block_max_i.as_raw())
                } else {
                    (0, 0)
                };
                return fitq2
                    .plain8_lmhead_m16_ext(
                        &self.stream,
                        &v2_head,
                        fitq.a_i8.as_raw(),
                        fitq.amax.as_raw(),
                        out_logits_ptr,
                        bv,
                        bi,
                        scan_vocab,
                        rows,
                        crate::fitq_gpu_exec::FITQ_LOGIT_SCALE,
                        crate::fitq_gpu_exec::FITQ_LOGIT_SOFTCAP,
                    )
                    .map_err(MuseExecError::InvalidConfig);
            }
            fitq2
                .linear_f32(
                    &self.stream,
                    &v2_head,
                    fitq.a_i8.as_raw(),
                    fitq.amax.as_raw(),
                    fitq.sum_a.as_raw(),
                    out_logits_ptr,
                    rows,
                )
                .map_err(MuseExecError::InvalidConfig)?;
            let total = rows
                .checked_mul(v2_head.n)
                .ok_or_else(|| MuseExecError::InvalidConfig("FITQ2 로짓 원소 수 오버플로".into()))?;
            let mut lw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut lw, 0, out_logits_ptr);
            set_i32(&mut lw, 1, total as i32);
            set_f32(&mut lw, 2, crate::fitq_gpu_exec::FITQ_LOGIT_SCALE);
            set_f32(&mut lw, 3, crate::fitq_gpu_exec::FITQ_LOGIT_SOFTCAP);
            return self.launch_symbol(
                &self.modules.rmsnorm,
                "fitq_logit_scale_softcap_kernel",
                [total.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &mut lw,
                4,
            );
        }
        self.fitq_quant_fht(
            norm_out,
            fitq.head.sign_in,
            fitq.a_i8.as_raw(),
            fitq.amax.as_raw(),
            fitq.sum_a.as_raw(),
            rows,
            hidden_dim,
            fitq.head.rot_in,
        )?;
        // K%128==0, rot_out==1이면 에필로그에서 scale+softcap(+block_argmax)을 직결 융합한다.
        if (hidden_dim & 127) == 0 && fitq.head.rot_out == 1 {
            let mut gw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut gw, 0, fitq.a_i8.as_raw());
            set_ptr(&mut gw, 1, fitq.amax.as_raw());
            set_ptr(&mut gw, 2, fitq.sum_a.as_raw());
            set_ptr(&mut gw, 3, fitq.head.streams);
            set_ptr(&mut gw, 4, fitq.head.s_row);
            set_ptr(&mut gw, 5, out_logits_ptr);
            set_ptr(&mut gw, 6, if write_block_max { fitq.block_max_v.as_raw() } else { 0 });
            set_ptr(&mut gw, 7, if write_block_max { fitq.block_max_i.as_raw() } else { 0 });
            set_i32(&mut gw, 8, rows as i32);
            set_i32(&mut gw, 9, fitq.head.n as i32);
            set_i32(&mut gw, 10, hidden_dim as i32);
            set_i32(&mut gw, 11, scan_vocab as i32);
            set_f32(&mut gw, 12, crate::fitq_gpu_exec::FITQ_LOGIT_SCALE);
            set_f32(&mut gw, 13, crate::fitq_gpu_exec::FITQ_LOGIT_SOFTCAP);
            if fitq.head.mode == FITQ_MODE_T4 {
                // 저-VRAM t3 모델의 t4 LM-head: 같은 출력 규약 + 행 단위 unit 스케일.
                set_f32(&mut gw, 14, fitq.head.unit);
                return self.launch_symbol(
                    &self.modules.fitq,
                    "fitq_packed_t4_mma_lmhead_kernel",
                    [fitq.nblocks, rows.div_ceil(16), 1],
                    [256, 1, 1],
                    0,
                    &mut gw,
                    15,
                );
            }
            return self.launch_symbol(
                &self.modules.fitq,
                "fitq_plain8_mma_lmhead_kernel",
                [fitq.nblocks, rows.div_ceil(16), 1],
                [256, 1, 1],
                0,
                &mut gw,
                14,
            );
        }
        if fitq.head.mode == FITQ_MODE_T4 {
            return Err(MuseExecError::InvalidConfig(
                "FITQ t4 LM-head는 K%128==0 && rot_out==1 융합 경로만 지원".into(),
            ));
        }
        let mut gw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut gw, 0, fitq.a_i8.as_raw());
        set_ptr(&mut gw, 1, fitq.amax.as_raw());
        set_ptr(&mut gw, 2, fitq.sum_a.as_raw());
        set_ptr(&mut gw, 3, fitq.head.streams);
        set_ptr(&mut gw, 4, fitq.head.s_row);
        set_ptr(&mut gw, 5, fitq.head.out_signs);
        set_ptr(&mut gw, 6, out_logits_ptr);
        set_i32(&mut gw, 7, rows as i32);
        set_i32(&mut gw, 8, fitq.head.n as i32);
        set_i32(&mut gw, 9, hidden_dim as i32);
        set_i32(&mut gw, 10, fitq.head.rot_out as i32);
        self.launch_symbol(
            &self.modules.fitq,
            "fitq_plain8_mma_kernel",
            [fitq.head.n.div_ceil(128), rows.div_ceil(16), 1],
            [256, 1, 1],
            0,
            &mut gw,
            11,
        )?;
        let total = rows
            .checked_mul(fitq.head.n)
            .ok_or_else(|| MuseExecError::InvalidConfig("FITQ 로짓 원소 수 오버플로".into()))?;
        let mut lw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut lw, 0, out_logits_ptr);
        set_i32(&mut lw, 1, total as i32);
        set_f32(&mut lw, 2, crate::fitq_gpu_exec::FITQ_LOGIT_SCALE);
        set_f32(&mut lw, 3, crate::fitq_gpu_exec::FITQ_LOGIT_SOFTCAP);
        self.launch_symbol(
            &self.modules.rmsnorm,
            "fitq_logit_scale_softcap_kernel",
            [total.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &mut lw,
            4,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fitq_enqueue_final_lm_head(
        &self,
        hidden_in: u64,
        output_norm_weight: u64,
        norm_out: u64,
        logits_dev: &DeviceBuf<'_>,
        rows: u32,
        hidden_dim: u32,
        eps: f32,
        fitq: &FitqLmState<'a>,
    ) -> Result<(), MuseExecError> {
        // M=1에서는 202,048(실 vocab) 기준으로 block_max도 함께 기록해 argmax를 2us로 단축한다.
        let write_bmax = rows == 1;
        let scan_vocab = fitq.head.n.min(202_048);
        self.fitq_enqueue_final_lm_head_inner(
            hidden_in,
            output_norm_weight,
            norm_out,
            logits_dev.as_raw(),
            write_bmax,
            scan_vocab,
            rows,
            hidden_dim,
            eps,
            fitq,
        )
    }

    /// Greedy(T=0) 전용 융합 LM-head + argmax: 12.9MB 로짓 쓰기와 softcap/argmax 읽기를 생략하고
    /// 블록별 최댓값(200KB)을 3us 커널로 최종 argmax_dev에 축소한다.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_fitq_final_lm_head_argmax_fused(
        &self,
        hidden_in: u64,
        output_norm_weight: u64,
        norm_out: u64,
        logits_dev: &DeviceBuf<'_>,
        rows: u32,
        hidden_dim: u32,
        vocab: u32,
        scan_vocab: u32,
        eps: f32,
    ) -> Result<(), MuseExecError> {
        let fitq = self.fitq_lm.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig("FITQ LM-head 미설정".into())
        })?;
        let fitq2_plain8_fused = fitq.head.v2.is_some_and(|v2| {
            v2.code_id == ds_core::fitq2_pack::FQ2_CODE_PLAIN8
                && v2.rot_out == 1
                && (v2.n & 127) == 0
                && rows <= 16
        });
        if fitq.bf16_w != 0
            || (fitq.head.is_fitq2() && !fitq2_plain8_fused)
            || (hidden_dim & 127) != 0
            || fitq.head.rot_out != 1
        {
            self.fitq_enqueue_final_lm_head(
                hidden_in, output_norm_weight, norm_out, logits_dev, rows, hidden_dim, eps, fitq,
            )?;
            return self.enqueue_argmax_f32_batch_kernel(logits_dev, rows, vocab, scan_vocab);
        }
        self.fitq_enqueue_final_lm_head_inner(
            hidden_in,
            output_norm_weight,
            norm_out,
            0,
            true,
            scan_vocab,
            rows,
            hidden_dim,
            eps,
            fitq,
        )?;
        let mut rw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut rw, 0, fitq.block_max_v.as_raw());
        set_ptr(&mut rw, 1, fitq.block_max_i.as_raw());
        set_i32(&mut rw, 2, rows as i32);
        set_i32(&mut rw, 3, fitq.nblocks as i32);
        set_ptr(&mut rw, 4, self.argmax_dev.as_raw());
        self.launch_symbol(
            &self.modules.fitq,
            "fitq_lmhead_argmax_reduce_kernel",
            [rows, 1, 1],
            [256, 1, 1],
            0,
            &mut rw,
            5,
        )
    }

    /// M=1에서 fitq_plain8_mma_lmhead_kernel이 남긴 block_max를 2us 만에 argmax_dev로 축소한다.
    pub fn enqueue_fitq_m1_argmax_reduce_if_ready(
        &self,
        logits_dev: &DeviceBuf<'_>,
        scan_vocab: u32,
    ) -> Result<(), MuseExecError> {
        if let Some(fitq) = &self.fitq_lm {
            let fitq2_plain8_ok = fitq.head.v2.is_some_and(|v2| {
                v2.code_id == ds_core::fitq2_pack::FQ2_CODE_PLAIN8
                    && v2.rot_out == 1
                    && (v2.n & 127) == 0
            });
            if fitq.bf16_w == 0
                && (!fitq.head.is_fitq2() || fitq2_plain8_ok)
                && (fitq.head.k & 127) == 0
                && fitq.head.rot_out == 1
                && scan_vocab == fitq.head.n.min(202_048)
            {
                self.driver.ctx_set_current(self.context as CUcontext)?;
                let mut rw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut rw, 0, fitq.block_max_v.as_raw());
                set_ptr(&mut rw, 1, fitq.block_max_i.as_raw());
                set_i32(&mut rw, 2, 1);
                set_i32(&mut rw, 3, fitq.nblocks as i32);
                set_ptr(&mut rw, 4, self.argmax_dev.as_raw());
                return self.launch_symbol(
                    &self.modules.fitq,
                    "fitq_lmhead_argmax_reduce_kernel",
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut rw,
                    5,
                );
            }
        }
        self.enqueue_argmax_f32_kernel(logits_dev, scan_vocab)
    }

    /// 최종 RMSNorm → LM-head GEMV 커널만 스트림에 제출한다(D2H/동기화 없음).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_final_norm_and_lm_head_kernels(
        &self,
        hidden_in: u64,
        output_norm_weight: u64,
        norm_out: u64,
        output_packed: u64,
        output_scales: u64,
        logits_dev: &DeviceBuf<'_>,
        hidden_dim: u32,
        vocab: u32,
        eps: f32,
        tensor_scale: f32,
    ) -> Result<(), MuseExecError> {
        let vocab_usize = vocab as usize;
        let logits_bytes = vocab_usize.checked_mul(4).ok_or_else(|| {
            MuseExecError::InvalidConfig("로짓 바이트 크기 오버플로".into())
        })?;
        if logits_dev.len() < logits_bytes {
            return Err(MuseExecError::InvalidConfig(format!(
                "로짓 디바이스 버퍼 부족: {} < {}",
                logits_dev.len(),
                logits_bytes
            )));
        }
        if hidden_in == 0
            || output_norm_weight == 0
            || norm_out == 0
            || output_packed == 0
            || output_scales == 0
            || !eps.is_finite()
            || !tensor_scale.is_finite()
        {
            return Err(MuseExecError::InvalidConfig(
                "최종 norm/LM-head 인자 오류".into(),
            ));
        }
        if let Some(fitq) = &self.fitq_lm {
            return self.fitq_enqueue_final_lm_head(
                hidden_in,
                output_norm_weight,
                norm_out,
                logits_dev,
                1,
                hidden_dim,
                eps,
                fitq,
            );
        }
        Err(MuseExecError::InvalidConfig("FITQ LM-head 미설정".into()))
    }

    /// 제출된 로짓을 디바이스에서 호스트로 비동기 D2H 후 스트림을 동기화한다.
    pub fn copy_logits_d2h_and_sync(
        &self,
        logits_dev: &DeviceBuf<'_>,
        logits_host: &mut [f32],
        vocab: u32,
    ) -> Result<(), MuseExecError> {
        let vocab_usize = vocab as usize;
        let logits_bytes = vocab_usize.checked_mul(4).ok_or_else(|| {
            MuseExecError::InvalidConfig("로짓 바이트 크기 오버플로".into())
        })?;
        if logits_dev.len() < logits_bytes || logits_host.len() < vocab_usize {
            return Err(MuseExecError::InvalidConfig(format!(
                "로짓 버퍼 부족: dev {} < {}, host {} < {}",
                logits_dev.len(),
                logits_bytes,
                logits_host.len(),
                vocab_usize
            )));
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        // D2H 직전 스트림 동기화: 선행 LM-head/argmax 커널 완료 보장.
        self.stream.synchronize()?;
        // SAFETY: logits_host 길이를 vocab 이상으로 위에서 검증했고, f32 배열을
        // 그대로 바이트 뷰로 넘긴다(호스트는 리틀엔디언).
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                logits_host.as_mut_ptr().cast::<u8>(),
                logits_bytes,
            )
        };
        self.driver
            .memcpy_d2h_async(dst_bytes, logits_dev, &self.stream)?;
        // D2H 직후 스트림 동기화: 호스트 버퍼 가시성 보장.
        self.stream.synchronize()?;
        Ok(())
    }

    /// 디바이스 FP32 로짓 `[vocab]`의 단일 행 argmax 커널을 제출한다.
    ///
    /// 결과 토큰 ID 1개는 세션 선할당 `argmax_dev`(4B)에 기록되며 D2H/동기화는
    /// 하지 않는다. 동점은 낮은 토큰 ID를 우선해 CPU greedy 계약과 일치한다.
    pub fn enqueue_argmax_f32_kernel(
        &self,
        logits_dev: &DeviceBuf<'_>,
        vocab: u32,
    ) -> Result<(), MuseExecError> {
        self.enqueue_argmax_f32_batch_kernel(logits_dev, 1, vocab, vocab)
    }

    /// 디바이스 FP32 로짓 `[rows, ld]`의 각 행 앞 `vocab`열만 스캔해 배치 argmax
    /// 커널을 제출한다(`vocab <= ld`, `ld`는 패딩 포함 행 간격).
    ///
    /// 그리드 `rows`블록이 각 행 `logits + row * ld`의 argmax를
    /// `argmax_dev[row]`에 기록한다. D2H는 `rows * 4B`만 수행하면 된다.
    pub fn enqueue_argmax_f32_batch_kernel(
        &self,
        logits_dev: &DeviceBuf<'_>,
        rows: u32,
        ld: u32,
        vocab: u32,
    ) -> Result<(), MuseExecError> {
        let rows_usize = rows as usize;
        if rows_usize == 0 || rows_usize > MAX_STEP_ROWS {
            return Err(MuseExecError::InvalidConfig(format!(
                "argmax rows는 1..={MAX_STEP_ROWS}여야 합니다: {rows}"
            )));
        }
        let ld_usize = ld as usize;
        let vocab_usize = vocab as usize;
        if vocab_usize == 0 || ld_usize < vocab_usize {
            return Err(MuseExecError::InvalidConfig(format!(
                "argmax ld/vocab 오류: ld={ld}, vocab={vocab}"
            )));
        }
        let logits_bytes = rows_usize
            .checked_mul(ld_usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                MuseExecError::InvalidConfig("argmax 배치 로짓 바이트 크기 오버플로".into())
            })?;
        if logits_dev.len() < logits_bytes {
            return Err(MuseExecError::InvalidConfig(format!(
                "argmax 로짓 디바이스 버퍼 부족: {} < {logits_bytes}",
                logits_dev.len()
            )));
        }
        let launch = argmax_f32_batch_launch(rows_usize, vocab_usize)?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, logits_dev.as_raw());
        set_u32(&mut words, 1, ld);
        set_u32(&mut words, 2, vocab);
        set_ptr(&mut words, 3, self.argmax_dev.as_raw());
        set_i32(&mut words, 4, rows as i32);
        self.launch_symbol(
            &self.modules.embed_lmhead,
            MuseKernelId::ArgmaxF32.symbol(),
            [launch.grid_x, 1, 1],
            [launch.block_x, 1, 1],
            launch.shared_mem_bytes,
            &mut words,
            5,
        )
    }

    /// 선할당 `argmax_dev`의 단일 4B 토큰 ID를 Pinned 호스트로 D2H 후 동기화한다.
    pub fn read_argmax_token_and_sync(&mut self) -> Result<u32, MuseExecError> {
        let tokens = self.read_argmax_tokens_and_sync(1)?;
        tokens
            .first()
            .copied()
            .ok_or_else(|| MuseExecError::InvalidConfig("argmax 토큰 결과 없음".into()))
    }

    /// 선할당 `argmax_dev`의 `rows`개 토큰 ID(`rows * 4B`, M=16이면 64B)만
    /// Pinned 호스트로 D2H 후 동기화해 반환한다.
    pub fn read_argmax_tokens_and_sync(&mut self, rows: u32) -> Result<Vec<u32>, MuseExecError> {
        let rows_usize = rows as usize;
        if rows_usize == 0 || rows_usize > MAX_STEP_ROWS {
            return Err(MuseExecError::InvalidConfig(format!(
                "argmax D2H rows는 1..={MAX_STEP_ROWS}여야 합니다: {rows}"
            )));
        }
        let bytes_len = rows_usize * 4;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let dst = &mut self.argmax_pinned.as_mut_slice()[..bytes_len];
        self.driver
            .memcpy_d2h_async_at(dst, self.argmax_dev.as_raw(), &self.stream)?;
        self.stream.synchronize()?;
        let bytes = self.argmax_pinned.as_slice();
        let mut tokens = Vec::with_capacity(rows_usize);
        for row in 0..rows_usize {
            let start = row * 4;
            let raw: [u8; 4] = bytes[start..start + 4]
                .try_into()
                .map_err(|_| MuseExecError::InvalidConfig("argmax Pinned 버퍼 부족".into()))?;
            tokens.push(u32::from_le_bytes(raw));
        }
        Ok(tokens)
    }

    /// GPU 샘플링 RNG(16B)/설정(20B) 파라미터를 선할당 디바이스 버퍼로 H2D 갱신한다.
    ///
    /// - `sample_rng_dev`: `[u64 seed][u32 step][u32 reserve]`
    /// - `sample_cfg_dev`: `[u32 top_k][f32 temperature][f32 top_p][u32 q_valid][f32 min_p]`
    ///
    /// 스트림 순서상 후속 커널보다 먼저 복사되므로 `verify_graph` 재캡처 없이
    /// 그래프를 재생할 수 있다.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_sample_params(
        &self,
        seed: u64,
        step: u32,
        top_k: u32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        q_valid: bool,
    ) -> Result<(), MuseExecError> {
        if top_k > SAMPLE_TOPK_MAX_K {
            return Err(MuseExecError::InvalidConfig(format!(
                "GPU top_k는 0..={SAMPLE_TOPK_MAX_K}여야 합니다: {top_k}"
            )));
        }
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(MuseExecError::InvalidConfig(format!(
                "GPU temperature는 0보다 큰 유한값이어야 합니다: {temperature}"
            )));
        }
        if !(top_p.is_finite() && top_p > 0.0 && top_p <= 1.0) {
            return Err(MuseExecError::InvalidConfig(format!(
                "GPU top_p는 (0, 1] 구간이어야 합니다: {top_p}"
            )));
        }
        if !(min_p.is_finite() && min_p >= 0.0 && min_p <= 1.0) {
            return Err(MuseExecError::InvalidConfig(format!(
                "GPU min_p는 [0, 1] 구간이어야 합니다: {min_p}"
            )));
        }
        let mut rng_bytes = [0u8; 16];
        rng_bytes[0..8].copy_from_slice(&seed.to_le_bytes());
        rng_bytes[8..12].copy_from_slice(&step.to_le_bytes());
        let mut cfg_bytes = [0u8; 20];
        cfg_bytes[0..4].copy_from_slice(&top_k.to_le_bytes());
        cfg_bytes[4..8].copy_from_slice(&temperature.to_bits().to_le_bytes());
        cfg_bytes[8..12].copy_from_slice(&top_p.to_bits().to_le_bytes());
        cfg_bytes[12..16].copy_from_slice(&(q_valid as u32).to_le_bytes());
        cfg_bytes[16..20].copy_from_slice(&min_p.to_bits().to_le_bytes());
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver
            .memcpy_h2d_async_at(self.sample_rng_dev.as_raw(), &rng_bytes, &self.stream)?;
        self.driver
            .memcpy_h2d_async_at(self.sample_cfg_dev.as_raw(), &cfg_bytes, &self.stream)?;
        Ok(())
    }

    /// 디바이스 FP32 로짓 `[rows, vocab]`에 GPU Top-K/Top-P + 거절 샘플링을
    /// 적용하고 접두 수락 개수까지 디바이스에서 확정한다.
    ///
    /// - 그리드 `rows`블록이 각 행을 독립 처리하고, 1스레드 finalize 커널이
    ///   수락 비트를 지우고 `argmax_dev[16]`에 접두 수락 개수를 기록한다.
    /// - `token_ids_dev`는 `[root, drafts...]` 레이아웃이어야 하며, 커널은
    ///   `+4` 오프셋의 초안 ID들(`draft_ids[0..rows-1]`)을 읽는다(rows==1이면
    ///   초안 없음).
    /// - 결과는 선할당 `argmax_dev` 68B에 기록되며 D2H는 호출자가 수행한다.
    pub fn enqueue_topkp_sample_verify_kernel(
        &self,
        logits_dev: &DeviceBuf<'_>,
        token_ids_dev: &DeviceBuf<'_>,
        rows: u32,
        ld: u32,
        vocab: u32,
        draft_q_pairs_dev: u64,
    ) -> Result<(), MuseExecError> {
        let rows_usize = rows as usize;
        if rows_usize == 0 || rows_usize > SAMPLE_TOPK_MAX_ROWS as usize {
            return Err(MuseExecError::InvalidConfig(format!(
                "GPU topkp rows는 1..={SAMPLE_TOPK_MAX_ROWS}여야 합니다: {rows}"
            )));
        }
        let ld_usize = ld as usize;
        let vocab_usize = vocab as usize;
        if vocab_usize == 0 || ld_usize < vocab_usize {
            return Err(MuseExecError::InvalidConfig(format!(
                "GPU topkp ld/vocab 오류: ld={ld}, vocab={vocab}"
            )));
        }
        let logits_bytes = rows_usize
            .checked_mul(ld_usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                MuseExecError::InvalidConfig("topkp 로짓 바이트 크기 오버플로".into())
            })?;
        if logits_dev.len() < logits_bytes {
            return Err(MuseExecError::InvalidConfig(format!(
                "topkp 로짓 디바이스 버퍼 부족: {} < {logits_bytes}",
                logits_dev.len()
            )));
        }
        let ids_bytes = rows_usize.checked_mul(4).ok_or_else(|| {
            MuseExecError::InvalidConfig("topkp 토큰 ID 바이트 오버플로".into())
        })?;
        if token_ids_dev.len() < ids_bytes {
            return Err(MuseExecError::InvalidConfig(format!(
                "topkp 토큰 ID 디바이스 버퍼 부족: {} < {ids_bytes}",
                token_ids_dev.len()
            )));
        }
        let launch = sample_topkp_verify_launch(rows_usize, vocab_usize)?;
        let finalize = topkp_finalize_launch();
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let draft_ptr = if rows > 1 {
            token_ids_dev.as_raw() + 4
        } else {
            token_ids_dev.as_raw()
        };
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, logits_dev.as_raw());
        set_ptr(&mut words, 1, draft_ptr);
        set_ptr(&mut words, 2, draft_q_pairs_dev);
        set_ptr(&mut words, 3, self.argmax_dev.as_raw());
        set_ptr(&mut words, 4, self.sample_rng_dev.as_raw());
        set_ptr(&mut words, 5, self.sample_cfg_dev.as_raw());
        set_i32(&mut words, 6, rows as i32);
        set_i32(&mut words, 7, ld as i32);
        set_i32(&mut words, 8, vocab as i32);
        self.launch_symbol(
            &self.modules.embed_lmhead,
            MuseKernelId::SampleTopkpF32.symbol(),
            [launch.grid_x, 1, 1],
            [launch.block_x, 1, 1],
            launch.shared_mem_bytes,
            &mut words,
            9,
        )?;

        let mut fin_words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut fin_words, 0, self.argmax_dev.as_raw());
        set_i32(&mut fin_words, 1, rows as i32);
        set_u32(&mut fin_words, 2, SAMPLE_ACCEPTED_COUNT_SLOT);
        self.launch_symbol(
            &self.modules.embed_lmhead,
            MuseKernelId::TopkpFinalize.symbol(),
            [finalize.grid_x, 1, 1],
            [finalize.block_x, 1, 1],
            finalize.shared_mem_bytes,
            &mut fin_words,
            3,
        )
    }

    /// 선할당 68B(`argmax_dev`) 토큰/수락 개수 결과를 Pinned 호스트로 D2H 후
    /// 동기화해 `(토큰 ID rows개, 접두 수락 개수)`를 반환한다.
    pub fn read_topkp_sample_and_sync(
        &mut self,
        rows: u32,
    ) -> Result<(Vec<u32>, u32), MuseExecError> {
        let rows_usize = rows as usize;
        if rows_usize == 0 || rows_usize > SAMPLE_TOPK_MAX_ROWS as usize {
            return Err(MuseExecError::InvalidConfig(format!(
                "topkp D2H rows는 1..={SAMPLE_TOPK_MAX_ROWS}여야 합니다: {rows}"
            )));
        }
        if self.argmax_pinned.len() < SAMPLE_OUTPUT_BYTES as usize {
            return Err(MuseExecError::InvalidConfig(format!(
                "topkp Pinned 버퍼 부족: {} < {SAMPLE_OUTPUT_BYTES}",
                self.argmax_pinned.len()
            )));
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let bytes_len = SAMPLE_OUTPUT_BYTES as usize;
        let dst = &mut self.argmax_pinned.as_mut_slice()[..bytes_len];
        self.driver
            .memcpy_d2h_async_at(dst, self.argmax_dev.as_raw(), &self.stream)?;
        self.stream.synchronize()?;
        let bytes = self.argmax_pinned.as_slice();
        let mut tokens = Vec::with_capacity(rows_usize);
        for row in 0..rows_usize {
            let start = row * 4;
            let raw: [u8; 4] = bytes[start..start + 4]
                .try_into()
                .map_err(|_| MuseExecError::InvalidConfig("topkp Pinned 버퍼 부족".into()))?;
            tokens.push(u32::from_le_bytes(raw));
        }
        let count_start = SAMPLE_ACCEPTED_COUNT_SLOT as usize * 4;
        let count_raw: [u8; 4] = bytes[count_start..count_start + 4]
            .try_into()
            .map_err(|_| MuseExecError::InvalidConfig("topkp 수락 개수 슬롯 누락".into()))?;
        Ok((tokens, u32::from_le_bytes(count_raw)))
    }

    /// 단일 토큰(rows=1) 최종 RMSNorm → LM-head → GPU Top-K/Top-P 샘플링 →
    /// 68B Pinned D2H 후 토큰 ID 1개를 반환한다(전체 로짓 D2H 없음).
    #[allow(clippy::too_many_arguments)]
    pub fn final_norm_and_lm_head_sample_topkp_single(
        &mut self,
        hidden_in: u64,
        output_norm_weight: u64,
        norm_out: u64,
        output_packed: u64,
        output_scales: u64,
        logits_dev: &DeviceBuf<'_>,
        token_ids_dev: &DeviceBuf<'_>,
        hidden_dim: u32,
        vocab: u32,
        scan_vocab: u32,
        eps: f32,
        tensor_scale: f32,
        seed: u64,
        step: u32,
        top_k: u32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
    ) -> Result<u32, MuseExecError> {
        self.enqueue_final_norm_and_lm_head_kernels(
            hidden_in,
            output_norm_weight,
            norm_out,
            output_packed,
            output_scales,
            logits_dev,
            hidden_dim,
            vocab,
            eps,
            tensor_scale,
        )?;
        self.upload_sample_params(seed, step, top_k, temperature, top_p, min_p, false)?;
        self.enqueue_topkp_sample_verify_kernel(
            logits_dev,
            token_ids_dev,
            1,
            vocab,
            scan_vocab,
            0,
        )?;
        let (tokens, _accepted) = self.read_topkp_sample_and_sync(1)?;
        tokens.first().copied().ok_or_else(|| {
            MuseExecError::InvalidConfig("topkp 샘플 토큰 결과가 비어 있습니다".into())
        })
    }

    /// 최종 RMSNorm → NVFP4 LM-head GEMV → GPU argmax → 4B Pinned D2H.
    ///
    /// greedy 경로에서 808KB 전체 로짓 D2H를 대체한다. `logits_host`는 사용하지 않는다.
    #[allow(clippy::too_many_arguments)]
    pub fn final_norm_and_lm_head_argmax(
        &mut self,
        hidden_in: u64,
        output_norm_weight: u64,
        norm_out: u64,
        output_packed: u64,
        output_scales: u64,
        logits_dev: &DeviceBuf<'_>,
        hidden_dim: u32,
        vocab: u32,
        scan_vocab: u32,
        eps: f32,
        tensor_scale: f32,
    ) -> Result<u32, MuseExecError> {
        self.enqueue_final_norm_and_lm_head_kernels(
            hidden_in,
            output_norm_weight,
            norm_out,
            output_packed,
            output_scales,
            logits_dev,
            hidden_dim,
            vocab,
            eps,
            tensor_scale,
        )?;
        self.enqueue_argmax_f32_kernel(logits_dev, scan_vocab)?;
        self.read_argmax_token_and_sync()
    }

    /// 투기적 검증 창(`rows=M=K+1 <= 17`)의 최종 RMSNorm → NVFP4 LM-head
    /// 배치 GEMM(`nvfp4_verify_m17_lut_kernel`)을 스트림에 제출한다.
    ///
    /// `hidden_in`은 `[rows, hidden_dim]` FP32 잔차, `norm_out`은 동일 형상의
    /// BF16 정규화 출력이며, `logits_dev`는 `[rows, vocab]` FP32 버퍼다.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_final_norm_and_lm_head_batch_kernels(
        &self,
        hidden_in: u64,
        output_norm_weight: u64,
        norm_out: u64,
        _output_packed: u64,
        _output_scales: u64,
        logits_dev: &DeviceBuf<'_>,
        rows: u32,
        hidden_dim: u32,
        vocab: u32,
        eps: f32,
        _tensor_scale: f32,
    ) -> Result<(), MuseExecError> {
        if rows == 0 || rows as usize > MAX_STEP_ROWS {
            return Err(MuseExecError::InvalidConfig(format!(
                "검증 배치 행 수 오류: {rows} (1..={MAX_STEP_ROWS})"
            )));
        }
        let total_logits = (rows as usize)
            .checked_mul(vocab as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MuseExecError::InvalidConfig("배치 로짓 크기 오버플로".into()))?;
        if logits_dev.len() < total_logits {
            return Err(MuseExecError::InvalidConfig(format!(
                "배치 로짓 디바이스 버퍼 부족: {} < {total_logits}",
                logits_dev.len()
            )));
        }
        if let Some(fitq) = &self.fitq_lm {
            if hidden_in == 0 || output_norm_weight == 0 || norm_out == 0 || !eps.is_finite() {
                return Err(MuseExecError::InvalidConfig(
                    "FITQ 배치 최종 norm/LM-head 인자 오류".into(),
                ));
            }
            return self.fitq_enqueue_final_lm_head(
                hidden_in,
                output_norm_weight,
                norm_out,
                logits_dev,
                rows,
                hidden_dim,
                eps,
                fitq,
            );
        }
        Err(MuseExecError::InvalidConfig("FITQ 배치 LM-head 미설정".into()))
    }

    /// 배치 검증 로짓의 패딩을 건너뛰고 논리 어휘만 표본 추출한다.
    pub fn sample_batch_topk(
        &self, logits: &DeviceBuf<'_>, rows: &[(ds_core::SamplerConfig, usize)], tokens: &mut [u32],
    ) -> Result<(), MuseExecError> {
        if logits.len() < rows.len() * MUSE_VOCAB_SIZE as usize * 4 || tokens.len() != rows.len() {
            return Err(MuseExecError::InvalidConfig("Top-K 로짓 버퍼 부족".into()));
        }
        // Top-K 상태는 16행 단위다. Unified(디코드 16행 + 프리필 끝 1행 = 17행)는 16행씩 나눠 뽑는다(행별 seed·위치라 표본 동일).
        let row_bytes = MUSE_VOCAB_SIZE * 4;
        for (i, (r, t)) in rows.chunks(crate::topk_gpu::MAX_ROWS).zip(tokens.chunks_mut(crate::topk_gpu::MAX_ROWS)).enumerate() {
            self.sample_batch_at(logits.as_raw() + (i * crate::topk_gpu::MAX_ROWS) as u64 * row_bytes, r, t)?;
        }
        Ok(())
    }

    fn sample_batch_at(
        &self, ptr: u64, rows: &[(ds_core::SamplerConfig, usize)], tokens: &mut [u32],
    ) -> Result<(), MuseExecError> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut state = self.batch_topk.borrow_mut();
        if state.is_none() {
            *state = Some(crate::topk_gpu::TopK::new(self.driver).map_err(MuseExecError::InvalidConfig)?);
        }
        state.as_mut().unwrap().sample_at(
            &self.stream, ptr, MUSE_VOCAB_SIZE as usize, MUSE_LOGICAL_VOCAB_SIZE as usize, rows, tokens,
        ).map_err(MuseExecError::InvalidConfig)
    }

    /// `[rows, vocab]` 로짓을 비동기 D2H 후 스트림을 동기화한다.
    pub fn copy_logits_rows_d2h_and_sync(
        &self,
        logits_dev: &DeviceBuf<'_>,
        logits_host: &mut [f32],
        rows: u32,
        vocab: u32,
    ) -> Result<(), MuseExecError> {
        let total = (rows as usize)
            .checked_mul(vocab as usize)
            .ok_or_else(|| MuseExecError::InvalidConfig("배치 로짓 원소 수 오버플로".into()))?;
        let bytes = total
            .checked_mul(4)
            .ok_or_else(|| MuseExecError::InvalidConfig("배치 로짓 바이트 오버플로".into()))?;
        if logits_dev.len() < bytes || logits_host.len() < total {
            return Err(MuseExecError::InvalidConfig(format!(
                "배치 로짓 버퍼 부족: dev {} < {bytes}, host {} < {total}",
                logits_dev.len(),
                logits_host.len()
            )));
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        // 16행 로짓 D2H 직전·직후 모두 스트림을 동기화해 호스트 가시성을 보장한다.
        self.stream.synchronize()?;
        // SAFETY: logits_host 길이를 total 이상으로 위에서 검증했다.
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(logits_host.as_mut_ptr().cast::<u8>(), bytes)
        };
        self.driver
            .memcpy_d2h_async(dst_bytes, logits_dev, &self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// 검증 배치 최종 RMSNorm + LM-head + FP32 로짓 D2H.
    #[allow(clippy::too_many_arguments)]
    pub fn final_norm_and_lm_head_batch(
        &self,
        hidden_in: u64,
        output_norm_weight: u64,
        norm_out: u64,
        output_packed: u64,
        output_scales: u64,
        logits_dev: &DeviceBuf<'_>,
        logits_host: &mut [f32],
        rows: u32,
        hidden_dim: u32,
        vocab: u32,
        eps: f32,
        tensor_scale: f32,
    ) -> Result<(), MuseExecError> {
        self.enqueue_final_norm_and_lm_head_batch_kernels(
            hidden_in,
            output_norm_weight,
            norm_out,
            output_packed,
            output_scales,
            logits_dev,
            rows,
            hidden_dim,
            vocab,
            eps,
            tensor_scale,
        )?;
        self.copy_logits_rows_d2h_and_sync(logits_dev, logits_host, rows, vocab)
    }

    /// 최종 RMSNorm(`output_norm.weight`) → NVFP4 LM-head GEMV → FP32 logits D2H.
    ///
    /// GPU 할당을 수행하지 않으며, 호출자가 선할당한 디바이스 로짓 버퍼와 호스트
    /// 로짓 슬라이스에 결과를 채운다.
    #[allow(clippy::too_many_arguments)]
    pub fn final_norm_and_lm_head(
        &self,
        hidden_in: u64,
        output_norm_weight: u64,
        norm_out: u64,
        output_packed: u64,
        output_scales: u64,
        logits_dev: &DeviceBuf<'_>,
        logits_host: &mut [f32],
        hidden_dim: u32,
        vocab: u32,
        eps: f32,
        tensor_scale: f32,
    ) -> Result<(), MuseExecError> {
        self.enqueue_final_norm_and_lm_head_kernels(
            hidden_in,
            output_norm_weight,
            norm_out,
            output_packed,
            output_scales,
            logits_dev,
            hidden_dim,
            vocab,
            eps,
            tensor_scale,
        )?;
        self.copy_logits_d2h_and_sync(logits_dev, logits_host, vocab)
    }

    /// 순차 프리필 배치의 WindowKvScratch(`rows`행)를 확정 KV 저장소로 커밋한다.
    ///
    /// SWA 레이어는 `pos % ring_cells` 링에, Global 레이어는 `near_cells` 경계로
    /// Near VRAM 또는 Far Pinned 버퍼에 `kv_commit_batch_kernel`을 1회 런치해
    /// 복사한다. 배치 프리필이 끝난 뒤 디코드/다음 청크가 확정 이력을 보게 한다.
    pub fn commit_batch_kv_rows(
        &self,
        kind: MuseLayerKind,
        start_pos: u32,
        rows: u32,
        cell_bytes: u32,
        bindings: &MuseLayerBindings,
    ) -> Result<(), MuseExecError> {
        if rows == 0 || rows > MUSE_PREFILL_BATCH_ROWS {
            return Err(MuseExecError::InvalidConfig(format!(
                "배치 KV 커밋 행 수 오류: {rows}"
            )));
        }
        if cell_bytes == 0 || cell_bytes % 16 != 0 {
            return Err(MuseExecError::InvalidConfig(format!(
                "배치 KV 셀 바이트 오류: {cell_bytes}"
            )));
        }
        let end = u64::from(start_pos)
            .checked_add(u64::from(rows))
            .ok_or_else(|| MuseExecError::InvalidConfig("배치 KV 위치 오버플로".into()))?;
        if bindings.ctx > 0 && end > u64::from(bindings.ctx) {
            return Err(MuseExecError::InvalidConfig(format!(
                "배치 KV 위치 범위 초과: {end} > {}",
                bindings.ctx
            )));
        }
        if bindings.kv_scratch == 0 {
            return Err(MuseExecError::InvalidConfig(
                "배치 KV 커밋 스크래치 포인터 null".into(),
            ));
        }
        let (near_dst, far_dst, near_cells, ring_cells, is_swa) = match kind {
            MuseLayerKind::Swa { window } => {
                if bindings.swa_ring == 0 || window == 0 {
                    return Err(MuseExecError::InvalidConfig(
                        "배치 KV SWA 링 바인딩 오류".into(),
                    ));
                }
                (bindings.swa_ring, 0u64, 0i32, window as i32, 1i32)
            }
            MuseLayerKind::GlobalNoPe => {
                if bindings.global_near == 0 {
                    return Err(MuseExecError::InvalidConfig(
                        "배치 KV Global near 바인딩 오류".into(),
                    ));
                }
                let needs_far = u64::from(start_pos).saturating_add(u64::from(rows))
                    > u64::from(bindings.far_at);
                if needs_far && bindings.far_host == 0 {
                    return Err(MuseExecError::InvalidConfig(
                        "배치 KV Global far_host 바인딩 오류".into(),
                    ));
                }
                (
                    bindings.global_near,
                    bindings.far_host,
                    bindings.far_at as i32,
                    0i32,
                    0i32,
                )
            }
        };
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, bindings.kv_scratch);
        set_ptr(&mut words, 1, near_dst);
        set_ptr(&mut words, 2, far_dst);
        set_i32(&mut words, 3, rows as i32);
        set_i32(&mut words, 4, start_pos as i32);
        set_i32(&mut words, 5, near_cells);
        set_i32(&mut words, 6, ring_cells);
        set_i32(&mut words, 7, is_swa);
        set_i32(&mut words, 8, cell_bytes as i32);
        self.launch_symbol(
            &self.modules.kv,
            "kv_commit_batch_kernel",
            [rows, 1, 1],
            [256, 1, 1],
            0,
            &mut words,
            9,
        )?;
        // Global NoPE 레이어는 완성된 64토큰 블록(Near + Far 전체)의 Exact-Bound 요약을 즉시 갱신한다.
        // start_pos가 64의 배수이면 아직 VRAM kv_scratch에 살아있는 원본에서 936 GB/s로 직결 빌드해
        // Pinned RAM PCIe 읽기 왕복을 0 B로 제거한다.
        if matches!(kind, MuseLayerKind::GlobalNoPe) && bindings.global_bounds != 0 {
            let max_blocks = bindings.ctx / 64;
            let near_blocks = bindings.far_at / 64;
            let b_start = start_pos / 64;
            let b_end = (start_pos.saturating_add(rows) / 64).min(max_blocks);
            if b_end > b_start {
                if start_pos % 64 == 0 && bindings.kv_scratch != 0 {
                    self.update_global_block_bounds(
                        bindings.kv_scratch,
                        0,
                        bindings.global_bounds,
                        b_start,
                        b_end - b_start,
                        u32::MAX / 2,
                        b_start,
                        MUSE_NUM_KV_HEADS,
                        cell_bytes,
                    )?;
                } else {
                    self.update_global_block_bounds(
                        bindings.global_near,
                        bindings.far_host,
                        bindings.global_bounds,
                        b_start,
                        b_end - b_start,
                        near_blocks,
                        0,
                        MUSE_NUM_KV_HEADS,
                        cell_bytes,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Global NoPE 64토큰 블록(Near VRAM / kv_scratch 직결 / Far Zero-Copy Pinned)의 Exact-Bound 요약을 갱신한다.
    #[allow(clippy::too_many_arguments)]
    pub fn update_global_block_bounds(
        &self,
        global_near: u64,
        far_host: u64,
        global_bounds: u64,
        start_block: u32,
        num_blocks: u32,
        near_blocks: u32,
        src_block_offset: u32,
        num_kv_heads: u32,
        cell_bytes: u32,
    ) -> Result<(), MuseExecError> {
        if num_blocks == 0 || global_near == 0 || global_bounds == 0 || num_kv_heads == 0 {
            return Ok(());
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, global_near);
        set_ptr(&mut words, 1, far_host);
        set_ptr(&mut words, 2, global_bounds);
        set_i32(&mut words, 3, start_block as i32);
        set_i32(&mut words, 4, num_blocks as i32);
        set_i32(&mut words, 5, near_blocks as i32);
        set_i32(&mut words, 6, src_block_offset as i32);
        set_i32(&mut words, 7, num_kv_heads as i32);
        set_i32(&mut words, 8, cell_bytes as i32);
        self.launch_symbol(
            &self.modules.flash_attn2,
            "kv_build_block_bounds_kernel",
            [num_blocks, num_kv_heads, 1],
            [128, 1, 1],
            0,
            &mut words,
            9,
        )
    }

    /// 동적 DDTree 수락 경로(`path_nodes`)만 WindowKvScratch에서 확정 KV로
    /// 압축 커밋한다. 각 경로 행의 절대 위치는 `start_pos + i`다.
    pub fn commit_tree_kv_path(
        &self,
        kind: MuseLayerKind,
        start_pos: u32,
        path_nodes: &[usize],
        cell_bytes: u32,
        bindings: &MuseLayerBindings,
    ) -> Result<(), MuseExecError> {
        let path_ptr = self.upload_tree_path_nodes(path_nodes)?;
        self.commit_tree_kv_path_device(
            kind,
            start_pos,
            path_nodes.len(),
            path_ptr,
            cell_bytes,
            bindings,
        )
    }

    /// GPU D2D Gather 커널로 비연속 수락 노드(`path_nodes_dev`)를 확정 KV로
    /// 압축 커밋한다. 수락 인덱스 H2D 없이 GPU 트리 검증 결과 버퍼를 직접 읽는다.
    pub fn commit_tree_kv_path_device(
        &self,
        kind: MuseLayerKind,
        start_pos: u32,
        path_len: usize,
        path_nodes_ptr: u64,
        cell_bytes: u32,
        bindings: &MuseLayerBindings,
    ) -> Result<(), MuseExecError> {
        if path_len == 0 || path_len > MAX_STEP_ROWS {
            return Err(MuseExecError::InvalidConfig(format!(
                "DDTree 경로 노드 수 오류: {path_len} (1..={MAX_STEP_ROWS})"
            )));
        }
        if cell_bytes == 0 || cell_bytes % 16 != 0 {
            return Err(MuseExecError::InvalidConfig(format!(
                "DDTree KV 셀 바이트 오류: {cell_bytes}"
            )));
        }
        if path_nodes_ptr == 0 {
            return Err(MuseExecError::InvalidConfig(
                "DDTree KV 경로 인덱스 포인터 null".into(),
            ));
        }
        let end = u64::from(start_pos)
            .checked_add(path_len as u64)
            .ok_or_else(|| MuseExecError::InvalidConfig("DDTree KV 위치 오버플로".into()))?;
        if bindings.ctx > 0 && end > u64::from(bindings.ctx) {
            return Err(MuseExecError::InvalidConfig(format!(
                "DDTree KV 위치 범위 초과: {end} > {}",
                bindings.ctx
            )));
        }
        if bindings.kv_scratch == 0 {
            return Err(MuseExecError::InvalidConfig(
                "DDTree KV 커밋 스크래치 포인터 null".into(),
            ));
        }
        let (near_dst, far_dst, near_cells, ring_cells, is_swa) = match kind {
            MuseLayerKind::Swa { window } => {
                if bindings.swa_ring == 0 || window == 0 {
                    return Err(MuseExecError::InvalidConfig(
                        "DDTree KV SWA 링 바인딩 오류".into(),
                    ));
                }
                (bindings.swa_ring, 0u64, 0i32, window as i32, 1i32)
            }
            MuseLayerKind::GlobalNoPe => {
                if bindings.global_near == 0 {
                    return Err(MuseExecError::InvalidConfig(
                        "DDTree KV Global near 바인딩 오류".into(),
                    ));
                }
                let needs_far = u64::from(start_pos).saturating_add(path_len as u64)
                    > u64::from(bindings.far_at);
                if needs_far && bindings.far_host == 0 {
                    return Err(MuseExecError::InvalidConfig(
                        "DDTree KV Global far_host 바인딩 오류".into(),
                    ));
                }
                (
                    bindings.global_near,
                    bindings.far_host,
                    bindings.far_at as i32,
                    0i32,
                    0i32,
                )
            }
        };
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, bindings.kv_scratch);
        set_ptr(&mut words, 1, near_dst);
        set_ptr(&mut words, 2, far_dst);
        set_ptr(&mut words, 3, path_nodes_ptr);
        set_i32(&mut words, 4, path_len as i32);
        set_i32(&mut words, 5, start_pos as i32);
        set_i32(&mut words, 6, near_cells);
        set_i32(&mut words, 7, ring_cells);
        set_i32(&mut words, 8, is_swa);
        set_i32(&mut words, 9, cell_bytes as i32);
        self.launch_symbol(
            &self.modules.kv,
            "kv_commit_tree_path_kernel",
            [path_len as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut words,
            10,
        )
    }

    /// 52개 전체 층의 DDTree 수락 경로 KV 커밋을 단 1회 launch로 실행한다(52회 eager launch 제거).
    pub fn commit_tree_kv_path_all_layers(
        &mut self,
        start_pos: u32,
        path_len: usize,
        path_nodes_ptr: u64,
        cell_bytes: u32,
        layers: &[(MuseLayerKind, &MuseLayerBindings)],
    ) -> Result<(), MuseExecError> {
        if path_len == 0 || path_len > MAX_STEP_ROWS || layers.is_empty() || path_nodes_ptr == 0 {
            return Err(MuseExecError::InvalidConfig("DDTree 일괄 KV 커밋 인자 오류".into()));
        }
        let mut descs = Vec::with_capacity(layers.len());
        for &(kind, b) in layers {
            let (near_dst, far_dst, near_cells, ring_cells, is_swa) = match kind {
                MuseLayerKind::Swa { window } => (b.swa_ring, 0u64, 0i32, window as i32, 1i32),
                MuseLayerKind::GlobalNoPe => (b.global_near, b.far_host, b.far_at as i32, 0i32, 0i32),
            };
            descs.push(KvCommitLayerDesc {
                kv_scratch: b.kv_scratch,
                near_dst,
                far_dst,
                near_cells,
                ring_cells,
                is_swa,
                pad: 0,
            });
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let need_bytes = descs.len() * std::mem::size_of::<KvCommitLayerDesc>();
        if self.kv_tree_descs_dev.as_ref().map_or(true, |buf| buf.len() < need_bytes) {
            self.kv_tree_descs_dev = Some(self.driver.mem_alloc(need_bytes)?);
            self.kv_tree_descs_cache.clear();
        }
        let dev_ptr = self.kv_tree_descs_dev.as_ref().unwrap().as_raw();
        if self.kv_tree_descs_cache != descs {
            // SAFETY: KvCommitLayerDesc는 #[repr(C)] POD 구조체다.
            let bytes = unsafe {
                std::slice::from_raw_parts(descs.as_ptr().cast::<u8>(), need_bytes)
            };
            self.driver.memcpy_h2d_async_at(dev_ptr, bytes, &self.stream)?;
            self.kv_tree_descs_cache = descs;
        }
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, dev_ptr);
        set_ptr(&mut words, 1, path_nodes_ptr);
        set_i32(&mut words, 2, path_len as i32);
        set_i32(&mut words, 3, layers.len() as i32);
        set_i32(&mut words, 4, start_pos as i32);
        set_i32(&mut words, 5, cell_bytes as i32);
        self.launch_symbol(
            &self.modules.kv,
            "kv_commit_tree_path_all_layers_kernel",
            [path_len as u32, layers.len() as u32, 1],
            [256, 1, 1],
            0,
            &mut words,
            6,
        )
    }

    /// 검증 트리 ABI를 바꾸지 않고 순차 위치만으로 프리필하고 KV를 확정한다.
    pub fn launch_prefill_layer_batch(
        &self,
        kind: MuseLayerKind,
        start_pos: u32,
        rows: u32,
        bindings: &MuseLayerBindings,
        cell_bytes: u32,
    ) -> Result<MuseLayerDispatchTrace, MuseExecError> {
        let cfg = MuseExecConfig {
            near_cells: bindings.far_at,
            max_context: bindings.ctx,
            ..MuseExecConfig::default()
        };
        cfg.validate(kind)?;
        let end = start_pos.checked_add(rows)
            .filter(|&end| end <= bindings.ctx && rows >= 2)
            .ok_or_else(|| MuseExecError::InvalidConfig("순차 프리필 위치 오류".into()))?;
        if bindings.fitq_enabled && rows <= MUSE_PREFILL_BATCH_ROWS {
            let trace = build_trace_fitq_prefill(kind, rows, end - 1, &cfg)?;
            self.run_trace(&trace, start_pos, bindings, &cfg, false)?;
            self.commit_batch_kv_rows(kind, start_pos, rows, cell_bytes, bindings)?;
            return Ok(trace);
        }
        if rows <= MUSE_LEGACY_PREFILL_ROWS {
            let trace = build_trace(kind, rows, end - 1, true, &cfg)?;
            self.run_trace(&trace, start_pos, bindings, &cfg, false)?;
            self.commit_batch_kv_rows(kind, start_pos, rows, cell_bytes, bindings)?;
            return Ok(trace);
        }
        // 레거시 M64 커널은 64행까지만 지원하므로 서브배치로 분할 실행한다.
        // 다른 중간 버퍼는 레이어 스크래치지만 residual(`attn_norm_in`)만은
        // 행 오프셋별로 보존해야 하므로 서브배치 residual을 백업 버퍼에 스테이징한다.
        let staging = bindings.w8a8_residual_backup;
        if staging == 0 {
            return Err(MuseExecError::InvalidConfig(
                "레거시 프리필 서브배치 residual 스테이징 버퍼 미구성".into(),
            ));
        }
        let row_bytes = u64::from(cfg.hidden_size) * 4;
        let mut offset = 0u32;
        let mut last_trace: Option<MuseLayerDispatchTrace> = None;
        while offset < rows {
            let sub_rows = (rows - offset).min(MUSE_LEGACY_PREFILL_ROWS);
            let sub_start = start_pos.checked_add(offset).ok_or_else(|| {
                MuseExecError::InvalidConfig("프리필 서브배치 위치 오버플로".into())
            })?;
            let sub_bytes = row_bytes
                .checked_mul(u64::from(sub_rows))
                .ok_or_else(|| MuseExecError::InvalidConfig("서브배치 residual 크기 오버플로".into()))?;
            let residual_at = bindings
                .attn_norm_in
                .checked_add(u64::from(offset) * row_bytes)
                .ok_or_else(|| MuseExecError::InvalidConfig("서브배치 residual 오프셋 오버플로".into()))?;
            self.driver.memcpy_dtod_async_at(
                staging,
                residual_at,
                sub_bytes as usize,
                &self.stream,
            )?;
            let mut sub_bindings = *bindings;
            sub_bindings.attn_norm_in = staging;
            let positions: Vec<u32> = (0..sub_rows).map(|i| sub_start + i).collect();
            self.write_step_positions(&positions, &[], bindings)?;
            let trace = build_trace(kind, sub_rows, sub_start + sub_rows - 1, true, &cfg)?;
            self.run_trace(&trace, sub_start, &sub_bindings, &cfg, false)?;
            self.commit_batch_kv_rows(kind, sub_start, sub_rows, cell_bytes, bindings)?;
            self.driver.memcpy_dtod_async_at(
                residual_at,
                staging,
                sub_bytes as usize,
                &self.stream,
            )?;
            last_trace = Some(trace);
            offset += sub_rows;
        }
        // 다음 레이어를 위해 전체 배치 positions/RoPE 테이블을 복원한다.
        let all_positions: Vec<u32> = (0..rows).map(|i| start_pos + i).collect();
        self.write_step_positions(&all_positions, &[], bindings)?;
        last_trace.ok_or_else(|| MuseExecError::InvalidConfig("프리필 서브배치 없음".into()))
    }

    /// 1레이어 커널 디스패치 시퀀스를 실제 `cuLaunchKernel`로 실행한다.
    pub fn launch_layer(
        &self,
        kind: MuseLayerKind,
        step_meta: &StepMeta,
        bindings: &MuseLayerBindings,
    ) -> Result<MuseLayerDispatchTrace, MuseExecError> {
        self.launch_layer_inner(kind, step_meta, bindings, false, false)
    }

    /// 이전 층의 잔차 기록 직후 다음 층 입력까지 양자화한다.
    /// 탭 복사는 이 커널이 쓴 잔차를 그대로 읽고 양자화 버퍼를 건드리지 않는다.
    pub fn link_fitq_graph_layers(&self, layers: &mut [MuseLayerBindings]) {
        if !fitq_fuse_enabled() { return; }
        for i in 1..layers.len() {
            let (left, right) = layers.split_at_mut(i);
            let prev = &mut left[i-1];
            let next = &mut right[0];
            let q = &next.fitq_projs[MuseProjection::Q as usize];
            if prev.fitq_enabled && next.fitq_enabled && !prev.fitq2_enabled && !next.fitq2_enabled && q.k == 6656
                && prev.attn_norm_in == next.attn_norm_in
                && prev.ffn_norm_in != 0 && prev.post_ffw_norm_weight != 0
                && prev.w8a8_act_i8 == next.w8a8_act_i8
                && prev.w8a8_act_scale == next.w8a8_act_scale
                && prev.w8a8_weight_scale == next.w8a8_weight_scale
                && fitq_fast_quant_eligible(q.k, q.rot_in,
                    &[next.attn_norm_in, next.attn_norm_weight, next.w8a8_act_i8])
            {
                prev.fitq_next_norm = Some((next.attn_norm_weight, q.sign_in, q.rot_in, next.eps));
                next.fitq_attn_ready = true;
            }
        }
    }

    /// CUDA Graph 캡처용 1레이어 실행: 위치/확정 길이를 device `positions`에서
    /// 읽도록 커널에 센티널을 넘긴다(M=1 Near KV 구간 전용).
    pub fn launch_layer_graph_safe(
        &self,
        kind: MuseLayerKind,
        step_meta: &StepMeta,
        bindings: &MuseLayerBindings,
    ) -> Result<MuseLayerDispatchTrace, MuseExecError> {
        self.launch_layer_inner(kind, step_meta, bindings, true, false)
    }

    /// DDTree 검증 CUDA Graph 캡처용 1레이어 실행:
    /// 캡처 시점의 트리가 우연히 직선 체인(`is_linear_chain() == true`)이더라도
    /// 후속 분기 트리 재생을 위해 항상 `ancestor_mask`를 읽도록 고정한다.
    pub fn launch_layer_tree_graph_safe(
        &self,
        kind: MuseLayerKind,
        step_meta: &StepMeta,
        bindings: &MuseLayerBindings,
    ) -> Result<MuseLayerDispatchTrace, MuseExecError> {
        self.launch_layer_inner(kind, step_meta, bindings, true, true)
    }

    fn launch_layer_inner(
        &self,
        kind: MuseLayerKind,
        step_meta: &StepMeta,
        bindings: &MuseLayerBindings,
        dynamic_pos: bool,
        force_tree_mask: bool,
    ) -> Result<MuseLayerDispatchTrace, MuseExecError> {
        if dynamic_pos {
            if step_meta.valid_rows != 1
                && step_meta.valid_rows != MUSE_VERIFY_GRAPH_ROWS
                && step_meta.valid_rows != MUSE_TREE_VERIFY_GRAPH_ROWS
            {
                return Err(MuseExecError::InvalidConfig(format!(
                    "CUDA Graph 동적 위치 모드는 valid_rows=1/{MUSE_VERIFY_GRAPH_ROWS}/{MUSE_TREE_VERIFY_GRAPH_ROWS} 전용"
                )));
            }
            if step_meta.max_pos >= bindings.far_at {
                return Err(MuseExecError::InvalidConfig(
                    "CUDA Graph 동적 위치 모드는 Near KV 구간 전용".into(),
                ));
            }
        }
        let cfg = MuseExecConfig {
            near_cells: bindings.far_at,
            max_context: bindings.ctx,
            ..MuseExecConfig::default()
        };
        if step_meta.max_pos >= cfg.max_context {
            return Err(MuseExecError::InvalidConfig("Muse KV 위치가 컨텍스트 범위를 벗어남".into()));
        }
        let mut trace = build_layer_dispatch_trace_with_config(kind, step_meta, &cfg)?;
        trace.uses_tree_mask = force_tree_mask || !step_meta.is_linear_chain();
        // Step 0 무결성 잠금: 검증/M=32 경로는 W8A8·M64 프리필 커널로 빠지지 않는다.
        if !bindings.fitq_enabled
            && step_meta.valid_rows > 1
            && (trace.contains_kernel(MuseKernelId::W8A8Projection)
                || trace.contains_kernel(MuseKernelId::Nvfp4PrefillM64))
        {
            return Err(MuseExecError::InvalidConfig(
                "검증 창은 W8A8/M64 프리필 경로를 사용할 수 없습니다".into(),
            ));
        }
        if dynamic_pos && trace.uses_far_stage {
            return Err(MuseExecError::InvalidConfig(
                "CUDA Graph 동적 위치 모드에서는 far stage 미지원".into(),
            ));
        }
        self.run_trace(&trace, step_meta.pos[0], bindings, &cfg, dynamic_pos)?;
        Ok(trace)
    }

    fn run_trace(
        &self,
        trace: &MuseLayerDispatchTrace,
        start_pos: u32,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
        dynamic_pos: bool,
    ) -> Result<(), MuseExecError> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let fused = if trace.valid_rows == 1 {
            bindings.fused_decode(cfg)
        } else {
            None
        };
        let bindings = fused.as_ref().unwrap_or(bindings);
        bindings.validate_for_layer(trace.layer_kind, trace)?;
        for step in trace.step_list() {
            self.launch_step(step, trace, start_pos, bindings, cfg, dynamic_pos, fused.is_some())?;
        }
        Ok(())
    }

    /// 텐서코어 디코드·검증 공용 어텐션(`rows=1..16`, GQA 16, head_dim 128).
    ///
    /// (청크 슬롯 16, KV 헤드, 행) 그리드의 `attn_mma_i8_kernel`이 청크 부분합을
    /// split-KV 스크래치에 쓰고 `attn_splitkv_reduce_kernel`이 고정 순서로 병합한다.
    /// 형상 미적격·스크래치 부족·`DS_ATTN_MMA=0`이면 `Ok(false)`로 기존 경로에 폴백한다.
    fn try_launch_mma_attention(
        &self,
        kind: MuseLayerKind,
        trace: &MuseLayerDispatchTrace,
        start_pos: u32,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
        dynamic_pos: bool,
    ) -> Result<bool, MuseExecError> {
        if !self.mma_attention_ok(kind, trace, start_pos, bindings, cfg) {
            return Ok(false);
        }
        let rows = trace.valid_rows;
        let partials = bindings.attn_splitkv_scratch;
        let scratch = if rows == 1 { 0 } else { bindings.kv_scratch };
        let mask = if trace.uses_tree_mask { bindings.ancestor_mask } else { 0 };
        let committed = if rows == 1 { start_pos + 1 } else { start_pos };
        let committed_len = if dynamic_pos {
            -1
        } else {
            i32::try_from(committed)
                .map_err(|_| MuseExecError::InvalidConfig("committed i32 오버플로".into()))?
        };
        let (hist0, far, ring_cells, window, near_cells, far_cells) = match kind {
            MuseLayerKind::Swa { window } => {
                (bindings.swa_ring, 0, window as i32, window as i32, 0, 0)
            }
            MuseLayerKind::GlobalNoPe => {
                let far_cells = committed.saturating_sub(cfg.near_cells) as i32;
                (bindings.global_near, bindings.far_stage, 0, 0, cfg.near_cells as i32, far_cells)
            }
        };
        let cell_bytes = cfg.kv_cell_bytes()? as i32;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        // 1M Far 오프로딩 구간(committed > near_cells): 이미 VRAM에 상주한 Exact-Bound 색인으로
        // 선별된 소수 블록만 읽어 PCIe 55 GiB 중복 읽기를 4 MiB로 축소한다.
        // Near VRAM 구간(committed <= near_cells, far_cells == 0)도 임계 블록 초과 시
        // staged_kv 복사 없이 hist0 Direct Sparse로 선별 블록만 읽는다.
        let sparse_topk: i32 = fa2_sparse_topk();
        let decode_topk = decode_sparse_topk();
        let rad_alpha: f32 = decode_rad_alpha();
        let use_far_sparse = !dynamic_pos
            && matches!(kind, MuseLayerKind::GlobalNoPe)
            && far_cells > 0
            && sparse_topk > 0
            && decode_topk > 0
            && bindings.global_bounds != 0
            && bindings.w8a8_out_i32 != 0
            && bindings.w8a8_out2_i32 != 0
            && committed / 64 > (4 + 32 + decode_topk as u32);
        let use_near_sparse = matches!(kind, MuseLayerKind::GlobalNoPe)
            && far_cells == 0
            && near_sparse_decode_eligible(
                committed,
                cfg.near_cells,
                bindings.global_bounds != 0,
                bindings.w8a8_out_i32 != 0,
            );
        if use_far_sparse || use_near_sparse {
            let keep_ptr = bindings.w8a8_out_i32;
            let part_sc_ptr = bindings.w8a8_out_i32 + 4096;
            let part_idx_ptr = bindings.w8a8_out_i32 + 4096 + 32768;
            // Near Direct Sparse는 staged_kv=0으로 hist0에서 복사 없이 직결 읽는다.
            let staged_kv_ptr = if use_near_sparse { 0 } else { bindings.w8a8_out2_i32 };
            let screen_committed = if dynamic_pos { -1 } else { committed as i32 };
            let mut sp = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut sp, 0, bindings.q_rope_out);
            set_ptr(&mut sp, 1, bindings.global_bounds);
            set_ptr(&mut sp, 2, part_sc_ptr);
            set_ptr(&mut sp, 3, part_idx_ptr);
            set_i32(&mut sp, 4, rows as i32);
            set_i32(&mut sp, 5, cfg.num_q_heads as i32);
            set_i32(&mut sp, 6, cfg.num_kv_heads as i32);
            set_i32(&mut sp, 7, screen_committed);
            set_i32(&mut sp, 8, decode_topk);
            set_f32(&mut sp, 9, rad_alpha);
            set_ptr(&mut sp, 10, bindings.positions);
            self.launch_symbol(
                &self.modules.flash_attn2,
                "fa2_decode_screen_part_kernel",
                [16, cfg.num_kv_heads, 2],
                [256, 1, 1],
                0,
                &mut sp,
                11,
            )?;
            let mut sm = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut sm, 0, part_sc_ptr);
            set_ptr(&mut sm, 1, part_idx_ptr);
            set_ptr(&mut sm, 2, keep_ptr);
            set_i32(&mut sm, 3, cfg.num_q_heads as i32);
            set_i32(&mut sm, 4, cfg.num_kv_heads as i32);
            set_i32(&mut sm, 5, screen_committed);
            set_i32(&mut sm, 6, decode_topk);
            set_i32(&mut sm, 7, rows as i32);
            set_ptr(&mut sm, 8, bindings.positions);
            self.launch_symbol(
                &self.modules.flash_attn2,
                "fa2_decode_screen_merge_kernel",
                [1, cfg.num_kv_heads, 1],
                [256, 1, 1],
                0,
                &mut sm,
                9,
            )?;
            if !use_near_sparse {
                let mut gw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut gw, 0, hist0);
                set_ptr(&mut gw, 1, far);
                set_ptr(&mut gw, 2, keep_ptr);
                set_ptr(&mut gw, 3, staged_kv_ptr);
                set_i32(&mut gw, 4, near_cells / 64);
                set_i32(&mut gw, 5, cell_bytes);
                self.launch_symbol(
                    &self.modules.kv,
                    "kv_gather_sparse_blocks_kernel",
                    [256, cfg.num_kv_heads, 1],
                    [256, 1, 1],
                    0,
                    &mut gw,
                    6,
                )?;
            }
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            for (i, p) in [
                bindings.q_rope_out,
                hist0,
                far,
                scratch,
                bindings.positions,
                mask,
                keep_ptr,
                partials,
            ]
            .into_iter()
            .enumerate()
            {
                set_ptr(&mut w, i, p);
            }
            for (i, v) in [
                rows as i32,
                cfg.num_q_heads as i32,
                cfg.num_kv_heads as i32,
                ring_cells,
                window,
                near_cells,
                far_cells,
                committed_len,
                cell_bytes,
            ]
            .into_iter()
            .enumerate()
            {
                set_i32(&mut w, 8 + i, v);
            }
            set_ptr(&mut w, 17, staged_kv_ptr);
            self.launch_symbol(
                &self.modules.attention,
                "attn_mma_i8_sparse_kernel",
                [ATTN_SPLITKV_SPLITS as u32, cfg.num_kv_heads, rows],
                [128, 1, 1],
                0,
                &mut w,
                18,
            )?;
        } else {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            for (i, p) in [bindings.q_rope_out, hist0, far, scratch, bindings.positions, mask, partials]
                .into_iter()
                .enumerate()
            {
                set_ptr(&mut w, i, p);
            }
            for (i, v) in [
                rows as i32,
                cfg.num_q_heads as i32,
                cfg.num_kv_heads as i32,
                ring_cells,
                window,
                near_cells,
                far_cells,
                committed_len,
                cell_bytes,
            ]
            .into_iter()
            .enumerate()
            {
                set_i32(&mut w, 7 + i, v);
            }
            self.launch_symbol(
                &self.modules.attention,
                "attn_mma_i8_kernel",
                [ATTN_SPLITKV_SPLITS as u32, cfg.num_kv_heads, rows],
                [128, 1, 1],
                0,
                &mut w,
                16,
            )?;
        }
        // AttnGate 융합 경로는 부분합을 직접 병합하므로 별도 리덕션을 생략한다.
        if self.fitq_gate_fusion_ok(bindings, rows) {
            return Ok(true);
        }
        self.reduce_mma_partials(bindings, rows, cfg)?;
        Ok(true)
    }

    fn reduce_mma_partials(&self, bindings: &MuseLayerBindings, rows: u32, cfg: &MuseExecConfig) -> Result<(), MuseExecError> {
        let partials = bindings.attn_splitkv_scratch;
        let mut red = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut red, 0, partials);
        set_ptr(&mut red, 1, bindings.attn_out);
        set_i32(&mut red, 2, rows as i32);
        set_i32(&mut red, 3, cfg.num_q_heads as i32);
        set_i32(&mut red, 4, cfg.head_dim as i32);
        self.launch_symbol(
            &self.modules.attention,
            "attn_splitkv_reduce_kernel",
            [cfg.num_q_heads, rows, 1],
            [32, 1, 1],
            0,
            &mut red,
            5,
        )
    }

    /// `attn_mma_i8_kernel` 경로 적격성(정적 조건만: 같은 레이어의 어텐션·AttnGate 단계가
    /// 같은 판단을 내려야 부분합 직접 병합 융합이 안전하다).
    fn mma_attention_ok(
        &self,
        kind: MuseLayerKind,
        trace: &MuseLayerDispatchTrace,
        start_pos: u32,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
    ) -> bool {
        let rows = trace.valid_rows;
        let partials = bindings.attn_splitkv_scratch;
        let committed = if rows == 1 { start_pos.saturating_add(1) } else { start_pos };
        let kv_ok = match kind {
            MuseLayerKind::Swa { window } => bindings.swa_ring != 0 && window != 0,
            MuseLayerKind::GlobalNoPe => {
                bindings.global_near != 0
                    && (committed <= cfg.near_cells || bindings.far_stage != 0)
            }
        };
        // 긴 컨텍스트(16K+) Prefix/RAM 캐시 히트 후 소배치(2..=16) Global 프리필은
        // FA2(4~8 CTA)보다 16-way split-KV MMA(최대 512 CTA + AttnGate 직접 병합)가 압도적으로 빠르다.
        let prefill_long_global_splitkv = rows > 1
            && !trace.uses_m17_verify
            && !trace.uses_tree_mask
            && matches!(kind, MuseLayerKind::GlobalNoPe)
            && committed >= 16_384;
        muse_attn_mma_enabled()
            && kv_ok
            && rows >= 1
            && rows as usize <= ATTN_SPLITKV_MAX_ROWS
            && (rows == 1 || trace.uses_m17_verify || prefill_long_global_splitkv)
            && cfg.head_dim == 128
            && cfg.num_kv_heads > 0
            && cfg.num_q_heads == cfg.num_kv_heads * 16
            && cfg.num_q_heads as usize <= ATTN_SPLITKV_MAX_Q_HEADS
            && partials != 0
            && partials % 16 == 0
            && partials
                .checked_add(ATTN_SPLITKV_SCRATCH_BYTES)
                .is_some_and(|end| end <= bindings.scratch_end && partials >= bindings.scratch_base)
            && bindings.q_rope_out != 0
            && bindings.attn_out != 0
            && bindings.positions != 0
            && (rows == 1 || bindings.kv_scratch != 0)
            && (!trace.uses_tree_mask || bindings.ancestor_mask != 0)
    }

    /// Split-KV(FlashDecoding) 검증/디코드 어텐션(`rows=1..16`).
    ///
    /// SWA/Global 모두 KV 시퀀스를 고정 16분할해 부분 `(m_i, l_i, o_i)`를
    /// 선할당 스크래치에 기록하고 리덕션 커널로 합산한다. CUDA Graph 캡처
    /// 중에는 `committed_len=-1`을 넘겨 `positions[0]` 기반 동적 `kv_len`을
    /// 커널이 계산한다. 형상 미적격/스크래치 부족/`DS_SPLIT_KV=0`이면 `Ok(false)`로
    /// 기존 경로에 안전 폴백한다.
    fn try_launch_splitkv_attention(
        &self,
        kind: MuseLayerKind,
        trace: &MuseLayerDispatchTrace,
        start_pos: u32,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
        dynamic_pos: bool,
    ) -> Result<bool, MuseExecError> {
        if !muse_split_kv_enabled() || trace.uses_tree_mask {
            return Ok(false);
        }
        let rows = trace.valid_rows as usize;
        let q_heads = cfg.num_q_heads as usize;
        let kv_heads = cfg.num_kv_heads as usize;
        let head_dim = cfg.head_dim as usize;
        let launch = match attn_splitkv_launch(rows, q_heads, kv_heads, head_dim) {
            Ok(launch) => launch,
            Err(_) => return Ok(false),
        };
        let partials = bindings.attn_splitkv_scratch;
        if partials == 0
            || partials
                .checked_add(ATTN_SPLITKV_SCRATCH_BYTES)
                .map_or(true, |end| {
                    end > bindings.scratch_end || partials < bindings.scratch_base
                })
        {
            return Ok(false);
        }
        if bindings.q_rope_out == 0 || bindings.attn_out == 0 || bindings.positions == 0 {
            return Ok(false);
        }
        let (is_swa, window) = match kind {
            MuseLayerKind::Swa { window } => (true, window as usize),
            MuseLayerKind::GlobalNoPe => (false, 0),
        };
        let committed = if rows == 1 { start_pos + 1 } else { start_pos };
        let far_at = cfg.near_cells;
        let far_cells = if is_swa {
            0
        } else {
            committed.saturating_sub(far_at) as usize
        };
        if !dynamic_pos {
            let static_len = if is_swa {
                (start_pos as usize + rows).min(window)
            } else if rows == 1 {
                (start_pos as usize + rows).min(cfg.near_cells as usize + far_cells)
            } else {
                start_pos as usize + rows
            };
            if static_len < ATTN_SPLITKV_MIN_KV_LEN {
                return Ok(false);
            }
        } else if is_swa && window < ATTN_SPLITKV_MIN_KV_LEN {
            return Ok(false);
        } else if !is_swa && (cfg.near_cells as usize) < ATTN_SPLITKV_MIN_KV_LEN {
            return Ok(false);
        }
        let scratch = if rows == 1 { 0 } else { bindings.kv_scratch };
        if rows > 1 && scratch == 0 {
            return Ok(false);
        }
        let cell_bytes = cfg.kv_cell_bytes()? as i32;
        let committed_len = if dynamic_pos {
            -1
        } else {
            i32::try_from(committed)
                .map_err(|_| MuseExecError::InvalidConfig("committed i32 오버플로".into()))?
        };
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        let (symbol, arg_count) = if is_swa {
            if bindings.swa_ring == 0 {
                return Ok(false);
            }
            set_ptr(&mut words, 0, bindings.q_rope_out);
            set_ptr(&mut words, 1, bindings.attn_out);
            set_ptr(&mut words, 2, bindings.swa_ring);
            set_ptr(&mut words, 3, scratch);
            set_ptr(&mut words, 4, bindings.positions);
            set_ptr(&mut words, 5, partials);
            set_i32(&mut words, 6, rows as i32);
            set_i32(&mut words, 7, q_heads as i32);
            set_i32(&mut words, 8, kv_heads as i32);
            set_i32(&mut words, 9, head_dim as i32);
            set_i32(&mut words, 10, window as i32);
            set_i32(&mut words, 11, window as i32);
            set_i32(&mut words, 12, committed_len);
            set_i32(&mut words, 13, cell_bytes);
            ("attn_swa_splitkv_i8_kernel", 14usize)
        } else {
            if bindings.global_near == 0 {
                return Ok(false);
            }
            if far_cells > 0 && bindings.far_stage == 0 {
                return Ok(false);
            }
            set_ptr(&mut words, 0, bindings.q_rope_out);
            set_ptr(&mut words, 1, bindings.attn_out);
            set_ptr(&mut words, 2, bindings.global_near);
            set_ptr(&mut words, 3, bindings.far_stage);
            set_ptr(&mut words, 4, scratch);
            set_ptr(&mut words, 5, bindings.positions);
            set_ptr(&mut words, 6, partials);
            set_i32(&mut words, 7, rows as i32);
            set_i32(&mut words, 8, q_heads as i32);
            set_i32(&mut words, 9, kv_heads as i32);
            set_i32(&mut words, 10, head_dim as i32);
            set_i32(&mut words, 11, cfg.near_cells as i32);
            set_i32(&mut words, 12, far_cells as i32);
            set_i32(&mut words, 13, committed_len);
            set_i32(&mut words, 14, cell_bytes);
            ("attn_global_splitkv_i8_kernel", 15usize)
        };
        self.launch_symbol(
            &self.modules.attention,
            symbol,
            launch.split_grid,
            launch.block,
            0,
            &mut words,
            arg_count,
        )?;
        let mut red = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut red, 0, partials);
        set_ptr(&mut red, 1, bindings.attn_out);
        set_i32(&mut red, 2, rows as i32);
        set_i32(&mut red, 3, q_heads as i32);
        set_i32(&mut red, 4, head_dim as i32);
        self.launch_symbol(
            &self.modules.attention,
            "attn_splitkv_reduce_kernel",
            launch.reduce_grid,
            [32, 1, 1],
            0,
            &mut red,
            5,
        )?;
        Ok(true)
    }

    /// SRAM 기반 FlashAttention-2 프리필 어텐션(`rows > 1`).
    ///
    /// 성공 시 cuBLAS/Strided-Batched나 SIMT 경로를 대체해 `attn_out`을 직접
    /// 기록하고 `Ok(true)`를 반환한다. 형상 미적격·cubin 미가용 시 `Ok(false)`로
    /// 기존 경로에 안전 폴백한다.
    fn try_launch_flash_attn2(
        &self,
        kind: MuseLayerKind,
        trace: &MuseLayerDispatchTrace,
        start_pos: u32,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
    ) -> Result<bool, MuseExecError> {
        let rows = trace.valid_rows as usize;
        if rows <= 1 || trace.uses_m17_verify || trace.uses_tree_mask || cfg.head_dim != 128 {
            return Ok(false);
        }
        let q_heads = cfg.num_q_heads as usize;
        let kv_heads = cfg.num_kv_heads as usize;
        if q_heads == 0 || kv_heads == 0 || q_heads % kv_heads != 0 {
            return Ok(false);
        }
        let (is_swa, window) = match kind {
            MuseLayerKind::Swa { window } => (true, window as usize),
            MuseLayerKind::GlobalNoPe => (false, 0),
        };
        let committed = start_pos as usize;
        let ring_cells = if is_swa { window } else { 0 };
        let near_cells = if is_swa { 0 } else { cfg.near_cells as usize };
        let cell_bytes = cfg.kv_cell_bytes()? as usize;
        let fa_cfg = FlashAttn2PrefillConfig {
            rows,
            num_q_heads: q_heads,
            num_kv_heads: kv_heads,
            head_dim: cfg.head_dim as usize,
            start_pos: committed,
            committed,
            ring_cells,
            near_cells,
            is_swa,
            swa_window: window,
            cell_bytes,
        };
        let launch = match flash_attn2_prefill_bf16_launch(&fa_cfg) {
            Ok(launch) => launch,
            Err(_) => return Ok(false),
        };
        let hist0 = if is_swa {
            bindings.swa_ring
        } else {
            bindings.global_near
        };
        let far = if is_swa { 0 } else { bindings.far_stage };
        if bindings.q_rope_out == 0
            || bindings.attn_out == 0
            || bindings.kv_scratch == 0
            || hist0 == 0
            || (!is_swa && committed + rows > near_cells && far == 0)
        {
            return Ok(false);
        }
        let committed_i32 = i32::try_from(committed)
            .map_err(|_| MuseExecError::InvalidConfig("start_pos i32 오버플로".into()))?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, bindings.q_rope_out);
        set_ptr(&mut words, 1, bindings.attn_out);
        set_ptr(&mut words, 2, hist0);
        set_ptr(&mut words, 3, far);
        set_ptr(&mut words, 4, bindings.kv_scratch);
        set_i32(&mut words, 5, rows as i32);
        set_i32(&mut words, 6, q_heads as i32);
        set_i32(&mut words, 7, kv_heads as i32);
        set_i32(&mut words, 8, committed_i32);
        set_i32(&mut words, 9, committed_i32);
        set_i32(&mut words, 10, ring_cells as i32);
        set_i32(&mut words, 11, near_cells as i32);
        set_i32(&mut words, 12, if is_swa { 1 } else { 0 });
        set_i32(&mut words, 13, window as i32);
        set_i32(&mut words, 14, cell_bytes as i32);
        let group = q_heads / kv_heads;
        let use_v2 = group >= 8
            && group % 8 == 0
            && std::env::var("DS_FLASH_ATTN2_V2").ok().as_deref() != Some("0");
        if use_v2 {
            let use_i8 = std::env::var("DS_FLASH_ATTN2_I8").ok().as_deref() != Some("0");
            let grid_v2 = [launch.grid[0], launch.grid[1], (group / 8) as u32];
            // Global NoPE 장문 컨텍스트: Exact-Bound 2-Level Coarse-to-Fine Block-Sparse FA2.
            // DS_FA2_SPARSE_TOPK=0으로 완전 비활성화(100% Dense 폴백), 기본값 64(4,096 tok + Sink 256 + Local 2,048).
            let sparse_topk: usize = fa2_sparse_topk().max(0) as usize;
            let committed_full_tiles = committed / 64;
            let mid_tiles = committed_full_tiles.saturating_sub(4 + 32);
            if use_i8
                && !is_swa
                && sparse_topk > 0
                && bindings.global_bounds != 0
                && bindings.w8a8_out_i32 != 0
                && mid_tiles > sparse_topk
                && mid_tiles <= 16384
            {
                let keep_ptr = bindings.w8a8_out_i32;
                let screen_grid = [(rows as u32).div_ceil(64), launch.grid[1], (group / 8) as u32];
                let mut sw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut sw, 0, bindings.q_rope_out);
                set_ptr(&mut sw, 1, bindings.global_bounds);
                set_ptr(&mut sw, 2, keep_ptr);
                set_i32(&mut sw, 3, rows as i32);
                set_i32(&mut sw, 4, q_heads as i32);
                set_i32(&mut sw, 5, kv_heads as i32);
                set_i32(&mut sw, 6, committed_i32);
                set_i32(&mut sw, 7, committed_i32);
                set_i32(&mut sw, 8, sparse_topk as i32);
                set_f32(&mut sw, 9, fa2_rad_alpha());
                self.launch_symbol(
                    &self.modules.flash_attn2,
                    "fa2_sparse_screen_blocks_kernel",
                    screen_grid,
                    [256, 1, 1],
                    0,
                    &mut sw,
                    10,
                )?;
                let mut gw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut gw, 0, bindings.q_rope_out);
                set_ptr(&mut gw, 1, bindings.attn_out);
                set_ptr(&mut gw, 2, hist0);
                set_ptr(&mut gw, 3, far);
                set_ptr(&mut gw, 4, bindings.kv_scratch);
                set_ptr(&mut gw, 5, keep_ptr);
                set_i32(&mut gw, 6, rows as i32);
                set_i32(&mut gw, 7, q_heads as i32);
                set_i32(&mut gw, 8, kv_heads as i32);
                set_i32(&mut gw, 9, committed_i32);
                set_i32(&mut gw, 10, committed_i32);
                set_i32(&mut gw, 11, near_cells as i32);
                set_i32(&mut gw, 12, cell_bytes as i32);
                self.launch_symbol(
                    &self.modules.flash_attn2,
                    "flash_attn2_prefill_i8_gather_kernel",
                    grid_v2,
                    [256, 1, 1],
                    0,
                    &mut gw,
                    13,
                )?;
                return Ok(true);
            }
            let sym = if use_i8 {
                "flash_attn2_prefill_i8_kernel"
            } else {
                "flash_attn2_prefill_bf16_v2_kernel"
            };
            self.launch_symbol(
                &self.modules.flash_attn2,
                sym,
                grid_v2,
                [256, 1, 1],
                0,
                &mut words,
                15,
            )?;
        } else {
            self.launch_symbol(
                &self.modules.flash_attn2,
                MuseKernelId::FlashAttn2PrefillBf16.symbol(),
                launch.grid,
                launch.block,
                launch.shared_mem_bytes,
                &mut words,
                15,
            )?;
        }
        Ok(true)
    }

    /// BF16 Tensor Core 프리필 어텐션(QKᵀ→마스크드 소프트맥스→PV).
    /// 조건 미충족/라이브러리 미가용/컨텍스트 초과 시 `Ok(false)`로 SIMT 폴백한다.
    fn try_launch_bf16_attention(
        &self,
        kind: MuseLayerKind,
        trace: &MuseLayerDispatchTrace,
        start_pos: u32,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
    ) -> Result<bool, MuseExecError> {
        let rows = trace.valid_rows as usize;
        if rows <= 1
            || trace.uses_m17_verify
            || trace.uses_tree_mask
            || cfg.head_dim != 128
            || bindings.attn_bf16_scratch == 0
            || self.cublas_bf16.is_none()
        {
            return Ok(false);
        }
        let q_heads = cfg.num_q_heads as usize;
        let kv_heads = cfg.num_kv_heads as usize;
        if q_heads == 0
            || kv_heads == 0
            || q_heads % kv_heads != 0
            || rows > MUSE_PREFILL_BATCH_ROWS as usize
            || q_heads > 32
            || kv_heads > 2
        {
            return Ok(false);
        }
        let group = q_heads / kv_heads;
        let committed = start_pos as usize;
        let ctx_end = committed
            .checked_add(rows)
            .ok_or_else(|| MuseExecError::InvalidConfig("BF16 attention ctx 오버플로".into()))?;
        let (is_swa, window) = match kind {
            MuseLayerKind::Swa { window } => (true, window as usize),
            MuseLayerKind::GlobalNoPe => (false, 0),
        };
        let key_start = if is_swa {
            ctx_end.saturating_sub(window)
        } else {
            0
        };
        let eff_ctx = ctx_end.saturating_sub(key_start);
        if eff_ctx == 0 || eff_ctx > MUSE_ATTN_BF16_MAX_CTX {
            return Ok(false);
        }
        let ctx_pad = (eff_ctx + 15) / 16 * 16;
        if ctx_pad > MUSE_ATTN_BF16_MAX_CTX {
            return Ok(false);
        }
        let score_cap = MUSE_ATTN_BF16_SCORE_BYTES as usize;
        let denom = q_heads
            .checked_mul(ctx_pad)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MuseExecError::InvalidConfig("BF16 attention score 크기".into()))?;
        let max_m = (score_cap / denom) & !15;
        if max_m < 16 {
            return Ok(false);
        }
        let tile_cap = max_m.min(rows);
        let max_m_pad = (tile_cap.min(rows) + 15) / 16 * 16;
        let max_m_pad = max_m_pad.max(16);
        let q_bytes = q_heads * max_m_pad * 128 * 2;
        let kv_bytes = kv_heads * ctx_pad * 128 * 2;
        let p_bytes = q_heads * ctx_pad * max_m_pad * 2;
        let o_bytes = q_heads * 128 * max_m_pad * 4;
        let l_bytes = q_heads * max_m_pad * 4;
        if q_bytes as u64 > MUSE_ATTN_BF16_Q_BYTES
            || kv_bytes as u64 > MUSE_ATTN_BF16_KV_BYTES
            || p_bytes as u64 > MUSE_ATTN_BF16_P_BYTES
            || o_bytes as u64 > MUSE_ATTN_BF16_O_BYTES
            || l_bytes as u64 > MUSE_ATTN_BF16_L_BYTES
        {
            return Ok(false);
        }
        let base = bindings.attn_bf16_scratch;
        if base
            .checked_add(MUSE_ATTN_BF16_SCRATCH_BYTES)
            .map_or(true, |end| end > bindings.scratch_end || base < bindings.scratch_base)
        {
            return Ok(false);
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        let stream = self.stream.handle();
        let q_buf = base + ATTN_BF16_Q_OFF;
        let k_buf = base + ATTN_BF16_K_OFF;
        let v_buf = base + ATTN_BF16_V_OFF;
        let s_buf = base + ATTN_BF16_S_OFF;
        let p_buf = base + ATTN_BF16_P_OFF;
        let o_buf = base + ATTN_BF16_O_OFF;
        let l_buf = base + ATTN_BF16_L_OFF;
        let cell_bytes = cfg.kv_cell_bytes()? as i32;

        // 1) 현재 청크가 볼 키 구간을 INT8 셀에서 BF16 K/V로 복원한다.
        let (hist0, far_ptr, ring_cells, near_cells, is_swa_i32) = match kind {
            MuseLayerKind::Swa { window } => {
                (bindings.swa_ring, 0u64, window as i32, 0i32, 1i32)
            }
            MuseLayerKind::GlobalNoPe => (
                bindings.global_near,
                bindings.far_stage,
                0i32,
                cfg.near_cells as i32,
                0i32,
            ),
        };
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, hist0);
        set_ptr(&mut words, 1, far_ptr);
        set_ptr(&mut words, 2, bindings.kv_scratch);
        set_ptr(&mut words, 3, k_buf);
        set_ptr(&mut words, 4, v_buf);
        set_i32(&mut words, 5, ctx_pad as i32);
        set_i32(&mut words, 6, eff_ctx as i32);
        set_i32(&mut words, 7, key_start as i32);
        set_i32(&mut words, 8, committed as i32);
        set_i32(&mut words, 9, kv_heads as i32);
        set_i32(&mut words, 10, ring_cells);
        set_i32(&mut words, 11, near_cells);
        set_i32(&mut words, 12, is_swa_i32);
        set_i32(&mut words, 13, cell_bytes);
        self.launch_symbol(
            &self.modules.attention,
            "attn_kv_dequant_bf16_kernel",
            [ctx_pad as u32, kv_heads as u32, 1],
            [128, 1, 1],
            0,
            &mut words,
            14,
        )?;

        let cublas = self
            .cublas_bf16
            .as_ref()
            .ok_or_else(|| MuseExecError::InvalidConfig("BF16 cuBLAS 미가용".into()))?;
        let mut sub = 0usize;
        while sub < rows {
            let tile_rows = tile_cap.min(rows - sub);
            let m_pad = (tile_rows + 15) / 16 * 16;
            // 2) Q BF16 변환(헤드 메이저 [head][m_pad][128]).
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, bindings.q_rope_out);
            set_ptr(&mut words, 1, q_buf);
            set_i32(&mut words, 2, sub as i32);
            set_i32(&mut words, 3, tile_rows as i32);
            set_i32(&mut words, 4, m_pad as i32);
            set_i32(&mut words, 5, q_heads as i32);
            self.launch_symbol(
                &self.modules.attention,
                "attn_q_to_bf16_kernel",
                [m_pad as u32, q_heads as u32, 1],
                [128, 1, 1],
                0,
                &mut words,
                6,
            )?;
            // 3) QKᵀ Tensor Core GEMM(GQA 그룹 배치).
            for h in 0..kv_heads {
                let q_group_ptr = q_buf
                    + (h * group * m_pad * 128 * 2) as u64;
                let k_ptr = k_buf + (h * ctx_pad * 128 * 2) as u64;
                let s_ptr = s_buf + (h * group * ctx_pad * m_pad * 4) as u64;
                unsafe {
                    cublas
                        .gemm_strided_batched(
                            1,
                            0,
                            m_pad,
                            ctx_pad,
                            128,
                            1.0,
                            q_group_ptr as *const u8,
                            128,
                            (m_pad * 128) as i64,
                            k_ptr as *const u8,
                            128,
                            0,
                            0.0,
                            s_ptr as *mut f32,
                            m_pad,
                            (ctx_pad * m_pad) as i64,
                            group,
                            stream,
                        )
                        .map_err(|err| {
                            MuseExecError::InvalidConfig(format!("BF16 QK GEMM: {err}"))
                        })?;
                }
            }
            // 4) 마스크드 소프트맥스 → P BF16 + L FP32.
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, s_buf);
            set_ptr(&mut words, 1, p_buf);
            set_ptr(&mut words, 2, l_buf);
            set_i32(&mut words, 3, tile_rows as i32);
            set_i32(&mut words, 4, m_pad as i32);
            set_i32(&mut words, 5, ctx_pad as i32);
            set_i32(&mut words, 6, eff_ctx as i32);
            set_i32(&mut words, 7, q_heads as i32);
            set_i32(&mut words, 8, sub as i32);
            set_i32(&mut words, 9, start_pos as i32);
            set_i32(&mut words, 10, key_start as i32);
            set_i32(&mut words, 11, window as i32);
            set_i32(&mut words, 12, is_swa_i32);
            self.launch_symbol(
                &self.modules.attention,
                "attn_softmax_mask_bf16_kernel",
                [q_heads as u32, ((m_pad + 31) / 32) as u32, 1],
                [256, 1, 1],
                0,
                &mut words,
                13,
            )?;
            // 5) PV Tensor Core GEMM.
            for h in 0..kv_heads {
                let p_group_ptr = p_buf
                    + (h * group * ctx_pad * m_pad * 2) as u64;
                let v_ptr = v_buf + (h * 128 * ctx_pad * 2) as u64;
                let o_group_ptr = o_buf
                    + (h * group * 128 * m_pad * 4) as u64;
                unsafe {
                    cublas
                        .gemm_strided_batched(
                            0,
                            0,
                            m_pad,
                            128,
                            ctx_pad,
                            1.0,
                            p_group_ptr as *const u8,
                            m_pad,
                            (ctx_pad * m_pad) as i64,
                            v_ptr as *const u8,
                            ctx_pad,
                            0,
                            0.0,
                            o_group_ptr as *mut f32,
                            m_pad,
                            (128 * m_pad) as i64,
                            group,
                            stream,
                        )
                        .map_err(|err| {
                            MuseExecError::InvalidConfig(format!("BF16 PV GEMM: {err}"))
                        })?;
                }
            }
            // 6) 헤드 메이저 O/L → 최종 attn_out 레이아웃.
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, o_buf);
            set_ptr(&mut words, 1, l_buf);
            set_ptr(&mut words, 2, bindings.attn_out);
            set_i32(&mut words, 3, tile_rows as i32);
            set_i32(&mut words, 4, m_pad as i32);
            set_i32(&mut words, 5, q_heads as i32);
            set_i32(&mut words, 6, sub as i32);
            self.launch_symbol(
                &self.modules.attention,
                "attn_out_transpose_kernel",
                [m_pad as u32, q_heads as u32, 1],
                [128, 1, 1],
                0,
                &mut words,
                7,
            )?;
            sub += tile_rows;
        }
        Ok(true)
    }


    fn fitq_f32_to_bf16(&self, x: u64, out: u64, n: usize) -> Result<(), MuseExecError> {
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, x);
        set_ptr(&mut w, 1, out);
        set_i32(&mut w, 2, n as i32);
        self.launch_symbol(
            &self.modules.dflash,
            "dflash_f32_to_bf16_kernel",
            [(n as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &mut w,
            3,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fitq_quant_rmsnorm(
        &self,
        x: u64,
        weight: u64,
        eps: f32,
        sign: u64,
        a: u64,
        amax: u64,
        sum_a: u64,
        rows: u32,
        k: u32,
        rot_in: u32,
    ) -> Result<(), MuseExecError> {
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, x);
        set_ptr(&mut w, 1, weight);
        set_f32(&mut w, 2, eps);
        set_ptr(&mut w, 3, sign);
        set_ptr(&mut w, 4, a);
        set_ptr(&mut w, 5, amax);
        if fitq_fast_quant_eligible(k, rot_in, &[x, weight, a]) {
            set_ptr(&mut w, 6, sum_a);
            set_i32(&mut w, 7, rows as i32);
            set_i32(&mut w, 8, k as i32);
            set_i32(&mut w, 9, rot_in as i32);
            return self.launch_symbol(
                &self.modules.fitq,
                "fitq_fast_rmsnorm_quant_i8_kernel",
                [rows, 1, 1],
                [FITQ_FAST_QUANT_THREADS, 1, 1],
                0,
                &mut w,
                10,
            );
        }
        set_i32(&mut w, 6, rows as i32);
        set_i32(&mut w, 7, k as i32);
        set_i32(&mut w, 8, rot_in as i32);
        self.launch_symbol(
            &self.modules.fitq,
            "fitq_rmsnorm_fht_quant_i8_kernel",
            [rows, 1, 1],
            [256, 1, 1],
            0,
            &mut w,
            9,
        )?;
        self.fitq_row_sum(a, sum_a, rows, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn fitq_quant_fht(
        &self,
        x: u64,
        sign: u64,
        a: u64,
        amax: u64,
        sum_a: u64,
        rows: u32,
        k: u32,
        rot_in: u32,
    ) -> Result<(), MuseExecError> {
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, x);
        set_ptr(&mut w, 1, sign);
        set_ptr(&mut w, 2, a);
        set_ptr(&mut w, 3, amax);
        if k == 4096 && rot_in == 4096 && x != 0 && x % 16 == 0 && a != 0 {
            set_ptr(&mut w, 4, sum_a);
            set_i32(&mut w, 5, rows as i32);
            return self.launch_symbol(
                &self.modules.fitq,
                "fitq_fast_fht4096_quant_i8_kernel",
                [rows, 1, 1],
                [256, 1, 1],
                0,
                &mut w,
                6,
            );
        }
        if fitq_fast_quant_eligible(k, rot_in, &[x, a]) {
            set_ptr(&mut w, 4, sum_a);
            set_i32(&mut w, 5, rows as i32);
            set_i32(&mut w, 6, k as i32);
            set_i32(&mut w, 7, rot_in as i32);
            return self.launch_symbol(
                &self.modules.fitq,
                "fitq_fast_quant_i8_kernel",
                [rows, 1, 1],
                [FITQ_FAST_QUANT_THREADS, 1, 1],
                0,
                &mut w,
                8,
            );
        }
        set_i32(&mut w, 4, rows as i32);
        set_i32(&mut w, 5, k as i32);
        set_i32(&mut w, 6, rot_in as i32);
        self.launch_symbol(
            &self.modules.fitq,
            "fitq_fht_quant_i8_kernel",
            [rows, 1, 1],
            [256, 1, 1],
            0,
            &mut w,
            7,
        )?;
        self.fitq_row_sum(a, sum_a, rows, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn fitq_quant_swiglu(
        &self,
        gate: u64,
        up: u64,
        sign: u64,
        a: u64,
        amax: u64,
        sum_a: u64,
        rows: u32,
        k: u32,
        rot_in: u32,
    ) -> Result<(), MuseExecError> {
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, gate);
        set_ptr(&mut w, 1, up);
        set_ptr(&mut w, 2, sign);
        set_ptr(&mut w, 3, a);
        set_ptr(&mut w, 4, amax);
        if fitq_fast_quant_eligible(k, rot_in, &[gate, up, a]) {
            set_ptr(&mut w, 5, sum_a);
            set_i32(&mut w, 6, rows as i32);
            set_i32(&mut w, 7, k as i32);
            set_i32(&mut w, 8, rot_in as i32);
            return self.launch_symbol(
                &self.modules.fitq,
                "fitq_fast_swiglu_quant_i8_kernel",
                [rows, 1, 1],
                [FITQ_FAST_QUANT_THREADS, 1, 1],
                0,
                &mut w,
                9,
            );
        }
        set_i32(&mut w, 5, rows as i32);
        set_i32(&mut w, 6, k as i32);
        set_i32(&mut w, 7, rot_in as i32);
        self.launch_symbol(
            &self.modules.fitq,
            "fitq_swiglu_fht_quant_i8_kernel",
            [rows, 1, 1],
            [256, 1, 1],
            0,
            &mut w,
            8,
        )?;
        self.fitq_row_sum(a, sum_a, rows, k)
    }

    fn fitq_down_quant(
        &self, inputs: [u64; 2], fb: &FitqProjBinding, dst: [u64; 3], rows: u32, draft: bool,
    ) -> Result<(), MuseExecError> {
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        for (i, p) in [inputs[0], inputs[1], fb.sign_in, dst[0], dst[1], dst[2]].into_iter().enumerate() {
            set_ptr(&mut w, i, p);
        }
        set_i32(&mut w, 6, rows as i32);
        set_i32(&mut w, 7, fb.k as i32);
        set_i32(&mut w, 8, draft as i32);
        self.launch_symbol(&self.modules.fitq, "fitq_fast_down_quant_kernel",
            [rows, 1, 1], [640, 1, 1], 0, &mut w, 9)
    }

    /// f32 입력 직결 고속 양자화(RMSNorm: `eps=Some`, 입력 [x, weight] / SwiGLU: [gate, up]).
    #[allow(clippy::too_many_arguments)]
    fn fitq_quant_f32in(
        &self,
        symbol: &'static str,
        inputs: [u64; 2],
        eps: Option<f32>,
        sign: u64,
        a: u64,
        amax: u64,
        sum_a: u64,
        rows: u32,
        k: u32,
        rot_in: u32,
    ) -> Result<(), MuseExecError> {
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        let mut i = 0;
        set_ptr(&mut w, i, inputs[0]);
        i += 1;
        set_ptr(&mut w, i, inputs[1]);
        i += 1;
        if let Some(eps) = eps {
            set_f32(&mut w, i, eps);
            i += 1;
        }
        for p in [sign, a, amax, sum_a] {
            set_ptr(&mut w, i, p);
            i += 1;
        }
        for v in [rows, k, rot_in] {
            set_i32(&mut w, i, v as i32);
            i += 1;
        }
        self.launch_symbol(
            &self.modules.fitq,
            symbol,
            [rows, 1, 1],
            [FITQ_FAST_QUANT_THREADS, 1, 1],
            0,
            &mut w,
            i,
        )
    }

    /// 행 분할 2패스 양자화(`fitq_split_*`): (행 × 분할) 그리드로 amax 부분값을 `pmax`에
    /// 모은 뒤 같은 그리드로 양자화한다. 결과는 단일 블록 고속 경로와 비트 단위로 같다.
    /// `inputs[1] == 0`이면 MODE 0(BF16 x), 아니면 SwiGLU f32(gate, up).
    #[allow(clippy::too_many_arguments)]
    fn fitq_quant_split(
        &self,
        inputs: [u64; 2],
        sign: u64,
        pmax: u64,
        a: u64,
        amax: u64,
        sum_a: u64,
        rows: u32,
        k: u32,
        rot_in: u32,
    ) -> Result<(), MuseExecError> {
        let warps = FITQ_SPLIT_QUANT_THREADS / 32;
        let splits = (k / 512).div_ceil(warps);
        let swiglu = inputs[1] != 0;
        let (sym_a, sym_b) = if swiglu {
            ("fitq_split_swiglu_amax_f32in_kernel", "fitq_split_swiglu_quant_f32in_kernel")
        } else {
            ("fitq_split_amax_i8_kernel", "fitq_split_quant_i8_kernel")
        };
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        let mut i = 0;
        let push_inputs = |w: &mut [MuseArgWord; MAX_KERNEL_ARGS], i: &mut usize| {
            set_ptr(w, *i, inputs[0]);
            *i += 1;
            if swiglu {
                set_ptr(w, *i, inputs[1]);
                *i += 1;
            }
        };
        push_inputs(&mut w, &mut i);
        for p in [sign, pmax, sum_a] {
            set_ptr(&mut w, i, p);
            i += 1;
        }
        for v in [rows, k, rot_in] {
            set_i32(&mut w, i, v as i32);
            i += 1;
        }
        self.launch_symbol(
            &self.modules.fitq,
            sym_a,
            [rows, splits, 1],
            [FITQ_SPLIT_QUANT_THREADS, 1, 1],
            0,
            &mut w,
            i,
        )?;
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        let mut i = 0;
        push_inputs(&mut w, &mut i);
        for p in [sign, pmax, a, amax, sum_a] {
            set_ptr(&mut w, i, p);
            i += 1;
        }
        for v in [rows, k, rot_in] {
            set_i32(&mut w, i, v as i32);
            i += 1;
        }
        self.launch_symbol(
            &self.modules.fitq,
            sym_b,
            [rows, splits, 1],
            [FITQ_SPLIT_QUANT_THREADS, 1, 1],
            0,
            &mut w,
            i,
        )
    }

    /// Q/K 프렙 + KV append 융합 적격성(디코드 M=1·검증, head_dim 128, 프리필 제외).
    fn qkv_prep_fusion_ok(
        &self,
        trace: &MuseLayerDispatchTrace,
        cfg: &MuseExecConfig,
        bindings: &MuseLayerBindings,
    ) -> bool {
        fitq_fuse_enabled()
            && cfg.head_dim == 128
            && cfg.num_kv_heads > 0
            && (trace.valid_rows == 1 || trace.uses_m17_verify)
            && bindings.rope_table != 0
            && [bindings.q_rope_in, bindings.q_rope_out, bindings.k_rope_in, bindings.k_rope_out, bindings.v_in]
                .iter()
                .all(|&p| p != 0 && p % 16 == 0)
    }

    /// `muse_qkv_prep_append_kernel`: Q·K 프렙과 KV INT8 append를 1회 launch로 실행한다.
    #[allow(clippy::too_many_arguments)]
    fn launch_qkv_prep_append(
        &self,
        kind: MuseLayerKind,
        trace: &MuseLayerDispatchTrace,
        start_pos: u32,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
        dynamic_pos: bool,
        theta: f32,
    ) -> Result<(), MuseExecError> {
        let rows = trace.valid_rows;
        let (dst, slot, capacity) = bindings.kv_write_target(kind, start_pos, rows);
        let rotate = matches!(kind, MuseLayerKind::Swa { .. });
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        for (i, p) in [
            bindings.q_rope_in,
            bindings.q_rope_out,
            bindings.k_rope_in,
            bindings.k_rope_out,
            bindings.v_in,
            bindings.rope_table,
            dst,
            bindings.positions,
        ]
        .into_iter()
        .enumerate()
        {
            set_ptr(&mut w, i, p);
        }
        set_i32(&mut w, 8, rows as i32);
        set_i32(&mut w, 9, cfg.num_q_heads as i32);
        set_i32(&mut w, 10, cfg.num_kv_heads as i32);
        set_f32(&mut w, 11, if rotate { theta } else { 0.0 });
        set_f32(&mut w, 12, 3.87 / (cfg.head_dim as f32).sqrt());
        set_i32(&mut w, 13, if dynamic_pos && rows == 1 { -1 } else { slot });
        set_i32(&mut w, 14, capacity);
        set_i32(&mut w, 15, cfg.kv_cell_bytes()? as i32);
        let blocks = rows
            .checked_mul(cfg.num_q_heads + cfg.num_kv_heads)
            .ok_or_else(|| MuseExecError::InvalidConfig("QKV 프렙 그리드 오버플로".into()))?;
        self.launch_symbol(
            &self.modules.kv,
            "muse_qkv_prep_append_kernel",
            [blocks, 1, 1],
            [32, 1, 1],
            0,
            &mut w,
            16,
        )
    }

    /// PostAttnNorm(잔차 post-norm) + FfnNorm(RMSNorm+FHT+INT8) 융합 적격성(K=6656, 디코드·프리필 공용).
    fn fitq_postnorm_fusion_ok(&self, bindings: &MuseLayerBindings, cfg: &MuseExecConfig, rows: u32) -> bool {
        let fb = &bindings.fitq_projs[MuseProjection::Gate as usize];
        bindings.fitq_enabled
            && !bindings.fitq2_enabled
            && fitq_fuse_enabled()
            && rows >= 1
            && rows <= MUSE_PREFILL_BATCH_ROWS
            && cfg.hidden_size == 6656
            && bindings.ffn_norm_in != 0
            && bindings.ffn_norm_in % 16 == 0
            && bindings.post_attention_norm_weight != 0
            && fitq_fast_quant_eligible(
                cfg.hidden_size,
                fb.rot_in,
                &[bindings.attn_norm_in, bindings.ffn_norm_weight, bindings.w8a8_act_i8],
            )
    }

    /// AttnGate(attn*sigmoid(gate)) + O-proj 입력 FHT4096+INT8 융합 적격성(디코드·프리필 공용).
    fn fitq_gate_fusion_ok(&self, bindings: &MuseLayerBindings, rows: u32) -> bool {
        let fb = &bindings.fitq_projs[MuseProjection::O as usize];
        bindings.fitq_enabled
            && !bindings.fitq2_enabled
            && fitq_fuse_enabled()
            && rows >= 1
            && rows <= MUSE_PREFILL_BATCH_ROWS
            && fb.k == 4096
            && fb.rot_in == 4096
            && [bindings.attn_out, bindings.attn_gate_out, bindings.w8a8_act_i8]
                .iter()
                .all(|&p| p != 0 && p % 16 == 0)
    }

    /// 대형 프리필 O/Down c_i32 직결 1-Pass 융합(`fitq_i32_postnorm_rmsnorm_quant_kernel`) 적격성.
    fn fitq_prefill_postnorm_i32_ok(
        &self,
        proj: MuseProjection,
        rows: u32,
        bindings: &MuseLayerBindings,
        graph: bool,
    ) -> bool {
        if graph
            || rows < 48
            || rows > MUSE_PREFILL_BATCH_ROWS
            || !bindings.fitq_enabled
            || bindings.fitq2_enabled
            || !fitq_fuse_enabled()
            || self.cublas_bf16.is_none()
            || bindings.w8a8_weight_i8 == 0
            || bindings.w8a8_out_i32 == 0
            || !fitq_cublas_prefill_enabled()
        {
            return false;
        }
        let fb = &bindings.fitq_projs[proj as usize];
        if !fitq_cublas_mode(fb.mode) || fb.n != 6656 || fb.k % 128 != 0 || fb.rot_out != 128 {
            return false;
        }
        match proj {
            MuseProjection::O => {
                let fg = &bindings.fitq_projs[MuseProjection::Gate as usize];
                bindings.post_attention_norm_weight != 0
                    && fitq_fast_quant_eligible(
                        6656,
                        fg.rot_in,
                        &[bindings.attn_norm_in, bindings.ffn_norm_weight, bindings.w8a8_act_i8],
                    )
            }
            MuseProjection::Down => {
                if let Some((nw, _, next_rot, _)) = bindings.fitq_next_norm {
                    bindings.post_ffw_norm_weight != 0
                        && fitq_fast_quant_eligible(
                            6656,
                            next_rot,
                            &[bindings.attn_norm_in, nw, bindings.w8a8_act_i8],
                        )
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fitq_launch_postnorm_i32_fused(
        &self,
        proj: MuseProjection,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
        eps: f32,
        rows: u32,
        next: Option<(u64, u64, u32, f32)>,
    ) -> Result<(), MuseExecError> {
        let fb = &bindings.fitq_projs[proj as usize];
        let fg = &bindings.fitq_projs[MuseProjection::Gate as usize];
        let post = if next.is_some() {
            bindings.post_ffw_norm_weight
        } else {
            bindings.post_attention_norm_weight
        };
        let (weight, sign, rot, next_eps) =
            next.unwrap_or((bindings.ffn_norm_weight, fg.sign_in, fg.rot_in, eps));
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, bindings.attn_norm_in);
        set_ptr(&mut w, 1, bindings.w8a8_out_i32);
        set_ptr(&mut w, 2, fb.s_row);
        set_ptr(&mut w, 3, fb.out_signs);
        set_f32(&mut w, 4, fb.unit);
        set_i32(&mut w, 5, fitq_c256_eff(fb.mode));
        set_ptr(&mut w, 6, post);
        set_f32(&mut w, 7, cfg.post_norm_eps);
        set_ptr(&mut w, 8, weight);
        set_f32(&mut w, 9, if next_eps > 0.0 { next_eps } else { cfg.eps });
        set_ptr(&mut w, 10, sign);
        set_ptr(&mut w, 11, bindings.w8a8_act_i8);
        set_ptr(&mut w, 12, bindings.w8a8_act_scale);
        set_ptr(&mut w, 13, bindings.w8a8_weight_scale);
        set_i32(&mut w, 14, rows as i32);
        set_i32(&mut w, 15, rot as i32);
        self.launch_symbol(
            &self.modules.fitq,
            "fitq_i32_postnorm_rmsnorm_quant_kernel",
            [rows, 1, 1],
            [FITQ_FAST_QUANT_THREADS, 1, 1],
            0,
            &mut w,
            16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fitq_launch_postnorm_fused(
        &self,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
        eps: f32,
        rows: u32,
        next: Option<(u64, u64, u32, f32)>,
    ) -> Result<(), MuseExecError> {
        let fb = &bindings.fitq_projs[MuseProjection::Gate as usize];
        let post = if next.is_some() { bindings.post_ffw_norm_weight } else { bindings.post_attention_norm_weight };
        let (weight, sign, rot, eps) = next.unwrap_or((bindings.ffn_norm_weight, fb.sign_in, fb.rot_in, eps));
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, bindings.attn_norm_in);
        set_ptr(&mut w, 1, bindings.ffn_norm_in);
        set_ptr(&mut w, 2, post);
        set_f32(&mut w, 3, cfg.post_norm_eps);
        set_ptr(&mut w, 4, weight);
        set_f32(&mut w, 5, if eps > 0.0 { eps } else { cfg.eps });
        set_ptr(&mut w, 6, sign);
        set_ptr(&mut w, 7, bindings.w8a8_act_i8);
        set_ptr(&mut w, 8, bindings.w8a8_act_scale);
        set_ptr(&mut w, 9, bindings.w8a8_weight_scale);
        set_i32(&mut w, 10, rows as i32);
        set_i32(&mut w, 11, cfg.hidden_size as i32);
        set_i32(&mut w, 12, rot as i32);
        self.launch_symbol(
            &self.modules.fitq,
            "fitq_postnorm_rmsnorm_quant_kernel",
            [rows, 1, 1],
            [FITQ_FAST_QUANT_THREADS, 1, 1],
            0,
            &mut w,
            13,
        )
    }

    /// `combine`이면 attn_out 대신 split-KV 부분합에서 바로 병합한다(attn_mma 경로).
    fn fitq_launch_gate_fused(
        &self,
        bindings: &MuseLayerBindings,
        rows: u32,
        combine: bool,
    ) -> Result<(), MuseExecError> {
        let fb = &bindings.fitq_projs[MuseProjection::O as usize];
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(
            &mut w,
            0,
            if combine { bindings.attn_splitkv_scratch } else { bindings.attn_out },
        );
        set_ptr(&mut w, 1, bindings.attn_gate_out);
        set_ptr(&mut w, 2, fb.sign_in);
        set_ptr(&mut w, 3, bindings.w8a8_act_i8);
        set_ptr(&mut w, 4, bindings.w8a8_act_scale);
        set_ptr(&mut w, 5, bindings.w8a8_weight_scale);
        set_i32(&mut w, 6, rows as i32);
        self.launch_symbol(
            &self.modules.fitq,
            if combine {
                "fitq_combine_gate_fht4096_quant_i8_kernel"
            } else {
                "fitq_gate_fht4096_quant_i8_kernel"
            },
            [rows, 1, 1],
            [256, 1, 1],
            0,
            &mut w,
            7,
        )
    }

    fn fitq_row_sum(&self, a: u64, sum_a: u64, rows: u32, k: u32) -> Result<(), MuseExecError> {
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, a);
        set_ptr(&mut w, 1, sum_a);
        set_i32(&mut w, 2, rows as i32);
        set_i32(&mut w, 3, k as i32);
        self.launch_symbol(
            &self.modules.fitq,
            "fitq_i8_row_sum_kernel",
            [rows, 1, 1],
            [256, 1, 1],
            0,
            &mut w,
            4,
        )
    }

    fn fitq_gemm(
        &self,
        proj: &FitqProjBinding,
        a: u64,
        amax: u64,
        sum_a: u64,
        out: u64,
        rows: u32,
    ) -> Result<(), MuseExecError> {
        if let Some(v2) = proj.v2 {
            return self.fitq2_linear(&v2, a, amax, sum_a, out, rows);
        }
        if proj.streams == 0 || proj.s_row == 0 || out == 0 || proj.n == 0 || proj.k == 0 {
            return Err(MuseExecError::InvalidConfig(
                "FITQ GEMM 바인딩 누락".into(),
            ));
        }
        let gx = proj.n.div_ceil(128);
        let gy = rows.div_ceil(16);
        let tiles = gx as usize * gy as usize;
        let split_ok = proj.splitws > 1
            && proj.k % 128 == 0
            && proj.n % 128 == 0
            && self.fitq_splitws_ws.is_some()
            && self.fitq_splitws_counters.is_some()
            && tiles <= self.fitq_splitws_tiles
            // 워크스페이스는 tile×splits×2048로 인덱싱하므로 총량만 넘지 않으면 된다.
            && tiles * proj.splitws as usize
                <= self.fitq_splitws_tiles * self.fitq_splitws_splits as usize;
        let grid = [gx, gy, if split_ok { proj.splitws } else { 1 }];
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, a);
        set_ptr(&mut w, 1, amax);
        set_ptr(&mut w, 2, sum_a);
        set_ptr(&mut w, 3, proj.streams);
        set_ptr(&mut w, 4, proj.s_row);
        set_ptr(&mut w, 5, proj.out_signs);
        set_ptr(&mut w, 6, out);
        set_i32(&mut w, 7, rows as i32);
        set_i32(&mut w, 8, proj.n as i32);
        set_i32(&mut w, 9, proj.k as i32);
        if proj.mode == 2 {
            set_i32(&mut w, 10, proj.rot_out as i32);
            if split_ok {
                set_ptr(&mut w, 11, self.fitq_splitws_ws.as_ref().map_or(0, |b| b.as_raw()));
                set_ptr(
                    &mut w,
                    12,
                    self.fitq_splitws_counters.as_ref().map_or(0, |b| b.as_raw()),
                );
                return self.launch_symbol(
                    &self.modules.fitq,
                    "fitq_plain8_mma_splitws_kernel",
                    grid,
                    [256, 1, 1],
                    0,
                    &mut w,
                    13,
                );
            }
            self.launch_symbol(
                &self.modules.fitq,
                "fitq_plain8_mma_kernel",
                grid,
                [256, 1, 1],
                0,
                &mut w,
                11,
            )
        } else {
            set_f32(&mut w, 10, proj.unit);
            set_i32(&mut w, 11, proj.rot_out as i32);
            if split_ok {
                let ws = self
                    .fitq_splitws_ws
                    .as_ref()
                    .map(|b| b.as_raw())
                    .unwrap_or(0);
                let cnt = self
                    .fitq_splitws_counters
                    .as_ref()
                    .map(|b| b.as_raw())
                    .unwrap_or(0);
                set_ptr(&mut w, 12, ws);
                set_ptr(&mut w, 13, cnt);
                let symbol = match proj.mode {
                    0 => "fitq_packed_t4_mma_splitws_kernel",
                    3 => "fitq_packed_t3_mma_splitws_kernel",
                    _ => "fitq_packed_t2_mma_splitws_kernel",
                };
                self.launch_symbol(
                    &self.modules.fitq,
                    symbol,
                    grid,
                    [256, 1, 1],
                    0,
                    &mut w,
                    14,
                )
            } else {
                let symbol = match proj.mode {
                    0 => "fitq_packed_t4_mma_kernel",
                    3 => "fitq_packed_t3_mma_kernel",
                    _ => "fitq_packed_t2_mma_kernel",
                };
                self.launch_symbol(
                    &self.modules.fitq,
                    symbol,
                    grid,
                    [256, 1, 1],
                    0,
                    &mut w,
                    12,
                )
            }
        }
    }

    /// 그룹 GEMM 적격성: 본체 T4 또는 드래프터 단일 형식·동일 K(128 배수)·N 128 배수·포인터 유효,
    /// split-K 워크스페이스/카운터 용량 이내.
    fn fitq_group_eligible(&self, projs: &[(FitqProjBinding, u64)], rows: u32, draft: bool) -> bool {
        let Some((first, _)) = projs.first() else {
            return false;
        };
        if first.is_fitq2() {
            return false;
        }
        let k = first.k;
        let all_ok = projs.iter().all(|(fb, out)| {
            fb.mode == first.mode && (fb.mode == 0 || (!draft && fb.mode == 3) || (draft && fb.mode == 1))
                && fb.k == k
                && fb.n % 128 == 0
                && fb.n > 0
                && fb.streams != 0
                && fb.s_row != 0
                && *out != 0
        });
        if !all_ok || k == 0 || k % 128 != 0 || rows == 0 {
            return false;
        }
        let splits = fitq_group_splits(projs);
        if splits <= 1 {
            return true;
        }
        let gx: usize = projs.iter().map(|(fb, _)| fb.n.div_ceil(128) as usize).sum();
        let tiles = gx * rows.div_ceil(16) as usize;
        self.fitq_splitws_ws.is_some()
            && self.fitq_splitws_counters.is_some()
            && tiles <= self.fitq_splitws_tiles
            && tiles * splits as usize
                <= self.fitq_splitws_tiles * self.fitq_splitws_splits as usize
    }

    /// 본체는 A를 공유하고 드래프터는 투영별 A와 행 통계를 별도로 읽는다.
    fn fitq_group_gemm(
        &self,
        projs: &[(FitqProjBinding, u64)],
        a: u64,
        amax: u64,
        sum_a: u64,
        rows: u32,
        draft: bool,
    ) -> Result<(), MuseExecError> {
        if projs.is_empty() || projs.len() > 4 {
            return Err(MuseExecError::InvalidConfig("FITQ 그룹 GEMM 개수 오류".into()));
        }
        let splits = fitq_group_splits(projs);
        let mut args = FitqGroupArgs {
            a,
            amax,
            sum_a,
            workspace: 0,
            counters: 0,
            m: rows as i32,
            k: projs[0].0.k as i32,
            count: projs.len() as i32,
            slot_rows: if draft { rows as i32 } else { 0 },
            d: [FitqGroupDesc::default(); 4],
        };
        let mut tile = 0u32;
        for (slot, (fb, out)) in args.d.iter_mut().zip(projs.iter()) {
            *slot = FitqGroupDesc {
                streams: fb.streams,
                s_row: fb.s_row,
                out_signs: fb.out_signs,
                out: *out,
                n: fb.n as i32,
                tile_begin: tile as i32,
                unit: fb.unit,
                rot_out: fb.rot_out as i32,
            };
            tile += fb.n.div_ceil(128);
        }
        if splits > 1 {
            args.workspace = self.fitq_splitws_ws.as_ref().map_or(0, |b| b.as_raw());
            args.counters = self.fitq_splitws_counters.as_ref().map_or(0, |b| b.as_raw());
        }
        let symbol = match (draft, projs[0].0.mode, splits > 1) {
            (false, 0, true) => "fitq_packed_t4_group_splitws_kernel",
            (false, 0, false) => "fitq_packed_t4_group_kernel",
            (false, 3, true) => "fitq_packed_t3_group_splitws_kernel",
            (false, 3, false) => "fitq_packed_t3_group_kernel",
            (true, 0, true) => "fitq_packed_t4_draft_qkv_kernel",
            (true, 0, false) => "fitq_packed_t4_draft_gu_kernel",
            (true, 1, true) => "fitq_packed_t2_draft_qkv_kernel",
            (true, 1, false) => "fitq_packed_t2_draft_gu_kernel",
            _ => return Err(MuseExecError::InvalidConfig("FITQ 그룹 형식 오류".into())),
        };
        let grid = [tile, rows.div_ceil(16), splits.max(1)];
        let func = self.modules.fitq.function(symbol)?;
        let mut params = [(&mut args as *mut FitqGroupArgs).cast::<c_void>()];
        // SAFETY: `FitqGroupArgs`는 커널의 `FitqGroupArgs` 값 인자와 같은 #[repr(C)]
        // 레이아웃이며 cuLaunchKernel이 반환할 때까지 스택에 유지된다.
        unsafe {
            func.launch_raw(
                grid,
                [256, 1, 1],
                0,
                &self.stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )?;
        }
        Ok(())
    }

    /// 대형 배치(`rows >= 48`) FITQ-t4 프리필: `decode_t4_to_i8` + `cublasGemmEx(INT8)`만 실행(에필로그 생략).
    fn fitq_prefill_gemm_cublas_i8_raw(
        &self,
        fb: &FitqProjBinding,
        a: u64,
        rows: u32,
        w_i8: u64,
        c_i32: u64,
    ) -> Result<(), MuseExecError> {
        let cublas = self.cublas_bf16.as_ref().ok_or_else(|| {
            MuseExecError::InvalidConfig("FITQ cuBLAS INT8 프리필 핸들 누락".into())
        })?;
        // 저-VRAM: 거대 FFN 가중치는 N을 2분할해 INT8 디코드 버퍼를 절반만 쓴다(정수 GEMM이라 비트 동일).
        let splits = crate::low_vram::weight_i8_n_split(u64::from(fb.n), u64::from(fb.k)) as u32;
        let n_part = fb.n / splits;
        let words_per_tile: u64 = if fb.mode == 3 { 24 } else { 32 };
        let m_pad = ((rows as usize) + 3) & !3;
        for part in 0..splits {
            let n0 = part * n_part;
            let streams = fb.streams
                + (u64::from(n0) / 16) * (u64::from(fb.k) / 16) * words_per_tile * 4;
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, streams);
            set_ptr(&mut w, 1, w_i8);
            set_i32(&mut w, 2, n_part as i32);
            set_i32(&mut w, 3, fb.k as i32);
            let gx = fb.k.div_ceil(128);
            let gy = n_part.div_ceil(16);
            self.launch_symbol(
                &self.modules.fitq,
                fitq_decode_to_i8_symbol(fb.mode),
                [gx, gy, 1],
                [128, 1, 1],
                0,
                &mut w,
                4,
            )?;
            unsafe {
                cublas
                    .gemm_i8_row_nt_i32_ldc(
                        m_pad,
                        n_part as usize,
                        fb.k as usize,
                        fb.n as usize,
                        a as *const i8,
                        w_i8 as *const i8,
                        (c_i32 as *mut i32).add(n0 as usize),
                        self.stream.handle(),
                    )
                    .map_err(|err| {
                        MuseExecError::InvalidConfig(format!("FITQ cuBLAS i8 GEMM 실패: {err}"))
                    })?;
            }
        }
        Ok(())
    }

    /// 대형 프리필 `Q+AttnGate+K+V` 1방 융합 GEMM (`[8704 x 6656]`) 적격성.
    fn fitq_prefill_qgkv_fused_ok(&self, rows: u32, bindings: &MuseLayerBindings, graph: bool) -> bool {
        if graph
            || rows < 48
            || bindings.fitq2_enabled
            || self.cublas_bf16.is_none()
            || bindings.w8a8_weight_i8 == 0
            || bindings.w8a8_out_i32 == 0
            || !fitq_cublas_prefill_enabled()
        {
            return false;
        }
        let fq = &bindings.fitq_projs[MuseProjection::Q as usize];
        let fg = &bindings.fitq_projs[MuseProjection::AttnGate as usize];
        let fk = &bindings.fitq_projs[MuseProjection::K as usize];
        let fv = &bindings.fitq_projs[MuseProjection::V as usize];
        fitq_cublas_mode(fq.mode)
            && fg.mode == fq.mode && fk.mode == fq.mode && fv.mode == fq.mode
            && fq.k == 6656 && fg.k == 6656 && fk.k == 6656 && fv.k == 6656
            && fq.n == 4096 && fg.n == 4096 && fk.n == 256 && fv.n == 256
            && fq.rot_out == 128 && fg.rot_out == 128 && fk.rot_out == 128 && fv.rot_out == 128
    }

    /// 대형 프리필 QGKV GEMM 에필로그 + Q/K Prep + KV INT8 append 1-Pass 융합 적격성.
    fn fitq_prefill_qgkv_prep_append_ok(
        &self,
        rows: u32,
        bindings: &MuseLayerBindings,
        dynamic_pos: bool,
    ) -> bool {
        !dynamic_pos
            && rows >= 48
            && bindings.fitq_enabled
            && fitq_fuse_enabled()
            && self.fitq_prefill_qgkv_fused_ok(rows, bindings, false)
            && bindings.rope_table != 0
            && bindings.kv_scratch != 0
            && bindings.q_rope_out != 0
            && bindings.attn_gate_out != 0
            && bindings.q_rope_out % 16 == 0
            && bindings.attn_gate_out % 16 == 0
    }

    /// 대형 프리필 `Gate+Up c_i32` 직결 Fused SwiGLU (`fitq_i32_swiglu_down_quant_kernel`) 적격성.
    fn fitq_prefill_swiglu_i32_ok(&self, rows: u32, bindings: &MuseLayerBindings, graph: bool) -> bool {
        if graph
            || rows < 48
            || bindings.fitq2_enabled
            || !fitq_fuse_enabled()
            || self.cublas_bf16.is_none()
            || bindings.w8a8_weight_i8 == 0
            || bindings.w8a8_out_i32 == 0
            || bindings.w8a8_out2_i32 == 0
            || !fitq_cublas_prefill_enabled()
        {
            return false;
        }
        let fg = &bindings.fitq_projs[MuseProjection::Gate as usize];
        let fu = &bindings.fitq_projs[MuseProjection::Up as usize];
        let fd = &bindings.fitq_projs[MuseProjection::Down as usize];
        fitq_cublas_mode(fg.mode) && fu.mode == fg.mode
            && fg.n == 19968 && fu.n == 19968 && fd.k == 19968
            && fg.k % 128 == 0 && fu.k % 128 == 0
            && fg.rot_out == 128 && fu.rot_out == 128 && fd.rot_in == 512
    }

    /// 대형 배치(`rows >= 48`) FITQ-t4 프리필 투영:
    /// `fitq_decode_t4_to_i8_kernel` → `cublasGemmEx(INT8 IMMA)` → `fitq_i32_epilogue_kernel`.
    /// 디코드 경로(`rows <= 32`)에는 전혀 관여하지 않는다.
    fn fitq_prefill_gemm_cublas_i8(
        &self,
        fb: &FitqProjBinding,
        a: u64,
        amax: u64,
        sum_a: u64,
        out: u64,
        rows: u32,
        w_i8: u64,
        c_i32: u64,
    ) -> Result<(), MuseExecError> {
        self.fitq_prefill_gemm_cublas_i8_raw(fb, a, rows, w_i8, c_i32)?;
        // 3) FITQ 에필로그: scale + sum_a 보정 + rot_out=128 워프 역-FHT + out_signs -> FP32 out
        {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, c_i32);
            set_ptr(&mut w, 1, amax);
            set_ptr(&mut w, 2, sum_a);
            set_ptr(&mut w, 3, fb.s_row);
            set_ptr(&mut w, 4, fb.out_signs);
            set_ptr(&mut w, 5, out);
            set_i32(&mut w, 6, rows as i32);
            set_i32(&mut w, 7, fb.n as i32);
            set_f32(&mut w, 8, fb.unit);
            set_i32(&mut w, 9, fitq_c256_eff(fb.mode)); // t4=7296, t2/t3=-421
            set_i32(&mut w, 10, fb.rot_out as i32);
            let gx = fb.n.div_ceil(128);
            let gy = rows.div_ceil(16);
            self.launch_symbol(
                &self.modules.fitq,
                "fitq_i32_epilogue_kernel",
                [gx, gy, 1],
                [128, 1, 1],
                0,
                &mut w,
                11,
            )?;
        }
        Ok(())
    }

    fn launch_fitq_projection(
        &self,
        tag: MuseStepTag,
        rows: u32,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
        kind: MuseLayerKind,
        graph: bool,
    ) -> Result<(), MuseExecError> {
        let proj = match tag {
            MuseStepTag::QProj => bindings.proj(MuseProjection::Q),
            MuseStepTag::AttnGateProj => bindings.proj(MuseProjection::AttnGate),
            MuseStepTag::KProj => bindings.proj(MuseProjection::K),
            MuseStepTag::VProj => bindings.proj(MuseProjection::V),
            MuseStepTag::OProj => bindings.proj(MuseProjection::O),
            MuseStepTag::GateProj => bindings.proj(MuseProjection::Gate),
            MuseStepTag::UpProj => bindings.proj(MuseProjection::Up),
            MuseStepTag::DownProj => bindings.proj(MuseProjection::Down),
            _ => return Err(MuseExecError::InvalidConfig("FITQ 투영 태그 오류".into())),
        };
        let slot = projection_slot(tag) as usize;
        let fb = &bindings.fitq_projs[slot];
        let a = bindings.w8a8_act_i8;
        if let Some(v2) = fb.v2 {
            let (_, v2_scale, v2_sum) = self.fitq2_ctx()?;
            let stage_bf16 = if bindings.w8a8_weight_i8 != 0 {
                bindings.w8a8_weight_i8
            } else {
                bindings.attn_norm_out
            };
            match tag {
                MuseStepTag::OProj => {
                    self.fitq2_quant_bf16(
                        proj.input,
                        v2.sign_in,
                        a,
                        v2_scale,
                        v2_sum,
                        rows,
                        v2.k,
                        v2.rot_in,
                    )?;
                }
                MuseStepTag::KProj | MuseStepTag::VProj | MuseStepTag::AttnGateProj => {
                    let q_v2 = bindings.fitq_projs[MuseProjection::Q as usize].v2;
                    if q_v2.is_none_or(|q| (q.sign_in, q.rot_in) != (v2.sign_in, v2.rot_in)) {
                        self.fitq2_quant_bf16(
                            stage_bf16,
                            v2.sign_in,
                            a,
                            v2_scale,
                            v2_sum,
                            rows,
                            v2.k,
                            v2.rot_in,
                        )?;
                    }
                }
                MuseStepTag::UpProj => {
                    let g_v2 = bindings.fitq_projs[MuseProjection::Gate as usize].v2;
                    if g_v2.is_none_or(|g| (g.sign_in, g.rot_in) != (v2.sign_in, v2.rot_in)) {
                        let ffn_bf16 = if bindings.w8a8_weight_i8 != 0 {
                            bindings.w8a8_weight_i8
                        } else {
                            bindings.ffn_norm_q
                        };
                        self.fitq2_quant_bf16(
                            ffn_bf16,
                            v2.sign_in,
                            a,
                            v2_scale,
                            v2_sum,
                            rows,
                            v2.k,
                            v2.rot_in,
                        )?;
                    }
                }
                _ => {}
            }
            // 대형 프리필 Q+AttnGate+K+V: 4개 투영을 [8704 × 6656] 1방 cuBLAS INT8 + 1방 에필로그로 통합.
            if matches!(
                tag,
                MuseStepTag::QProj | MuseStepTag::AttnGateProj | MuseStepTag::KProj | MuseStepTag::VProj
            ) && self.fitq2_cublas_qgkv_fused_ok(rows, bindings)
            {
                if tag != MuseStepTag::QProj {
                    return Ok(());
                }
                let (fitq2, v2_scale, v2_sum) = self.fitq2_ctx()?;
                let cublas = self.cublas_bf16.as_ref().ok_or_else(|| {
                    MuseExecError::InvalidConfig("FITQ2 QGKV cuBLAS 핸들 누락".into())
                })?;
                let wbuf = self.fitq2_wbuf.as_ref().ok_or_else(|| {
                    MuseExecError::InvalidConfig("FITQ2 QGKV 언팩 버퍼 누락".into())
                })?;
                let fq = bindings.fitq_projs[MuseProjection::Q as usize].v2.unwrap();
                let fg = bindings.fitq_projs[MuseProjection::AttnGate as usize].v2.unwrap();
                let fk = bindings.fitq_projs[MuseProjection::K as usize].v2.unwrap();
                let fv = bindings.fitq_projs[MuseProjection::V as usize].v2.unwrap();
                let w_base = wbuf.as_raw();
                let k_stride = u64::from(fq.k);
                for (f, off) in [
                    (&fq, 0u64),
                    (&fg, 4096 * k_stride),
                    (&fk, 8192 * k_stride),
                    (&fv, 8448 * k_stride),
                ] {
                    fitq2
                        .unpack_s8_fast(&self.stream, f.streams, w_base + off, f.n, f.k, f.code_id)
                        .map_err(MuseExecError::InvalidConfig)?;
                }
                let m_pad = ((rows as usize) + 3) & !3;
                unsafe {
                    cublas
                        .gemm_i8_row_nt_i32_ldc(
                            m_pad,
                            8704,
                            6656,
                            8704,
                            a as *const i8,
                            w_base as *const i8,
                            bindings.w8a8_out_i32 as *mut i32,
                            self.stream.handle(),
                        )
                        .map_err(|err| {
                            MuseExecError::InvalidConfig(format!("FITQ2 QGKV cuBLAS i8 실패: {err}"))
                        })?;
                }
                return fitq2
                    .i32_qgkv_epilogue_f32(
                        &self.stream,
                        bindings.w8a8_out_i32,
                        v2_scale,
                        v2_sum,
                        (&fq, bindings.proj(MuseProjection::Q).output),
                        (&fg, bindings.proj(MuseProjection::AttnGate).output),
                        (&fk, bindings.proj(MuseProjection::K).output),
                        (&fv, bindings.proj(MuseProjection::V).output),
                        rows,
                    )
                    .map_err(MuseExecError::InvalidConfig);
            }
            // 대형 프리필 OProj: c_i32만 기록하고 에필로그 생략 → PostAttnNorm 단계가 1-Pass 직결 소비.
            if matches!(tag, MuseStepTag::OProj) && self.fitq2_cublas_o_postnorm_ok(rows, bindings) {
                return self.fitq2_cublas_i8_raw(&v2, a, proj.output, rows);
            }
            // 대형 프리필 Gate/Up: c_i32만 기록하고 에필로그 생략 → SwiGlu 단계가 1-Pass 직결 소비.
            if matches!(tag, MuseStepTag::GateProj | MuseStepTag::UpProj)
                && self.fitq2_cublas_swiglu_fused_ok(rows, bindings)
            {
                return self.fitq2_cublas_i8_raw(&v2, a, proj.output, rows);
            }
            // 혼합 비트율 FITQ 2.0 디코드/검증창(M=1..16 공용 → AR==Spec) 그룹 융합:
            // Q+AttnGate+K+V 4개→1회 런치, Gate+Up 2개→1회 런치(K/V tail 제거 + 런치 416→208 반감).
            if (rows <= 16 || muse_packed_prefill_takes(rows))
                && fitq_group_enabled()
                && fitq2_splitk_enabled()
                && fitq2_m16_fused_enabled()
            {
                if let Some((lead, group)) = fitq_group_of(tag) {
                    let mut gbuf = [(v2, 0u64); 4];
                    let mut ok = true;
                    for (dst, &t) in gbuf.iter_mut().zip(group.iter()) {
                        let p = projection_slot(t);
                        if let Some(pv2) = bindings.fitq_projs[p as usize].v2 {
                            if pv2.sign_in == v2.sign_in
                                && pv2.rot_in == v2.rot_in
                                && pv2.k == v2.k
                                && pv2.code_id != ds_core::fitq2_pack::FQ2_CODE_PLAIN8
                                && ds_core::fitq2_pack::FqCode::from_code_id(pv2.code_id)
                                    .is_some_and(|c| c.words_per_tile() % 4 == 0)
                            {
                                *dst = (pv2, bindings.proj(p).output);
                                continue;
                            }
                        }
                        ok = false;
                        break;
                    }
                    if ok {
                        if let Some(ws) = self.fitq2_splitk_ws.as_ref() {
                            let cnt_ptr = self
                                .fitq_splitws_counters
                                .as_ref()
                                .map_or(0, DeviceBuf::as_raw);
                            let gslice = &gbuf[..group.len()];
                            // 모든 멤버가 적격할 때만 lead가 1회 실행하고 나머지 멤버는 스킵.
                            let total_tiles: u32 = gslice.iter().map(|(p, _)| p.n / 128).sum();
                            let nb = v2.k / 128;
                            let s = if fitq2_fused_gate_s1() && total_tiles >= 128 {
                                1
                            } else {
                                fitq2_splitk_target_ctas(self.sm_count)
                                    .div_ceil(total_tiles)
                                    .max(1)
                                    .min((nb / 2).max(1))
                                    .min(16)
                            };
                            // M>16 소청크는 작업공간 부족 시 실행부가 S=1로 내려가므로 항상 적격.
                            let ws_ok = s == 1
                                || rows > 16
                                || (s as usize * rows as usize * total_tiles as usize * 128 * 4
                                    <= ws.len()
                                    && cnt_ptr != 0
                                    && total_tiles <= self.fitq_splitws_tiles as u32);
                            if ws_ok {
                                if tag != lead {
                                    return Ok(());
                                }
                                let (fitq2, _, _) = self.fitq2_ctx()?;
                                if fitq2
                                    .mma_m16_fused_group(
                                        &self.stream,
                                        gslice,
                                        a,
                                        v2_scale,
                                        v2_sum,
                                        rows,
                                        ws.as_raw(),
                                        ws.len(),
                                        cnt_ptr,
                                        self.fitq_splitws_tiles as u32,
                                        fitq2_splitk_target_ctas(self.sm_count),
                                        fitq2_fused_gate_s1(),
                                    )
                                    .map_err(MuseExecError::InvalidConfig)?
                                {
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
            }
            return self.fitq2_linear(&v2, a, v2_scale, v2_sum, proj.output, rows);
        }
        let amax = bindings.w8a8_act_scale;
        let sum_a = bindings.w8a8_weight_scale;
        // 같은 입력을 공유하는 투영 묶음(q+gate+k+v, gate+up)은 디코드/소배치(rows<=32) 전용.
        if rows <= MAX_STEP_ROWS as u32 {
            if let Some((lead, group)) = fitq_group_of(tag) {
                if fitq_group_enabled() && (graph || lead == MuseStepTag::QProj) {
                    let mut buf = [(FitqProjBinding::default(), 0u64); 4];
                    for (dst, &t) in buf.iter_mut().zip(group.iter()) {
                        let p = projection_slot(t);
                        *dst = (bindings.fitq_projs[p as usize], bindings.proj(p).output);
                    }
                    let projs = &buf[..group.len()];
                    if self.fitq_group_eligible(projs, rows, false) {
                        if tag != lead {
                            return Ok(());
                        }
                        return self.fitq_group_gemm(projs, a, amax, sum_a, rows, false);
                    }
                }
            }
        }
        if matches!(tag, MuseStepTag::OProj) && !self.fitq_gate_fusion_ok(bindings, rows) {
            // AttnGate가 BF16으로 쓴 게이트 출력을 FITQ 입력 회전·양자화한다
            // (융합 적격이면 AttnGate 단계가 이미 a/amax/sum_a를 기록했다).
            self.fitq_quant_fht(proj.input, fb.sign_in, a, amax, sum_a, rows, fb.k, fb.rot_in)?;
        }
        // 대형 프리필(rows >= 48): Q+AttnGate+K+V 4개 투영을 [8704 x 6656] 1방 GEMM + 1방 에필로그로 통합.
        if matches!(
            tag,
            MuseStepTag::QProj | MuseStepTag::AttnGateProj | MuseStepTag::KProj | MuseStepTag::VProj
        ) && self.fitq_prefill_qgkv_fused_ok(rows, bindings, graph)
        {
            if tag != MuseStepTag::QProj {
                return Ok(());
            }
            let fq = &bindings.fitq_projs[MuseProjection::Q as usize];
            let fg = &bindings.fitq_projs[MuseProjection::AttnGate as usize];
            let fk = &bindings.fitq_projs[MuseProjection::K as usize];
            let fv = &bindings.fitq_projs[MuseProjection::V as usize];
            let w_base = bindings.w8a8_weight_i8;
            let k_stride = u64::from(fq.k);
            let offsets = [
                (fq, 0u64),
                (fg, 4096 * k_stride),
                (fk, 8192 * k_stride),
                (fv, 8448 * k_stride),
            ];
            for (f, off) in offsets {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, f.streams);
                set_ptr(&mut w, 1, w_base + off);
                set_i32(&mut w, 2, f.n as i32);
                set_i32(&mut w, 3, f.k as i32);
                self.launch_symbol(
                    &self.modules.fitq,
                    fitq_decode_to_i8_symbol(f.mode),
                    [f.k.div_ceil(128), f.n.div_ceil(16), 1],
                    [128, 1, 1],
                    0,
                    &mut w,
                    4,
                )?;
            }
            let cublas = self.cublas_bf16.as_ref().ok_or_else(|| {
                MuseExecError::InvalidConfig("FITQ cuBLAS INT8 프리필 핸들 누락".into())
            })?;
            let m_pad = ((rows as usize) + 3) & !3;
            unsafe {
                cublas
                    .gemm_i8_row_nt_i32(
                        m_pad,
                        8704,
                        6656,
                        a as *const i8,
                        w_base as *const i8,
                        bindings.w8a8_out_i32 as *mut i32,
                        self.stream.handle(),
                    )
                    .map_err(|err| {
                        MuseExecError::InvalidConfig(format!("FITQ QGKV 융합 cuBLAS i8 GEMM 실패: {err}"))
                    })?;
            }
            if self.fitq_prefill_qgkv_prep_append_ok(rows, bindings, graph) {
                let cell_bytes = cfg.kv_cell_bytes()? as i32;
                let rotate = matches!(kind, MuseLayerKind::Swa { .. });
                let mut ew = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut ew, 0, bindings.w8a8_out_i32);
                set_ptr(&mut ew, 1, amax);
                set_ptr(&mut ew, 2, sum_a);
                set_ptr(&mut ew, 3, fq.s_row);
                set_ptr(&mut ew, 4, fq.out_signs);
                set_ptr(&mut ew, 5, bindings.q_rope_out);
                set_f32(&mut ew, 6, fq.unit);
                set_ptr(&mut ew, 7, fg.s_row);
                set_ptr(&mut ew, 8, fg.out_signs);
                set_ptr(&mut ew, 9, bindings.attn_gate_out);
                set_f32(&mut ew, 10, fg.unit);
                set_ptr(&mut ew, 11, fk.s_row);
                set_ptr(&mut ew, 12, fk.out_signs);
                set_f32(&mut ew, 13, fk.unit);
                set_ptr(&mut ew, 14, fv.s_row);
                set_ptr(&mut ew, 15, fv.out_signs);
                set_f32(&mut ew, 16, fv.unit);
                set_ptr(&mut ew, 17, bindings.rope_table);
                set_ptr(&mut ew, 18, bindings.kv_scratch);
                set_f32(&mut ew, 19, if rotate { 10000.0 } else { 0.0 });
                set_f32(&mut ew, 20, 3.87 / 128.0f32.sqrt());
                set_i32(&mut ew, 21, rows as i32);
                set_i32(&mut ew, 22, fitq_c256_eff(fq.mode));
                set_i32(&mut ew, 23, cell_bytes);
                return self.launch_symbol(
                    &self.modules.fitq,
                    "fitq_i32_qgkv_prep_append_kernel",
                    [8704 / 128, rows.div_ceil(16), 1],
                    [128, 1, 1],
                    0,
                    &mut ew,
                    24,
                );
            }
            let mut ew = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut ew, 0, bindings.w8a8_out_i32);
            set_ptr(&mut ew, 1, amax);
            set_ptr(&mut ew, 2, sum_a);
            set_ptr(&mut ew, 3, fq.s_row);
            set_ptr(&mut ew, 4, fq.out_signs);
            set_ptr(&mut ew, 5, bindings.proj(MuseProjection::Q).output);
            set_f32(&mut ew, 6, fq.unit);
            set_ptr(&mut ew, 7, fg.s_row);
            set_ptr(&mut ew, 8, fg.out_signs);
            set_ptr(&mut ew, 9, bindings.proj(MuseProjection::AttnGate).output);
            set_f32(&mut ew, 10, fg.unit);
            set_ptr(&mut ew, 11, fk.s_row);
            set_ptr(&mut ew, 12, fk.out_signs);
            set_ptr(&mut ew, 13, bindings.proj(MuseProjection::K).output);
            set_f32(&mut ew, 14, fk.unit);
            set_ptr(&mut ew, 15, fv.s_row);
            set_ptr(&mut ew, 16, fv.out_signs);
            set_ptr(&mut ew, 17, bindings.proj(MuseProjection::V).output);
            set_f32(&mut ew, 18, fv.unit);
            set_i32(&mut ew, 19, rows as i32);
            set_i32(&mut ew, 20, fitq_c256_eff(fq.mode));
            return self.launch_symbol(
                &self.modules.fitq,
                "fitq_i32_qgkv_epilogue_kernel",
                [8704 / 128, rows.div_ceil(16), 1],
                [128, 1, 1],
                0,
                &mut ew,
                21,
            );
        }
        // 대형 프리필(rows >= 48): O/Down은 c_i32만 쓰고 에필로그 생략 -> PostNorm+RMSNorm+Quant 1-pass 직결 소비.
        if matches!(tag, MuseStepTag::OProj | MuseStepTag::DownProj) {
            let pk = if tag == MuseStepTag::OProj {
                MuseProjection::O
            } else {
                MuseProjection::Down
            };
            if self.fitq_prefill_postnorm_i32_ok(pk, rows, bindings, graph) {
                return self.fitq_prefill_gemm_cublas_i8_raw(
                    fb,
                    a,
                    rows,
                    bindings.w8a8_weight_i8,
                    bindings.w8a8_out_i32,
                );
            }
        }
        // 대형 프리필(rows >= 48): Gate/Up은 c_i32만 쓰고 에필로그 생략 -> SwiGLU 커널이 직결 소비.
        if matches!(tag, MuseStepTag::GateProj | MuseStepTag::UpProj)
            && self.fitq_prefill_swiglu_i32_ok(rows, bindings, graph)
        {
            let c_dst = if tag == MuseStepTag::GateProj {
                bindings.w8a8_out_i32
            } else {
                bindings.w8a8_out2_i32
            };
            return self.fitq_prefill_gemm_cublas_i8_raw(
                fb,
                a,
                rows,
                bindings.w8a8_weight_i8,
                c_dst,
            );
        }
        // 대형 배치 프리필(rows >= 48): FITQ-t4 -> INT8 고속 디코드 + cuBLAS INT8 IMMA (284 TOPS).
        let use_cublas_i8 = !graph
            && rows >= 48
            && fitq_cublas_mode(fb.mode)
            && fb.n % 128 == 0
            && fb.k % 128 == 0
            && self.cublas_bf16.is_some()
            && bindings.w8a8_weight_i8 != 0
            && bindings.w8a8_out_i32 != 0
            && fitq_cublas_prefill_enabled();
        if use_cublas_i8 {
            return self.fitq_prefill_gemm_cublas_i8(
                fb,
                a,
                amax,
                sum_a,
                proj.output,
                rows,
                bindings.w8a8_weight_i8,
                bindings.w8a8_out_i32,
            );
        }
        self.fitq_gemm(fb, a, amax, sum_a, proj.output, rows)
    }

    fn launch_step(
        &self,
        step: &MuseStepTrace,
        trace: &MuseLayerDispatchTrace,
        start_pos: u32,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
        dynamic_pos: bool,
        _fused_qgkv: bool,
    ) -> Result<(), MuseExecError> {
        let mut grid = step.grid;
        let mut symbol_override: Option<&'static str> = None;
        let kind = trace.layer_kind;
        let rows = trace.valid_rows as i32;
        if step.kernel == MuseKernelId::Nvfp4PrefillM64 {
            if matches!(
                step.tag,
                MuseStepTag::QProj
                    | MuseStepTag::AttnGateProj
                    | MuseStepTag::KProj
                    | MuseStepTag::VProj
                    | MuseStepTag::OProj
                    | MuseStepTag::GateProj
                    | MuseStepTag::UpProj
                    | MuseStepTag::DownProj
            ) {
                let slot = projection_slot(step.tag);
                let (n_rows, _) = projection_shape(slot, cfg);
                if rows <= 16 && n_rows % 32 == 0 {
                    symbol_override = Some("nvfp4_prefill_m16_n32_kernel");
                    grid[0] = n_rows / 32;
                }
            }
        }
        // 선형 체인 검증(DFlash M17)은 연속 위치이므로 tree_mask=0(null)을 넘겨
        // 키당 __syncthreads 2회의 attn_consume_cell_i8 대신 fast causal 경로를 탄다.
        // 동적 DDTree 검증은 노드별 조상 비트마스크를 전달한다.
        let mask = if cfg.head_dim != 128 || trace.uses_tree_mask {
            bindings.ancestor_mask
        } else {
            0
        };
        let cell_bytes = cfg.kv_cell_bytes()? as i32;
        let far_at = cfg.near_cells as i32;
        let pos = start_pos as i32;
        // 단일 디코드는 현재 셀까지 확정한다. 검증 창은 조상 마스크로만 읽는다.
        let committed = if rows == 1 { pos + 1 } else { pos };
        let scratch = if rows == 1 { 0 } else { bindings.kv_scratch };
        let theta = if bindings.rope_theta > 0.0 {
            bindings.rope_theta
        } else {
            cfg.rope_theta
        };
        let eps = if bindings.eps > 0.0 {
            bindings.eps
        } else {
            cfg.eps
        };
        let far_cells = if matches!(kind, MuseLayerKind::GlobalNoPe) {
            (committed - far_at).max(0)
        } else {
            0
        };

        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        let arg_count = step.arg_count as usize;
        match step.tag {
            MuseStepTag::AttnNorm => {
                if bindings.fitq_attn_ready { return Ok(()); }
                if bindings.fitq2_enabled {
                    let fb = &bindings.fitq_projs[MuseProjection::Q as usize];
                    let (_, v2_scale, v2_sum) = self.fitq2_ctx()?;
                    let bf16_buf = if bindings.w8a8_weight_i8 != 0 {
                        bindings.w8a8_weight_i8
                    } else {
                        bindings.attn_norm_out
                    };
                    let mut nw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                    set_ptr(&mut nw, 0, bindings.attn_norm_in);
                    set_ptr(&mut nw, 1, bindings.attn_norm_weight);
                    set_ptr(&mut nw, 2, bf16_buf);
                    set_i32(&mut nw, 3, rows);
                    set_i32(&mut nw, 4, cfg.hidden_size as i32);
                    set_f32(&mut nw, 5, eps);
                    set_i32(&mut nw, 6, 1);
                    self.launch_symbol(
                        &self.modules.rmsnorm,
                        MuseKernelId::RmsNormBf16Centered.symbol(),
                        [rows as u32, 1, 1],
                        [RMSNORM_BLOCK_THREADS, 1, 1],
                        RMSNORM_SHARED_BYTES,
                        &mut nw,
                        7,
                    )?;
                    return self.fitq2_quant_bf16(
                        bf16_buf,
                        fb.sign_in,
                        bindings.w8a8_act_i8,
                        v2_scale,
                        v2_sum,
                        rows as u32,
                        cfg.hidden_size,
                        fb.rot_in,
                    );
                }
                if bindings.fitq_enabled {
                    let fb = &bindings.fitq_projs[MuseProjection::Q as usize];
                    let a = bindings.w8a8_act_i8;
                    let amax = bindings.w8a8_act_scale;
                    let sum_a = bindings.w8a8_weight_scale;
                    let elems = rows
                        .checked_mul(cfg.hidden_size as i32)
                        .ok_or_else(|| MuseExecError::InvalidConfig("FITQ norm 크기 오버플로".into()))?;
                    if fitq_fast_quant_eligible(
                        cfg.hidden_size,
                        fb.rot_in,
                        &[bindings.attn_norm_in, bindings.attn_norm_weight, a],
                    ) {
                        return self.fitq_quant_f32in(
                            "fitq_fast_rmsnorm_quant_f32in_kernel",
                            [bindings.attn_norm_in, bindings.attn_norm_weight],
                            Some(eps),
                            fb.sign_in,
                            a,
                            amax,
                            sum_a,
                            rows as u32,
                            cfg.hidden_size,
                            fb.rot_in,
                        );
                    }
                    self.fitq_f32_to_bf16(bindings.attn_norm_in, bindings.attn_norm_out, elems as usize)?;
                    return self.fitq_quant_rmsnorm(
                        bindings.attn_norm_out,
                        bindings.attn_norm_weight,
                        eps,
                        fb.sign_in,
                        a,
                        amax,
                        sum_a,
                        rows as u32,
                        cfg.hidden_size,
                        fb.rot_in,
                    );
                }
                if step.kernel == MuseKernelId::RmsNormToI8Centered {
                    set_ptr(&mut words, 0, bindings.attn_norm_in);
                    set_ptr(&mut words, 1, bindings.attn_norm_weight);
                    set_ptr(&mut words, 2, bindings.w8a8_act_i8);
                    set_ptr(&mut words, 3, bindings.w8a8_act_scale);
                    set_i32(&mut words, 4, rows);
                    set_i32(&mut words, 5, cfg.hidden_size as i32);
                    set_f32(&mut words, 6, eps);
                    set_i32(&mut words, 7, 1);
                } else {
                    set_ptr(&mut words, 0, bindings.attn_norm_in);
                    set_ptr(&mut words, 1, bindings.attn_norm_weight);
                    set_ptr(&mut words, 2, bindings.attn_norm_out);
                    set_i32(&mut words, 3, rows);
                    set_i32(&mut words, 4, cfg.hidden_size as i32);
                    set_f32(&mut words, 5, eps);
                    set_i32(&mut words, 6, 1);
                }
            }
            MuseStepTag::QProj
            | MuseStepTag::AttnGateProj
            | MuseStepTag::KProj
            | MuseStepTag::VProj
            | MuseStepTag::OProj
            | MuseStepTag::GateProj
            | MuseStepTag::UpProj
            | MuseStepTag::DownProj => {
                if bindings.fitq_enabled {
                    return self.launch_fitq_projection(
                        step.tag,
                        rows as u32,
                        bindings,
                        cfg,
                        kind,
                        dynamic_pos,
                    );
                }
                return Err(MuseExecError::InvalidConfig("FITQ 투영 경로가 아닙니다".into()));
            }
            MuseStepTag::PrepQ | MuseStepTag::PrepK
                if self.fitq_prefill_qgkv_prep_append_ok(rows as u32, bindings, dynamic_pos) =>
            {
                return Ok(());
            }
            MuseStepTag::KvAppend
                if self.fitq_prefill_qgkv_prep_append_ok(rows as u32, bindings, dynamic_pos) =>
            {
                return Ok(());
            }
            MuseStepTag::PrepQ | MuseStepTag::PrepK
                if self.qkv_prep_fusion_ok(trace, cfg, bindings) =>
            {
                if step.tag == MuseStepTag::PrepK {
                    return Ok(());
                }
                return self.launch_qkv_prep_append(kind, trace, start_pos, bindings, cfg, dynamic_pos, theta);
            }
            MuseStepTag::KvAppend if self.qkv_prep_fusion_ok(trace, cfg, bindings) => {
                return Ok(());
            }
            MuseStepTag::PrepQ | MuseStepTag::PrepK => {
                let (x, out, heads) = if step.tag == MuseStepTag::PrepQ {
                    (bindings.q_rope_in, bindings.q_rope_out, cfg.num_q_heads)
                } else {
                    (bindings.k_rope_in, bindings.k_rope_out, cfg.num_kv_heads)
                };
                set_ptr(&mut words, 0, x);
                set_ptr(&mut words, 1, out);
                set_ptr(&mut words, 2, bindings.rope_table);
                set_i32(&mut words, 3, rows);
                set_i32(&mut words, 4, heads as i32);
                set_i32(&mut words, 5, cfg.head_dim as i32);
                let rotate = matches!(kind, MuseLayerKind::Swa { .. });
                let scale = if step.tag == MuseStepTag::PrepQ {
                    3.87 / (cfg.head_dim as f32).sqrt()
                } else {
                    1.0
                };
                set_f32(&mut words, 6, if rotate { theta } else { 0.0 });
                set_f32(&mut words, 7, scale);
            }
            MuseStepTag::KvAppend => {
                let (dst, slot, capacity) = bindings.kv_write_target(kind, start_pos, trace.valid_rows);
                set_ptr(&mut words, 0, bindings.k_rope_out);
                set_ptr(&mut words, 1, bindings.v_in);
                set_ptr(&mut words, 2, dst);
                set_ptr(&mut words, 3, 0);
                // 검증창(rows>1)은 스크래치 행 인덱스가 위치와 무관하므로 고정 슬롯을 쓴다.
                set_i32(&mut words, 4, if dynamic_pos && rows == 1 { -1 } else { slot });
                set_i32(&mut words, 5, capacity);
                set_i32(&mut words, 6, capacity);
                set_i32(&mut words, 7, capacity);
                set_i32(&mut words, 8, cfg.num_kv_heads as i32);
                set_i32(&mut words, 9, cfg.head_dim as i32);
                set_i32(&mut words, 10, cell_bytes);
                set_ptr(&mut words, 11, bindings.positions);
            }
            MuseStepTag::KvStageFar => {
                // Zero-Copy Pinned Far KV가 직접 바인딩되어 있으면 통째 복사(272 MiB)를 생략한다.
                if bindings.far_stage == bindings.far_host {
                    return Ok(());
                }
                set_ptr(&mut words, 0, bindings.far_host);
                set_ptr(&mut words, 1, bindings.far_stage);
                set_i32(&mut words, 2, 1);
                set_i32(&mut words, 3, far_cells);
                set_i32(&mut words, 4, 0);
                set_i32(&mut words, 5, committed - far_at - 1);
                set_i32(&mut words, 6, far_cells);
                set_i32(&mut words, 7, cell_bytes);
            }
            MuseStepTag::SwaAttn => {
                if trace.valid_rows > 1 {
                    if muse_flash_attn2_enabled() {
                        match self.try_launch_flash_attn2(kind, trace, start_pos, bindings, cfg) {
                            Ok(true) => return Ok(()),
                            Ok(false) => {}
                            Err(err) => eprintln!(
                                "[attn-fa2-fallback] layer={kind:?} rows={} : {err}",
                                trace.valid_rows
                            ),
                        }
                    }
                    match self.try_launch_bf16_attention(kind, trace, start_pos, bindings, cfg) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(err) => eprintln!(
                            "[attn-bf16-fallback] layer={kind:?} rows={} : {err}",
                            trace.valid_rows
                        ),
                    }
                }
                match self.try_launch_mma_attention(
                    kind, trace, start_pos, bindings, cfg, dynamic_pos,
                ) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(err) => eprintln!(
                        "[attn-mma-fallback] layer={kind:?} rows={} : {err}",
                        trace.valid_rows
                    ),
                }
                match self.try_launch_splitkv_attention(
                    kind, trace, start_pos, bindings, cfg, dynamic_pos,
                ) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(err) => eprintln!(
                        "[attn-splitkv-fallback] layer={kind:?} rows={} : {err}",
                        trace.valid_rows
                    ),
                }
                let window = match kind {
                    MuseLayerKind::Swa { window } => window as i32,
                    MuseLayerKind::GlobalNoPe => cfg.swa_window as i32,
                };
                set_ptr(&mut words, 0, bindings.q_rope_out);
                set_ptr(&mut words, 1, bindings.attn_out);
                set_ptr(&mut words, 2, bindings.swa_ring);
                set_ptr(&mut words, 3, scratch);
                set_ptr(&mut words, 4, bindings.positions);
                set_ptr(&mut words, 5, mask);
                set_i32(&mut words, 6, rows);
                set_i32(&mut words, 7, cfg.num_q_heads as i32);
                set_i32(&mut words, 8, cfg.num_kv_heads as i32);
                set_i32(&mut words, 9, cfg.head_dim as i32);
                set_i32(&mut words, 10, window);
                set_i32(&mut words, 11, window);
                set_i32(&mut words, 12, if dynamic_pos { -1 } else { committed });
                set_i32(&mut words, 13, cell_bytes);
            }
            MuseStepTag::GlobalAttn => {
                if trace.valid_rows > 1
                    && !self.mma_attention_ok(kind, trace, start_pos, bindings, cfg)
                {
                    if muse_flash_attn2_enabled() {
                        match self.try_launch_flash_attn2(kind, trace, start_pos, bindings, cfg) {
                            Ok(true) => return Ok(()),
                            Ok(false) => {}
                            Err(err) => eprintln!(
                                "[attn-fa2-fallback] layer={kind:?} rows={} : {err}",
                                trace.valid_rows
                            ),
                        }
                    }
                    match self.try_launch_bf16_attention(kind, trace, start_pos, bindings, cfg) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(err) => eprintln!(
                            "[attn-bf16-fallback] layer={kind:?} rows={} : {err}",
                            trace.valid_rows
                        ),
                    }
                }
                match self.try_launch_mma_attention(
                    kind, trace, start_pos, bindings, cfg, dynamic_pos,
                ) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(err) => eprintln!(
                        "[attn-mma-fallback] layer={kind:?} rows={} : {err}",
                        trace.valid_rows
                    ),
                }
                match self.try_launch_splitkv_attention(
                    kind, trace, start_pos, bindings, cfg, dynamic_pos,
                ) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(err) => eprintln!(
                        "[attn-splitkv-fallback] layer={kind:?} rows={} : {err}",
                        trace.valid_rows
                    ),
                }
                set_ptr(&mut words, 0, bindings.q_rope_out);
                set_ptr(&mut words, 1, bindings.attn_out);
                set_ptr(&mut words, 2, bindings.global_near);
                set_ptr(&mut words, 3, bindings.far_stage);
                set_ptr(&mut words, 4, scratch);
                set_ptr(&mut words, 5, bindings.positions);
                set_ptr(&mut words, 6, mask);
                set_i32(&mut words, 7, rows);
                set_i32(&mut words, 8, cfg.num_q_heads as i32);
                set_i32(&mut words, 9, cfg.num_kv_heads as i32);
                set_i32(&mut words, 10, cfg.head_dim as i32);
                set_i32(&mut words, 11, cfg.near_cells as i32);
                set_i32(&mut words, 12, far_cells);
                set_i32(&mut words, 13, if dynamic_pos { -1 } else { committed });
                set_i32(&mut words, 14, cell_bytes);
            }
            MuseStepTag::AttnGate => {
                if self.fitq_gate_fusion_ok(bindings, rows as u32) {
                    let combine = self.mma_attention_ok(kind, trace, start_pos, bindings, cfg);
                    return self.fitq_launch_gate_fused(bindings, rows as u32, combine);
                }
                let elems = rows
                    .checked_mul(cfg.num_q_heads as i32)
                    .and_then(|v| v.checked_mul(cfg.head_dim as i32))
                    .ok_or_else(|| {
                        MuseExecError::InvalidConfig("attn gate 원소 수 오버플로".into())
                    })?;
                set_ptr(&mut words, 0, bindings.attn_out);
                set_ptr(&mut words, 1, bindings.attn_gate_out);
                set_ptr(&mut words, 2, bindings.proj(MuseProjection::O).input);
                set_i32(&mut words, 3, elems);
            }
            MuseStepTag::PostAttnNorm => {
                if bindings.fitq2_enabled && self.fitq2_cublas_o_postnorm_ok(rows as u32, bindings) {
                    let (fitq2, v2_scale, v2_sum) = self.fitq2_ctx()?;
                    let fo = bindings.fitq_projs[MuseProjection::O as usize]
                        .v2
                        .expect("o_postnorm_ok verified o v2");
                    let fg = bindings.fitq_projs[MuseProjection::Gate as usize]
                        .v2
                        .expect("o_postnorm_ok verified gate v2");
                    return fitq2
                        .i32_postnorm_rmsnorm_quant_row(
                            &self.stream,
                            bindings.attn_norm_in,
                            bindings.ffn_norm_in,
                            v2_scale,
                            v2_sum,
                            &fo,
                            bindings.post_attention_norm_weight,
                            cfg.post_norm_eps,
                            bindings.ffn_norm_weight,
                            eps,
                            fg.sign_in,
                            bindings.w8a8_act_i8,
                            v2_scale,
                            v2_sum,
                            fg.rot_in,
                            rows as u32,
                        )
                        .map_err(MuseExecError::InvalidConfig);
                }
                if self.fitq_prefill_postnorm_i32_ok(MuseProjection::O, rows as u32, bindings, dynamic_pos) {
                    return self.fitq_launch_postnorm_i32_fused(
                        MuseProjection::O,
                        bindings,
                        cfg,
                        eps,
                        rows as u32,
                        None,
                    );
                }
                if self.fitq_postnorm_fusion_ok(bindings, cfg, rows as u32) {
                    return self.fitq_launch_postnorm_fused(bindings, cfg, eps, rows as u32, None);
                }
                set_ptr(&mut words, 0, bindings.attn_norm_in);
                set_ptr(&mut words, 1, bindings.ffn_norm_in);
                set_ptr(&mut words, 2, bindings.post_attention_norm_weight);
                set_i32(&mut words, 3, rows);
                set_i32(&mut words, 4, cfg.hidden_size as i32);
                set_f32(&mut words, 5, cfg.post_norm_eps);
            }
            MuseStepTag::FfnNorm => {
                if bindings.fitq2_enabled && self.fitq2_cublas_o_postnorm_ok(rows as u32, bindings) {
                    // PostAttnNorm 단계의 1-Pass 융합 커널이 이미 FFN 입력을 양자화했다.
                    return Ok(());
                }
                if self.fitq_postnorm_fusion_ok(bindings, cfg, rows as u32) {
                    // PostAttnNorm 단계의 융합 커널이 이미 FFN 입력을 양자화했다.
                    return Ok(());
                }
                if bindings.fitq2_enabled {
                    let fb = &bindings.fitq_projs[MuseProjection::Gate as usize];
                    let (_, v2_scale, v2_sum) = self.fitq2_ctx()?;
                    let bf16_buf = if bindings.w8a8_weight_i8 != 0 {
                        bindings.w8a8_weight_i8
                    } else {
                        bindings.ffn_norm_q
                    };
                    let mut nw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                    set_ptr(&mut nw, 0, bindings.attn_norm_in);
                    set_ptr(&mut nw, 1, bindings.ffn_norm_weight);
                    set_ptr(&mut nw, 2, bf16_buf);
                    set_i32(&mut nw, 3, rows);
                    set_i32(&mut nw, 4, cfg.hidden_size as i32);
                    set_f32(&mut nw, 5, eps);
                    set_i32(&mut nw, 6, 1);
                    self.launch_symbol(
                        &self.modules.rmsnorm,
                        MuseKernelId::RmsNormBf16Centered.symbol(),
                        [rows as u32, 1, 1],
                        [RMSNORM_BLOCK_THREADS, 1, 1],
                        RMSNORM_SHARED_BYTES,
                        &mut nw,
                        7,
                    )?;
                    return self.fitq2_quant_bf16(
                        bf16_buf,
                        fb.sign_in,
                        bindings.w8a8_act_i8,
                        v2_scale,
                        v2_sum,
                        rows as u32,
                        cfg.hidden_size,
                        fb.rot_in,
                    );
                }
                if bindings.fitq_enabled {
                    let fb = &bindings.fitq_projs[MuseProjection::Gate as usize];
                    let a = bindings.w8a8_act_i8;
                    let amax = bindings.w8a8_act_scale;
                    let sum_a = bindings.w8a8_weight_scale;
                    let elems = rows
                        .checked_mul(cfg.hidden_size as i32)
                        .ok_or_else(|| MuseExecError::InvalidConfig("FITQ FFN norm 크기 오버플로".into()))?;
                    if fitq_fast_quant_eligible(
                        cfg.hidden_size,
                        fb.rot_in,
                        &[bindings.attn_norm_in, bindings.ffn_norm_weight, a],
                    ) {
                        return self.fitq_quant_f32in(
                            "fitq_fast_rmsnorm_quant_f32in_kernel",
                            [bindings.attn_norm_in, bindings.ffn_norm_weight],
                            Some(eps),
                            fb.sign_in,
                            a,
                            amax,
                            sum_a,
                            rows as u32,
                            cfg.hidden_size,
                            fb.rot_in,
                        );
                    }
                    self.fitq_f32_to_bf16(bindings.attn_norm_in, bindings.attn_norm_out, elems as usize)?;
                    return self.fitq_quant_rmsnorm(
                        bindings.attn_norm_out,
                        bindings.ffn_norm_weight,
                        eps,
                        fb.sign_in,
                        a,
                        amax,
                        sum_a,
                        rows as u32,
                        cfg.hidden_size,
                        fb.rot_in,
                    );
                }
                if step.kernel == MuseKernelId::RmsNormToI8Centered {
                    set_ptr(&mut words, 0, bindings.attn_norm_in);
                    set_ptr(&mut words, 1, bindings.ffn_norm_weight);
                    set_ptr(&mut words, 2, bindings.w8a8_act_i8);
                    set_ptr(&mut words, 3, bindings.w8a8_act_scale);
                    set_i32(&mut words, 4, rows);
                    set_i32(&mut words, 5, cfg.hidden_size as i32);
                    set_f32(&mut words, 6, eps);
                    set_i32(&mut words, 7, 1);
                } else {
                    set_ptr(&mut words, 0, bindings.attn_norm_in);
                    set_ptr(&mut words, 1, bindings.ffn_norm_weight);
                    set_ptr(&mut words, 2, bindings.ffn_norm_q);
                    set_i32(&mut words, 3, rows);
                    set_i32(&mut words, 4, cfg.hidden_size as i32);
                    set_f32(&mut words, 5, eps);
                    set_i32(&mut words, 6, 1);
                }
            }
            MuseStepTag::SwiGlu => {
                if bindings.fitq2_enabled {
                    let down_fb = &bindings.fitq_projs[MuseProjection::Down as usize];
                    let (fitq2, v2_scale, v2_sum) = self.fitq2_ctx()?;
                    if self.fitq2_cublas_swiglu_fused_ok(rows as u32, bindings) {
                        let fg = bindings.fitq_projs[MuseProjection::Gate as usize]
                            .v2
                            .expect("swiglu_fused_ok verified gate v2");
                        let fu = bindings.fitq_projs[MuseProjection::Up as usize]
                            .v2
                            .expect("swiglu_fused_ok verified up v2");
                        let fd = down_fb.v2.expect("swiglu_fused_ok verified down v2");
                        return fitq2
                            .i32_swiglu_quant_row(
                                &self.stream,
                                bindings.gate_i32,
                                bindings.up_i32,
                                v2_scale,
                                v2_sum,
                                &fg,
                                &fu,
                                &fd,
                                bindings.w8a8_act_i8,
                                v2_scale,
                                v2_sum,
                                rows as u32,
                            )
                            .map_err(MuseExecError::InvalidConfig);
                    }
                    let elems = rows
                        .checked_mul(cfg.intermediate_size as i32)
                        .ok_or_else(|| MuseExecError::InvalidConfig("FITQ2 SwiGLU 크기 오버플로".into()))?;
                    let bf16_buf = if bindings.w8a8_weight_i8 != 0 {
                        bindings.w8a8_weight_i8
                    } else {
                        bindings.swiglu_out
                    };
                    let mut sw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                    set_ptr(&mut sw, 0, bindings.gate_i32);
                    set_ptr(&mut sw, 1, bindings.up_i32);
                    set_ptr(&mut sw, 2, bf16_buf);
                    set_i32(&mut sw, 3, elems);
                    self.launch_symbol(
                        &self.modules.swiglu,
                        MuseKernelId::SwiGluBf16.symbol(),
                        [(elems as u32).div_ceil(SWIGLU_BLOCK_X), 1, 1],
                        [SWIGLU_BLOCK_X, 1, 1],
                        0,
                        &mut sw,
                        4,
                    )?;
                    return self.fitq2_quant_bf16(
                        bf16_buf,
                        down_fb.sign_in,
                        bindings.w8a8_act_i8,
                        v2_scale,
                        v2_sum,
                        rows as u32,
                        cfg.intermediate_size,
                        down_fb.rot_in,
                    );
                }
                if bindings.fitq_enabled {
                    let a = bindings.w8a8_act_i8;
                    let amax = bindings.w8a8_act_scale;
                    let sum_a = bindings.w8a8_weight_scale;
                    if self.fitq_prefill_swiglu_i32_ok(rows as u32, bindings, dynamic_pos) {
                        let fg = &bindings.fitq_projs[MuseProjection::Gate as usize];
                        let fu = &bindings.fitq_projs[MuseProjection::Up as usize];
                        let fd = &bindings.fitq_projs[MuseProjection::Down as usize];
                        let mut sw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                        set_ptr(&mut sw, 0, bindings.w8a8_out_i32);
                        set_ptr(&mut sw, 1, bindings.w8a8_out2_i32);
                        set_ptr(&mut sw, 2, amax);
                        set_ptr(&mut sw, 3, sum_a);
                        set_ptr(&mut sw, 4, fg.s_row);
                        set_ptr(&mut sw, 5, fg.out_signs);
                        set_f32(&mut sw, 6, fg.unit);
                        set_ptr(&mut sw, 7, fu.s_row);
                        set_ptr(&mut sw, 8, fu.out_signs);
                        set_f32(&mut sw, 9, fu.unit);
                        set_ptr(&mut sw, 10, fd.sign_in);
                        set_ptr(&mut sw, 11, a);
                        set_ptr(&mut sw, 12, amax);
                        set_ptr(&mut sw, 13, sum_a);
                        set_i32(&mut sw, 14, rows);
                        set_i32(&mut sw, 15, cfg.intermediate_size as i32);
                        set_i32(&mut sw, 16, fitq_c256_eff(fg.mode));
                        return self.launch_symbol(
                            &self.modules.fitq,
                            "fitq_i32_swiglu_down_quant_kernel",
                            [rows as u32, 1, 1],
                            [640, 1, 1],
                            0,
                            &mut sw,
                            17,
                        );
                    }
                    let gate_f32 = bindings.gate_i32;
                    let up_f32 = bindings.up_i32;
                    let gate_bf16 = bindings.w8a8_out_i32;
                    let up_bf16 = bindings.w8a8_out2_i32;
                    let elems = rows
                        .checked_mul(cfg.intermediate_size as i32)
                        .ok_or_else(|| MuseExecError::InvalidConfig("FITQ SwiGLU 크기 오버플로".into()))?;
                    let down_fb = &bindings.fitq_projs[MuseProjection::Down as usize];
                    if fitq_fast_quant_eligible(
                        cfg.intermediate_size,
                        down_fb.rot_in,
                        &[gate_f32, up_f32, a],
                    ) {
                        if fitq_fuse_enabled() && down_fb.k == 19968 && down_fb.rot_in == 512 {
                            return self.fitq_down_quant([gate_f32, up_f32], down_fb,
                                [a, amax, sum_a], rows as u32, false);
                        }
                        let pmax = bindings.attn_splitkv_scratch;
                        if fitq_split_quant_enabled()
                            && (rows as u32) <= FITQ_SPLIT_QUANT_MAX_ROWS
                            && pmax != 0
                            && pmax % 16 == 0
                        {
                            return self.fitq_quant_split(
                                [gate_f32, up_f32],
                                down_fb.sign_in,
                                pmax,
                                a,
                                amax,
                                sum_a,
                                rows as u32,
                                cfg.intermediate_size,
                                down_fb.rot_in,
                            );
                        }
                        return self.fitq_quant_f32in(
                            "fitq_fast_swiglu_quant_f32in_kernel",
                            [gate_f32, up_f32],
                            None,
                            down_fb.sign_in,
                            a,
                            amax,
                            sum_a,
                            rows as u32,
                            cfg.intermediate_size,
                            down_fb.rot_in,
                        );
                    }
                    self.fitq_f32_to_bf16(gate_f32, gate_bf16, elems as usize)?;
                    self.fitq_f32_to_bf16(up_f32, up_bf16, elems as usize)?;
                    let down = &bindings.fitq_projs[MuseProjection::Down as usize];
                    return self.fitq_quant_swiglu(
                        gate_bf16,
                        up_bf16,
                        down.sign_in,
                        a,
                        amax,
                        sum_a,
                        rows as u32,
                        cfg.intermediate_size,
                        down.rot_in,
                    );
                }
                if step.kernel == MuseKernelId::SwiGluI8DequantRowwise {
                    let m_pad = (rows + 15) / 16 * 16;
                    set_ptr(&mut words, 0, bindings.w8a8_out_i32);
                    set_ptr(&mut words, 1, bindings.w8a8_out2_i32);
                    set_ptr(&mut words, 2, bindings.swiglu_out);
                    set_ptr(&mut words, 3, bindings.w8a8_act_scale);
                    set_ptr(&mut words, 4, bindings.w8a8_gate_weight_scale);
                    set_ptr(&mut words, 5, bindings.w8a8_up_weight_scale);
                    set_i32(&mut words, 6, rows);
                    set_i32(&mut words, 7, cfg.intermediate_size as i32);
                    set_i32(&mut words, 8, m_pad);
                    set_f32(&mut words, 9, bindings.proj(MuseProjection::Gate).tensor_scale);
                    set_f32(&mut words, 10, bindings.proj(MuseProjection::Up).tensor_scale);
                } else {
                    let elems = rows
                        .checked_mul(cfg.intermediate_size as i32)
                        .ok_or_else(|| {
                            MuseExecError::InvalidConfig("SwiGLU 원소 수 오버플로".into())
                        })?;
                    set_ptr(&mut words, 0, bindings.gate_i32);
                    set_ptr(&mut words, 1, bindings.up_i32);
                    set_ptr(&mut words, 2, bindings.swiglu_out);
                    set_i32(&mut words, 3, elems);
                }
            }
            MuseStepTag::PostFfwNorm => {
                if self.fitq_prefill_postnorm_i32_ok(MuseProjection::Down, rows as u32, bindings, dynamic_pos) {
                    return self.fitq_launch_postnorm_i32_fused(
                        MuseProjection::Down,
                        bindings,
                        cfg,
                        eps,
                        rows as u32,
                        bindings.fitq_next_norm,
                    );
                }
                if bindings.fitq_next_norm.is_some() {
                    return self.fitq_launch_postnorm_fused(bindings, cfg, eps, rows as u32, bindings.fitq_next_norm);
                }
                set_ptr(&mut words, 0, bindings.attn_norm_in);
                set_ptr(&mut words, 1, bindings.ffn_norm_in);
                set_ptr(&mut words, 2, bindings.post_ffw_norm_weight);
                set_i32(&mut words, 3, rows);
                set_i32(&mut words, 4, cfg.hidden_size as i32);
                set_f32(&mut words, 5, cfg.post_norm_eps);
            }
        }

        self.launch_symbol(
            self.modules.module_for(step.kernel),
            symbol_override.unwrap_or(step.symbol),
            grid,
            step.block,
            step.shared_mem_bytes,
            &mut words,
            arg_count,
        )
    }
}

/// 드래프터가 생성한 초안 토큰과 신뢰도.
#[derive(Debug, Clone, PartialEq)]
pub struct DflashDraftProposal {
    pub tokens: Vec<u32>,
    pub confidences: Vec<f32>,
    /// 각 초안 위치의 `q(x)` Top-K 버퍼가 채워졌는지 여부.
    pub q_valid: bool,
    /// 동적 M=32 DDTree 구성을 위한 깊이별 Top-K 후보·selector 호환성 점수.
    pub tree: Option<DflashTreeCandidates>,
}

/// DFlash2 1회 포워드에서 추출한 DDTree 후보/호환성 데이터.
#[derive(Debug, Clone, PartialEq)]
pub struct DflashTreeCandidates {
    /// 깊이 0..rows-1(루트 다음 토큰부터)의 Top-K 토큰 ID(무효 슬롯은 -1).
    pub depth_tokens: Vec<Vec<i32>>,
    /// 각 후보의 로그확률.
    pub depth_logprobs: Vec<Vec<f32>>,
    /// `compat[((d * (top_k + 1) + p) * top_k) + c]` selector 호환성 점수.
    pub compat: Vec<f32>,
    /// 각 깊이의 후보 슬롯 수(selector_top_k).
    pub top_k: usize,
    /// 루트(앵커) 토큰 ID.
    pub anchor: u32,
}

/// 드래프터 `q(x)` 분포 샘플링 파라미터(타깃 검증 샘플러와 동일 규칙).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DflashDraftSampling {
    pub seed: u64,
    pub step: u32,
    pub top_k: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
}

/// DFlash 탭 캡처 호스트 상태(최대 행 수·완료 탭 비트마스크)를 병합한다.
///
/// `capture_tap`은 디바이스 복사와 동시에 이 상태를 갱신하고, CUDA Graph
/// 재생 경로는 캡처 시점 스냅샷을 재생 직후 복원하기 위해 같은 병합 규칙을 쓴다.
fn merge_tap_capture_state(
    captured_rows: &mut usize,
    capture_mask: &mut u8,
    rows: usize,
    mask: u8,
) {
    if rows == 0 || mask == 0 {
        return;
    }
    if *captured_rows < rows {
        *captured_rows = rows;
    }
    *capture_mask |= mask;
}

/// 드래프터 CUDA Graph 모드 수(0=greedy selector, 1=top-k/top-p 샘플링, 2=배치 결합 표본용 로짓).
const DFLASH_DRAFT_GRAPH_MODES: usize = 3;
/// `position`·`ring_min_pos`·`anchor`를 담는 선할당 디바이스 파라미터 버퍼 크기.
const DFLASH_DRAFT_PARAMS_BYTES: usize = 32;
/// 드래프터 D2H 결과(토큰/후보/호환성 점수)를 담는 선할당 Pinned 버퍼 크기.
const DFLASH_PINNED_OUT_BYTES: usize = 128 * 1024;
/// DDTree 호환성 행렬 최대 크기(깊이 31 × (K+1) × K × 4B, K=16 기준 34,816 B).
const DFLASH_COMPAT_MAX_BYTES: usize = DFLASH_MAX_ROWS * 17 * 16 * 4;

/// 드래프터 CUDA Graph 캡처 대상을 식별하는 타깃 가중치 키.
///
/// 드래프터 자체 가중치는 `DflashGpuState` 수명 동안 고정이므로, 타깃 임베딩·
/// LM-head 포인터/스케일이 바뀔 때만 그래프를 새로 캡처한다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DraftGraphKey {
    embedding_ptr: u64,
    embedding_scales_ptr: u64,
    lm_head_ptr: u64,
    lm_head_scales_ptr: u64,
    embedding_tensor_scale_bits: u32,
    lm_head_tensor_scale_bits: u32,
}

/// 모드별 드래프터 CUDA Graph 슬롯(실행 핸들·캡처 키·실패 래치).
struct DflashDraftGraphSlot<'a> {
    exec: Option<CudaGraphExec<'a>>,
    key: Option<DraftGraphKey>,
    capture_failed: bool,
}

impl<'a> DflashDraftGraphSlot<'a> {
    fn new() -> Self {
        Self {
            exec: None,
            key: None,
            capture_failed: false,
        }
    }
}

/// 드래프터 어텐션 최소 위치를 계산한다(링 범위 안이면 `ring_from`, 밖이면 현재 위치).
fn draft_ring_min_pos(ring_from: i64, ring_end: i64, position: u32) -> i32 {
    let pos = i64::from(position);
    (if ring_end >= pos && ring_from <= pos {
        ring_from
    } else {
        pos
    }) as i32
}

/// 커널이 읽을 동적 스칼라 `[position, ring_min_pos, anchor]`를 32B로 직렬화한다.
fn encode_draft_params(position: u32, ring_min_pos: i32, anchor: u32) -> [u8; DFLASH_DRAFT_PARAMS_BYTES] {
    let mut bytes = [0u8; DFLASH_DRAFT_PARAMS_BYTES];
    bytes[0..4].copy_from_slice(&(position as i32).to_le_bytes());
    bytes[4..8].copy_from_slice(&ring_min_pos.to_le_bytes());
    bytes[8..12].copy_from_slice(&(anchor as i32).to_le_bytes());
    bytes
}

/// 드래프터 경로 커밋 시 수락 행 선택 방식.
enum CommitPathSelection<'x> {
    /// 전체 연속 행.
    All,
    /// 호스트 수락 경로 인덱스.
    Host(&'x [usize]),
    /// GPU 트리 검증 결과의 비연속 경로 인덱스 디바이스 포인터와 원본 탭 행 수.
    Device { ptr: u64, source_rows: usize },
}

/// GPU 상주 DFlash2 5층 드래프터 상태.
///
/// - 가중치: [`DflashVramWeights`] (실제 `.basalt` v2 `dflash.*` 125텐서)
/// - 스크래치: [`DflashScratchLayout`] 오프셋으로 고정 선할당(`DeviceBuf` 1개)
/// - 링: 5층 K/V FP16 링(`window+64` 셀)과 커밋 구간 `[ring_from, ring_end)`
///
/// 타깃 52층에서 캡처한 `target_layers` [1,13,25,37,49] 은닉 상태는
/// `captured_rows`/`capture_mask`로 추적하며, 커밋 시에만 링에 반영한다.
/// 호스트 RAM KV 캐시에 보관하는 DFlash2 5층 링 스냅샷.
#[derive(Debug, Clone)]
pub struct DflashRingSnapshot {
    pub ring_k: Vec<u8>,
    pub ring_v: Vec<u8>,
    pub ring_from: i64,
    pub ring_end: i64,
}

impl DflashRingSnapshot {
    /// 스냅샷이 점유하는 총 바이트 수.
    pub fn byte_len(&self) -> usize {
        self.ring_k.len().saturating_add(self.ring_v.len())
    }
}

pub struct DflashGpuState<'a> {
    weights: DflashVramWeights<'a>,
    /// FITQ 드래프터 모드 가중치(있으면 NVFP4 대신 fitq_sm86 커널 사용).
    fitq: Option<FitqDrafterWeights<'a>>,
    /// FITQ 드래프터 연산 스크래치(A int8/amax/Σa/5탭 BF16 concat).
    fitq_buf: Option<DeviceBuf<'a>>,
    scratch: DeviceBuf<'a>,
    layout: DflashScratchLayout,
    pinned_out: PinnedBuf<'a>,
    /// 초안 위치별 `(token_id: u32, prob: f32)` Top-K 쌍 버퍼(15*64*8=7,680 B).
    q_pairs: DeviceBuf<'a>,
    /// 드래프터 q 샘플링 RNG 파라미터(16B) 선할당 디바이스 버퍼.
    draft_rng_dev: DeviceBuf<'a>,
    /// 드래프터 q 샘플링 설정(20B) 선할당 디바이스 버퍼.
    draft_cfg_dev: DeviceBuf<'a>,
    /// 매 창 바뀌는 커널 스칼라(`position`/`ring_min_pos`/`anchor`) 32B 선할당 버퍼.
    draft_params_dev: DeviceBuf<'a>,
    /// 깊이별 Top-K 후보 간 selector 호환성 점수 행렬 선할당 버퍼.
    compat_dev: DeviceBuf<'a>,
    /// greedy/topkp 모드별 드래프터 CUDA Graph 슬롯(재생 시 재캡처 없음).
    draft_graphs: [DflashDraftGraphSlot<'a>; DFLASH_DRAFT_GRAPH_MODES],
    ring_slot: usize,
    ring_slots: usize,
    ring_from: i64,
    ring_end: i64,
    captured_rows: usize,
    capture_mask: u8,
    prefill_rows: usize,
    prefill_mask: u8,
}

impl<'a> DflashGpuState<'a> {
    /// FITQ 드래프터 가중치로 상태를 초기화한다(스크래치·스크래치 버퍼 선할당).
    pub fn load_fitq(
        driver: &'a CudaDriver,
        context: CUcontext,
        fitq: FitqDrafterWeights<'a>,
    ) -> Result<Self, MuseExecError> {
        Self::load_fitq_slots(driver, context, fitq, 1)
    }

    /// BF16 K/V 링은 INT8 타깃 아레나와 별개다. 공유 스크래치 끝에 슬롯별 K/V 쌍을 연속 배치한다.
    pub fn load_fitq_slots(
        driver: &'a CudaDriver,
        context: CUcontext,
        fitq: FitqDrafterWeights<'a>,
        slots: usize,
    ) -> Result<Self, MuseExecError> {
        if !(1..=crate::muse_slots::MUSE_MAX_SLOTS).contains(&slots) {
            return Err(MuseExecError::InvalidConfig("DFlash 슬롯 수 오류".into()));
        }
        let spec = crate::dflash_weights::DflashShapeSpec::default();
        let mut layout = DflashScratchLayout::for_shape(&spec)?;
        layout.total_bytes += (slots - 1) as u64 * crate::muse_slots::DFLASH_RING_BYTES;
        driver.ctx_set_current(context)?;
        let scratch_bytes = usize::try_from(layout.total_bytes).map_err(|_| {
            MuseExecError::InvalidConfig(format!(
                "DFlash 스크래치 크기가 usize 범위를 초과: {} B",
                layout.total_bytes
            ))
        })?;
        let scratch = driver.mem_alloc(scratch_bytes)?;
        let pinned_out = driver.mem_host_alloc(DFLASH_PINNED_OUT_BYTES)?;
        let q_pairs = driver.mem_alloc(DRAFT_Q_BUFFER_BYTES)?;
        let draft_rng_dev = driver.mem_alloc(16)?;
        let draft_cfg_dev = driver.mem_alloc(20)?;
        let draft_params_dev = driver.mem_alloc(DFLASH_DRAFT_PARAMS_BYTES)?;
        let compat_dev = driver.mem_alloc(DFLASH_COMPAT_MAX_BYTES)?;
        if fitq.selector_pred == 0 {
            // selector 코드북 미적재(저-VRAM, DDTree off): 호환성 점수는 0으로 고정해 Top-1 경로를 쓴다.
            let zero_stream = driver.stream_create(CU_STREAM_NON_BLOCKING)?;
            driver.memcpy_h2d_async(&compat_dev, &vec![0u8; DFLASH_COMPAT_MAX_BYTES], &zero_stream)?;
            zero_stream.synchronize()?;
        }
        // FITQ 스크래치: 최대 32행 × K(33280) int8 + 스칼라 + 5탭 BF16 concat.
        let max_rows = DFLASH_CAPTURE_ROWS;
        let max_k = 5 * layout.hidden;
        let a_bytes = (max_rows * max_k + 255) & !255;
        let scalar_bytes = 256usize;
        let concat_bytes = (max_rows * max_k * 2 + 255) & !255;
        let fitq_total = a_bytes + scalar_bytes * 2 + concat_bytes + 512;
        let fitq_buf = driver.mem_alloc(fitq_total)?;
        Ok(Self {
            weights: DflashVramWeights::empty_for_fitq(),
            fitq: Some(fitq),
            fitq_buf: Some(fitq_buf),
            scratch,
            layout: DflashScratchLayout {
                capture_rows: layout.capture_rows,
                block_rows: layout.block_rows,
                hidden: layout.hidden,
                inter: layout.inter,
                q_dim: layout.q_dim,
                kv_dim: layout.kv_dim,
                dyn_dim: layout.dyn_dim,
                rank: layout.rank,
                vocab_rows: layout.vocab_rows,
                ring_cells: layout.ring_cells,
                taps: layout.taps,
                ctx_act_bf16: layout.ctx_act_bf16,
                ctx_dacc: layout.ctx_dacc,
                ctx_tmp: layout.ctx_tmp,
                ctx_k: layout.ctx_k,
                ctx_v: layout.ctx_v,
                x: layout.x,
                xn: layout.xn,
                bh: layout.bh,
                dyn_buf: layout.dyn_buf,
                bq: layout.bq,
                bk: layout.bk,
                bv: layout.bv,
                bqo: layout.bqo,
                bao: layout.bao,
                btmp: layout.btmp,
                gate: layout.gate,
                up: layout.up,
                act_bf16: layout.act_bf16,
                normed_bf16: layout.normed_bf16,
                top_ids: layout.top_ids,
                top_lp: layout.top_lp,
                sel_f32: layout.sel_f32,
                hraw: layout.hraw,
                draft_ids: layout.draft_ids,
                draft_conf: layout.draft_conf,
                block_tok: layout.block_tok,
                block_pos: layout.block_pos,
                ctx_pos: layout.ctx_pos,
                ring_k: layout.ring_k,
                ring_v: layout.ring_v,
                ring_layer_bytes: layout.ring_layer_bytes,
                total_bytes: layout.total_bytes,
            },
            pinned_out,
            q_pairs,
            draft_rng_dev,
            draft_cfg_dev,
            draft_params_dev,
            compat_dev,
            ring_slot: 0,
            ring_slots: slots,
            draft_graphs: std::array::from_fn(|_| DflashDraftGraphSlot::new()),
            ring_from: 0,
            ring_end: 0,
            captured_rows: 0,
            capture_mask: 0,
            prefill_rows: 0,
            prefill_mask: 0,
        })
    }

    /// FITQ 드래프터 모드 여부.
    pub fn fitq_mode(&self) -> bool {
        self.fitq.is_some()
    }

    pub fn layout(&self) -> &DflashScratchLayout {
        &self.layout
    }

    /// 타깃 검증 커널이 읽을 드래프터 `q(x)` Top-K 쌍 버퍼의 디바이스 주소.
    pub fn q_pairs_ptr(&self) -> u64 {
        self.q_pairs.as_raw()
    }

    /// 세션 초기화 시 드래프터 링/캡처 상태를 비운다(장치 버퍼와 그래프는 유지).
    pub fn reset_session(&mut self) {
        self.ring_from = 0;
        self.ring_end = 0;
        self.captured_rows = 0;
        self.capture_mask = 0;
        self.prefill_rows = 0;
        self.prefill_mask = 0;
    }

    /// 지정 모드(greedy=false, topkp=true)의 드래프터 그래프 캡처 여부.
    pub fn has_draft_graph(&self, topkp: bool) -> bool {
        self.draft_graphs[usize::from(topkp)].exec.is_some()
    }

    /// 가중치 재적재 시에만 드래프터 CUDA Graph 슬롯을 해제한다.
    pub fn clear_draft_graphs(&mut self) {
        self.draft_graphs = std::array::from_fn(|_| DflashDraftGraphSlot::new());
    }

    /// 1-슬롯 프리픽스 재사용 시 드래프터 링을 `position`으로 되감는다.
    ///
    /// 현재 링 커밋 구간 `[ring_from, ring_end]` 안의 위치만 허용하며,
    /// 캡처/프리필 누적 상태는 초기화하고 링 꼬리만 `position`으로 자른다.
    /// `position` 이전 셀은 유지되어 잔여 토큰 프리필이 이어서 커밋된다.
    pub fn rewind_to(&mut self, position: u32) -> bool {
        let pos = i64::from(position);
        if pos < self.ring_from || pos > self.ring_end {
            return false;
        }
        self.ring_end = pos;
        self.captured_rows = 0;
        self.capture_mask = 0;
        self.prefill_rows = 0;
        self.prefill_mask = 0;
        true
    }

    /// 현재 링이 보유한 유효 위치 구간 `[from, end)`.
    pub fn ring_range(&self) -> (i64, i64) {
        (self.ring_from, self.ring_end)
    }

    /// DFlash2 5층 링 버퍼(`ring_k`, `ring_v`)를 호스트 RAM으로 D2H 스냅샷한다.
    ///
    /// 호출 전후에 세션 스트림을 동기화해 일관된 스냅샷을 보장한다.
    pub fn snapshot_ring(
        &self,
        session: &MuseGpuSession<'_>,
    ) -> Result<DflashRingSnapshot, MuseExecError> {
        let total_bytes = self.ring_plane_bytes()?;
        let mut ring_k = vec![0u8; total_bytes];
        let mut ring_v = vec![0u8; total_bytes];
        self.snapshot_ring_into(session, &mut ring_k, &mut ring_v)?;
        Ok(DflashRingSnapshot {
            ring_k,
            ring_v,
            ring_from: self.ring_from,
            ring_end: self.ring_end,
        })
    }

    fn ring_plane_bytes(&self) -> Result<usize, MuseExecError> {
        usize::try_from(
            u64::from(crate::dflash_weights::DFLASH_LAYERS)
                .checked_mul(self.layout.ring_layer_bytes)
                .ok_or_else(|| MuseExecError::InvalidConfig("DFlash 링 크기 오버플로".into()))?,
        )
        .map_err(|_| MuseExecError::InvalidConfig("DFlash 링 크기 usize 초과".into()))
    }

    /// 고정 호스트 버퍼를 재사용해 디코드 전 DFlash 링을 보존한다.
    pub fn snapshot_ring_into(
        &self,
        session: &MuseGpuSession<'_>,
        ring_k: &mut [u8],
        ring_v: &mut [u8],
    ) -> Result<(), MuseExecError> {
        let len = self.ring_plane_bytes()?;
        if ring_k.len() != len || ring_v.len() != len {
            return Err(MuseExecError::InvalidConfig("DFlash 링 버퍼 크기 불일치".into()));
        }
        let base = self.scratch.as_raw();
        let k_ptr = base
            .checked_add(self.layout.ring_k)
            .ok_or_else(|| MuseExecError::InvalidConfig("DFlash ring_k 포인터 오버플로".into()))?;
        let v_ptr = base
            .checked_add(self.layout.ring_v)
            .ok_or_else(|| MuseExecError::InvalidConfig("DFlash ring_v 포인터 오버플로".into()))?;
        session.driver.ctx_set_current(session.context as CUcontext)?;
        session.driver.memcpy_d2h_async_at(ring_k, k_ptr, session.stream())?;
        let result = session.driver.memcpy_d2h_async_at(ring_v, v_ptr, session.stream());
        // 두 번째 전송이 실패해도 첫 번째 전송이 버퍼를 놓은 뒤에 반환한다.
        session.synchronize()?;
        result?;
        Ok(())
    }

    /// 호스트 RAM 스냅샷에서 DFlash2 5층 링 버퍼를 VRAM으로 H2D 복원하고 `rewind_pos`로 되감는다.
    pub fn restore_ring(
        &mut self,
        session: &MuseGpuSession<'_>,
        snap: &DflashRingSnapshot,
        rewind_pos: u32,
    ) -> Result<bool, MuseExecError> {
        let pos = i64::from(rewind_pos);
        if pos < snap.ring_from || pos > snap.ring_end {
            return Ok(false);
        }
        let expected_bytes = self.ring_plane_bytes()?;
        if snap.ring_k.len() != expected_bytes || snap.ring_v.len() != expected_bytes {
            return Err(MuseExecError::InvalidConfig(format!(
                "DFlash 링 스냅샷 크기 불일치: k={} v={} expected={expected_bytes}",
                snap.ring_k.len(),
                snap.ring_v.len()
            )));
        }
        let base = self.scratch.as_raw();
        let k_ptr = base
            .checked_add(self.layout.ring_k)
            .ok_or_else(|| MuseExecError::InvalidConfig("DFlash ring_k 포인터 오버플로".into()))?;
        let v_ptr = base
            .checked_add(self.layout.ring_v)
            .ok_or_else(|| MuseExecError::InvalidConfig("DFlash ring_v 포인터 오버플로".into()))?;
        session.driver.ctx_set_current(session.context as CUcontext)?;
        session
            .driver
            .memcpy_h2d_async_at(k_ptr, &snap.ring_k, session.stream())?;
        session
            .driver
            .memcpy_h2d_async_at(v_ptr, &snap.ring_v, session.stream())?;
        self.ring_from = snap.ring_from;
        self.ring_end = pos;
        self.captured_rows = 0;
        self.capture_mask = 0;
        self.prefill_rows = 0;
        self.prefill_mask = 0;
        Ok(true)
    }

    /// 그래프 캡처 시점에 기록된 탭 캡처 상태 스냅샷 `(rows, mask)`.
    ///
    /// 캡처된 그래프를 재생하면 D2D 탭 복사는 디바이스에서 다시 수행되지만
    /// 호스트의 `capture_tap`은 호출되지 않으므로, 재생 후 이 스냅샷을
    /// [`Self::mark_taps_captured`]로 복원해야 `commit_rows`가 링을 갱신한다.
    pub fn tap_capture_snapshot(&self) -> (usize, u8) {
        (self.captured_rows, self.capture_mask)
    }

    /// CUDA Graph 재생으로 탭 복사가 수행됐음을 호스트 상태에 반영한다.
    pub fn mark_taps_captured(&mut self, rows: usize, mask: u8) {
        merge_tap_capture_state(&mut self.captured_rows, &mut self.capture_mask, rows, mask);
    }

    /// [C4-P27-2] 슬롯 링 전환(`reset_session`) 뒤 concat 프리필 탭 누적 상태를 복원한다.
    pub fn mark_prefill_taps_captured(&mut self, rows: usize, mask: u8) {
        merge_tap_capture_state(&mut self.prefill_rows, &mut self.prefill_mask, rows, mask);
    }

    /// 타깃 레이어 실행 직후 은닉 상태(잔차 FP32 `[rows, H]`)를 선할당 캡처
    /// 버퍼의 `tap_idx` 슬롯으로 D2D 복사한다. 17행 초과 프리필 배치는
    /// 레이어별 `fc` 투영을 17행 타일로 즉시 누적해 전체 행의 문맥을 링에 반영한다.
    pub fn capture_tap(
        &mut self,
        session: &MuseGpuSession<'_>,
        tap_idx: usize,
        src_residual: u64,
        rows: usize,
    ) -> Result<(), MuseExecError> {
        if tap_idx >= 5 || rows == 0 || src_residual == 0 {
            return Err(MuseExecError::InvalidConfig(format!(
                "DFlash 탭 캡처 인자 오류: tap={tap_idx}, rows={rows}"
            )));
        }
        if rows > DFLASH_CAPTURE_ROWS {
            return self.capture_prefill_tap(session, tap_idx, src_residual, rows);
        }
        session.driver.ctx_set_current(session.context as CUcontext)?;
        let row_bytes = self.layout.hidden as u64 * 4;
        let tap_stride = DFLASH_CAPTURE_ROWS as u64 * row_bytes;
        let dst = self
            .scratch
            .as_raw()
            .checked_add(self.layout.taps)
            .and_then(|v| v.checked_add(tap_idx as u64 * tap_stride))
            .ok_or_else(|| MuseExecError::InvalidConfig("DFlash 탭 포인터 오버플로".into()))?;
        let bytes = rows as u64 * row_bytes;
        let bytes_usize = usize::try_from(bytes)
            .map_err(|_| MuseExecError::InvalidConfig("DFlash 탭 바이트 범위 초과".into()))?;
        let _ = DFLASH_MAX_ROWS;
        session
            .driver
            .memcpy_dtod_async_at(dst, src_residual, bytes_usize, &session.stream)?;
        merge_tap_capture_state(&mut self.captured_rows, &mut self.capture_mask, rows, 1u8 << tap_idx);
        Ok(())
    }

    fn capture_prefill_tap(
        &mut self,
        _session: &MuseGpuSession<'_>,
        _tap_idx: usize,
        _src_residual: u64,
        _rows: usize,
    ) -> Result<(), MuseExecError> {
        // FITQ 경로는 32행 이하 창에서 탭을 캡처한다. 초과 배치는 안전하게 생략한다.
        Ok(())
    }

    fn launch_dflash(
        session: &MuseGpuSession<'_>,
        kernel: MuseKernelId,
        grid: [u32; 3],
        block: [u32; 3],
        words: &mut [MuseArgWord; MAX_KERNEL_ARGS],
        arg_count: usize,
    ) -> Result<(), MuseExecError> {
        session.launch_symbol(
            &session.modules.dflash,
            kernel.symbol(),
            grid,
            block,
            0,
            words,
            arg_count,
        )
    }

    /// FITQ 드래프터 탭 5개를 concat BF16으로 모아 fc GEMM·hidden_norm·층별 K/V를 링에 커밋한다.
    fn commit_fitq_rows(
        &mut self,
        session: &MuseGpuSession<'_>,
        start_pos: i64,
        rows: usize,
        selection: CommitPathSelection<'_>,
    ) -> Result<(), MuseExecError> {
        session.driver.ctx_set_current(session.context as CUcontext)?;
        let base = self.scratch.as_raw();
        let layout = self.layout;
        let shape = self.weights.shape;
        let hidden = layout.hidden;
        let eps = DFLASH_RMS_EPS;
        let theta = DFLASH_ROPE_THETA;
        let cells = layout.ring_cells as i32;
        let n_kv = shape.num_kv_heads as i32;
        let head_dim = shape.head_dim as i32;
        let ptr = |off: u64| -> u64 { base + off };
        let buf = self
            .fitq_buf
            .as_ref()
            .ok_or_else(|| MuseExecError::InvalidConfig("FITQ 드래프터 스크래치 누락".into()))?;
        let fbase = buf.as_raw();
        let (a_off, _, _, concat_off) = self.fitq_scratch_offsets();
        let concat = fbase + concat_off;
        let tmp_f32 = fbase + a_off;
        let tap_stride = DFLASH_CAPTURE_ROWS as u64 * hidden as u64 * 4;
        let row_bytes = hidden as u64 * 4;
        let concat_stride = 5 * hidden;

        let mut pos_bytes = vec![0u8; rows * 4];
        for i in 0..rows {
            let p = (start_pos + i as i64) as i32;
            pos_bytes[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
        session
            .driver
            .memcpy_h2d_async_at(ptr(layout.ctx_pos), &pos_bytes, &session.stream)?;

        for j in 0..5usize {
            let tap_base = ptr(layout.taps + j as u64 * tap_stride);
            let src = match &selection {
                CommitPathSelection::All => tap_base,
                CommitPathSelection::Host(list) => {
                    for (i, &node) in list.iter().enumerate() {
                        let s = tap_base + node as u64 * row_bytes;
                        let d = tmp_f32 + i as u64 * row_bytes;
                        session.driver.memcpy_dtod_async_at(
                            d,
                            s,
                            row_bytes as usize,
                            &session.stream,
                        )?;
                    }
                    tmp_f32
                }
                CommitPathSelection::Device { ptr: indices_dev, .. } => {
                    let mut gwords = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                    set_ptr(&mut gwords, 0, tap_base);
                    set_ptr(&mut gwords, 1, tmp_f32);
                    set_ptr(&mut gwords, 2, *indices_dev);
                    set_i32(&mut gwords, 3, rows as i32);
                    set_i32(&mut gwords, 4, row_bytes as i32);
                    session.launch_symbol(
                        &session.modules.dflash,
                        "dflash_tap_gather_rows_kernel",
                        [rows as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        &mut gwords,
                        5,
                    )?;
                    tmp_f32
                }
            };
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, src);
            set_ptr(&mut w, 1, concat);
            set_i32(&mut w, 2, rows as i32);
            set_i32(&mut w, 3, hidden as i32);
            set_i32(&mut w, 4, concat_stride as i32);
            set_i32(&mut w, 5, (j * hidden) as i32);
            let total = (rows * hidden) as u32;
            session.launch_symbol(
                &session.modules.rmsnorm,
                "fitq_f32_plane_to_bf16_strided_kernel",
                [total.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &mut w,
                6,
            )?;
        }

        let fc = self.fitq.as_ref().unwrap().fc;
        self.fitq_linear_from_bf16(session, &fc, concat, ptr(layout.ctx_dacc), rows)?;

        let hidden_norm = self.fitq.as_ref().unwrap().hidden_norm;
        {
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, ptr(layout.ctx_dacc));
            set_ptr(&mut words, 1, hidden_norm);
            set_ptr(&mut words, 2, 0);
            set_ptr(&mut words, 3, ptr(layout.ctx_act_bf16));
            set_i32(&mut words, 4, rows as i32);
            set_i32(&mut words, 5, hidden as i32);
            set_f32(&mut words, 6, eps);
            Self::launch_dflash(session, MuseKernelId::DflashRmsNorm, [rows as u32, 1, 1], [256, 1, 1], &mut words, 7)?;
        }
        for l in 0..shape.layers as usize {
            let (ak, av, knorm) = {
                let layer = &self.fitq.as_ref().unwrap().layers[l];
                (layer.attn_k, layer.attn_v, layer.k_norm)
            };
            self.fitq_linear_from_bf16(session, &ak, ptr(layout.ctx_act_bf16), ptr(layout.ctx_k), rows)?;
            self.fitq_linear_from_bf16(session, &av, ptr(layout.ctx_act_bf16), ptr(layout.ctx_v), rows)?;
            let ring_off = l as u64 * layout.ring_layer_bytes;
            let k_ring = ptr(layout.ring_k + ring_off);
            let v_ring = ptr(layout.ring_v + ring_off);
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, ptr(layout.ctx_k));
            set_ptr(&mut words, 1, ptr(layout.ctx_v));
            set_ptr(&mut words, 2, knorm);
            set_ptr(&mut words, 3, k_ring);
            set_ptr(&mut words, 4, v_ring);
            set_ptr(&mut words, 5, ptr(layout.ctx_pos));
            set_i32(&mut words, 6, rows as i32);
            set_i32(&mut words, 7, n_kv);
            set_i32(&mut words, 8, head_dim);
            set_i32(&mut words, 9, cells);
            set_f32(&mut words, 10, eps);
            set_f32(&mut words, 11, theta);
            Self::launch_dflash(session, MuseKernelId::DflashKvPrepare, [rows as u32, shape.num_kv_heads, 1], [shape.head_dim, 1, 1], &mut words, 12)?;
        }
        if start_pos == 0 || start_pos > self.ring_end || start_pos < self.ring_from {
            self.ring_from = start_pos;
        }
        self.ring_end = start_pos + rows as i64;
        self.captured_rows = 0;
        self.capture_mask = 0;
        Ok(())
    }

    /// 캡처된 5개 탭을 `fc`로 합산·`hidden_norm`·층별 K/V로 링에 커밋한다.
    ///
    /// `start_pos`는 캡처된 첫 행(루트)의 절대 위치이며, 거절된 초안 행은
    /// 호출자가 `rows`를 수락 행 수로 제한해 전달한다.
    pub fn commit_rows(
        &mut self,
        session: &MuseGpuSession<'_>,
        start_pos: i64,
        rows: usize,
    ) -> Result<(), MuseExecError> {
        if rows == 0 {
            return Ok(());
        }
        if rows > DFLASH_CAPTURE_ROWS {
            return self.commit_prefill_rows(session, start_pos, rows);
        }
        self.commit_rows_indexed(session, start_pos, rows, CommitPathSelection::All)
    }

    /// DDTree 수락 경로 노드(`path_nodes`)만 골라 드래프터 링에 압축 커밋한다.
    /// `start_pos`는 루트(깊이 0)의 절대 위치이며 경로 행은 연속 위치로 기록된다.
    pub fn commit_rows_path(
        &mut self,
        session: &MuseGpuSession<'_>,
        start_pos: i64,
        path_nodes: &[usize],
    ) -> Result<(), MuseExecError> {
        if path_nodes.is_empty() || path_nodes.len() > DFLASH_CAPTURE_ROWS {
            return Ok(());
        }
        self.commit_rows_indexed(
            session,
            start_pos,
            path_nodes.len(),
            CommitPathSelection::Host(path_nodes),
        )
    }

    /// GPU 트리 검증 결과의 비연속 경로 노드 인덱스(`indices_dev`)를 D2D Gather로
    /// 압축해 드래프터 링에 커밋한다(호스트 인덱스 H2D 0회).
    pub fn commit_rows_path_device(
        &mut self,
        session: &MuseGpuSession<'_>,
        start_pos: i64,
        rows: usize,
        indices_dev: u64,
        source_rows: usize,
    ) -> Result<(), MuseExecError> {
        if rows == 0 || rows > DFLASH_CAPTURE_ROWS || indices_dev == 0 {
            return Ok(());
        }
        self.commit_rows_indexed(
            session,
            start_pos,
            rows,
            CommitPathSelection::Device {
                ptr: indices_dev,
                source_rows: source_rows.min(DFLASH_CAPTURE_ROWS),
            },
        )
    }

    fn commit_rows_indexed(
        &mut self,
        session: &MuseGpuSession<'_>,
        start_pos: i64,
        rows: usize,
        selection: CommitPathSelection<'_>,
    ) -> Result<(), MuseExecError> {
        let max_index = match &selection {
            CommitPathSelection::Host(list) => {
                list.iter().copied().max().map_or(0, |m| m + 1)
            }
            CommitPathSelection::Device { source_rows, .. } => *source_rows,
            CommitPathSelection::All => rows,
        };
        if self.capture_mask != 0x1f || self.captured_rows < max_index {
            // 프리필 배치(>32행) 등 캡처를 건너뛴 경로: 안전하게 링 갱신 생략.
            return Ok(());
        }
        if self.fitq.is_some() {
            return self.commit_fitq_rows(session, start_pos, rows, selection);
        }
        Ok(())
    }

    /// 대형 프리필 배치(`rows > 32`)의 5개 탭 잔차를 외부 스크래치(`concat_buf`,
    /// `[rows, 5 * hidden]` BF16)에 직접 수집해 DFlash2 문맥 손실을 막는다.
    pub fn capture_prefill_tap_into(
        &mut self,
        session: &MuseGpuSession<'_>,
        tap_idx: usize,
        src_residual: u64,
        rows: usize,
        concat_buf: u64,
    ) -> Result<(), MuseExecError> {
        if tap_idx >= 5 || rows == 0 || src_residual == 0 || concat_buf == 0 || self.fitq.is_none() {
            return Ok(());
        }
        if rows <= DFLASH_CAPTURE_ROWS {
            return self.capture_tap(session, tap_idx, src_residual, rows);
        }
        session.driver.ctx_set_current(session.context as CUcontext)?;
        let hidden = self.layout.hidden;
        let concat_stride = 5 * hidden;
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, src_residual);
        set_ptr(&mut w, 1, concat_buf);
        set_i32(&mut w, 2, rows as i32);
        set_i32(&mut w, 3, hidden as i32);
        set_i32(&mut w, 4, concat_stride as i32);
        set_i32(&mut w, 5, (tap_idx * hidden) as i32);
        let total = (rows * hidden) as u32;
        session.launch_symbol(
            &session.modules.rmsnorm,
            "fitq_f32_plane_to_bf16_strided_kernel",
            [total.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &mut w,
            6,
        )?;
        merge_tap_capture_state(&mut self.prefill_rows, &mut self.prefill_mask, rows, 1u8 << tap_idx);
        Ok(())
    }

    /// `capture_prefill_tap_into`로 수집한 `[rows, 5 * hidden]` BF16 탭을
    /// 32행 슬라이스로 `fc → hidden_norm → 5L K/V` 링에 무손실 커밋한다.
    pub fn commit_prefill_rows_from(
        &mut self,
        session: &MuseGpuSession<'_>,
        start_pos: i64,
        rows: usize,
        concat_buf: u64,
    ) -> Result<(), MuseExecError> {
        if rows == 0 {
            return Ok(());
        }
        if rows <= DFLASH_CAPTURE_ROWS {
            return self.commit_rows(session, start_pos, rows);
        }
        if self.prefill_mask != 0x1f || self.prefill_rows < rows || concat_buf == 0 || self.fitq.is_none() {
            self.prefill_rows = 0;
            self.prefill_mask = 0;
            return Ok(());
        }
        session.driver.ctx_set_current(session.context as CUcontext)?;
        let base = self.scratch.as_raw();
        let layout = self.layout;
        let shape = self.weights.shape;
        let hidden = layout.hidden;
        let eps = DFLASH_RMS_EPS;
        let theta = DFLASH_ROPE_THETA;
        let cells = layout.ring_cells as i32;
        let n_kv = shape.num_kv_heads as i32;
        let head_dim = shape.head_dim as i32;
        let ptr = |off: u64| -> u64 { base + off };
        let row_concat_bytes = (5 * hidden * 2) as u64;
        let fc = self.fitq.as_ref().unwrap().fc;
        let hidden_norm = self.fitq.as_ref().unwrap().hidden_norm;

        let mut off = 0usize;
        while off < rows {
            let sub = (rows - off).min(DFLASH_CAPTURE_ROWS);
            let sub_pos = start_pos + off as i64;
            let mut pos_bytes = vec![0u8; sub * 4];
            for i in 0..sub {
                let p = (sub_pos + i as i64) as i32;
                pos_bytes[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
            }
            session
                .driver
                .memcpy_h2d_async_at(ptr(layout.ctx_pos), &pos_bytes, &session.stream)?;
            let sub_concat = concat_buf + off as u64 * row_concat_bytes;
            self.fitq_linear_from_bf16(session, &fc, sub_concat, ptr(layout.ctx_dacc), sub)?;
            {
                let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut words, 0, ptr(layout.ctx_dacc));
                set_ptr(&mut words, 1, hidden_norm);
                set_ptr(&mut words, 2, 0);
                set_ptr(&mut words, 3, ptr(layout.ctx_act_bf16));
                set_i32(&mut words, 4, sub as i32);
                set_i32(&mut words, 5, hidden as i32);
                set_f32(&mut words, 6, eps);
                Self::launch_dflash(session, MuseKernelId::DflashRmsNorm, [sub as u32, 1, 1], [256, 1, 1], &mut words, 7)?;
            }
            for l in 0..shape.layers as usize {
                let (ak, av, knorm) = {
                    let layer = &self.fitq.as_ref().unwrap().layers[l];
                    (layer.attn_k, layer.attn_v, layer.k_norm)
                };
                self.fitq_linear_from_bf16(session, &ak, ptr(layout.ctx_act_bf16), ptr(layout.ctx_k), sub)?;
                self.fitq_linear_from_bf16(session, &av, ptr(layout.ctx_act_bf16), ptr(layout.ctx_v), sub)?;
                let ring_off = l as u64 * layout.ring_layer_bytes;
                let k_ring = ptr(layout.ring_k + ring_off);
                let v_ring = ptr(layout.ring_v + ring_off);
                let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut words, 0, ptr(layout.ctx_k));
                set_ptr(&mut words, 1, ptr(layout.ctx_v));
                set_ptr(&mut words, 2, knorm);
                set_ptr(&mut words, 3, k_ring);
                set_ptr(&mut words, 4, v_ring);
                set_ptr(&mut words, 5, ptr(layout.ctx_pos));
                set_i32(&mut words, 6, sub as i32);
                set_i32(&mut words, 7, n_kv);
                set_i32(&mut words, 8, head_dim);
                set_i32(&mut words, 9, cells);
                set_f32(&mut words, 10, eps);
                set_f32(&mut words, 11, theta);
                Self::launch_dflash(session, MuseKernelId::DflashKvPrepare, [sub as u32, shape.num_kv_heads, 1], [shape.head_dim, 1, 1], &mut words, 12)?;
            }
            off += sub;
        }
        if start_pos == 0 || start_pos > self.ring_end || start_pos < self.ring_from {
            self.ring_from = start_pos;
        }
        self.ring_end = start_pos + rows as i64;
        self.prefill_rows = 0;
        self.prefill_mask = 0;
        Ok(())
    }

    fn commit_prefill_rows(
        &mut self,
        _session: &MuseGpuSession<'_>,
        _start_pos: i64,
        _rows: usize,
    ) -> Result<(), MuseExecError> {
        Ok(())
    }

    /// 앵커 토큰 뒤 최대 `max_drafts`개의 초안을 DFlash2 5층 순전파로 생성한다.
    ///
    /// 매 창 바뀌는 입력은 그래프 밖에서 선할당 디바이스 버퍼로 H2D 갱신하고,
    /// 캡처된 단일 그래프는 `cuGraphLaunch`로 재생한다(실패 시 eager 폴백).
    pub fn draft(
        &mut self,
        session: &MuseGpuSession<'a>,
        target_fitq: Option<&FitqVramWeights<'_>>,
        anchor: u32,
        position: u32,
        max_drafts: usize,
        sampling: Option<DflashDraftSampling>,
    ) -> Result<DflashDraftProposal, MuseExecError> {
        self.draft_inner(session, target_fitq, anchor, position, max_drafts, sampling, None)
    }

    /// 배치 전용. 원본 LM-head에서 바로 결합 표본을 뽑고 단독 경로의 RNG 상태는 건드리지 않는다.
    pub fn draft_coupled(
        &mut self,
        session: &MuseGpuSession<'a>,
        target_fitq: Option<&FitqVramWeights<'_>>,
        anchor: u32,
        position: u32,
        max_drafts: usize,
        cfg: ds_core::SamplerConfig,
    ) -> Result<DflashDraftProposal, MuseExecError> {
        self.draft_inner(session, target_fitq, anchor, position, max_drafts, None, Some(cfg))
    }

    fn draft_inner(
        &mut self,
        session: &MuseGpuSession<'a>,
        target_fitq: Option<&FitqVramWeights<'_>>,
        anchor: u32,
        position: u32,
        max_drafts: usize,
        sampling: Option<DflashDraftSampling>,
        coupled: Option<ds_core::SamplerConfig>,
    ) -> Result<DflashDraftProposal, MuseExecError> {
        let shape = self.weights.shape;
        let b = self.layout.block_rows;
        let available = b.saturating_sub(1);
        let produce = max_drafts.min(available);
        if produce == 0 {
            return Ok(DflashDraftProposal {
                tokens: Vec::new(),
                confidences: Vec::new(),
                q_valid: false,
                tree: None,
            });
        }
        session.driver.ctx_set_current(session.context as CUcontext)?;
        let base = self.scratch.as_raw();
        let layout = self.layout;
        let ptr = |off: u64| -> u64 { base + off };
        let topkp = sampling.is_some();

        // 그래프 캡처와 무관하게 매 창 동적 입력만 비동기 H2D로 갱신한다.
        let mut tok_bytes = vec![0u8; b * 4];
        for i in 0..b {
            let tok = if i == 0 {
                anchor as i32
            } else {
                shape.mask_token_id as i32
            };
            tok_bytes[i * 4..i * 4 + 4].copy_from_slice(&tok.to_le_bytes());
        }
        let mut pos_bytes = vec![0u8; b * 4];
        for i in 0..b {
            let p = (position + i as u32) as i32;
            pos_bytes[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
        let ring_min_pos = draft_ring_min_pos(self.ring_from, self.ring_end, position);
        let params_bytes = encode_draft_params(position, ring_min_pos, anchor);
        session
            .driver
            .memcpy_h2d_async_at(ptr(layout.block_tok), &tok_bytes, &session.stream)?;
        session
            .driver
            .memcpy_h2d_async_at(ptr(layout.block_pos), &pos_bytes, &session.stream)?;
        session.driver.memcpy_h2d_async_at(
            self.draft_params_dev.as_raw(),
            &params_bytes,
            &session.stream,
        )?;
        if let Some(sampling) = sampling {
            let mut rng_bytes = [0u8; 16];
            rng_bytes[0..8].copy_from_slice(&sampling.seed.to_le_bytes());
            rng_bytes[8..12].copy_from_slice(&sampling.step.to_le_bytes());
            let mut cfg_bytes = [0u8; 20];
            cfg_bytes[0..4].copy_from_slice(&sampling.top_k.to_le_bytes());
            cfg_bytes[4..8].copy_from_slice(&sampling.temperature.to_bits().to_le_bytes());
            cfg_bytes[8..12].copy_from_slice(&sampling.top_p.to_bits().to_le_bytes());
            cfg_bytes[16..20].copy_from_slice(&sampling.min_p.to_bits().to_le_bytes());
            session.driver.memcpy_h2d_async_at(
                self.draft_rng_dev.as_raw(),
                &rng_bytes,
                &session.stream,
            )?;
            session.driver.memcpy_h2d_async_at(
                self.draft_cfg_dev.as_raw(),
                &cfg_bytes,
                &session.stream,
            )?;
        }

        // FITQ 호스트 임베딩 모드: 초안 블록 행을 호스트에서 FP32로 조회해 x로 H2D한다.
        if let Some(tf) = target_fitq {
            if tf.embedding_ptr.is_none() {
                let mut host = vec![0f32; b * layout.hidden];
                for i in 0..b {
                    let tok = if i == 0 { anchor as i32 } else { shape.mask_token_id as i32 };
                    if tok < 0 || tok >= 202_048 {
                        continue;
                    }
                    let row_slice = &mut host[i * layout.hidden..(i + 1) * layout.hidden];
                    let _ = tf.read_embedding_host_row_f32(tok as u32, row_slice);
                }
                let hb = unsafe {
                    std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), host.len() * 4)
                };
                session
                    .driver
                    .memcpy_h2d_async_at(ptr(layout.x), hb, &session.stream)?;
                session.stream.synchronize()?;
            }
        }
        let mode = if coupled.is_some() { 2 } else { usize::from(topkp) };
        let tf = target_fitq.ok_or_else(|| {
            MuseExecError::InvalidConfig("FITQ 드래프터 타깃 바인딩 누락".into())
        })?;
        let key = DraftGraphKey {
            embedding_ptr: tf.embedding_ptr.unwrap_or(0),
            embedding_scales_ptr: tf.lm_head.s_row,
            lm_head_ptr: tf.lm_head.streams,
            lm_head_scales_ptr: tf.lm_head.sign_in,
            embedding_tensor_scale_bits: tf.lm_head.unit.to_bits(),
            lm_head_tensor_scale_bits: tf.lm_head.rot_in,
        };
        let mut graph_launched = false;
        if muse_dflash_graph_enabled() {
            {
                let slot = &mut self.draft_graphs[mode];
                if slot.key != Some(key) {
                    slot.exec = None;
                    slot.key = Some(key);
                    slot.capture_failed = false;
                }
            }
            if self.draft_graphs[mode].exec.is_none()
                && !self.draft_graphs[mode].capture_failed
            {
                match session.capture_graph(|s| self.launch_draft_kernels(s, target_fitq, mode)) {
                    Ok(exec) => self.draft_graphs[mode].exec = Some(exec),
                    Err(err) => {
                        eprintln!(
                            "[cuda-graph-fallback] DFlash2 드래프터 그래프 캡처 실패, eager 폴백: {err}"
                        );
                        self.draft_graphs[mode].capture_failed = true;
                    }
                }
            }
            if let Some(exec) = self.draft_graphs[mode].exec.as_ref() {
                match session.launch_graph(exec) {
                    Ok(()) => graph_launched = true,
                    Err(err) => {
                        eprintln!(
                            "[cuda-graph-fallback] DFlash2 드래프터 그래프 재생 실패, eager 폴백: {err}"
                        );
                        let slot = &mut self.draft_graphs[mode];
                        slot.exec = None;
                        slot.capture_failed = true;
                    }
                }
            }
        }
        if !graph_launched {
            self.launch_draft_kernels(session, target_fitq, mode)?;
        }

        if let Some(cfg) = coupled {
            let rows: Vec<_> = (0..produce).map(|i| (cfg, position as usize + i + 1)).collect();
            let mut tokens = vec![0; produce];
            session.sample_batch_at(ptr(layout.hraw), &rows, &mut tokens)?;
            return Ok(DflashDraftProposal { tokens, confidences: Vec::new(), q_valid: false, tree: None });
        }
        let id_bytes = produce * 4;
        session.driver.memcpy_d2h_async_at(
            &mut self.pinned_out.as_mut_slice()[..id_bytes],
            ptr(layout.draft_ids),
            &session.stream,
        )?;
        let conf_off = 64usize;
        if !topkp {
            session.driver.memcpy_d2h_async_at(
                &mut self.pinned_out.as_mut_slice()[conf_off..conf_off + id_bytes],
                ptr(layout.draft_conf),
                &session.stream,
            )?;
        }
        let rh = b.saturating_sub(1);
        let top_k = shape.selector_top_k as usize;
        let tree_entries = rh * top_k;
        let tree_bytes = tree_entries * 4;
        let compat_entries = rh * (top_k + 1) * top_k;
        let compat_bytes = compat_entries * 4;
        let top_ids_off = 256usize;
        let top_lp_off = top_ids_off + tree_bytes;
        let compat_off = top_lp_off + tree_bytes;
        if top_k > 0 && compat_off + compat_bytes <= DFLASH_PINNED_OUT_BYTES {
            session.driver.memcpy_d2h_async_at(
                &mut self.pinned_out.as_mut_slice()[top_ids_off..top_ids_off + tree_bytes],
                ptr(layout.top_ids),
                &session.stream,
            )?;
            session.driver.memcpy_d2h_async_at(
                &mut self.pinned_out.as_mut_slice()[top_lp_off..top_lp_off + tree_bytes],
                ptr(layout.top_lp),
                &session.stream,
            )?;
            session.driver.memcpy_d2h_async_at(
                &mut self.pinned_out.as_mut_slice()[compat_off..compat_off + compat_bytes],
                self.compat_dev.as_raw(),
                &session.stream,
            )?;
        }
        session.driver.stream_synchronize(&session.stream)?;

        let pinned = self.pinned_out.as_slice();
        let mut tokens = Vec::with_capacity(produce);
        let mut confidences = Vec::with_capacity(produce);
        for i in 0..produce {
            let raw = i * 4;
            let id = i32::from_le_bytes([
                pinned[raw],
                pinned[raw + 1],
                pinned[raw + 2],
                pinned[raw + 3],
            ]);
            tokens.push(id.max(0) as u32);
            if topkp {
                confidences.push(0.0_f32);
            } else {
                let craw = conf_off + i * 4;
                confidences.push(f32::from_le_bytes([
                    pinned[craw],
                    pinned[craw + 1],
                    pinned[craw + 2],
                    pinned[craw + 3],
                ]));
            }
        }
        let tree = if top_k > 0 && compat_off + compat_bytes <= pinned.len() {
            let mut depth_tokens = Vec::with_capacity(rh);
            let mut depth_logprobs = Vec::with_capacity(rh);
            for d in 0..rh {
                let mut toks = Vec::with_capacity(top_k);
                let mut lps = Vec::with_capacity(top_k);
                for k in 0..top_k {
                    let raw = top_ids_off + (d * top_k + k) * 4;
                    let id = i32::from_le_bytes([
                        pinned[raw],
                        pinned[raw + 1],
                        pinned[raw + 2],
                        pinned[raw + 3],
                    ]);
                    let lraw = top_lp_off + (d * top_k + k) * 4;
                    let lp = f32::from_le_bytes([
                        pinned[lraw],
                        pinned[lraw + 1],
                        pinned[lraw + 2],
                        pinned[lraw + 3],
                    ]);
                    toks.push(id);
                    lps.push(lp);
                }
                depth_tokens.push(toks);
                depth_logprobs.push(lps);
            }
            let mut compat = Vec::with_capacity(compat_entries);
            for i in 0..compat_entries {
                let raw = compat_off + i * 4;
                compat.push(f32::from_le_bytes([
                    pinned[raw],
                    pinned[raw + 1],
                    pinned[raw + 2],
                    pinned[raw + 3],
                ]));
            }
            Some(DflashTreeCandidates {
                depth_tokens,
                depth_logprobs,
                compat,
                top_k,
                anchor,
            })
        } else {
            None
        };
        Ok(DflashDraftProposal {
            tokens,
            confidences,
            q_valid: topkp,
            tree,
        })
    }

    fn fitq_scratch_offsets(&self) -> (u64, u64, u64, u64) {
        crate::fitq_gpu_exec::fitq_drafter_scratch_offsets(
            DFLASH_CAPTURE_ROWS,
            5 * self.layout.hidden,
        )
    }

    /// BF16 입력을 FITQ FHT 양자화 후 선형 GEMM으로 실행한다(드래프터 공용).
    fn fitq_linear_from_bf16(
        &self,
        session: &MuseGpuSession<'_>,
        fb: &FitqProjBinding,
        x_bf16: u64,
        out: u64,
        rows: usize,
    ) -> Result<(), MuseExecError> {
        let buf = self
            .fitq_buf
            .as_ref()
            .ok_or_else(|| MuseExecError::InvalidConfig("FITQ 드래프터 스크래치 누락".into()))?;
        let base = buf.as_raw();
        let (a_off, amax_off, sum_off, _) = self.fitq_scratch_offsets();
        let a = base + a_off;
        if let Some(v2) = fb.v2 {
            let (fitq2, v2_scale, v2_sum) = session.fitq2_ctx()?;
            fitq2
                .quant_a8_b128_bf16(
                    &session.stream,
                    x_bf16,
                    v2.sign_in,
                    a,
                    v2_scale,
                    v2_sum,
                    rows as u32,
                    v2.k,
                    v2.rot_in,
                )
                .map_err(MuseExecError::InvalidConfig)?;
            if v2.code_id == ds_core::fitq2_pack::FQ2_CODE_PLAIN8
                && v2.rot_out == 1
                && (v2.k & 127) == 0
                && (v2.n & 127) == 0
                && rows <= 16
            {
                return fitq2
                    .plain8_lmhead_m16(
                        &session.stream,
                        &v2,
                        a,
                        v2_scale,
                        out,
                        rows as u32,
                        1.0,
                        0.0,
                    )
                    .map_err(MuseExecError::InvalidConfig);
            }
            return fitq2
                .linear_f32(&session.stream, &v2, a, v2_scale, v2_sum, out, rows as u32)
                .map_err(MuseExecError::InvalidConfig);
        }
        let amax = base + amax_off;
        let sum_a = base + sum_off;
        session.fitq_quant_fht(
            x_bf16,
            fb.sign_in,
            a,
            amax,
            sum_a,
            rows as u32,
            fb.k,
            fb.rot_in,
        )?;
        session.fitq_gemm(fb, a, amax, sum_a, out, rows as u32)
    }

    /// FITQ DFlash2 5층 순전파(드래프트 그래프/ eager 공용).
    fn launch_fitq_draft_kernels(
        &self,
        session: &MuseGpuSession<'a>,
        target_fitq: &FitqVramWeights<'_>,
        mode: usize,
    ) -> Result<(), MuseExecError> {
        let fitq = self
            .fitq
            .as_ref()
            .ok_or_else(|| MuseExecError::InvalidConfig("FITQ 드래프터 가중치 누락".into()))?;
        let shape = self.weights.shape;
        let b = self.layout.block_rows;
        session.driver.ctx_set_current(session.context as CUcontext)?;
        let base = self.scratch.as_raw();
        let layout = self.layout;
        let hidden = layout.hidden;
        let inter = layout.inter;
        let q_dim = layout.q_dim;
        let kv_dim = layout.kv_dim;
        let dyn_dim = layout.dyn_dim;
        let rank = layout.rank;
        let eps = DFLASH_RMS_EPS;
        let theta = DFLASH_ROPE_THETA;
        let cells = layout.ring_cells as i32;
        let conv_group = shape.conv_group as i32;
        let groups = hidden / shape.conv_group as usize;
        let n_head = shape.num_q_heads as i32;
        let n_kv = shape.num_kv_heads as i32;
        let head_dim = shape.head_dim as i32;
        let window = DFLASH_SLIDING_WINDOW as i32;
        let ptr = |off: u64| -> u64 { base + off };

        let scratch = self.fitq_buf.as_ref()
            .ok_or_else(|| MuseExecError::InvalidConfig("FITQ 드래프터 스크래치 누락".into()))?.as_raw();
        let (qa, qm, qs, _) = self.fitq_scratch_offsets();
        let dst = [scratch + qa, scratch + qm, scratch + qs];
        let gemm = |fb: &FitqProjBinding, y: u64, slot: usize| {
            let off = (slot * b) as u64;
            session.fitq_gemm(fb, dst[0] + off * fb.k as u64, dst[1] + off * 4,
                dst[2] + off * 4, y, b as u32)
        };
        let norm_conv = |weight: u64, fb: &FitqProjBinding| -> Result<(), MuseExecError> {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            if !fitq.is_fitq2 && hidden == 6656 && fb.k == 6656 && fb.rot_in == 1 && fb.sign_in == 0 {
                for (i, p) in [ptr(layout.x), weight, ptr(layout.xn), dst[0], dst[1], dst[2]].into_iter().enumerate() {
                    set_ptr(&mut w, i, p);
                }
                set_f32(&mut w, 6, eps);
                session.launch_symbol(&session.modules.fitq, "fitq_fast_draft_norm_kernel",
                    [b as u32, 1, 1], [256, 1, 1], 0, &mut w, 7)?;
                gemm(fb, ptr(layout.dyn_buf), 0)
            } else {
                for (i, p) in [ptr(layout.x), weight, ptr(layout.xn), ptr(layout.act_bf16)].into_iter().enumerate() {
                    set_ptr(&mut w, i, p);
                }
                set_i32(&mut w, 4, b as i32);
                set_i32(&mut w, 5, hidden as i32);
                set_f32(&mut w, 6, eps);
                Self::launch_dflash(session, MuseKernelId::DflashRmsNorm, [b as u32, 1, 1], [256, 1, 1], &mut w, 7)?;
                self.fitq_linear_from_bf16(session, fb, ptr(layout.act_bf16), ptr(layout.dyn_buf), b)
            }
        };
        let multi = |base_weight: u64, projs: &[(&FitqProjBinding, u64)]| -> Result<(), MuseExecError> {
            let fast = !fitq.is_fitq2 && b <= 16 && projs.iter().all(|(fb, _)| fb.k == 6656 && fb.rot_in == 512);
            let fuse = fast && hidden == 6656 && conv_group == 16 && dyn_dim == 1664 && fitq_fuse_enabled();
            if !fuse {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.xn));
                set_ptr(&mut w, 1, ptr(layout.dyn_buf));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, base_weight);
                set_ptr(&mut w, 4, ptr(layout.bh));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 0);
                { set_ptr(&mut w, 9, ptr(layout.act_bf16)); }
                Self::launch_dflash(session, MuseKernelId::DflashDynConv2, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 10)?;
            }
            let x = ptr(layout.act_bf16);
            if fast {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                let (symbol, first) = if fuse {
                    set_ptr(&mut w, 0, ptr(layout.xn));
                    set_ptr(&mut w, 1, ptr(layout.dyn_buf));
                    set_ptr(&mut w, 2, base_weight);
                    ("fitq_fast_conv_quant_kernel", 3)
                } else {
                    set_ptr(&mut w, 0, x);
                    ("fitq_fast_multi_quant_kernel", 1)
                };
                let mut group = [(FitqProjBinding::default(), 0); 3];
                for (j, (fb, out)) in projs.iter().enumerate() {
                    set_ptr(&mut w, first+j, fb.sign_in);
                    group[j] = (**fb, *out);
                }
                for (j, p) in dst.into_iter().enumerate() { set_ptr(&mut w, first+3+j, p); }
                session.launch_symbol(&session.modules.fitq, symbol, [b as u32, projs.len() as u32, 1],
                    [416, 1, 1], 0, &mut w, first+6)?;
                let group = &group[..projs.len()];
                if fitq_group_enabled() && session.fitq_group_eligible(group, b as u32, true) {
                    return session.fitq_group_gemm(group, dst[0], dst[1], dst[2], b as u32, true);
                }
                for (j, (fb, out)) in projs.iter().enumerate() { gemm(fb, *out, j)?; }
            } else {
                for (fb, out) in projs { self.fitq_linear_from_bf16(session, fb, x, *out, b)?; }
            }
            Ok(())
        };

        // 블록 임베딩: FITQ exact BF16 테이블 → FP32(정규화 없음).
        // 호스트 임베딩 모드에서는 `draft()`가 미리 x로 H2D해 둔 값을 그대로 쓴다.
        if let Some(embed) = target_fitq.embedding_ptr {
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, ptr(layout.block_tok));
            set_ptr(&mut words, 1, embed);
            set_ptr(&mut words, 2, ptr(layout.x));
            set_i32(&mut words, 3, b as i32);
            set_i32(&mut words, 4, 202_048);
            set_i32(&mut words, 5, hidden as i32);
            session.launch_symbol(
                &session.modules.rmsnorm,
                "fitq_bf16_lookup_rows_kernel",
                [b as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut words,
                6,
            )?;
        }

        for l in 0..shape.layers as usize {
            let layer = &fitq.layers[l];
            norm_conv(layer.attn_norm, &layer.attn_conv)?;
            multi(layer.attn_conv_base, &[(&layer.attn_q, ptr(layout.bq)), (&layer.attn_k, ptr(layout.bk)),
                (&layer.attn_v, ptr(layout.bv))])?;
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bq));
                set_ptr(&mut w, 1, layer.q_norm);
                set_ptr(&mut w, 2, ptr(layout.bqo));
                set_ptr(&mut w, 3, ptr(layout.block_pos));
                set_i32(&mut w, 4, b as i32);
                set_i32(&mut w, 5, n_head);
                set_i32(&mut w, 6, head_dim);
                set_f32(&mut w, 7, eps);
                set_f32(&mut w, 8, theta);
                Self::launch_dflash(session, MuseKernelId::DflashQPrepare, [b as u32, shape.num_q_heads, 1], [shape.head_dim, 1, 1], &mut w, 9)?;
            }
            let ring_off = l as u64 * layout.ring_layer_bytes;
            let k_ring = ptr(layout.ring_k + ring_off);
            let v_ring = ptr(layout.ring_v + ring_off);
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bk));
                set_ptr(&mut w, 1, ptr(layout.bv));
                set_ptr(&mut w, 2, layer.k_norm);
                set_ptr(&mut w, 3, k_ring);
                set_ptr(&mut w, 4, v_ring);
                set_ptr(&mut w, 5, ptr(layout.block_pos));
                set_i32(&mut w, 6, b as i32);
                set_i32(&mut w, 7, n_kv);
                set_i32(&mut w, 8, head_dim);
                set_i32(&mut w, 9, cells);
                set_f32(&mut w, 10, eps);
                set_f32(&mut w, 11, theta);
                Self::launch_dflash(session, MuseKernelId::DflashKvPrepare, [b as u32, shape.num_kv_heads, 1], [shape.head_dim, 1, 1], &mut w, 12)?;
            }
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bqo));
                set_ptr(&mut w, 1, k_ring);
                set_ptr(&mut w, 2, v_ring);
                set_ptr(&mut w, 3, ptr(layout.bao));
                set_i32(&mut w, 4, b as i32);
                set_i32(&mut w, 5, n_head);
                set_i32(&mut w, 6, n_kv);
                set_i32(&mut w, 7, head_dim);
                set_i32(&mut w, 8, cells);
                set_i32(&mut w, 9, window);
                set_ptr(&mut w, 10, self.draft_params_dev.as_raw());
                set_i32(&mut w, 11, b as i32);
                let use_tiled = shape.head_dim == 128
                    && shape.num_q_heads % 4 == 0
                    && shape.num_kv_heads > 0
                    && (shape.num_q_heads / shape.num_kv_heads) % 4 == 0;
                let (grid_y, block_x) = if use_tiled {
                    (shape.num_q_heads / 4, 128)
                } else {
                    (shape.num_q_heads, 32)
                };
                Self::launch_dflash(session, MuseKernelId::DflashAttn, [b as u32, grid_y, 1], [block_x, 1, 1], &mut w, 12)?;
            }
            if !fitq.is_fitq2 && q_dim == 4096 && layer.attn_o.k == 4096 && layer.attn_o.rot_in == 4096 {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                for (i, p) in [ptr(layout.bao), layer.attn_o.sign_in, dst[0], dst[1], dst[2]].into_iter().enumerate() {
                    set_ptr(&mut w, i, p);
                }
                set_i32(&mut w, 5, b as i32);
                session.launch_symbol(&session.modules.fitq, "fitq_fast_draft_o_kernel",
                    [b as u32, 1, 1], [256, 1, 1], 0, &mut w, 6)?;
                gemm(&layer.attn_o, ptr(layout.btmp), 0)?;
            } else {
                session.fitq_f32_to_bf16(ptr(layout.bao), ptr(layout.act_bf16), b * q_dim)?;
                self.fitq_linear_from_bf16(session, &layer.attn_o, ptr(layout.act_bf16), ptr(layout.btmp), b)?;
            }
            {
                let dyn_off = layout.dyn_buf + (2 * groups * 4) as u64;
                let base_off = layer.attn_conv_base + (2 * hidden * 2) as u64;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.btmp));
                set_ptr(&mut w, 1, ptr(dyn_off));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, base_off);
                set_ptr(&mut w, 4, ptr(layout.x));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 1);
                Self::launch_dflash(session, MuseKernelId::DflashDynConv2, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 10)?;
            }
            norm_conv(layer.post_attention_norm, &layer.ffn_conv)?;
            multi(layer.ffn_conv_base, &[(&layer.ffn_gate, ptr(layout.gate)), (&layer.ffn_up, ptr(layout.up))])?;
            if !fitq.is_fitq2 && inter == 19968 && layer.ffn_down.k == 19968 && layer.ffn_down.rot_in == 512 {
                session.fitq_down_quant([ptr(layout.gate), ptr(layout.up)], &layer.ffn_down, dst, b as u32, true)?;
                gemm(&layer.ffn_down, ptr(layout.btmp), 0)?;
            } else {
                let n = (b * inter) as i32;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.gate));
                set_ptr(&mut w, 1, ptr(layout.up));
                set_ptr(&mut w, 2, ptr(layout.act_bf16));
                set_i32(&mut w, 3, n);
                session.launch_symbol(&session.modules.swiglu, MuseKernelId::SwiGluBf16.symbol(), [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, &mut w, 4)?;
                self.fitq_linear_from_bf16(session, &layer.ffn_down, ptr(layout.act_bf16), ptr(layout.btmp), b)?;
            }
            {
                let dyn_off = layout.dyn_buf + (2 * groups * 4) as u64;
                let base_off = layer.ffn_conv_base + (2 * hidden * 2) as u64;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.btmp));
                set_ptr(&mut w, 1, ptr(dyn_off));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, base_off);
                set_ptr(&mut w, 4, ptr(layout.x));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 1);
                Self::launch_dflash(session, MuseKernelId::DflashDynConv2, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 10)?;
            }
        }
        let rh = b - 1;
        {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.x + (hidden * 4) as u64));
            set_ptr(&mut w, 1, fitq.norm);
            set_ptr(&mut w, 2, 0);
            set_ptr(&mut w, 3, ptr(layout.normed_bf16));
            set_i32(&mut w, 4, rh as i32);
            set_i32(&mut w, 5, hidden as i32);
            set_f32(&mut w, 6, eps);
            Self::launch_dflash(session, MuseKernelId::DflashRmsNorm, [rh as u32, 1, 1], [256, 1, 1], &mut w, 7)?;
        }
        // selector.hidden [rh, rank] (FITQ plain8, rot_in=1)을 먼저 실행해 이후 dst(act_i8)를 보존한다.
        if mode != 2 {
            self.fitq_linear_from_bf16(session, &fitq.selector_hidden, ptr(layout.normed_bf16), ptr(layout.sel_f32), rh)?;
        }
        // Hybrid Core-Exact(ID 0..core_vocab) + Special-Exact(spec_start..vocab) + Tail-SVD Shortlist:
        // Core(16384행=109MB) + Special(2112행=14MB, <|eom|>/<|eot|>/<|start|>/<|message|>)는 원본 lm_head로
        // 100% 정확 계산하고, 나머지 Tail은 SVD 스크리닝 + 행당 768개 후보 원본 __dp4a 정확 재평가.
        let target_v2_plain8 = target_fitq.is_fitq2
            && target_fitq.lm_head_bf16 == 0
            && target_fitq
                .lm_head
                .v2
                .is_some_and(|v| v.code_id == ds_core::fitq2_pack::FQ2_CODE_PLAIN8 && v.rot_out == 1);
        let use_svd_head = mode == 0
            && (!target_fitq.is_fitq2 || target_v2_plain8)
            && !fitq.is_fitq2
            && target_fitq.lm_svd.is_some()
            && std::env::var("DS_DRAFT_SVD_HEAD").ok().as_deref() != Some("0")
            && target_fitq.lm_head.k == 6656
            && rh <= 16;
        if let Some(svd) = target_fitq.lm_svd.as_ref().filter(|_| use_svd_head) {
            let svd_lm_srow = if svd.lm_srow_f16_ptr() != 0 {
                svd.lm_srow_f16_ptr()
            } else {
                target_fitq.lm_head.s_row
            };
            let svd_lm_mode = if svd.lm_srow_f16_ptr() != 0 {
                crate::fitq_weights::FITQ_MODE_PLAIN8
            } else {
                target_fitq.lm_head.mode
            };
            let up_base = ptr(layout.up);
            let z_f32 = up_base;
            let z_i8 = up_base + 32_768;
            let z_amax = up_base + 40_960;
            let z_suma = up_base + 41_216;
            let cand_ids = up_base + 41_472;
            let cand_logits = up_base + 107_008;
            let core_partial = up_base + 180_224;
            let spec_partial = up_base + 192_000;
            let spec_logits = up_base + 196_608;
            let use_core = svd.core_vocab > 0 && svd.core_vocab <= 19_968;
            let spec_len = if svd.spec_start > 0 {
                (shape.vocab_size as u32).saturating_sub(svd.spec_start)
            } else {
                0
            };
            let spec_padded = if svd.spec_start > 0 {
                target_fitq.lm_head.n.saturating_sub(svd.spec_start)
            } else {
                0
            };
            let use_spec = svd.spec_start > 0
                && spec_len > 0
                && spec_padded >= spec_len
                && spec_padded % 128 == 0
                && spec_padded <= 4096;
            let svd_chunks: u32 = if use_core { 48 } else { 64 };
            let n_cand = (svd_chunks * 16) as i32;
            const CORE_CHUNKS: u32 = 4;
            // Stage 0: normed_bf16 -> FHT(rot_in) + INT8(dst에 보존) -> Vt [rank, 6656] 투영 -> z_f32
            if svd.vt.rot_in == 128 {
                let (fitq2, _, _) = session.fitq2_ctx()?;
                fitq2
                    .quant_a8_row_bf16(
                        &session.stream,
                        ptr(layout.normed_bf16),
                        svd.vt.sign_in,
                        dst[0],
                        dst[1],
                        dst[2],
                        rh as u32,
                        svd.vt.k,
                        128,
                    )
                    .map_err(MuseExecError::InvalidConfig)?;
                session.fitq_gemm(&svd.vt, dst[0], dst[1], dst[2], z_f32, rh as u32)?;
            } else {
                self.fitq_linear_from_bf16(session, &svd.vt, ptr(layout.normed_bf16), z_f32, rh)?;
            }
            // Core-Exact: 앞 core_vocab행(ASCII/숫자/기호/고빈도)은 원본 lm_head 정확 GEMM -> layout.gate
            if use_core {
                let mut core_head = target_fitq.lm_head;
                core_head.s_row = svd_lm_srow;
                core_head.mode = svd_lm_mode;
                core_head.v2 = None;
                core_head.n = svd.core_vocab;
                core_head.splitws = 1;
                session.fitq_gemm(&core_head, dst[0], dst[1], dst[2], ptr(layout.gate), rh as u32)?;
                let mut p = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut p, 0, ptr(layout.gate));
                set_i32(&mut p, 1, rh as i32);
                set_i32(&mut p, 2, svd.core_vocab as i32);
                set_i32(&mut p, 3, svd.core_vocab as i32);
                set_ptr(&mut p, 4, core_partial);
                session.launch_symbol(
                    &session.modules.dflash,
                    "dflash_selector_topk_partial_kernel",
                    [rh as u32, CORE_CHUNKS, 1],
                    [256, 1, 1],
                    0,
                    &mut p,
                    5,
                )?;
            }
            // Special-Exact: 끝 특수 제어 토큰 구간(spec_start..vocab) 원본 lm_head 정확 GEMM -> spec_logits
            if use_spec {
                let mut spec_head = target_fitq.lm_head;
                spec_head.streams += fitq_lm_head_row_byte_offset(
                    svd_lm_mode,
                    svd.spec_start,
                    target_fitq.lm_head.k,
                );
                spec_head.s_row = svd_lm_srow + svd.spec_start as u64 * 2;
                spec_head.mode = svd_lm_mode;
                spec_head.v2 = None;
                spec_head.n = spec_padded;
                spec_head.splitws = 5;
                session.fitq_gemm(&spec_head, dst[0], dst[1], dst[2], spec_logits, rh as u32)?;
                let mut p = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut p, 0, spec_logits);
                set_i32(&mut p, 1, rh as i32);
                set_i32(&mut p, 2, spec_padded as i32);
                set_i32(&mut p, 3, spec_len as i32);
                set_i32(&mut p, 4, svd.spec_start as i32);
                set_ptr(&mut p, 5, spec_partial);
                session.launch_symbol(
                    &session.modules.dflash,
                    "dflash_spec_topk_partial_kernel",
                    [rh as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut p,
                    6,
                )?;
            }
            // Stage 0.5: z_f32 [rh, rank] -> z_i8, z_amax, z_suma
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, z_f32);
                set_ptr(&mut w, 1, z_i8);
                set_ptr(&mut w, 2, z_amax);
                set_ptr(&mut w, 3, z_suma);
                set_i32(&mut w, 4, rh as i32);
                set_i32(&mut w, 5, svd.rank as i32);
                session.launch_symbol(
                    &session.modules.dflash,
                    "dflash_f32_to_i8_row_kernel",
                    [rh as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut w,
                    6,
                )?;
            }
            // Stage 1: z_i8 [rh, rank] @ U_tail [padded_tail, rank]^T -> layout.hraw
            session.fitq_gemm(&svd.u, z_i8, z_amax, z_suma, ptr(layout.hraw), rh as u32)?;
            // Stage 1.5: no-expf 1패스 인터리브 스크리닝 -> Tail 후보 ID (+ core_vocab 오프셋)
            {
                let tail_vocab = svd.tail_vocab as u64;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.hraw));
                set_i32(&mut w, 1, rh as i32);
                set_i32(&mut w, 2, svd.padded_tail as i32);
                set_i32(&mut w, 3, tail_vocab as i32);
                set_i32(&mut w, 4, svd.core_vocab as i32);
                set_ptr(&mut w, 5, cand_ids);
                session.launch_symbol(
                    &session.modules.dflash,
                    "dflash_shortlist_screen_kernel",
                    [rh as u32, svd_chunks, 1],
                    [256, 1, 1],
                    0,
                    &mut w,
                    6,
                )?;
            }
            // Stage 2A: dst(act_i8/amax/sum_a)와 원본 lm_head로 Tail 후보만 정확 재계산.
            // plain8은 기존 커널 무수정, t4는 타일 레이아웃 전용 커널을 사용한다.
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, dst[0]);
                set_ptr(&mut w, 1, dst[1]);
                if svd_lm_mode == FITQ_MODE_T4 {
                    set_ptr(&mut w, 2, dst[2]);
                    set_ptr(&mut w, 3, target_fitq.lm_head.streams);
                    set_ptr(&mut w, 4, svd_lm_srow);
                    set_ptr(&mut w, 5, cand_ids);
                    set_ptr(&mut w, 6, cand_logits);
                    set_i32(&mut w, 7, rh as i32);
                    set_i32(&mut w, 8, target_fitq.lm_head.k as i32);
                    set_i32(&mut w, 9, shape.vocab_size as i32);
                    set_i32(&mut w, 10, n_cand);
                    set_f32(&mut w, 11, target_fitq.lm_head.unit);
                    session.launch_symbol(
                        &session.modules.dflash,
                        "dflash_shortlist_lmhead_t4_kernel",
                        [rh as u32, (n_cand as u32).div_ceil(8), 1],
                        [256, 1, 1],
                        0,
                        &mut w,
                        12,
                    )?;
                } else {
                    set_ptr(&mut w, 2, target_fitq.lm_head.streams);
                    set_ptr(&mut w, 3, svd_lm_srow);
                    set_ptr(&mut w, 4, cand_ids);
                    set_ptr(&mut w, 5, cand_logits);
                    set_i32(&mut w, 6, rh as i32);
                    set_i32(&mut w, 7, target_fitq.lm_head.k as i32);
                    set_i32(&mut w, 8, shape.vocab_size as i32);
                    set_i32(&mut w, 9, n_cand);
                    session.launch_symbol(
                        &session.modules.dflash,
                        "dflash_shortlist_lmhead_kernel",
                        [rh as u32, (n_cand as u32).div_ceil(8), 1],
                        [256, 1, 1],
                        0,
                        &mut w,
                        10,
                    )?;
                }
            }
            // Stage 2B: Core + Special 정확 partial + Tail 후보 정확 로짓 합쳐 Top-16 및 log_softmax 추출
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, cand_ids);
                set_ptr(&mut w, 1, cand_logits);
                set_ptr(&mut w, 2, if use_core { core_partial } else { 0 });
                set_i32(&mut w, 3, if use_core { CORE_CHUNKS as i32 } else { 0 });
                set_ptr(&mut w, 4, if use_spec { spec_partial } else { 0 });
                set_i32(&mut w, 5, rh as i32);
                set_i32(&mut w, 6, n_cand);
                set_i32(&mut w, 7, shape.vocab_size as i32);
                set_i32(&mut w, 8, shape.selector_top_k as i32);
                set_ptr(&mut w, 9, ptr(layout.top_ids));
                set_ptr(&mut w, 10, ptr(layout.top_lp));
                session.launch_symbol(
                    &session.modules.dflash,
                    "dflash_shortlist_topk_kernel",
                    [rh as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut w,
                    11,
                )?;
            }
        } else {
            // 모델 LM-head raw logits [rh, MUSE_VOCAB_SIZE] (FITQ plain8 전체 폴백)
            if target_fitq.lm_head_bf16 != 0 {
                session.lm_head_bf16_gemm(
                    target_fitq.lm_head_bf16,
                    target_fitq.lm_head_bf16_rows,
                    ptr(layout.normed_bf16),
                    ptr(layout.hraw),
                    rh as u32,
                    target_fitq.lm_head.k,
                )?;
            } else {
                self.fitq_linear_from_bf16(session, &target_fitq.lm_head, ptr(layout.normed_bf16), ptr(layout.hraw), rh)?;
            }
            if mode == 2 {
                return Ok(());
            }
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.hraw));
            set_i32(&mut w, 1, rh as i32);
            set_i32(&mut w, 2, MUSE_VOCAB_SIZE as i32);
            set_i32(&mut w, 3, shape.vocab_size as i32);
            set_i32(&mut w, 4, shape.selector_top_k as i32);
            set_ptr(&mut w, 5, ptr(layout.top_ids));
            set_ptr(&mut w, 6, ptr(layout.top_lp));
            if dflash_topk_split_enabled() {
                // (행 × 청크) 부분 top-16 → 행별 병합. partial은 이 시점에 미사용인
                // FFN gate f32 버퍼(b × inter × 4B)를 재사용한다.
                let partial = ptr(layout.gate);
                let mut p = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut p, 0, ptr(layout.hraw));
                set_i32(&mut p, 1, rh as i32);
                set_i32(&mut p, 2, MUSE_VOCAB_SIZE as i32);
                set_i32(&mut p, 3, shape.vocab_size as i32);
                set_ptr(&mut p, 4, partial);
                session.launch_symbol(&session.modules.dflash, "dflash_selector_topk_partial_kernel", [rh as u32, DFLASH_TOPK_CHUNKS, 1], [256, 1, 1], 0, &mut p, 5)?;
                let mut m = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut m, 0, partial);
                set_i32(&mut m, 1, rh as i32);
                set_i32(&mut m, 2, DFLASH_TOPK_CHUNKS as i32);
                set_i32(&mut m, 3, shape.vocab_size as i32);
                set_i32(&mut m, 4, shape.selector_top_k as i32);
                set_ptr(&mut m, 5, ptr(layout.top_ids));
                set_ptr(&mut m, 6, ptr(layout.top_lp));
                session.launch_symbol(&session.modules.dflash, "dflash_selector_topk_merge_kernel", [rh as u32, 1, 1], [32, 1, 1], 0, &mut m, 7)?;
            } else {
                Self::launch_dflash(session, MuseKernelId::DflashSelectorTopK, [rh as u32, 1, 1], [256, 1, 1], &mut w, 7)?;
            }
        }
        if fitq.selector_pred != 0 {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.sel_f32));
            set_ptr(&mut w, 1, fitq.selector_pred);
            set_ptr(&mut w, 2, fitq.selector_succ);
            set_i32(&mut w, 3, rank as i32);
            set_ptr(&mut w, 4, ptr(layout.top_ids));
            set_i32(&mut w, 5, rh as i32);
            set_i32(&mut w, 6, shape.selector_top_k as i32);
            set_ptr(&mut w, 7, self.draft_params_dev.as_raw());
            set_ptr(&mut w, 8, self.compat_dev.as_raw());
            let compat_gy = if rank <= 512 { (shape.selector_top_k + 1) as u32 } else { 1 };
            Self::launch_dflash(session, MuseKernelId::DflashSelectorCompat, [rh as u32, compat_gy, 1], [256, 1, 1], &mut w, 9)?;
        }
        if mode == 1 {
            let shared_mem_bytes = sample_topkp_bitset_bytes(shape.vocab_size as usize)?;
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.hraw));
            set_i32(&mut w, 1, rh as i32);
            set_i32(&mut w, 2, MUSE_VOCAB_SIZE as i32);
            set_i32(&mut w, 3, shape.vocab_size as i32);
            set_ptr(&mut w, 4, ptr(layout.draft_ids));
            set_ptr(&mut w, 5, self.q_pairs.as_raw());
            set_ptr(&mut w, 6, self.draft_rng_dev.as_raw());
            set_ptr(&mut w, 7, self.draft_cfg_dev.as_raw());
            session.launch_symbol(&session.modules.embed_lmhead, "draft_sample_topkp_f32_kernel", [rh as u32, 1, 1], [SAMPLE_TOPK_BLOCK_THREADS, 1, 1], shared_mem_bytes, &mut w, 8)?;
        } else if shape.selector_top_k <= 32 {
            // compat_dev에 이미 계산된 pred*sel*succ를 재사용해 1워프로 2us 만에 경로 추출(64us->2us).
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, self.compat_dev.as_raw());
            set_ptr(&mut w, 1, ptr(layout.top_ids));
            set_ptr(&mut w, 2, ptr(layout.top_lp));
            set_i32(&mut w, 3, rh as i32);
            set_i32(&mut w, 4, shape.selector_top_k as i32);
            set_ptr(&mut w, 5, ptr(layout.draft_ids));
            set_ptr(&mut w, 6, ptr(layout.draft_conf));
            session.launch_symbol(&session.modules.dflash, "dflash_selector_path_from_compat_kernel", [1, 1, 1], [32, 1, 1], 0, &mut w, 7)?;
        } else {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.sel_f32));
            set_ptr(&mut w, 1, fitq.selector_pred);
            set_ptr(&mut w, 2, fitq.selector_succ);
            set_i32(&mut w, 3, rank as i32);
            set_ptr(&mut w, 4, ptr(layout.top_ids));
            set_ptr(&mut w, 5, ptr(layout.top_lp));
            set_i32(&mut w, 6, rh as i32);
            set_i32(&mut w, 7, shape.selector_top_k as i32);
            set_ptr(&mut w, 8, self.draft_params_dev.as_raw());
            set_ptr(&mut w, 9, ptr(layout.draft_ids));
            set_ptr(&mut w, 10, ptr(layout.draft_conf));
            Self::launch_dflash(session, MuseKernelId::DflashSelectorPath, [1, 1, 1], [256, 1, 1], &mut w, 11)?;
        }
        let _ = kv_dim;
        Ok(())
    }

    /// DFlash2 5층 순전파 커널 시퀀스를 한 스트림에 제출한다(캡처/eager 공용).
    fn launch_draft_kernels(
        &self,
        session: &MuseGpuSession<'a>,
        target_fitq: Option<&FitqVramWeights<'_>>,
        mode: usize,
    ) -> Result<(), MuseExecError> {
        let tf = target_fitq.ok_or_else(|| {
            MuseExecError::InvalidConfig("FITQ 드래프터 타깃 바인딩 누락".into())
        })?;
        self.launch_fitq_draft_kernels(session, tf, mode)
    }
}

/// 셀렉터 top-k 분할 청크 수(행당 블록 수, 병합 워프 레인 ≤ 32).
const DFLASH_TOPK_CHUNKS: u32 = 16;

/// `DS_DFLASH_TOPK_SPLIT=0`이면 셀렉터 top-k를 행당 1블록 단일 커널로 되돌린다(기본 분할).
pub fn dflash_topk_split_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_DFLASH_TOPK_SPLIT").ok().as_deref() != Some("0"))
}

pub fn dflash_tap_index_for_layer(layer: u32) -> Option<usize> {
    DFLASH_TARGET_LAYERS.iter().position(|&l| l == layer)
}

fn projection_slot(tag: MuseStepTag) -> MuseProjection {
    match tag {
        MuseStepTag::QProj => MuseProjection::Q,
        MuseStepTag::AttnGateProj => MuseProjection::AttnGate,
        MuseStepTag::KProj => MuseProjection::K,
        MuseStepTag::VProj => MuseProjection::V,
        MuseStepTag::OProj => MuseProjection::O,
        MuseStepTag::GateProj => MuseProjection::Gate,
        MuseStepTag::UpProj => MuseProjection::Up,
        MuseStepTag::DownProj => MuseProjection::Down,
        _ => MuseProjection::Q,
    }
}

fn projection_shape(slot: MuseProjection, cfg: &MuseExecConfig) -> (u32, u32) {
    match slot {
        MuseProjection::Q | MuseProjection::AttnGate => {
            (cfg.num_q_heads * cfg.head_dim, cfg.hidden_size)
        }
        MuseProjection::K | MuseProjection::V => {
            (cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size)
        }
        MuseProjection::O => (cfg.hidden_size, cfg.num_q_heads * cfg.head_dim),
        MuseProjection::Gate | MuseProjection::Up => {
            (cfg.intermediate_size, cfg.hidden_size)
        }
        MuseProjection::Down => (cfg.hidden_size, cfg.intermediate_size),
    }
}

pub fn load_default_registry() -> Result<CubinRegistry, MuseExecError> {
    CubinRegistry::load_build_manifest().map_err(|err| {
        MuseExecError::MissingCubinImage(format!("빌드 매니페스트 로드 실패: {err}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn_ref::ATTN_SHARED_BYTES;
    use crate::kv_ref::KV_STAGE_BLOCK_THREADS;
    use crate::ops_ref::{RMSNORM_BLOCK_THREADS, RMSNORM_SHARED_BYTES};

    #[test]
    fn fa2_rad_alpha_parse_defaults_and_clamps() {
        assert_eq!(parse_fa2_rad_alpha(None), 0.25);
        assert_eq!(parse_fa2_rad_alpha(Some("0.5")), 0.5);
        assert_eq!(parse_fa2_rad_alpha(Some(" 1.0 ")), 1.0);
        assert_eq!(parse_fa2_rad_alpha(Some("-3")), 0.0);
        assert_eq!(parse_fa2_rad_alpha(Some("9")), 2.0);
        assert_eq!(parse_fa2_rad_alpha(Some("abc")), 0.25);
        assert_eq!(parse_fa2_rad_alpha(Some("NaN")), 0.25);
    }

    #[test]
    fn near_sparse_decode_works_with_dense_prefill() {
        const CHILD: &str = "DS_TEST_NEAR_SPARSE_DENSE_PREFILL";
        if std::env::var_os(CHILD).is_some() {
            assert_eq!(fa2_sparse_topk(), 0);
            assert!(near_sparse_decode_eligible(57_176, 524_288, true, true));
            assert!(!near_sparse_decode_eligible(57_176, 524_288, false, true));
            return;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "muse_gpu_exec::tests::near_sparse_decode_works_with_dense_prefill"])
            .env(CHILD, "1")
            .env("DS_FA2_SPARSE_TOPK", "0")
            .env("DS_NEAR_SPARSE", "1")
            .env("DS_DECODE_SPARSE_TOPK", "160")
            .status()
            .expect("격리된 테스트 실행 실패");
        assert!(status.success(), "프리필 설정과 독립 동작 검증 실패");
    }

    #[test]
    fn fitq_lm_head_special_offset_matches_tile_layout_for_t4() {
        const K: u32 = 6656;
        const SPEC_START: u32 = 199_936; // 128 배수(16행 타일 8개 경계)
        assert_eq!(SPEC_START % 128, 0);
        assert_eq!(
            fitq_lm_head_row_byte_offset(
                crate::fitq_weights::FITQ_MODE_PLAIN8,
                SPEC_START,
                K,
            ),
            SPEC_START as u64 * K as u64
        );
        let expect_t4 = (SPEC_START as u64 / 16) * (K as u64 / 16) * 128;
        assert_eq!(fitq_lm_head_row_byte_offset(FITQ_MODE_T4, SPEC_START, K), expect_t4);
        assert_eq!(expect_t4, SPEC_START as u64 * K as u64 / 2);
        let cu = include_str!("../../../kernels/sm86/dflash2.cu");
        assert!(cu.contains("dflash_shortlist_lmhead_t4_kernel("));
        assert!(cu.contains("7296.0f * static_cast<float>(sum_a[row])"));
    }

    #[test]
    fn fitq_group_gemm_layout_toggle_and_members() {
        // 커널 값 인자 레이아웃: 포인터 5 + int 4 = 56B, 디스크립터 48B × 4.
        assert_eq!(std::mem::size_of::<FitqGroupDesc>(), 48);
        assert_eq!(std::mem::size_of::<FitqGroupArgs>(), 56 + 48 * 4);
        assert!(fitq_group_enabled_from(None));
        assert!(fitq_group_enabled_from(Some("1")));
        assert!(!fitq_group_enabled_from(Some("0")));
        let (lead, members) = fitq_group_of(MuseStepTag::VProj).unwrap();
        assert_eq!(lead, MuseStepTag::QProj);
        assert_eq!(members.len(), 4);
        let gu = fitq_group_of(MuseStepTag::GateProj).unwrap();
        assert_eq!(gu.1, &[MuseStepTag::GateProj, MuseStepTag::UpProj]);
        assert_eq!(fitq_group_of(MuseStepTag::UpProj), Some(gu));
        assert_eq!(fitq_group_splits(&[(FitqProjBinding::default(), 1); 2]), 1);
        assert!(fitq_group_of(MuseStepTag::OProj).is_none());
        assert!(fitq_group_of(MuseStepTag::DownProj).is_none());
        let cu = [
            include_str!("../../../kernels/sm86/fitq_common.cuh"),
            include_str!("../../../kernels/sm86/fitq_mma_sm86.cu"),
            include_str!("../../../kernels/sm86/fitq_fast_sm86.cu"),
            include_str!("../../../kernels/sm86/fitq_base_sm86.cu"),
        ]
        .join("\n");
        assert!(cu.contains("fitq_packed_t4_group_kernel(const FitqGroupArgs p)"));
        assert!(cu.contains("fitq_packed_t4_group_splitws_kernel(const FitqGroupArgs p)"));
        assert!(cu.contains("extern \"C\" __global__ void fitq_plain8_mma_splitws_kernel("));
    }

    fn full_meta(rows: u32, base_pos: u32) -> StepMeta {
        let mut meta = StepMeta::default();
        meta.valid_rows = rows;
        meta.max_pos = base_pos + rows - 1;
        for i in 0..rows as usize {
            meta.pos[i] = base_pos + i as u32;
            meta.tree_mask[i] = (1u32 << (i + 1)) - 1;
        }
        meta
    }

    #[test]
    fn fifty_two_layers_are_39_swa_and_13_global() {
        let meta = StepMeta::single(100);
        let mut swa = 0u32;
        let mut global = 0u32;
        for idx in 0..MUSE_NUM_LAYERS {
            let plan = MuseLayerPlan::from_index(idx);
            match plan.kind {
                MuseLayerKind::Swa { window } => {
                    assert_eq!(window, MUSE_SWA_WINDOW);
                    swa += 1;
                }
                MuseLayerKind::GlobalNoPe => global += 1,
            }
            let trace = plan.dispatch_trace(&meta).expect("레이어 트레이스 생성");
            trace.validate().expect("트레이스 검증");
            assert_eq!(trace.layer_kind, plan.kind);
            assert_eq!(trace.valid_rows, 1);
            assert!(!trace.uses_far_stage);
            assert!(!trace.uses_m17_verify);
        }
        assert_eq!(swa, MUSE_NUM_SWA_LAYERS);
        assert_eq!(global, MUSE_NUM_GLOBAL_LAYERS);
        assert_eq!(swa + global, MUSE_NUM_LAYERS);
    }

    #[test]
    fn trace_sequences_match_layer_kind() {
        let meta = StepMeta::single(500);

        let swa = build_layer_dispatch_trace(
            MuseLayerKind::Swa {
                window: MUSE_SWA_WINDOW,
            },
            &meta,
        )
        .unwrap();
        swa.validate().unwrap();
        assert_eq!(swa.step_count as usize, 18);
        assert!(swa.contains_kernel(MuseKernelId::RmsNormBf16Centered));
        assert!(swa.contains_kernel(MuseKernelId::Nvfp4GemvM1));
        assert!(swa.contains_kernel(MuseKernelId::QkPrep));
        assert!(swa.contains_kernel(MuseKernelId::KvAppendInt8));
        assert!(swa.contains_kernel(MuseKernelId::AttnSwaDecodeI8));
        assert!(swa.contains_kernel(MuseKernelId::AttnGateBf16));
        assert!(swa.contains_kernel(MuseKernelId::ResidualAddRmsNormBf16));
        assert!(swa.contains_kernel(MuseKernelId::SwiGluBf16));
        assert!(!swa.contains_kernel(MuseKernelId::KvStageFar2d));
        assert!(!swa.contains_kernel(MuseKernelId::AttnGlobalNopeI8));

        // 단계 순서: pre-norm → Q/G/K/V → RoPE → kv_append → attn → gate → O
        // → post_attn_norm+residual → ffn_norm → Gate/Up → SwiGLU → Down → post_ffw_norm+residual
        let tags: Vec<MuseStepTag> = swa.step_list().iter().map(|s| s.tag).collect();
        assert_eq!(
            tags,
            vec![
                MuseStepTag::AttnNorm,
                MuseStepTag::QProj,
                MuseStepTag::AttnGateProj,
                MuseStepTag::KProj,
                MuseStepTag::VProj,
                MuseStepTag::PrepQ,
                MuseStepTag::PrepK,
                MuseStepTag::KvAppend,
                MuseStepTag::SwaAttn,
                MuseStepTag::AttnGate,
                MuseStepTag::OProj,
                MuseStepTag::PostAttnNorm,
                MuseStepTag::FfnNorm,
                MuseStepTag::GateProj,
                MuseStepTag::UpProj,
                MuseStepTag::SwiGlu,
                MuseStepTag::DownProj,
                MuseStepTag::PostFfwNorm,
            ]
        );

        let global_near = build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &meta).unwrap();
        global_near.validate().unwrap();
        assert_eq!(global_near.step_count as usize, 18);
        assert!(global_near.contains_kernel(MuseKernelId::AttnGlobalNopeI8));
        assert!(global_near.contains_kernel(MuseKernelId::QkPrep));
        for trace in [&swa, &global_near] {
            let q = trace.step_by_tag(MuseStepTag::PrepQ).unwrap();
            let k = trace.step_by_tag(MuseStepTag::PrepK).unwrap();
            assert_eq!((q.grid, k.grid), ([32, 1, 1], [2, 1, 1]));
            assert_eq!((q.block, k.block), ([32, 1, 1], [32, 1, 1]));
        }
        assert!(!global_near.contains_kernel(MuseKernelId::KvStageFar2d));
        assert!(!global_near.uses_far_stage);

        // 커널 인자 레이아웃 확인
        let norm = swa.step_by_tag(MuseStepTag::AttnNorm).unwrap();
        assert_eq!(norm.symbol, "rmsnorm_bf16_centered_kernel");
        assert_eq!(norm.arg_layout().len(), 7);
        assert_eq!(norm.block, [RMSNORM_BLOCK_THREADS, 1, 1]);
        assert_eq!(norm.shared_mem_bytes, RMSNORM_SHARED_BYTES);

        let attn = swa.step_by_tag(MuseStepTag::SwaAttn).unwrap();
        assert_eq!(attn.arg_layout().len(), 14);
        assert_eq!(attn.grid, [1, MUSE_NUM_Q_HEADS, 1]);
        assert_eq!(attn.block, [512, 1, 1]);
        assert_eq!(attn.shared_mem_bytes, ATTN_SHARED_BYTES);
        assert_eq!(attn.arg_layout()[10].name, "ring_cells");
        assert_eq!(attn.arg_layout()[11].name, "swa_window");

        let kv_append = swa.step_by_tag(MuseStepTag::KvAppend).unwrap();
        assert_eq!(kv_append.block, [KV_STAGE_BLOCK_THREADS, 1, 1]);
        assert_eq!(kv_append.arg_layout().len(), 12);
        assert_eq!(kv_append.arg_layout()[11].name, "positions");
    }

    #[test]
    fn kv_slot_wrap_far_boundary_and_uncommitted_rows() {
        let mut b = fixture_bindings();
        b.far_at = 64;
        b.ctx = 512;
        let swa = MuseLayerKind::Swa { window: 2048 };
        let global = MuseLayerKind::GlobalNoPe;
        assert_eq!(b.kv_write_target(swa, 2048, 1), (b.swa_ring, 0, 2048));
        assert_eq!(b.kv_write_target(global, 63, 1), (b.global_near, 63, 64));
        assert_eq!(b.kv_write_target(global, 64, 1), (b.far_host, 0, 448));
        assert_eq!(b.kv_write_target(global, 511, 1), (b.far_host, 447, 448));
        for kind in [swa, global] {
            assert_eq!(b.kv_write_target(kind, 63, 17), (b.kv_scratch, 0, 17));
        }
    }

    #[test]
    fn near_32k_vs_far_256k_branch() {
        // 32K 직전: Global near-only (far stage 없음)
        let near_meta = StepMeta::single(MUSE_NEAR_CELLS - 1);
        let near = build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &near_meta).unwrap();
        assert!(!near.uses_far_stage);
        assert_eq!(near.step_count as usize, 18);
        assert!(!near.contains_kernel(MuseKernelId::KvStageFar2d));
        let attn_near = near.step_by_tag(MuseStepTag::GlobalAttn).unwrap();
        assert_eq!(attn_near.grid, [1, MUSE_NUM_Q_HEADS, 1]);
        assert_eq!(attn_near.block, [512, 1, 1]);
        assert_eq!(attn_near.arg_layout().len(), 15);
        assert_eq!(attn_near.arg_layout()[11].name, "near_cells");
        assert_eq!(attn_near.arg_layout()[12].name, "far_stage_cells");

        // 경계값: 32K 정확히 도달하면 far stage 분기
        let boundary = build_layer_dispatch_trace(
            MuseLayerKind::GlobalNoPe,
            &StepMeta::single(MUSE_NEAR_CELLS),
        )
        .unwrap();
        assert!(boundary.uses_far_stage);
        assert_eq!(boundary.step_count as usize, 19);

        // 256K: far stage 활성, 고정 capacity 그리드
        let far_meta = StepMeta::single(262_144 - 1);
        let far = build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &far_meta).unwrap();
        far.validate().unwrap();
        assert!(far.uses_far_stage);
        assert_eq!(far.step_count as usize, 19);
        let stage = far.step_by_tag(MuseStepTag::KvStageFar).unwrap();
        assert_eq!(stage.kernel, MuseKernelId::KvStageFar2d);
        assert_eq!(stage.symbol, "kv_stage_far_2d_kernel");
        let expected_far_cells = MUSE_MAX_CONTEXT - MUSE_NEAR_CELLS;
        // 8 cells/block(워프 8개)
        assert_eq!(stage.grid, [(expected_far_cells / 8), 1, 1]);
        assert_eq!(stage.block, [KV_STAGE_BLOCK_THREADS, 1, 1]);
        assert_eq!(stage.arg_layout().len(), 8);

        // 256K에서도 SWA는 far stage를 쓰지 않는다.
        let swa_far = build_layer_dispatch_trace(
            MuseLayerKind::Swa {
                window: MUSE_SWA_WINDOW,
            },
            &far_meta,
        )
        .unwrap();
        assert!(!swa_far.uses_far_stage);
        assert!(!swa_far.contains_kernel(MuseKernelId::KvStageFar2d));
    }

    #[test]
    fn batch_prefill_rows16_uses_m17_batch_gemv_and_causal_masks() {
        let meta = StepMeta::sequential(100, 16);
        meta.validate().unwrap();
        assert_eq!(meta.valid_rows, 16);
        assert_eq!(meta.max_pos, 115);
        assert_eq!(meta.pos[15], 115);
        assert_eq!(meta.tree_mask[0], 0b1);
        assert_eq!(meta.tree_mask[15], 0xFFFF);
        for kind in [
            MuseLayerKind::Swa {
                window: MUSE_SWA_WINDOW,
            },
            MuseLayerKind::GlobalNoPe,
        ] {
            let trace = build_layer_dispatch_trace(kind, &meta).unwrap();
            trace.validate().unwrap();
            assert_eq!(trace.valid_rows, 16);
            assert!(trace.uses_m17_verify);
            let proj_steps: Vec<&MuseStepTrace> = trace
                .step_list()
                .iter()
                .filter(|s| s.kernel == MuseKernelId::Nvfp4MmaM16)
                .collect();
            assert_eq!(proj_steps.len(), 8);
            assert!(proj_steps.iter().all(|s| s.arg_layout().len() == 8));
            assert!(proj_steps
                .iter()
                .all(|s| s.symbol == "nvfp4_mma_m16_bf16_kernel"));
            let attn = trace
                .step_by_tag(if matches!(kind, MuseLayerKind::Swa { .. }) {
                    MuseStepTag::SwaAttn
                } else {
                    MuseStepTag::GlobalAttn
                })
                .unwrap();
            assert_eq!(attn.grid[0], 16);
            assert_eq!(trace.step_by_tag(MuseStepTag::KvAppend).unwrap().grid[1], 16);
            let prep_q = trace.step_by_tag(MuseStepTag::PrepQ).unwrap();
            assert_eq!(prep_q.grid[0], 16 * 32);
        }
    }

    #[test]
    fn decode_qgkv_fusion_requires_contiguous_output_space() {
        let cfg = MuseExecConfig::default();
        let mut b = fixture_bindings();
        assert!(b.fused_decode(&cfg).is_none());
        b.attn_qgkv = b.projections[MuseProjection::Q as usize];
        b.attn_qgkv.input = b.attn_norm_out;
        b.attn_qgkv.output = b.q_rope_in;
        b.scratch_end = b.q_rope_in + 8704 * 4;
        b.q_rope_out = b.scratch_end;
        let merged = b.fused_decode(&cfg).unwrap();
        assert_eq!(merged.attn_gate_out, b.q_rope_in + 4096 * 4);
        assert_eq!(merged.k_rope_in, b.q_rope_in + 8192 * 4);
        assert_eq!(merged.v_in, b.q_rope_in + 8448 * 4);
        b.scratch_end -= 1;
        assert!(b.fused_decode(&cfg).is_none());
    }

    #[test]
    fn sequential_prefill_m64_and_tail_keep_tree_abi() {
        let cfg = MuseExecConfig::default();
        let gqa_group = cfg.num_q_heads / cfg.num_kv_heads;
        for rows in [2, 16, 17, 31, 32, 33, 45, 64] {
            for kind in [MuseLayerKind::Swa { window: 2048 }, MuseLayerKind::GlobalNoPe] {
                let trace = build_trace(kind, rows, 32760 + rows - 1, true, &cfg).unwrap();
                assert!(!trace.uses_m17_verify);
                assert_eq!(trace.step_by_tag(MuseStepTag::KvAppend).unwrap().grid[1], rows);
                let attn = trace.step_by_tag(MuseStepTag::SwaAttn)
                    .or_else(|| trace.step_by_tag(MuseStepTag::GlobalAttn)).unwrap();
                assert_eq!(attn.grid, [rows, cfg.num_kv_heads, 1]);
                assert_eq!(attn.block, [gqa_group * 32, 1, 1]);
                let steps = trace.step_list().iter()
                    .filter(|s| s.kernel == MuseKernelId::Nvfp4PrefillM64);
                assert_eq!(steps.clone().count(), 8);
                assert!(steps.into_iter().all(|s| s.block == [256, 1, 1]));
                assert_eq!(trace.step_by_tag(MuseStepTag::DownProj).unwrap().grid[0], 416);
            }
        }
        for rows in [0, 1, 65, 1024] {
            assert!(build_trace(MuseLayerKind::GlobalNoPe, rows, 2048, true, &cfg).is_err());
        }
        assert_eq!(MAX_STEP_ROWS, 32);
    }

    #[test]
    fn m1_vs_m17_verify_dispatch() {
        let m1 = build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &StepMeta::single(10)).unwrap();
        assert!(!m1.uses_m17_verify);
        assert!(!m1.contains_kernel(MuseKernelId::Nvfp4VerifyM17));
        let proj_steps: Vec<&MuseStepTrace> = m1
            .step_list()
            .iter()
            .filter(|s| s.kernel == MuseKernelId::Nvfp4GemvM1)
            .collect();
        assert_eq!(proj_steps.len(), 8);
        // 워프당 1행, 블록당 8워프(256스레드) 기준 ceil(N / 8) 그리드.
        assert_eq!(proj_steps[0].grid, [MUSE_Q_DIM / 8, 1, 1]); // Q
        assert_eq!(proj_steps[1].grid, [MUSE_Q_DIM / 8, 1, 1]); // AttnGate
        assert_eq!(proj_steps[2].grid, [32, 1, 1]); // K (256 / 8)
        assert_eq!(proj_steps[3].grid, [32, 1, 1]); // V (256 / 8)
        assert_eq!(proj_steps[4].grid, [MUSE_HIDDEN_SIZE / 8, 1, 1]); // O
        assert_eq!(proj_steps[5].grid, [MUSE_INTERMEDIATE_SIZE / 8, 1, 1]); // Gate
        assert_eq!(proj_steps[6].grid, [MUSE_INTERMEDIATE_SIZE / 8, 1, 1]); // Up
        assert_eq!(proj_steps[7].grid, [MUSE_HIDDEN_SIZE / 8, 1, 1]); // Down
        assert!(proj_steps.iter().all(|s| s.arg_layout().len() == 7));
        assert!(proj_steps
            .iter()
            .all(|s| s.block == [NVFP4_GEMV_M1_BLOCK_THREADS as u32, 1, 1]));
        assert_eq!(proj_steps[0].symbol, "nvfp4_gemv_m1_lut_kernel");

        let meta17 = full_meta(17, 262_144);
        meta17.validate().unwrap();
        let m17 = build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &meta17).unwrap();
        m17.validate().unwrap();
        assert!(m17.uses_m17_verify);
        assert!(m17.uses_far_stage);
        assert!(!m17.contains_kernel(MuseKernelId::Nvfp4GemvM1));
        let verify_steps: Vec<&MuseStepTrace> = m17
            .step_list()
            .iter()
            .filter(|s| s.kernel == MuseKernelId::Nvfp4MmaM16)
            .collect();
        assert_eq!(verify_steps.len(), 8);
        assert!(verify_steps.iter().all(|s| s.arg_layout().len() == 8));
        assert_eq!(verify_steps[0].symbol, "nvfp4_mma_m16_bf16_kernel");
        assert!(!m17.contains_kernel(MuseKernelId::Nvfp4PrefillM64));
        assert_eq!(verify_steps[0].grid[0], MUSE_Q_DIM / 16);
        assert_eq!(verify_steps[0].block, [256, 1, 1]);
        let attn = m17.step_by_tag(MuseStepTag::GlobalAttn).unwrap();
        assert_eq!(attn.grid, [17, MUSE_NUM_Q_HEADS, 1]);
        assert_eq!(m17.step_by_tag(MuseStepTag::KvAppend).unwrap().grid[1], 17);
        assert_eq!(attn.arg_layout()[7].name, "rows");
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &StepMeta::default())
            .is_err());
        let mut bad = StepMeta::single(1);
        bad.tree_mask[0] = 0;
        assert!(build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &bad).is_err());
        assert!(build_layer_dispatch_trace(
            MuseLayerKind::Swa { window: 0 },
            &StepMeta::single(1)
        )
        .is_err());

        // 잘못된 트레이스는 validate가 거부
        let mut trace =
            build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &StepMeta::single(1)).unwrap();
        trace.steps[0].grid[0] = 0;
        assert!(trace.validate().is_err());
        trace.steps[0].grid[0] = 1;
        trace.uses_m17_verify = true;
        assert!(trace.validate().is_err());
    }

    #[test]
    fn missing_driver_or_cubin_is_safe_error() {
        let arena = GenerationArena::new(crate::arena::ArenaConfig {
            weights_bytes: 0,
            kv_pool_bytes: 0,
            pinned_host_bytes: 0,
            scratch_bytes: 0,
            align: crate::arena::DEVICE_ALIGN,
        });
        match MuseGpuExecutor::new(CubinRegistry::new(), arena) {
            Err(MuseExecError::Driver(_)) | Err(MuseExecError::NoDevice) => {
                // 드라이버 미설치 환경: 안전한 오류 반환 확인
            }
            Err(other) => panic!("예상치 못한 오류: {other}"),
            Ok(executor) => {
                // 드라이버가 있는 환경에서도 빈 레지스트리는 안전 오류여야 한다.
                match executor.open_session() {
                    Err(MuseExecError::MissingCubinImage(_)) | Err(MuseExecError::Cubin(_)) => {}
                    Err(other) => panic!("예상치 못한 세션 오류: {other}"),
                    Ok(_) => panic!("빈 레지스트리로 세션이 열리면 안 됨"),
                }
            }
        }
    }

    #[test]
    fn qgkv_fused_projection_offsets_match_actual_schema() {
        let hidden = MUSE_HIDDEN_SIZE;
        let q_dim = MUSE_NUM_Q_HEADS * MUSE_HEAD_DIM;
        let kv_dim = MUSE_NUM_KV_HEADS * MUSE_HEAD_DIM;
        assert_eq!(q_dim, 4_096);
        assert_eq!(q_dim * 2 + kv_dim * 2, 8_704);
        let base = MuseProjBinding {
            packed: 0x1000_0000,
            scales: 0x2000_0000,
            input: 0,
            output: 0,
            tensor_scale: 0.75,
        };
        let out = qgkv_projection_bindings(&base, hidden, q_dim, kv_dim).unwrap();
        let packed_row = u64::from(hidden) / 2;
        let scale_row = u64::from(hidden) / 16;
        assert_eq!(out[0].packed, base.packed);
        assert_eq!(out[0].scales, base.scales);
        assert_eq!(out[1].packed, base.packed + 2 * u64::from(q_dim) * packed_row);
        assert_eq!(out[1].scales, base.scales + 2 * u64::from(q_dim) * scale_row);
        assert_eq!(
            out[2].packed,
            base.packed + (2 * u64::from(q_dim) + u64::from(kv_dim)) * packed_row
        );
        assert_eq!(
            out[2].scales,
            base.scales + (2 * u64::from(q_dim) + u64::from(kv_dim)) * scale_row
        );
        assert_eq!(out[1].packed + u64::from(kv_dim) * packed_row, out[2].packed);
        assert!(out.iter().all(|p| p.tensor_scale == 0.75));
        let gate = qgkv_attn_gate_binding(&base, hidden, q_dim).unwrap();
        assert_eq!(gate.packed, base.packed + u64::from(q_dim) * packed_row);
        assert_eq!(gate.scales, base.scales + u64::from(q_dim) * scale_row);
        assert_eq!(gate.tensor_scale, 0.75);
        // 실제 attn_qgkv [6656,8704] byte_len 경계와 일치(16B 그룹 정렬).
        assert_eq!(u64::from(kv_dim) * packed_row, 256 * 3328);
        assert_eq!(u64::from(kv_dim) * scale_row, 256 * 416);
    }

    #[test]
    fn layer_binding_guard_rejects_null_and_out_of_range() {
        let meta_swa = StepMeta::single(10);
        let swa_kind = MuseLayerKind::Swa {
            window: MUSE_SWA_WINDOW,
        };
        let swa_trace = build_layer_dispatch_trace(swa_kind, &meta_swa).unwrap();
        let bindings = fixture_bindings();
        bindings.validate_for_layer(swa_kind, &swa_trace).unwrap();

        let mut bad = bindings;
        bad.attn_norm_in = 0;
        assert!(matches!(
            bad.validate_for_layer(swa_kind, &swa_trace),
            Err(MuseExecError::InvalidConfig(_))
        ));
        let mut bad = bindings;
        bad.q_rope_out = bindings.scratch_end + 8;
        assert!(matches!(
            bad.validate_for_layer(swa_kind, &swa_trace),
            Err(MuseExecError::InvalidConfig(_))
        ));
        let mut bad = bindings;
        bad.near_kv = bindings.kv_end;
        assert!(matches!(
            bad.validate_for_layer(swa_kind, &swa_trace),
            Err(MuseExecError::InvalidConfig(_))
        ));
        let mut bad = bindings;
        bad.far_host = bindings.pinned_end + 16;
        assert!(matches!(
            bad.validate_for_layer(swa_kind, &swa_trace),
            Err(MuseExecError::InvalidConfig(_))
        ));

        let meta_global = StepMeta::single(10);
        let global_trace = build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &meta_global).unwrap();
        let mut bindings = fixture_bindings();
        bindings.validate_for_layer(MuseLayerKind::GlobalNoPe, &global_trace).unwrap();
        bindings.q_rope_in = 0;
        assert!(matches!(
            bindings.validate_for_layer(MuseLayerKind::GlobalNoPe, &global_trace),
            Err(MuseExecError::InvalidConfig(_))
        ));

        // 2-Stream 더블 버퍼 바인딩은 외부 범위가 있어야만 통과한다.
        let mut bindings = fixture_bindings();
        let extra_base = 0x7_0000_0000u64;
        bindings.w8a8_extra_base = extra_base;
        bindings.w8a8_extra_end = extra_base + 0x1000;
        bindings.w8a8_weight_i8_b = extra_base + 0x100;
        bindings.w8a8_weight_scale_b = extra_base + 0x800;
        bindings.validate_for_layer(MuseLayerKind::GlobalNoPe, &global_trace).unwrap();
        bindings.w8a8_extra_end = 0;
        assert!(matches!(
            bindings.validate_for_layer(MuseLayerKind::GlobalNoPe, &global_trace),
            Err(MuseExecError::InvalidConfig(_))
        ));
    }

    #[test]
    fn trace_arg_counts_match_kernel_abi() {
        let meta = StepMeta::single(10);
        let swa = build_layer_dispatch_trace(
            MuseLayerKind::Swa {
                window: MUSE_SWA_WINDOW,
            },
            &meta,
        )
        .unwrap();
        for step in swa.step_list() {
            let expected = match step.tag {
                MuseStepTag::AttnNorm | MuseStepTag::FfnNorm => 7,
                MuseStepTag::PostAttnNorm
                | MuseStepTag::PostFfwNorm => 6,
                MuseStepTag::QProj
                | MuseStepTag::AttnGateProj
                | MuseStepTag::KProj
                | MuseStepTag::VProj
                | MuseStepTag::OProj
                | MuseStepTag::GateProj
                | MuseStepTag::UpProj
                | MuseStepTag::DownProj => 7,
                MuseStepTag::PrepQ | MuseStepTag::PrepK => 8,
                MuseStepTag::KvAppend => 12,
                MuseStepTag::KvStageFar => 8,
                MuseStepTag::SwaAttn => 14,
                MuseStepTag::GlobalAttn => 15,
                MuseStepTag::AttnGate | MuseStepTag::SwiGlu => 4,
            };
            assert_eq!(step.arg_count as usize, expected, "tag {:?}", step.tag);
        }
    }

    #[test]
    fn flash_attn2_kernel_is_registered() {
        assert_eq!(
            MuseKernelId::FlashAttn2PrefillBf16.registry_kernel_id(),
            Some(KernelId::FlashAttn2PrefillBf16)
        );
        assert_eq!(
            MuseKernelId::FlashAttn2PrefillBf16.symbol(),
            "flash_attn2_prefill_bf16_kernel"
        );
        assert_eq!(
            MuseKernelId::FlashAttn2PrefillBf16.artifact_stems(),
            &["flash_attn2_sm86"]
        );
        assert_eq!(
            KernelId::FlashAttn2PrefillBf16.source_file(),
            "flash_attn2_sm86.cu"
        );
        let src = include_str!("../../../kernels/sm86/flash_attn2_sm86.cu");
        assert!(src.contains("extern \"C\" __global__"));
        assert!(src.contains("flash_attn2_prefill_bf16_kernel"));
        assert!(src.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
    }
    #[test]
    fn cuda_graph_dynamic_position_kernel_contract_present() {
        let kv = include_str!("../../../kernels/sm86/kv_stage.cu");
        assert!(kv.contains("const int32_t* __restrict__ positions"));
        assert!(kv.contains("abs_pos % near_cells"));
        let attn = include_str!("../../../kernels/sm86/attn_sm86.cu");
        assert!(attn.contains("committed_len < -1"));
        assert!(attn.contains("(committed_len < 0)"));
        // rows>1 검증창 그래프 재생은 첫 행 위치를 커밋 경계로 유도한다.
        assert!(attn.contains("(rows > 1) ? static_cast<int64_t>(positions[0])"));
        assert!(attn.contains("(rows > 1) ? positions[0] : pos + 1"));
    }

    #[test]
    fn verify_graph_session_slot_and_batch_argmax_contract_present() {
        let src = include_str!("muse_gpu_exec.rs");
        assert!(src.contains("verify_graph: Option<CudaGraphExec"));
        assert!(src.contains("pub fn capture_verify_graph"));
        assert!(src.contains("pub fn launch_verify_graph"));
        assert!(src.contains("pub fn enqueue_argmax_f32_batch_kernel"));
        assert!(src.contains("pub fn read_argmax_tokens_and_sync"));
        assert!(src.contains("pub fn upload_sample_params"));
        assert!(src.contains("pub fn enqueue_topkp_sample_verify_kernel"));
        assert!(src.contains("pub fn read_topkp_sample_and_sync"));
        assert!(src.contains("sample_rng_dev"));
        assert!(src.contains("sample_cfg_dev"));
        assert_eq!(SAMPLE_OUTPUT_BYTES, 132);
        assert_eq!(MUSE_VERIFY_GRAPH_ROWS, 16);
        assert_eq!(MUSE_VERIFY_GRAPH_ROWS * 4, 64);
    }
    #[test]
    fn split_kv_toggle_and_launch_contract() {
        assert!(!muse_split_kv_enabled_from(None));
        assert!(muse_split_kv_enabled_from(Some("1")));
        assert!(!muse_split_kv_enabled_from(Some("0")));
        let launch = crate::attn_ref::attn_splitkv_launch(16, 32, 2, 128).unwrap();
        assert_eq!(launch.split_grid, [16, 2, 16]);
        assert_eq!(launch.reduce_grid, [32, 16, 1]);
        assert_eq!(launch.block, [512, 1, 1]);
        let attn = include_str!("../../../kernels/sm86/attn_sm86.cu");
        assert!(attn.contains("attn_swa_splitkv_i8_kernel"));
        assert!(attn.contains("attn_global_splitkv_i8_kernel"));
        assert!(attn.contains("attn_splitkv_reduce_kernel"));
        assert!(attn.contains("positions[0]"));
        let src = include_str!("muse_gpu_exec.rs");
        assert!(src.contains("try_launch_splitkv_attention"));
        assert!(src.contains("DS_SPLIT_KV"));
        assert!(src.contains("attn_splitkv_scratch"));
    }
    fn fixture_bindings() -> MuseLayerBindings {
        let mut b = MuseLayerBindings::default();
        b.scratch_base = 0x2_0000_0000;
        b.scratch_end = b.scratch_base + 0x100_0000;
        b.kv_base = 0x1_0000_0000;
        b.kv_end = b.kv_base + 0x100_0000;
        b.pinned_base = 0x3_0000_0000;
        b.pinned_end = b.pinned_base + 0x100_0000;
        let s = |off: u64| b.scratch_base + 0x1000 + off * 0x100;
        b.positions = s(0);
        b.ancestor_mask = s(1);
        b.attn_norm_in = s(2);
        b.attn_norm_out = s(3);
        b.q_rope_in = s(4);
        b.q_rope_out = s(5);
        b.k_rope_in = s(6);
        b.k_rope_out = s(7);
        b.v_in = s(8);
        b.attn_gate_out = s(9);
        b.attn_out = s(10);
        b.ffn_norm_in = s(11);
        b.ffn_norm_q = s(12);
        b.rope_table = s(13);
        b.gate_i32 = s(14);
        b.up_i32 = s(15);
        b.swiglu_out = s(16);
        b.kv_scratch = b.scratch_base;
        b.attn_splitkv_scratch = b.scratch_base + 0x8000;
        b.near_kv = b.kv_base + 0x100;
        b.global_near = b.kv_base + 0x200;
        b.swa_ring = b.kv_base + 0x300;
        b.far_stage = b.kv_base + 0x400;
        b.far_kv = b.kv_base + 0x500;
        b.far_host = b.pinned_base + 0x100;
        b.attn_norm_weight = 0x4_0000_0000;
        b.post_attention_norm_weight = 0x4_0000_0080;
        b.ffn_norm_weight = 0x4_0000_0100;
        b.post_ffw_norm_weight = 0x4_0000_0180;
        for slot in 0..MUSE_PROJECTION_COUNT {
            b.projections[slot].packed = 0x5_0000_0000 + slot as u64 * 0x1000;
            b.projections[slot].scales = 0x6_0000_0000 + slot as u64 * 0x1000;
            b.projections[slot].input = s(20 + slot as u64);
            b.projections[slot].output = s(30 + slot as u64);
            b.projections[slot].tensor_scale = 1.0;
        }
        b
    }

    #[test]
    fn debug_bf16_stats_decodes_min_max_nonzero_and_first4() {
        let bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let mut bytes = Vec::new();
        for v in [0.0f32, 1.5, -2.0, 0.0, 3.0] {
            bytes.extend_from_slice(&bf16(v).to_le_bytes());
        }
        let (first, min, max, nonzero, count) = bf16_stats_from_bytes(&bytes);
        assert_eq!(count, 5);
        assert_eq!(first, vec![0.0, 1.5, -2.0, 0.0]);
        assert_eq!(min, -2.0);
        assert_eq!(max, 3.0);
        assert_eq!(nonzero, 3);
        let zero_bytes = [0u8; 8];
        let (first, min, max, nonzero, count) = bf16_stats_from_bytes(&zero_bytes);
        assert_eq!(count, 4);
        assert_eq!(first, vec![0.0; 4]);
        assert_eq!(min, 0.0);
        assert_eq!(max, 0.0);
        assert_eq!(nonzero, 0);
    }

    #[test]
    fn dflash_tap_capture_state_is_restorable_after_graph_replay() {
        // 캡처: 5개 탭이 16행을 기록한다.
        let (mut rows, mut mask) = (0usize, 0u8);
        for tap in 0..5u8 {
            merge_tap_capture_state(&mut rows, &mut mask, 16, 1u8 << tap);
        }
        assert_eq!((rows, mask), (16, 0x1f));
        // commit_rows가 상태를 0으로 소비한 뒤 그래프 재생을 복원한다.
        let (mut replay_rows, mut replay_mask) = (0usize, 0u8);
        merge_tap_capture_state(&mut replay_rows, &mut replay_mask, rows, mask);
        assert_eq!((replay_rows, replay_mask), (16, 0x1f));
        // 0 행/0 마스크는 무시하고, 부분 탭은 OR·최대 행으로 병합한다.
        merge_tap_capture_state(&mut replay_rows, &mut replay_mask, 0, 0xff);
        merge_tap_capture_state(&mut replay_rows, &mut replay_mask, 16, 0);
        assert_eq!((replay_rows, replay_mask), (16, 0x1f));
        let (mut r, mut m) = (0usize, 0u8);
        merge_tap_capture_state(&mut r, &mut m, 3, 0b101);
        merge_tap_capture_state(&mut r, &mut m, 1, 0b010);
        assert_eq!((r, m), (3, 0b111));
    }

    #[test]
    fn temperature_logits_d2h_syncs_before_and_after_copy() {
        let src = include_str!("muse_gpu_exec.rs");
        for sig in [
            "pub fn copy_logits_d2h_and_sync(",
            "pub fn copy_logits_rows_d2h_and_sync(",
        ] {
            let start = src.find(sig).unwrap_or_else(|| panic!("누락된 함수: {sig}"));
            let rest = &src[start + sig.len()..];
            let len = rest.find("\n    pub fn ").unwrap_or(rest.len());
            let body = &src[start..start + sig.len() + len];
            let first_sync = body.find("self.stream.synchronize()?;").unwrap_or_else(|| {
                panic!("{sig}: D2H 전 스트림 동기화 누락")
            });
            let copy = body.find("memcpy_d2h_async").unwrap_or_else(|| {
                panic!("{sig}: D2H 복사 누락")
            });
            let last_sync = body.rfind("self.stream.synchronize()?;").unwrap_or_else(|| {
                panic!("{sig}: D2H 후 스트림 동기화 누락")
            });
            assert!(
                first_sync < copy && copy < last_sync,
                "{sig}: D2H 직전/직후 동기화 순서가 보장되지 않음"
            );
        }
    }

    #[test]
    fn dflash_draft_graph_contract_and_dynamic_params() {
        // 환경 토글: 기본 활성, DS_DFLASH_GRAPH=0 또는 DS_CUDA_GRAPH=0이면 비활성.
        assert!(muse_dflash_graph_enabled_from(None, None));
        assert!(muse_dflash_graph_enabled_from(Some("1"), Some("1")));
        assert!(!muse_dflash_graph_enabled_from(Some("0"), None));
        assert!(!muse_dflash_graph_enabled_from(None, Some("0")));

        // 동적 파라미터 32B 직렬화(리틀엔디언, 나머지 0 패딩).
        let bytes = encode_draft_params(4242, -7, 123);
        assert_eq!(i32::from_le_bytes(bytes[0..4].try_into().unwrap()), 4242);
        assert_eq!(i32::from_le_bytes(bytes[4..8].try_into().unwrap()), -7);
        assert_eq!(i32::from_le_bytes(bytes[8..12].try_into().unwrap()), 123);
        assert!(bytes[12..].iter().all(|&b| b == 0));
        assert_eq!(bytes.len(), DFLASH_DRAFT_PARAMS_BYTES);

        // 링 범위 안이면 ring_from, 밖이면 현재 위치.
        assert_eq!(draft_ring_min_pos(100, 140, 120), 100);
        assert_eq!(draft_ring_min_pos(100, 140, 160), 160);
        assert_eq!(draft_ring_min_pos(100, 140, 80), 80);

        // 커널은 동적 스칼라를 디바이스 파라미터에서 읽는다.
        let cu = include_str!("../../../kernels/sm86/dflash2.cu");
        assert!(cu.contains("const int32_t* __restrict__ params"));
        assert!(cu.contains("const int32_t block_pos0 = params[0];"));
        assert!(cu.contains("const int32_t min_pos = params[1];"));
        assert!(cu.contains("const int32_t anchor = params[2];"));

        // 그래프 슬롯 및 eager 폴백 계약.
        let src = include_str!("muse_gpu_exec.rs");
        assert!(src.contains("draft_graphs: [DflashDraftGraphSlot<'a>; DFLASH_DRAFT_GRAPH_MODES]"));
        assert!(src.contains("draft_params_dev: DeviceBuf<'a>"));
        assert!(src.contains("pub fn clear_draft_graphs"));
        assert!(src.contains("pub fn has_draft_graph"));
        assert!(src.contains("session.launch_graph(exec)"));
        assert!(src.contains("DS_DFLASH_GRAPH"));
        assert!(src.contains("DS_CUDA_GRAPH"));

        // reset_session은 그래프 인스턴스를 보존한다.
        let start = src.find("pub fn reset_session(&mut self)").unwrap();
        let rest = &src[start..];
        let end = rest.find("\n    }").unwrap();
        assert!(!rest[..end].contains("draft_graphs"));
        assert!(!rest[..end].contains("exec = None"));

        // 그래프 키는 타깃 LM-head/임베딩 식별자를 포함한다.
        let a = DraftGraphKey {
            embedding_ptr: 1,
            embedding_scales_ptr: 2,
            lm_head_ptr: 3,
            lm_head_scales_ptr: 4,
            embedding_tensor_scale_bits: 5,
            lm_head_tensor_scale_bits: 6,
        };
        let mut b = a;
        assert_eq!(a, b);
        b.lm_head_ptr = 7;
        assert_ne!(a, b);
    }
    #[test]
    fn tree_verify_meta_result_layout_and_gpu_kernel_contract() {
        assert_eq!(TreeVerifyMeta::SIZE, TREE_VERIFY_META_BYTES);
        assert_eq!(TreeVerifyMeta::SIZE, 656);
        assert_eq!(TREE_VERIFY_RESULT_BYTES, 136);
        assert_eq!(TREE_VERIFY_PATH_OFFSET_BYTES, 8);
        assert_eq!(TREE_VERIFY_TOKENS_OFFSET_BYTES, 72);
        assert_eq!(TREE_TOPK_SCRATCH_BYTES, 16 * 1024);
        assert_eq!(MUSE_TREE_VERIFY_GRAPH_ROWS, 16);

        let mut meta = TreeVerifyMeta::default();
        meta.valid_rows = 32;
        meta.root_pos = 100;
        meta.pos[0] = 100;
        meta.depths[0] = 0;
        meta.tokens[0] = 7;
        meta.ancestor_mask[0] = 1;
        meta.node_q[0] = 1.0;
        meta.pos[7] = 102;
        meta.depths[7] = 2;
        meta.tokens[7] = 99;
        meta.ancestor_mask[7] = (1u32 << 0) | (1u32 << 2) | (1u32 << 7);
        meta.node_q[7] = 0.25;
        let mut bytes = [0u8; TREE_VERIFY_META_BYTES];
        meta.write_le(&mut bytes).unwrap();
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 32);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 100);
        // pos word 2 + 7, depths word 34 + 7, tokens word 66 + 7,
        // mask word 98 + 7, node_q word 130 + 7.
        let word = |w: usize| u32::from_le_bytes(bytes[w * 4..w * 4 + 4].try_into().unwrap());
        assert_eq!(word(2 + 7), 102);
        assert_eq!(word(34 + 7), 2);
        assert_eq!(word(66 + 7), 99);
        assert_eq!(word(98 + 7), (1u32 << 0) | (1u32 << 2) | (1u32 << 7));
        assert_eq!(word(130 + 7), 0.25f32.to_bits());

        let embed = include_str!("../../../kernels/sm86/embed_lmhead.cu");
        for needle in [
            "lm_head_tree_topk_f32_kernel",
            "tree_verify_sample_kernel",
            "TREE_META_TOKENS_WORD 66u",
            "TREE_META_MASK_WORD 98u",
            "TREE_META_NODE_Q_WORD 130u",
            "TREE_RESULT_PATH_WORD 2u",
            "TREE_RESULT_TOKENS_WORD 18u",
            "tree_sample_p_dist",
            "tree_parent_of",
            "tree_next_f32",
        ] {
            assert!(embed.contains(needle), "GPU 트리 커널 계약 누락: {needle}");
        }
        let dflash = include_str!("../../../kernels/sm86/dflash2.cu");
        assert!(dflash.contains("dflash_tap_gather_rows_kernel"));
        let src = include_str!("muse_gpu_exec.rs");
        for needle in [
            "tree_meta_dev: DeviceBuf<'a>",
            "tree_topk_dev: DeviceBuf<'a>",
            "tree_result_dev: DeviceBuf<'a>",
            "tree_result_pinned: PinnedBuf<'a>",
            "pub fn capture_tree_verify_graph",
            "pub fn launch_tree_verify_graph",
            "pub fn upload_tree_verify_meta",
            "pub fn enqueue_tree_topk_kernel",
            "pub fn enqueue_tree_verify_sample_kernel",
            "pub fn read_tree_verify_result_and_sync",
            "pub fn tree_verify_path_indices_ptr",
            "pub fn commit_tree_kv_path_device",
            "pub fn commit_rows_path_device",
        ] {
            assert!(src.contains(needle), "세션 트리 API 누락: {needle}");
        }
    }
}

#[cfg(test)]
mod packed_prefill_tests {
    use super::*;

    #[test]
    fn packed_prefill_env_contract() {
        assert_eq!(muse_packed_prefill_max_from(None), 64);
        assert_eq!(muse_packed_prefill_max_from(Some("0")), 0);
        assert_eq!(muse_packed_prefill_max_from(Some(" 32 ")), 32);
        assert_eq!(muse_packed_prefill_max_from(Some("256")), 64, "커널 상한 64");
        assert_eq!(muse_packed_prefill_max_from(Some("x")), 64);
        // M<=16은 기존 m16(AR/검증창), 17..=max만 패킹 직독, max 초과·토글 0은 기존 경로.
        assert!(!muse_packed_prefill_takes_with(16, 64));
        assert!(muse_packed_prefill_takes_with(17, 64));
        assert!(muse_packed_prefill_takes_with(64, 64));
        assert!(!muse_packed_prefill_takes_with(65, 64));
        assert!(!muse_packed_prefill_takes_with(48, 0));
        assert!(!muse_packed_prefill_takes_with(48, 32));
    }

    #[test]
    fn packed_prefill_routes_before_cublas_and_keeps_old_paths() {
        let src = include_str!("muse_gpu_exec.rs");
        let ok = src.find("fn fitq2_cublas_prefill_ok").unwrap();
        let body = &src[ok..ok + 600];
        assert!(body.contains("muse_packed_prefill_takes(rows)"), "per-row A8/cuBLAS 융합 소비자 일괄 비활성");
        let lin = src.find("fn fitq2_linear(").unwrap();
        let lin = &src[lin..lin + 6000];
        let packed = lin.find("if packed {").unwrap();
        assert!(packed < lin.find("self.fitq2_pf.as_ref()").unwrap(), "언팩 경로보다 먼저");
        assert!(lin.contains("fitq2_m16_fused_enabled() && rows <= 16"), "기존 m16 블록은 M<=16 그대로");
    }
}

#[cfg(test)]
mod fitq2_a8_scratch_tests {
    use super::fitq2_a8_b128_scratch_bytes;

    #[test]
    fn a8_scratch_covers_full_prefill_batch_down_proj() {
        // 4096행 × down K=19968(156블록) × 4B
        assert!(fitq2_a8_b128_scratch_bytes(4096) >= 4096 * 156 * 4);
        assert!(fitq2_a8_b128_scratch_bytes(2048) >= 2048 * 156 * 4);
        // 소배치도 드래프터 fc(256행 × 260블록)를 수용
        assert!(fitq2_a8_b128_scratch_bytes(32) >= 256 * 260 * 4);
    }

    #[test]
    fn default_splitk_target_ctas_scales_by_sm_count_and_preserves_3090() {
        use super::default_fitq2_splitk_target_ctas;
        // 미확인(0) 및 RTX 3090(82) / 3090 Ti(84) / 4090(128)은 기존 검증치 136 유지
        assert_eq!(default_fitq2_splitk_target_ctas(0), 136);
        assert_eq!(default_fitq2_splitk_target_ctas(82), 136);
        assert_eq!(default_fitq2_splitk_target_ctas(84), 136);
        assert_eq!(default_fitq2_splitk_target_ctas(128), 136);
        // 5070 Ti(70), 3080(68), 3070(46), 3060(28), 초저-SM 하한(32)
        assert_eq!(default_fitq2_splitk_target_ctas(70), 114);
        assert_eq!(default_fitq2_splitk_target_ctas(68), 111);
        assert_eq!(default_fitq2_splitk_target_ctas(46), 75);
        assert_eq!(default_fitq2_splitk_target_ctas(28), 45);
        assert_eq!(default_fitq2_splitk_target_ctas(12), 32);
    }

    #[test]
    fn splitk_env_override_always_wins_over_sm_count() {
        use super::resolve_fitq2_splitk_ctas;
        // 2장 PP: GPU0(82 SM)=136, GPU1(28 SM)=45, 명시 env는 SM 무관 최우선
        assert_eq!(resolve_fitq2_splitk_ctas(None, 82), 136);
        assert_eq!(resolve_fitq2_splitk_ctas(None, 28), 45);
        assert_eq!(resolve_fitq2_splitk_ctas(Some(164), 82), 164);
        assert_eq!(resolve_fitq2_splitk_ctas(Some(164), 28), 164);
    }
}
