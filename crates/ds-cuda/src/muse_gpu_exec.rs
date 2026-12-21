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
use crate::cublaslt_w8a8::CublasLtW8A8;
use crate::attn_ref::{
    attn_global_nope_i8_launch, attn_splitkv_launch, attn_swa_decode_i8_launch,
    flash_attn2_prefill_bf16_launch, FlashAttn2PrefillConfig, GlobalNopeConfig, SwaDecodeConfig,
    ATTN_MAX_HEAD_DIM, ATTN_SPLITKV_MIN_KV_LEN, ATTN_SPLITKV_SCRATCH_BYTES,
};
use crate::cubin_registry::{
    parse_build_manifest, validate_cubin, CubinError, CubinRegistry, KernelId,
};
use crate::fitq_weights::{FitqDrafterWeights, FitqProjBinding, FitqVramWeights};
use crate::dflash_weights::{
    DflashNvFp4Binding, DflashScratchLayout, DflashVramWeights,
    DFLASH_CAPTURE_ROWS, DFLASH_MAX_ROWS, DFLASH_RMS_EPS, DFLASH_ROPE_THETA,
    DFLASH_SLIDING_WINDOW, DFLASH_TARGET_LAYERS,
};
use crate::muse_weights::{MuseVramWeights, MUSE_VOCAB_SIZE, MUSE_VRAM_BUDGET_BYTES};
use crate::driver::{
    CudaDriver, CudaError, CudaEvent, CudaGraphExec, CudaModule, CudaResult, CudaStream,
    DeviceBuf, PinnedBuf, StreamCaptureMode, CUcontext, CU_STREAM_NON_BLOCKING,
};
use crate::embed_ref::{
    argmax_f32_batch_launch, lm_head_gemv_nvfp4_f32_launch, sample_topkp_bitset_bytes,
    sample_topkp_verify_launch, token_embd_lookup_nvfp4_launch, topkp_finalize_launch,
    DRAFT_Q_BUFFER_BYTES, SAMPLE_ACCEPTED_COUNT_SLOT, SAMPLE_OUTPUT_BYTES,
    SAMPLE_TOPK_BLOCK_THREADS, SAMPLE_TOPK_MAX_K, SAMPLE_TOPK_MAX_ROWS,
};
use crate::gemv_ref::{
    NVFP4_GEMV_M1_BLOCK_THREADS, NVFP4_GEMV_M1_SHARED_BYTES, NVFP4_GEMV_M1_WARPS_PER_BLOCK,
    NVFP4_MMA_M16_MAX_ROWS,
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
/// 순차 프리필 최대 배치 행 수(W8A8 1회 호출 포화용).
/// 레거시 NVFP4 프리필 커널은 64행까지만 지원하므로 `MUSE_LEGACY_PREFILL_ROWS`로 분리한다.
pub const MUSE_PREFILL_BATCH_ROWS: u32 = 2048;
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
pub const MAX_KERNEL_ARGS: usize = 16;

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
    /// cuBLASLt W8A8 GEMM 오류.
    Cublas(crate::cublaslt_w8a8::CublasLtError),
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
            Self::Cublas(err) => write!(f, "cuBLASLt W8A8 오류: {err}"),
            Self::Dflash(err) => write!(f, "DFlash2 드래프터 오류: {err}"),
        }
    }
}

impl std::error::Error for MuseExecError {}

impl From<crate::cublaslt_w8a8::CublasLtError> for MuseExecError {
    fn from(err: crate::cublaslt_w8a8::CublasLtError) -> Self {
        Self::Cublas(err)
    }
}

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
            | Self::W8A8Projection
            | Self::SwiGluI8DequantRowwise => None,
            Self::Nvfp4GemvM1 | Self::Nvfp4VerifyM17 | Self::Nvfp4PrefillM64 => None,
            Self::Nvfp4MmaM16 => Some(KernelId::Nvfp4MmaM16Bf16),
            Self::Nvfp4MmaM16Softcap => Some(KernelId::Nvfp4MmaM16Bf16Softcap),
            Self::Nvfp4MmaM32 | Self::Nvfp4MmaM32Softcap => None,
            Self::QkPrep => None,
            Self::KvAppendInt8 => Some(KernelId::KvAppendInt8),
            Self::KvStageFar2d => Some(KernelId::KvStageFar2d),
            Self::AttnSwaDecodeI8 | Self::AttnGlobalNopeI8 => None,
            Self::FlashAttn2PrefillBf16 => Some(KernelId::FlashAttn2PrefillBf16),
            Self::SwiGluI8Dequant => Some(KernelId::SwiGluI8Dequant),
            Self::TokenEmbdLookupNvfp4 => Some(KernelId::TokenEmbdLookupNvfp4),
            Self::LmHeadGemvNvfp4F32 => Some(KernelId::LmHeadGemvNvfp4F32),
            Self::ArgmaxF32 => Some(KernelId::ArgmaxF32),
            Self::SampleTopkpF32 => Some(KernelId::LmHeadSampleTopkpF32),
            Self::TopkpFinalize => Some(KernelId::LmHeadTopkpFinalize),
            Self::RmsNormBf16Centered
            | Self::ResidualAddRmsNormBf16
            | Self::SwiGluBf16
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
            Self::SwiGluI8Dequant | Self::SwiGluI8DequantRowwise => &["swiglu_nvfp4"],
            Self::TokenEmbdLookupNvfp4
            | Self::LmHeadGemvNvfp4F32
            | Self::ArgmaxF32
            | Self::SampleTopkpF32
            | Self::TopkpFinalize => &["embed_lmhead"],
            Self::RmsNormBf16Centered | Self::ResidualAddRmsNormBf16 => &["rmsnorm_rope"],
            Self::SwiGluBf16 | Self::AttnGateBf16 => &["swiglu_nvfp4"],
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
    build_trace_mode(kind, rows, max_pos, prefill, false, cfg)
}

/// W8A8 cuBLASLt 프리필 1레이어 트레이스를 생성·검증한다.
pub fn build_w8a8_prefill_trace(
    kind: MuseLayerKind,
    rows: u32,
    max_pos: u32,
    cfg: &MuseExecConfig,
) -> Result<MuseLayerDispatchTrace, MuseExecError> {
    build_trace_mode(kind, rows, max_pos, true, true, cfg)
}

fn build_trace_mode(
    kind: MuseLayerKind,
    rows: u32,
    max_pos: u32,
    prefill: bool,
    w8a8: bool,
    cfg: &MuseExecConfig,
) -> Result<MuseLayerDispatchTrace, MuseExecError> {
    if prefill && (!(2..=MUSE_PREFILL_BATCH_ROWS).contains(&rows) || cfg.head_dim != 128) {
        return Err(MuseExecError::InvalidConfig("순차 프리필 형상 오류".into()));
    }
    if prefill && !w8a8 && rows > MUSE_LEGACY_PREFILL_ROWS {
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
                } else if rows == 1 && cfg.head_dim == 128 {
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
                } else if rows == 1 && cfg.head_dim == 128 {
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
            ("far_kv", self.far_kv),
            ("swa_ring", self.swa_ring),
            ("global_near", self.global_near),
            ("far_stage", self.far_stage),
        ] {
            check_range(name, ptr, self.kv_base, self.kv_end)?;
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
                    require("far_kv", self.far_kv)?;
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
        let driver = CudaDriver::load()?;
        Self::from_driver(driver, registry, arena)
    }

    /// 이미 로드된 [`CudaDriver`]로 실행기를 구성한다.
    pub fn from_driver(
        driver: CudaDriver,
        registry: CubinRegistry,
        arena: GenerationArena,
    ) -> Result<Self, MuseExecError> {
        driver.init()?;
        if driver.device_count()? == 0 {
            return Err(MuseExecError::NoDevice);
        }
        let device = driver.device(0)?;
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
    gemv: CudaModule<'a>,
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
            swiglu: load_module(driver, registry, MuseKernelId::SwiGluI8Dequant)?,
            kv: load_module(driver, registry, MuseKernelId::KvAppendInt8)?,
            attention: load_module(driver, registry, MuseKernelId::AttnSwaDecodeI8)?,
            flash_attn2: load_module(driver, registry, MuseKernelId::FlashAttn2PrefillBf16)?,
            gemv: load_module(driver, registry, MuseKernelId::Nvfp4GemvM1)?,
            embed_lmhead: load_module(driver, registry, MuseKernelId::TokenEmbdLookupNvfp4)?,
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
            "swiglu_i8_dequant_kernel",
            "swiglu_i8_dequant_rowwise_kernel",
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
        ] {
            let _ = self.kv.function(sym)?;
        }
        for sym in [
            "attn_swa_decode_i8_kernel",
            "attn_global_nope_i8_kernel",
            "attn_swa_splitkv_i8_kernel",
            "attn_global_splitkv_i8_kernel",
            "attn_splitkv_reduce_kernel",
        ] {
            let _ = self.attention.function(sym)?;
        }
        for sym in [
            "nvfp4_gemv_m1_lut_kernel",
            "nvfp4_verify_m17_lut_kernel",
            "nvfp4_prefill_m64_kernel",
            "nvfp4_prefill_m16_n32_kernel",
            "nvfp4_lm_head_m64_softcap_kernel",
            "nvfp4_lm_head_m16_n32_softcap_kernel",
            "nvfp4_mma_m16_bf16_kernel",
            "nvfp4_mma_m16_bf16_softcap_kernel",
            "nvfp4_mma_m16_n64_bf16_kernel",
            "nvfp4_mma_m16_n64_bf16_softcap_kernel",
            "nvfp4_mma_m16_n64_dual_bf16_kernel",
            "nvfp4_mma_m16_n64_qgkv_bf16_kernel",
            "nvfp4_mma_m32_n64_bf16_kernel",
            "nvfp4_mma_m32_n64_bf16_softcap_kernel",
            "nvfp4_zero_f32_kernel",
        ] {
            let _ = self.gemv.function(sym)?;
        }
        for sym in [
            "token_embd_lookup_nvfp4_kernel",
            "lm_head_gemv_nvfp4_f32_kernel",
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
            "fitq_plain8_mma_kernel",
            "fitq_i8_row_sum_kernel",
            "fitq_fast_quant_i8_kernel",
            "fitq_fast_rmsnorm_quant_i8_kernel",
            "fitq_fast_swiglu_quant_i8_kernel",
            "fitq_fast_fht4096_quant_i8_kernel",
            "fitq_fast_rmsnorm_quant_f32in_kernel",
            "fitq_fast_swiglu_quant_f32in_kernel",
        ] {
            let _ = self.fitq.function(sym)?;
        }
        let _ = self.rmsnorm.function("bf16_to_f32_kernel")?;
        for sym in [
            "dflash_rmsnorm_kernel",
            "dflash_f32_to_bf16_kernel",
            "dflash_add_f32_kernel",
            "dflash_dyn_conv2_kernel",
            "dflash_embed_rows_kernel",
            "dflash_q_prepare_kernel",
            "dflash_kv_prepare_kernel",
            "dflash_attn_kernel",
            "dflash_selector_topk_kernel",
            "dflash_selector_path_kernel",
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
            | MuseKernelId::W8A8Projection => &self.gemv,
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
    let runtime_manifest = std::env::var("DS_SM86_CUBIN_MANIFEST").ok();
    let manifests = [Some(crate::BUILD_MANIFEST), runtime_manifest.as_deref()];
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
    let bytes = manifest_image(&[stem])
        .ok_or_else(|| MuseExecError::MissingCubinImage(stem.to_string()))?;
    validate_cubin(&bytes)?;
    Ok(driver.module_load_data(&bytes)?)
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

/// W8A8 투영 1개의 GEMM 스펙(변환 타깃 슬롯과 GEMM 입력 포함).
#[derive(Debug, Clone, Copy)]
struct W8A8ProjSpec {
    packed: u64,
    scales: u64,
    n_rows: usize,
    k: usize,
    out_i32: u64,
    weight_i8: u64,
    weight_scale: u64,
    slot: usize,
}

/// 게이트 뒤의 O와 SWA의 Down은 토큰별 INT8 반올림 잔차도 같은 GEMM에 넣는다.
/// Global Down까지 확장하면 3090 프리필 처리량이 기준의 95% 아래로 떨어진다.
fn w8a8_gemm_rows(kind: MuseLayerKind, tag: MuseStepTag, padded_rows: usize) -> usize {
    match (kind, tag) {
        (_, MuseStepTag::OProj) | (MuseLayerKind::Swa { .. }, MuseStepTag::DownProj) => {
            2 * padded_rows
        }
        _ => padded_rows,
    }
}

/// 5개 투영을 더블 버퍼 2슬롯에 교대 배치한다(Q/O/Gate/Up/Down → 0/1/0/1/0).
fn w8a8_projection_slot(tag: MuseStepTag) -> Option<usize> {
    match tag {
        MuseStepTag::QProj | MuseStepTag::GateProj | MuseStepTag::DownProj => Some(0),
        MuseStepTag::OProj | MuseStepTag::UpProj => Some(1),
        _ => None,
    }
}

/// 현재 투영 다음에 변환을 프리페치할 투영 태그.
fn w8a8_next_projection_tag(tag: MuseStepTag) -> Option<MuseStepTag> {
    match tag {
        MuseStepTag::QProj => Some(MuseStepTag::OProj),
        MuseStepTag::OProj => Some(MuseStepTag::GateProj),
        MuseStepTag::GateProj => Some(MuseStepTag::UpProj),
        MuseStepTag::UpProj => Some(MuseStepTag::DownProj),
        _ => None,
    }
}

/// CUDA 스트림 + 로드된 커널 모듈을 보유한 Muse GPU 세션.
/// FITQ LM-head 실행 상태(세션 선할당 스크래치 포함).
pub struct FitqLmState<'a> {
    pub head: FitqProjBinding,
    a_i8: DeviceBuf<'a>,
    amax: DeviceBuf<'a>,
    sum_a: DeviceBuf<'a>,
}

pub struct MuseGpuSession<'a> {
    driver: &'a CudaDriver,
    context: usize,
    stream: CudaStream<'a>,
    /// W8A8 2-Stream 겹치기용 보조 컨버트 스트림.
    convert_stream: CudaStream<'a>,
    /// 더블 버퍼 슬롯별 이벤트(convert 완료·슬롯 해제 교대).
    w8a8_events: [CudaEvent<'a>; 2],
    modules: MuseModules<'a>,
    /// cuBLASLt W8A8 INT8 GEMM 래퍼(라이브러리 미가용 환경에서는 `None`).
    /// 배치 프리필 가속 가능 여부를 판정하는 기반이며, 미가용 시 M=1 폴백한다.
    w8a8: Option<CublasLtW8A8>,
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
    /// Near KV M=32 DDTree 검증창 전용 CUDA Graph 실행 핸들(재캡처 0회).
    tree_verify_graph: Option<CudaGraphExec<'a>>,
    /// cuBLAS BF16 Strided-Batched GEMM 래퍼(프리필 어텐션 Tensor Core용).
    cublas_bf16: Option<CublasBf16>,
    /// FITQ 가중치 모드 여부.
    fitq_mode: bool,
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
}

// SAFETY: 세션은 소유권이 하나뿐이고 모든 드라이버 호출 전에 `launch_layer`/`synchronize`가
// 실행 스레드에 Primary Context를 바인딩한다. 동시 호출은 `&self` 공유 없이 소유 이동으로만 가능하다.
unsafe impl Send for MuseGpuSession<'_> {}

impl<'a> MuseGpuSession<'a> {
    /// 실행기에서 스트림을 생성하고 커널 모듈을 로드한다.
    pub fn new(executor: &'a MuseGpuExecutor) -> Result<Self, MuseExecError> {
        executor.ensure_context()?;
        let stream = executor.driver.stream_create(CU_STREAM_NON_BLOCKING)?;
        let convert_stream = executor.driver.stream_create(CU_STREAM_NON_BLOCKING)?;
        let event_a = executor.driver.event_create(0)?;
        let event_b = executor.driver.event_create(0)?;
        let modules = MuseModules::load(&executor.driver, &executor.registry)?;
        let w8a8 = CublasLtW8A8::load().ok();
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
        Ok(Self {
            driver: &executor.driver,
            context: executor.context,
            stream,
            convert_stream,
            w8a8_events: [event_a, event_b],
            modules,
            w8a8,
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
            tree_verify_graph: None,
            cublas_bf16,
            fitq_mode: false,
            fitq_lm: None,
            fitq_embed_tmp: None,
            fitq_ones_bf16: None,
            fitq_splitws_ws: None,
            fitq_splitws_counters: None,
            fitq_splitws_tiles: 0,
            fitq_splitws_splits: 0,
        })
    }

    /// FITQ 모드 활성화 및 LM-head 바인딩/스크래치 선할당.
    pub fn configure_fitq(&mut self, head: FitqProjBinding) -> Result<(), MuseExecError> {
        let max_rows = MAX_STEP_ROWS.max(MUSE_LEGACY_PREFILL_ROWS as usize);
        let a_len = max_rows * MUSE_HIDDEN_SIZE as usize + 256;
        let scalar_len = max_rows * 4 + 64;
        let embed_len = MUSE_LEGACY_PREFILL_ROWS as usize * MUSE_HIDDEN_SIZE as usize * 2;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.fitq_lm = Some(FitqLmState {
            head,
            a_i8: self.driver.mem_alloc(a_len)?,
            amax: self.driver.mem_alloc(scalar_len)?,
            sum_a: self.driver.mem_alloc(scalar_len)?,
        });
        self.fitq_embed_tmp = Some(self.driver.mem_alloc(embed_len)?);
        let ones = self.driver.mem_alloc(MUSE_HIDDEN_SIZE as usize * 2)?;
        let mut one_bytes = Vec::with_capacity(MUSE_HIDDEN_SIZE as usize * 2);
        for _ in 0..MUSE_HIDDEN_SIZE {
            one_bytes.extend_from_slice(&0x3F80u16.to_le_bytes());
        }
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
        self.driver
            .memcpy_h2d_async(&ones, &one_bytes, &self.stream)?;
        self.stream.synchronize()?;
        self.fitq_ones_bf16 = Some(ones);
        self.fitq_splitws_ws = Some(ws);
        self.fitq_splitws_counters = Some(counters);
        self.fitq_splitws_tiles = split_tiles;
        self.fitq_splitws_splits = split_splits;
        self.fitq_mode = true;
        Ok(())
    }

    /// FITQ 가중치 모드 여부.
    pub fn fitq_mode(&self) -> bool {
        self.fitq_mode
    }

    /// 세션 스트림 핸들.
    pub fn stream(&self) -> &CudaStream<'a> {
        &self.stream
    }

    /// cuBLASLt W8A8 라이브러리가 로드되어 배치 프리필 가속 기반이 준비됐는지.
    pub fn w8a8_available(&self) -> bool {
        self.w8a8.is_some()
    }

    /// 주어진 행 수로 배치 프리필을 실행할 수 있는지 판정한다.
    ///
    /// 자체 BF16 MMA 커널이므로 cuBLASLt 설치 여부와 무관하다.
    pub fn batch_prefill_capable(&self, rows: usize) -> bool {
        std::env::var("DS_PREFILL_BATCH").ok().as_deref() != Some("0")
            && (MUSE_PREFILL_MIN_BATCH_TOKENS
                ..=if self.fitq_mode {
                    32
                } else {
                    MUSE_PREFILL_BATCH_ROWS as usize
                })
                .contains(&rows)
    }

    /// 현재 세션의 프리필 청크 상한(W8A8 가용 시 2048, 미가용 시 레거시 64).
    pub fn prefill_batch_rows(&self) -> usize {
        if self.fitq_mode {
            32
        } else if self.w8a8.is_some() && muse_prefill_w8a8_enabled() {
            MUSE_PREFILL_BATCH_ROWS as usize
        } else {
            MUSE_LEGACY_PREFILL_ROWS as usize
        }
    }

    /// 주어진 행 수에서 cuBLASLt W8A8 프리필 경로를 사용할 수 있는지 판정한다.
    /// 라이브러리 미가용 시 false가 되어 기존 BF16 배치 프리필로 폴백한다.
    pub fn prefill_w8a8_capable(&self, rows: usize) -> bool {
        !self.fitq_mode && muse_w8a8_prefill_eligible(rows, self.w8a8.is_some())
    }

    /// `prefill_w8a8_capable`의 별칭.
    pub fn w8a8_prefill_capable(&self, rows: usize) -> bool {
        self.prefill_w8a8_capable(rows)
    }

    /// 스트림 동기화(`cuStreamSynchronize`): 메인·컨버트 스트림 모두 완료 대기.
    pub fn synchronize(&self) -> CudaResult<()> {
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver.stream_synchronize(&self.stream)?;
        self.driver.stream_synchronize(&self.convert_stream)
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
            if tmp.len() < rows * hidden as usize * 2 {
                return Err(MuseExecError::InvalidConfig("FITQ 임베딩 임시 버퍼 부족".into()));
            }
            self.driver.ctx_set_current(self.context as CUcontext)?;
            let mut ew = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut ew, 0, token_ids_dev.as_raw());
            set_ptr(&mut ew, 1, embedding_packed);
            set_ptr(&mut ew, 2, tmp.as_raw());
            set_i32(&mut ew, 3, rows as i32);
            set_i32(&mut ew, 4, vocab.min(202_048) as i32);
            set_i32(&mut ew, 5, hidden as i32);
            self.launch_symbol(
                &self.modules.embed_lmhead,
                "token_embd_lookup_bf16_kernel",
                [rows as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut ew,
                6,
            )?;
            let ones = self
                .fitq_ones_bf16
                .as_ref()
                .ok_or_else(|| MuseExecError::InvalidConfig("FITQ ones 벡터 누락".into()))?;
            let mut nw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut nw, 0, tmp.as_raw());
            set_ptr(&mut nw, 1, ones.as_raw());
            set_ptr(&mut nw, 2, tmp.as_raw());
            set_i32(&mut nw, 3, rows as i32);
            set_i32(&mut nw, 4, hidden as i32);
            set_f32(&mut nw, 5, 1e-5f32);
            // rmsnorm_bf16_kernel(x, weight, out, rows, cols, eps)
            self.launch_symbol(
                &self.modules.rmsnorm,
                "rmsnorm_bf16_kernel",
                [rows as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut nw,
                6,
            )?;
            let n = (rows * hidden as usize) as i32;
            let mut cw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut cw, 0, tmp.as_raw());
            set_ptr(&mut cw, 1, hidden_out);
            set_i32(&mut cw, 2, n);
            return self.launch_symbol(
                &self.modules.rmsnorm,
                "bf16_to_f32_kernel",
                [((n as u32) + 255) / 256, 1, 1],
                [256, 1, 1],
                0,
                &mut cw,
                3,
            );
        }
        let launch = token_embd_lookup_nvfp4_launch(rows, vocab as usize, hidden as usize)?;
        self.driver.ctx_set_current(self.context as CUcontext)?;

        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, token_ids_dev.as_raw());
        set_ptr(&mut words, 1, embedding_packed);
        set_ptr(&mut words, 2, embedding_scales);
        set_ptr(&mut words, 3, hidden_out);
        set_i32(&mut words, 4, rows as i32);
        set_i32(&mut words, 5, vocab as i32);
        set_i32(&mut words, 6, hidden as i32);
        set_f32(&mut words, 7, tensor_scale);
        self.launch_symbol(
            &self.modules.embed_lmhead,
            MuseKernelId::TokenEmbdLookupNvfp4.symbol(),
            [launch.grid_x, 1, 1],
            [launch.block_x, 1, 1],
            launch.shared_mem_bytes,
            &mut words,
            8,
        )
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

    /// FITQ 최종 norm → FHT quant → plain8 LM-head GEMM.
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
        let mut gw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut gw, 0, fitq.a_i8.as_raw());
        set_ptr(&mut gw, 1, fitq.amax.as_raw());
        set_ptr(&mut gw, 2, fitq.sum_a.as_raw());
        set_ptr(&mut gw, 3, fitq.head.streams);
        set_ptr(&mut gw, 4, fitq.head.s_row);
        set_ptr(&mut gw, 5, fitq.head.out_signs);
        set_ptr(&mut gw, 6, logits_dev.as_raw());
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
        set_ptr(&mut lw, 0, logits_dev.as_raw());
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
        let lm_launch = lm_head_gemv_nvfp4_f32_launch(vocab_usize, hidden_dim as usize)?;
        self.driver.ctx_set_current(self.context as CUcontext)?;

        let mut norm_words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut norm_words, 0, hidden_in);
        set_ptr(&mut norm_words, 1, output_norm_weight);
        set_ptr(&mut norm_words, 2, norm_out);
        set_i32(&mut norm_words, 3, 1);
        set_i32(&mut norm_words, 4, hidden_dim as i32);
        set_f32(&mut norm_words, 5, eps);
        set_i32(&mut norm_words, 6, 0);
        self.launch_symbol(
            &self.modules.rmsnorm,
            MuseKernelId::RmsNormBf16Centered.symbol(),
            [1, 1, 1],
            [RMSNORM_BLOCK_THREADS, 1, 1],
            RMSNORM_SHARED_BYTES,
            &mut norm_words,
            7,
        )?;

        let mut lm_words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut lm_words, 0, output_packed);
        set_ptr(&mut lm_words, 1, output_scales);
        set_ptr(&mut lm_words, 2, norm_out);
        set_ptr(&mut lm_words, 3, logits_dev.as_raw());
        set_i32(&mut lm_words, 4, vocab as i32);
        set_i32(&mut lm_words, 5, hidden_dim as i32);
        set_f32(&mut lm_words, 6, tensor_scale);
        self.launch_symbol(
            &self.modules.embed_lmhead,
            MuseKernelId::LmHeadGemvNvfp4F32.symbol(),
            [lm_launch.grid_x, 1, 1],
            [lm_launch.block_x, 1, 1],
            lm_launch.shared_mem_bytes,
            &mut lm_words,
            7,
        )?;
        Ok(())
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
        if !(1..=SAMPLE_TOPK_MAX_K).contains(&top_k) {
            return Err(MuseExecError::InvalidConfig(format!(
                "GPU top_k는 1..={SAMPLE_TOPK_MAX_K}여야 합니다: {top_k}"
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
        output_packed: u64,
        output_scales: u64,
        logits_dev: &DeviceBuf<'_>,
        rows: u32,
        hidden_dim: u32,
        vocab: u32,
        eps: f32,
        tensor_scale: f32,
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
        if hidden_in == 0
            || output_norm_weight == 0
            || norm_out == 0
            || output_packed == 0
            || output_scales == 0
            || !eps.is_finite()
            || !tensor_scale.is_finite()
        {
            return Err(MuseExecError::InvalidConfig(
                "배치 최종 norm/LM-head 인자 오류".into(),
            ));
        }
        if vocab % 16 != 0 || hidden_dim % 32 != 0 {
            return Err(MuseExecError::InvalidConfig(
                "M17 LM-head m64 정렬 오류(vocab%16, hidden%32)".into(),
            ));
        }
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

        let mut lm_words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut lm_words, 0, output_packed);
        set_ptr(&mut lm_words, 1, output_scales);
        set_ptr(&mut lm_words, 2, norm_out);
        set_ptr(&mut lm_words, 3, logits_dev.as_raw());
        set_i32(&mut lm_words, 4, rows as i32);
        set_i32(&mut lm_words, 5, vocab as i32);
        set_i32(&mut lm_words, 6, hidden_dim as i32);
        set_f32(&mut lm_words, 7, tensor_scale);
        // M=32 검증 배치 LM-head는 M32 전용 N64/K128 커널(소프트캡)을 쓰고,
        // M<=16 정렬 조건은 N64/K256, 그 외는 기존 M16/m64 소프트캡을 유지한다.
        let use_m32 = rows as usize == MAX_STEP_ROWS
            && vocab % 64 == 0
            && hidden_dim % 128 == 0;
        let use_n64 = rows >= 2
            && rows <= 16
            && vocab % 64 == 0
            && hidden_dim % 256 == 0;
        let lm_symbol = if use_m32 {
            "nvfp4_mma_m32_n64_bf16_softcap_kernel"
        } else if use_n64 {
            "nvfp4_mma_m16_n64_bf16_softcap_kernel"
        } else if rows as usize <= NVFP4_MMA_M16_MAX_ROWS {
            MuseKernelId::Nvfp4MmaM16Softcap.symbol()
        } else {
            "nvfp4_lm_head_m64_softcap_kernel"
        };
        let (lm_grid, split_k) = if use_m32 {
            let split_k = n64_split_k_for_tile(vocab, hidden_dim, 128);
            ([vocab / 64, split_k, 1], split_k)
        } else if use_n64 {
            let split_k = n64_split_k_for(vocab, hidden_dim);
            ([vocab / 64, split_k, 1], split_k)
        } else {
            ([vocab / 16, 1, 1], 1)
        };
        if split_k > 1 {
            let count = (rows as i32) * (vocab as i32);
            let mut zero_words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut zero_words, 0, logits_dev.as_raw());
            set_i32(&mut zero_words, 1, count);
            self.launch_symbol(
                &self.modules.gemv,
                "nvfp4_zero_f32_kernel",
                [(count as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &mut zero_words,
                2,
            )?;
        }
        self.launch_symbol(
            &self.modules.gemv,
            lm_symbol,
            lm_grid,
            [256, 1, 1],
            0,
            &mut lm_words,
            8,
        )?;
        Ok(())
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
        let dims_ok = cfg.hidden_size % 16 == 0
            && cfg.intermediate_size % 16 == 0
            && (cfg.num_q_heads * cfg.head_dim) % 16 == 0
            && (cfg.num_kv_heads * cfg.head_dim) % 16 == 0
            && cfg.hidden_size <= 1 << 20
            && cfg.intermediate_size <= 1 << 20;
        if dims_ok && !bindings.fitq_enabled && self.prefill_w8a8_capable(rows as usize) {
            let backup_bytes = u64::from(cfg.hidden_size)
                .checked_mul(4)
                .and_then(|v| v.checked_mul(u64::from(rows)))
                .ok_or_else(|| {
                    MuseExecError::InvalidConfig("W8A8 잔차 백업 크기 오버플로".into())
                })?;
            // 백업 전에 트레이스/바인딩을 검증해 실패 원인을 조기에 걸러낸다.
            let prepared = build_w8a8_prefill_trace(kind, rows, end - 1, &cfg)
                .and_then(|trace| bindings.validate_for_layer(kind, &trace).map(|_| trace));
            match prepared {
                Ok(trace) => {
                    let snapshot = (|| -> Result<(), MuseExecError> {
                        if bindings.w8a8_residual_backup == 0 {
                            return Err(MuseExecError::InvalidConfig(
                                "W8A8 잔차 백업 버퍼 미구성".into(),
                            ));
                        }
                        self.driver.memcpy_dtod_async_at(
                            bindings.w8a8_residual_backup,
                            bindings.attn_norm_in,
                            backup_bytes as usize,
                            &self.stream,
                        )?;
                        Ok(())
                    })();
                    match snapshot {
                        Ok(()) => {
                            let run = (|| -> Result<(), MuseExecError> {
                                self.run_trace(&trace, start_pos, bindings, &cfg, false)?;
                                self.commit_batch_kv_rows(
                                    kind,
                                    start_pos,
                                    rows,
                                    cell_bytes,
                                    bindings,
                                )?;
                                Ok(())
                            })();
                            match run {
                                Ok(()) => return Ok(trace),
                                Err(err) => {
                                    eprintln!(
                                        "[w8a8-fallback] layer={kind:?} rows={rows} start={start_pos}: {err}"
                                    );
                                    // 실패 전에 enqueue된 커널을 완료한 뒤 잔차를 원상 복구한다.
                                    self.synchronize()?;
                                    self.driver.memcpy_dtod_async_at(
                                        bindings.attn_norm_in,
                                        bindings.w8a8_residual_backup,
                                        backup_bytes as usize,
                                        &self.stream,
                                    )?;
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!(
                                "[w8a8-fallback] layer={kind:?} rows={rows} start={start_pos}: 잔차 백업 실패: {err}"
                            );
                        }
                    }
                }
                Err(err) => {
                    eprintln!(
                        "[w8a8-fallback] layer={kind:?} rows={rows} start={start_pos}: {err}"
                    );
                }
            }
            // W8A8 실행/검증 실패 시에도 KV 커밋 전이고 잔차는 원상 복구됐으므로
            // 기존 NVFP4 경로로 안전 폴백한다.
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

    fn w8a8_tile_convert_on(
        &self,
        stream: &CudaStream<'_>,
        packed: u64,
        scales: u64,
        _n_rows: usize,
        k: usize,
        row_start: usize,
        tile_rows: usize,
        out_i8: u64,
        out_scale: u64,
    ) -> Result<(), MuseExecError> {
        let packed_tile = packed
            .checked_add((row_start * (k / 2)) as u64)
            .ok_or_else(|| MuseExecError::InvalidConfig("W8A8 packed 타일 오프셋 오버플로".into()))?;
        let scales_tile = scales
            .checked_add((row_start * (k / 16)) as u64)
            .ok_or_else(|| MuseExecError::InvalidConfig("W8A8 scales 타일 오프셋 오버플로".into()))?;
        let scale_out = out_scale
            .checked_add((row_start * 4) as u64)
            .ok_or_else(|| MuseExecError::InvalidConfig("W8A8 scale 타일 오프셋 오버플로".into()))?;
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, packed_tile);
        set_ptr(&mut words, 1, scales_tile);
        set_ptr(&mut words, 2, out_i8);
        set_ptr(&mut words, 3, scale_out);
        set_i32(&mut words, 4, tile_rows as i32);
        set_i32(&mut words, 5, k as i32);
        self.launch_symbol_on(
            stream,
            &self.modules.swiglu,
            "nvfp4_to_i8_lut_rowwise_kernel",
            [tile_rows as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut words,
            6,
        )
    }

    fn w8a8_quant_bf16(
        &self,
        x: u64,
        rows: usize,
        cols: usize,
        out: u64,
        scale: u64,
        residual: u64,
    ) -> Result<(), MuseExecError> {
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, x);
        set_ptr(&mut words, 1, out);
        set_ptr(&mut words, 2, scale);
        set_i32(&mut words, 3, rows as i32);
        set_i32(&mut words, 4, cols as i32);
        set_ptr(&mut words, 5, residual);
        self.launch_symbol(
            &self.modules.rmsnorm,
            "quant_bf16_to_i8_kernel",
            [rows as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut words,
            6,
        )
    }

    fn w8a8_two_stream_ready(&self, bindings: &MuseLayerBindings) -> bool {
        self.w8a8.is_some()
            && muse_w8a8_two_stream_enabled()
            && bindings.w8a8_weight_i8_b != 0
            && bindings.w8a8_weight_scale_b != 0
    }

    fn w8a8_projection_spec(
        &self,
        tag: MuseStepTag,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
        two_stream: bool,
    ) -> Result<W8A8ProjSpec, MuseExecError> {
        let q_dim = (cfg.num_q_heads * cfg.head_dim) as usize;
        let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as usize;
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let slot = if two_stream {
            w8a8_projection_slot(tag).ok_or_else(|| {
                MuseExecError::InvalidConfig(format!("W8A8 투영 태그 오류: {tag:?}"))
            })?
        } else {
            0
        };
        let weight_i8 = if slot == 1 {
            bindings.w8a8_weight_i8_b
        } else {
            bindings.w8a8_weight_i8
        };
        let generic_scale = if slot == 1 {
            bindings.w8a8_weight_scale_b
        } else {
            bindings.w8a8_weight_scale
        };
        let (packed, scales, n_rows, k, out_i32, weight_scale) = match tag {
            MuseStepTag::QProj => {
                let proj = bindings.attn_qgkv;
                (
                    proj.packed,
                    proj.scales,
                    2 * q_dim + 2 * kv_dim,
                    hidden,
                    bindings.w8a8_out_i32,
                    generic_scale,
                )
            }
            MuseStepTag::OProj => {
                let proj = bindings.proj(MuseProjection::O);
                (
                    proj.packed,
                    proj.scales,
                    hidden,
                    q_dim,
                    bindings.w8a8_out_i32,
                    generic_scale,
                )
            }
            MuseStepTag::GateProj => {
                let proj = bindings.proj(MuseProjection::Gate);
                (
                    proj.packed,
                    proj.scales,
                    inter,
                    hidden,
                    bindings.w8a8_out_i32,
                    bindings.w8a8_gate_weight_scale,
                )
            }
            MuseStepTag::UpProj => {
                let proj = bindings.proj(MuseProjection::Up);
                (
                    proj.packed,
                    proj.scales,
                    inter,
                    hidden,
                    bindings.w8a8_out2_i32,
                    bindings.w8a8_up_weight_scale,
                )
            }
            MuseStepTag::DownProj => {
                let proj = bindings.proj(MuseProjection::Down);
                (
                    proj.packed,
                    proj.scales,
                    hidden,
                    inter,
                    bindings.w8a8_out_i32,
                    generic_scale,
                )
            }
            other => {
                return Err(MuseExecError::InvalidConfig(format!(
                    "W8A8 투영 태그 오류: {other:?}"
                )));
            }
        };
        if weight_i8 == 0 || weight_scale == 0 || packed == 0 || scales == 0 {
            return Err(MuseExecError::InvalidConfig(
                "W8A8 투영 슬롯 바인딩 누락".into(),
            ));
        }
        Ok(W8A8ProjSpec {
            packed,
            scales,
            n_rows,
            k,
            out_i32,
            weight_i8,
            weight_scale,
            slot,
        })
    }

    fn w8a8_launch_convert_on(
        &self,
        stream: &CudaStream<'_>,
        spec: &W8A8ProjSpec,
    ) -> Result<(), MuseExecError> {
        let weight_elems = spec
            .n_rows
            .checked_mul(spec.k)
            .ok_or_else(|| MuseExecError::InvalidConfig("W8A8 가중치 크기 오버플로".into()))?;
        if weight_elems > MUSE_W8A8_MAX_WEIGHT_BYTES {
            return Err(MuseExecError::InvalidConfig(format!(
                "W8A8 투영 가중치 크기 초과: {weight_elems} > {MUSE_W8A8_MAX_WEIGHT_BYTES}"
            )));
        }
        self.w8a8_tile_convert_on(
            stream,
            spec.packed,
            spec.scales,
            spec.n_rows,
            spec.k,
            0,
            spec.n_rows,
            spec.weight_i8,
            spec.weight_scale,
        )
    }

    /// 변환 완료된 INT8 가중치로 cuBLASLt INT8 GEMM 1회를 실행한다.
    fn w8a8_gemm(
        &self,
        spec: &W8A8ProjSpec,
        m_pad: usize,
        act_i8: u64,
        bindings: &MuseLayerBindings,
    ) -> Result<(), MuseExecError> {
        let weight_elems = spec
            .n_rows
            .checked_mul(spec.k)
            .ok_or_else(|| MuseExecError::InvalidConfig("W8A8 가중치 크기 오버플로".into()))?;
        if weight_elems > MUSE_W8A8_MAX_WEIGHT_BYTES {
            return Err(MuseExecError::InvalidConfig(format!(
                "W8A8 투영 가중치 크기 초과: {weight_elems} > {MUSE_W8A8_MAX_WEIGHT_BYTES}"
            )));
        }
        let w8a8 = self
            .w8a8
            .as_ref()
            .ok_or_else(|| MuseExecError::InvalidConfig("cuBLASLt W8A8 미가용".into()))?;
        let workspace_bytes = usize::try_from(MUSE_W8A8_WORKSPACE_BYTES)
            .map_err(|_| MuseExecError::InvalidConfig("W8A8 워크스페이스 크기 오류".into()))?;
        let stream = self.stream.handle();
        // SAFETY: 아레나 스크래치/더블 버퍼는 검증된 크기이며 스트림·이벤트 순서로 직렬화된다.
        unsafe {
            w8a8.gemm_tn_i8(
                m_pad,
                spec.n_rows,
                spec.k,
                1,
                act_i8 as *const i8,
                spec.k,
                spec.weight_i8 as *const i8,
                spec.k,
                0,
                spec.out_i32 as *const i32,
                spec.out_i32 as *mut i32,
                m_pad,
                bindings.w8a8_workspace as *mut c_void,
                workspace_bytes,
                stream,
            )?;
        }
        Ok(())
    }

    fn w8a8_projection_compute(
        &self,
        tag: MuseStepTag,
        spec: &W8A8ProjSpec,
        trace: &MuseLayerDispatchTrace,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
    ) -> Result<(), MuseExecError> {
        let rows = trace.valid_rows as usize;
        let m_pad = (rows + 15) / 16 * 16;
        if m_pad > MUSE_PREFILL_BATCH_ROWS as usize || m_pad % 16 != 0 {
            return Err(MuseExecError::InvalidConfig("W8A8 M 패딩 오류".into()));
        }
        let q_dim = (cfg.num_q_heads * cfg.head_dim) as usize;
        let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as usize;
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        match tag {
            MuseStepTag::QProj => {
                let proj = bindings.attn_qgkv;
                self.w8a8_gemm(spec, m_pad, bindings.w8a8_act_i8, bindings)?;
                let total_cols = spec.n_rows;
                let grid_x = (rows as u32).div_ceil(32);
                let grid_y = (total_cols as u32).div_ceil(32);
                let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut words, 0, bindings.w8a8_out_i32);
                set_ptr(&mut words, 1, bindings.w8a8_act_scale);
                set_ptr(&mut words, 2, spec.weight_scale);
                set_ptr(&mut words, 3, bindings.q_rope_in);
                set_ptr(&mut words, 4, bindings.attn_gate_out);
                set_ptr(&mut words, 5, bindings.k_rope_in);
                set_ptr(&mut words, 6, bindings.v_in);
                set_i32(&mut words, 7, rows as i32);
                set_i32(&mut words, 8, m_pad as i32);
                set_i32(&mut words, 9, q_dim as i32);
                set_i32(&mut words, 10, kv_dim as i32);
                set_f32(&mut words, 11, proj.tensor_scale);
                self.launch_symbol(
                    &self.modules.swiglu,
                    "w8a8_dequant_qgkv_kernel",
                    [grid_x, grid_y, 1],
                    [SWIGLU_BLOCK_X, 1, 1],
                    0,
                    &mut words,
                    12,
                )?;
            }
            MuseStepTag::GateProj | MuseStepTag::UpProj => {
                self.w8a8_gemm(spec, m_pad, bindings.w8a8_act_i8, bindings)?;
            }
            MuseStepTag::OProj | MuseStepTag::DownProj => {
                let proj = bindings.proj(projection_slot(tag));
                // 게이트와 SwiGLU의 이상치 때문에 작은 활성값이 소실되지 않도록
                // 주 양자화 값과 잔차를 연속된 두 행 묶음으로 한 번에 투영한다.
                // Up INT32 버퍼는 O 시점에는 비어 있고 Down 전에는 SwiGLU가 다 읽었다.
                if 2 * hidden > inter || spec.k > inter {
                    return Err(MuseExecError::InvalidConfig(
                        "W8A8 보정용 스크래치 공간 부족".into(),
                    ));
                }
                let act = bindings.w8a8_out2_i32;
                let gemm_rows = w8a8_gemm_rows(trace.layer_kind, tag, m_pad);
                let residual = if gemm_rows > m_pad {
                    act.checked_add((m_pad * spec.k) as u64).ok_or_else(|| {
                        MuseExecError::InvalidConfig("W8A8 잔차 주소 오버플로".into())
                    })?
                } else {
                    0
                };
                self.w8a8_quant_bf16(
                    proj.input, rows, spec.k, act, bindings.w8a8_act_scale, residual,
                )?;
                self.w8a8_gemm(spec, gemm_rows, act, bindings)?;
                self.w8a8_dequant_f32(
                    spec.out_i32,
                    bindings.w8a8_act_scale,
                    spec.weight_scale,
                    proj.output,
                    rows,
                    hidden,
                    gemm_rows,
                    proj.tensor_scale,
                    gemm_rows - m_pad,
                )?;
            }
            other => {
                return Err(MuseExecError::InvalidConfig(format!(
                    "W8A8 투영 태그 오류: {other:?}"
                )));
            }
        }
        Ok(())
    }

    fn launch_w8a8_projection(
        &self,
        tag: MuseStepTag,
        trace: &MuseLayerDispatchTrace,
        bindings: &MuseLayerBindings,
        cfg: &MuseExecConfig,
    ) -> Result<(), MuseExecError> {
        let two_stream = self.w8a8_two_stream_ready(bindings);
        let spec = self.w8a8_projection_spec(tag, bindings, cfg, two_stream)?;
        self.driver.ctx_set_current(self.context as CUcontext)?;
        if two_stream {
            let slot = spec.slot;
            self.driver
                .stream_wait_event(&self.stream, &self.w8a8_events[slot])?;
            self.w8a8_projection_compute(tag, &spec, trace, bindings, cfg)?;
            // 현재 슬롯의 마지막 소비 커널(GEMM/역양자화) 뒤에 해제 이벤트를 기록한다.
            self.driver
                .event_record(&self.w8a8_events[slot], &self.stream)?;
            if let Some(next_tag) = w8a8_next_projection_tag(tag) {
                let next_spec = self.w8a8_projection_spec(next_tag, bindings, cfg, true)?;
                let next_slot = next_spec.slot;
                self.driver.stream_wait_event(
                    &self.convert_stream,
                    &self.w8a8_events[next_slot],
                )?;
                self.w8a8_launch_convert_on(&self.convert_stream, &next_spec)?;
                self.driver.event_record(
                    &self.w8a8_events[next_slot],
                    &self.convert_stream,
                )?;
            }
        } else {
            self.w8a8_launch_convert_on(&self.stream, &spec)?;
            self.w8a8_projection_compute(tag, &spec, trace, bindings, cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn w8a8_dequant_f32(
        &self,
        c_i32: u64,
        a_scale: u64,
        w_scale: u64,
        out: u64,
        rows: usize,
        cols: usize,
        m_pad: usize,
        tensor_scale: f32,
        residual_offset: usize,
    ) -> Result<(), MuseExecError> {
        let grid_x = (rows as u32).div_ceil(32);
        let grid_y = (cols as u32).div_ceil(32);
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, c_i32);
        set_ptr(&mut words, 1, a_scale);
        set_ptr(&mut words, 2, w_scale);
        set_ptr(&mut words, 3, out);
        set_i32(&mut words, 4, rows as i32);
        set_i32(&mut words, 5, cols as i32);
        set_i32(&mut words, 6, m_pad as i32);
        set_f32(&mut words, 7, tensor_scale);
        set_i32(&mut words, 8, residual_offset as i32);
        self.launch_symbol(
            &self.modules.swiglu,
            "w8a8_dequant_f32_kernel",
            [grid_x, grid_y, 1],
            [SWIGLU_BLOCK_X, 1, 1],
            0,
            &mut words,
            9,
        )
    }

    /// 1레이어 커널 디스패치 시퀀스를 실제 `cuLaunchKernel`로 실행한다.
    pub fn launch_layer(
        &self,
        kind: MuseLayerKind,
        step_meta: &StepMeta,
        bindings: &MuseLayerBindings,
    ) -> Result<MuseLayerDispatchTrace, MuseExecError> {
        self.launch_layer_inner(kind, step_meta, bindings, false)
    }

    /// CUDA Graph 캡처용 1레이어 실행: 위치/확정 길이를 device `positions`에서
    /// 읽도록 커널에 센티널을 넘긴다(M=1 Near KV 구간 전용).
    pub fn launch_layer_graph_safe(
        &self,
        kind: MuseLayerKind,
        step_meta: &StepMeta,
        bindings: &MuseLayerBindings,
    ) -> Result<MuseLayerDispatchTrace, MuseExecError> {
        self.launch_layer_inner(kind, step_meta, bindings, true)
    }

    fn launch_layer_inner(
        &self,
        kind: MuseLayerKind,
        step_meta: &StepMeta,
        bindings: &MuseLayerBindings,
        dynamic_pos: bool,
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
        trace.uses_tree_mask = !step_meta.is_linear_chain();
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
        let w8a8_two_stream = self.w8a8_two_stream_ready(bindings)
            && trace
                .step_list()
                .iter()
                .any(|step| step.kernel == MuseKernelId::W8A8Projection);
        if w8a8_two_stream {
            if let Some(first) = trace
                .step_list()
                .iter()
                .find(|step| step.kernel == MuseKernelId::W8A8Projection)
            {
                let spec = self.w8a8_projection_spec(first.tag, bindings, cfg, true)?;
                self.driver
                    .stream_wait_event(&self.convert_stream, &self.w8a8_events[spec.slot])?;
                self.w8a8_launch_convert_on(&self.convert_stream, &spec)?;
                self.driver
                    .event_record(&self.w8a8_events[spec.slot], &self.convert_stream)?;
            }
        }
        let m16_proj_fusion = !bindings.fitq_enabled
            && trace.valid_rows >= 1
            && trace.valid_rows <= MUSE_VERIFY_GRAPH_ROWS
            && (fused.is_some()
                || trace.step_list().iter().any(|s| {
                    matches!(
                        s.kernel,
                        MuseKernelId::Nvfp4GemvM1 | MuseKernelId::Nvfp4MmaM16
                    )
                }));
        let loop_result = (|| -> Result<(), MuseExecError> {
            for step in trace.step_list() {
                if m16_proj_fusion && matches!(
                    step.tag,
                    MuseStepTag::AttnGateProj | MuseStepTag::KProj | MuseStepTag::VProj
                ) {
                    continue;
                }
                if m16_proj_fusion && step.tag == MuseStepTag::UpProj {
                    continue;
                }
                self.launch_step(step, trace, start_pos, bindings, cfg, dynamic_pos, fused.is_some())?;
            }
            Ok(())
        })();
        if w8a8_two_stream && loop_result.is_ok() {
            // 레이어 완료 펜스: 다음 레이어 변환이 이전 레이어 소비 커널과 겹쳐
            // 공유 스케일/가중치 슬롯을 덮어쓰지 않도록 두 슬롯 이벤트를 기록한다.
            self.driver.event_record(&self.w8a8_events[0], &self.stream)?;
            self.driver.event_record(&self.w8a8_events[1], &self.stream)?;
        }
        loop_result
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
        self.launch_symbol(
            &self.modules.flash_attn2,
            MuseKernelId::FlashAttn2PrefillBf16.symbol(),
            launch.grid,
            launch.block,
            launch.shared_mem_bytes,
            &mut words,
            15,
        )?;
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
        if proj.streams == 0 || proj.s_row == 0 || out == 0 || proj.n == 0 || proj.k == 0 {
            return Err(MuseExecError::InvalidConfig(
                "FITQ GEMM 바인딩 누락".into(),
            ));
        }
        let gx = proj.n.div_ceil(128);
        let gy = rows.div_ceil(16);
        let tiles = gx as usize * gy as usize;
        let split_ok = proj.splitws > 1
            && proj.mode != 2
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
                let symbol = if proj.mode == 0 {
                    "fitq_packed_t4_mma_splitws_kernel"
                } else {
                    "fitq_packed_t2_mma_splitws_kernel"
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
                let symbol = if proj.mode == 0 {
                    "fitq_packed_t4_mma_kernel"
                } else {
                    "fitq_packed_t2_mma_kernel"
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

    fn launch_fitq_projection(
        &self,
        tag: MuseStepTag,
        rows: u32,
        bindings: &MuseLayerBindings,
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
        let amax = bindings.w8a8_act_scale;
        let sum_a = bindings.w8a8_weight_scale;
        if matches!(tag, MuseStepTag::OProj) {
            // AttnGate가 BF16으로 쓴 게이트 출력을 FITQ 입력 회전·양자화한다.
            self.fitq_quant_fht(proj.input, fb.sign_in, a, amax, sum_a, rows, fb.k, fb.rot_in)?;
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
        fused_qgkv: bool,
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
                    return self.launch_fitq_projection(step.tag, rows as u32, bindings);
                }
                if step.kernel == MuseKernelId::W8A8Projection {
                    return self.launch_w8a8_projection(step.tag, trace, bindings, cfg);
                }
                let m_fuse_ok = rows >= 1
                    && rows <= 16
                    && matches!(
                        step.kernel,
                        MuseKernelId::Nvfp4GemvM1 | MuseKernelId::Nvfp4MmaM16
                    );
                if m_fuse_ok && matches!(step.tag, MuseStepTag::QProj) {
                    let q_dim = (cfg.num_q_heads * cfg.head_dim) as u32;
                    let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as u32;
                    let total_n = 2 * q_dim + 2 * kv_dim;
                    let k = cfg.hidden_size;
                    if total_n % 128 == 0
                        && k % 256 == 0
                        && bindings.attn_qgkv.packed != 0
                        && bindings.attn_qgkv.scales != 0
                        && bindings.q_rope_in != 0
                        && bindings.attn_gate_out != 0
                        && bindings.k_rope_in != 0
                        && bindings.v_in != 0
                    {
                        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                        set_ptr(&mut w, 0, bindings.attn_qgkv.packed);
                        set_ptr(&mut w, 1, bindings.attn_qgkv.scales);
                        set_ptr(&mut w, 2, bindings.attn_norm_out);
                        set_ptr(&mut w, 3, bindings.q_rope_in);
                        set_ptr(&mut w, 4, bindings.attn_gate_out);
                        set_ptr(&mut w, 5, bindings.k_rope_in);
                        set_ptr(&mut w, 6, bindings.v_in);
                        set_i32(&mut w, 7, rows);
                        set_i32(&mut w, 8, k as i32);
                        set_f32(&mut w, 9, bindings.attn_qgkv.tensor_scale);
                        set_i32(&mut w, 10, q_dim as i32);
                        set_i32(&mut w, 11, kv_dim as i32);
                        return self.launch_symbol(
                            &self.modules.gemv,
                            "nvfp4_mma_m16_n64_qgkv_bf16_kernel",
                            [total_n / 128, 1, 1],
                            [256, 1, 1],
                            0,
                            &mut w,
                            12,
                        );
                    }
                }
                if m_fuse_ok
                    && matches!(step.tag, MuseStepTag::GateProj)
                    && bindings.proj(MuseProjection::Gate).input
                        == bindings.proj(MuseProjection::Up).input
                {
                    let gate = bindings.proj(MuseProjection::Gate);
                    let up = bindings.proj(MuseProjection::Up);
                    let inter = cfg.intermediate_size;
                    let k = cfg.hidden_size;
                    if inter % 64 == 0
                        && k % 256 == 0
                        && gate.packed != 0
                        && up.packed != 0
                        && gate.output != 0
                        && up.output != 0
                    {
                        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                        set_ptr(&mut w, 0, gate.packed);
                        set_ptr(&mut w, 1, gate.scales);
                        set_ptr(&mut w, 2, up.packed);
                        set_ptr(&mut w, 3, up.scales);
                        set_ptr(&mut w, 4, gate.input);
                        set_ptr(&mut w, 5, gate.output);
                        set_ptr(&mut w, 6, up.output);
                        set_i32(&mut w, 7, rows);
                        set_i32(&mut w, 8, inter as i32);
                        set_i32(&mut w, 9, k as i32);
                        set_f32(&mut w, 10, gate.tensor_scale);
                        set_f32(&mut w, 11, up.tensor_scale);
                        set_i32(&mut w, 12, 0); // same_matrix=false
                        set_i32(&mut w, 13, 0);
                        set_i32(&mut w, 14, 0);
                        return self.launch_symbol(
                            &self.modules.gemv,
                            "nvfp4_mma_m16_n64_dual_bf16_kernel",
                            [inter / 64, 1, 1],
                            [256, 1, 1],
                            0,
                            &mut w,
                            15,
                        );
                    }
                }
                if m_fuse_ok && matches!(step.tag, MuseStepTag::OProj) {
                    let proj = *bindings.proj(MuseProjection::O);
                    let n = cfg.hidden_size;
                    let k = cfg.num_q_heads * cfg.head_dim;
                    let split_k = 3u32.min((k / 256).max(1));
                    if n % 128 == 0
                        && k % 256 == 0
                        && k / 256 >= split_k
                        && proj.packed != 0
                        && proj.output != 0
                    {
                        let count = rows * n as i32;
                        let mut zw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                        set_ptr(&mut zw, 0, proj.output);
                        set_i32(&mut zw, 1, count);
                        self.launch_symbol(
                            &self.modules.gemv,
                            "nvfp4_zero_f32_kernel",
                            [(count as u32).div_ceil(256), 1, 1],
                            [256, 1, 1],
                            0,
                            &mut zw,
                            2,
                        )?;
                        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                        set_ptr(&mut w, 0, proj.packed);
                        set_ptr(&mut w, 1, proj.scales);
                        set_ptr(&mut w, 2, proj.packed);
                        set_ptr(&mut w, 3, proj.scales);
                        set_ptr(&mut w, 4, proj.input);
                        set_ptr(&mut w, 5, proj.output);
                        set_ptr(&mut w, 6, proj.output);
                        set_i32(&mut w, 7, rows);
                        set_i32(&mut w, 8, n as i32);
                        set_i32(&mut w, 9, k as i32);
                        set_f32(&mut w, 10, proj.tensor_scale);
                        set_f32(&mut w, 11, proj.tensor_scale);
                        set_i32(&mut w, 12, 1); // same_matrix=true
                        set_i32(&mut w, 13, 0);
                        set_i32(&mut w, 14, 0);
                        return self.launch_symbol(
                            &self.modules.gemv,
                            "nvfp4_mma_m16_n64_dual_bf16_kernel",
                            [n / 128, split_k, 1],
                            [256, 1, 1],
                            0,
                            &mut w,
                            15,
                        );
                    }
                }
                if m_fuse_ok
                    && rows >= 2
                    && matches!(step.tag, MuseStepTag::DownProj)
                {
                    let proj = *bindings.proj(MuseProjection::Down);
                    let n = cfg.hidden_size;
                    let k = cfg.intermediate_size;
                    let split_k = 3u32.min((k / 256).max(1));
                    if n % 64 == 0
                        && k % 256 == 0
                        && k / 256 >= split_k
                        && proj.packed != 0
                        && proj.output != 0
                    {
                        let count = rows * n as i32;
                        let mut zw = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                        set_ptr(&mut zw, 0, proj.output);
                        set_i32(&mut zw, 1, count);
                        self.launch_symbol(
                            &self.modules.gemv,
                            "nvfp4_zero_f32_kernel",
                            [(count as u32).div_ceil(256), 1, 1],
                            [256, 1, 1],
                            0,
                            &mut zw,
                            2,
                        )?;
                        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                        set_ptr(&mut w, 0, proj.packed);
                        set_ptr(&mut w, 1, proj.scales);
                        set_ptr(&mut w, 2, proj.input);
                        set_ptr(&mut w, 3, proj.output);
                        set_i32(&mut w, 4, rows);
                        set_i32(&mut w, 5, n as i32);
                        set_i32(&mut w, 6, k as i32);
                        set_f32(&mut w, 7, proj.tensor_scale);
                        return self.launch_symbol(
                            &self.modules.gemv,
                            "nvfp4_mma_m16_n64_bf16_kernel",
                            [n / 64, split_k, 1],
                            [256, 1, 1],
                            0,
                            &mut w,
                            8,
                        );
                    }
                }
                let slot = projection_slot(step.tag);
                let (proj, n_rows, k) = if fused_qgkv && slot == MuseProjection::Q {
                    let n = 2 * (cfg.num_q_heads + cfg.num_kv_heads) * cfg.head_dim;
                    grid[0] = n.div_ceil(NVFP4_GEMV_M1_WARPS_PER_BLOCK as u32);
                    (&bindings.attn_qgkv, n, cfg.hidden_size)
                } else {
                    let (n, k) = projection_shape(slot, cfg);
                    (bindings.proj(slot), n, k)
                };
                set_ptr(&mut words, 0, proj.packed);
                set_ptr(&mut words, 1, proj.scales);
                set_ptr(&mut words, 2, proj.input);
                set_ptr(&mut words, 3, proj.output);
                if matches!(
                    step.kernel,
                    MuseKernelId::Nvfp4MmaM32 | MuseKernelId::Nvfp4MmaM32Softcap
                ) && rows >= 17
                    && rows <= 32
                    && n_rows % 64 == 0
                    && k % 128 == 0
                {
                    let split_k = n64_split_k_for_tile(n_rows, k, 128);
                    grid = [n_rows / 64, split_k, 1];
                    if split_k > 1 {
                        let count = rows * n_rows as i32;
                        let mut zero_words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                        set_ptr(&mut zero_words, 0, proj.output);
                        set_i32(&mut zero_words, 1, count);
                        self.launch_symbol(
                            &self.modules.gemv,
                            "nvfp4_zero_f32_kernel",
                            [(count as u32).div_ceil(256), 1, 1],
                            [256, 1, 1],
                            0,
                            &mut zero_words,
                            2,
                        )?;
                    }
                }
                if matches!(
                    step.kernel,
                    MuseKernelId::Nvfp4MmaM16 | MuseKernelId::Nvfp4MmaM16Softcap
                ) && rows >= 2
                    && rows <= 16
                    && n_rows % 64 == 0
                    && k % 256 == 0
                {
                    let split_k = n64_split_k_for(n_rows, k);
                    symbol_override = Some(if step.kernel == MuseKernelId::Nvfp4MmaM16Softcap {
                        "nvfp4_mma_m16_n64_bf16_softcap_kernel"
                    } else {
                        "nvfp4_mma_m16_n64_bf16_kernel"
                    });
                    grid = [n_rows / 64, split_k, 1];
                    if split_k > 1 {
                        let count = rows * n_rows as i32;
                        let mut zero_words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                        set_ptr(&mut zero_words, 0, proj.output);
                        set_i32(&mut zero_words, 1, count);
                        self.launch_symbol(
                            &self.modules.gemv,
                            "nvfp4_zero_f32_kernel",
                            [(count as u32).div_ceil(256), 1, 1],
                            [256, 1, 1],
                            0,
                            &mut zero_words,
                            2,
                        )?;
                    }
                }
                if step.kernel == MuseKernelId::Nvfp4GemvM1 {
                    set_i32(&mut words, 4, n_rows as i32);
                    set_i32(&mut words, 5, k as i32);
                    set_f32(&mut words, 6, proj.tensor_scale);
                } else {
                    set_i32(&mut words, 4, rows);
                    set_i32(&mut words, 5, n_rows as i32);
                    set_i32(&mut words, 6, k as i32);
                    set_f32(&mut words, 7, proj.tensor_scale);
                }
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
                set_ptr(&mut words, 0, bindings.attn_norm_in);
                set_ptr(&mut words, 1, bindings.ffn_norm_in);
                set_ptr(&mut words, 2, bindings.post_attention_norm_weight);
                set_i32(&mut words, 3, rows);
                set_i32(&mut words, 4, cfg.hidden_size as i32);
                set_f32(&mut words, 5, cfg.post_norm_eps);
            }
            MuseStepTag::FfnNorm => {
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
                if bindings.fitq_enabled {
                    let gate_f32 = bindings.gate_i32;
                    let up_f32 = bindings.up_i32;
                    let gate_bf16 = bindings.w8a8_out_i32;
                    let up_bf16 = bindings.w8a8_out2_i32;
                    let a = bindings.w8a8_act_i8;
                    let amax = bindings.w8a8_act_scale;
                    let sum_a = bindings.w8a8_weight_scale;
                    let elems = rows
                        .checked_mul(cfg.intermediate_size as i32)
                        .ok_or_else(|| MuseExecError::InvalidConfig("FITQ SwiGLU 크기 오버플로".into()))?;
                    let down_fb = &bindings.fitq_projs[MuseProjection::Down as usize];
                    if fitq_fast_quant_eligible(
                        cfg.intermediate_size,
                        down_fb.rot_in,
                        &[gate_f32, up_f32, a],
                    ) {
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

/// 드래프터 CUDA Graph 모드 수(0=greedy selector, 1=top-k/top-p 샘플링).
const DFLASH_DRAFT_GRAPH_MODES: usize = 2;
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
    ring_from: i64,
    ring_end: i64,
    captured_rows: usize,
    capture_mask: u8,
    /// 프리필 배치(>17행)의 5개 탭 합산(fc 투영 누적) 버퍼.
    prefill_acc: DeviceBuf<'a>,
    prefill_capacity_rows: usize,
    prefill_rows: usize,
    prefill_mask: u8,
}

impl<'a> DflashGpuState<'a> {
    /// 팩에 `dflash.*`가 있으면 검증·VRAM 적재·스크래치 선할당까지 수행한다.
    /// 없으면 `Ok(None)`을 반환해 엔진이 기존 안전 폴백을 유지한다.
    pub fn load(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: &ds_core::WeightPack,
    ) -> Result<Option<Self>, MuseExecError> {
        let Some(weights) = DflashVramWeights::load_if_present(driver, context, pack)? else {
            return Ok(None);
        };
        let layout = DflashScratchLayout::for_shape(&weights.shape)?;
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
        let prefill_capacity_rows = MUSE_PREFILL_BATCH_ROWS as usize;
        let prefill_acc_bytes = prefill_capacity_rows
            .checked_mul(layout.hidden)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MuseExecError::InvalidConfig("DFlash 프리필 누적 크기 오버플로".into()))?;
        let prefill_acc = driver.mem_alloc(prefill_acc_bytes)?;
        Ok(Some(Self {
            weights,
            fitq: None,
            fitq_buf: None,
            scratch,
            layout,
            pinned_out,
            q_pairs,
            draft_rng_dev,
            draft_cfg_dev,
            draft_params_dev,
            compat_dev,
            draft_graphs: [
                DflashDraftGraphSlot::new(),
                DflashDraftGraphSlot::new(),
            ],
            ring_from: 0,
            ring_end: 0,
            captured_rows: 0,
            capture_mask: 0,
            prefill_acc,
            prefill_capacity_rows,
            prefill_rows: 0,
            prefill_mask: 0,
        }))
    }

    /// FITQ 드래프터 가중치로 상태를 초기화한다(스크래치·스크래치 버퍼 선할당).
    pub fn load_fitq(
        driver: &'a CudaDriver,
        context: CUcontext,
        fitq: FitqDrafterWeights<'a>,
    ) -> Result<Self, MuseExecError> {
        let spec = crate::dflash_weights::DflashShapeSpec::default();
        let layout = DflashScratchLayout::for_shape(&spec)?;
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
        let prefill_capacity_rows = 32usize;
        let prefill_acc_bytes = prefill_capacity_rows
            .checked_mul(layout.hidden)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MuseExecError::InvalidConfig("DFlash 프리필 누적 크기 오버플로".into()))?;
        let prefill_acc = driver.mem_alloc(prefill_acc_bytes)?;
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
            draft_graphs: [
                DflashDraftGraphSlot::new(),
                DflashDraftGraphSlot::new(),
            ],
            ring_from: 0,
            ring_end: 0,
            captured_rows: 0,
            capture_mask: 0,
            prefill_acc,
            prefill_capacity_rows: 32,
            prefill_rows: 0,
            prefill_mask: 0,
        })
    }

    /// FITQ 드래프터 모드 여부.
    pub fn fitq_mode(&self) -> bool {
        self.fitq.is_some()
    }

    /// 적재된 드래프터 가중치 참조.
    pub fn weights(&self) -> &DflashVramWeights<'a> {
        &self.weights
    }

    /// 고정 스크래치 레이아웃.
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
        self.draft_graphs = [
            DflashDraftGraphSlot::new(),
            DflashDraftGraphSlot::new(),
        ];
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
        session: &MuseGpuSession<'_>,
        tap_idx: usize,
        src_residual: u64,
        rows: usize,
    ) -> Result<(), MuseExecError> {
        if rows > self.prefill_capacity_rows {
            return Err(MuseExecError::InvalidConfig(format!(
                "DFlash 프리필 탭 행 수 초과: {rows} > {}",
                self.prefill_capacity_rows
            )));
        }
        if tap_idx == 0 {
            self.prefill_rows = rows;
            self.prefill_mask = 0;
        } else if self.prefill_rows != rows {
            return Err(MuseExecError::InvalidConfig(format!(
                "DFlash 프리필 탭 행 수 불일치: tap={tap_idx}, rows={rows}, expected={}",
                self.prefill_rows
            )));
        }
        session.driver.ctx_set_current(session.context as CUcontext)?;
        let base = self.scratch.as_raw();
        let layout = self.layout;
        let hidden = layout.hidden;
        let row_f32_bytes = hidden as u64 * 4;
        let tap_tmp = base + layout.taps;
        let act_bf16 = base + layout.ctx_act_bf16;
        let prod_tmp = base + layout.ctx_tmp;
        let prefill_base = self.prefill_acc.as_raw();
        for row0 in (0..rows).step_by(DFLASH_CAPTURE_ROWS) {
            let n = (rows - row0).min(DFLASH_CAPTURE_ROWS);
            let src = src_residual + row0 as u64 * row_f32_bytes;
            let bytes = usize::try_from(n as u64 * row_f32_bytes)
                .map_err(|_| MuseExecError::InvalidConfig("DFlash 프리필 탭 복사 크기 범위 초과".into()))?;
            session
                .driver
                .memcpy_dtod_async_at(tap_tmp, src, bytes, &session.stream)?;
            let elems = n * hidden;
            {
                let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut words, 0, tap_tmp);
                set_ptr(&mut words, 1, act_bf16);
                set_i32(&mut words, 2, elems as i32);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashF32ToBf16,
                    [(elems as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut words,
                    3,
                )?;
            }
            let acc_out = prefill_base
                .checked_add(row0 as u64 * row_f32_bytes)
                .ok_or_else(|| MuseExecError::InvalidConfig("DFlash 프리필 누적 포인터 오버플로".into()))?;
            if tap_idx == 0 {
                Self::nvfp4_prefill(
                    session,
                    self.weights.globals.fc[0],
                    act_bf16,
                    acc_out,
                    n,
                    hidden,
                    hidden,
                )?;
            } else {
                Self::nvfp4_prefill(
                    session,
                    self.weights.globals.fc[tap_idx],
                    act_bf16,
                    prod_tmp,
                    n,
                    hidden,
                    hidden,
                )?;
                let mut add = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut add, 0, acc_out);
                set_ptr(&mut add, 1, prod_tmp);
                set_i32(&mut add, 2, elems as i32);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashAddF32,
                    [(elems as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut add,
                    3,
                )?;
            }
        }
        self.prefill_mask |= 1u8 << tap_idx;
        Ok(())
    }

    fn nvfp4_prefill(
        session: &MuseGpuSession<'_>,
        binding: DflashNvFp4Binding,
        x: u64,
        out: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), MuseExecError> {
        if m == 0 || n == 0 || k == 0 || n % 16 != 0 || k % 32 != 0 {
            return Err(MuseExecError::InvalidConfig(format!(
                "DFlash NVFP4 GEMM 형상 오류: m={m}, n={n}, k={k}"
            )));
        }
        let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut words, 0, binding.packed);
        set_ptr(&mut words, 1, binding.scales);
        set_ptr(&mut words, 2, x);
        set_ptr(&mut words, 3, out);
        set_i32(&mut words, 4, m as i32);
        set_i32(&mut words, 5, n as i32);
        set_i32(&mut words, 6, k as i32);
        set_f32(&mut words, 7, binding.tensor_scale);
        // Phase 8-1 검증 경로(N64 cp.async MMA)로 m<=16 NVFP4 GEMM을 처리한다.
        // 조건 미충족(작은/비정렬 형상)은 기존 m16_n32/prefill_m64 폴백을 유지한다.
        if m <= 16 && n % 64 == 0 && k % 256 == 0 {
            let split_k = n64_split_k_for(n as u32, k as u32);
            if split_k > 1 {
                let count = m * n;
                let mut zero = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut zero, 0, out);
                set_i32(&mut zero, 1, count as i32);
                session.launch_symbol(
                    &session.modules.gemv,
                    "nvfp4_zero_f32_kernel",
                    [(count as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &mut zero,
                    2,
                )?;
            }
            return session.launch_symbol(
                &session.modules.gemv,
                "nvfp4_mma_m16_n64_bf16_kernel",
                [(n / 64) as u32, split_k, 1],
                [256, 1, 1],
                0,
                &mut words,
                8,
            );
        }
        let (symbol, grid_x) = if m <= 16 && n % 32 == 0 {
            ("nvfp4_prefill_m16_n32_kernel", (n / 32) as u32)
        } else {
            (MuseKernelId::Nvfp4PrefillM64.symbol(), (n / 16) as u32)
        };
        session.launch_symbol(
            &session.modules.gemv,
            symbol,
            [grid_x, 1, 1],
            [256, 1, 1],
            0,
            &mut words,
            8,
        )
    }

    /// BF16 투영 `out[m,n] = x[m,k] * w[n,k]^T`를 cuBLAS Tensor Core로 실행한다.
    /// cuBLAS 미가용 시 기존 dflash BF16 SIMT 커널로 폴백한다.
    fn bf16_gemm(
        session: &MuseGpuSession<'_>,
        x: u64,
        w: u64,
        out: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), MuseExecError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if let Some(cublas) = session.cublas_bf16.as_ref() {
            // out[m,n] row-major == C[n,m] col-major: C = W * X^T.
            // W row-major [n,k]는 col-major [k,n]이므로 transa=1로 W[n,k]를 얻는다.
            unsafe {
                cublas
                    .gemm_strided_batched(
                        1,
                        0,
                        n,
                        m,
                        k,
                        1.0,
                        w as *const u8,
                        k,
                        0,
                        x as *const u8,
                        k,
                        0,
                        0.0,
                        out as *mut f32,
                        n,
                        0,
                        1,
                        session.stream.handle(),
                    )
                    .map_err(|err| {
                        MuseExecError::InvalidConfig(format!("DFlash BF16 GEMM: {err}"))
                    })?;
            }
            return Ok(());
        }
        let mut args = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut args, 0, x);
        set_ptr(&mut args, 1, w);
        set_ptr(&mut args, 2, out);
        set_i32(&mut args, 3, m as i32);
        set_i32(&mut args, 4, n as i32);
        set_i32(&mut args, 5, k as i32);
        Self::launch_dflash(
            session,
            MuseKernelId::DflashBf16Gemm,
            [(n as u32).div_ceil(2), 1, 1],
            [512, 1, 1],
            &mut args,
            6,
        )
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
        session.driver.ctx_set_current(session.context as CUcontext)?;
        let base = self.scratch.as_raw();
        let layout = self.layout;
        let shape = self.weights.shape;
        let hidden = layout.hidden;
        let q_dim = shape.q_dim()? as usize;
        let kv_dim = shape.kv_dim()? as usize;
        let _ = q_dim;
        let eps = DFLASH_RMS_EPS;
        let theta = DFLASH_ROPE_THETA;
        let cells = layout.ring_cells as i32;
        let n_kv = shape.num_kv_heads as i32;
        let head_dim = shape.head_dim as i32;
        let ptr = |off: u64| -> u64 { base + off };

        let mut pos_bytes = vec![0u8; rows * 4];
        for i in 0..rows {
            let p = (start_pos + i as i64) as i32;
            pos_bytes[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
        session
            .driver
            .memcpy_h2d_async_at(ptr(layout.ctx_pos), &pos_bytes, &session.stream)?;

        let tap_stride = DFLASH_CAPTURE_ROWS as u64 * hidden as u64 * 4;
        let row_bytes = hidden as u64 * 4;
        for j in 0..5usize {
            let tap_base = ptr(layout.taps + j as u64 * tap_stride);
            let tap_ptr = match &selection {
                CommitPathSelection::Host(list) => {
                    // 선택된 경로 행만 선할당 prefill_acc로 모아 연속 행으로 투영한다.
                    let compact = self.prefill_acc.as_raw();
                    for (i, &node) in list.iter().enumerate() {
                        let src = tap_base + node as u64 * row_bytes;
                        let dst = compact + i as u64 * row_bytes;
                        session.driver.memcpy_dtod_async_at(
                            dst,
                            src,
                            row_bytes as usize,
                            &session.stream,
                        )?;
                    }
                    compact
                }
                CommitPathSelection::Device { ptr: indices_dev, .. } => {
                    // 비연속 경로 노드를 GPU D2D Gather 커널 1회로 압축한다.
                    let compact = self.prefill_acc.as_raw();
                    let mut gwords = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                    set_ptr(&mut gwords, 0, tap_base);
                    set_ptr(&mut gwords, 1, compact);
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
                    compact
                }
                CommitPathSelection::All => tap_base,
            };
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, tap_ptr);
            set_ptr(&mut words, 1, ptr(layout.ctx_act_bf16));
            set_i32(&mut words, 2, (rows * hidden) as i32);
            Self::launch_dflash(
                session,
                MuseKernelId::DflashF32ToBf16,
                [((rows * hidden) as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                &mut words,
                3,
            )?;
            let out = if j == 0 {
                ptr(layout.ctx_dacc)
            } else {
                ptr(layout.ctx_tmp)
            };
            Self::nvfp4_prefill(
                session,
                self.weights.globals.fc[j],
                ptr(layout.ctx_act_bf16),
                out,
                rows,
                hidden,
                hidden,
            )?;
            if j > 0 {
                let mut add = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut add, 0, ptr(layout.ctx_dacc));
                set_ptr(&mut add, 1, ptr(layout.ctx_tmp));
                set_i32(&mut add, 2, (rows * hidden) as i32);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashAddF32,
                    [((rows * hidden) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut add,
                    3,
                )?;
            }
        }

        // hidden_norm 적용(FP32/ BF16 동시 출력 중 BF16만 사용)
        {
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, ptr(layout.ctx_dacc));
            set_ptr(&mut words, 1, self.weights.globals.hidden_norm);
            set_ptr(&mut words, 2, 0);
            set_ptr(&mut words, 3, ptr(layout.ctx_act_bf16));
            set_i32(&mut words, 4, rows as i32);
            set_i32(&mut words, 5, hidden as i32);
            set_f32(&mut words, 6, eps);
            Self::launch_dflash(
                session,
                MuseKernelId::DflashRmsNorm,
                [rows as u32, 1, 1],
                [256, 1, 1],
                &mut words,
                7,
            )?;
        }

        for l in 0..shape.layers as usize {
            let layer = &self.weights.layers[l];
            Self::nvfp4_prefill(
                session,
                layer.attn_k,
                ptr(layout.ctx_act_bf16),
                ptr(layout.ctx_k),
                rows,
                kv_dim,
                hidden,
            )?;
            Self::nvfp4_prefill(
                session,
                layer.attn_v,
                ptr(layout.ctx_act_bf16),
                ptr(layout.ctx_v),
                rows,
                kv_dim,
                hidden,
            )?;
            let ring_off = l as u64 * layout.ring_layer_bytes;
            let k_ring = ptr(layout.ring_k + ring_off);
            let v_ring = ptr(layout.ring_v + ring_off);
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, ptr(layout.ctx_k));
            set_ptr(&mut words, 1, ptr(layout.ctx_v));
            set_ptr(&mut words, 2, layer.attn_k_norm_weight);
            set_ptr(&mut words, 3, k_ring);
            set_ptr(&mut words, 4, v_ring);
            set_ptr(&mut words, 5, ptr(layout.ctx_pos));
            set_i32(&mut words, 6, rows as i32);
            set_i32(&mut words, 7, n_kv);
            set_i32(&mut words, 8, head_dim);
            set_i32(&mut words, 9, cells);
            set_f32(&mut words, 10, eps);
            set_f32(&mut words, 11, theta);
            Self::launch_dflash(
                session,
                MuseKernelId::DflashKvPrepare,
                [rows as u32, shape.num_kv_heads, 1],
                [shape.head_dim, 1, 1],
                &mut words,
                12,
            )?;
        }

        if start_pos == 0 || start_pos > self.ring_end || start_pos < self.ring_from {
            self.ring_from = start_pos;
        }
        self.ring_end = start_pos + rows as i64;
        self.captured_rows = 0;
        self.capture_mask = 0;
        Ok(())
    }

    fn commit_prefill_rows(
        &mut self,
        session: &MuseGpuSession<'_>,
        start_pos: i64,
        rows: usize,
    ) -> Result<(), MuseExecError> {
        if rows > self.prefill_capacity_rows {
            return Err(MuseExecError::InvalidConfig(format!(
                "DFlash 프리필 커밋 행 수 초과: {rows}"
            )));
        }
        if self.prefill_rows != rows || self.prefill_mask != 0x1f {
            // 탭 누적이 불완전하면 링 갱신을 생략한다(안전 폴백).
            return Ok(());
        }
        session.driver.ctx_set_current(session.context as CUcontext)?;
        let base = self.scratch.as_raw();
        let layout = self.layout;
        let shape = self.weights.shape;
        let hidden = layout.hidden;
        let kv_dim = shape.kv_dim()? as usize;
        let eps = DFLASH_RMS_EPS;
        let theta = DFLASH_ROPE_THETA;
        let cells = layout.ring_cells as i32;
        let n_kv = shape.num_kv_heads as i32;
        let head_dim = shape.head_dim as i32;
        let ptr = |off: u64| -> u64 { base + off };
        let row_f32_bytes = hidden as u64 * 4;
        let prefill_base = self.prefill_acc.as_raw();
        for row0 in (0..rows).step_by(DFLASH_CAPTURE_ROWS) {
            let n = (rows - row0).min(DFLASH_CAPTURE_ROWS);
            let chunk_pos = start_pos + row0 as i64;
            let mut pos_bytes = vec![0u8; n * 4];
            for i in 0..n {
                let p = (chunk_pos + i as i64) as i32;
                pos_bytes[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
            }
            session
                .driver
                .memcpy_h2d_async_at(ptr(layout.ctx_pos), &pos_bytes, &session.stream)?;
            let acc = prefill_base
                .checked_add(row0 as u64 * row_f32_bytes)
                .ok_or_else(|| MuseExecError::InvalidConfig("DFlash 프리필 커밋 포인터 오버플로".into()))?;
            {
                let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut words, 0, acc);
                set_ptr(&mut words, 1, self.weights.globals.hidden_norm);
                set_ptr(&mut words, 2, 0);
                set_ptr(&mut words, 3, ptr(layout.ctx_act_bf16));
                set_i32(&mut words, 4, n as i32);
                set_i32(&mut words, 5, hidden as i32);
                set_f32(&mut words, 6, eps);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashRmsNorm,
                    [n as u32, 1, 1],
                    [256, 1, 1],
                    &mut words,
                    7,
                )?;
            }
            for l in 0..shape.layers as usize {
                let layer = &self.weights.layers[l];
                Self::nvfp4_prefill(
                    session,
                    layer.attn_k,
                    ptr(layout.ctx_act_bf16),
                    ptr(layout.ctx_k),
                    n,
                    kv_dim,
                    hidden,
                )?;
                Self::nvfp4_prefill(
                    session,
                    layer.attn_v,
                    ptr(layout.ctx_act_bf16),
                    ptr(layout.ctx_v),
                    n,
                    kv_dim,
                    hidden,
                )?;
                let ring_off = l as u64 * layout.ring_layer_bytes;
                let k_ring = ptr(layout.ring_k + ring_off);
                let v_ring = ptr(layout.ring_v + ring_off);
                let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut words, 0, ptr(layout.ctx_k));
                set_ptr(&mut words, 1, ptr(layout.ctx_v));
                set_ptr(&mut words, 2, layer.attn_k_norm_weight);
                set_ptr(&mut words, 3, k_ring);
                set_ptr(&mut words, 4, v_ring);
                set_ptr(&mut words, 5, ptr(layout.ctx_pos));
                set_i32(&mut words, 6, n as i32);
                set_i32(&mut words, 7, n_kv);
                set_i32(&mut words, 8, head_dim);
                set_i32(&mut words, 9, cells);
                set_f32(&mut words, 10, eps);
                set_f32(&mut words, 11, theta);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashKvPrepare,
                    [n as u32, shape.num_kv_heads, 1],
                    [shape.head_dim, 1, 1],
                    &mut words,
                    12,
                )?;
            }
        }
        if start_pos == 0 || start_pos > self.ring_end || start_pos < self.ring_from {
            self.ring_from = start_pos;
        }
        self.ring_end = start_pos + rows as i64;
        self.prefill_rows = 0;
        self.prefill_mask = 0;
        self.captured_rows = 0;
        self.capture_mask = 0;
        Ok(())
    }

    fn draft_graph_key(target: &MuseVramWeights<'_>) -> DraftGraphKey {
        DraftGraphKey {
            embedding_ptr: target.embedding_ptr,
            embedding_scales_ptr: target.embedding_scales_ptr,
            lm_head_ptr: target.lm_head_ptr,
            lm_head_scales_ptr: target.lm_head_scales_ptr,
            embedding_tensor_scale_bits: target.embedding_tensor_scale.to_bits(),
            lm_head_tensor_scale_bits: target.lm_head_tensor_scale.to_bits(),
        }
    }

    /// 앵커 토큰 뒤 최대 `max_drafts`개의 초안을 DFlash2 5층 순전파로 생성한다.
    ///
    /// 매 창 바뀌는 입력은 그래프 밖에서 선할당 디바이스 버퍼로 H2D 갱신하고,
    /// 캡처된 단일 그래프는 `cuGraphLaunch`로 재생한다(실패 시 eager 폴백).
    pub fn draft(
        &mut self,
        session: &MuseGpuSession<'a>,
        target: Option<&MuseVramWeights<'_>>,
        target_fitq: Option<&FitqVramWeights<'_>>,
        anchor: u32,
        position: u32,
        max_drafts: usize,
        sampling: Option<DflashDraftSampling>,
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
                    if let Some(bytes) = tf.embedding_host_row(tok as u32) {
                        for c in 0..layout.hidden {
                            let b0 = [bytes[c * 2], bytes[c * 2 + 1]];
                            let v = u16::from_le_bytes(b0);
                            host[i * layout.hidden + c] = f32::from_bits((v as u32) << 16);
                        }
                    }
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
        let mode = usize::from(topkp);
        let key = if let Some(tf) = target_fitq {
            DraftGraphKey {
                embedding_ptr: tf.embedding_ptr.unwrap_or(0),
                embedding_scales_ptr: tf.lm_head.s_row,
                lm_head_ptr: tf.lm_head.streams,
                lm_head_scales_ptr: tf.lm_head.sign_in,
                embedding_tensor_scale_bits: tf.lm_head.unit.to_bits(),
                lm_head_tensor_scale_bits: tf.lm_head.rot_in,
            }
        } else {
            let t = target.ok_or_else(|| {
                MuseExecError::InvalidConfig("NVFP4 드래프터 타깃 바인딩 누락".into())
            })?;
            Self::draft_graph_key(t)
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
                match session.capture_graph(|s| self.launch_draft_kernels(s, target, target_fitq, topkp)) {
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
            self.launch_draft_kernels(session, target, target_fitq, topkp)?;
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
        session: &MuseGpuSession<'a>,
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
        topkp: bool,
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
            // attention norm -> xn(FP32) + act_bf16(BF16)
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.x));
                set_ptr(&mut w, 1, layer.attn_norm);
                set_ptr(&mut w, 2, ptr(layout.xn));
                set_ptr(&mut w, 3, ptr(layout.act_bf16));
                set_i32(&mut w, 4, b as i32);
                set_i32(&mut w, 5, hidden as i32);
                set_f32(&mut w, 6, eps);
                Self::launch_dflash(session, MuseKernelId::DflashRmsNorm, [b as u32, 1, 1], [256, 1, 1], &mut w, 7)?;
            }
            self.fitq_linear_from_bf16(session, &layer.attn_conv, ptr(layout.act_bf16), ptr(layout.dyn_buf), b)?;
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.xn));
                set_ptr(&mut w, 1, ptr(layout.dyn_buf));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, layer.attn_conv_base);
                set_ptr(&mut w, 4, ptr(layout.bh));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 0);
                Self::launch_dflash(session, MuseKernelId::DflashDynConv2, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 9)?;
            }
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bh));
                set_ptr(&mut w, 1, ptr(layout.act_bf16));
                set_i32(&mut w, 2, (b * hidden) as i32);
                Self::launch_dflash(session, MuseKernelId::DflashF32ToBf16, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 3)?;
            }
            self.fitq_linear_from_bf16(session, &layer.attn_q, ptr(layout.act_bf16), ptr(layout.bq), b)?;
            self.fitq_linear_from_bf16(session, &layer.attn_k, ptr(layout.act_bf16), ptr(layout.bk), b)?;
            self.fitq_linear_from_bf16(session, &layer.attn_v, ptr(layout.act_bf16), ptr(layout.bv), b)?;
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
                Self::launch_dflash(session, MuseKernelId::DflashAttn, [b as u32, shape.num_q_heads, 1], [32, 1, 1], &mut w, 12)?;
            }
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bao));
                set_ptr(&mut w, 1, ptr(layout.act_bf16));
                set_i32(&mut w, 2, (b * q_dim) as i32);
                Self::launch_dflash(session, MuseKernelId::DflashF32ToBf16, [((b * q_dim) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 3)?;
            }
            self.fitq_linear_from_bf16(session, &layer.attn_o, ptr(layout.act_bf16), ptr(layout.btmp), b)?;
            {
                let dyn_off = layout.dyn_buf + (2 * groups * 4) as u64;
                let base_off = layer.attn_conv_base + (2 * hidden * 2) as u64;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.btmp));
                set_ptr(&mut w, 1, ptr(dyn_off));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, base_off);
                set_ptr(&mut w, 4, ptr(layout.bh));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 0);
                Self::launch_dflash(session, MuseKernelId::DflashDynConv2, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 9)?;
                let mut add = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut add, 0, ptr(layout.x));
                set_ptr(&mut add, 1, ptr(layout.bh));
                set_i32(&mut add, 2, (b * hidden) as i32);
                Self::launch_dflash(session, MuseKernelId::DflashAddF32, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut add, 3)?;
            }
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.x));
                set_ptr(&mut w, 1, layer.post_attention_norm);
                set_ptr(&mut w, 2, ptr(layout.xn));
                set_ptr(&mut w, 3, ptr(layout.act_bf16));
                set_i32(&mut w, 4, b as i32);
                set_i32(&mut w, 5, hidden as i32);
                set_f32(&mut w, 6, eps);
                Self::launch_dflash(session, MuseKernelId::DflashRmsNorm, [b as u32, 1, 1], [256, 1, 1], &mut w, 7)?;
            }
            self.fitq_linear_from_bf16(session, &layer.ffn_conv, ptr(layout.act_bf16), ptr(layout.dyn_buf), b)?;
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.xn));
                set_ptr(&mut w, 1, ptr(layout.dyn_buf));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, layer.ffn_conv_base);
                set_ptr(&mut w, 4, ptr(layout.bh));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 0);
                Self::launch_dflash(session, MuseKernelId::DflashDynConv2, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 9)?;
            }
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bh));
                set_ptr(&mut w, 1, ptr(layout.act_bf16));
                set_i32(&mut w, 2, (b * hidden) as i32);
                Self::launch_dflash(session, MuseKernelId::DflashF32ToBf16, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 3)?;
            }
            self.fitq_linear_from_bf16(session, &layer.ffn_gate, ptr(layout.act_bf16), ptr(layout.gate), b)?;
            self.fitq_linear_from_bf16(session, &layer.ffn_up, ptr(layout.act_bf16), ptr(layout.up), b)?;
            {
                let n = (b * inter) as i32;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.gate));
                set_ptr(&mut w, 1, ptr(layout.up));
                set_ptr(&mut w, 2, ptr(layout.act_bf16));
                set_i32(&mut w, 3, n);
                session.launch_symbol(&session.modules.swiglu, MuseKernelId::SwiGluBf16.symbol(), [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, &mut w, 4)?;
            }
            self.fitq_linear_from_bf16(session, &layer.ffn_down, ptr(layout.act_bf16), ptr(layout.btmp), b)?;
            {
                let dyn_off = layout.dyn_buf + (2 * groups * 4) as u64;
                let base_off = layer.ffn_conv_base + (2 * hidden * 2) as u64;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.btmp));
                set_ptr(&mut w, 1, ptr(dyn_off));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, base_off);
                set_ptr(&mut w, 4, ptr(layout.bh));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 0);
                Self::launch_dflash(session, MuseKernelId::DflashDynConv2, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut w, 9)?;
                let mut add = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut add, 0, ptr(layout.x));
                set_ptr(&mut add, 1, ptr(layout.bh));
                set_i32(&mut add, 2, (b * hidden) as i32);
                Self::launch_dflash(session, MuseKernelId::DflashAddF32, [((b * hidden) as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut add, 3)?;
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
        // 모델 LM-head raw logits [rh, MUSE_VOCAB_SIZE] (FITQ plain8)
        self.fitq_linear_from_bf16(session, &target_fitq.lm_head, ptr(layout.normed_bf16), ptr(layout.hraw), rh)?;
        // selector.hidden [rh, rank] (FITQ plain8, rot_in=1)
        self.fitq_linear_from_bf16(session, &fitq.selector_hidden, ptr(layout.normed_bf16), ptr(layout.sel_f32), rh)?;
        {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.hraw));
            set_i32(&mut w, 1, rh as i32);
            set_i32(&mut w, 2, MUSE_VOCAB_SIZE as i32);
            set_i32(&mut w, 3, shape.vocab_size as i32);
            set_i32(&mut w, 4, shape.selector_top_k as i32);
            set_ptr(&mut w, 5, ptr(layout.top_ids));
            set_ptr(&mut w, 6, ptr(layout.top_lp));
            Self::launch_dflash(session, MuseKernelId::DflashSelectorTopK, [rh as u32, 1, 1], [256, 1, 1], &mut w, 7)?;
        }
        {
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
            Self::launch_dflash(session, MuseKernelId::DflashSelectorCompat, [rh as u32, 1, 1], [256, 1, 1], &mut w, 9)?;
        }
        if topkp {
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
        target: Option<&MuseVramWeights<'_>>,
        target_fitq: Option<&FitqVramWeights<'_>>,
        topkp: bool,
    ) -> Result<(), MuseExecError> {
        if self.fitq.is_some() {
            let tf = target_fitq.ok_or_else(|| {
                MuseExecError::InvalidConfig("FITQ 드래프터 타깃 바인딩 누락".into())
            })?;
            return self.launch_fitq_draft_kernels(session, tf, topkp);
        }
        let target = target.ok_or_else(|| {
            MuseExecError::InvalidConfig("NVFP4 드래프터 타깃 바인딩 누락".into())
        })?;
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

        // 블록 임베딩(모델 NVFP4 임베딩, 정규화 없음)
        {
            let mut words = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut words, 0, ptr(layout.block_tok));
            set_ptr(&mut words, 1, target.embedding_ptr);
            set_ptr(&mut words, 2, target.embedding_scales_ptr);
            set_ptr(&mut words, 3, ptr(layout.x));
            set_i32(&mut words, 4, b as i32);
            set_i32(&mut words, 5, MUSE_VOCAB_SIZE as i32);
            set_i32(&mut words, 6, hidden as i32);
            set_f32(&mut words, 7, target.embedding_tensor_scale);
            Self::launch_dflash(
                session,
                MuseKernelId::DflashEmbedRows,
                [b as u32, 1, 1],
                [256, 1, 1],
                &mut words,
                8,
            )?;
        }

        for l in 0..shape.layers as usize {
            let layer = &self.weights.layers[l];
            // attention norm -> xn(FP32) + act_bf16
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.x));
                set_ptr(&mut w, 1, layer.attn_norm_weight);
                set_ptr(&mut w, 2, ptr(layout.xn));
                set_ptr(&mut w, 3, ptr(layout.act_bf16));
                set_i32(&mut w, 4, b as i32);
                set_i32(&mut w, 5, hidden as i32);
                set_f32(&mut w, 6, eps);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashRmsNorm,
                    [b as u32, 1, 1],
                    [256, 1, 1],
                    &mut w,
                    7,
                )?;
            }
            // ConvA: act_bf16 [B,H] x [dyn,H]^T -> dyn [B,dyn]
            Self::bf16_gemm(
                session,
                ptr(layout.act_bf16),
                layer.attn_conv_weight,
                ptr(layout.dyn_buf),
                b,
                dyn_dim,
                hidden,
            )?;
            // prepare dynamic conv: xn -> bh
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.xn));
                set_ptr(&mut w, 1, ptr(layout.dyn_buf));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, layer.attn_conv_base);
                set_ptr(&mut w, 4, ptr(layout.bh));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 0);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashDynConv2,
                    [((b * hidden) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut w,
                    9,
                )?;
            }
            // pack bh -> act_bf16
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bh));
                set_ptr(&mut w, 1, ptr(layout.act_bf16));
                set_i32(&mut w, 2, (b * hidden) as i32);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashF32ToBf16,
                    [((b * hidden) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut w,
                    3,
                )?;
            }
            Self::nvfp4_prefill(
                session,
                layer.attn_q,
                ptr(layout.act_bf16),
                ptr(layout.bq),
                b,
                q_dim,
                hidden,
            )?;
            Self::nvfp4_prefill(
                session,
                layer.attn_k,
                ptr(layout.act_bf16),
                ptr(layout.bk),
                b,
                kv_dim,
                hidden,
            )?;
            Self::nvfp4_prefill(
                session,
                layer.attn_v,
                ptr(layout.act_bf16),
                ptr(layout.bv),
                b,
                kv_dim,
                hidden,
            )?;
            // Q norm + RoPE
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bq));
                set_ptr(&mut w, 1, layer.attn_q_norm_weight);
                set_ptr(&mut w, 2, ptr(layout.bqo));
                set_ptr(&mut w, 3, ptr(layout.block_pos));
                set_i32(&mut w, 4, b as i32);
                set_i32(&mut w, 5, n_head);
                set_i32(&mut w, 6, head_dim);
                set_f32(&mut w, 7, eps);
                set_f32(&mut w, 8, theta);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashQPrepare,
                    [b as u32, shape.num_q_heads, 1],
                    [shape.head_dim, 1, 1],
                    &mut w,
                    9,
                )?;
            }
            let ring_off = l as u64 * layout.ring_layer_bytes;
            let k_ring = ptr(layout.ring_k + ring_off);
            let v_ring = ptr(layout.ring_v + ring_off);
            // K/V norm + RoPE + ring 저장
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bk));
                set_ptr(&mut w, 1, ptr(layout.bv));
                set_ptr(&mut w, 2, layer.attn_k_norm_weight);
                set_ptr(&mut w, 3, k_ring);
                set_ptr(&mut w, 4, v_ring);
                set_ptr(&mut w, 5, ptr(layout.block_pos));
                set_i32(&mut w, 6, b as i32);
                set_i32(&mut w, 7, n_kv);
                set_i32(&mut w, 8, head_dim);
                set_i32(&mut w, 9, cells);
                set_f32(&mut w, 10, eps);
                set_f32(&mut w, 11, theta);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashKvPrepare,
                    [b as u32, shape.num_kv_heads, 1],
                    [shape.head_dim, 1, 1],
                    &mut w,
                    12,
                )?;
            }
            // attention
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
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashAttn,
                    [b as u32, shape.num_q_heads, 1],
                    [32, 1, 1],
                    &mut w,
                    12,
                )?;
            }
            // pack attention output -> act_bf16
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bao));
                set_ptr(&mut w, 1, ptr(layout.act_bf16));
                set_i32(&mut w, 2, (b * q_dim) as i32);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashF32ToBf16,
                    [((b * q_dim) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut w,
                    3,
                )?;
            }
            Self::nvfp4_prefill(
                session,
                layer.attn_output,
                ptr(layout.act_bf16),
                ptr(layout.btmp),
                b,
                hidden,
                q_dim,
            )?;
            // finish attention dynamic conv + residual
            {
                let dyn_off = layout.dyn_buf + (2 * groups * 4) as u64;
                let base_off = layer.attn_conv_base + (2 * hidden * 2) as u64;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.btmp));
                set_ptr(&mut w, 1, ptr(dyn_off));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, base_off);
                set_ptr(&mut w, 4, ptr(layout.bh));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 0);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashDynConv2,
                    [((b * hidden) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut w,
                    9,
                )?;
                let mut add = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut add, 0, ptr(layout.x));
                set_ptr(&mut add, 1, ptr(layout.bh));
                set_i32(&mut add, 2, (b * hidden) as i32);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashAddF32,
                    [((b * hidden) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut add,
                    3,
                )?;
            }
            // FFN norm -> xn + act_bf16
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.x));
                set_ptr(&mut w, 1, layer.post_attention_norm_weight);
                set_ptr(&mut w, 2, ptr(layout.xn));
                set_ptr(&mut w, 3, ptr(layout.act_bf16));
                set_i32(&mut w, 4, b as i32);
                set_i32(&mut w, 5, hidden as i32);
                set_f32(&mut w, 6, eps);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashRmsNorm,
                    [b as u32, 1, 1],
                    [256, 1, 1],
                    &mut w,
                    7,
                )?;
            }
            // ConvF projection -> dyn
            Self::bf16_gemm(
                session,
                ptr(layout.act_bf16),
                layer.ffn_conv_weight,
                ptr(layout.dyn_buf),
                b,
                dyn_dim,
                hidden,
            )?;
            // prepare FFN conv -> bh
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.xn));
                set_ptr(&mut w, 1, ptr(layout.dyn_buf));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, layer.ffn_conv_base);
                set_ptr(&mut w, 4, ptr(layout.bh));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 0);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashDynConv2,
                    [((b * hidden) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut w,
                    9,
                )?;
            }
            // pack bh -> act_bf16
            {
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.bh));
                set_ptr(&mut w, 1, ptr(layout.act_bf16));
                set_i32(&mut w, 2, (b * hidden) as i32);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashF32ToBf16,
                    [((b * hidden) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut w,
                    3,
                )?;
            }
            Self::nvfp4_prefill(
                session,
                layer.ffn_gate,
                ptr(layout.act_bf16),
                ptr(layout.gate),
                b,
                inter,
                hidden,
            )?;
            Self::nvfp4_prefill(
                session,
                layer.ffn_up,
                ptr(layout.act_bf16),
                ptr(layout.up),
                b,
                inter,
                hidden,
            )?;
            // SwiGLU -> act_bf16 [B, inter]
            {
                let n = (b * inter) as i32;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.gate));
                set_ptr(&mut w, 1, ptr(layout.up));
                set_ptr(&mut w, 2, ptr(layout.act_bf16));
                set_i32(&mut w, 3, n);
                session.launch_symbol(
                    &session.modules.swiglu,
                    MuseKernelId::SwiGluBf16.symbol(),
                    [(n as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &mut w,
                    4,
                )?;
            }
            Self::nvfp4_prefill(
                session,
                layer.ffn_down,
                ptr(layout.act_bf16),
                ptr(layout.btmp),
                b,
                hidden,
                inter,
            )?;
            // finish FFN conv + residual
            {
                let dyn_off = layout.dyn_buf + (2 * groups * 4) as u64;
                let base_off = layer.ffn_conv_base + (2 * hidden * 2) as u64;
                let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut w, 0, ptr(layout.btmp));
                set_ptr(&mut w, 1, ptr(dyn_off));
                set_i32(&mut w, 2, dyn_dim as i32);
                set_ptr(&mut w, 3, base_off);
                set_ptr(&mut w, 4, ptr(layout.bh));
                set_i32(&mut w, 5, b as i32);
                set_i32(&mut w, 6, hidden as i32);
                set_i32(&mut w, 7, conv_group);
                set_i32(&mut w, 8, 0);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashDynConv2,
                    [((b * hidden) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut w,
                    9,
                )?;
                let mut add = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
                set_ptr(&mut add, 0, ptr(layout.x));
                set_ptr(&mut add, 1, ptr(layout.bh));
                set_i32(&mut add, 2, (b * hidden) as i32);
                Self::launch_dflash(
                    session,
                    MuseKernelId::DflashAddF32,
                    [((b * hidden) as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &mut add,
                    3,
                )?;
            }
        }

        // 초안 행(앵커 제외 rows 1..B-1) 정규화
        let rh = b - 1;
        {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.x + (hidden * 4) as u64));
            set_ptr(&mut w, 1, self.weights.globals.norm);
            set_ptr(&mut w, 2, 0);
            set_ptr(&mut w, 3, ptr(layout.normed_bf16));
            set_i32(&mut w, 4, rh as i32);
            set_i32(&mut w, 5, hidden as i32);
            set_f32(&mut w, 6, eps);
            Self::launch_dflash(
                session,
                MuseKernelId::DflashRmsNorm,
                [rh as u32, 1, 1],
                [256, 1, 1],
                &mut w,
                7,
            )?;
        }
        // 모델 LM-head raw logits [rh, MUSE_VOCAB_SIZE]
        Self::nvfp4_prefill(
            session,
            DflashNvFp4Binding {
                packed: target.lm_head_ptr,
                scales: target.lm_head_scales_ptr,
                tensor_scale: target.lm_head_tensor_scale,
            },
            ptr(layout.normed_bf16),
            ptr(layout.hraw),
            rh,
            MUSE_VOCAB_SIZE as usize,
            hidden,
        )?;
        // selector.hidden BF16 GEMM [rh, rank] (greedy/topkp 공통)
        Self::bf16_gemm(
            session,
            ptr(layout.normed_bf16),
            self.weights.globals.selector_hidden,
            ptr(layout.sel_f32),
            rh,
            rank,
            hidden,
        )?;
        // top-k logprobs (깊이별 후보 확률; greedy/topkp 공통)
        {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.hraw));
            set_i32(&mut w, 1, rh as i32);
            set_i32(&mut w, 2, MUSE_VOCAB_SIZE as i32);
            set_i32(&mut w, 3, shape.vocab_size as i32);
            set_i32(&mut w, 4, shape.selector_top_k as i32);
            set_ptr(&mut w, 5, ptr(layout.top_ids));
            set_ptr(&mut w, 6, ptr(layout.top_lp));
            Self::launch_dflash(
                session,
                MuseKernelId::DflashSelectorTopK,
                [rh as u32, 1, 1],
                [256, 1, 1],
                &mut w,
                7,
            )?;
        }
        // 깊이별 후보 간 pairwise selector 호환성 점수 행렬(DDTree Best-First용)
        {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.sel_f32));
            set_ptr(&mut w, 1, self.weights.globals.selector_pred);
            set_ptr(&mut w, 2, self.weights.globals.selector_succ);
            set_i32(&mut w, 3, rank as i32);
            set_ptr(&mut w, 4, ptr(layout.top_ids));
            set_i32(&mut w, 5, rh as i32);
            set_i32(&mut w, 6, shape.selector_top_k as i32);
            set_ptr(&mut w, 7, self.draft_params_dev.as_raw());
            set_ptr(&mut w, 8, self.compat_dev.as_raw());
            Self::launch_dflash(
                session,
                MuseKernelId::DflashSelectorCompat,
                [rh as u32, 1, 1],
                [256, 1, 1],
                &mut w,
                9,
            )?;
        }
        if topkp {
            let shared_mem_bytes =
                sample_topkp_bitset_bytes(shape.vocab_size as usize)?;
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.hraw));
            set_i32(&mut w, 1, rh as i32);
            set_i32(&mut w, 2, MUSE_VOCAB_SIZE as i32);
            set_i32(&mut w, 3, shape.vocab_size as i32);
            set_ptr(&mut w, 4, ptr(layout.draft_ids));
            set_ptr(&mut w, 5, self.q_pairs.as_raw());
            set_ptr(&mut w, 6, self.draft_rng_dev.as_raw());
            set_ptr(&mut w, 7, self.draft_cfg_dev.as_raw());
            session.launch_symbol(
                &session.modules.embed_lmhead,
                "draft_sample_topkp_f32_kernel",
                [rh as u32, 1, 1],
                [SAMPLE_TOPK_BLOCK_THREADS, 1, 1],
                shared_mem_bytes,
                &mut w,
                8,
            )?;
        } else {
            // selector path (greedy 초안 토큰 선택)
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            set_ptr(&mut w, 0, ptr(layout.sel_f32));
            set_ptr(&mut w, 1, self.weights.globals.selector_pred);
            set_ptr(&mut w, 2, self.weights.globals.selector_succ);
            set_i32(&mut w, 3, rank as i32);
            set_ptr(&mut w, 4, ptr(layout.top_ids));
            set_ptr(&mut w, 5, ptr(layout.top_lp));
            set_i32(&mut w, 6, rh as i32);
            set_i32(&mut w, 7, shape.selector_top_k as i32);
            set_ptr(&mut w, 8, self.draft_params_dev.as_raw());
            set_ptr(&mut w, 9, ptr(layout.draft_ids));
            set_ptr(&mut w, 10, ptr(layout.draft_conf));
            Self::launch_dflash(
                session,
                MuseKernelId::DflashSelectorPath,
                [1, 1, 1],
                [256, 1, 1],
                &mut w,
                11,
            )?;
        }

        Ok(())
    }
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

/// N64/K256 cp.async 커널의 split_k를 결정한다(N/64<164 층은 블록 수를 채운다).
fn n64_split_k_for(n_rows: u32, k: u32) -> u32 {
    n64_split_k_for_tile(n_rows, k, 256)
}

/// N64/Ktile 커널의 split_k(N/64<164 층은 164 블록을 채워 2 blocks/SM 포화).
fn n64_split_k_for_tile(n_rows: u32, k: u32, tile_k: u32) -> u32 {
    let num_tiles = k / tile_k;
    if num_tiles == 0 {
        return 1;
    }
    let grid_x = n_rows / 64;
    if grid_x == 0 || grid_x >= 164 {
        return 1;
    }
    ((164 + grid_x - 1) / grid_x).min(num_tiles).max(1)
}

/// `MuseGpuExecutor`가 로드할 기본 cubin 레지스트리(빌드 매니페스트)를 반환한다.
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
    fn embed_lmhead_nvfp4_kernels_are_registered() {
        assert_eq!(
            MuseKernelId::TokenEmbdLookupNvfp4.registry_kernel_id(),
            Some(KernelId::TokenEmbdLookupNvfp4)
        );
        assert_eq!(
            MuseKernelId::LmHeadGemvNvfp4F32.registry_kernel_id(),
            Some(KernelId::LmHeadGemvNvfp4F32)
        );
        assert_eq!(
            MuseKernelId::TokenEmbdLookupNvfp4.symbol(),
            "token_embd_lookup_nvfp4_kernel"
        );
        assert_eq!(
            MuseKernelId::LmHeadGemvNvfp4F32.symbol(),
            "lm_head_gemv_nvfp4_f32_kernel"
        );
        assert_eq!(
            MuseKernelId::ArgmaxF32.registry_kernel_id(),
            Some(KernelId::ArgmaxF32)
        );
        assert_eq!(MuseKernelId::ArgmaxF32.symbol(), "argmax_f32_kernel");
        assert_eq!(
            MuseKernelId::ArgmaxF32.artifact_stems(),
            &["embed_lmhead"]
        );
        assert_eq!(KernelId::ArgmaxF32.source_file(), "embed_lmhead.cu");
        assert_eq!(
            MuseKernelId::TokenEmbdLookupNvfp4.artifact_stems(),
            &["embed_lmhead"]
        );
        assert_eq!(KernelId::TokenEmbdLookupNvfp4.source_file(), "embed_lmhead.cu");
        assert_eq!(
            KernelId::LmHeadGemvNvfp4F32.symbol(),
            "lm_head_gemv_nvfp4_f32_kernel"
        );
        assert_eq!(
            MuseKernelId::SampleTopkpF32.registry_kernel_id(),
            Some(KernelId::LmHeadSampleTopkpF32)
        );
        assert_eq!(
            MuseKernelId::SampleTopkpF32.symbol(),
            "lm_head_sample_topkp_f32_kernel"
        );
        assert_eq!(
            MuseKernelId::TopkpFinalize.registry_kernel_id(),
            Some(KernelId::LmHeadTopkpFinalize)
        );
        assert_eq!(
            MuseKernelId::TopkpFinalize.symbol(),
            "lm_head_topkp_finalize_kernel"
        );
        let embed_src = include_str!("../../../kernels/sm86/embed_lmhead.cu");
        assert!(embed_src.contains("lm_head_sample_topkp_f32_kernel"));
        assert!(embed_src.contains("lm_head_topkp_finalize_kernel"));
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
    fn new_muse_kernel_symbols_exist_in_cuda_sources() {
        let rms = include_str!("../../../kernels/sm86/rmsnorm_rope.cu");
        assert!(rms.contains("extern \"C\" __global__ void rmsnorm_bf16_centered_kernel"));
        assert!(rms.contains(
            "extern \"C\" __global__ void residual_add_rmsnorm_centered_bf16_kernel"
        ));
        let sw = include_str!("../../../kernels/sm86/swiglu_nvfp4.cu");
        assert!(sw.contains("extern \"C\" __global__ void swiglu_bf16_kernel"));
        assert!(sw.contains("extern \"C\" __global__ void attn_gate_bf16_kernel"));
        let embed = include_str!("../../../kernels/sm86/embed_lmhead.cu");
        assert!(embed.contains("srow[g]) & 0x7Fu"));
        assert!(embed.contains("extern \"C\" __global__ void argmax_f32_kernel"));
        assert!(embed.contains("uint32_t* __restrict__ out_ids"));
        assert!(embed.contains("int32_t rows"));
        assert!(embed.contains("logits + static_cast<int64_t>(row)"));
        let kv = include_str!("../../../kernels/sm86/kv_stage.cu");
        assert!(kv.contains("extern \"C\" __global__ void kv_commit_batch_kernel"));
    }

    #[test]
    fn dflash_kernel_symbols_exist_in_cuda_sources() {
        let src = include_str!("../../../kernels/sm86/dflash2.cu");
        for sym in [
            "dflash_rmsnorm_kernel",
            "dflash_f32_to_bf16_kernel",
            "dflash_add_f32_kernel",
            "dflash_dyn_conv2_kernel",
            "dflash_embed_rows_kernel",
            "dflash_q_prepare_kernel",
            "dflash_kv_prepare_kernel",
            "dflash_attn_kernel",
            "dflash_selector_topk_kernel",
            "dflash_selector_path_kernel",
            "dflash_bf16_gemm_rows_kernel",
        ] {
            assert!(src.contains(sym), "누락 심볼: {sym}");
        }
        assert_eq!(dflash_tap_index_for_layer(1), Some(0));
        assert_eq!(dflash_tap_index_for_layer(13), Some(1));
        assert_eq!(dflash_tap_index_for_layer(25), Some(2));
        assert_eq!(dflash_tap_index_for_layer(37), Some(3));
        assert_eq!(dflash_tap_index_for_layer(49), Some(4));
        assert_eq!(dflash_tap_index_for_layer(0), None);
        assert_eq!(MuseKernelId::DflashAttn.registry_kernel_id(), None);
        assert_eq!(MuseKernelId::DflashAttn.artifact_stems(), &["dflash2"]);
    }

    #[test]
    fn w8a8_prefill_trace_uses_five_fused_projections_and_rowwise_swiglu() {
        let cfg = MuseExecConfig::default();
        let gqa_group = cfg.num_q_heads / cfg.num_kv_heads;
        for rows in [32u32, 33, 48, 64, 1024, 2048] {
            for kind in [MuseLayerKind::Swa { window: 2048 }, MuseLayerKind::GlobalNoPe] {
                let trace = build_w8a8_prefill_trace(kind, rows, 100 + rows - 1, &cfg)
                    .expect("W8A8 트레이스 생성");
                trace.validate().expect("W8A8 트레이스 검증");
                assert!(!trace.uses_m17_verify);
                assert!(!trace.contains_kernel(MuseKernelId::Nvfp4PrefillM64));
                let attn = trace.step_by_tag(MuseStepTag::SwaAttn)
                    .or_else(|| trace.step_by_tag(MuseStepTag::GlobalAttn)).unwrap();
                assert_eq!(attn.grid, [rows, cfg.num_kv_heads, 1]);
                assert_eq!(attn.block, [gqa_group * 32, 1, 1]);
                let w8a8_proj = trace
                    .step_list()
                    .iter()
                    .filter(|s| s.kernel == MuseKernelId::W8A8Projection)
                    .count();
                assert_eq!(w8a8_proj, 5);
                assert_eq!(
                    trace
                        .step_list()
                        .iter()
                        .filter(|s| s.kernel == MuseKernelId::RmsNormToI8Centered)
                        .count(),
                    2
                );
                assert!(trace.contains_kernel(MuseKernelId::SwiGluI8DequantRowwise));
                for tag in [
                    MuseStepTag::QProj,
                    MuseStepTag::OProj,
                    MuseStepTag::GateProj,
                    MuseStepTag::UpProj,
                    MuseStepTag::DownProj,
                ] {
                    assert_eq!(trace.step_by_tag(tag).unwrap().kernel, MuseKernelId::W8A8Projection);
                }
                let swiglu = trace.step_by_tag(MuseStepTag::SwiGlu).unwrap();
                assert_eq!(swiglu.arg_layout().len(), 11);
                assert_eq!(swiglu.arg_layout()[5].name, "up_w_scale");
            }
        }
        for rows in [0u32, 2, 31, 2049] {
            assert!(build_w8a8_prefill_trace(MuseLayerKind::GlobalNoPe, rows, 64, &cfg).is_err());
        }
    }

    #[test]
    fn w8a8_two_stream_toggle_and_budget_guard() {
        use crate::muse_weights::MUSE_VRAM_BUDGET_BYTES;
        assert!(muse_w8a8_two_stream_enabled_from(None));
        assert!(muse_w8a8_two_stream_enabled_from(Some("1")));
        assert!(!muse_w8a8_two_stream_enabled_from(Some("0")));

        let mib = 1024u64 * 1024;
        let total = 24 * 1024 * mib;
        // 132.9MB 추가 버퍼: 현재 피크 20,364 MiB + ~127 MiB <= 23,040 MiB.
        let extra = 132_907_008u64 + 101_376;
        let used_peak = 20_364 * mib;
        assert!(muse_w8a8_two_stream_budget_ok(
            total - used_peak,
            total,
            extra
        ));
        assert!(used_peak + extra <= MUSE_VRAM_BUDGET_BYTES);
        // 23,040 MiB 한도 초과 시 거부.
        let used_too_high = 22_950 * mib;
        assert!(!muse_w8a8_two_stream_budget_ok(
            total - used_too_high,
            total,
            extra
        ));
        // 가용 메모리가 추가 버퍼보다 작으면 거부.
        assert!(!muse_w8a8_two_stream_budget_ok(
            extra - 1,
            total,
            extra
        ));
        assert!(!muse_w8a8_two_stream_budget_ok(0, 0, extra));
    }

    #[test]
    fn w8a8_two_stream_slots_alternate_and_chain_projections() {
        let order = [
            MuseStepTag::QProj,
            MuseStepTag::OProj,
            MuseStepTag::GateProj,
            MuseStepTag::UpProj,
            MuseStepTag::DownProj,
        ];
        let slots: Vec<usize> = order
            .iter()
            .map(|tag| w8a8_projection_slot(*tag).unwrap())
            .collect();
        assert_eq!(slots, vec![0, 1, 0, 1, 0]);
        for pair in order.windows(2) {
            assert_eq!(w8a8_next_projection_tag(pair[0]), Some(pair[1]));
        }
        assert_eq!(w8a8_next_projection_tag(MuseStepTag::DownProj), None);
        assert_eq!(w8a8_projection_slot(MuseStepTag::AttnNorm), None);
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

    #[test]
    fn w8a8_residual_rows_fit_the_reused_up_and_output_buffers() {
        let swa = MuseLayerKind::Swa { window: MUSE_SWA_WINDOW };
        let global = MuseLayerKind::GlobalNoPe;
        let inter = MUSE_INTERMEDIATE_SIZE as usize;
        let hidden = MUSE_HIDDEN_SIZE as usize;
        for rows in [33usize, 188, 2048] {
            let pad = rows.div_ceil(16) * 16;
            let up_bytes = pad * inter * 4;
            for kind in [swa, global] {
                let o = w8a8_gemm_rows(kind, MuseStepTag::OProj, pad);
                let down = w8a8_gemm_rows(kind, MuseStepTag::DownProj, pad);
                assert_eq!(o, 2 * pad);
                assert_eq!(down, if kind == swa { 2 * pad } else { pad });
                for (m, k) in [(o, MUSE_Q_DIM as usize), (down, inter)] {
                    assert!(m * k <= up_bytes);
                    assert!(m * hidden * 4 <= up_bytes);
                }
            }
        }
    }

    #[test]
    fn w8a8_full_projection_weight_budget_and_eligibility() {
        assert_eq!(MUSE_W8A8_MAX_WEIGHT_BYTES, 19968 * 6656);
        assert_eq!(MUSE_PREFILL_BATCH_ROWS, 2048);
        assert_eq!(MUSE_LEGACY_PREFILL_ROWS, 64);
        assert!(!muse_w8a8_prefill_eligible(31, true));
        assert!(!muse_w8a8_prefill_eligible(64, false));
        assert!(muse_w8a8_prefill_eligible(2048, true));
        assert!(!muse_w8a8_prefill_eligible(2049, true));
        assert_eq!(
            MuseKernelId::RmsNormToI8Centered.symbol(),
            "rmsnorm_to_i8_centered_kernel"
        );
        assert_eq!(
            MuseKernelId::SwiGluI8DequantRowwise.symbol(),
            "swiglu_i8_dequant_rowwise_kernel"
        );
    }

    #[test]
    fn w8a8_kernel_symbols_exist_in_cuda_sources() {
        let rms = include_str!("../../../kernels/sm86/rmsnorm_rope.cu");
        assert!(rms.contains("extern \"C\" __global__ void rmsnorm_to_i8_centered_kernel"));
        assert!(rms.contains("extern \"C\" __global__ void quant_bf16_to_i8_kernel"));
        let sw = include_str!("../../../kernels/sm86/swiglu_nvfp4.cu");
        assert!(sw.contains("extern \"C\" __global__ void nvfp4_to_i8_lut_rowwise_kernel"));
        assert!(sw.contains("extern \"C\" __global__ void w8a8_dequant_f32_kernel"));
        assert!(sw.contains("extern \"C\" __global__ void w8a8_dequant_qgkv_kernel"));
        assert!(sw.contains("extern \"C\" __global__ void swiglu_i8_dequant_rowwise_kernel"));
        let attn = include_str!("../../../kernels/sm86/attn_sm86.cu");
        assert!(attn.contains("extern \"C\" __global__ void attn_q_to_bf16_kernel"));
        assert!(attn.contains("extern \"C\" __global__ void attn_kv_dequant_bf16_kernel"));
        assert!(attn.contains("extern \"C\" __global__ void attn_softmax_mask_bf16_kernel"));
        assert!(attn.contains("extern \"C\" __global__ void attn_out_transpose_kernel"));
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
    fn m32_verify_trace_uses_dedicated_n64_kernel_and_never_w8a8() {
        let mut depths = vec![0u32; MAX_STEP_ROWS];
        let mut masks = vec![1u32; MAX_STEP_ROWS];
        // 깊이 0..15 체인 + 나머지 분기(위상 순서, 루트 비트 포함).
        for i in 1..MAX_STEP_ROWS {
            let depth = (i as u32).min(15);
            depths[i] = depth;
            let parent = if i == 1 { 0 } else { i - 1 };
            masks[i] = masks[parent] | (1u32 << i);
        }
        let meta = crate::gpu_worker::StepMeta::tree_nodes(4096, &depths, &masks).unwrap();
        assert_eq!(meta.valid_rows, 32);
        for kind in [
            MuseLayerKind::Swa { window: MUSE_SWA_WINDOW },
            MuseLayerKind::GlobalNoPe,
        ] {
            let trace = build_layer_dispatch_trace(kind, &meta).unwrap();
            trace.validate().unwrap();
            assert!(trace.uses_m17_verify);
            let proj: Vec<&MuseStepTrace> = trace
                .step_list()
                .iter()
                .filter(|s| s.kernel == MuseKernelId::Nvfp4MmaM32)
                .collect();
            assert_eq!(proj.len(), 8);
            assert!(proj.iter().all(|s| s.symbol == "nvfp4_mma_m32_n64_bf16_kernel"));
            assert!(proj.iter().all(|s| s.arg_layout().len() == 8));
            assert_eq!(proj[0].grid[0], MUSE_Q_DIM / 64);
            assert!(!trace.contains_kernel(MuseKernelId::W8A8Projection));
            assert!(!trace.contains_kernel(MuseKernelId::Nvfp4PrefillM64));
            assert!(!trace.contains_kernel(MuseKernelId::Nvfp4MmaM16));
            // Step 0 명시 차단: 검증 문맥 32행은 W8A8 프리필 적격이 아니다.
            assert!(!muse_w8a8_prefill_eligible_for(32, true, false));
            assert!(muse_w8a8_prefill_eligible_for(32, true, true));
            assert!(muse_m32_verify_isolated_from_w8a8(32, true, false, false));
            assert!(!muse_m32_verify_isolated_from_w8a8(32, true, true, false));
            assert!(!muse_m32_verify_isolated_from_w8a8(32, true, false, true));
        }
        // 기존 M=17 트레이스 계약은 그대로 유지된다.
        let meta17 = full_meta(17, 100);
        let trace17 = build_layer_dispatch_trace(MuseLayerKind::GlobalNoPe, &meta17).unwrap();
        assert!(trace17.contains_kernel(MuseKernelId::Nvfp4MmaM16));
        assert!(!trace17.contains_kernel(MuseKernelId::Nvfp4MmaM32));
    }

    #[test]
    fn m32_n64_kernel_source_matches_fused_smem_contract() {
        let cu = include_str!("../../../kernels/sm86/nvfp4_gemv.cu");
        for needle in [
            "nvfp4_mma_m32_n64_bf16_kernel",
            "nvfp4_mma_m32_n64_bf16_softcap_kernel",
            "NVFP4_M32_K_TILE 128",
            "s_packed[2][64][20]",
            "s_scales[2][64][8]",
            "s_x[2][32][16]",
            "static_assert(sizeof(M32N64Shared) == 27648",
            "__launch_bounds__(256, 2)",
            "for (int b = 0; b < NVFP4_M32_TOKEN_BLOCKS; ++b)",
            "unsigned u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;",
            "m32_swz_x_chunk",
        ] {
            assert!(cu.contains(needle), "M32 커널 계약 누락: {needle}");
        }
        assert_eq!(MuseKernelId::Nvfp4MmaM32.symbol(), "nvfp4_mma_m32_n64_bf16_kernel");
        assert_eq!(
            MuseKernelId::Nvfp4MmaM32Softcap.symbol(),
            "nvfp4_mma_m32_n64_bf16_softcap_kernel"
        );
        assert!(!MuseKernelId::Nvfp4MmaM32.artifact_stems().is_empty());
        let src = include_str!("muse_gpu_exec.rs");
        assert!(src.contains("nvfp4_mma_m32_n64_bf16_softcap_kernel"));
        assert!(src.contains("n64_split_k_for_tile"));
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
