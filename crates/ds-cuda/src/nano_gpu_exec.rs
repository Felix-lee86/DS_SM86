//! Phase 2-2: Nano 95B 40블록(32 GDP + 8 SDSA) GPU 커널 디스패치 계획.
//!
//! - [`NanoBlockKind`]/[`NanoBlockPlan`]: 블록별 GDP/SDSA 상태와 런치 형상.
//! - [`build_nano_dispatch_trace`]: 힙 할당 없는 고정 배열 기반 디스패치 트레이스.
//! - [`FarAccessPolicy::NanoZeroCopy`]: SDSA 8층 Host Pinned Zero-Copy Far KV 정책.
//! - [`NanoOffloadSyncPlan`]: GPU 상주 전문가(MMQ)와 CPU 오프로드 전문가의
//!   이벤트 동기화 계약.
//!
//! 이 모듈은 실제 CUDA 호출을 수행하지 않는다. GPU 워커가 캡처/재생할 커널
//! 순서와 이벤트 대기/기록 관계를 결정적·제로할당으로 고정한다.

use ds_core::FarAccessPolicy as CoreFarAccessPolicy;

use crate::gpu_worker::{StepMeta, MAX_STEP_ROWS};
use crate::nano_ref::{
    gdp_scan_prompt_sm86_launch, relu2_clamped_q8_1_launch, sdsa_blockmax_topk_launch,
    SDSA_MAX_TOPK,
};
use crate::ops_ref::{rmsnorm_bf16_launch, KernelLaunch};

/// Nano 95B 전체 블록 수(32 GDP + 8 SDSA).
pub const NANO_NUM_LAYERS: usize = 40;
/// GDP 블록 수.
pub const NANO_NUM_GDP_LAYERS: usize = 32;
/// SDSA 블록 수.
pub const NANO_NUM_SDSA_LAYERS: usize = 8;
/// SDSA 블록 stride(5층마다 1개).
pub const NANO_SDSA_STRIDE: usize = 5;
/// SDSA 블록 최초 offset(0-based 4번째).
pub const NANO_SDSA_OFFSET: usize = 4;

/// 최대 컨텍스트(1M = 1,048,576 토큰).
pub const NANO_MAX_CONTEXT: u32 = 1_048_576;
/// VRAM Near KV 기본 상주 창(32K 토큰).
pub const NANO_KV_RESIDENT_DEFAULT: u32 = 32_768;
/// 1M 컨텍스트에서 SDSA 8층 인덱서 키 상주 바이트(1,296 MiB).
pub const NANO_INDEXER_KEY_VRAM_1M_BYTES: u64 = 1_358_954_496;

/// 숨은 차원.
pub const NANO_HIDDEN_SIZE: usize = 4096;
/// 어텐션 헤드 수(기본 GDP 스트림 수).
pub const NANO_NUM_ATTENTION_HEADS: u32 = 32;
/// 헤드 차원(GDP 스캔 상태 폭).
pub const NANO_HEAD_DIM: usize = 128;
/// 라우티드 전문가 수.
pub const NANO_NUM_EXPERTS: u32 = 512;
/// 토큰당 선택 전문가 수.
pub const NANO_EXPERTS_PER_TOK: u32 = 16;
/// 전문가 중간 차원.
pub const NANO_EXPERT_INTERMEDIATE_SIZE: usize = 528;
/// CPU 오프로드 스레드풀 상한(MAXT).
pub const NANO_OFFLOAD_MAX_THREADS: u32 = 8;
/// Pinned MoE 오프로드 전송 링 바이트.
pub const NANO_PINNED_MOE_RING_BYTES: u32 = 128 * 1024 * 1024;
/// ReLU² 입력 clamp 기본값.
pub const NANO_RELU2_CLAMP: f32 = 4.0;
/// RMSNorm epsilon.
pub const NANO_RMS_EPS: f32 = 1e-5;

/// SDSA 인덱서 키 셀 바이트(E4M3 128차원 + 메타).
pub const NANO_INDEXER_KEY_CELL_BYTES: u64 = 162;

/// GDP 기본 상태 스트림 수.
pub const NANO_GDP_DEFAULT_STREAMS: u32 = NANO_NUM_ATTENTION_HEADS;
/// SDSA 기본 Top-K.
pub const NANO_SDSA_DEFAULT_TOPK: u32 = SDSA_MAX_TOPK as u32;

/// 트레이스 최대 디스패치 스텝 수(GDP 9, SDSA 8).
pub const NANO_MAX_TRACE_OPS: usize = 16;
/// CPU 오프로드 동기화 이벤트 슬롯 수.
pub const NANO_SYNC_EVENT_SLOTS: usize = 4;

/// Nano 전용 Far KV 접근 정책.
///
/// `ds-cuda`는 `ds-core`를 수정하지 않으므로 이 모듈에서 정책을 확장하고
/// [`FarAccessPolicy::to_core`]로 코어 정책에 사상한다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FarAccessPolicy {
    /// Dense Global 레이어: 유효 구간을 VRAM으로 창당 1회 스테이징.
    DenseStaged,
    /// Sparse SDSA 레이어: 선택 행만 Host Pinned Zero-Copy 직독.
    SparseMapped,
    /// Nano SDSA 8층 전용: 인덱서 키 VRAM 상주 + 선택 2,048행 Zero-Copy.
    NanoZeroCopy,
}

impl FarAccessPolicy {
    /// 코어 정책으로 사상한다.
    pub const fn to_core(self) -> CoreFarAccessPolicy {
        match self {
            Self::DenseStaged => CoreFarAccessPolicy::DenseStaged,
            Self::SparseMapped | Self::NanoZeroCopy => CoreFarAccessPolicy::SparseMapped,
        }
    }

    /// 진단용 정책 이름.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DenseStaged => "DenseStaged",
            Self::SparseMapped => "SparseMapped",
            Self::NanoZeroCopy => "NanoZeroCopy",
        }
    }
}

/// Nano 플러그인 기본 Far 접근 정책.
pub const NANO_FAR_ACCESS_POLICY: FarAccessPolicy = FarAccessPolicy::NanoZeroCopy;

/// 블록 종류(어텐션/상태 스캔 방식).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanoBlockKind {
    /// GDP(Gated Delta Path) 블록 + 상태 스트림 수.
    Gdp { num_streams: u32 },
    /// SDSA(Sparse Delta Sparse Attention) 블록 + Top-K.
    Sdsa { top_k: u32 },
}

impl NanoBlockKind {
    /// GDP 블록 여부.
    pub const fn is_gdp(self) -> bool {
        matches!(self, Self::Gdp { .. })
    }

    /// SDSA 블록 여부.
    pub const fn is_sdsa(self) -> bool {
        matches!(self, Self::Sdsa { .. })
    }

    /// GDP 스트림 수(아니면 `None`).
    pub const fn num_streams(self) -> Option<u32> {
        match self {
            Self::Gdp { num_streams } => Some(num_streams),
            Self::Sdsa { .. } => None,
        }
    }

    /// SDSA Top-K(아니면 `None`).
    pub const fn top_k(self) -> Option<u32> {
        match self {
            Self::Sdsa { top_k } => Some(top_k),
            Self::Gdp { .. } => None,
        }
    }
}

/// 0-based 레이어 인덱스의 기본 블록 종류.
///
/// `offset=4`, `stride=5` 패턴으로 4,9,14,...,39번이 SDSA(8개),
/// 나머지 32개가 GDP이다. 범위 밖은 `None`.
pub const fn nano_block_kind_for_layer(layer_idx: usize) -> Option<NanoBlockKind> {
    if layer_idx >= NANO_NUM_LAYERS {
        return None;
    }
    if layer_idx >= NANO_SDSA_OFFSET && (layer_idx - NANO_SDSA_OFFSET) % NANO_SDSA_STRIDE == 0 {
        Some(NanoBlockKind::Sdsa {
            top_k: NANO_SDSA_DEFAULT_TOPK,
        })
    } else {
        Some(NanoBlockKind::Gdp {
            num_streams: NANO_GDP_DEFAULT_STREAMS,
        })
    }
}

/// SDSA 인덱서 키 VRAM 상주 바이트(8층 * 토큰 수 * 162B).
pub fn nano_indexer_key_vram_bytes(context_tokens: u64) -> Option<u64> {
    context_tokens
        .checked_mul(NANO_NUM_SDSA_LAYERS as u64)?
        .checked_mul(NANO_INDEXER_KEY_CELL_BYTES)
}

/// 실행 계획 오류(힙 할당 없음).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanoExecError {
    /// 블록 인덱스가 0..40 범위 밖.
    BlockIndexOutOfRange { block_idx: usize },
    /// `StepMeta` 불변식 위반.
    InvalidStepMeta,
    /// GDP 스트림 수가 0이거나 상한 초과.
    InvalidNumStreams(u32),
    /// SDSA Top-K가 1..=2048 범위 밖.
    InvalidTopK(u32),
    /// 현재 컨텍스트가 1M 상한 이상.
    ContextTooLarge(u32),
    /// 커널 런치 형상 계산 실패(커널 입력 범위 초과).
    LaunchOutOfRange,
    /// 트레이스 고정 배열 용량 초과.
    TraceCapacityExceeded,
}

impl core::fmt::Display for NanoExecError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BlockIndexOutOfRange { block_idx } => {
                write!(f, "Nano 블록 인덱스 범위 위반: {block_idx} (0..{NANO_NUM_LAYERS})")
            }
            Self::InvalidStepMeta => write!(f, "StepMeta 불변식 위반"),
            Self::InvalidNumStreams(v) => {
                write!(f, "GDP num_streams 범위 위반: {v} (1..=1024)")
            }
            Self::InvalidTopK(v) => {
                write!(f, "SDSA top_k 범위 위반: {v} (1..={})", SDSA_MAX_TOPK)
            }
            Self::ContextTooLarge(v) => {
                write!(f, "컨텍스트 위치 범위 위반: {v} (max_pos < {NANO_MAX_CONTEXT})")
            }
            Self::LaunchOutOfRange => write!(f, "커널 런치 형상 계산 실패"),
            Self::TraceCapacityExceeded => {
                write!(f, "디스패치 트레이스 용량({NANO_MAX_TRACE_OPS}) 초과")
            }
        }
    }
}

impl std::error::Error for NanoExecError {}

/// CPU 오프로드 동기화 이벤트 역할.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanoSyncRole {
    /// GPU 상주 전문가 MMQ 완료(Compute 스트림).
    GpuResidentReady,
    /// GPU 라우터가 미스 전문가 목록/활성을 Pinned 링에 기록 완료.
    CpuMissReady,
    /// CPU AVX2+FMA 전문가 연산 완료(Offload 완료 스트림).
    CpuOffloadDone,
    /// 블록 출력(ReLU²+Q8_1) 완료. MTP 커밋/롤백 경계.
    BlockDone,
}

impl NanoSyncRole {
    /// 고정 이벤트 슬롯 인덱스.
    pub const fn slot(self) -> usize {
        match self {
            Self::GpuResidentReady => 0,
            Self::CpuMissReady => 1,
            Self::CpuOffloadDone => 2,
            Self::BlockDone => 3,
        }
    }

    /// 진단용 이름.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GpuResidentReady => "gpu_resident_ready",
            Self::CpuMissReady => "cpu_miss_ready",
            Self::CpuOffloadDone => "cpu_offload_done",
            Self::BlockDone => "block_done",
        }
    }
}

/// 이벤트를 기록하는 CUDA 스트림 역할.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanoStreamRole {
    /// 메인 연산 스트림(커널/그래프 재생).
    Compute,
    /// Copy 스트림(Far KV H2D 비동기 중첩).
    Copy,
    /// CPU 오프로드 완료 신호 전용 스트림.
    OffloadCompletion,
}

/// 고정 이벤트 슬롯 명세.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NanoSyncEventSpec {
    /// 이벤트 역할.
    pub role: NanoSyncRole,
    /// 고정 슬롯 인덱스(0..4).
    pub slot: u8,
    /// 기록 스트림.
    pub stream: NanoStreamRole,
    /// CPU가 `cuEventSynchronize`로 폴링하는지 여부.
    pub cpu_poll: bool,
}

/// GPU 상주/CPU 오프로드 전문가 동기화 계획.
///
/// 순서:
/// 1. Compute 스트림이 라우터 수행 후 미스 전문가 목록과 활성을 Pinned
///    `moe_ring`에 기록하고 [`NanoSyncRole::CpuMissReady`]를 기록한다.
/// 2. CPU는 [`NanoSyncRole::CpuMissReady`]를 `cuEventSynchronize`로 기다린 뒤
///    MAXT=8 스레드풀로 Pageable RAM 전문가를 계산하고 결과를 링에 기록한다.
/// 3. CPU가 [`NanoSyncRole::CpuOffloadDone`]을 OffloadCompletion 스트림에 기록한다.
/// 4. Compute 스트림은 [`NanoSyncRole::GpuResidentReady`]와
///    [`NanoSyncRole::CpuOffloadDone`]을 모두 기다린 뒤 `moe_merge`를 수행한다.
/// 5. `relu2_clamped_q8_1` 후 [`NanoSyncRole::BlockDone`]을 기록해 MTP
///    커밋/롤백과 다음 블록 진입을 직렬화한다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NanoOffloadSyncPlan {
    /// 4개 고정 이벤트 슬롯 명세.
    pub events: [NanoSyncEventSpec; NANO_SYNC_EVENT_SLOTS],
    /// Pinned MoE 전송 링 바이트.
    pub ring_bytes: u32,
    /// CPU 오프로드 스레드 상한(MAXT).
    pub max_threads: u32,
    /// 프롬프트 전문가 Fused ReLU²+Q8_1 사용 여부.
    pub fused_relu2_q8_1: bool,
}

impl NanoOffloadSyncPlan {
    /// 기본 동기화 계획.
    pub const fn new() -> Self {
        Self {
            events: [
                NanoSyncEventSpec {
                    role: NanoSyncRole::GpuResidentReady,
                    slot: 0,
                    stream: NanoStreamRole::Compute,
                    cpu_poll: false,
                },
                NanoSyncEventSpec {
                    role: NanoSyncRole::CpuMissReady,
                    slot: 1,
                    stream: NanoStreamRole::Compute,
                    cpu_poll: true,
                },
                NanoSyncEventSpec {
                    role: NanoSyncRole::CpuOffloadDone,
                    slot: 2,
                    stream: NanoStreamRole::OffloadCompletion,
                    cpu_poll: false,
                },
                NanoSyncEventSpec {
                    role: NanoSyncRole::BlockDone,
                    slot: 3,
                    stream: NanoStreamRole::Compute,
                    cpu_poll: false,
                },
            ],
            ring_bytes: NANO_PINNED_MOE_RING_BYTES,
            max_threads: NANO_OFFLOAD_MAX_THREADS,
            fused_relu2_q8_1: true,
        }
    }

    /// 역할별 이벤트 명세 조회.
    pub fn event(&self, role: NanoSyncRole) -> Option<&NanoSyncEventSpec> {
        self.events.iter().find(|spec| spec.role == role)
    }

    /// 역할별 고정 슬롯 조회.
    pub fn slot(&self, role: NanoSyncRole) -> Option<u8> {
        self.event(role).map(|spec| spec.slot)
    }
}

impl Default for NanoOffloadSyncPlan {
    fn default() -> Self {
        Self::new()
    }
}

/// 블록 실행 계획(커널 런치 형상 + 이벤트 계약).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NanoBlockPlan {
    /// 블록 인덱스(0-based).
    pub block_idx: u32,
    /// 블록 종류.
    pub kind: NanoBlockKind,
    /// 적용 Far KV 접근 정책.
    pub far_access_policy: FarAccessPolicy,
    /// 유효 행 수(`StepMeta.valid_rows`).
    pub valid_rows: u32,
    /// 현재 컨텍스트 토큰 수(`max_pos + 1`).
    pub context_tokens: u32,
    /// SDSA Far KV가 Host Pinned Zero-Copy 경로를 쓰는지 여부.
    pub zero_copy_far_kv: bool,
    /// GDP 스캔 런치 형상(GDP 블록만).
    pub gdp_scan_launch: Option<KernelLaunch>,
    /// SDSA Block-Max Top-K 런치 형상(SDSA 블록만).
    pub topk_launch: Option<KernelLaunch>,
    /// ReLU²+Q8_1 런치 형상.
    pub relu2_q8_1_launch: Option<KernelLaunch>,
    /// CPU 오프로드 전문가 동기화 계획.
    pub offload_sync: NanoOffloadSyncPlan,
}

/// `StepMeta` 불변식을 할당 없이 검증한다.
fn validate_step_meta(meta: &StepMeta) -> Result<(), NanoExecError> {
    let rows = meta.valid_rows as usize;
    if rows == 0 || rows > MAX_STEP_ROWS {
        return Err(NanoExecError::InvalidStepMeta);
    }
    if meta.max_pos >= NANO_MAX_CONTEXT {
        return Err(NanoExecError::ContextTooLarge(meta.max_pos));
    }
    let valid_bits = (1u32 << rows) - 1;
    for i in 0..rows {
        if meta.pos[i] > meta.max_pos {
            return Err(NanoExecError::InvalidStepMeta);
        }
        let mask = meta.tree_mask[i];
        let self_bit = 1u32 << i;
        let allowed = (1u32 << (i + 1)) - 1;
        if mask & self_bit == 0 || mask & 1 == 0 || mask & !valid_bits != 0 || mask & !allowed != 0
        {
            return Err(NanoExecError::InvalidStepMeta);
        }
    }
    Ok(())
}

fn validate_kind(kind: NanoBlockKind) -> Result<(), NanoExecError> {
    match kind {
        NanoBlockKind::Gdp { num_streams } => {
            if num_streams == 0 || num_streams > 1024 {
                Err(NanoExecError::InvalidNumStreams(num_streams))
            } else {
                Ok(())
            }
        }
        NanoBlockKind::Sdsa { top_k } => {
            if top_k == 0 || top_k as usize > SDSA_MAX_TOPK {
                Err(NanoExecError::InvalidTopK(top_k))
            } else {
                Ok(())
            }
        }
    }
}

/// 블록 실행 계획을 계산한다(힙 할당 0).
pub fn plan_nano_block(
    block_idx: usize,
    kind: NanoBlockKind,
    step_meta: &StepMeta,
) -> Result<NanoBlockPlan, NanoExecError> {
    if block_idx >= NANO_NUM_LAYERS {
        return Err(NanoExecError::BlockIndexOutOfRange { block_idx });
    }
    validate_step_meta(step_meta)?;
    validate_kind(kind)?;

    let valid_rows = step_meta.valid_rows;
    let context_tokens = step_meta.max_pos + 1;
    let offload_sync = NanoOffloadSyncPlan::new();

    let (far_access_policy, zero_copy_far_kv, gdp_scan_launch, topk_launch) = match kind {
        NanoBlockKind::Gdp { num_streams } => {
            let launch = gdp_scan_prompt_sm86_launch(
                num_streams as usize,
                valid_rows as usize,
                NANO_HEAD_DIM,
            )
            .map_err(|_| NanoExecError::LaunchOutOfRange)?;
            (FarAccessPolicy::DenseStaged, false, Some(launch), None)
        }
        NanoBlockKind::Sdsa { top_k } => {
            let launch = sdsa_blockmax_topk_launch(
                valid_rows as usize,
                context_tokens as usize,
                top_k as usize,
            )
            .map_err(|_| NanoExecError::LaunchOutOfRange)?;
            let zero_copy = context_tokens > NANO_KV_RESIDENT_DEFAULT;
            (FarAccessPolicy::NanoZeroCopy, zero_copy, None, Some(launch))
        }
    };

    let relu2_rows = (valid_rows as usize)
        .checked_mul(NANO_EXPERTS_PER_TOK as usize)
        .ok_or(NanoExecError::LaunchOutOfRange)?;
    let relu2_launch = relu2_clamped_q8_1_launch(
        relu2_rows,
        NANO_EXPERT_INTERMEDIATE_SIZE,
        NANO_RELU2_CLAMP,
    )
    .map_err(|_| NanoExecError::LaunchOutOfRange)?;

    Ok(NanoBlockPlan {
        block_idx: block_idx as u32,
        kind,
        far_access_policy,
        valid_rows,
        context_tokens,
        zero_copy_far_kv,
        gdp_scan_launch,
        topk_launch,
        relu2_q8_1_launch: Some(relu2_launch),
        offload_sync,
    })
}

/// 디스패치 스텝 종류.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanoDispatchOp {
    /// BF16 RMSNorm.
    RmsNorm,
    /// MXFP8 입력/QKV 투영.
    Projection,
    /// GDP `cp.async` 이중 버퍼 스캔.
    GdpScanPromptSm86,
    /// MXFP8 O-proj.
    OProj,
    /// MoE 라우터 Top-16.
    MoeRouter,
    /// GPU 상주 전문가 MMQ.
    GpuExpertMmq,
    /// CPU 미스 전문가 핸드오프(Pinned 링 + 이벤트).
    CpuMissExpertHandoff,
    /// GPU/CPU 전문가 결과 병합.
    MoeMerge,
    /// Fused ReLU²(clamp) + Q8_1 양자화.
    Relu2ClampedQ8_1,
    /// SDSA 인덱서 키(VRAM 상주) 점수 스캔.
    SdsaIndexerVramKey,
    /// SDSA 64키 타일 Block-Max Top-K.
    SdsaBlockMaxTopK,
    /// SDSA Near VRAM 어텐션(컨텍스트 ≤ 32K).
    SdsaNearAttn,
    /// SDSA Host Pinned Zero-Copy Far 어텐션(컨텍스트 > 32K).
    SdsaHostPinnedZeroCopyAttn,
}

impl NanoDispatchOp {
    /// 진단용 이름.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RmsNorm => "rmsnorm",
            Self::Projection => "projection",
            Self::GdpScanPromptSm86 => "gdp_scan_prompt_sm86",
            Self::OProj => "o_proj",
            Self::MoeRouter => "moe_router",
            Self::GpuExpertMmq => "gpu_expert_mmq",
            Self::CpuMissExpertHandoff => "cpu_miss_expert_handoff",
            Self::MoeMerge => "moe_merge",
            Self::Relu2ClampedQ8_1 => "relu2_clamped_q8_1",
            Self::SdsaIndexerVramKey => "sdsa_indexer_vram_key",
            Self::SdsaBlockMaxTopK => "sdsa_blockmax_topk",
            Self::SdsaNearAttn => "sdsa_near_attn",
            Self::SdsaHostPinnedZeroCopyAttn => "sdsa_host_pinned_zero_copy_attn",
        }
    }
}

/// 디스패치 트레이스 1스텝(고정 크기, 힙 참조 없음).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NanoDispatchStep {
    /// 연산 종류.
    pub op: NanoDispatchOp,
    /// 실행 커널/단계 이름(정적 문자열).
    pub kernel: &'static str,
    /// 알려진 커널의 런치 형상(합성/벤더 GEMM은 `None`).
    pub launch: Option<KernelLaunch>,
    /// 이 스텝 완료 시 기록할 이벤트.
    pub record_event: Option<NanoSyncRole>,
    /// 이 스텝 진입 전 대기할 이벤트(최대 2개).
    pub wait_events: [Option<NanoSyncRole>; 2],
    /// Host Pinned Zero-Copy Far KV 경로 사용 여부.
    pub zero_copy: bool,
    /// SDSA 스텝의 컨텍스트 토큰 수(비 SDSA는 0).
    pub context_tokens: u32,
}

impl NanoDispatchStep {
    const fn base(op: NanoDispatchOp) -> Self {
        Self {
            op,
            kernel: op.as_str(),
            launch: None,
            record_event: None,
            wait_events: [None, None],
            zero_copy: false,
            context_tokens: 0,
        }
    }

    const fn with_kernel(mut self, kernel: &'static str) -> Self {
        self.kernel = kernel;
        self
    }

    const fn with_launch(mut self, launch: KernelLaunch) -> Self {
        self.launch = Some(launch);
        self
    }

    const fn record(mut self, role: NanoSyncRole) -> Self {
        self.record_event = Some(role);
        self
    }

    const fn wait(mut self, first: NanoSyncRole, second: Option<NanoSyncRole>) -> Self {
        self.wait_events = [Some(first), second];
        self
    }

    const fn zero_copy(mut self, context_tokens: u32) -> Self {
        self.zero_copy = true;
        self.context_tokens = context_tokens;
        self
    }
}

/// 고정 배열 기반 디스패치 트레이스(제로할당, `Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NanoDispatchTrace {
    block_idx: u32,
    kind: NanoBlockKind,
    far_access_policy: FarAccessPolicy,
    context_tokens: u32,
    len: u8,
    steps: [NanoDispatchStep; NANO_MAX_TRACE_OPS],
}

const EMPTY_STEP: NanoDispatchStep = NanoDispatchStep::base(NanoDispatchOp::RmsNorm);

impl NanoDispatchTrace {
    fn new(
        block_idx: u32,
        kind: NanoBlockKind,
        far_access_policy: FarAccessPolicy,
        context_tokens: u32,
    ) -> Self {
        Self {
            block_idx,
            kind,
            far_access_policy,
            context_tokens,
            len: 0,
            steps: [EMPTY_STEP; NANO_MAX_TRACE_OPS],
        }
    }

    fn push(&mut self, step: NanoDispatchStep) -> Result<(), NanoExecError> {
        let idx = self.len as usize;
        if idx >= NANO_MAX_TRACE_OPS {
            return Err(NanoExecError::TraceCapacityExceeded);
        }
        self.steps[idx] = step;
        self.len += 1;
        Ok(())
    }

    /// 블록 인덱스.
    pub const fn block_idx(&self) -> u32 {
        self.block_idx
    }

    /// 블록 종류.
    pub const fn kind(&self) -> NanoBlockKind {
        self.kind
    }

    /// 적용 Far KV 정책.
    pub const fn far_access_policy(&self) -> FarAccessPolicy {
        self.far_access_policy
    }

    /// 컨텍스트 토큰 수.
    pub const fn context_tokens(&self) -> u32 {
        self.context_tokens
    }

    /// 유효 스텝 수.
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// 빈 트레이스 여부.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 유효 스텝 슬라이스.
    pub fn steps(&self) -> &[NanoDispatchStep] {
        &self.steps[..self.len as usize]
    }

    /// 인덱스로 스텝 조회.
    pub fn get(&self, idx: usize) -> Option<&NanoDispatchStep> {
        self.steps().get(idx)
    }

    /// 유효 스텝 순회자.
    pub fn iter(&self) -> core::slice::Iter<'_, NanoDispatchStep> {
        self.steps().iter()
    }
}

impl AsRef<[NanoDispatchStep]> for NanoDispatchTrace {
    fn as_ref(&self) -> &[NanoDispatchStep] {
        self.steps()
    }
}

/// MoE 뒷단 공통 디스패치 스텝을 추가한다(GDP/SDSA 공용).
fn push_moe_tail(
    trace: &mut NanoDispatchTrace,
    relu2_launch: Option<KernelLaunch>,
) -> Result<(), NanoExecError> {
    trace.push(
        NanoDispatchStep::base(NanoDispatchOp::MoeRouter)
            .with_kernel("nano_moe_router_topk"),
    )?;
    trace.push(
        NanoDispatchStep::base(NanoDispatchOp::GpuExpertMmq)
            .with_kernel("nano_gpu_expert_mmq")
            .record(NanoSyncRole::GpuResidentReady),
    )?;
    trace.push(
        NanoDispatchStep::base(NanoDispatchOp::CpuMissExpertHandoff)
            .with_kernel("nano_cpu_miss_expert_offload")
            .record(NanoSyncRole::CpuMissReady),
    )?;
    trace.push(
        NanoDispatchStep::base(NanoDispatchOp::MoeMerge)
            .with_kernel("nano_moe_merge")
            .wait(
                NanoSyncRole::GpuResidentReady,
                Some(NanoSyncRole::CpuOffloadDone),
            ),
    )?;
    let mut relu2 = NanoDispatchStep::base(NanoDispatchOp::Relu2ClampedQ8_1)
        .with_kernel("relu2_clamped_q8_1_kernel")
        .record(NanoSyncRole::BlockDone);
    if let Some(launch) = relu2_launch {
        relu2 = relu2.with_launch(launch);
    }
    trace.push(relu2)?;
    Ok(())
}

/// Nano 블록의 GPU 커널 디스패치 트레이스를 생성한다(힙 할당 0).
///
/// GDP 블록: `rmsnorm` → 투영 → `gdp_scan_prompt_sm86` → O-proj → MoE 라우터
/// → GPU 상주 전문가 MMQ → CPU 미스 전문가 핸드오프 이벤트 → MoE 병합
/// → `relu2_clamped_q8_1`.
///
/// SDSA 블록: 인덱서(VRAM 상주 키) → `sdsa_blockmax_topk` → Near VRAM 또는
/// Host Pinned Zero-Copy Far 어텐션 → MoE 뒷단.
pub fn build_nano_dispatch_trace(
    block_idx: usize,
    kind: NanoBlockKind,
    step_meta: &StepMeta,
) -> Result<NanoDispatchTrace, NanoExecError> {
    let plan = plan_nano_block(block_idx, kind, step_meta)?;
    let valid_rows = plan.valid_rows;

    let mut trace = NanoDispatchTrace::new(
        plan.block_idx,
        plan.kind,
        plan.far_access_policy,
        plan.context_tokens,
    );

    match plan.kind {
        NanoBlockKind::Gdp { .. } => {
            let rmsnorm = rmsnorm_bf16_launch(
                valid_rows as usize,
                NANO_HIDDEN_SIZE,
                NANO_RMS_EPS,
            )
            .map_err(|_| NanoExecError::LaunchOutOfRange)?;
            trace.push(
                NanoDispatchStep::base(NanoDispatchOp::RmsNorm)
                    .with_kernel("rmsnorm_bf16_kernel")
                    .with_launch(rmsnorm),
            )?;
            trace.push(
                NanoDispatchStep::base(NanoDispatchOp::Projection)
                    .with_kernel("nano_projection_mxfp8_gemm"),
            )?;
            let gdp_scan = plan
                .gdp_scan_launch
                .ok_or(NanoExecError::LaunchOutOfRange)?;
            trace.push(
                NanoDispatchStep::base(NanoDispatchOp::GdpScanPromptSm86)
                    .with_kernel("gdp_scan_prompt_sm86_kernel")
                    .with_launch(gdp_scan),
            )?;
            trace.push(
                NanoDispatchStep::base(NanoDispatchOp::OProj)
                    .with_kernel("nano_oproj_mxfp8_gemm"),
            )?;
            push_moe_tail(&mut trace, plan.relu2_q8_1_launch)?;
        }
        NanoBlockKind::Sdsa { .. } => {
            trace.push(
                NanoDispatchStep::base(NanoDispatchOp::SdsaIndexerVramKey)
                    .with_kernel("sdsa_indexer_vram_key_lut"),
            )?;
            let topk = plan.topk_launch.ok_or(NanoExecError::LaunchOutOfRange)?;
            trace.push(
                NanoDispatchStep::base(NanoDispatchOp::SdsaBlockMaxTopK)
                    .with_kernel("sdsa_blockmax_topk_kernel")
                    .with_launch(topk),
            )?;
            if plan.zero_copy_far_kv {
                trace.push(
                    NanoDispatchStep::base(NanoDispatchOp::SdsaHostPinnedZeroCopyAttn)
                        .with_kernel("sdsa_sparse_attn_zero_copy")
                        .zero_copy(plan.context_tokens),
                )?;
            } else {
                trace.push(
                    NanoDispatchStep::base(NanoDispatchOp::SdsaNearAttn)
                        .with_kernel("sdsa_sparse_attn_near"),
                )?;
            }
            push_moe_tail(&mut trace, plan.relu2_q8_1_launch)?;
        }
    }

    Ok(trace)
}

const _: () = assert!(std::mem::size_of::<NanoDispatchTrace>() <= 2048);
const _: () = assert!(NANO_MAX_TRACE_OPS >= 9);

#[cfg(test)]
mod tests {
    use super::*;

    const GDP_OPS: [NanoDispatchOp; 9] = [
        NanoDispatchOp::RmsNorm,
        NanoDispatchOp::Projection,
        NanoDispatchOp::GdpScanPromptSm86,
        NanoDispatchOp::OProj,
        NanoDispatchOp::MoeRouter,
        NanoDispatchOp::GpuExpertMmq,
        NanoDispatchOp::CpuMissExpertHandoff,
        NanoDispatchOp::MoeMerge,
        NanoDispatchOp::Relu2ClampedQ8_1,
    ];

    const SDSA_OPS: [NanoDispatchOp; 8] = [
        NanoDispatchOp::SdsaIndexerVramKey,
        NanoDispatchOp::SdsaBlockMaxTopK,
        NanoDispatchOp::SdsaHostPinnedZeroCopyAttn,
        NanoDispatchOp::MoeRouter,
        NanoDispatchOp::GpuExpertMmq,
        NanoDispatchOp::CpuMissExpertHandoff,
        NanoDispatchOp::MoeMerge,
        NanoDispatchOp::Relu2ClampedQ8_1,
    ];

    fn assert_ops(trace: &NanoDispatchTrace, expected: &[NanoDispatchOp]) {
        assert_eq!(trace.len(), expected.len());
        for (i, &op) in expected.iter().enumerate() {
            assert_eq!(trace.steps()[i].op, op, "스텝 {i} 불일치");
            assert!(!trace.steps()[i].kernel.is_empty());
        }
    }

    fn assert_event_contract(trace: &NanoDispatchTrace) {
        let mut gpu_ready = 0;
        let mut cpu_miss = 0;
        let mut merge_waits = 0;
        let mut block_done = 0;
        for step in trace.steps() {
            match step.record_event {
                Some(NanoSyncRole::GpuResidentReady) => {
                    assert_eq!(step.op, NanoDispatchOp::GpuExpertMmq);
                    gpu_ready += 1;
                }
                Some(NanoSyncRole::CpuMissReady) => {
                    assert_eq!(step.op, NanoDispatchOp::CpuMissExpertHandoff);
                    cpu_miss += 1;
                }
                Some(NanoSyncRole::BlockDone) => {
                    assert_eq!(step.op, NanoDispatchOp::Relu2ClampedQ8_1);
                    block_done += 1;
                }
                Some(NanoSyncRole::CpuOffloadDone) => panic!("CPU 완료 이벤트는 CPU가 기록"),
                None => {}
            }
            if step.op == NanoDispatchOp::MoeMerge {
                assert_eq!(step.wait_events[0], Some(NanoSyncRole::GpuResidentReady));
                assert_eq!(step.wait_events[1], Some(NanoSyncRole::CpuOffloadDone));
                merge_waits += 1;
            }
        }
        assert_eq!(gpu_ready, 1);
        assert_eq!(cpu_miss, 1);
        assert_eq!(merge_waits, 1);
        assert_eq!(block_done, 1);
    }

    #[test]
    fn forty_blocks_cover_32_gdp_and_8_sdsa_with_full_trace() {
        let meta = StepMeta::single(32_768);
        let mut gdp_count = 0usize;
        let mut sdsa_count = 0usize;

        for idx in 0..NANO_NUM_LAYERS {
            let kind = nano_block_kind_for_layer(idx).expect("40블록 범위");
            let expected_sdsa = idx >= NANO_SDSA_OFFSET
                && (idx - NANO_SDSA_OFFSET) % NANO_SDSA_STRIDE == 0;
            assert_eq!(kind.is_sdsa(), expected_sdsa, "블록 {idx} 종류 불일치");

            let plan = plan_nano_block(idx, kind, &meta).expect("계획 성공");
            assert_eq!(plan.block_idx as usize, idx);
            assert_eq!(plan.valid_rows, 1);
            assert_eq!(plan.context_tokens, 32_769);
            let trace = build_nano_dispatch_trace(idx, kind, &meta).expect("트레이스 성공");
            assert_eq!(trace.block_idx() as usize, idx);
            assert_eq!(trace.kind(), kind);
            assert_eq!(trace.context_tokens(), 32_769);
            assert_eq!(trace.steps().len(), trace.len());
            assert!(!trace.is_empty());
            assert_eq!(trace.get(0).map(|s| s.op), trace.steps().first().map(|s| s.op));
            assert!(trace.get(trace.len()).is_none());
            assert_eq!(trace.as_ref(), trace.steps());
            assert_eq!(trace.iter().count(), trace.len());
            assert_event_contract(&trace);

            match kind {
                NanoBlockKind::Gdp { num_streams } => {
                    gdp_count += 1;
                    assert_eq!(num_streams, NANO_NUM_ATTENTION_HEADS);
                    assert_eq!(plan.far_access_policy, FarAccessPolicy::DenseStaged);
                    assert_eq!(
                        plan.far_access_policy.to_core(),
                        CoreFarAccessPolicy::DenseStaged
                    );
                    assert!(!plan.zero_copy_far_kv);
                    assert!(plan.topk_launch.is_none());
                    assert_eq!(plan.offload_sync, NanoOffloadSyncPlan::new());
                    assert_eq!(plan.offload_sync.ring_bytes, 128 * 1024 * 1024);
                    assert_eq!(plan.offload_sync.max_threads, 8);
                    assert!(plan.offload_sync.fused_relu2_q8_1);
                    for role in [
                        NanoSyncRole::GpuResidentReady,
                        NanoSyncRole::CpuMissReady,
                        NanoSyncRole::CpuOffloadDone,
                        NanoSyncRole::BlockDone,
                    ] {
                        let spec = plan.offload_sync.event(role).expect("이벤트 슬롯");
                        assert_eq!(spec.slot as usize, role.slot());
                        assert_eq!(plan.offload_sync.slot(role), Some(role.slot() as u8));
                    }
                    assert_eq!(
                        plan.offload_sync
                            .event(NanoSyncRole::CpuMissReady)
                            .map(|s| s.cpu_poll),
                        Some(true)
                    );
                    assert_eq!(
                        plan.offload_sync
                            .event(NanoSyncRole::CpuOffloadDone)
                            .map(|s| s.stream),
                        Some(NanoStreamRole::OffloadCompletion)
                    );

                    // GDP 스캔: 32 스트림/32행 블록 → grid 1, block 256, 32KiB 공유.
                    let gdp = plan.gdp_scan_launch.expect("GDP 런치");
                    assert_eq!(gdp.grid_x, 1);
                    assert_eq!(gdp.block_x, 256);
                    assert_eq!(gdp.shared_mem_bytes, 32 * 1024);

                    assert_ops(&trace, &GDP_OPS);
                    let trace_gdp = trace
                        .steps()
                        .iter()
                        .find(|s| s.op == NanoDispatchOp::GdpScanPromptSm86)
                        .and_then(|s| s.launch)
                        .expect("GDP 스캔 런치 내장");
                    assert_eq!(trace_gdp, gdp);
                    let rms = trace
                        .steps()
                        .iter()
                        .find(|s| s.op == NanoDispatchOp::RmsNorm)
                        .and_then(|s| s.launch)
                        .expect("RMSNorm 런치");
                    assert_eq!(rms.grid_x, 1);
                    assert_eq!(rms.block_x, 256);
                }
                NanoBlockKind::Sdsa { top_k } => {
                    sdsa_count += 1;
                    assert_eq!(top_k, 2048);
                    assert_eq!(plan.far_access_policy, FarAccessPolicy::NanoZeroCopy);
                    assert_eq!(
                        plan.far_access_policy.to_core(),
                        CoreFarAccessPolicy::SparseMapped
                    );
                    assert_eq!(plan.far_access_policy.as_str(), "NanoZeroCopy");
                    assert_eq!(NANO_FAR_ACCESS_POLICY, FarAccessPolicy::NanoZeroCopy);
                    assert!(plan.zero_copy_far_kv, "32769 토큰은 Zero-Copy 경로");
                    assert!(plan.gdp_scan_launch.is_none());
                    let topk = plan.topk_launch.expect("Top-K 런치");
                    assert_eq!(topk.grid_x, 1);
                    assert_eq!(topk.block_x, 256);
                    assert_eq!(topk.shared_mem_bytes, 0);

                    assert_ops(&trace, &SDSA_OPS);
                    let attn = &trace.steps()[2];
                    assert!(attn.zero_copy);
                    assert_eq!(attn.context_tokens, 32_769);
                    assert_eq!(attn.kernel, "sdsa_sparse_attn_zero_copy");
                    let trace_topk = trace.steps()[1].launch.expect("Top-K 런치 내장");
                    assert_eq!(trace_topk, topk);
                }
            }

            // ReLU²+Q8_1 런치: valid_rows * 16 전문가, 528열, clamp 4.0.
            let relu2 = plan.relu2_q8_1_launch.expect("ReLU² 런치");
            assert_eq!(relu2.block_x, 256);
            assert!(relu2.grid_x > 0);
        }

        assert_eq!(gdp_count, NANO_NUM_GDP_LAYERS);
        assert_eq!(sdsa_count, NANO_NUM_SDSA_LAYERS);
        assert_eq!(gdp_count + sdsa_count, NANO_NUM_LAYERS);
        assert!(nano_block_kind_for_layer(NANO_NUM_LAYERS).is_none());
    }

    #[test]
    fn one_million_context_uses_host_pinned_zero_copy_path() {
        // 1,039,559 토큰 컨텍스트: 0-based 마지막 위치 = 1,039,558.
        let meta = StepMeta::single(1_039_558);
        let kind = NanoBlockKind::Sdsa { top_k: 2048 };
        let plan = plan_nano_block(39, kind, &meta).expect("1M 계획");
        assert_eq!(plan.context_tokens, 1_039_559);
        assert_eq!(plan.far_access_policy, FarAccessPolicy::NanoZeroCopy);
        assert!(plan.zero_copy_far_kv);
        let topk = plan.topk_launch.expect("Top-K 런치");
        assert_eq!(topk.grid_x, 1);
        assert_eq!(topk.block_x, 256);
        assert_eq!(
            nano_indexer_key_vram_bytes(u64::from(NANO_MAX_CONTEXT)),
            Some(NANO_INDEXER_KEY_VRAM_1M_BYTES)
        );
        assert_eq!(
            NANO_INDEXER_KEY_VRAM_1M_BYTES / (1024 * 1024),
            1296,
            "1M 인덱서 키 VRAM = 1,296 MiB"
        );

        let trace = build_nano_dispatch_trace(39, kind, &meta).expect("1M 트레이스");
        assert_ops(&trace, &SDSA_OPS);
        assert_eq!(trace.context_tokens(), 1_039_559);
        assert_eq!(trace.far_access_policy(), FarAccessPolicy::NanoZeroCopy);
        assert!(
            trace
                .iter()
                .all(|s| s.op != NanoDispatchOp::SdsaNearAttn),
            "1M 경로에 Near VRAM 어텐션 단계가 없어야 함"
        );
        let zero_copy: Vec<_> = trace
            .iter()
            .filter(|s| s.op == NanoDispatchOp::SdsaHostPinnedZeroCopyAttn)
            .collect();
        assert_eq!(zero_copy.len(), 1);
        assert!(zero_copy[0].zero_copy);
        assert_eq!(zero_copy[0].context_tokens, 1_039_559);
        assert_eq!(zero_copy[0].kernel, "sdsa_sparse_attn_zero_copy");
        assert_event_contract(&trace);
    }

    #[test]
    fn near_and_zero_copy_boundary_at_kv_resident_default() {
        let kind = NanoBlockKind::Sdsa { top_k: 2048 };

        // 32,768 토큰(pos 32,767)까지는 Near VRAM.
        let near = build_nano_dispatch_trace(4, kind, &StepMeta::single(32_767)).unwrap();
        assert_eq!(near.context_tokens(), 32_768);
        assert!(near
            .iter()
            .any(|s| s.op == NanoDispatchOp::SdsaNearAttn && !s.zero_copy));
        assert!(!near
            .iter()
            .any(|s| s.op == NanoDispatchOp::SdsaHostPinnedZeroCopyAttn));

        // 32,769 토큰(pos 32,768)부터 Far Host Pinned Zero-Copy.
        let far = build_nano_dispatch_trace(4, kind, &StepMeta::single(32_768)).unwrap();
        assert_eq!(far.context_tokens(), 32_769);
        let step = far
            .iter()
            .find(|s| s.op == NanoDispatchOp::SdsaHostPinnedZeroCopyAttn)
            .expect("Zero-Copy 단계");
        assert!(step.zero_copy);
        assert_eq!(step.context_tokens, 32_769);
    }

    #[test]
    fn trace_is_copy_fixed_capacity_and_no_heap_fields() {
        let meta = StepMeta::single(127);
        let trace = build_nano_dispatch_trace(0, nano_block_kind_for_layer(0).unwrap(), &meta)
            .expect("트레이스");
        // Copy 타입: 복사 후에도 원본과 동일하며 고정 배열만 포함한다.
        let copied = trace;
        assert_eq!(trace, copied);
        assert!(std::mem::size_of::<NanoDispatchTrace>() <= 2048);
        assert_eq!(trace.len(), 9);
        assert_eq!(
            std::mem::size_of_val(trace.steps()),
            trace.steps().len() * std::mem::size_of::<NanoDispatchStep>()
        );
        // 미사용 슬롯은 용량 한도까지 고정 배열로 유지된다.
        assert!(NANO_MAX_TRACE_OPS >= trace.len());
    }

    #[test]
    fn multi_row_verify_meta_propagates_rows_and_validates() {
        let mut meta = StepMeta::default();
        meta.valid_rows = 4;
        meta.max_pos = 500;
        for i in 0..4 {
            meta.pos[i] = 497 + i as u32;
            meta.tree_mask[i] = (1u32 << (i + 1)) - 1;
        }
        let kind = NanoBlockKind::Gdp { num_streams: 32 };
        let trace = build_nano_dispatch_trace(3, kind, &meta).expect("4행 트레이스");
        assert_eq!(trace.len(), 9);
        let relu2 = trace.steps().last().unwrap().launch.expect("ReLU² 런치");
        // rows = 4 * 16 = 64, cols = 528 → 블록 64*17 = 1088 → warp8 그리드 136.
        assert_eq!(relu2.grid_x, 136);
        assert_eq!(relu2.block_x, 256);
        let gdp = trace.steps()[2].launch.expect("GDP 런치");
        // grid = ceil(32/32) = 1 (행 수가 아니라 스트림 수 기준), steps=4.
        assert_eq!(gdp.grid_x, 1);
        assert_eq!(gdp.shared_mem_bytes, 32 * 1024);
    }

    #[test]
    fn validation_rejects_out_of_contract_inputs() {
        let good = StepMeta::single(0);
        let gdp = NanoBlockKind::Gdp { num_streams: 32 };
        let sdsa = NanoBlockKind::Sdsa { top_k: 2048 };

        assert_eq!(
            plan_nano_block(40, gdp, &good),
            Err(NanoExecError::BlockIndexOutOfRange { block_idx: 40 })
        );
        assert_eq!(
            plan_nano_block(0, NanoBlockKind::Gdp { num_streams: 0 }, &good),
            Err(NanoExecError::InvalidNumStreams(0))
        );
        assert_eq!(
            plan_nano_block(0, NanoBlockKind::Gdp { num_streams: 1025 }, &good),
            Err(NanoExecError::InvalidNumStreams(1025))
        );
        assert_eq!(
            plan_nano_block(4, NanoBlockKind::Sdsa { top_k: 0 }, &good),
            Err(NanoExecError::InvalidTopK(0))
        );
        assert_eq!(
            plan_nano_block(4, NanoBlockKind::Sdsa { top_k: 2049 }, &good),
            Err(NanoExecError::InvalidTopK(2049))
        );
        assert_eq!(
            plan_nano_block(0, gdp, &StepMeta::default()),
            Err(NanoExecError::InvalidStepMeta)
        );
        assert_eq!(
            plan_nano_block(0, gdp, &StepMeta::single(NANO_MAX_CONTEXT)),
            Err(NanoExecError::ContextTooLarge(NANO_MAX_CONTEXT))
        );

        let mut bad_pos = StepMeta::single(10);
        bad_pos.pos[0] = 11;
        assert_eq!(
            build_nano_dispatch_trace(0, gdp, &bad_pos),
            Err(NanoExecError::InvalidStepMeta)
        );
        let mut bad_mask = StepMeta::single(10);
        bad_mask.tree_mask[0] = 0;
        assert_eq!(
            build_nano_dispatch_trace(0, gdp, &bad_mask),
            Err(NanoExecError::InvalidStepMeta)
        );
        let mut bad_rows = StepMeta::single(10);
        bad_rows.valid_rows = (MAX_STEP_ROWS + 1) as u32;
        assert_eq!(
            build_nano_dispatch_trace(0, gdp, &bad_rows),
            Err(NanoExecError::InvalidStepMeta)
        );

        // 경계값은 허용된다.
        assert!(plan_nano_block(0, gdp, &good).is_ok());
        assert!(plan_nano_block(4, sdsa, &good).is_ok());
        let max_ok = plan_nano_block(4, sdsa, &StepMeta::single(NANO_MAX_CONTEXT - 1)).unwrap();
        assert_eq!(max_ok.context_tokens, NANO_MAX_CONTEXT);
        assert!(build_nano_dispatch_trace(4, sdsa, &StepMeta::single(NANO_MAX_CONTEXT - 1)).is_ok());
    }

    #[test]
    fn error_display_is_nonempty_without_allocation() {
        let e = NanoExecError::InvalidTopK(0);
        assert!(!e.to_string().is_empty());
        let e = NanoExecError::BlockIndexOutOfRange { block_idx: 99 };
        assert!(e.to_string().contains("99"));
    }
}
