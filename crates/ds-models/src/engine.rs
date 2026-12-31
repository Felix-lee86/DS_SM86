//! Phase 1-6 추론 파이프라인 오케스트레이터.
//!
//! `LoadedModel` 정적 enum 디스패치 위에 채팅 템플릿·토크나이저·레고 KV 캐시·
//! 샘플러·투기적 검증기·UTF-8 스트리밍 디코더를 하나의 완료 요청 흐름으로 연결한다.
//! 실제 GPU 커널은 후속 Phase에서 연결하되, 본 모듈은 CPU 시뮬레이션으로
//! 프롬프트 포맷 → 레고 캐시 매칭 → 프리필 → 디코드 → 통계 산출 E2E를 보장한다.

/// `/health` `pp` 필드 원천.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpHealthInfo {
    pub devices: [i32; 2],
    pub split_layer: u32,
    pub transport: &'static str,
    /// 스테이지별 이 엔진이 점유한 VRAM(적재 전후 `cuMemGetInfo` 여유량 차이).
    pub stage0_vram_bytes: u64,
    pub stage1_vram_bytes: u64,
    /// 병목 스테이지 기준으로 확정한 Near(VRAM 상주) KV 셀.
    pub near_cells: u32,
}

/// 기존 Muse 전용 호출자 호환용.
pub type MusePpInfo = PpHealthInfo;

mod muse_batch;
mod muse_pp;
use muse_batch::MuseBatch;
pub use muse_batch::{MuseBatchInput, UnifiedOutput, UnifiedPrefill, UnifiedShape};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ds_core::{
    CacheRestoreMode, ChatImage, ChatMessage, ChatTemplate, EngineError, FitqFile, GenerationArena as _,
    LegoKvCache, LegoPlan, PackHeader, ReasoningEffort, Result, Sampler as CoreSampler, SamplerConfig,
    SpeculativeVerifier, Tokenizer,
};
use ds_core::vision_cache::{image_embed_key, ImageEmbedCache};
use ds_cuda::{
    dflash_tap_index_for_layer, qgkv_attn_gate_binding, qgkv_projection_bindings, ArenaConfig,
    ArenaRegions, CudaDriver, CudaGraphExec, DeviceBuf, DflashDraftSampling, DflashGpuState,
    DflashTreeCandidates, GenerationArena,
    GraphBucket, GraphStateMachine, MuseExecError, MuseGpuExecutor, MuseGpuSession,
    FitqVramWeights, MuseLayerBindings, MuseLayerPlan, MuseProjection,
    PinnedBuf, StepMeta, ATTN_SPLITKV_MAX_ROWS, ATTN_SPLITKV_SCRATCH_BYTES, DEVICE_ALIGN,
    MAX_STEP_ROWS,
    MUSE_LOGICAL_VOCAB_SIZE, MUSE_NUM_LAYERS, MUSE_NUM_Q_HEADS, MUSE_PREFILL_BATCH_ROWS,
    MUSE_PREFILL_MIN_BATCH_TOKENS, MUSE_VERIFY_GRAPH_ROWS, MUSE_VOCAB_SIZE,
    MUSE_W8A8_WORKSPACE_BYTES, SAMPLE_TOPK_MAX_ROWS, TREE_VERIFY_MAX_ACCEPTED,
    MUSE_TREE_VERIFY_GRAPH_ROWS,
};

use crate::block_kv_store::{BlockAssemblyPlan, BlockKvStore, BlockSegment};
use crate::contract::{ModelArch, RuntimeConfig, Sampler as ContractSampler};
use crate::guards::{
    max_repeat_token_limit, reject_non_finite_logits, DecodeOutputFilter, ScopeDropGuard,
    StopReason, TokenFlow,
};
use crate::models::hy41::{Hy41ExecutionPlan, Hy41Flash, Hy41SessionState};
use crate::models::muse_glimmer::plan::MusePlan;
use crate::models::muse_glimmer::{MuseExecutionPlan, MuseGlimmer, MuseMeta, MuseSessionState};
use crate::models::qwen4::{Qwen4ExecutionPlan, Qwen4Moe, Qwen4SessionState};
use crate::models::qwen4::gpu_runtime::{Qwen4GpuRuntime, Qwen4Penalties, Qwen4RuntimeInfo};
use crate::models::{LoadedModel, ModelKind};
use crate::online_collect::{OnlineCollector, VerifyCollectRecord};
use crate::ram_kv_cache::{RamKvCache, RamKvCacheConfig, RamKvSlot};
use crate::selective_prefill::{select_prompt_tokens, SelectivePrefillConfig};
use crate::spec_decode::{
    build_ddtree, committed_spec_tokens, ddtree_enabled, effective_draft_tokens,
    greedy_tree_result, gpu_spec_verify_enabled, gpu_topkp_sampling_supported,
    spec_decode_enabled, verify_greedy_argmax_ids, DdTree,
    DepthCandidateSet, DflashDrafter, TreeCandidate, MAX_TREE_NODES,
};

/// 추론 엔진 실행 백엔드.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionBackend {
    /// CPU 시뮬레이션 경로(모델 상태/캐시만 갱신).
    CpuSim,
    /// CUDA 드라이버 + `sm_86` cubin을 사용하는 Muse GPU 실행 경로.
    CudaSm86,
}

impl Default for ExecutionBackend {
    fn default() -> Self {
        Self::CpuSim
    }
}

/// 열린 FITQ 가중치 팩의 요약 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedPackInfo {
    /// 팩 포맷 이름(`fitq`).
    pub format: &'static str,
    /// 팩 포맷 버전.
    pub format_version: u32,
    /// 팩에 포함된 텐서 수.
    pub tensor_count: usize,
    /// 팩 텐서 데이터 총 바이트 수.
    pub total_bytes: u64,
}

impl LoadedPackInfo {
    /// FITQ 1.0(`.fitq`) 파일에서 요약 메타데이터를 추출한다.
    pub fn from_fitq(file: &FitqFile) -> Self {
        Self {
            format: "fitq",
            format_version: u32::try_from(file.header().version).unwrap_or(u32::MAX),
            tensor_count: file.tensor_count(),
            total_bytes: file.file_len(),
        }
    }

    /// FITQ 2.0(`fitq_manifest.json` + sharded safetensors) 팩에서 요약 메타데이터를 추출한다.
    pub fn from_fitq2(pack: &ds_core::fitq2_pack::Fitq2Pack) -> Self {
        let total_bytes: u64 = pack.manifest().shards.iter().map(|s| s.bytes).sum();
        Self {
            format: "fitq2",
            format_version: ds_core::fitq2_pack::CONTAINER_VERSION,
            tensor_count: pack.manifest().tensors.len(),
            total_bytes,
        }
    }
}

/// 완료 요청 1건의 실행 통계.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompletionStats {
    /// 실제로 프리필 계산한 토큰 수(캐시 복원 토큰 제외).
    pub prefill_toks: usize,
    /// 디코드 루프에서 확정·방출한 토큰 수(스톱 토큰 제외).
    pub decode_toks: usize,
    /// 종료 토큰보다 먼저 생성 또는 문맥 한도에 도달했는지 여부.
    pub reached_length: bool,
    /// 레고 KV 캐시에서 복원한 토큰 수.
    pub cached_toks: usize,
    /// 프리필 처리량(tokens/s). 계산 토큰이 없으면 0.
    pub prefill_tps: f64,
    /// 디코드 처리량(tokens/s). 방출 토큰이 없으면 0.
    pub decode_tps: f64,
    /// 이번 요청에서 CUDA Graph 재생으로 실행한 M=1 스텝 수.
    pub cuda_graph_hits: u64,
    /// 이번 요청에서 새로 캡처한 CUDA Graph 수.
    pub cuda_graph_captures: u64,
    /// 디코드 라운드 수(`step_decode_window` 호출 수, 투기·단독 합계).
    pub decode_rounds: usize,
    /// 그중 투기적 디코드(드래프트+검증) 라운드 수.
    pub spec_rounds: usize,
    /// 엔진 내부 라운드 평균 시간(ms, `step_decode_window` 구간만).
    pub engine_round_ms: f64,
    /// 디코드 루프 라운드 평균 시간(ms, 출력 필터·콜백·호스트 처리 포함).
    pub http_round_ms: f64,
    /// 스트리밍 디코더가 완성한 최종 출력 문자열.
    pub output: String,
}

/// Muse CUDA 실행기와 그 드라이버에 수명을 의존하는 VRAM 자원을 묶은 소유 상태.
///
/// `executor`를 `Box`로 고정해 그 주소를 안정적으로 유지하며, 드라이버를 빌리는
/// 필드(`weights`/`session`/버퍼들)를 `executor`보다 먼저 선언해 drop 순서를
/// 보장한다(구조체 필드는 선언 순서대로 drop된다).
struct MuseGpuState {
    batch: Option<MuseBatch>,
    fitq: Option<FitqVramWeights<'static>>,
    fitq_drafter: Option<ds_cuda::FitqDrafterWeights<'static>>,
    fitq_drafter_vram: u64,
    fitq_host_embed: bool,
    /// 12GB 자동 산정으로 다시 세운 메모리 계획(엔진 `plan.memory` 반영 대기).
    fit_memory: Option<MusePlan>,
    session: MuseGpuSession<'static>,
    kv_pool: Option<DeviceBuf<'static>>,
    scratch: Option<DeviceBuf<'static>>,
    pinned_host: Option<PinnedBuf<'static>>,
    /// RAM KV 전송용 단일 스테이징 버퍼. 드라이버보다 먼저 해제한다.
    archive_host: Option<PinnedBuf<'static>>,
    /// 스텝 토큰 ID H2D용 고정 디바이스 버퍼(추론 중 재할당 0회).
    token_ids: Option<DeviceBuf<'static>>,
    /// LM-head FP32 로짓 D2H용 고정 디바이스 버퍼.
    logits_dev: Option<DeviceBuf<'static>>,
    /// 선할당 호스트 FP32 로짓 버퍼(D2H 대상).
    logits_host: Vec<f32>,
    /// GPU argmax fast-path가 계산한 다음 토큰 ID(전체 로짓 D2H 경로면 `None`).
    precomputed_token: Option<u32>,
    /// M=1 Near KV 디코드 그래프 실행 핸들(가중치/아레나 세대 고정).
    cuda_graph: Option<CudaGraphExec<'static>>,
    /// M=1 디코드 그래프 캡처 시점의 DFlash 탭 상태 스냅샷(재생 후 복원용).
    decode_graph_taps: Option<(usize, u8)>,
    /// M=1 디코드 그래프가 Near-Sparse 모드로 캡처됐는지(모드 전환 시 1회 재캡처).
    decode_graph_sparse: Option<bool>,
    /// 그래프 캡처/재생 상태 머신(캡처/재생 카운터 포함).
    graph: GraphStateMachine,
    /// 캡처 실패 후에는 같은 세션에서 재시도하지 않고 eager 경로를 유지한다.
    graph_capture_failed: bool,
    /// `response_format` JSON 제약 요청 중이면 LM-head를 항상 전체 로짓 D2H(Host) 모드로 실행한다.
    /// 마스킹은 호스트 로짓에서만 가능하므로 Argmax/GPU Top-K 헤드는 `logits_host`를 갱신하지 않는다.
    json_host_logits: bool,
    /// Near KV M=16 검증창 전용 그래프 상태 머신(세션 `verify_graph`/`verify_sparse_graph`
    /// 슬롯 연동, 인덱스 0=Dense / 1=Near-Sparse).
    verify_graph_state: [GraphStateMachine; 2],
    /// 검증창 그래프 캡처 시점의 DFlash 탭 상태 스냅샷(재생 후 복원용).
    verify_graph_taps: [Option<(usize, u8)>; 2],
    /// 검증창 그래프가 argmax(false)/GPU Top-K 샘플링(true) 중 어느 모드인지.
    verify_graph_topkp: [Option<bool>; 2],
    /// 검증창 그래프 캡처 실패 후 eager 경로를 유지한다.
    verify_graph_capture_failed: [bool; 2],
    /// Near KV M=32 DDTree 검증창 전용 그래프 상태 머신(인덱스 0=Dense / 1=Near-Sparse).
    tree_verify_graph_state: [GraphStateMachine; 2],
    /// M=32 DDTree 그래프 캡처 시점의 DFlash 탭 상태 스냅샷.
    tree_verify_graph_taps: [Option<(usize, u8)>; 2],
    /// M=32 DDTree 그래프가 greedy(false)/GPU 트리 샘플링(true) 모드인지.
    tree_verify_graph_topkp: [Option<bool>; 2],
    /// M=32 DDTree 그래프 캡처 실패 후 eager 경로를 유지한다.
    tree_verify_graph_capture_failed: [bool; 2],
    /// DFlash 구조·문맥을 보유하는 투기적 초안 공급기.
    drafter: DflashDrafter,
    /// 실제 `dflash.*` GPU 상주 5층 드래프터(팩에 없으면 `None` → 기존 폴백).
    dflash: Option<DflashGpuState<'static>>,
    /// 비전 가중치(호스트 힙)·실행기. 세션 cuBLAS/스트림/프리필 스크래치를 재사용한다(상주 VRAM 0).
    vision: Option<VisionState>,
    /// 현재 요청의 이미지 임베딩 구간(프리필 임베딩 직후 덮어쓴다). 텍스트 요청은 항상 비어 있다.
    image_spans: Vec<ImageEmbedSpan>,
    /// 2장 PP 스테이지 1(GPU `d1`: 층 `[split..52)` + LM-head). `DS_PP_DEVICES` 미지정이면 `None`.
    /// 자체 실행기를 소유하며 스테이지 0 `executor`보다 먼저 drop된다.
    pp_stage1: Option<muse_pp::MusePpStage1>,
    executor: Box<MuseGpuExecutor>,
}

/// 이미지 1장의 임베딩 구간: 프롬프트 위치 `[start_pos, start_pos + rows)`의 FP32 `[rows, hidden]`.
struct ImageEmbedSpan {
    start_pos: usize,
    embeds: Vec<f32>,
}

struct VisionLoaded {
    weights: ds_cuda::vision::VisionWeights,
    exec: ds_cuda::vision::VisionExecutor<'static>,
}

struct VisionState {
    path: std::path::PathBuf,
    slots: usize,
    norm: ds_cuda::vision::VisionNorm,
    max_tokens: usize,
    /// 지연 로딩(Lazy-load): 텍스트 전용 부팅 시 `fq6` 304텐서 CPU 역양자화(+10s)를 건너뛰고 첫 이미지 요청 시 1회 로드한다.
    loaded: Option<VisionLoaded>,
}

/// 저-VRAM 단일 슬롯 모드의 출력 토큰 상한(패치 2048개 = 토큰 512).
const VISION_LOW_VRAM_MAX_TOKENS: usize = 512;

/// 현재 프리필 스크래치 포인터로 비전 스크래치 분할을 계산한다(레이어 0 바인딩 기준).
fn vision_scratch_plan(
    gpu: &MuseGpuState,
    plan: &MuseExecutionPlan,
) -> Result<ds_cuda::vision::VisionScratchPlan> {
    let regions = gpu
        .executor
        .arena()
        .regions()
        .ok_or_else(|| EngineError::Gpu("Muse 아레나 미할당".into()))?;
    let bases = MuseArenaBases {
        kv: gpu.kv_pool.as_ref().map_or(0, DeviceBuf::as_raw),
        scratch: gpu.scratch.as_ref().map_or(0, DeviceBuf::as_raw),
        pinned: gpu.pinned_host.as_ref().map_or(0, |b| b.as_ptr() as u64),
    };
    let b0 = compose_muse_gpu_layer(gpu, plan, 0, &regions, bases)?;
    Ok(ds_cuda::vision::plan_vision_scratch(
        b0.attn_norm_in,
        b0.w8a8_out_i32,
        b0.w8a8_out2_i32,
        b0.w8a8_workspace,
    ))
}

/// `DS_VISION_MAX_TOKENS`(기본 1024, 1..=4096 클램프).
pub fn vision_max_tokens_from(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(1024)
        .min(4096)
}

/// `DS_VISION_NORM`: `imagenet`이면 ImageNet, 그 외(기본)는 processor_config 공식 값 HALF.
pub fn vision_norm_from(raw: Option<&str>) -> ds_cuda::vision::VisionNorm {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("imagenet") => ds_cuda::vision::VisionNorm::IMAGENET,
        _ => ds_cuda::vision::VisionNorm::HALF,
    }
}

/// 토큰열의 각 `<|patch|>`(200092) 1개를 해당 이미지의 `n_out`개로 확장한다.
/// 반환: (확장된 토큰, 이미지별 `(start_pos, n_out)`).
pub fn expand_image_tokens(
    tokens: &[u32],
    n_outs: &[usize],
) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
    let marks = tokens.iter().filter(|&&t| t == ds_core::IMAGE_TOKEN_ID).count();
    if marks != n_outs.len() {
        return Err(EngineError::InvalidConfig(format!(
            "이미지 자리표시자 {marks}개 != 이미지 {}장",
            n_outs.len()
        )));
    }
    let extra: usize = n_outs.iter().map(|n| n.saturating_sub(1)).sum();
    let mut out = Vec::with_capacity(tokens.len() + extra);
    let mut spans = Vec::with_capacity(n_outs.len());
    let mut img = 0usize;
    for &t in tokens {
        if t == ds_core::IMAGE_TOKEN_ID {
            let n = n_outs[img];
            img += 1;
            spans.push((out.len(), n));
            out.extend(std::iter::repeat(t).take(n));
        } else {
            out.push(t);
        }
    }
    Ok((out, spans))
}

/// 현재 청크 `[start_pos, start_pos+rows)`와 겹치는 이미지 임베딩을 `dst`(FP32 `[rows, hidden]`)에 덮어쓴다.
fn overlay_image_embeds(
    gpu: &MuseGpuState,
    start_pos: u32,
    rows: usize,
    dst: u64,
    hidden: u32,
) -> std::result::Result<(), ds_cuda::MuseExecError> {
    if gpu.image_spans.is_empty() {
        return Ok(());
    }
    let h = hidden as usize;
    let (a, b) = (start_pos as usize, start_pos as usize + rows);
    for sp in &gpu.image_spans {
        let n = sp.embeds.len() / h;
        let (lo, hi) = (a.max(sp.start_pos), b.min(sp.start_pos + n));
        if lo >= hi {
            continue;
        }
        let data = &sp.embeds[(lo - sp.start_pos) * h..(hi - sp.start_pos) * h];
        gpu.session
            .upload_f32_rows(dst + ((lo - a) * h * 4) as u64, data)?;
    }
    Ok(())
}

/// 이 위치(1행)가 이미지 구간이면 true(그래프 재생 경로 우회용).
fn in_image_span(gpu: &MuseGpuState, pos: u32) -> bool {
    let p = pos as usize;
    gpu.image_spans
        .iter()
        .any(|sp| p >= sp.start_pos && p < sp.start_pos + sp.embeds.len() / ds_cuda::vision::VISION_OUT_DIM)
}

impl MuseGpuState {
    /// 스테이지 0(및 2장 PP 시 스테이지 1) 스트림을 모두 드레인한다(취소·요청 종료 공통 단일 진입점).
    /// `synchronize`는 자기 컨텍스트를 current로 바꾸므로 스테이지 1을 먼저, 스테이지 0을 마지막에 드레인해
    /// 반환 시 스테이지 0 컨텍스트가 current로 남게 한다.
    fn drain_streams(&self) -> ds_cuda::CudaResult<()> {
        let stage1 = self.pp_stage1.as_ref().map_or(Ok(()), |s1| s1.synchronize());
        self.session.synchronize()?;
        stage1
    }

    /// CUDA 드라이버·컨텍스트·커널 세션을 1회 열어 고정 상태를 만든다.
    fn open() -> std::result::Result<Self, MuseExecError> {
        let registry = ds_cuda::load_default_registry()?;
        let arena = GenerationArena::new(ArenaConfig::default());
        // DS_PP_DEVICES 미지정이면 0번(기존 `MuseGpuExecutor::new`와 동일).
        let executor = Box::new(MuseGpuExecutor::new_on_device(
            muse_pp::stage0_device()?,
            registry,
            arena,
        )?);
        // SAFETY: `executor`는 Box라 이후 `MuseGpuState`가 이동해도 주소가 고정되며,
        // `session`/`weights`/버퍼 필드는 모두 `executor`보다 먼저 drop된다.
        let executor_ref: &'static MuseGpuExecutor =
            unsafe { &*(executor.as_ref() as *const MuseGpuExecutor) };
        let session = executor_ref.open_session()?;
        session.synchronize()?;
        Ok(Self {
            batch: None,
            fitq: None,
            fitq_drafter: None,
            fitq_drafter_vram: 0,
            fitq_host_embed: false,
            fit_memory: None,
            session,
            kv_pool: None,
            scratch: None,
            pinned_host: None,
            archive_host: None,
            token_ids: None,
            logits_dev: None,
            logits_host: Vec::new(),
            precomputed_token: None,
            cuda_graph: None,
            decode_graph_taps: None,
            decode_graph_sparse: None,
            graph: GraphStateMachine::new(),
            graph_capture_failed: false,
            json_host_logits: false,
            verify_graph_state: std::array::from_fn(|_| GraphStateMachine::new()),
            verify_graph_taps: [None, None],
            verify_graph_topkp: [None, None],
            verify_graph_capture_failed: [false, false],
            tree_verify_graph_state: std::array::from_fn(|_| GraphStateMachine::new()),
            tree_verify_graph_taps: [None, None],
            tree_verify_graph_topkp: [None, None],
            tree_verify_graph_capture_failed: [false, false],
            drafter: DflashDrafter::default(),
            dflash: None,
            vision: None,
            image_spans: Vec::new(),
            pp_stage1: None,
            executor,
        })
    }

    fn weights_loaded(&self) -> bool {
        self.fitq.is_some()
    }

    /// 스테이지 0(이 실행기)이 실행하는 층 수(단일 GPU = 52, PP = 분할점).
    fn stage0_layer_count(&self) -> u32 {
        self.pp_stage1.as_ref().map_or(MUSE_NUM_LAYERS, |pp| pp.split())
    }

    /// 드래프터용 Hybrid SVD LM-Head(`lmhead_svd512.bin`/`384.bin`)가 VRAM에 적재되었는지 여부.
    fn draft_svd_loaded(&self) -> bool {
        self.fitq.as_ref().is_some_and(|f| f.lm_svd.is_some())
    }

    fn vram_weights_bytes(&self) -> u64 {
        self.fitq.as_ref().map_or(0, |f| f.vram_bytes)
            + self.fitq_drafter_vram
            + self.pp_stage1.as_ref().map_or(0, |pp| pp.weights_bytes())
    }

    /// 임베딩/최종 norm/LM-head 포인터·스케일 추출(FITQ 모드 호환).
    fn weight_params(
        &self,
    ) -> Option<(u64, u64, f32, u64, u64, u64, f32)> {
        if let Some(f) = &self.fitq {
            return Some((
                f.embedding_ptr.unwrap_or(1),
                1,
                1.0,
                f.output_norm_ptr,
                f.lm_head.streams,
                f.lm_head.s_row,
                1.0,
            ));
        }
        None
    }

    /// 12GB 자동 산정: 가중치 적재 직후 실가용 VRAM으로 (프리필 행, Near)를 확정하고 계획을 다시 세운다.
    /// `DS_G12_AUTO_FIT` 미설정·다중 슬롯·저-VRAM 예산 없음이면 입력 계획을 그대로 돌려준다(기존 동작).
    fn g12_refit(
        &mut self,
        driver: &CudaDriver,
        memory: MusePlan,
        meta: &MuseMeta,
        slots: usize,
    ) -> std::result::Result<MusePlan, String> {
        self.fit_memory = None;
        let (auto_rows, auto_near) =
            ds_cuda::parse_g12_auto_fit(std::env::var("DS_G12_AUTO_FIT").ok().as_deref());
        let Some(budget_mib) = ds_cuda::low_vram_budget_mib() else {
            return Ok(memory);
        };
        if slots != 1 || !(auto_rows || auto_near) {
            return Ok(memory);
        }
        let (free, total) = driver
            .mem_get_info()
            .map_err(|err| format!("12GB 자동 산정 메모리 조회 실패: {err}"))?;
        let avail = ds_cuda::g12_fit_avail_bytes(free, total, budget_mib);
        let user_rows = (!auto_rows).then(ds_cuda::muse_scratch_rows);
        let user_near = (!auto_near).then_some(memory.near_cells);
        let (rows, near, plan) = g12_fit_plan(meta, memory.max_context, avail, user_rows, user_near)?;
        if auto_rows {
            ds_cuda::set_auto_scratch_rows(rows);
        }
        eprintln!(
            "[gpu-profile] 12GB 자동 산정: 가용 {} MiB(예산 {budget_mib}, 여유 {} MiB 제외) → 프리필 행 {rows}, Near {near}",
            avail / (1024 * 1024),
            ds_cuda::low_vram::G12_FIT_RESERVE_MIB
        );
        self.fit_memory = Some(plan);
        Ok(plan)
    }

    /// `.fitq` 타깃(+선택 드래프터)을 VRAM에 적재하고 아레나를 선할당한다.
    fn load_fitq_weights(
        &mut self,
        target: FitqFile,
        drafter: Option<FitqFile>,
        memory: MusePlan,
        meta: &MuseMeta,
    ) -> std::result::Result<u64, String> {
        if muse_pp::pp_requested()? {
            return Err("DS_PP_DEVICES 2장 PP는 FITQ 2.0(fitq_manifest.json) 팩 전용입니다".into());
        }
        self.pp_stage1 = None;
        if let Some(df) = drafter.as_ref() {
            ds_core::fitq_pack::verify_drafter_pairing(&target, df)
                .map_err(|err| format!("FITQ 드래프터 페어링 검증 실패: {err}"))?;
        }
        // 기존 그래프/드래프터 상태 초기화
        let slots = crate::models::qwen4::slots::parse_max_running(
            std::env::var("DS_MAX_RUNNING").ok().as_deref(),
        )?;
        self.batch = None;
        self.cuda_graph = None;
        self.decode_graph_taps = None;
        self.decode_graph_sparse = None;
        self.graph = GraphStateMachine::new();
        self.graph_capture_failed = false;
        self.session.clear_verify_graph();
        self.session.clear_verify_sparse_graph();
        self.verify_graph_state = std::array::from_fn(|_| GraphStateMachine::new());
        self.verify_graph_taps = [None, None];
        self.verify_graph_topkp = [None, None];
        self.verify_graph_capture_failed = [false, false];
        self.session.clear_tree_verify_graph();
        self.session.clear_tree_verify_sparse_graph();
        self.tree_verify_graph_state = std::array::from_fn(|_| GraphStateMachine::new());
        self.tree_verify_graph_taps = [None, None];
        self.tree_verify_graph_topkp = [None, None];
        self.tree_verify_graph_capture_failed = [false, false];
        if let Some(df) = self.dflash.as_mut() {
            df.clear_draft_graphs();
        }
        self.dflash = None;

        let context = self.executor.context();
        // SAFETY: `executor`는 Box로 주소가 고정되어 있으며, 아래에서 빌린 자원은
        // `MuseGpuState`의 필드 순서상 `executor`보다 먼저 drop된다.
        let driver: &'static CudaDriver =
            unsafe { &*(self.executor.driver() as *const CudaDriver) };
        // 저-VRAM(DS_VRAM_BUDGET_MIB<=12288)이면 2.5 GiB 임베딩을 Host RAM에 강제 상주시킨다.
        let low_vram = ds_cuda::low_vram_budget_mib();
        let embed_on_host = low_vram.is_some()
            || std::env::var("DS_EMBED_ON_HOST").ok().as_deref() == Some("1");
        // 저-VRAM 진단: 가중치 적재 전 기준 사용량(CUDA 컨텍스트·모듈·cuBLAS 등)
        let base_used_mib = if low_vram.is_some() {
            driver
                .mem_get_info()
                .map(|(f, t)| t.saturating_sub(f) as f64 / (1024.0 * 1024.0))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let mark = |label: &str| {
            if low_vram.is_some() {
                if let Ok((f, t)) = driver.mem_get_info() {
                    eprintln!("[low-vram] {label}: 사용 {:.0} MiB", t.saturating_sub(f) as f64 / 1048576.0);
                }
            }
        };
        let fitq = FitqVramWeights::load(driver, context, target, embed_on_host)
            .map_err(|err| format!("FITQ 타깃 VRAM 적재 실패: {err}"))?;
        mark("타깃 적재 후");
        let drafter_weights = match drafter {
            Some(df) => match ds_cuda::FitqDrafterWeights::load(
                driver,
                context,
                df,
                ddtree_enabled(),
                low_vram.is_some(),
            ) {
                Ok(w) => Some(w),
                Err(err) => {
                    eprintln!("[dflash-fallback] FITQ 드래프터 적재 실패, 폴백: {err}");
                    None
                }
            },
            None => None,
        };

        mark("드래프터 적재 후");
        let memory = self.g12_refit(driver, memory, meta, slots)?;
        let mut drafter_weights = drafter_weights;
        let drafter_vram = drafter_weights.as_ref().map_or(0, |w| w.vram_bytes);
        let (config, budget, batch) = if slots == 1 {
            (muse_arena_config(0, &memory)?, memory.budget, None)
        } else {
            self.prepare_muse_batch(driver, slots, memory, &fitq, drafter_weights.take())?
        };
        let mut arena = GenerationArena::new(config);
        let layout = arena
            .plan(budget)
            .map_err(|err| format!("FITQ 아레나 예산 검증 실패: {err}"))?;
        arena
            .allocate(layout)
            .map_err(|err| format!("FITQ 아레나 선할당 실패: {err}"))?;
        let regions = arena
            .regions()
            .ok_or_else(|| "FITQ 아레나 영역 계산 누락".to_string())?;

        let allocate_device = |bytes: u64,
                               what: &str|
         -> std::result::Result<Option<DeviceBuf<'static>>, String> {
            if bytes == 0 {
                return Ok(None);
            }
            let len = usize::try_from(bytes)
                .map_err(|_| format!("FITQ {what} 크기가 usize 범위를 초과: {bytes} B"))?;
            driver
                .mem_alloc(len)
                .map(Some)
                .map_err(|err| format!("FITQ {what} VRAM 할당 실패({bytes} B): {err}"))
        };
        let kv_pool = allocate_device(regions.kv_pages.size, "KV 풀")?;
        let scratch = allocate_device(regions.scratch.size, "스크래치")?;
        let pinned_host = if regions.pinned_host.size == 0 {
            None
        } else {
            let len = usize::try_from(regions.pinned_host.size)
                .map_err(|_| "FITQ Pinned 크기 usize 초과".to_string())?;
            Some(
                driver
                    .mem_host_alloc_with_flags(
                        len,
                        ds_cuda::CU_MEMHOSTALLOC_PORTABLE | ds_cuda::CU_MEMHOSTALLOC_DEVICEMAP,
                    )
                    .map_err(|err| format!("FITQ Pinned 할당 실패: {err}"))?,
            )
        };
        let token_ids =
            allocate_device(u64::from(MUSE_PREFILL_BATCH_ROWS) * 4, "토큰 ID")?;
        let logits_rows = MAX_STEP_ROWS as u64;
        let logits_bytes = MUSE_VOCAB_SIZE
            .checked_mul(logits_rows)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "FITQ 로짓 버퍼 크기 오버플로".to_string())?;
        let logits_dev = allocate_device(logits_bytes, "로짓")?;
        let logits_host_len = usize::try_from(MUSE_VOCAB_SIZE.saturating_mul(logits_rows))
            .map_err(|_| "FITQ 로짓 원소 수 usize 초과".to_string())?;

        mark("KV풀·스크래치·로짓 할당 후");
        *self.executor.arena_mut() = arena;
        if slots == 1 {
            let head = fitq.lm_head;
            self.session
                .configure_fitq(head)
                .map_err(|err| format!("FITQ 세션 설정 실패: {err}"))?;
            mark("세션 configure_fitq 후");
            self.dflash = match drafter_weights {
                Some(w) => match DflashGpuState::load_fitq(driver, context, w) {
                    Ok(state) => Some(state),
                    Err(err) => {
                        eprintln!("[dflash-fallback] FITQ 드래프터 상태 초기화 실패, 폴백: {err}");
                        None
                    }
                },
                None => None,
            };
        }
        self.batch = batch;
        let fitq_vram = fitq.vram_bytes;
        self.fitq = Some(fitq);
        self.fitq_drafter = None;
        self.fitq_drafter_vram = drafter_vram;
        self.fitq_host_embed = embed_on_host;
        self.kv_pool = kv_pool;
        self.scratch = scratch;
        self.pinned_host = pinned_host;
        self.token_ids = token_ids;
        self.logits_dev = logits_dev;
        self.logits_host = vec![0.0f32; logits_host_len];
        self.precomputed_token = None;
        let _ = meta;
        // 하드 가드: 저-VRAM 예산 초과 시 기동을 거부한다(디바이스 사용량 = total - free).
        if let Some(budget_mib) = low_vram {
            driver
                .ctx_set_current(context)
                .map_err(|err| format!("저-VRAM 가드 컨텍스트 설정 실패: {err}"))?;
            let (free, total) = driver
                .mem_get_info()
                .map_err(|err| format!("저-VRAM 가드 메모리 조회 실패: {err}"))?;
            let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[low-vram] 예산 {budget_mib} MiB, 적재 전 기준 {base_used_mib:.0} MiB, 기동 직후 사용 {:.0} MiB (타깃 {:.0} + 드래프터 {:.0} + KV풀 {:.0} + 스크래치 {:.0}), 프리필 행 {}",
                mib(total.saturating_sub(free)),
                mib(fitq_vram),
                mib(drafter_vram),
                mib(regions.kv_pages.size),
                mib(regions.scratch.size),
                ds_cuda::muse_scratch_rows()
            );
            ds_cuda::check_vram_budget(total.saturating_sub(free), budget_mib)?;
        }
        Ok(fitq_vram + drafter_vram)
    }

    /// FITQ 2.0(`fitq_manifest.json` + sharded safetensors) Muse 타깃(+선택 드래프터)을 VRAM에 적재하고 아레나를 선할당한다.
    fn load_fitq2_weights(
        &mut self,
        target: std::sync::Arc<ds_core::fitq2_pack::Fitq2Pack>,
        drafter: Option<std::sync::Arc<ds_core::fitq2_pack::Fitq2Pack>>,
        drafter_v1: Option<FitqFile>,
        memory: MusePlan,
        meta: &MuseMeta,
    ) -> std::result::Result<u64, String> {
        let slots = crate::models::qwen4::slots::parse_max_running(
            std::env::var("DS_MAX_RUNNING").ok().as_deref(),
        )?;
        self.batch = None;
        self.cuda_graph = None;
        self.decode_graph_taps = None;
        self.decode_graph_sparse = None;
        self.graph = GraphStateMachine::new();
        self.graph_capture_failed = false;
        self.session.clear_verify_graph();
        self.session.clear_verify_sparse_graph();
        self.verify_graph_state = std::array::from_fn(|_| GraphStateMachine::new());
        self.verify_graph_taps = [None, None];
        self.verify_graph_topkp = [None, None];
        self.verify_graph_capture_failed = [false, false];
        self.session.clear_tree_verify_graph();
        self.session.clear_tree_verify_sparse_graph();
        self.tree_verify_graph_state = std::array::from_fn(|_| GraphStateMachine::new());
        self.tree_verify_graph_taps = [None, None];
        self.tree_verify_graph_topkp = [None, None];
        self.tree_verify_graph_capture_failed = [false, false];
        if let Some(df) = self.dflash.as_mut() {
            df.clear_draft_graphs();
        }
        self.dflash = None;
        // 2장 PP: 기존 스테이지 1을 먼저 반납한 뒤 스테이지 1 실행기 생성·가용 VRAM 기반 분할 확정.
        self.pp_stage1 = None;
        let pp = muse_pp::MusePpLoader::open(self, slots)?;

        let context = self.executor.context();
        // SAFETY: `executor`는 Box로 주소가 고정되어 있으며, 아래에서 빌린 자원은
        // `MuseGpuState`의 필드 순서상 `executor`보다 먼저 drop된다.
        let driver: &'static CudaDriver =
            unsafe { &*(self.executor.driver() as *const CudaDriver) };
        let low_vram = ds_cuda::low_vram_budget_mib();
        // exact BF16 head(2.5 GiB) 체크포인트는 임베딩(2.5 GiB)까지 올리면 24 GB에서 KV 여유가 없으므로
        // 임베딩을 호스트 mmap(+0 MiB VRAM)으로 자동 전환한다(`DS_EMBED_ON_HOST=0`으로 강제 VRAM).
        let embed_env = std::env::var("DS_EMBED_ON_HOST").ok();
        let embed_on_host = low_vram.is_some()
            || embed_env.as_deref() == Some("1")
            || (embed_env.as_deref() != Some("0") && ds_cuda::fitq2_pack_has_exact_bf16_head(&target));

        let stage1_target = pp.as_ref().map(|_| std::sync::Arc::clone(&target));
        let fitq = match pp.as_ref() {
            None => FitqVramWeights::load_v2(driver, context, target, embed_on_host),
            // PP 스테이지 0: 임베딩 + 층 [0..split)만 적재(LM-head는 스테이지 1).
            Some(loader) => FitqVramWeights::load_v2_range(
                driver,
                context,
                target,
                embed_on_host,
                0..loader.split(),
                true,
                false,
            ),
        }
        .map_err(|err| format!("FITQ2 타깃 VRAM 적재 실패: {err}"))?;
        if pp.is_some() && (drafter.is_some() || drafter_v1.is_some()) {
            eprintln!("[pp] 2장 PP 모드는 DFlash2 드래프터를 적재하지 않습니다(AR 디코드, Spec는 후속 단계)");
        }
        let drafter_weights = if pp.is_some() { None } else { match drafter {
            Some(df) => match ds_cuda::FitqDrafterWeights::load_v2(
                driver,
                context,
                df,
                ddtree_enabled(),
                low_vram.is_some(),
            ) {
                Ok(w) => Some(w),
                Err(err) => {
                    eprintln!("[dflash-fallback] FITQ2 드래프터 적재 실패, 폴백: {err}");
                    None
                }
            },
            // 크로스 페어링: FITQ 2.0 본체 + FITQ 1.0 DFlash2 드래프터(히든/로짓 FP32 인터페이스 동일).
            None => match drafter_v1 {
                Some(df) => match ds_cuda::FitqDrafterWeights::load(
                    driver,
                    context,
                    df,
                    ddtree_enabled(),
                    low_vram.is_some(),
                ) {
                    Ok(w) => Some(w),
                    Err(err) => {
                        eprintln!("[dflash-fallback] FITQ1 드래프터(FITQ2 본체 페어링) 적재 실패, 폴백: {err}");
                        None
                    }
                },
                None => None,
            },
        } };
        // PP: 스테이지 1(층 [split..52) + LM-head) 적재 → 병목 스테이지 기준 Near KV 확정 → 스테이지 0 계획으로 대체.
        let mut memory = memory;
        let mut pp_stage1 = match (pp, stage1_target) {
            (Some(loader), Some(stage1_target)) => {
                let stage1 = loader.finish(driver, context, stage1_target, &memory, meta)?;
                self.fit_memory = None;
                memory = stage1.stage0_memory;
                Some(stage1)
            }
            _ => {
                memory = self.g12_refit(driver, memory, meta, slots)?;
                None
            }
        };
        let mut drafter_weights = drafter_weights;
        let drafter_vram = drafter_weights.as_ref().map_or(0, |w| w.vram_bytes);
        let (config, budget, batch) = if slots == 1 {
            (muse_arena_config(0, &memory)?, memory.budget, None)
        } else {
            self.prepare_muse_batch(driver, slots, memory, &fitq, drafter_weights.take())?
        };
        let mut arena = GenerationArena::new(config);
        let layout = arena
            .plan(budget)
            .map_err(|err| format!("FITQ2 아레나 예산 검증 실패: {err}"))?;
        arena
            .allocate(layout)
            .map_err(|err| format!("FITQ2 아레나 선할당 실패: {err}"))?;
        let regions = arena
            .regions()
            .ok_or_else(|| "FITQ2 아레나 영역 계산 누락".to_string())?;

        let allocate_device = |bytes: u64,
                               what: &str|
         -> std::result::Result<Option<DeviceBuf<'static>>, String> {
            if bytes == 0 {
                return Ok(None);
            }
            let len = usize::try_from(bytes)
                .map_err(|_| format!("FITQ2 {what} 크기가 usize 범위를 초과: {bytes} B"))?;
            driver
                .mem_alloc(len)
                .map(Some)
                .map_err(|err| format!("FITQ2 {what} VRAM 할당 실패({bytes} B): {err}"))
        };
        let kv_pool = allocate_device(regions.kv_pages.size, "KV 풀")?;
        let scratch = allocate_device(regions.scratch.size, "스크래치")?;
        let pinned_host = if regions.pinned_host.size == 0 {
            None
        } else {
            let len = usize::try_from(regions.pinned_host.size)
                .map_err(|_| "FITQ2 Pinned 크기 usize 초과".to_string())?;
            Some(
                driver
                    .mem_host_alloc_with_flags(
                        len,
                        ds_cuda::CU_MEMHOSTALLOC_PORTABLE | ds_cuda::CU_MEMHOSTALLOC_DEVICEMAP,
                    )
                    .map_err(|err| format!("FITQ2 Pinned 할당 실패: {err}"))?,
            )
        };
        let token_ids =
            allocate_device(u64::from(MUSE_PREFILL_BATCH_ROWS) * 4, "토큰 ID")?;
        let logits_rows = MAX_STEP_ROWS as u64;
        let logits_bytes = MUSE_VOCAB_SIZE
            .checked_mul(logits_rows)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "FITQ2 로짓 버퍼 크기 오버플로".to_string())?;
        let logits_dev = allocate_device(logits_bytes, "로짓")?;
        let logits_host_len = usize::try_from(MUSE_VOCAB_SIZE.saturating_mul(logits_rows))
            .map_err(|_| "FITQ2 로짓 원소 수 usize 초과".to_string())?;

        *self.executor.arena_mut() = arena;
        if slots == 1 {
            // PP 스테이지 0은 본체 FITQ2 커널·임베딩 스크래치만 쓰고 헤드 커널은 실행하지 않는다
            // (헤드 메타만 스테이지 1에서 빌려 동일 버퍼 형상으로 설정).
            let (head, head_bf16, head_bf16_rows) = match pp_stage1.as_ref() {
                Some(stage1) => stage1.head_binding(),
                None => (fitq.lm_head, fitq.lm_head_bf16, fitq.lm_head_bf16_rows),
            };
            self.session
                .configure_fitq_with_bf16_head(head, head_bf16, head_bf16_rows)
                .map_err(|err| format!("FITQ2 세션 설정 실패: {err}"))?;
            self.dflash = match drafter_weights {
                Some(w) => match DflashGpuState::load_fitq(driver, context, w) {
                    Ok(state) => Some(state),
                    Err(err) => {
                        eprintln!("[dflash-fallback] FITQ2 드래프터 상태 초기화 실패, 폴백: {err}");
                        None
                    }
                },
                None => None,
            };
        }
        self.batch = batch;
        let fitq_vram = fitq.vram_bytes;
        self.fitq = Some(fitq);
        self.fitq_drafter = None;
        self.fitq_drafter_vram = drafter_vram;
        self.fitq_host_embed = embed_on_host;
        self.kv_pool = kv_pool;
        self.scratch = scratch;
        self.pinned_host = pinned_host;
        self.token_ids = token_ids;
        self.logits_dev = logits_dev;
        self.logits_host = vec![0.0f32; logits_host_len];
        self.precomputed_token = None;
        let _ = meta;
        if let Some(stage1) = pp_stage1.as_mut() {
            stage1.record_stage0_vram(driver, context);
        }
        let stage1_vram = pp_stage1.as_ref().map_or(0, |stage1| stage1.weights_bytes());
        self.pp_stage1 = pp_stage1;
        if let Some(budget_mib) = low_vram {
            driver
                .ctx_set_current(context)
                .map_err(|err| format!("저-VRAM 가드 컨텍스트 설정 실패: {err}"))?;
            let (free, total) = driver
                .mem_get_info()
                .map_err(|err| format!("저-VRAM 가드 메모리 조회 실패: {err}"))?;
            ds_cuda::check_vram_budget(total.saturating_sub(free), budget_mib)?;
        }
        Ok(fitq_vram + drafter_vram + stage1_vram)
    }
}

/// 모델별 실행 계획·세션 상태 쌍(정적 enum).
#[derive(Debug)]
enum ModelRuntime {
    Muse {
        plan: MuseExecutionPlan,
        state: MuseSessionState,
    },
    Qwen4 {
        plan: Qwen4ExecutionPlan,
        state: Qwen4SessionState,
    },
    Hy41 {
        plan: Hy41ExecutionPlan,
        state: Hy41SessionState,
    },
}

/// 모델 공통 KV 레이아웃 요약(플러그인별 상이한 필드를 1회 매핑).
#[derive(Debug, Clone, Copy)]
struct RuntimeKvLayout {
    max_context: u32,
    near_cells: u32,
    far_cells: u32,
    cell_bytes: u64,
    near_kv_bytes: u64,
    swa_ring_bytes: u64,
    drafter_ring_bytes: u64,
    far_stage_bytes: u64,
    num_kv_heads: u32,
}

impl ModelRuntime {
    fn max_context(&self) -> u32 {
        match self {
            ModelRuntime::Muse { plan, .. } => plan.memory.max_context,
            ModelRuntime::Qwen4 { plan, .. } => plan.memory.max_context,
            ModelRuntime::Hy41 { plan, .. } => plan.memory.max_context,
        }
    }

    fn committed_kv_len(&self) -> u32 {
        match self {
            ModelRuntime::Muse { state, .. } => state.committed_kv_len,
            ModelRuntime::Qwen4 { state, .. } => state.committed_kv_len,
            ModelRuntime::Hy41 { state, .. } => state.committed_kv_len,
        }
    }

    fn set_committed_kv_len(&mut self, len: u32) {
        match self {
            ModelRuntime::Muse { state, .. } => state.committed_kv_len = len,
            ModelRuntime::Qwen4 { state, .. } => state.committed_kv_len = len,
            ModelRuntime::Hy41 { state, .. } => state.committed_kv_len = len,
        }
    }

    fn near_cells(&self) -> u32 {
        match self {
            ModelRuntime::Muse { plan, .. } => plan.memory.near_cells,
            ModelRuntime::Qwen4 { plan, .. } => plan.memory.near_cells,
            ModelRuntime::Hy41 { plan, .. } => plan.memory.near_cells,
        }
    }

    fn window_tokens(&self) -> u32 {
        match self {
            ModelRuntime::Muse { plan, .. } => plan.meta.swa_window,
            ModelRuntime::Qwen4 { plan, .. } => plan.meta.qsa_budget,
            ModelRuntime::Hy41 { plan, .. } => plan.meta.index_topk,
        }
    }

    fn kv_layout(&self) -> RuntimeKvLayout {
        match self {
            ModelRuntime::Muse { plan, .. } => RuntimeKvLayout {
                max_context: plan.memory.max_context,
                near_cells: plan.memory.near_cells,
                far_cells: plan.memory.far_cells,
                cell_bytes: plan.memory.kv_cell_bytes,
                near_kv_bytes: plan.memory.near_kv_bytes,
                swa_ring_bytes: plan.memory.swa_ring_bytes,
                drafter_ring_bytes: plan.memory.drafter_ring_bytes,
                far_stage_bytes: plan.memory.far_stage_bytes,
                num_kv_heads: plan.meta.num_kv_heads,
            },
            ModelRuntime::Qwen4 { plan, .. } => RuntimeKvLayout {
                max_context: plan.memory.max_context,
                near_cells: plan.memory.near_cells,
                far_cells: plan.memory.far_cells,
                cell_bytes: plan.memory.kv_cell_bytes,
                near_kv_bytes: plan.memory.near_kv_bytes,
                swa_ring_bytes: 0,
                drafter_ring_bytes: 0,
                far_stage_bytes: 0,
                num_kv_heads: plan.meta.num_kv_heads,
            },
            ModelRuntime::Hy41 { plan, .. } => RuntimeKvLayout {
                max_context: plan.memory.max_context,
                near_cells: plan.memory.near_cells,
                far_cells: plan.memory.far_cells,
                cell_bytes: plan.memory.kv_cell_bytes,
                near_kv_bytes: plan.memory.near_kv_bytes,
                swa_ring_bytes: 0,
                drafter_ring_bytes: 0,
                far_stage_bytes: 0,
                num_kv_heads: plan.meta.num_kv_heads,
            },
        }
    }
}

/// 프롬프트 실행 세그먼트(복원 또는 계산).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentKind {
    Restore,
    Compute,
}

/// 1-슬롯 Prefix 캐시 LCP 최소 재사용 길이.
pub const PREFIX_CACHE_MIN_LCP: usize = 16;

/// `DS_PREFIX_CACHE` 값 해석(기본 ON, `0`/`off`/`false` 이면 비활성).
pub fn prefix_cache_enabled_from(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0") | Some("off") | Some("false")
    )
}

/// 환경변수 기반 Prefix 캐시 활성 여부(기본 ON).
pub fn prefix_cache_enabled() -> bool {
    prefix_cache_enabled_from(std::env::var("DS_PREFIX_CACHE").ok().as_deref())
}

/// `DS_ADAPTIVE_SPEC` 해석: 기본 OFF, `1/true/on`이면 투기적 디코드 적응 게이트 활성.
///
/// 기본 OFF 근거(perf/fitq-decode-core 실측): 게이트가 저수락 구간에서 M=1 단독
/// 디코드(~22.6 ms/토큰)로 8토큰씩 전환하면, 투기 라운드(~30.8 ms, E[τ]≈2~3)보다
/// 토큰당 비용이 커서 자유 JSON 80.8→93.3, KO 산문 64.6→66.8 tok/s로 오히려 손해다.
pub fn adaptive_spec_enabled_from(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// `DS_ADAPTIVE_SPEC` 환경변수(기본 OFF).
pub fn adaptive_spec_enabled() -> bool {
    adaptive_spec_enabled_from(std::env::var("DS_ADAPTIVE_SPEC").ok().as_deref())
}

const ADAPTIVE_SPEC_WINDOW: usize = 4;
const ADAPTIVE_SPEC_COOLDOWN_TOKENS: u32 = 8;

/// 저수락률 구간(Thrashing)에서 M=1 단독 디코드로 잠시 전환하는 경량 게이트.
#[derive(Debug, Clone)]
struct AdaptiveSpecGate {
    enabled: bool,
    history: [u32; ADAPTIVE_SPEC_WINDOW],
    len: usize,
    head: usize,
    cooldown: u32,
}

impl AdaptiveSpecGate {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            history: [0; ADAPTIVE_SPEC_WINDOW],
            len: 0,
            head: 0,
            cooldown: 0,
        }
    }

    fn should_speculate(&self) -> bool {
        self.cooldown == 0
    }

    fn record_spec_window(&mut self, accepted_tokens: u32) {
        if !self.enabled || self.cooldown > 0 {
            return;
        }
        self.history[self.head] = accepted_tokens;
        self.head = (self.head + 1) % ADAPTIVE_SPEC_WINDOW;
        if self.len < ADAPTIVE_SPEC_WINDOW {
            self.len += 1;
        }
        if self.len == ADAPTIVE_SPEC_WINDOW {
            let sum: u32 = self.history.iter().sum();
            // 이동평균 수락 토큰 < 0.8 (sum/4 < 4/5).
            if sum * 5 < (ADAPTIVE_SPEC_WINDOW as u32) * 4 {
                self.cooldown = ADAPTIVE_SPEC_COOLDOWN_TOKENS;
                self.history = [0; ADAPTIVE_SPEC_WINDOW];
                self.len = 0;
                self.head = 0;
            }
        }
    }

    fn record_single_token(&mut self) {
        if self.cooldown > 0 {
            self.cooldown -= 1;
        }
    }
}

/// 두 토큰열의 최장 공통 접두사 길이.
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// 이미지 임베딩 캐시: 이미지 바이트 SHA-256 → 비전 인코더 출력(`[n_out, 6656]` FP32).
///
/// 같은 이미지는 매 턴 재인코딩하지 않는다(요청당 ~2.85s 절감). 인코딩은
/// `(rgb, h, w, 고정 가중치)`의 결정론적 순수 함수라 캐시와 재인코딩이 비트 동일하다.
/// KV 오염과 무관: 프리필은 매 요청 새로 돌고, 캐시된 임베딩을 같은 위치에 주입한다.
/// 직전 정상 완료 요청이 남긴 1-슬롯 Prefix 캐시 상태.
///
/// `tokens`는 KV/DFlash2에 정확히 커밋된 토큰열(`prompt + 확정 생성 토큰`)이고
/// `committed_len`은 그 시점의 실제 KV/DFlash2 커밋 길이다.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct PrefixCacheSlot {
    valid: bool,
    tokens: Vec<u32>,
    committed_len: u32,
    /// 커밋 시점 요청의 이미지 SHA-256 키(순서 포함). 현재 요청과 다르면 재사용 거절
    /// (같은 `<|patch|>` 토큰이 다른 이미지 KV와 오염되는 것을 막는다).
    image_keys: Vec<[u8; 32]>,
}

/// 새 요청에서 재사용할 프리픽스 길이를 결정한다.
///
/// - 활성 상태이고 슬롯이 유효하며 LCP가 최소 16토큰 이상일 때만 히트한다.
/// - `lcp == prompt_len`이면 마지막 토큰의 로짓을 위해 1토큰을 남긴다.
/// - Global Near KV(`near_cells`) 범위와 DFlash2 링 보유 범위를 벗어나면 거절한다.
pub fn plan_prefix_reuse(
    enabled: bool,
    slot_valid: bool,
    prev_tokens: &[u32],
    prev_committed_len: u32,
    prompt: &[u32],
    near_cells: u32,
    dflash_ring: Option<(i64, i64, usize)>,
) -> usize {
    if !enabled || !slot_valid || prompt.len() <= 1 || prev_tokens.is_empty() || near_cells == 0 {
        return 0;
    }
    let committed_cap = (prev_committed_len as usize).min(prev_tokens.len());
    if committed_cap <= PREFIX_CACHE_MIN_LCP {
        return 0;
    }
    let mut lcp = common_prefix_len(&prev_tokens[..committed_cap], prompt);
    if lcp == prompt.len() {
        // 마지막 1토큰은 로짓/샘플링을 위해 다시 계산한다.
        lcp = prompt.len() - 1;
    }
    if lcp < PREFIX_CACHE_MIN_LCP {
        return 0;
    }
    if lcp > near_cells as usize || lcp > prev_committed_len as usize {
        return 0;
    }
    if let Some((ring_from, ring_end, ring_cells)) = dflash_ring {
        let pos = lcp as i64;
        if pos < ring_from || pos > ring_end {
            return 0;
        }
        // 직전 세션의 링 용량을 한 바퀴 이상 지나친 프리픽스는 덮어써졌을 수 있다.
        if ring_cells > 0
            && (prev_committed_len as usize).saturating_sub(lcp) >= ring_cells
        {
            return 0;
        }
    }
    lcp
}

/// 추론 파이프라인 오케스트레이터.
pub struct InferenceEngine {
    kind: ModelKind,
    weights: LoadedModel,
    runtime: ModelRuntime,
    backend: ExecutionBackend,
    pack_info: Option<LoadedPackInfo>,
    muse_gpu: Option<Box<MuseGpuState>>,
    /// Qwen4 전용 GPU 서빙 런타임(Phase 2C-1, Muse 경로와 완전 분리).
    qwen4_gpu: Option<Box<Qwen4GpuRuntime>>,
    /// Hy4.1-flash 전용 GPU 서빙 런타임(내장 DFly2.1·Engram 포함, Muse/Qwen4 경로와 완전 분리).
    hy41_gpu: Option<Box<crate::models::hy41::gpu_runtime::Hy41GpuRuntime>>,
    /// Qwen4 요청 샘플링 페널티(서버가 요청 단위로 설정).
    qwen4_penalties: Qwen4Penalties,
    /// GPU 초기화/가중치 적재 실패 원문(정상이면 `None`).
    gpu_init_error: Option<String>,
    tokenizer: Tokenizer,
    template: ChatTemplate,
    /// 현재 요청의 Muse Glimmer Reasoning 수준(요청 시작 전 서버가 설정).
    reasoning_effort: ReasoningEffort,
    lego: LegoKvCache,
    sampler: CoreSampler,
    verifier: SpeculativeVerifier,
    model_sampler: ContractSampler,
    max_new_tokens: usize,
    prefill_chunk_tokens: usize,
    /// 요청별 스톱 문자열 시퀀스(빈 문자열은 무시).
    stop_sequences: Vec<String>,
    /// 첫 디코드 스텝 로짓 진단 로그(`DS_DEBUG_LOGITS=1`)를 이미 출력했는지.
    debug_logits_logged: bool,
    /// `DS_DEBUG_SPEC=1` 창별 누적 통계(수락률·초안/검증 시간).
    spec_debug_windows: u64,
    spec_debug_accepted: u64,
    spec_debug_proposed: u64,
    spec_debug_draft_ms: f64,
    spec_debug_verify_ms: f64,
    /// 직전 정상 완료 요청의 1-슬롯 Prefix 캐시 상태.
    prefix_cache: PrefixCacheSlot,
    /// 이미지 임베딩 LRU 캐시(`DS_VISION_CACHE_MB`, 기본 1024 MB = 1 GiB).
    image_embed_cache: ImageEmbedCache,
    /// `DS_PREFIX_CACHE` 해석값(기본 ON, `0`이면 비활성).
    prefix_cache_enabled: bool,
    /// 멀티-세션 512K 전환 TTFT 최소화용 Host RAM LRU KV 캐시(`DS_RAM_KV_CACHE_MIB`).
    ram_kv: RamKvCache,
    /// 문서 재조합 시 Global NoPE 13층 INT8 KV 블록을 memcpy 조립하는 블록 캐시.
    block_kv: BlockKvStore,
    /// 직전 `lego.store_prompt` 시점의 이미지 키(현재 요청과 다르면 Lego 매칭 거절).
    lego_image_keys: Vec<[u8; 32]>,
    /// `DS_ADAPTIVE_SPEC` 적응 투기 게이트(기본 OFF, `1`이면 활성).
    adaptive_spec_gate: AdaptiveSpecGate,
    /// 온라인 검증 표본 수집기(env로 활성).
    online_collect: OnlineCollector,
    online_model_type: String,
    online_config_sha: String,
    online_step: u64,
    /// 요청별 `response_format` JSON Schema 제약 설정(요청 종료 시 자동 초기화).
    response_format: Option<ds_core::ResponseFormat>,
    /// 토크나이저 어휘 첫 바이트 256버킷 인덱스(최초 JSON 제약 요청 시 1회 지연 생성).
    vocab_byte_index: Option<std::sync::Arc<ds_core::VocabByteIndex>>,
    /// Muse 디코드 루프용 활성 JSON 로짓 마스커.
    active_json_masker: Option<ds_core::JsonLogitMasker>,
    /// 요청 단위 비동기 취소 플래그(프리필 청크·디코드 라운드 경계에서 검사).
    cancel_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl InferenceEngine {
    /// 모델 팩과 토크나이저로 엔진을 로드한다.
    ///
    /// 채팅 템플릿은 모델 아키텍처 기본값(Muse→`Muse`, Nano→`Mistral`)을 사용한다.
    pub fn load(
        kind: ModelKind,
        pack: &PackHeader,
        cfg: RuntimeConfig,
        tokenizer: Tokenizer,
    ) -> Result<Self> {
        let template = match kind {
            ModelKind::Muse if tokenizer.token_id("<|message|>").is_some() => ChatTemplate::MuseGlimmer,
            ModelKind::Muse => ChatTemplate::Muse,
            ModelKind::Qwen4 => ChatTemplate::ChatML,
            ModelKind::Hy41 => ChatTemplate::Hy41,
        };
        Self::load_with_template(kind, pack, cfg, tokenizer, template)
    }

    /// 채팅 템플릿을 명시해 엔진을 로드한다.
    pub fn load_with_template(
        kind: ModelKind,
        pack: &PackHeader,
        cfg: RuntimeConfig,
        tokenizer: Tokenizer,
        template: ChatTemplate,
    ) -> Result<Self> {
        let (weights, runtime) = match kind {
            ModelKind::Muse => {
                let (weights, plan, state) = <MuseGlimmer as ModelArch>::load(pack, &cfg)?;
                (
                    LoadedModel::Muse(weights),
                    ModelRuntime::Muse { plan, state },
                )
            }
            ModelKind::Qwen4 => {
                let (weights, plan, state) = <Qwen4Moe as ModelArch>::load(pack, &cfg)?;
                (
                    LoadedModel::Qwen4(weights),
                    ModelRuntime::Qwen4 { plan, state },
                )
            }
            ModelKind::Hy41 => {
                let (weights, plan, state) = <Hy41Flash as ModelArch>::load(pack, &cfg)?;
                (
                    LoadedModel::Hy41(weights),
                    ModelRuntime::Hy41 { plan, state },
                )
            }
        };

        // 스톱 토큰이 토크나이저에 없으면 요청 시작 전에 실패한다.
        let _ = template.stop_token_ids(&tokenizer)?;

        // Muse는 CUDA 드라이버와 sm_86 cubin이 모두 준비되면 자동으로 GPU 경로를
        // 선택하고, 그 외 환경에서는 조용히 CPU 시뮬레이션으로 폴백한다.
        let (backend, muse_gpu, gpu_init_error) = if kind == ModelKind::Muse {
            match MuseGpuState::open() {
                Ok(state) => (ExecutionBackend::CudaSm86, Some(Box::new(state)), None),
                Err(err) => {
                    eprintln!("[ds-models] GPU 초기화 실패(cpu_sim 폴백): {err}");
                    (ExecutionBackend::CpuSim, None, Some(err.to_string()))
                }
            }
        } else {
            (ExecutionBackend::CpuSim, None, None)
        };

        Ok(Self {
            kind,
            weights,
            runtime,
            backend,
            pack_info: None,
            muse_gpu,
            qwen4_gpu: None,
            hy41_gpu: None,
            qwen4_penalties: Qwen4Penalties::default(),
            gpu_init_error,
            tokenizer,
            template,
            reasoning_effort: ReasoningEffort::None,
            lego: LegoKvCache::new(),
            sampler: CoreSampler::new(SamplerConfig::default()),
            verifier: SpeculativeVerifier::new(SamplerConfig::default()),
            model_sampler: ContractSampler::default(),
            max_new_tokens: 16,
            prefill_chunk_tokens: 4096,
            stop_sequences: Vec::new(),
            debug_logits_logged: false,
            spec_debug_windows: 0,
            spec_debug_accepted: 0,
            spec_debug_proposed: 0,
            spec_debug_draft_ms: 0.0,
            spec_debug_verify_ms: 0.0,
            prefix_cache: PrefixCacheSlot::default(),
            lego_image_keys: Vec::new(),
            image_embed_cache: ImageEmbedCache::new(
                std::env::var("DS_VISION_CACHE_MB")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&v| v > 0)
                    .map(|mb| mb * 1024 * 1024)
                    .unwrap_or(1024 * 1024 * 1024), // 기본 1 GiB(Basalt-Ada와 동일)
            ),
            prefix_cache_enabled: prefix_cache_enabled(),
            ram_kv: RamKvCache::from_env(),
            block_kv: BlockKvStore::from_env(),
            adaptive_spec_gate: AdaptiveSpecGate::new(adaptive_spec_enabled()),
            online_collect: OnlineCollector::from_env(),
            online_model_type: "muse-glimmer".to_string(),
            online_config_sha: String::new(),
            online_step: 0,
            response_format: None,
            vocab_byte_index: None,
            active_json_masker: None,
            cancel_flag: None,
        })
    }

    /// 1-슬롯 Prefix 캐시 활성 여부를 명시적으로 덮어쓴다(테스트·설정용).
    pub fn with_prefix_cache_enabled(mut self, enabled: bool) -> Self {
        self.prefix_cache_enabled = enabled;
        if !enabled {
            self.prefix_cache = PrefixCacheSlot::default();
            self.ram_kv.clear();
        }
        self
    }

    /// Host RAM KV 캐시 설정을 명시적으로 덮어쓴다(테스트·설정용).
    pub fn with_ram_kv_cache_config(mut self, cfg: RamKvCacheConfig) -> Self {
        self.ram_kv = RamKvCache::new(cfg);
        self
    }

    /// 레고 KV 캐시를 교체한다(테스트·설정용).
    pub fn with_lego_cache(mut self, lego: LegoKvCache) -> Self {
        self.lego = lego;
        self
    }

    /// 채팅 템플릿을 교체하고 스톱 토큰 존재를 검증한다.
    pub fn with_chat_template(mut self, template: ChatTemplate) -> Result<Self> {
        let _ = template.stop_token_ids(&self.tokenizer)?;
        self.template = template;
        Ok(self)
    }

    /// 현재 Reasoning 수준을 반환한다.
    pub fn reasoning_effort(&self) -> ReasoningEffort {
        self.reasoning_effort
    }

    /// 다음 요청의 Reasoning 수준을 설정한다(서버가 요청 단위로 설정·복원).
    pub fn set_reasoning_effort(&mut self, effort: ReasoningEffort) {
        self.reasoning_effort = effort;
    }

    /// 다음 요청의 `response_format` 제약을 설정한다(요청 종료 시 자동 초기화).
    pub fn set_response_format(&mut self, fmt: Option<ds_core::ResponseFormat>) {
        self.response_format = fmt;
    }

    /// 요청에 JSON 제약이 설정되어 있으면 어휘 인덱스를 지연 구축하고 [`ds_core::JsonLogitMasker`]를 생성한다.
    /// 미지정 요청은 필드 확인 1회 후 `None`(종료 토큰 조회·어휘 인덱스 생성 없음). 다중 슬롯 스케줄러도 같은 함수를 쓴다.
    pub fn json_masker_for(
        &mut self,
        messages: &[ChatMessage],
        effort: ReasoningEffort,
    ) -> Result<Option<ds_core::JsonLogitMasker>> {
        let fmt = if let Some(ref f) = self.response_format {
            Some(f.clone())
        } else if let Some(raw) = messages.first().and_then(|m| m.response_format.as_ref()) {
            ds_core::parse_response_format(Some(raw)).map_err(EngineError::InvalidConfig)?
        } else {
            None
        };
        let Some(fmt) = fmt else {
            return Ok(None);
        };
        let Some(grammar) = fmt.compile_grammar().map_err(EngineError::InvalidConfig)? else {
            return Ok(None);
        };
        let stop_ids = self.decode_stop_token_ids()?;
        let vocab = if let Some(ref idx) = self.vocab_byte_index {
            idx.clone()
        } else {
            let built = std::sync::Arc::new(ds_core::VocabByteIndex::build(&self.tokenizer));
            self.vocab_byte_index = Some(built.clone());
            built
        };
        // Muse는 Off + 도구 없음일 때만 프롬프트가 ` to=user<|message|>`로 끝나므로 즉시 활성화한다.
        let muse_header_prefilled = !effort.is_enabled() && messages.first().is_none_or(|m| m.tools.is_empty());
        let activation = match self.kind {
            ModelKind::Muse if self.template == ChatTemplate::MuseGlimmer && !muse_header_prefilled => {
                ds_core::MaskActivation::PendingMuseFinal
            }
            ModelKind::Qwen4 if effort.is_enabled() => {
                ds_core::MaskActivation::PendingQwen4ThinkEnd
            }
            ModelKind::Hy41 if effort.is_enabled() => {
                ds_core::MaskActivation::PendingHy41ThinkEnd
            }
            _ => ds_core::MaskActivation::Immediate,
        };
        Ok(Some(ds_core::JsonLogitMasker::new(vocab, stop_ids, &grammar, activation)))
    }

    /// Muse 활성 JSON 마스커를 설치/해제하고 LM-head 호스트 로짓 강제 플래그를 함께 맞춘다(단일 진입점).
    fn install_json_masker(&mut self, masker: Option<ds_core::JsonLogitMasker>) {
        if let Some(gpu) = self.muse_gpu.as_deref_mut() {
            gpu.json_host_logits = masker.is_some();
        }
        self.active_json_masker = masker;
    }

    /// 다중 슬롯 스케줄러(Muse, 배타 B=1)용: 슬롯 요청의 JSON 제약을 엔진 디코드 경로에 설치한다.
    /// 반환값은 제약 활성 여부. 해제는 [`Self::clear_slot_json`].
    pub fn begin_slot_json(&mut self, messages: &[ChatMessage], effort: ReasoningEffort) -> Result<bool> {
        let masker = self.json_masker_for(messages, effort)?;
        let on = masker.is_some();
        self.install_json_masker(masker);
        Ok(on)
    }

    /// 다중 슬롯 스케줄러(Muse)용: JSON 제약이 설치되어 있는지(배치 B≥2 진입 방어).
    pub fn slot_json_active(&self) -> bool {
        self.active_json_masker.is_some()
    }

    /// 다중 슬롯 스케줄러(Muse)용: 슬롯 요청 종료 시 JSON 제약을 해제한다.
    pub fn clear_slot_json(&mut self) {
        self.install_json_masker(None);
    }

    /// Muse 헤드 샘플 모드: JSON 제약 중이면 Host, 아니면 샘플러 설정 기준.
    fn muse_sample_mode(&self) -> GpuSampleMode {
        let forced = self.muse_gpu.as_deref().is_some_and(|g| g.json_host_logits);
        head_sample_mode(forced, &self.sampler.config)
    }

    /// 다음 요청의 취소 플래그를 설정한다(프리필/디코드 중 `true`가 되면 즉시 중단).
    pub fn set_cancel_flag(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.cancel_flag = flag;
    }

    /// 현재 요청이 외부에서 취소 요청되었는지 확인한다.
    fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Reasoning 수준을 지정해 엔진을 구성한다(테스트·빌더용).
    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = effort;
        self
    }

    /// 요청당 최대 신규 디코드 토큰 수를 설정한다(0이면 디코드 생략).
    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens;
        self
    }

    /// 현재 기본 최대 신규 토큰 수.
    pub fn max_new_tokens(&self) -> usize {
        self.max_new_tokens
    }

    /// 요청별 스톱 문자열 시퀀스를 설정한다(빈 시퀀스는 무시).
    pub fn with_stop_sequences<I, S>(mut self, sequences: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.stop_sequences = sequences
            .into_iter()
            .map(Into::into)
            .filter(|sequence| !sequence.is_empty())
            .collect();
        self
    }

    /// 스톱 문자열 시퀀스를 런타임에 교체한다.
    pub fn set_stop_sequences<I, S>(&mut self, sequences: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.stop_sequences = sequences
            .into_iter()
            .map(Into::into)
            .filter(|sequence| !sequence.is_empty())
            .collect();
    }

    /// 현재 스톱 문자열 시퀀스.
    pub fn stop_sequences(&self) -> &[String] {
        &self.stop_sequences
    }

    /// 요청별 최대 신규 토큰 수를 덮어쓴다.
    pub fn set_max_new_tokens(&mut self, max_new_tokens: usize) {
        self.max_new_tokens = max_new_tokens;
    }

    /// 프리필 청크 크기를 설정한다(최소 1토큰).
    pub fn with_prefill_chunk_tokens(mut self, chunk_tokens: usize) -> Self {
        self.prefill_chunk_tokens = chunk_tokens.max(1);
        self
    }

    /// 로드된 모델 종류.
    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// 실행 백엔드를 명시적으로 선택한다.
    ///
    /// `CudaSm86`을 요청했지만 CUDA 드라이버/cubin이 없거나 Muse가 아니면
    /// 안전하게 `CpuSim`으로 폴백한다. 실제 확정된 백엔드는 [`Self::backend`]로 확인한다.
    pub fn with_backend(mut self, requested: ExecutionBackend) -> Self {
        let cuda_ready = if requested == ExecutionBackend::CudaSm86 && self.kind == ModelKind::Muse
        {
            if self.muse_gpu.is_none() {
                self.muse_gpu = MuseGpuState::open().ok().map(Box::new);
            }
            self.muse_gpu.is_some()
        } else {
            false
        };
        self.backend = select_backend(self.kind, requested, cuda_ready);
        if self.backend != ExecutionBackend::CudaSm86 {
            self.muse_gpu = None;
        }
        self
    }

    /// 열린 가중치 팩의 요약 메타데이터를 보관한다.
    pub fn with_pack_info(mut self, info: LoadedPackInfo) -> Self {
        self.pack_info = Some(info);
        self
    }

    /// GPU 초기화 또는 가중치 적재 실패 원문(정상이면 `None`).
    pub fn gpu_init_error(&self) -> Option<&str> {
        self.gpu_init_error.as_deref()
    }

    /// 가중치 적재 등 GPU 단계 실패 원문을 기록한다(서버 `/health`의 `gpu_error`용).
    pub fn record_gpu_error(&mut self, err: impl Into<String>) {
        self.gpu_init_error = Some(err.into());
    }

    /// 현재 확정된 실행 백엔드.
    pub fn backend(&self) -> ExecutionBackend {
        self.backend
    }

    /// Qwen4 모델 디렉토리(`model.fitq`)와 선택 DFlash2 드래프터를 GPU에 적재한다.
    pub fn load_qwen4_weights(
        &mut self,
        model_path: &std::path::Path,
        drafter_path: Option<&std::path::Path>,
    ) -> Result<()> {
        if self.kind != ModelKind::Qwen4 {
            return Err(EngineError::InvalidConfig(
                "Qwen4 GPU 적재는 Qwen4 모델 전용입니다".into(),
            ));
        }
        let ctx_req = match &self.runtime {
            ModelRuntime::Qwen4 { plan, .. } => plan.memory.max_context as usize,
            _ => return Err(EngineError::InvalidConfig("Qwen4 런타임 누락".into())),
        };
        let gpu = Qwen4GpuRuntime::open(model_path, drafter_path, ctx_req)
            .map_err(EngineError::Gpu)?;
        let ctx = gpu.ctx();
        if let ModelRuntime::Qwen4 { plan, state } = &mut self.runtime {
            plan.memory.max_context = u32::try_from(ctx).unwrap_or(u32::MAX);
            state.max_context = plan.memory.max_context;
        }
        self.backend = ExecutionBackend::CudaSm86;
        self.gpu_init_error = None;
        self.prefix_cache = PrefixCacheSlot::default();
        self.ram_kv.clear();
        self.qwen4_gpu = Some(Box::new(gpu));
        Ok(())
    }

    /// Hy4.1-flash 모델 디렉토리(`fitq_manifest.json`)를 GPU에 적재한다.
    pub fn load_hy41_weights(
        &mut self,
        model_dir: &std::path::Path,
        spec_decode: bool,
    ) -> Result<()> {
        if self.kind != ModelKind::Hy41 {
            return Err(EngineError::InvalidConfig(
                "Hy41 GPU 적재는 Hy41 모델 전용입니다".into(),
            ));
        }
        let gpu = crate::models::hy41::gpu_runtime::Hy41GpuRuntime::open(model_dir, spec_decode)
            .map_err(EngineError::Gpu)?;
        let ctx = gpu.context_cap();
        if let ModelRuntime::Hy41 { plan, state } = &mut self.runtime {
            plan.memory.max_context = u32::try_from(ctx).unwrap_or(u32::MAX);
            state.max_context = plan.memory.max_context;
        }
        self.backend = ExecutionBackend::CudaSm86;
        self.gpu_init_error = None;
        self.prefix_cache = PrefixCacheSlot::default();
        self.ram_kv.clear();
        self.hy41_gpu = Some(Box::new(gpu));
        Ok(())
    }

    /// Hy41 런타임 컨텍스트 상한(미적재면 `None`).
    pub fn hy41_context_cap(&self) -> Option<usize> {
        self.hy41_gpu.as_deref().map(|gpu| gpu.context_cap())
    }

    /// Hy41 Engram 4층 활성 여부(미적재면 `false`).
    pub fn hy41_engram_enabled(&self) -> bool {
        self.hy41_gpu.as_deref().is_some_and(|gpu| gpu.engram_enabled())
    }

    /// Qwen4 요청 샘플링 페널티 설정(다음 요청부터 적용).
    pub fn set_qwen4_penalties(&mut self, repeat_penalty: f32, presence_penalty: f32) {
        self.qwen4_penalties = Qwen4Penalties { repeat_penalty, presence_penalty };
    }

    /// Qwen4 GPU 런타임 정적 정보(`/health`용, 미적재면 `None`).
    pub fn qwen4_runtime_info(&self) -> Option<Qwen4RuntimeInfo> {
        self.qwen4_gpu.as_deref().map(Qwen4GpuRuntime::info)
    }

    /// C4 다중 슬롯 스케줄러용 Qwen4 GPU 런타임 접근(미적재면 `None`).
    pub fn qwen4_gpu_mut(&mut self) -> Option<&mut Qwen4GpuRuntime> {
        self.qwen4_gpu.as_deref_mut()
    }

    /// 엔진 토크나이저(프롬프트 인코딩·토큰 바이트 복원 공용).
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// 채팅 템플릿 종료 토큰 ID(디코드 출력 필터용).
    pub fn decode_stop_token_ids(&self) -> Result<Vec<u32>> {
        Ok(self.template.stop_token_ids(&self.tokenizer)?)
    }

    /// Muse FITQ(`.fitq`) 타깃(+선택 DFlash2 드래프터) 가중치를 VRAM에 적재한다.
    pub fn load_muse_fitq_weights(
        &mut self,
        target: FitqFile,
        drafter: Option<FitqFile>,
    ) -> Result<()> {
        if self.kind != ModelKind::Muse {
            return Err(EngineError::InvalidConfig(
                "Muse FITQ 적재는 Muse 모델 전용입니다".into(),
            ));
        }
        if self.backend != ExecutionBackend::CudaSm86 {
            return Err(EngineError::Gpu(
                "CudaSm86 백엔드가 비활성이어서 FITQ 가중치를 적재할 수 없습니다".into(),
            ));
        }
        let (memory, meta) = match &self.runtime {
            ModelRuntime::Muse { plan, .. } => (plan.memory, plan.meta.clone()),
            ModelRuntime::Qwen4 { .. } => {
                return Err(EngineError::InvalidConfig(
                    "Muse FITQ 적재는 Muse 모델 전용입니다".into(),
                ))
            }
            ModelRuntime::Hy41 { .. } => {
                return Err(EngineError::InvalidConfig(
                    "Muse FITQ 적재는 Muse 모델 전용입니다".into(),
                ))
            }
        };
        let gpu = self
            .muse_gpu
            .as_mut()
            .ok_or_else(|| EngineError::Gpu("Muse CUDA 실행기 누락".into()))?;
        gpu.load_fitq_weights(target, drafter, memory, &meta)
            .map_err(EngineError::Gpu)?;
        if let (Some(fit), ModelRuntime::Muse { plan, state }) = (gpu.fit_memory.take(), &mut self.runtime) {
            plan.memory = fit;
            state.kv_resident = fit.near_cells;
        }
        if let (Some(batch), ModelRuntime::Muse { plan, state }) = (&gpu.batch, &mut self.runtime) {
            plan.memory = batch.memory;
            *state = batch.initial_state();
            // 기존 RAM/블록 아카이브는 풀의 절대 시작 주소를 참조한다.
            self.prefix_cache_enabled = false;
        }
        self.prefix_cache = PrefixCacheSlot::default();
        self.ram_kv.clear();
        if let Some(fitq) = self.muse_gpu.as_ref().and_then(|g| g.fitq.as_ref()) {
            self.online_model_type = fitq.model_type.clone();
            self.online_config_sha = fitq.config_sha256.clone();
        }
        Ok(())
    }

    /// Muse FITQ 2.0(`fitq_manifest.json` + sharded safetensors) 타깃(+선택 DFlash2 드래프터) 가중치를 VRAM에 적재한다.
    pub fn load_muse_fitq2_weights(
        &mut self,
        target: std::sync::Arc<ds_core::fitq2_pack::Fitq2Pack>,
        drafter: Option<std::sync::Arc<ds_core::fitq2_pack::Fitq2Pack>>,
        drafter_v1: Option<FitqFile>,
    ) -> Result<()> {
        if self.kind != ModelKind::Muse {
            return Err(EngineError::InvalidConfig(
                "Muse FITQ2 적재는 Muse 모델 전용입니다".into(),
            ));
        }
        if self.backend != ExecutionBackend::CudaSm86 {
            return Err(EngineError::Gpu(
                "CudaSm86 백엔드가 비활성이어서 FITQ2 가중치를 적재할 수 없습니다".into(),
            ));
        }
        let (memory, meta) = match &self.runtime {
            ModelRuntime::Muse { plan, .. } => (plan.memory, plan.meta.clone()),
            ModelRuntime::Qwen4 { .. } => {
                return Err(EngineError::InvalidConfig(
                    "Muse FITQ2 적재는 Muse 모델 전용입니다".into(),
                ))
            }
            ModelRuntime::Hy41 { .. } => {
                return Err(EngineError::InvalidConfig(
                    "Muse FITQ2 적재는 Muse 모델 전용입니다".into(),
                ))
            }
        };
        let gpu = self
            .muse_gpu
            .as_mut()
            .ok_or_else(|| EngineError::Gpu("Muse CUDA 실행기 누락".into()))?;
        gpu.load_fitq2_weights(target, drafter, drafter_v1, memory, &meta)
            .map_err(EngineError::Gpu)?;
        if let (Some(fit), ModelRuntime::Muse { plan, state }) = (gpu.fit_memory.take(), &mut self.runtime) {
            plan.memory = fit;
            state.kv_resident = fit.near_cells;
        }
        if let (Some(batch), ModelRuntime::Muse { plan, state }) = (&gpu.batch, &mut self.runtime) {
            plan.memory = batch.memory;
            *state = batch.initial_state();
            // 기존 RAM/블록 아카이브는 풀의 절대 시작 주소를 참조한다.
            self.prefix_cache_enabled = false;
        }
        // 2장 PP: 엔진 계획을 스테이지 0(층 [0..split)) KV 계획으로 대체하고,
        // 단일 풀 절대 주소를 전제로 하는 Prefix/RAM/블록 KV 캐시는 끈다.
        if let (Some(pp), ModelRuntime::Muse { plan, .. }) = (&gpu.pp_stage1, &mut self.runtime) {
            plan.memory = pp.stage0_memory;
            self.prefix_cache_enabled = false;
        }
        self.prefix_cache = PrefixCacheSlot::default();
        self.ram_kv.clear();
        if let Some(fitq) = self.muse_gpu.as_ref().and_then(|g| g.fitq.as_ref()) {
            self.online_model_type = fitq.model_type.clone();
            self.online_config_sha = fitq.config_sha256.clone();
        }
        Ok(())
    }

    /// 비전 가중치(`vision.safetensors`)를 호스트 힙에 적재하고 실행기를 연다(상주 VRAM 0).
    pub fn load_vision(&mut self, path: &std::path::Path) -> Result<()> {
        if self.kind != ModelKind::Muse || self.backend != ExecutionBackend::CudaSm86 {
            return Err(EngineError::Gpu("비전은 Muse CudaSm86 백엔드 전용".into()));
        }
        let gpu = self
            .muse_gpu
            .as_deref_mut()
            .ok_or_else(|| EngineError::Gpu("Muse CUDA 실행기 누락".into()))?;
        if !path.is_file() {
            return Err(EngineError::Gpu(format!(
                "비전 가중치 파일을 찾을 수 없음: {}",
                path.display()
            )));
        }
        // 스크래치 분할(24GB=2슬롯 Ping-Pong / 저-VRAM=1슬롯 스트리밍)을 먼저 결정한다.
        let plan = match &self.runtime {
            ModelRuntime::Muse { plan, .. } => plan,
            ModelRuntime::Qwen4 { .. } => {
                return Err(EngineError::Gpu("비전은 Muse CudaSm86 백엔드 전용".into()))
            }
            ModelRuntime::Hy41 { .. } => {
                return Err(EngineError::Gpu("비전은 Muse CudaSm86 백엔드 전용".into()))
            }
        };
        let sp = vision_scratch_plan(gpu, plan)?;
        let mut max_tokens = vision_max_tokens_from(std::env::var("DS_VISION_MAX_TOKENS").ok().as_deref());
        if !sp.low_vram() {
            let fit = ds_cuda::vision::vision_max_out_tokens_for(sp.act_bytes, false);
            eprintln!(
                "[vision] 활성화 {} B → 이미지 수용 상한 {fit} 패치, vision_image_tokens {}→{} (지연 로딩 · 텍스트 출력 max_tokens와 무관)",
                sp.act_bytes, max_tokens, max_tokens.min(fit.max(1))
            );
            max_tokens = max_tokens.min(fit.max(1));
        }
        if sp.low_vram() {
            let fit = ds_cuda::vision::vision_max_out_tokens_for(sp.act_bytes, true);
            let cap = fit.min(VISION_LOW_VRAM_MAX_TOKENS).max(1);
            eprintln!(
                "[vision] 저-VRAM 단일 슬롯 스트리밍: 가중치 {} B + 활성화 {} B, vision_image_tokens {}→{} (지연 로딩 · 이미지 패치 상한 {fit}, 텍스트 출력 max_tokens와 무관)",
                sp.w_bytes, sp.act_bytes, max_tokens, max_tokens.min(cap)
            );
            max_tokens = max_tokens.min(cap);
        }
        gpu.vision = Some(VisionState {
            path: path.to_path_buf(),
            slots: sp.slots,
            norm: vision_norm_from(std::env::var("DS_VISION_NORM").ok().as_deref()),
            max_tokens,
            loaded: None,
        });
        Ok(())
    }

    pub fn vision_enabled(&self) -> bool {
        self.muse_gpu.as_ref().is_some_and(|g| g.vision.is_some())
    }

    /// 비전 입력이 실제 사용 가능한지(Muse/Qwen4/Hy41).
    pub fn vision_loaded(&self) -> bool {
        self.vision_enabled()
            || self
                .qwen4_gpu
                .as_deref()
                .is_some_and(|r| r.vision_max_tokens().is_some())
            || self
                .hy41_gpu
                .as_deref()
                .is_some_and(|r| r.vision_loaded())
    }

    /// 이미지 리사이즈 시 쓰는 최대 출력 토큰 수(비전 미로드면 `None`).
    pub fn vision_max_tokens(&self) -> Option<usize> {
        self.muse_gpu
            .as_ref()
            .and_then(|g| g.vision.as_ref())
            .map(|v| v.max_tokens)
            .or_else(|| {
                self.qwen4_gpu
                    .as_deref()
                    .and_then(|r| r.vision_max_tokens())
            })
            .or_else(|| {
                self.hy41_gpu
                    .as_deref()
                    .is_some_and(|r| r.vision_loaded())
                    .then_some(4096)
            })
    }

    /// 요청 이미지들을 기존 프리필 스크래치에서 인코딩한다(각 `[n_out, 6656]` FP32 정규화 임베딩).
    fn encode_request_images(&mut self, images: &[&ChatImage]) -> Result<Vec<Vec<f32>>> {
        let Self {
            muse_gpu, runtime, ..
        } = self;
        let ModelRuntime::Muse { plan, .. } = &*runtime else {
            return Err(EngineError::Gpu("이미지 인코딩은 Muse 전용".into()));
        };
        let gpu = muse_gpu
            .as_deref_mut()
            .ok_or_else(|| EngineError::Gpu("Muse CUDA 실행기 누락".into()))?;
        if gpu.vision.is_none() {
            return Err(EngineError::InvalidConfig(
                "비전 모델이 로드되지 않아 이미지를 처리할 수 없습니다".into(),
            ));
        }
        let sp = vision_scratch_plan(gpu, plan)?;
        let (act, act_bytes, wts, w_bytes) = (sp.act, sp.act_bytes, sp.wts, sp.w_bytes);
        let need_load = gpu
            .vision
            .as_ref()
            .is_some_and(|v| v.loaded.is_none());
        if need_load {
            let (vpath, vslots) = {
                let v = gpu.vision.as_ref().expect("위에서 확인");
                (v.path.clone(), v.slots)
            };
            let t_load = std::time::Instant::now();
            let weights = ds_cuda::vision::VisionWeights::load(&vpath)
                .map_err(|e| EngineError::Gpu(format!("비전 가중치 지연 적재 실패: {e}")))?;
            let exec = gpu
                .session
                .vision_open(vslots)
                .map_err(|e| EngineError::Gpu(format!("비전 실행기 지연 열기 실패: {e}")))?;
            eprintln!(
                "[vision] 첫 이미지 요청으로 지연 적재 완료 ({:.2}s): {}",
                t_load.elapsed().as_secs_f64(),
                vpath.display()
            );
            if let Some(v) = gpu.vision.as_mut() {
                v.loaded = Some(VisionLoaded { weights, exec });
            }
        }
        let vision = gpu.vision.as_ref().expect("위에서 확인");
        let loaded = vision.loaded.as_ref().expect("위에서 지연 적재 완료");
        let mut out = Vec::with_capacity(images.len());
        for img in images {
            let (h, w) = (img.height, img.width);
            if h == 0 || w == 0 || h % 28 != 0 || w % 28 != 0 || img.rgb.len() != h * w * 3 {
                return Err(EngineError::InvalidConfig(format!(
                    "이미지 크기 오류 {w}x{h} (28의 배수 RGB 필요)"
                )));
            }
            let n_patches = (h / 14) * (w / 14);
            let need = if sp.low_vram() {
                ds_cuda::vision::vision_act_scratch_bytes_low(n_patches)
            } else {
                ds_cuda::vision::vision_act_scratch_bytes(n_patches)
            };
            if need > act_bytes {
                return Err(EngineError::InvalidConfig(format!(
                    "이미지가 스크래치 한도를 초과({n_patches} 패치): DS_VISION_MAX_TOKENS를 낮추세요"
                )));
            }
            let key = image_embed_key(&img.raw, img.width, img.height, &img.rgb, ds_cuda::vision::VISION_OUT_DIM);
            self.image_embed_cache.pin(&key);
            if let Some(cached) = self.image_embed_cache.get(&key) {
                eprintln!("[vision] 이미지 캐시 히트 ({}x{}, {:.1} MiB)", img.width, img.height, cached.len() as f64 * 4.0 / 1048576.0);
                out.push(cached);
                self.image_embed_cache.unpin(&key);
                continue;
            }
            eprintln!("[vision] 이미지 캐시 미스 ({}x{}, rgb {} B, raw {} B)", img.width, img.height, img.rgb.len(), img.raw.len());
            let input = ds_cuda::vision::preprocess_rgb_patches(
                &img.rgb,
                h,
                w,
                loaded.weights.pos_table(),
                &vision.norm,
            )
            .map_err(|e| EngineError::InvalidConfig(format!("이미지 전처리 실패: {e}")))?;
            let o = gpu
                .session
                .vision_encode(&loaded.exec, &loaded.weights, &input, act, act_bytes, wts, w_bytes)
                .map_err(|e| EngineError::Gpu(format!("비전 인코딩 실패: {e}")))?;
            if o.projected_norm.len() != input.n_out * ds_cuda::vision::VISION_OUT_DIM {
                return Err(EngineError::Gpu("비전 출력 크기 불일치".into()));
            }
            self.image_embed_cache.put(key, o.projected_norm.clone());
            self.image_embed_cache.unpin(&key);
            out.push(o.projected_norm);
        }
        Ok(out)
    }

    /// 첫 요청의 커널 지연 로딩·워밍업 비용을 서버 기동 시점에 흡수한다.
    /// 실제 디코드 경로와 같은 드래프터 초안 및 M=17 검증 커널을 한 번 실행하고
    /// 세션 상태만 초기화한다(출력·캐시에는 반영하지 않음).
    pub fn warmup_gpu_decode(&mut self) -> Result<()> {
        if self.kind != ModelKind::Muse || self.backend != ExecutionBackend::CudaSm86 {
            return Ok(());
        }
        let engine_ptr: *mut Self = self;
        let _warmup_cleanup_guard = ScopeDropGuard::new(move || {
            // SAFETY: 가드는 이 함수 스코프 안에서만 살며, 종료 시점에만 self를 복원한다.
            unsafe { (&mut *engine_ptr).finish_request_cleanup() };
        });
        {
            let Self {
                muse_gpu,
                runtime,
                verifier,
                ..
            } = self;
            let Some(gpu) = muse_gpu.as_deref_mut() else {
                return Ok(());
            };
            if !gpu.weights_loaded() {
                return Ok(());
            }
            // 2장 PP는 Spec 검증(M=17) 경로를 쓰지 않으므로 Spec 워밍업을 건너뛴다.
            if gpu.pp_stage1.is_some() {
                return Ok(());
            }
            let ModelRuntime::Muse { plan, state: _ } = runtime else {
                return Ok(());
            };
            let root = 0u32;
            let fallback_drafts = [0u32; 15];
            // 드래프터 순전파 → M=17 타깃 검증/LM-head/커밋 경로를 한 번 실행.
            let sampling = gpu_topkp_sampling_supported(&verifier.config).then(|| {
                DflashDraftSampling {
                    seed: verifier.config.seed,
                    step: 0,
                    top_k: verifier.config.top_k,
                    temperature: verifier.config.temperature,
                    top_p: verifier.config.top_p,
                    min_p: verifier.config.min_p,
                }
            });
            let proposal =
                gpu_dflash_proposals(gpu, root, 0, fallback_drafts.len(), sampling);
            let (drafts, draft_q_valid) = match proposal {
                Some(p) if p.tokens.len() == fallback_drafts.len() => (p.tokens, p.q_valid),
                _ => (fallback_drafts.to_vec(), false),
            };
            let _ = run_muse_gpu_spec_window(
                gpu,
                plan,
                0,
                root,
                &drafts,
                verifier,
                draft_q_valid,
            )?;
        }
        Ok(())
    }

    /// cuBLAS(`libcublas`) 프리필 가속 라이브러리 사용 가능 여부.
    pub fn cublas_available(&self) -> bool {
        self.muse_gpu
            .as_ref()
            .is_some_and(|state| state.session.cublas_available())
            || self
                .qwen4_gpu
                .as_deref()
                .is_some_and(|rt| rt.cublas_available())
            || self
                .hy41_gpu
                .as_deref()
                .is_some_and(|rt| rt.cublas_available())
    }

    /// 드래프터 준비 여부(`/health` `draft_svd`).
    /// Muse는 SVD LM-Head 적재 여부, Qwen4는 DFlash2 드래프터 활성 여부를 나타낸다.
    pub fn draft_svd_loaded(&self) -> bool {
        self.muse_gpu
            .as_ref()
            .is_some_and(|state| state.draft_svd_loaded())
            || self
                .qwen4_gpu
                .as_deref()
                .is_some_and(|runtime| runtime.info().spec_decode)
            || self
                .hy41_gpu
                .as_deref()
                .is_some_and(|runtime| runtime.spec_decode_enabled())
    }

    /// 투기적 디코드(DFlash2 드래프터) 실제 활성 여부(Muse·Qwen4 공통).
    pub fn spec_decode_active(&self) -> bool {
        (spec_decode_enabled()
            && self
                .muse_gpu
                .as_ref()
                .is_some_and(|state| state.dflash.is_some()))
            || self
                .qwen4_gpu
                .as_deref()
                .is_some_and(|runtime| runtime.spec_decode())
            || self
                .hy41_gpu
                .as_deref()
                .is_some_and(|runtime| runtime.spec_decode_enabled())
    }

    /// GPU Prefix 캐시 활성 여부(Muse·Qwen4 공통).
    pub fn prefix_cache_active(&self) -> bool {
        match self.kind {
            ModelKind::Qwen4 => self
                .qwen4_gpu
                .as_deref()
                .is_some_and(|runtime| runtime.info().prefix_cache),
            ModelKind::Muse => self.prefix_cache_enabled,
            ModelKind::Hy41 => self
                .hy41_gpu
                .as_deref()
                .is_some_and(|gpu| gpu.prefix_reuse_enabled()),
        }
    }

    /// KV 캐시 정밀도 라벨(`/health`용: Qwen4 `"int8"`/`"fp16"`, Muse `"int8"`, Hy41 `"int8"`).
    pub fn kv_dtype_label(&self) -> &'static str {
        match self.kind {
            ModelKind::Qwen4 => self
                .qwen4_gpu
                .as_deref()
                .map(|runtime| runtime.info().kv_dtype)
                .unwrap_or("int8"),
            ModelKind::Muse => "int8",
            ModelKind::Hy41 => "int8",
        }
    }

    /// VRAM 가중치가 실제로 적재되었는지 여부.
    pub fn weights_loaded(&self) -> bool {
        self.muse_gpu
            .as_ref()
            .is_some_and(|state| state.weights_loaded())
            || self.qwen4_gpu.is_some()
            || self.hy41_gpu.is_some()
    }

    /// 적재 중 재산정한 Muse 메모리 계획의 Near 셀 수.
    pub fn muse_near_cells(&self) -> Option<u32> {
        matches!(self.runtime, ModelRuntime::Muse { .. }).then(|| self.runtime.near_cells())
    }

    /// 요청 하나가 쓸 수 있는 적재 후 컨텍스트. 미적재 시 서버 기본값을 유지한다.
    pub fn serving_context_cap(&self) -> Option<usize> {
        self.hy41_context_cap()
            .or_else(|| self.qwen4_runtime_info().map(|info| info.ctx))
            .or_else(|| self.muse_slot_layout().map(|layout| layout.slot_ctx))
            .or_else(|| self.weights_loaded().then(|| self.runtime.max_context() as usize))
            .filter(|&cap| cap > 0)
    }

    /// 실제 업로드된 Muse/Qwen4/Hy41 가중치 VRAM 바이트 수(미적재 시 0).
    pub fn vram_weights_bytes(&self) -> u64 {
        self.muse_gpu
            .as_ref()
            .map_or(0, |state| state.vram_weights_bytes())
            .max(
                self.qwen4_gpu
                    .as_deref()
                    .map_or(0, |rt| rt.weights_bytes()),
            )
            .max(
                self.hy41_gpu
                    .as_deref()
                    .map_or(0, |rt| rt.vram_weights_bytes()),
            )
    }

    /// Hy41 GPU 런타임의 현재 VRAM 사용량 `(used, total)` 바이트(미적재 시 `(0, 0)`).
    pub fn vram_usage(&self) -> (u64, u64) {
        self.hy41_gpu
            .as_deref()
            .map_or((0, 0), |rt| rt.vram_usage())
    }

    /// 선할당된 아레나 영역 배치(미할당 시 `None`).
    pub fn arena_regions(&self) -> Option<ArenaRegions> {
        self.muse_gpu
            .as_ref()
            .and_then(|state| state.executor.arena().regions())
    }

    /// 2장 Pipeline Parallel 상태(`/health` `pp`). 단일 GPU면 `None`.
    pub fn pp_info(&self) -> Option<PpHealthInfo> {
        self.qwen4_gpu.as_ref().and_then(|rt| rt.pp_info()).or_else(|| self.muse_pp_info())
    }

    pub fn muse_pp_info(&self) -> Option<MusePpInfo> {
        self.muse_gpu.as_ref()?.pp_stage1.as_ref().map(|pp| pp.info())
    }

    /// 누적 CUDA Graph 통계 `(hits, captures)`.
    pub fn cuda_graph_counters(&self) -> (u64, u64) {
        self.muse_gpu
            .as_ref()
            .map_or((0, 0), |state| {
                let status = state.graph.status();
                (status.replay_count, status.capture_count)
            })
    }

    /// 로드된 가중치 팩 요약 메타데이터(팩을 열지 않았으면 `None`).
    pub fn pack_info(&self) -> Option<&LoadedPackInfo> {
        self.pack_info.as_ref()
    }

    /// 로드된 가중치 핸들(정적 enum).
    pub fn weights(&self) -> &LoadedModel {
        &self.weights
    }

    /// 현재 샘플러 상태.
    pub fn sampler(&self) -> &CoreSampler {
        &self.sampler
    }

    /// 현재 투기적 검증기 상태.
    pub fn verifier(&self) -> &SpeculativeVerifier {
        &self.verifier
    }

    /// 현재 레고 KV 캐시.
    pub fn lego_cache(&self) -> &LegoKvCache {
        &self.lego
    }

    /// 로짓을 현재 샘플러 설정으로 샘플링한다.
    ///
    /// NaN/Inf 로짓이면 경고를 남기고 생성을 중단하는 대신 안전 토큰 `0`을
    /// 반환한다(디코드 루프는 [`reject_non_finite_logits`]로 즉시 중단한다).
    pub fn sample_logits(&mut self, logits: &mut [f32]) -> u32 {
        if reject_non_finite_logits("sample_logits", logits) {
            return 0;
        }
        self.sampler.sample(logits)
    }

    /// 완료 요청을 실행하고 최종 통계를 반환한다(출력 스트림은 버림).
    pub fn run_completion(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        allow_approx_lego: bool,
    ) -> Result<CompletionStats> {
        self.run_completion_with_callback(messages, sampler_cfg, allow_approx_lego, |_| true)
    }

    /// 스트리밍 콜백을 받아 완료 요청을 실행한다.
    ///
    /// 확정 텍스트 조각이 나올 때마다 `on_text`를 호출한다. 콜백이 `false`를
    /// 반환하면(클라이언트 단절/취소) 디코드 루프를 즉시 중단하고 요청 정리
    /// 가드(`ScopeDropGuard`)를 통해 GPU 스트림 동기화·KV/DFlash 상태를 초기화한다.
    pub fn run_completion_with_callback<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        allow_approx_lego: bool,
        mut on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str) -> bool,
    {
        if self.kind == ModelKind::Qwen4 && self.qwen4_gpu.is_some() {
            return self.run_qwen4_gpu_completion(
                messages,
                sampler_cfg,
                allow_approx_lego,
                on_text,
            );
        }
        if self.kind == ModelKind::Hy41 && self.hy41_gpu.is_some() {
            return self.run_hy41_gpu_completion(
                messages,
                sampler_cfg,
                allow_approx_lego,
                on_text,
            );
        }
        // Glimmer 형식 가드: `to=self`/`to=commentary` 메시지 직후 `<|eot|>`는 학습 형식에 없는 턴 종료다.
        // 샘플링 꼬리(T>0)에서 뽑히면 "확인하겠습니다"만 말하고 도구 호출 없이 끝나므로, 그 `<|eot|>`를
        // `<|eom|>`으로 대체해 같은 요청 안에서 이어 생성한다(KV는 Prefix 캐시 LCP로 재사용).
        let guard_on = self.template == ChatTemplate::MuseGlimmer && eom_guard_enabled();
        let budget = self.max_new_tokens;
        let mut resume: Vec<u32> = Vec::new();
        let mut total: Option<CompletionStats> = None;
        let mut resumes = 0usize;
        let mut cfg = sampler_cfg;
        loop {
            let used = total.as_ref().map_or(0, |t| t.decode_toks);
            self.max_new_tokens = budget.saturating_sub(used);
            let can_resume = guard_on && resumes < MAX_FORCED_EOM_RESUMES && self.max_new_tokens > 0;
            let pass = self.run_completion_pass(
                messages,
                cfg,
                allow_approx_lego,
                &mut on_text,
                &resume,
                can_resume,
            );
            self.max_new_tokens = budget;
            let (stats, forced) = pass?;
            let merged = match total.take() {
                Some(prev) => merge_completion_stats(prev, stats),
                None => stats,
            };
            total = Some(merged);
            let Some(forced) = forced else { break };
            resumes += 1;
            resume.extend_from_slice(&forced.ids);
            let mut keep_going = true;
            if forced.append_eom {
                if let Some(eom) = self.tokenizer.token_id("<|eom|>") {
                    resume.push(eom);
                }
                // 서버 파서가 정상 `<|eom|>`과 같은 상태 전이를 하도록 같은 원문을 흘려 보낸다.
                keep_going = on_text("<|eom|>");
                if let Some(t) = total.as_mut() {
                    t.output.push_str("<|eom|>");
                }
            }
            if !keep_going {
                break;
            }
            // 다음 패스의 난수열이 직전과 겹치지 않도록 시드를 바꾼다.
            cfg.seed = sampler_cfg
                .seed
                .wrapping_add((resumes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        }
        total.ok_or_else(|| EngineError::InvalidConfig("완료 결과 없음".into()))
    }

    /// 완료 요청 1회분(프리필 + 디코드 루프). `resume`은 앞 패스가 생성한 토큰(+강제 `<|eom|>`)으로,
    /// 프롬프트 뒤에 이어 붙여 같은 턴을 이어 간다. `can_resume`이면 형식 위반 `<|eot|>`에서 멈추고
    /// 이어 쓸 토큰을 돌려준다.
    fn run_completion_pass<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        allow_approx_lego: bool,
        mut on_text: F,
        resume: &[u32],
        can_resume: bool,
    ) -> Result<(CompletionStats, Option<ForcedResume>)>
    where
        F: FnMut(&str) -> bool,
    {
        self.debug_logits_logged = false;
        let graph_before = self.cuda_graph_counters();
        // 1) 채팅 템플릿 포맷 → 토큰화.
        let mut prompt = self
            .template
            .format_with_reasoning(messages, self.reasoning_effort)?;
        if self.template == ChatTemplate::MuseGlimmer
            && self.reasoning_effort == ReasoningEffort::None
            && messages.first().is_none_or(|m| m.tools.is_empty())
        {
            // Off일 때만 답변 채널(`to=user`)을 프리필해 사고 메시지 없이 바로 답변한다.
            // On이면 `<|start|>assistant` 뒤에서 모델이 `to=self` → `to=user`를 생성한다.
            prompt.push_str(" to=user<|message|>");
        }
        let mut prompt_tokens = self.tokenizer.encode(&prompt)?;
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidConfig("빈 프롬프트".into()));
        }
        // 이미지: 인코딩 → `<|patch|>` 확장 → 임베딩 구간 등록. 이미지가 있는 요청은
        // 서로 다른 이미지 간 KV 오염을 막기 위해 모든 Prefix/Block/Lego 캐시를 우회한다.
        let images: Vec<&ChatImage> = messages.iter().flat_map(|m| m.images.iter()).collect();
        let has_images = !images.is_empty();
        let img_keys: Vec<[u8; 32]> = images.iter().map(|img| image_embed_key(&img.raw, img.width, img.height, &img.rgb, ds_cuda::vision::VISION_OUT_DIM)).collect();
        if let Some(gpu) = self.muse_gpu.as_deref_mut() {
            gpu.image_spans.clear();
        }
        if has_images {
            let t0 = Instant::now();
            let embeds = self.encode_request_images(&images)?;
            let n_outs: Vec<usize> = embeds
                .iter()
                .map(|e| e.len() / ds_cuda::vision::VISION_OUT_DIM)
                .collect();
            let (expanded, spans) = expand_image_tokens(&prompt_tokens, &n_outs)?;
            prompt_tokens = expanded;
            if let Some(gpu) = self.muse_gpu.as_deref_mut() {
                gpu.image_spans = spans
                    .iter()
                    .zip(embeds)
                    .map(|(&(start_pos, _), embeds)| ImageEmbedSpan { start_pos, embeds })
                    .collect();
            }
            eprintln!(
                "[vision] 이미지 {}장 인코딩 {:.0} ms, 확장 프롬프트 {} 토큰",
                images.len(),
                t0.elapsed().as_secs_f64() * 1e3,
                prompt_tokens.len()
            );
        }
        let sel = select_prompt_tokens(
            &prompt_tokens,
            SelectivePrefillConfig {
                enabled: !has_images && SelectivePrefillConfig::from_env().enabled,
                ..SelectivePrefillConfig::from_env()
            },
        );
        if sel.applied {
            eprintln!(
                "[selective-prefill] {} -> {} tokens",
                sel.original_tokens, sel.selected_tokens
            );
            prompt_tokens = sel.tokens;
        }
        prompt_tokens.extend_from_slice(resume);
        if prompt_tokens.len() > self.max_context() {
            return Err(EngineError::InvalidConfig(format!(
                "프롬프트 토큰 {} > max_context {}",
                prompt_tokens.len(),
                self.max_context()
            )));
        }

        // 정상 반환·오류(`?`)·취소/panic(drop) 어느 경로로 끝나든
        // 스트림 동기화 완료 후 KV/DFlash 상태와 1-슬롯 Prefix 캐시를 정리한다.
        // 정상 완료 + Prefix 캐시 활성일 때만 마지막에 가드를 disarm한다.
        let engine_ptr: *mut Self = self;
        let mut request_cleanup_guard = ScopeDropGuard::new(move || {
            // SAFETY: 가드는 이 함수보다 오래 살지 않으며 `self`의 가변 대여가
            // 유효한 동안 스코프 종료 시점에만 `&mut InferenceEngine`을 복원한다.
            unsafe { (&mut *engine_ptr).finish_request_cleanup() };
        });
        self.sampler = CoreSampler::new(sampler_cfg);
        self.verifier = SpeculativeVerifier::new(sampler_cfg);
        self.model_sampler = ContractSampler {
            temperature_milli: temperature_milli(&sampler_cfg),
        };
        // JSON 제약은 프리필 헤드부터 Host 로짓이 필요하고, greedy 전용 완전 일치 복원(argmax만 보존)도 꺼야 하므로
        // Prefix/RAM KV 조회·프리필 전에 설치한다(미지정이면 `None` 설치 = 기존 경로 그대로).
        let json_masker = self.json_masker_for(messages, self.reasoning_effort)?;
        self.install_json_masker(json_masker);

        // 2) 레고 KV 매칭: Exact/Approx 복원·재계산 계획 수립.
        let plan = if has_images && self.lego_image_keys != img_keys {
            LegoPlan {
                mode: CacheRestoreMode::Exact,
                restored_chunks: Vec::new(),
                recompute_ranges: vec![0..prompt_tokens.len()],
            }
        } else {
            self.lego.match_prompt(&prompt_tokens, allow_approx_lego)
        };
        let mut cached_toks = plan.restored_tokens();

        // 3) 프리필: 복원 세그먼트와 재계산 세그먼트를 위치 순으로 실행.
        let prefill_started = Instant::now();
        let mut prefill_toks = 0usize;
        let mut segments: Vec<(usize, usize, SegmentKind)> = Vec::new();
        for chunk in &plan.restored_chunks {
            if chunk.restore_range.start < chunk.restore_range.end {
                segments.push((
                    chunk.restore_range.start,
                    chunk.restore_range.end,
                    SegmentKind::Restore,
                ));
            }
        }
        for range in &plan.recompute_ranges {
            if range.start < range.end {
                segments.push((range.start, range.end, SegmentKind::Compute));
            }
        }
        segments.sort_by_key(|&(start, _, _)| start);

        // VRAM은 직전 대화의 연속 요청에, RAM은 프리필 경계의 복원에 사용한다.
        // 완전 일치하는 greedy 슬롯은 마지막 토큰까지 복원할 수 있다.
        let mut restored_token = None;
        let vram_lcp = if self.prefix_cache_enabled {
            self.prefix_reuse_len(&prompt_tokens, &img_keys)
        } else {
            0
        };
        let ram_match = if self.prefix_cache_enabled
            && self.prefix_cache.image_keys == img_keys
            && self.ram_kv.enabled()
        {
            self.ram_kv_best_match(&prompt_tokens)
        } else {
            None
        };
        let ram_lcp = ram_match.map_or(0, |(_, lcp)| lcp);
        let mut block_assembly: Option<(usize, BlockAssemblyPlan)> = None;
        if self.prefix_cache_enabled
            && self.prefix_cache.image_keys == img_keys
            && self.block_kv.enabled()
        {
            let usable_end = prompt_tokens.len().saturating_sub(2048);
            if usable_end >= self.block_kv.block_tokens() {
                let plan = self.block_kv.plan_assembly(&prompt_tokens[..usable_end]);
                if plan.copy_tokens > vram_lcp.max(ram_lcp) && plan.copy_tokens > 0 {
                    block_assembly = Some((usable_end, plan));
                }
            }
        }
        let store_mode_for_session = if let Some((usable_end, plan)) = block_assembly.take() {
            self.invalidate_prefix_cache();
            self.reset_model_session()?;
            self.clear_swa_ring_for_block_assembly()?;
            if let Some(gpu) = self.muse_gpu.as_deref_mut() {
                gpu.drafter.reset();
                gpu.drafter.record_committed(&prompt_tokens[..usable_end]);
            }
            cached_toks = plan.copy_tokens;
            block_assembly = Some((usable_end, plan));
            CacheRestoreMode::Exact
        } else if vram_lcp > 0 && vram_lcp >= ram_lcp {
            self.rewind_model_session_to(vram_lcp, &prompt_tokens[..vram_lcp])?;
            cached_toks = vram_lcp;
            segments.clear();
            segments.push((vram_lcp, prompt_tokens.len(), SegmentKind::Compute));
            CacheRestoreMode::Exact
        } else if let Some((slot_idx, lcp)) = ram_match.filter(|&(_, lcp)| lcp > vram_lcp) {
            if let Some(slot) = self.ram_kv.take(slot_idx) {
                self.invalidate_prefix_cache();
                self.restore_ram_kv_slot_to_vram(&slot, lcp, &prompt_tokens[..lcp])?;
                if lcp == prompt_tokens.len() {
                    restored_token = slot.greedy_token;
                    self.ram_kv.insert(slot);
                }
                cached_toks = lcp;
                segments.clear();
                segments.push((lcp, prompt_tokens.len(), SegmentKind::Compute));
                CacheRestoreMode::Exact
            } else {
                self.invalidate_prefix_cache();
                self.reset_model_session()?;
                if allow_approx_lego && plan.mode == CacheRestoreMode::Approx {
                    CacheRestoreMode::Approx
                } else {
                    CacheRestoreMode::Exact
                }
            }
        } else {
            self.invalidate_prefix_cache();
            self.reset_model_session()?;
            if allow_approx_lego && plan.mode == CacheRestoreMode::Approx {
                CacheRestoreMode::Approx
            } else {
                CacheRestoreMode::Exact
            }
        };
        if let Some(gpu) = self.muse_gpu.as_deref_mut() {
            gpu.precomputed_token = restored_token;
        }

        if let Some((usable_end, block_plan)) = block_assembly {
            let total_len = prompt_tokens.len();
            let mut merged = block_plan.segments;
            let last_merges = matches!(
                merged.last(),
                Some(BlockSegment::Compute { end, .. }) if *end == usable_end
            );
            if last_merges {
                if let Some(BlockSegment::Compute { end, .. }) = merged.last_mut() {
                    *end = total_len;
                }
            } else {
                merged.push(BlockSegment::Compute {
                    start: usable_end,
                    end: total_len,
                });
            }
            for seg in merged {
                match seg {
                    BlockSegment::Copy {
                        dst_start,
                        len: _,
                        token_hash,
                    } => {
                        self.copy_block_segment_to_vram(token_hash, dst_start)?;
                    }
                    BlockSegment::Compute { start, end } => {
                        self.run_block_compute_segment(
                            &prompt_tokens,
                            start,
                            end,
                            usable_end as u32,
                            &mut prefill_toks,
                        )?;
                    }
                }
            }
        } else {
            for (start, end, kind) in segments {
                if self.is_cancelled() {
                    return Err(EngineError::Cancelled);
                }
                // 복원 못 한 나머지는 콜드와 같은 청크·is_final·DFlash 캡처 경로로 계산한다
                // (레고 복원 스텁은 0을 반환 → 한 덩어리 프리필이면 T=0 수치가 갈라진다).
                let compute_from = match kind {
                    SegmentKind::Restore => {
                        let restored = self.restore_cache_tokens(&prompt_tokens[start..end], plan.mode)?;
                        let from = start + restored.min(end - start);
                        cached_toks = cached_toks.saturating_sub(end - from);
                        from
                    }
                    SegmentKind::Compute => start,
                };
                let prompt_total = prompt_tokens.len();
                let slice = &prompt_tokens[compute_from..end];
                for (offset, chunk) in slice.chunks(self.prefill_chunk_tokens).enumerate() {
                    if self.is_cancelled() {
                        return Err(EngineError::Cancelled);
                    }
                    let chunk_start = compute_from + offset * self.prefill_chunk_tokens;
                    let is_final = chunk_start + chunk.len() == prompt_total;
                    let dflash_from = prompt_total.saturating_sub(2048) as u32;
                    self.forward_prefill_with_meta(
                        chunk,
                        u32::try_from(chunk_start).map_err(|_| {
                            EngineError::InvalidConfig("프리필 위치 오버플로".into())
                        })?,
                        is_final,
                        dflash_from,
                    )?;
                    prefill_toks += chunk.len();
                }
            }
        }
        // SWA·DFlash 링은 첫 디코드에서 덮어쓰므로 프리필 경계에서 보존한다.
        // Global KV의 커밋된 앞부분은 디코드가 끝날 때까지 읽기 전용이다.
        let archive = if self.prefix_cache_enabled
            && self.prefix_cache.image_keys == img_keys
            && restored_token.is_none()
        {
            self.prepare_ram_archive(&prompt_tokens)
        } else {
            None
        };
        let prefill_secs = prefill_started.elapsed().as_secs_f64();

        // 4) 디코드 루프: 스텝 창 확정 → 순차 스톱/UTF-8 필터 → 스트리밍 방출.
        let stop_ids = self.template.stop_token_ids(&self.tokenizer)?;
        let mut output_filter = DecodeOutputFilter::new(
            stop_ids,
            self.stop_sequences.clone(),
            max_repeat_token_limit(),
        );
        let mut output = String::new();
        let mut decode_toks = 0usize;
        let decode_started = Instant::now();
        let mut cancelled = false;
        let mut abnormal = false;
        let mut stopped = false;
        let mut committed_tokens = prompt_tokens.clone();
        let eot_id = self.tokenizer.token_id("<|eot|>");
        let eom_id = self.tokenizer.token_id("<|eom|>");
        let mut gen_ids: Vec<u32> = Vec::new();
        let mut forced: Option<ForcedResume> = None;
        let debug_raw_tokens = std::env::var("DS_DEBUG_RAW_TOKENS").ok().as_deref() == Some("1");
        let mut raw_ids: Vec<u32> = Vec::new();
        let mut decode_rounds = 0usize;
        let mut spec_rounds = 0usize;
        let mut engine_decode_secs = 0.0f64;

        let mut decode = || -> Result<()> {
            while decode_toks < self.max_new_tokens {
                if self.is_cancelled() {
                    cancelled = true;
                    break;
                }
                if self.remaining_context() == 0 {
                    break;
                }
                let round_started = Instant::now();
                let window = self.step_decode_window()?;
                engine_decode_secs += round_started.elapsed().as_secs_f64();
                decode_rounds += 1;
                if window.proposed_draft_tokens > 0 {
                    spec_rounds += 1;
                }
                if window.tokens.is_empty() {
                    // 비유한 로짓/CircuitBreaker 등 비정상 중단으로 간주한다.
                    abnormal = true;
                    break;
                }
                committed_tokens.extend_from_slice(&window.tokens);
                if debug_raw_tokens {
                    raw_ids.extend_from_slice(&window.tokens);
                }

                let mut stop_all = false;
                for token in window.tokens {
                    if can_resume
                        && Some(token) == eot_id
                        && ds_core::eot_is_invalid_turn_end(&output, !resume.is_empty())
                    {
                        // 형식 위반 `<|eot|>`: 확정하지 않고 멈춘다. 이미 `<|eom|>`으로 닫힌 직후면 다시 붙이지 않는다.
                        let last = gen_ids.last().copied().or_else(|| resume.last().copied());
                        forced = Some(ForcedResume {
                            append_eom: last != eom_id,
                            ids: std::mem::take(&mut gen_ids),
                        });
                        stop_all = true;
                        break;
                    }
                    let token_bytes = if output_filter.is_stop_token(token) {
                        None
                    } else {
                        // Muse Glimmer는 `<|eom|>`/`<|start|>`/`<|message|>` 구조 토큰을
                        // 출력에 보존해야 서버가 사고/답변 채널을 분리할 수 있다.
                        self.tokenizer.token_bytes(
                            token,
                            self.template != ChatTemplate::MuseGlimmer,
                        )?
                    };
                    match output_filter.push_token(token, token_bytes.as_deref()) {
                        TokenFlow::Continue(piece) => {
                            decode_toks += 1;
                            gen_ids.push(token);
                            if !piece.is_empty() {
                                output.push_str(&piece);
                                if !on_text(&piece) {
                                    cancelled = true;
                                    break;
                                }
                            }
                        }
                        TokenFlow::Stop { emitted, reason } => {
                            if !emitted.is_empty() {
                                output.push_str(&emitted);
                                if !on_text(&emitted) {
                                    cancelled = true;
                                }
                            }
                            // 스톱 토큰은 확정 토큰 수에 포함하지 않고, 스톱 시퀀스나
                            // 서킷 브레이커로 소비된 토큰은 1개로 집계한다.
                            if reason != StopReason::StopToken {
                                decode_toks += 1;
                            }
                            if reason == StopReason::CircuitBreaker {
                                abnormal = true;
                            }
                            stopped = true;
                            stop_all = true;
                            break;
                        }
                    }
                    if decode_toks >= self.max_new_tokens {
                        break;
                    }
                }
                if cancelled || stop_all {
                    break;
                }
            }
            Ok(())
        };
        // 오류·취소 시에도 scope가 복사를 먼저 종료해 다음 요청의 KV 덮어쓰기를 막는다.
        let archived_slot = if let Some(mut job) = archive {
            let slot = std::thread::scope(|scope| -> Result<_> {
                let worker = std::thread::Builder::new().spawn_scoped(scope, || job.download());
                decode()?;
                Ok(match worker {
                    Ok(handle) => match handle.join() {
                        Ok(Ok(slot)) => Some(slot),
                        Ok(Err(err)) => {
                            eprintln!("[ram-kv-archive] Global 복사 실패: {err}");
                            None
                        }
                        Err(_) => {
                            eprintln!("[ram-kv-archive] 복사 스레드 비정상 종료");
                            None
                        }
                    },
                    Err(err) => {
                        eprintln!("[ram-kv-archive] 복사 스레드 시작 실패: {err}");
                        None
                    }
                })
            })?;
            if let Some(gpu) = self.muse_gpu.as_deref_mut() {
                gpu.archive_host = Some(job.pinned);
            }
            slot
        } else {
            decode()?;
            None
        };
        if !cancelled {
            let tail = output_filter.finish();
            if !tail.is_empty() {
                output.push_str(&tail);
                if !on_text(&tail) {
                    abnormal = true;
                }
            }
        }
        let decode_secs = decode_started.elapsed().as_secs_f64();
        if debug_raw_tokens {
            // 진단: 확정 토큰 ID 전량과 원시(구조 토큰 포함) 출력 원문을 한 줄 JSON으로 남긴다.
            eprintln!(
                "[raw-out] ids={raw_ids:?} stopped={stopped} forced_eom={} text={output:?}",
                forced.is_some()
            );
        }

        // 5) 프롬프트를 레고 KV 캐시에 저장한다.
        // Approx 복원 세션 결과는 Exact 풀을 오염시키지 않도록 Approx 풀에만 저장한다.
        self.lego
            .store_prompt(&prompt_tokens, store_mode_for_session);
        self.lego_image_keys = img_keys.clone();

        // 6) 정상 완료 + Prefix 캐시 활성일 때만 1-슬롯과 KV/DFlash2 상태를 보존하고
        // 정리 가드를 해제한다. 취소/오류/NaN/CircuitBreaker는 가드가 무조건 정리한다.
        if !cancelled && !abnormal && self.prefix_cache_enabled {
            self.commit_prefix_cache_after_success(
                &committed_tokens,
                prompt_tokens.len(),
                img_keys.clone(),
            )?;
            if let Some(slot) = archived_slot {
                self.ram_kv.insert(slot);
            }
            request_cleanup_guard.disarm();
        }

        let prefill_tps = if prefill_toks > 0 {
            prefill_toks as f64 / prefill_secs.max(1e-9)
        } else {
            0.0
        };
        let decode_tps = if decode_toks > 0 {
            decode_toks as f64 / decode_secs.max(1e-9)
        } else {
            0.0
        };
        let graph_after = self.cuda_graph_counters();
        let per_round_ms = |secs: f64| {
            if decode_rounds > 0 {
                secs * 1000.0 / decode_rounds as f64
            } else {
                0.0
            }
        };

        let stats = CompletionStats {
            prefill_toks,
            decode_toks,
            reached_length: !stopped && !cancelled && (decode_toks >= self.max_new_tokens || self.remaining_context() == 0),
            cached_toks,
            prefill_tps,
            decode_tps,
            cuda_graph_hits: graph_after.0.saturating_sub(graph_before.0),
            cuda_graph_captures: graph_after.1.saturating_sub(graph_before.1),
            decode_rounds,
            spec_rounds,
            engine_round_ms: per_round_ms(engine_decode_secs),
            http_round_ms: per_round_ms(decode_secs),
            output,
        };
        Ok((stats, forced))
    }

    /// Hy4.1-flash GPU 전용 완료 요청 경로(Muse/Qwen4 파이프라인과 완전 분리).
    fn run_hy41_gpu_completion<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        _allow_approx_lego: bool,
        mut on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str) -> bool,
    {
        let tools = messages.first().map(|m| m.tools.as_slice()).unwrap_or(&[]);
        let prompt = ds_core::render_hy41_chat(
            messages,
            tools,
            &ds_core::Hy41ChatOptions {
                enable_thinking: self.reasoning_effort != ReasoningEffort::None,
                reasoning_effort: Some(self.reasoning_effort),
                add_generation_prompt: true,
                preserve_thinking: None,
            },
        )?;
        let prompt_tokens = self.tokenizer.encode(&prompt)?;
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidConfig("빈 프롬프트".into()));
        }
        let max_ctx = self.max_context();
        if prompt_tokens.len() > max_ctx {
            return Err(EngineError::InvalidConfig(format!(
                "프롬프트 토큰 {} > max_context {}",
                prompt_tokens.len(),
                max_ctx
            )));
        }
        let all_images: Vec<(Vec<u8>, usize, usize)> = messages
            .iter()
            .flat_map(|m| m.images.iter())
            .map(|img| (img.rgb.clone(), img.width, img.height))
            .collect();
        let stop_ids = self.template.stop_token_ids(&self.tokenizer)?;
        let mut json_masker = self.json_masker_for(messages, self.reasoning_effort)?;
        // 정상·오류·취소/panic 어느 경로로 끝나도 스트림 동기화 후
        // Hy41 GPU 상태(KV/토큰 히스토리)를 초기화한다.
        let engine_ptr: *mut Self = self;
        let _cleanup_guard = ScopeDropGuard::new(move || {
            // SAFETY: 가드는 이 함수 스코프 안에서만 살며 종료 시점에만 self를 복원한다.
            unsafe { (&mut *engine_ptr).finish_request_cleanup() };
        });
        self.sampler = CoreSampler::new(sampler_cfg);
        self.verifier = SpeculativeVerifier::new(sampler_cfg);
        self.model_sampler = ContractSampler {
            temperature_milli: temperature_milli(&sampler_cfg),
        };
        let mut output_filter = DecodeOutputFilter::new(
            stop_ids,
            self.stop_sequences.clone(),
            max_repeat_token_limit(),
        );
        let mut output = String::new();
        let mut decode_toks = 0usize;
        let mut decode_rounds = 0usize;
        let mut spec_rounds = 0usize;
        let mut engine_decode_secs = 0.0f64;
        let mut cancelled = false;
        let mut abnormal = false;
        let mut stopped = false;

        let prefill_started = Instant::now();
        let (prompt_tokens, mut logits, mut hidden, cached_toks) = {
            let Self {
                hy41_gpu,
                cancel_flag,
                ..
            } = self;
            let gpu = hy41_gpu
                .as_deref_mut()
                .ok_or_else(|| EngineError::Gpu("Hy41 GPU 실행기 누락".into()))?;
            let cancel = cancel_flag.as_deref();
            if all_images.is_empty() {
                let (logits, hidden, reused) = gpu
                    .begin_request_cancellable(&prompt_tokens, cancel)
                    .map_err(|e| {
                        if ds_cuda::is_cancelled_err(&e) {
                            EngineError::Cancelled
                        } else {
                            EngineError::Gpu(e)
                        }
                    })?;
                (prompt_tokens, logits, hidden, reused)
            } else {
                let (expanded, logits, hidden, reused) = gpu
                    .begin_request_with_images_cancellable(&prompt_tokens, &all_images, cancel)
                    .map_err(|e| {
                        if ds_cuda::is_cancelled_err(&e) {
                            EngineError::Cancelled
                        } else {
                            EngineError::Gpu(e)
                        }
                    })?;
                eprintln!(
                    "[hy41] 이미지 {}장 인코딩 포함 프리필, 확장 프롬프트 {} 토큰",
                    all_images.len(),
                    expanded.len()
                );
                (expanded, logits, hidden, reused)
            }
        };
        let prefill_secs = prefill_started.elapsed().as_secs_f64();
        let prefill_toks = prompt_tokens.len().saturating_sub(cached_toks);
        let prefill_tps = prefill_toks as f64 / prefill_secs.max(1e-9);

        if let Some(m) = json_masker.as_ref() {
            m.mask_logits(&mut logits);
        }
        let mut anchor = self.sampler.sample(&mut logits);
        let decode_started = Instant::now();
        let mut batch: Vec<u32> = Vec::new();
        let mut has_batch = self.max_new_tokens > 0;
        if has_batch {
            batch.push(anchor);
        }
        while has_batch
            || (!stopped
                && !cancelled
                && !abnormal
                && decode_toks < self.max_new_tokens
                && prompt_tokens.len() + decode_toks < max_ctx)
        {
            if self.is_cancelled() {
                cancelled = true;
                break;
            }
            if !has_batch {
                let round_started = Instant::now();
                let use_spec = json_masker.is_none()
                    && self.sampler.config.is_greedy()
                    && self
                        .hy41_gpu
                        .as_deref()
                        .is_some_and(|gpu| gpu.spec_decode_enabled());
                let step_res = {
                    let Self {
                        hy41_gpu, sampler, ..
                    } = self;
                    let gpu = hy41_gpu
                        .as_deref_mut()
                        .ok_or_else(|| EngineError::Gpu("Hy41 GPU 실행기 누락".into()))?;
                    if use_spec {
                        let k = gpu.dfly_k();
                        gpu.step_dfly_spec(anchor, &hidden, k, sampler)
                    } else {
                        let mut logits = gpu.step_ar(anchor).map_err(EngineError::Gpu)?;
                        if let Some(m) = json_masker.as_ref() {
                            m.mask_logits(&mut logits);
                        }
                        let token = sampler.sample(&mut logits);
                        Ok((vec![token], hidden.clone()))
                    }
                };
                let (tokens, new_hidden) = step_res.map_err(EngineError::Gpu)?;
                engine_decode_secs += round_started.elapsed().as_secs_f64();
                decode_rounds += 1;
                if use_spec {
                    spec_rounds += 1;
                }
                if tokens.is_empty() {
                    abnormal = true;
                    break;
                }
                anchor = *tokens.last().expect("비어 있지 않음 확인");
                hidden = new_hidden;
                batch = tokens;
            }
            let mut stop_all = false;
            for token in batch.drain(..) {
                let token_bytes = if output_filter.is_stop_token(token) {
                    None
                } else {
                    // Hy41은 <think:opensource>/<tool_calls:opensource> 등 특수 태그 토큰을
                    // 텍스트로 보존해 서버가 reasoning/content/tool_calls 채널을 분리한다.
                    self.tokenizer.token_bytes(token, false)?
                };
                match output_filter.push_token(token, token_bytes.as_deref()) {
                    TokenFlow::Continue(piece) => {
                        if let Some(m) = json_masker.as_mut() {
                            m.accept_token(token, (!piece.is_empty()).then_some(piece.as_str()));
                        }
                        decode_toks += 1;
                        if !piece.is_empty() {
                            output.push_str(&piece);
                            if !on_text(&piece) {
                                cancelled = true;
                                break;
                            }
                        }
                    }
                    TokenFlow::Stop { emitted, reason } => {
                        if !emitted.is_empty() {
                            output.push_str(&emitted);
                            if !on_text(&emitted) {
                                cancelled = true;
                            }
                        }
                        if reason != StopReason::StopToken {
                            decode_toks += 1;
                        }
                        if reason == StopReason::CircuitBreaker {
                            abnormal = true;
                        }
                        stopped = true;
                        stop_all = true;
                        break;
                    }
                }
                if decode_toks >= self.max_new_tokens {
                    break;
                }
            }
            has_batch = false;
            if cancelled || stop_all {
                break;
            }
        }
        if !cancelled {
            let tail = output_filter.finish();
            if !tail.is_empty() {
                output.push_str(&tail);
                if !on_text(&tail) {
                    abnormal = true;
                }
            }
        }
        let decode_secs = decode_started.elapsed().as_secs_f64();
        let decode_tps = if decode_toks > 0 {
            decode_toks as f64 / decode_secs.max(1e-9)
        } else {
            0.0
        };
        let per_round_ms = |secs: f64| {
            if decode_rounds > 0 {
                secs * 1000.0 / decode_rounds as f64
            } else {
                0.0
            }
        };
        let out_of_ctx = prompt_tokens.len() + decode_toks >= max_ctx;
        Ok(CompletionStats {
            prefill_toks,
            decode_toks,
            reached_length: !stopped
                && !cancelled
                && !abnormal
                && (decode_toks >= self.max_new_tokens || out_of_ctx),
            cached_toks,
            prefill_tps,
            decode_tps,
            cuda_graph_hits: 0,
            cuda_graph_captures: 0,
            decode_rounds,
            spec_rounds,
            engine_round_ms: per_round_ms(engine_decode_secs),
            http_round_ms: per_round_ms(decode_secs),
            output,
        })
    }

    /// Qwen4 GPU 전용 완료 요청 경로(Muse 파이프라인과 완전 분리).
    fn run_qwen4_gpu_completion<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        _allow_approx_lego: bool,
        mut on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str) -> bool,
    {
        let tools = messages.first().map(|m| m.tools.as_slice()).unwrap_or(&[]);
        let prompt = ds_core::render_qwen4_chat(
            messages,
            tools,
            &ds_core::Qwen4ChatOptions {
                reasoning_effort: Some(self.reasoning_effort),
                add_generation_prompt: true,
                preserve_thinking: true,
            },
        )?;
        let prompt_tokens = self.tokenizer.encode(&prompt)?;
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidConfig("빈 프롬프트".into()));
        }
        let max_ctx = self.max_context();
        if prompt_tokens.len() > max_ctx {
            return Err(EngineError::InvalidConfig(format!(
                "프롬프트 토큰 {} > max_context {}",
                prompt_tokens.len(),
                max_ctx
            )));
        }
        let stop_ids = self.template.stop_token_ids(&self.tokenizer)?;
        let mut json_masker = self.json_masker_for(messages, self.reasoning_effort)?;
        // 정상·오류·취소/panic 어느 경로로 끝나도 스트림 동기화 후
        // Qwen4 GPU 상태(KV/GDN/PLE/QSA/드래프터)를 초기화한다.
        let engine_ptr: *mut Self = self;
        let _cleanup_guard = ScopeDropGuard::new(move || {
            // SAFETY: 가드는 이 함수 스코프 안에서만 살며 종료 시점에만 self를 복원한다.
            unsafe { (&mut *engine_ptr).finish_request_cleanup() };
        });
        self.sampler = CoreSampler::new(sampler_cfg);
        self.verifier = SpeculativeVerifier::new(sampler_cfg);
        self.model_sampler = ContractSampler {
            temperature_milli: temperature_milli(&sampler_cfg),
        };
        let all_images: Vec<ds_core::ChatImage> = messages
            .iter()
            .flat_map(|m| m.images.iter().cloned())
            .collect();
        let penalties = self.qwen4_penalties;
        let prefill_started = Instant::now();
        let (prefill_s, cached_toks, effective_prompt_len) = {
            let Self {
                qwen4_gpu,
                sampler,
                cancel_flag,
                ..
            } = self;
            let gpu = qwen4_gpu
                .as_deref_mut()
                .ok_or_else(|| EngineError::Gpu("Qwen4 GPU 실행기 누락".into()))?;
            gpu.begin_request_with_images_constrained(
                &prompt_tokens,
                &all_images,
                &sampler_cfg,
                penalties,
                sampler,
                json_masker.as_mut(),
                cancel_flag.as_deref(),
            )
            .map_err(|e| {
                if ds_cuda::is_cancelled_err(&e) {
                    EngineError::Cancelled
                } else {
                    EngineError::Gpu(e)
                }
            })?
        };
        let prefill_secs = prefill_started.elapsed().as_secs_f64().max(prefill_s);

        let mut output_filter = DecodeOutputFilter::new(
            stop_ids,
            self.stop_sequences.clone(),
            max_repeat_token_limit(),
        );
        let mut output = String::new();
        let mut decode_toks = 0usize;
        let decode_started = Instant::now();
        let mut cancelled = false;
        let mut abnormal = false;
        let mut stopped = false;
        let mut decode_rounds = 0usize;
        let mut spec_rounds = 0usize;
        let mut engine_decode_secs = 0.0f64;
        let mut committed_now = effective_prompt_len;

        while decode_toks < self.max_new_tokens && committed_now < max_ctx {
            if self.is_cancelled() {
                cancelled = true;
                break;
            }
            let round_started = Instant::now();
            let window = {
                let Self {
                    qwen4_gpu, sampler, ..
                } = self;
                let gpu = qwen4_gpu
                    .as_deref_mut()
                    .ok_or_else(|| EngineError::Gpu("Qwen4 GPU 실행기 누락".into()))?;
                gpu.step_decode_constrained(sampler, json_masker.as_mut())
                    .map_err(EngineError::Gpu)?
            };
            engine_decode_secs += round_started.elapsed().as_secs_f64();
            decode_rounds += 1;
            if window.proposed_draft_tokens > 0 {
                spec_rounds += 1;
            }
            if window.tokens.is_empty() {
                abnormal = true;
                break;
            }
            committed_now = committed_now.saturating_add(window.tokens.len());
            let mut stop_all = false;
            for token in window.tokens {
                let token_bytes = if output_filter.is_stop_token(token) {
                    None
                } else {
                    // Qwen4는 <think>/<tool_call> 등 특수 태그 토큰을 텍스트로 보존해
                    // 서버가 reasoning/content/tool_calls 채널을 분리할 수 있게 한다.
                    self.tokenizer.token_bytes(token, false)?
                };
                match output_filter.push_token(token, token_bytes.as_deref()) {
                    TokenFlow::Continue(piece) => {
                        decode_toks += 1;
                        if !piece.is_empty() {
                            output.push_str(&piece);
                            if !on_text(&piece) {
                                cancelled = true;
                                break;
                            }
                            if let Some(gpu) = self.qwen4_gpu.as_deref_mut() {
                                gpu.note_output_text(&piece);
                            }
                        }
                    }
                    TokenFlow::Stop { emitted, reason } => {
                        if !emitted.is_empty() {
                            output.push_str(&emitted);
                            if !on_text(&emitted) {
                                cancelled = true;
                            }
                            if let Some(gpu) = self.qwen4_gpu.as_deref_mut() {
                                gpu.note_output_text(&emitted);
                            }
                        }
                        if reason != StopReason::StopToken {
                            decode_toks += 1;
                        }
                        if reason == StopReason::CircuitBreaker {
                            abnormal = true;
                        }
                        stopped = true;
                        stop_all = true;
                        break;
                    }
                }
                if decode_toks >= self.max_new_tokens {
                    break;
                }
            }
            if cancelled || stop_all {
                break;
            }
        }
        if !cancelled {
            let tail = output_filter.finish();
            if !tail.is_empty() {
                output.push_str(&tail);
                if !on_text(&tail) {
                    abnormal = true;
                }
            }
        }
        let decode_secs = decode_started.elapsed().as_secs_f64();
        let prefill_toks = effective_prompt_len.saturating_sub(cached_toks);
        let prefill_tps = if prefill_toks > 0 {
            prefill_toks as f64 / prefill_secs.max(1e-9)
        } else {
            0.0
        };
        let decode_tps = if decode_toks > 0 {
            decode_toks as f64 / decode_secs.max(1e-9)
        } else {
            0.0
        };
        let per_round_ms = |secs: f64| {
            if decode_rounds > 0 {
                secs * 1000.0 / decode_rounds as f64
            } else {
                0.0
            }
        };
        Ok(CompletionStats {
            prefill_toks,
            decode_toks,
            reached_length: !stopped
                && !cancelled
                && !abnormal
                && (decode_toks >= self.max_new_tokens || committed_now >= max_ctx),
            cached_toks,
            prefill_tps,
            decode_tps,
            cuda_graph_hits: 0,
            cuda_graph_captures: 0,
            decode_rounds,
            spec_rounds,
            engine_round_ms: per_round_ms(engine_decode_secs),
            http_round_ms: per_round_ms(decode_secs),
            output,
        })
    }

    /// `run_completion_with_callback` 별칭(스트리밍 강조).
    pub fn run_completion_streaming<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        allow_approx_lego: bool,
        on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str) -> bool,
    {
        self.run_completion_with_callback(messages, sampler_cfg, allow_approx_lego, on_text)
    }

    /// `run_completion_with_callback` 별칭(명세 예시 명칭).
    pub fn generate_with_callback<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        allow_approx_lego: bool,
        on_chunk: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str) -> bool,
    {
        self.run_completion_with_callback(messages, sampler_cfg, allow_approx_lego, on_chunk)
    }

    fn max_context(&self) -> usize {
        self.hy41_gpu
            .as_deref()
            .map_or_else(|| self.runtime.max_context() as usize, |gpu| gpu.context_cap())
    }

    fn remaining_context(&self) -> usize {
        self.runtime
            .max_context()
            .saturating_sub(self.runtime.committed_kv_len()) as usize
    }

    fn forward_prefill_with_meta(
        &mut self,
        tokens: &[u32],
        start_pos: u32,
        is_final_chunk: bool,
        dflash_capture_from: u32,
    ) -> Result<()> {
        if self.kind == ModelKind::Muse && self.backend == ExecutionBackend::CudaSm86 {
            let Self {
                muse_gpu,
                runtime,
                sampler,
                cancel_flag,
                ..
            } = self;
            return match (muse_gpu.as_deref_mut(), runtime) {
                (Some(gpu), ModelRuntime::Muse { plan, state }) => {
                    Self::forward_muse_gpu_prefill(
                        gpu,
                        plan,
                        state,
                        tokens,
                        start_pos,
                        &sampler.config,
                        is_final_chunk,
                        dflash_capture_from,
                        cancel_flag.as_deref(),
                    )
                }
                _ => Err(EngineError::Gpu("Muse CUDA 실행기 누락".into())),
            };
        }
        match &mut self.runtime {
            ModelRuntime::Muse { plan, state } => {
                <MuseGlimmer as ModelArch>::forward_prefill_chunk(plan, state, tokens, start_pos)
            }
            ModelRuntime::Qwen4 { plan, state } => {
                <Qwen4Moe as ModelArch>::forward_prefill_chunk(plan, state, tokens, start_pos)
            }
            ModelRuntime::Hy41 { plan, state } => {
                <Hy41Flash as ModelArch>::forward_prefill_chunk(plan, state, tokens, start_pos)
            }
        }
    }

    fn restore_cache_tokens(&mut self, tokens: &[u32], mode: CacheRestoreMode) -> Result<usize> {
        match &mut self.runtime {
            ModelRuntime::Muse { state, .. } => {
                <MuseGlimmer as ModelArch>::try_restore_cache(tokens, mode, state)
            }
            ModelRuntime::Qwen4 { state, .. } => {
                <Qwen4Moe as ModelArch>::try_restore_cache(tokens, mode, state)
            }
            ModelRuntime::Hy41 { state, .. } => {
                <Hy41Flash as ModelArch>::try_restore_cache(tokens, mode, state)
            }
        }
    }

    fn step_decode_window(&mut self) -> Result<ds_core::CommittedWindow> {
        if self.kind == ModelKind::Muse && self.backend == ExecutionBackend::CudaSm86 {
            let position = self.runtime.committed_kv_len();
            let loaded = self
                .muse_gpu
                .as_ref()
                .is_some_and(|gpu| gpu.weights_loaded());
            if loaded {
                let Self {
                    muse_gpu,
                    runtime,
                    sampler,
                    verifier,
                    tokenizer,
                    debug_logits_logged,
                    spec_debug_windows,
                    spec_debug_accepted,
                    spec_debug_proposed,
                    spec_debug_draft_ms,
                    spec_debug_verify_ms,
                    adaptive_spec_gate,
                    online_collect,
                    online_model_type,
                    online_config_sha,
                    online_step,
                    active_json_masker,
                    ..
                } = self;
                let gpu = muse_gpu
                    .as_deref_mut()
                    .ok_or_else(|| EngineError::Gpu("Muse CUDA 실행기 누락".into()))?;
                let ModelRuntime::Muse { plan, state } = runtime else {
                    return Err(EngineError::Gpu("Qwen4는 GPU 디코드 경로 미지원".into()));
                };
                let sample_len = (MUSE_LOGICAL_VOCAB_SIZE as usize).min(gpu.logits_host.len());
                if sample_len == 0 {
                    return Err(EngineError::Gpu(
                        "Muse GPU 로짓 버퍼가 비어 있음".into(),
                    ));
                }
                let sample_mode = head_sample_mode(gpu.json_host_logits, &sampler.config);
                let fast_sample = sample_mode != GpuSampleMode::Host;
                if !fast_sample
                    && reject_non_finite_logits(
                        "muse_decode_sample",
                        &gpu.logits_host[..sample_len],
                    )
                {
                    // 비유한 로짓은 회로 차단기로 즉시 생성을 중단한다(토큰 미확정).
                    return Ok(ds_core::CommittedWindow::default());
                }
                let debug_env_enabled = debug_logits_env_enabled();
                let debug_env = !*debug_logits_logged
                    && debug_env_enabled
                    && sample_mode == GpuSampleMode::Host;
                let debug_snapshot = if debug_env {
                    Some(debug_logits_snapshot(&gpu.logits_host[..sample_len]))
                } else {
                    None
                };
                if let Some(m) = active_json_masker.as_ref() {
                    m.mask_logits(&mut gpu.logits_host[..sample_len]);
                }
                let next_token = if fast_sample {
                    match gpu.precomputed_token.take() {
                        Some(token) => token,
                        None => sampler.sample(&mut gpu.logits_host[..sample_len]),
                    }
                } else {
                    gpu.precomputed_token = None;
                    sampler.sample(&mut gpu.logits_host[..sample_len])
                };
                // 단일 경로와 다중 슬롯(B=1) 경로가 공유하는 유일한 커밋 지점에서 문법 상태를 전진한다.
                // 구조 토큰(`<|message|>` 등)은 특수 토큰 원문으로 넘겨 사고→답변 전환 마커를 인식한다.
                if let Some(m) = active_json_masker.as_mut() {
                    let raw = tokenizer.token_bytes(next_token, false).ok().flatten();
                    let piece = raw.as_deref().map(String::from_utf8_lossy);
                    m.accept_token(next_token, piece.as_deref());
                }
                if sample_mode == GpuSampleMode::Host
                    && std::env::var("DS_DEBUG_STRUCT_PROBS").ok().as_deref() == Some("1")
                {
                    debug_struct_probs(
                        tokenizer,
                        &gpu.logits_host[..sample_len],
                        sampler.config.temperature,
                        next_token,
                    );
                }
                if let Some(snapshot) = debug_snapshot {
                    let decoded = tokenizer
                        .token_bytes(next_token, false)
                        .ok()
                        .flatten()
                        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                        .unwrap_or_else(|| "<decode-error>".to_string());
                    eprintln!(
                        "DS_DEBUG_LOGITS step=first top5_token_ids={:?} logits_min={:.6} logits_max={:.6} nan_count={} token_id={} decoded={:?}",
                        snapshot.top5,
                        snapshot.min,
                        snapshot.max,
                        snapshot.nan_count,
                        next_token,
                        decoded
                    );
                    *debug_logits_logged = true;
                }
                let draft_k = effective_draft_tokens(
                    plan.meta.spec_draft_tokens as usize,
                    position,
                    plan.memory.max_context,
                )
                .min(15);
                // temp > 0은 공식 Top-K/Top-P 범위에서 GPU 샘플링+거절 검증을
                // 사용하고, 범위 밖/DS_DEBUG_LOGITS는 호스트 단일 토큰 경로로 폴백한다.
                let spec_active = active_json_masker.is_none()
                    && spec_decode_enabled()
                    && adaptive_spec_gate.should_speculate()
                    && gpu_spec_verify_enabled(&sampler.config)
                    && (sampler.config.is_greedy() || sample_mode == GpuSampleMode::Topkp)
                    && gpu.pp_stage1.is_none()
                    && draft_k > 0;
                if spec_active {
                    let draft_started = Instant::now();
                    // DDTree 경로는 top_ids/top_lp/compat만 사용하며 draft_sample_topkp(q_pairs)를
                    // 소비하지 않는다. 선형 체인(DS_DDTREE=0) + Topkp일 때만 드래프터 샘플링을 켠다.
                    let use_tree_draft = ddtree_enabled() && !debug_logits_env_enabled();
                    let draft_sampling = (!use_tree_draft && sample_mode == GpuSampleMode::Topkp)
                        .then(|| DflashDraftSampling {
                            seed: sampler.config.seed,
                            step: position,
                            top_k: sampler.config.top_k,
                            temperature: sampler.config.temperature,
                            top_p: sampler.config.top_p,
                            min_p: sampler.config.min_p,
                        });
                    let gpu_proposal = gpu_dflash_proposals(
                        gpu,
                        next_token,
                        position,
                        draft_k,
                        draft_sampling,
                    );
                    let draft_q_valid = gpu_proposal
                        .as_ref()
                        .is_some_and(|p| p.q_valid && p.tokens.len() >= draft_k);
                    let drafts = gpu.drafter.propose_gpu_or_fallback(
                        next_token,
                        draft_k,
                        || gpu_proposal.as_ref().map(|p| p.tokens.clone()),
                    );
                    let tree_opt = if use_tree_draft {
                        gpu_proposal
                            .as_ref()
                            .and_then(|p| p.tree.as_ref())
                            .and_then(|tc| {
                                // basalt: 블록 B(=후보 행 수 + 1)개 노드, 최대 32(kTreeNodes).
                                let nodes =
                                    (tc.depth_tokens.len() + 1).min(verify_tree_size());
                                build_engine_ddtree(next_token, tc, nodes)
                            })
                    } else {
                        None
                    };
                    let proposed_count = tree_opt
                        .as_ref()
                        .map_or(drafts.len(), |tree| tree.nodes.len() - 1);
                    let draft_ms = draft_started.elapsed().as_secs_f64() * 1000.0;
                    let verify_started = Instant::now();
                    let (verified, commit_rows) = if let Some(tree) = tree_opt.as_ref() {
                        match run_muse_gpu_tree_window(
                            gpu,
                            plan,
                            position,
                            next_token,
                            tree,
                            verifier,
                        )? {
                            Some((verified, path_len)) => (verified, path_len as u32),
                            None => return Ok(ds_core::CommittedWindow::default()),
                        }
                    } else {
                        let verified = match run_muse_gpu_spec_window(
                            gpu,
                            plan,
                            position,
                            next_token,
                            &drafts,
                            verifier,
                            draft_q_valid,
                        )? {
                            Some(verified) => verified,
                            None => return Ok(ds_core::CommittedWindow::default()),
                        };
                        let rows = verified.accepted_len as u32 + 1;
                        (verified, rows)
                    };
                    let verify_ms = verify_started.elapsed().as_secs_f64() * 1000.0;
                    let committed = committed_spec_tokens(next_token, &verified);
                    if debug_spec_env_enabled() {
                        *spec_debug_windows += 1;
                        *spec_debug_accepted += verified.accepted_len as u64;
                        *spec_debug_proposed += proposed_count as u64;
                        *spec_debug_draft_ms += draft_ms;
                        *spec_debug_verify_ms += verify_ms;
                        let avg_accepted =
                            *spec_debug_accepted as f64 / *spec_debug_windows as f64;
                        let avg_draft_ms =
                            *spec_debug_draft_ms / *spec_debug_windows as f64;
                        let avg_verify_ms =
                            *spec_debug_verify_ms / *spec_debug_windows as f64;
                        eprintln!(
                            "DS_DEBUG_SPEC window={} accepted={} proposed={} tokens={} avg_accepted={:.3} draft_ms={:.3} verify_ms={:.3} avg_draft_ms={:.3} avg_verify_ms={:.3}",
                            *spec_debug_windows,
                            verified.accepted_len,
                            proposed_count,
                            committed.len(),
                            avg_accepted,
                            draft_ms,
                            verify_ms,
                            avg_draft_ms,
                            avg_verify_ms
                        );
                    }
                    push_online_verify(
                        online_collect,
                        online_model_type,
                        online_config_sha,
                        online_step,
                        next_token,
                        &drafts,
                        &verified,
                        sampler.config.temperature,
                    );
                    state.committed_kv_len = state
                        .committed_kv_len
                        .checked_add(commit_rows)
                        .ok_or_else(|| EngineError::InvalidConfig("디코드 위치 오버플로".into()))?;
                    gpu.drafter.record_committed(&committed);
                    adaptive_spec_gate.record_spec_window(verified.accepted_len as u32);
                    return Ok(ds_core::CommittedWindow {
                        tokens: committed,
                        accepted_draft_tokens: verified.accepted_len as u32,
                        proposed_draft_tokens: proposed_count as u32,
                    });
                }
                run_muse_gpu_token(
                    gpu,
                    plan,
                    next_token,
                    position,
                    debug_env,
                    true,
                    &sampler.config,
                )?;
                if debug_top2_env_enabled() {
                    if let Some(logits_dev) = gpu.logits_dev.as_ref() {
                        let n = sample_len as u32;
                        debug_dump_top2(&gpu.session, logits_dev, 1, n, n, &[(0, position)]);
                    }
                }
                gpu.drafter.record_committed(&[next_token]);
                adaptive_spec_gate.record_single_token();
                state.committed_kv_len = state
                    .committed_kv_len
                    .checked_add(1)
                    .ok_or_else(|| EngineError::InvalidConfig("디코드 위치 오버플로".into()))?;
                return Ok(ds_core::CommittedWindow {
                    tokens: vec![next_token],
                    accepted_draft_tokens: 0,
                    proposed_draft_tokens: 0,
                });
            }
            validate_muse_gpu_layers(position)?;
        }
        match &mut self.runtime {
            ModelRuntime::Muse { plan, state } => {
                <MuseGlimmer as ModelArch>::step_decode_window(plan, state, &mut self.model_sampler)
            }
            ModelRuntime::Qwen4 { plan, state } => {
                <Qwen4Moe as ModelArch>::step_decode_window(plan, state, &mut self.model_sampler)
            }
            ModelRuntime::Hy41 { plan, state } => {
                <Hy41Flash as ModelArch>::step_decode_window(plan, state, &mut self.model_sampler)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_muse_gpu_prefill(
        gpu: &mut MuseGpuState,
        plan: &MuseExecutionPlan,
        state: &mut MuseSessionState,
        chunk_tokens: &[u32],
        start_pos: u32,
        sampler_cfg: &SamplerConfig,
        is_final_chunk: bool,
        dflash_capture_from: u32,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<()> {
        if chunk_tokens.is_empty() {
            return Ok(());
        }
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(EngineError::Cancelled);
        }
        let end = (start_pos as u64)
            .checked_add(chunk_tokens.len() as u64)
            .ok_or_else(|| EngineError::InvalidConfig("프리필 위치 오버플로".into()))?;
        if end > u64::from(plan.memory.max_context) {
            return Err(EngineError::InvalidConfig(format!(
                "프리필 범위 {} > max_context {}",
                end, plan.memory.max_context
            )));
        }
        if gpu.weights_loaded() {
            // 실제 GPU 경로: 최대 64토큰씩 배치 프리필하며
            // 비활성화 또는 잔여 1토큰이면 기존 M=1 경로로 안전하게 처리한다.
            let batch_enabled = gpu.session.batch_prefill_capable(
                MUSE_PREFILL_MIN_BATCH_TOKENS,
            );
            gpu.drafter.record_committed(chunk_tokens);
            let mut offset = 0usize;
            while offset < chunk_tokens.len() {
                if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                    let _ = gpu.drain_streams();
                    return Err(EngineError::Cancelled);
                }
                let position = start_pos
                    .checked_add(offset as u32)
                    .ok_or_else(|| EngineError::InvalidConfig("프리필 토큰 위치 오버플로".into()))?;
                let remaining = chunk_tokens.len() - offset;
                if muse_batch_prefill_eligible(remaining, batch_enabled) {
                    let mut batch_rows = gpu.session.prefill_batch_rows();
                    // 긴 컨텍스트(16K+) 캐시 히트 후 소배치 델타(<=64토큰)는
                    // 16행 단위로 잘라 16-way split-KV MMA(512 CTA) 경로를 타게 해 TTFT를 단축한다.
                    if position >= 16_384 && remaining <= 64 {
                        batch_rows = batch_rows.min(ATTN_SPLITKV_MAX_ROWS);
                    }
                    // DFlash2 5탭 누적은 w8a8_out2_i32 후반부(182 MiB~)를 쓰므로
                    // 최대 2368행(Up 180.4 MiB + 5탭 130.0 MiB <= 312 MiB)까지 1청크로 처리해
                    // 마지막 꼬리 소청크(예: 18토큰)로 인한 30B 가중치 추가 스캔을 제거한다.
                    let dflash_max_chunk: usize = 2368usize.min(ds_cuda::muse_scratch_rows() as usize);
                    let capture_dflash =
                        position.saturating_add(batch_rows.min(remaining) as u32) > dflash_capture_from;
                    if capture_dflash {
                        if position < dflash_capture_from {
                            let pre_gap = (dflash_capture_from - position) as usize;
                            if remaining <= dflash_max_chunk {
                                batch_rows = remaining;
                            } else {
                                batch_rows = batch_rows.min(pre_gap.max(2));
                            }
                        } else {
                            batch_rows = batch_rows.min(dflash_max_chunk);
                        }
                    }
                    let rows = batch_rows.min(remaining);
                    let batch_captures_dflash =
                        position.saturating_add(rows as u32) > dflash_capture_from;
                    run_muse_gpu_prefill_batch(
                        gpu,
                        plan,
                        &chunk_tokens[offset..offset + rows],
                        position,
                        is_final_chunk && rows == remaining,
                        batch_captures_dflash,
                        sampler_cfg,
                    )?;
                    offset += rows;
                } else {
                    run_muse_gpu_token(
                        gpu,
                        plan,
                        chunk_tokens[offset],
                        position,
                        false,
                        gpu.batch.is_none() || (is_final_chunk && remaining == 1),
                        sampler_cfg,
                    )?;
                    offset += 1;
                }
            }
        } else {
            let position = end.saturating_sub(1) as u32;
            validate_muse_gpu_layers(position)?;
            gpu.session
                .synchronize()
                .map_err(|err| EngineError::Gpu(format!("Muse GPU 스트림 동기화 실패: {err}")))?;
        }
        state.committed_kv_len = end as u32;
        Ok(())
    }

    /// 직전 정상 완료 요청의 1-슬롯 Prefix 캐시를 무효화한다.
    fn invalidate_prefix_cache(&mut self) {
        self.prefix_cache = PrefixCacheSlot::default();
    }

    /// 현재 런타임의 KV 확정 길이.
    fn committed_kv_len(&self) -> u32 {
        self.runtime.committed_kv_len()
    }

    /// 1-슬롯 Prefix 캐시와 새 프롬프트의 LCP 재사용 길이를 계산한다.
    fn prefix_reuse_len(&self, prompt_tokens: &[u32], image_keys: &[[u8; 32]]) -> usize {
        // Near VRAM + Zero-Copy Pinned Far KV 모두 세션 내내 유지되므로 max_context까지 재사용한다.
        let reuse_cap = self.runtime.max_context();
        // 투기 디코드가 꺼져 있으면 DFlash2 링은 디코드 중 갱신되지 않고 쓰이지도
        // 않으므로 링 범위로 재사용을 거절하지 않는다(M=1·투기 모드의 프리필 구성을
        // 같게 유지해 T=0 출력 비트 동일성을 보장).
        let dflash_ring = self
            .muse_gpu
            .as_deref()
            .filter(|_| spec_decode_enabled())
            .and_then(|gpu| gpu.dflash.as_ref())
            .map(|df| {
                let (from, end) = df.ring_range();
                (from, end, df.layout().ring_cells)
            });
        // 이미지 조합이 직전 커밋과 다르면 KV 오염 방지로 거절한다.
        if self.prefix_cache.image_keys.as_slice() != image_keys {
            return 0;
        }
        let lcp = plan_prefix_reuse(
            self.prefix_cache_enabled,
            self.prefix_cache.valid,
            &self.prefix_cache.tokens,
            self.prefix_cache.committed_len,
            prompt_tokens,
            reuse_cap,
            dflash_ring,
        );
        // 완전 일치 greedy 재요청을 `len-1`까지 재사용하면 마지막 토큰이 단독(M=1)으로
        // 재계산되어 콜드 일괄 프리필과 수치·DFlash 캡처 행이 달라지고 T=0 출력이
        // 갈라진다. 전체 재계산으로 콜드와 같은 경로를 태운다(긴 프롬프트의 완전 일치는
        // RAM KV가 프리필 경계 상태와 첫 argmax를 그대로 복원한다).
        let exact_repeat = lcp + 1 == prompt_tokens.len()
            && self.prefix_cache.tokens.get(..prompt_tokens.len()) == Some(prompt_tokens);
        if exact_repeat && self.muse_sample_mode() == GpuSampleMode::Argmax {
            return 0;
        }
        lcp
    }

    /// Host RAM KV 캐시에서 새 프롬프트와 가장 긴 안전 LCP를 갖는 슬롯을 탐색한다.
    fn ram_kv_best_match(&self, prompt_tokens: &[u32]) -> Option<(usize, usize)> {
        let near_cells = self.runtime.near_cells();
        let swa_window = self.runtime.window_tokens();
        let dflash_info = self
            .muse_gpu
            .as_deref()
            .filter(|_| spec_decode_enabled())
            .and_then(|gpu| gpu.dflash.as_ref())
            .map(|df| df.layout().ring_cells);
        let require_dflash = dflash_info.is_some();
        let dflash_ring_cells = dflash_info.unwrap_or(0);
        if prompt_tokens.len() <= near_cells as usize
            && self.muse_sample_mode() == GpuSampleMode::Argmax
        {
            if let Some(index) = self.ram_kv.exact_greedy_match(prompt_tokens, require_dflash) {
                return Some((index, prompt_tokens.len()));
            }
        }
        self.ram_kv.find_best_match(
            prompt_tokens,
            near_cells,
            swa_window,
            require_dflash,
            dflash_ring_cells,
        )
    }

    /// 프롬프트 시점의 링을 고정하고 Global KV 전송을 준비한다.
    fn prepare_ram_archive(&mut self, prompt: &[u32]) -> Option<RamArchive> {
        if !self.ram_kv.enabled() || prompt.len() < self.ram_kv.config().min_tokens {
            return None;
        }
        let committed_len = self.committed_kv_len();
        if committed_len as usize != prompt.len() {
            return None;
        }
        let layout = self.runtime.kv_layout();
        let (near_cells, cell_bytes, near_kv_bytes, swa_ring_bytes) = (
            layout.near_cells,
            layout.cell_bytes,
            layout.near_kv_bytes,
            layout.swa_ring_bytes,
        );
        if committed_len == 0 || committed_len > near_cells || cell_bytes == 0 {
            return None;
        }
        let gpu = self.muse_gpu.as_deref_mut().filter(|g| g.weights_loaded())?;
        let kv_base = gpu.kv_pool.as_ref()?.as_raw();
        let layer_bytes = usize::try_from(u64::from(committed_len) * cell_bytes).ok()?;
        let swa_bytes = usize::try_from(swa_ring_bytes).ok()?;
        let df = gpu.dflash.as_ref().filter(|_| spec_decode_enabled());
        let df_bytes = df.map_or(0, |df| {
            ds_cuda::DFLASH_LAYERS as usize * df.layout().ring_layer_bytes as usize * 2
        });
        let ring_bytes = swa_bytes.checked_add(df_bytes)?;
        let bytes = layer_bytes
            .checked_mul((MUSE_NUM_LAYERS / 4) as usize)?
            .checked_add(ring_bytes)?
            .checked_add(std::mem::size_of_val(prompt))?;
        if ring_bytes == 0 || bytes > self.ram_kv.config().budget_bytes {
            return None;
        }
        let driver = gpu.session.driver();
        let context = gpu.executor.context();
        let mut prepare = || -> std::result::Result<_, MuseExecError> {
            driver.ctx_set_current(context)?;
            let mut pinned = match gpu.archive_host.take() {
                Some(buf) if buf.len() == ring_bytes => buf,
                _ => driver.mem_host_alloc(ring_bytes)?,
            };
            let (swa, rings) = pinned.as_mut_slice().split_at_mut(swa_bytes);
            driver.memcpy_d2h_async_at(swa, kv_base + near_kv_bytes, gpu.session.stream())?;
            gpu.session.synchronize()?;
            if let Some(df) = df {
                let (k, v) = rings.split_at_mut(df_bytes / 2);
                df.snapshot_ring_into(&gpu.session, k, v)?;
            }
            Ok(RamArchive {
                driver,
                context: context as usize,
                pinned,
                swa_bytes,
                kv_base,
                stride: u64::from(near_cells) * cell_bytes,
                layer_bytes,
                tokens: prompt.to_vec(),
                greedy_token: if head_sample_mode(gpu.json_host_logits, &self.sampler.config) == GpuSampleMode::Argmax {
                    gpu.precomputed_token
                } else {
                    None
                },
                dflash_range: df.map(|df| df.ring_range()),
            })
        };
        prepare().map_err(|err| eprintln!("[ram-kv-archive] 링 보존 실패: {err}")).ok()
    }

    /// Host RAM 슬롯에서 VRAM KV/DFlash2 상태를 `lcp` 위치까지 PCIe H2D 복원한다.
    fn restore_ram_kv_slot_to_vram(
        &mut self,
        slot: &RamKvSlot,
        lcp: usize,
        prefix_tokens: &[u32],
    ) -> Result<()> {
        let lcp_u32 = u32::try_from(lcp)
            .map_err(|_| EngineError::InvalidConfig("RAM KV 복원 위치 오버플로".into()))?;
        let layout = self.runtime.kv_layout();
        let (max_context, near_cells, cell_bytes, near_kv_bytes, swa_ring_bytes, drafter_ring_bytes, far_stage_bytes, num_kv_heads) = (
            layout.max_context,
            layout.near_cells,
            layout.cell_bytes,
            layout.near_kv_bytes,
            layout.swa_ring_bytes,
            layout.drafter_ring_bytes,
            layout.far_stage_bytes,
            layout.num_kv_heads,
        );
        let num_global = (MUSE_NUM_LAYERS / 4) as usize;
        let copy_bytes = usize::try_from(u64::from(lcp_u32) * cell_bytes)
            .map_err(|_| EngineError::InvalidConfig("RAM KV 복사 바이트 오버플로".into()))?;
        let near_layer_stride = u64::from(near_cells) * cell_bytes;
        let bounds_base = near_kv_bytes + swa_ring_bytes + drafter_ring_bytes + far_stage_bytes;
        let per_layer_bounds_bytes = u64::from(max_context / 64) * u64::from(num_kv_heads) * 272;
        if slot.global_layers.len() != num_global
            || slot.swa_ring.len() as u64 != swa_ring_bytes
            || slot.global_layers.iter().any(|b| b.len() < copy_bytes)
        {
            return Err(EngineError::Gpu(
                "RAM KV 슬롯 형상이 현재 VRAM KV 레이아웃과 불일치".into(),
            ));
        }
        if let Some(gpu) = self.muse_gpu.as_deref_mut() {
            if gpu.weights_loaded() {
                let kv_base = gpu
                    .kv_pool
                    .as_ref()
                    .ok_or_else(|| EngineError::Gpu("Muse KV 풀 미할당".into()))?
                    .as_raw();
                let driver = gpu.executor.driver();
                driver
                    .ctx_set_current(gpu.executor.context())
                    .map_err(|err| EngineError::Gpu(format!("RAM KV 복원 ctx 실패: {err}")))?;
                let restore_blocks = lcp_u32 / 64;
                let near_blocks = near_cells / 64;
                for (g, layer_buf) in slot.global_layers.iter().enumerate() {
                    let dst = kv_base + (g as u64) * near_layer_stride;
                    driver
                        .memcpy_h2d_async_at(dst, &layer_buf[..copy_bytes], gpu.session.stream())
                        .map_err(|err| {
                            EngineError::Gpu(format!("RAM KV Global 레이어 {g} H2D 실패: {err}"))
                        })?;
                    if restore_blocks > 0 && per_layer_bounds_bytes > 0 {
                        let bdst = kv_base + bounds_base + (g as u64) * per_layer_bounds_bytes;
                        gpu.session
                            .update_global_block_bounds(
                                dst,
                                0,
                                bdst,
                                0,
                                restore_blocks,
                                near_blocks,
                                0,
                                num_kv_heads,
                                cell_bytes as u32,
                            )
                            .map_err(|err| {
                                EngineError::Gpu(format!("RAM KV Global 바운드 재빌드 실패: {err}"))
                            })?;
                    }
                }
                if !slot.swa_ring.is_empty() {
                    let swa_dst = kv_base + near_kv_bytes;
                    driver
                        .memcpy_h2d_async_at(swa_dst, &slot.swa_ring, gpu.session.stream())
                        .map_err(|err| EngineError::Gpu(format!("RAM KV SWA 링 H2D 실패: {err}")))?;
                }
                if let Some(df) = gpu.dflash.as_mut().filter(|_| spec_decode_enabled()) {
                    let snap = slot.dflash_ring.as_ref().ok_or_else(|| {
                        EngineError::Gpu("RAM KV 슬롯에 DFlash 링 스냅샷 누락".into())
                    })?;
                    let ok = df
                        .restore_ring(&gpu.session, snap, lcp_u32)
                        .map_err(|err| EngineError::Gpu(format!("RAM KV DFlash H2D 실패: {err}")))?;
                    if !ok {
                        return Err(EngineError::Gpu(format!(
                            "RAM KV DFlash 되감기 범위 오류: lcp={lcp_u32}"
                        )));
                    }
                }
                gpu.session
                    .synchronize()
                    .map_err(|err| EngineError::Gpu(format!("RAM KV 복원 스트림 동기화 실패: {err}")))?;
            }
            gpu.precomputed_token = None;
            gpu.drafter.reset();
            gpu.drafter.record_committed(prefix_tokens);
        }
        self.runtime.set_committed_kv_len(lcp_u32);
        Ok(())
    }

    /// 프리픽스 재사용을 위해 KV/DFlash2 상태를 `position`으로 되감는다.
    fn rewind_model_session_to(
        &mut self,
        position: usize,
        prefix_tokens: &[u32],
    ) -> Result<()> {
        let position_u32 = u32::try_from(position)
            .map_err(|_| EngineError::InvalidConfig("Prefix 되감기 위치 오버플로".into()))?;
        if let Some(gpu) = self.muse_gpu.as_deref_mut() {
            if let Some(df) = gpu.dflash.as_mut().filter(|_| spec_decode_enabled()) {
                if !df.rewind_to(position_u32) {
                    return Err(EngineError::Gpu(format!(
                        "DFlash2 링 되감기 범위 오류: position={position_u32}"
                    )));
                }
            }
            gpu.precomputed_token = None;
            gpu.drafter.reset();
            gpu.drafter.record_committed(prefix_tokens);
        }
        self.runtime.set_committed_kv_len(position_u32);
        Ok(())
    }

    /// 정상 완료 요청의 커밋 토큰열과 KV/DFlash2 길이를 1-슬롯에 보존한다.
    fn commit_prefix_cache_after_success(
        &mut self,
        committed_tokens: &[u32],
        prefill_end_len: usize,
        image_keys: Vec<[u8; 32]>,
    ) -> Result<()> {
        let committed_len = self.committed_kv_len();
        let layout = self.runtime.kv_layout();
        let (
            max_context,
            near_cells,
            far_cells,
            cell_bytes,
            near_kv_bytes,
            swa_ring_bytes,
            drafter_ring_bytes,
            far_stage_bytes,
            num_kv_heads,
        ) = (
            layout.max_context,
            layout.near_cells,
            layout.far_cells,
            layout.cell_bytes,
            layout.near_kv_bytes,
            layout.swa_ring_bytes,
            layout.drafter_ring_bytes,
            layout.far_stage_bytes,
            layout.num_kv_heads,
        );
        if let Some(gpu) = self.muse_gpu.as_deref_mut() {
            // 디코드 중 64토큰 블록 경계를 넘겨 새로 완성된 Global 블록(Near+Far)의 바운드도 갱신한다.
            let max_blocks = max_context / 64;
            let near_blocks = near_cells / 64;
            let b_start = ((prefill_end_len as u32) / 64).min(max_blocks);
            let b_end = (committed_len / 64).min(max_blocks);
            if gpu.weights_loaded() && b_end > b_start {
                if let Some(kv_pool) = gpu.kv_pool.as_ref() {
                    let kv_base = kv_pool.as_raw();
                    let pinned_base = gpu
                        .pinned_host
                        .as_ref()
                        .map_or(0, |buf| buf.as_ptr() as u64);
                    let near_layer_stride = u64::from(near_cells) * cell_bytes;
                    let far_layer_stride = u64::from(far_cells) * cell_bytes;
                    let bounds_base =
                        near_kv_bytes + swa_ring_bytes + drafter_ring_bytes + far_stage_bytes;
                    let per_layer_bounds_bytes =
                        u64::from(max_blocks) * u64::from(num_kv_heads) * 272;
                    let num_global = (MUSE_NUM_LAYERS / 4) as usize;
                    for g in 0..num_global {
                        let dst = kv_base + (g as u64) * near_layer_stride;
                        let far_ptr = if far_layer_stride > 0 && pinned_base != 0 {
                            pinned_base + (g as u64) * far_layer_stride
                        } else {
                            0
                        };
                        let bdst = kv_base + bounds_base + (g as u64) * per_layer_bounds_bytes;
                        gpu.session
                            .update_global_block_bounds(
                                dst,
                                far_ptr,
                                bdst,
                                b_start,
                                b_end - b_start,
                                near_blocks,
                                0,
                                num_kv_heads,
                                cell_bytes as u32,
                            )
                            .map_err(|err| {
                                EngineError::Gpu(format!("디코드 꼬리 Global 바운드 갱신 실패: {err}"))
                            })?;
                    }
                }
            }
            gpu.session.synchronize().map_err(|err| {
                EngineError::Gpu(format!("Muse Prefix 보존 전 스트림 동기화 실패: {err}"))
            })?;
            gpu.precomputed_token = None;
        }
        let mut tokens = committed_tokens.to_vec();
        if tokens.len() > committed_len as usize {
            tokens.truncate(committed_len as usize);
        }
        let tokens_clone = tokens.clone();
        self.prefix_cache = PrefixCacheSlot {
            valid: true,
            tokens,
            committed_len,
            image_keys,
        };
        if let Err(err) = self.store_committed_blocks_to_block_kv(committed_len, &tokens_clone) {
            eprintln!("[block-kv] 블록 저장 실패(요청 결과 유지): {err}");
        }
        Ok(())
    }

    /// 블록 조립 재생 시 SWA 링을 0으로 초기화해 미기록 슬롯의 NaN/쓰레기 값을 차단한다.
    fn clear_swa_ring_for_block_assembly(&mut self) -> Result<()> {
        let layout = self.runtime.kv_layout();
        let (near_kv_bytes, swa_ring_bytes) = (layout.near_kv_bytes, layout.swa_ring_bytes);
        if swa_ring_bytes == 0 {
            return Ok(());
        }
        let Some(gpu) = self.muse_gpu.as_deref_mut() else {
            return Ok(());
        };
        if !gpu.weights_loaded() {
            return Ok(());
        }
        let Some(kv_pool) = gpu.kv_pool.as_ref() else {
            return Ok(());
        };
        let kv_base = kv_pool.as_raw();
        let swa_bytes = usize::try_from(swa_ring_bytes)
            .map_err(|_| EngineError::InvalidConfig("SWA 링 크기 오버플로".into()))?;
        let zeros = vec![0u8; swa_bytes];
        let driver = gpu.executor.driver();
        driver
            .ctx_set_current(gpu.executor.context())
            .map_err(|err| EngineError::Gpu(format!("SWA 링 초기화 ctx 실패: {err}")))?;
        driver
            .memcpy_h2d_async_at(kv_base + near_kv_bytes, &zeros, gpu.session.stream())
            .map_err(|err| EngineError::Gpu(format!("SWA 링 0 초기화 H2D 실패: {err}")))?;
        Ok(())
    }

    /// `BlockSegment::Compute` 구간을 기존 프리필 청크 경로로 계산한다.
    fn run_block_compute_segment(
        &mut self,
        prompt_tokens: &[u32],
        start: usize,
        end: usize,
        dflash_capture_from: u32,
        prefill_toks: &mut usize,
    ) -> Result<()> {
        if start >= end {
            return Ok(());
        }
        let total = prompt_tokens.len();
        let chunk_size = self.prefill_chunk_tokens.max(1);
        let mut pos = start;
        while pos < end {
            if self.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            let chunk_end = (pos + chunk_size).min(end);
            let is_final = chunk_end == total;
            let start_u32 = u32::try_from(pos)
                .map_err(|_| EngineError::InvalidConfig("프리필 위치 오버플로".into()))?;
            self.forward_prefill_with_meta(
                &prompt_tokens[pos..chunk_end],
                start_u32,
                is_final,
                dflash_capture_from,
            )?;
            *prefill_toks += chunk_end - pos;
            pos = chunk_end;
        }
        Ok(())
    }

    /// 저장된 Global NoPE 13층 INT8 KV 블록을 VRAM/Far Pinned RAM의 `dst_start` 위치로 복사한다.
    fn copy_block_segment_to_vram(
        &mut self,
        token_hash: u64,
        dst_start: usize,
    ) -> Result<()> {
        let Self {
            block_kv,
            muse_gpu,
            runtime,
            ..
        } = self;
        let entry = block_kv
            .get_entry(token_hash)
            .ok_or_else(|| EngineError::InvalidConfig("Block KV 블록 누락".into()))?;
        let len = entry.tokens.len();
        let ModelRuntime::Muse { plan, state } = runtime else {
            return Err(EngineError::InvalidConfig(
                "Block KV 복사는 Muse 전용입니다".into(),
            ));
        };
        let near_cells = plan.memory.near_cells as usize;
        let far_cells = plan.memory.far_cells;
        let cell_bytes = plan.memory.kv_cell_bytes as usize;
        let near_kv_bytes = plan.memory.near_kv_bytes;
        let swa_ring_bytes = plan.memory.swa_ring_bytes;
        let drafter_ring_bytes = plan.memory.drafter_ring_bytes;
        let far_stage_bytes = plan.memory.far_stage_bytes;
        let num_kv_heads = plan.meta.num_kv_heads;
        let max_context = plan.memory.max_context;
        if cell_bytes == 0 || len == 0 || dst_start.saturating_add(len) > max_context as usize {
            return Err(EngineError::InvalidConfig("Block KV 복사 범위 오류".into()));
        }
        let end = dst_start + len;
        let num_global = (MUSE_NUM_LAYERS / 4) as usize;
        if entry.global_layers.len() != num_global {
            return Err(EngineError::InvalidConfig(format!(
                "Block KV 레이어 수 {} != {}",
                entry.global_layers.len(),
                num_global
            )));
        }
        if end > near_cells && far_stage_bytes != 0 {
            return Err(EngineError::InvalidConfig(
                "Block KV Far 복사는 Zero-Copy Pinned 모드만 지원".into(),
            ));
        }
        let Some(gpu) = muse_gpu.as_deref_mut() else {
            return Err(EngineError::Gpu("Muse CUDA 실행기 누락".into()));
        };
        if !gpu.weights_loaded() {
            return Err(EngineError::Gpu("Block KV 복사 시 가중치 미적재".into()));
        }
        let kv_base = gpu
            .kv_pool
            .as_ref()
            .ok_or_else(|| EngineError::Gpu("Muse KV 풀 미할당".into()))?
            .as_raw();
        let pinned_base = gpu
            .pinned_host
            .as_ref()
            .map_or(0, |buf| buf.as_ptr() as u64);
        let driver = gpu.executor.driver();
        driver
            .ctx_set_current(gpu.executor.context())
            .map_err(|err| EngineError::Gpu(format!("Block KV 복사 ctx 실패: {err}")))?;
        let near_layer_stride = (near_cells * cell_bytes) as u64;
        let far_layer_stride = (far_cells as usize * cell_bytes) as u64;
        let bounds_base = near_kv_bytes + swa_ring_bytes + drafter_ring_bytes + far_stage_bytes;
        let per_layer_bounds_bytes =
            u64::from(max_context / 64) * u64::from(num_kv_heads) * 272;
        let layer_bytes = len
            .checked_mul(cell_bytes)
            .ok_or_else(|| EngineError::InvalidConfig("Block KV 바이트 오버플로".into()))?;
        // 완성된 64토큰 블록 범위만 Exact-Bound 를 재빌드한다.
        let b_start = ((dst_start + 63) / 64) as u32;
        let b_end = (end / 64) as u32;
        let near_end = end.min(near_cells);
        let far_start = dst_start.max(near_cells);
        for g in 0..num_global {
            let src_layer = &entry.global_layers[g];
            if src_layer.len() < layer_bytes {
                return Err(EngineError::InvalidConfig(format!(
                    "Block KV 레이어 {g} 바이트 부족: {} < {layer_bytes}",
                    src_layer.len()
                )));
            }
            if dst_start < near_end {
                let dst_off = (dst_start - dst_start) * cell_bytes;
                let nbytes = (near_end - dst_start) * cell_bytes;
                let dst = kv_base
                    + (g as u64) * near_layer_stride
                    + (dst_start as u64) * (cell_bytes as u64);
                driver
                    .memcpy_h2d_async_at(dst, &src_layer[dst_off..dst_off + nbytes], gpu.session.stream())
                    .map_err(|err| {
                        EngineError::Gpu(format!("Block KV 레이어 {g} Near H2D 실패: {err}"))
                    })?;
            }
            if far_start < end {
                let Some(pinned) = gpu.pinned_host.as_mut() else {
                    return Err(EngineError::Gpu("Block KV Far Pinned 버퍼 누락".into()));
                };
                let src_off = (far_start - dst_start) * cell_bytes;
                let nbytes = (end - far_start) * cell_bytes;
                let dst_off = (g as u64 * far_layer_stride) as usize
                    + (far_start - near_cells) * cell_bytes;
                let host = pinned.as_mut_slice();
                if dst_off + nbytes > host.len() {
                    return Err(EngineError::Gpu("Block KV Far Pinned 범위 초과".into()));
                }
                host[dst_off..dst_off + nbytes]
                    .copy_from_slice(&src_layer[src_off..src_off + nbytes]);
            }
            if b_end > b_start && per_layer_bounds_bytes > 0 {
                let dst_near = kv_base + (g as u64) * near_layer_stride;
                let far_ptr = if far_layer_stride > 0 && pinned_base != 0 {
                    pinned_base + (g as u64) * far_layer_stride
                } else {
                    0
                };
                let bdst = kv_base + bounds_base + (g as u64) * per_layer_bounds_bytes;
                gpu.session
                    .update_global_block_bounds(
                        dst_near,
                        far_ptr,
                        bdst,
                        b_start,
                        b_end - b_start,
                        (near_cells / 64) as u32,
                        0,
                        num_kv_heads,
                        cell_bytes as u32,
                    )
                    .map_err(|err| {
                        EngineError::Gpu(format!("Block KV 레이어 {g} 바운드 갱신 실패: {err}"))
                    })?;
            }
        }
        state.committed_kv_len = end as u32;
        Ok(())
    }

    /// 정상 완료 요청의 committed 토큰열에서 `BlockKvStore` 블록들을 채운다.
    fn store_committed_blocks_to_block_kv(
        &mut self,
        committed_len: u32,
        tokens: &[u32],
    ) -> Result<()> {
        if !self.prefix_cache_enabled || !self.block_kv.enabled() {
            return Ok(());
        }
        let block_tokens = self.block_kv.block_tokens();
        let available = tokens.len().min(committed_len as usize);
        if available < block_tokens {
            return Ok(());
        }
        let layout = self.runtime.kv_layout();
        let (
            near_cells,
            far_cells,
            cell_bytes,
            near_kv_bytes,
            swa_ring_bytes,
            drafter_ring_bytes,
            far_stage_bytes,
            max_context,
        ) = (
            layout.near_cells,
            layout.far_cells,
            layout.cell_bytes,
            layout.near_kv_bytes,
            layout.swa_ring_bytes,
            layout.drafter_ring_bytes,
            layout.far_stage_bytes,
            layout.max_context,
        );
        if cell_bytes == 0 || far_stage_bytes != 0 {
            return Ok(());
        }
        let Self {
            block_kv,
            muse_gpu,
            tokenizer,
            ..
        } = self;
        let Some(gpu) = muse_gpu.as_deref_mut() else {
            return Ok(());
        };
        if !gpu.weights_loaded() {
            return Ok(());
        }
        let Some(kv_pool) = gpu.kv_pool.as_ref() else {
            return Ok(());
        };
        let kv_base = kv_pool.as_raw();
        let pinned_base = gpu.pinned_host.as_ref().map_or(0, |b| b.as_ptr() as u64);
        if pinned_base == 0 && far_cells > 0 {
            return Ok(());
        }
        let driver = gpu.executor.driver();
        if let Err(err) = driver.ctx_set_current(gpu.executor.context()) {
            return Err(EngineError::Gpu(format!("Block KV 저장 ctx 실패: {err}")));
        }
        let num_global = (MUSE_NUM_LAYERS / 4) as usize;
        let near_layer_stride = u64::from(near_cells) * cell_bytes;
        let far_layer_stride = u64::from(far_cells) * cell_bytes;
        // 예산에 맞는 저장 stride 선택(블록 토큰 길이는 block_tokens 유지).
        let est_entry_bytes = block_tokens
            .saturating_mul(cell_bytes as usize)
            .saturating_mul(num_global)
            .saturating_add(block_tokens * 4);
        let budget = block_kv.config().budget_bytes;
        let max_blocks = if est_entry_bytes > 0 {
            budget / est_entry_bytes
        } else {
            0
        };
        let stride = block_tokens;
        // 문서 블록 경계를 놓치지 않도록 1024토큰 청크로도 중첩 저장한다(스펙 허용 범위).
        let short_len = block_tokens.min(1024);
        let short_stride = if short_len >= 1024 && short_len < block_tokens {
            let est_short = short_len
                .saturating_mul(cell_bytes as usize)
                .saturating_mul(num_global)
                .saturating_add(short_len * 4);
            let max_short = if est_short > 0 {
                (budget / est_short).saturating_mul(3) / 5
            } else {
                0
            };
            let mut chosen = short_len;
            for cand in [256usize, 512, 1024, 2048] {
                if cand < short_len && short_len % cand == 0 {
                    let windows = (available - short_len) / cand + 1;
                    if windows <= max_short {
                        chosen = cand;
                        break;
                    }
                }
            }
            chosen
        } else {
            short_len
        };
        let mut start = 0usize;
        while start + block_tokens <= available {
            let slice_tokens = &tokens[start..start + block_tokens];
            let th = crate::block_kv_store::token_hash(slice_tokens);
            if !block_kv.contains_hash(th) {
                let end = start + block_tokens;
                let block_bytes = block_tokens * cell_bytes as usize;
                let mut layers = Vec::with_capacity(num_global);
                for g in 0..num_global {
                    let mut buf = vec![0u8; block_bytes];
                    let near_start = start.min(near_cells as usize);
                    let near_end = end.min(near_cells as usize);
                    if near_start < near_end {
                        let dst_off = (near_start - start) * cell_bytes as usize;
                        let nbytes = (near_end - near_start) * cell_bytes as usize;
                        let src = kv_base
                            + (g as u64) * near_layer_stride
                            + (near_start as u64) * cell_bytes;
                        driver
                            .memcpy_d2h_async_at(
                                &mut buf[dst_off..dst_off + nbytes],
                                src,
                                gpu.session.stream(),
                            )
                            .map_err(|err| {
                                EngineError::Gpu(format!(
                                    "Block KV 저장 레이어 {g} Near D2H 실패: {err}"
                                ))
                            })?;
                    }
                    let far_start = start.max(near_cells as usize);
                    if far_start < end {
                        let dst_off = (far_start - start) * cell_bytes as usize;
                        let nbytes = (end - far_start) * cell_bytes as usize;
                        let src_off = (g as u64 * far_layer_stride) as usize
                            + (far_start - near_cells as usize) * cell_bytes as usize;
                        let host = gpu
                            .pinned_host
                            .as_ref()
                            .ok_or_else(|| EngineError::Gpu("Block KV Far Pinned 누락".into()))?
                            .as_slice();
                        if src_off + nbytes > host.len() {
                            return Err(EngineError::Gpu("Block KV Far Pinned 범위 초과".into()));
                        }
                        buf[dst_off..dst_off + nbytes]
                            .copy_from_slice(&host[src_off..src_off + nbytes]);
                    }
                    layers.push(buf);
                }
                gpu.session.synchronize().map_err(|err| {
                    EngineError::Gpu(format!("Block KV 저장 스트림 동기화 실패: {err}"))
                })?;
                if !block_kv.insert_block(slice_tokens.to_vec(), layers) {
                    break;
                }
            }
            start += stride;
        }
        // 짧은(1024) 토큰 블록도 중첩 저장해 문서 경계 손실을 줄인다.
        if short_len >= 1024 && short_len < block_tokens {
            let mut s = 0usize;
            while s + short_len <= available {
                let slice_tokens = &tokens[s..s + short_len];
                let th = crate::block_kv_store::token_hash(slice_tokens);
                if !block_kv.contains_hash(th) {
                    let end = s + short_len;
                    let block_bytes = short_len * cell_bytes as usize;
                    let mut layers = Vec::with_capacity(num_global);
                    for g in 0..num_global {
                        let mut buf = vec![0u8; block_bytes];
                        let near_start = s.min(near_cells as usize);
                        let near_end = end.min(near_cells as usize);
                        if near_start < near_end {
                            let dst_off = (near_start - s) * cell_bytes as usize;
                            let nbytes = (near_end - near_start) * cell_bytes as usize;
                            let src = kv_base
                                + (g as u64) * near_layer_stride
                                + (near_start as u64) * cell_bytes;
                            driver
                                .memcpy_d2h_async_at(
                                    &mut buf[dst_off..dst_off + nbytes],
                                    src,
                                    gpu.session.stream(),
                                )
                                .map_err(|err| {
                                    EngineError::Gpu(format!(
                                        "Block KV 저장(short) 레이어 {g} D2H 실패: {err}"
                                    ))
                                })?;
                        }
                        let far_start = s.max(near_cells as usize);
                        if far_start < end {
                            let dst_off = (far_start - s) * cell_bytes as usize;
                            let nbytes = (end - far_start) * cell_bytes as usize;
                            let src_off = (g as u64 * far_layer_stride) as usize
                                + (far_start - near_cells as usize) * cell_bytes as usize;
                            let host = gpu
                                .pinned_host
                                .as_ref()
                                .ok_or_else(|| {
                                    EngineError::Gpu("Block KV Far Pinned 누락".into())
                                })?
                                .as_slice();
                            if src_off + nbytes > host.len() {
                                return Err(EngineError::Gpu(
                                    "Block KV Far Pinned 범위 초과".into(),
                                ));
                            }
                            buf[dst_off..dst_off + nbytes]
                                .copy_from_slice(&host[src_off..src_off + nbytes]);
                        }
                        layers.push(buf);
                    }
                    gpu.session.synchronize().map_err(|err| {
                        EngineError::Gpu(format!("Block KV 저장(short) 동기화 실패: {err}"))
                    })?;
                    if !block_kv.insert_block(slice_tokens.to_vec(), layers) {
                        break;
                    }
                }
                s += short_stride;
            }
        }
        let _ = (tokenizer, max_context, near_kv_bytes, swa_ring_bytes, drafter_ring_bytes, max_blocks);
        Ok(())
    }

    fn reset_model_session(&mut self) -> Result<()> {
        if let Some(gpu) = self.qwen4_gpu.as_deref_mut() {
            gpu.end_request();
        }
        if let Some(gpu) = self.hy41_gpu.as_deref_mut() {
            gpu.reset_session();
        }
        if let Some(gpu) = self.muse_gpu.as_deref_mut() {
            if let Some(df) = gpu.dflash.as_mut() {
                df.reset_session();
            }
        }
        match &mut self.runtime {
            ModelRuntime::Muse { state, .. } => {
                <MuseGlimmer as ModelArch>::reset_session(state)
            }
            ModelRuntime::Qwen4 { state, .. } => {
                <Qwen4Moe as ModelArch>::reset_session(state)
            }
            ModelRuntime::Hy41 { state, .. } => {
                <Hy41Flash as ModelArch>::reset_session(state)
            }
        }
    }

    /// 요청/세션 종료 시 스트림을 완전히 드레인한 뒤 KV 확정 길이와
    /// DFlash2 호스트 탭 캡처 상태를 초기화한다(정상·오류·취소 공통).
    fn finish_request_cleanup(&mut self) {
        // 비정상 요청은 1-슬롯 Prefix 캐시를 무조건 무효화한다.
        self.response_format = None;
        self.install_json_masker(None);
        self.cancel_flag = None;
        self.invalidate_prefix_cache();
        if let Some(gpu) = self.qwen4_gpu.as_deref_mut() {
            gpu.end_request();
        }
        // Hy41: 스트림만 비우고 KV·히스토리·재사용 체크포인트는 유지(다음 요청이 공통 접두로 재사용/초기화 판정).
        if let Some(gpu) = self.hy41_gpu.as_deref_mut() {
            gpu.end_request();
        }
        if let Some(gpu) = self.muse_gpu.as_deref_mut() {
            if let Err(err) = gpu.drain_streams() {
                eprintln!("[cancel-safe] cuStreamSynchronize 실패: {err}");
            }
            // 스트림 완료 후 호스트 측 상태를 깨끗이 초기화한다.
            gpu.precomputed_token = None;
            gpu.image_spans.clear();
            gpu.drafter.reset();
            if let Some(df) = gpu.dflash.as_mut() {
                df.reset_session();
            }
        }
        match &mut self.runtime {
            ModelRuntime::Muse { state, .. } => {
                if let Err(err) = <MuseGlimmer as ModelArch>::reset_session(state) {
                    eprintln!("[cancel-safe] Muse KV 세션 초기화 실패: {err}");
                }
            }
            ModelRuntime::Qwen4 { state, .. } => {
                if let Err(err) = <Qwen4Moe as ModelArch>::reset_session(state) {
                    eprintln!("[cancel-safe] Qwen4 KV 세션 초기화 실패: {err}");
                }
            }
            ModelRuntime::Hy41 { state, .. } => {
                if let Err(err) = <Hy41Flash as ModelArch>::reset_session(state) {
                    eprintln!("[cancel-safe] Hy41 KV 세션 초기화 실패: {err}");
                }
            }
        }
    }
}

/// 요청 백엔드와 GPU 가용성을 기준으로 실제 실행 백엔드를 확정한다.
fn select_backend(
    kind: ModelKind,
    requested: ExecutionBackend,
    cuda_ready: bool,
) -> ExecutionBackend {
    if kind == ModelKind::Muse && requested == ExecutionBackend::CudaSm86 && cuda_ready {
        ExecutionBackend::CudaSm86
    } else {
        ExecutionBackend::CpuSim
    }
}

/// CUDA 드라이버와 sm_86 cubin이 모두 가용한지 확인한다.
pub fn muse_gpu_available() -> bool {
    MuseGpuState::open().is_ok()
}

fn align_up_u64(value: u64, align: u64) -> std::result::Result<u64, String> {
    if align == 0 || !align.is_power_of_two() {
        return Err(format!("유효하지 않은 정렬 단위: {align}"));
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| "아레나 정렬 오버플로".to_string())
}

fn checked_add_u64(value: u64, add: u64, what: &str) -> std::result::Result<u64, String> {
    value
        .checked_add(add)
        .ok_or_else(|| format!("{what} 오버플로"))
}

fn checked_mul_u64(a: u64, b: u64, what: &str) -> std::result::Result<u64, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{what} 오버플로"))
}

/// Muse 실행 계획과 실제 가중치 매핑 크기로부터 `GenerationArena` 설정을 만든다.
/// 12GB 자동 산정(순수): 후보 (행, Near)마다 실제 아레나(KV 풀 + 스크래치) 바이트를 계획으로 계산해
/// `avail` 안에 드는 첫 조합과 그 계획을 돌려준다.
fn g12_fit_plan(
    meta: &MuseMeta,
    max_context: u32,
    avail: u64,
    user_rows: Option<u32>,
    user_near: Option<u32>,
) -> std::result::Result<(u32, u32, MusePlan), String> {
    use crate::models::muse_glimmer::plan::plan_muse_with_rows;
    let cfg = |near: u32| RuntimeConfig { max_context, kv_resident: near };
    let cost = |rows: u32, near: u32| -> u64 {
        plan_muse_with_rows(meta, &cfg(near), rows)
            .ok()
            .and_then(|p| muse_arena_config(0, &p).ok())
            .map_or(u64::MAX, |c| c.kv_pool_bytes.saturating_add(c.scratch_bytes))
    };
    let (rows, near) = ds_cuda::g12_auto_fit(avail, max_context, user_rows, user_near, cost);
    let plan = plan_muse_with_rows(meta, &cfg(near), rows)
        .map_err(|err| format!("12GB 자동 산정 계획 실패(행 {rows}, Near {near}): {err}"))?;
    Ok((rows, near, plan))
}

fn muse_arena_config(
    weights_bytes: u64,
    memory: &MusePlan,
) -> std::result::Result<ArenaConfig, String> {
    let kv_pool_bytes = checked_add_u64(
        checked_add_u64(
            checked_add_u64(
                checked_add_u64(memory.near_kv_bytes, memory.swa_ring_bytes, "KV 아레나")?,
                memory.drafter_ring_bytes,
                "KV 아레나",
            )?,
            memory.far_stage_bytes,
            "KV 아레나",
        )?,
        memory.global_bounds_bytes,
        "KV 아레나",
    )?;
    let pinned_host_bytes = checked_add_u64(
        memory.pinned_far_kv_bytes,
        memory.pinned_ring_bytes,
        "Pinned 아레나",
    )?;
    let scratch_base = align_up_u64(memory.window_scratch_bytes, DEVICE_ALIGN)?;
    let scratch_bytes = checked_add_u64(scratch_base, memory.workspace_bytes, "스크래치 아레나")?;
    Ok(ArenaConfig {
        weights_bytes,
        kv_pool_bytes,
        pinned_host_bytes,
        scratch_bytes,
        align: DEVICE_ALIGN,
    })
}

/// 아레나 각 영역의 디바이스/호스트 기준 포인터.
#[derive(Debug, Clone, Copy)]
struct MuseArenaBases {
    kv: u64,
    scratch: u64,
    pinned: u64,
}

/// 가중치 바인딩에 아레나 파생 런타임/투영 입출력 포인터를 결합한다.
///
/// 모든 오프셋은 로드 시 1회 계산된 `ArenaRegions`와 불변 치수로부터 산출되며,
/// 힙/GPU 동적 할당은 수행하지 않는다.
fn compose_layer_bindings(
    layer: u32,
    weight_binding: &MuseLayerBindings,
    regions: &ArenaRegions,
    bases: MuseArenaBases,
    plan: &MuseExecutionPlan,
) -> Result<MuseLayerBindings> {
    compose_layer_bindings_at(layer, 0, weight_binding, regions, bases, plan)
}

/// [`compose_layer_bindings`]의 스테이지 로컬 버전: KV/WindowKvScratch 오프셋을
/// `layer_start`(이 아레나가 맡는 첫 전역 층) 기준 로컬 인덱스로 잡는다.
/// 단일 GPU(`layer_start = 0`)는 기존 식(`layer / 4`, `layer - layer / 4`)과 동일하다.
fn compose_layer_bindings_at(
    layer: u32,
    layer_start: u32,
    weight_binding: &MuseLayerBindings,
    regions: &ArenaRegions,
    bases: MuseArenaBases,
    plan: &MuseExecutionPlan,
) -> Result<MuseLayerBindings> {
    let meta = &plan.meta;
    let rows = u64::from(meta.spec_verify_rows.max(ds_cuda::muse_scratch_rows()));
    let hidden = u64::from(meta.hidden_size);
    let intermediate = u64::from(meta.intermediate_size);
    // 실제 `.basalt` v2: Q 헤드 32 × 128 = 4096 (hidden 6656과 별개).
    let q_dim = u64::from(MUSE_NUM_Q_HEADS)
        .checked_mul(u64::from(meta.head_dim))
        .ok_or_else(|| EngineError::InvalidConfig("Muse Q 차원 오버플로".into()))?;
    let kv_dim = u64::from(meta.num_kv_heads)
        .checked_mul(u64::from(meta.head_dim))
        .ok_or_else(|| EngineError::InvalidConfig("Muse KV 차원 오버플로".into()))?;

    let mut cursor = align_up_u64(plan.memory.window_scratch_bytes, DEVICE_ALIGN)
        .map_err(EngineError::InvalidConfig)?;
    let mut take = |bytes: u64| -> Result<u64> {
        let offset = align_up_u64(cursor, DEVICE_ALIGN).map_err(EngineError::InvalidConfig)?;
        cursor = offset
            .checked_add(bytes)
            .ok_or_else(|| EngineError::InvalidConfig("Muse 활성화 오프셋 오버플로".into()))?;
        if cursor > regions.scratch.size {
            return Err(EngineError::InvalidConfig(format!(
                "Muse 활성화 영역이 스크래치 아레나 초과: 필요 {cursor} B > 예약 {} B",
                regions.scratch.size
            )));
        }
        Ok(offset)
    };

    let positions_off = take(rows * 4)?;
    let ancestor_off = take(rows * 4)?;
    let attn_norm_in_off = take(hidden * 4 * rows)?;
    let q_rope_in_off = take(q_dim * 4 * rows)?;
    let q_rope_out_off = take(q_dim * 4 * rows)?;
    let k_rope_in_off = take(kv_dim * 4 * rows)?;
    let k_rope_out_off = take(kv_dim * 4 * rows)?;
    let v_in_off = take(kv_dim * 4 * rows)?;
    let attn_gate_out_off = take(q_dim * 4 * rows)?;
    let attn_out_off = take(q_dim * 4 * rows)?;
    let ffn_norm_in_off = take(hidden * 4 * rows)?;
    let rope_table_off = take(64 * 8 * rows)?;

    // W8A8/FITQ cuBLAS 프리필 스크래치: INT8 가중치 + INT8 활성 + INT32 출력 2슬롯.
    let qgkv_rows = 2 * q_dim + 2 * kv_dim;
    let max_n = intermediate.max(qgkv_rows).max(hidden);
    let max_k = intermediate.max(hidden).max(q_dim);
    let m_cap = {
        let aligned = rows.checked_add(15).ok_or_else(|| {
            EngineError::InvalidConfig("Muse W8A8 M 패딩 오버플로".into())
        })?;
        aligned & !15
    };
    let mut w8a8_weight_elems = qgkv_rows
        .checked_mul(hidden)
        .ok_or_else(|| EngineError::InvalidConfig("Muse W8A8 QGKV 가중치 크기 오버플로".into()))?;
    for (label, elems) in [
        ("O", hidden.checked_mul(q_dim)),
        ("Gate/Up", intermediate.checked_mul(hidden)),
        ("Down", hidden.checked_mul(intermediate)),
    ] {
        let elems = elems.ok_or_else(|| {
            EngineError::InvalidConfig(format!("Muse W8A8 {label} 가중치 크기 오버플로"))
        })?;
        // 저-VRAM은 거대 FFN 가중치를 N 2분할로 디코드하므로 버퍼도 절반이면 된다.
        let (wn, wk) = if label == "Down" { (hidden, intermediate) } else { (intermediate, hidden) };
        let split = ds_cuda::weight_i8_n_split(wn as u64, wk as u64);
        let elems = if label == "O" { elems } else { elems / split };
        w8a8_weight_elems = w8a8_weight_elems.max(elems);
    }
    let w8a8_weight_i8_off = take(w8a8_weight_elems)?;
    let w8a8_weight_scale_off = take(max_n * 4)?;
    let w8a8_gate_weight_scale_off = take(intermediate * 4)?;
    let w8a8_up_weight_scale_off = take(intermediate * 4)?;
    let w8a8_act_i8_off = take(m_cap * max_k)?;
    let w8a8_act_scale_off = take(m_cap * 4)?;
    let w8a8_out_i32_off = take(m_cap * max_n * 4)?;
    let (out2_bytes, _) = ds_cuda::out2_layout(m_cap, max_n, intermediate, hidden);
    let w8a8_out2_i32_off = take(out2_bytes)?;
    // FITQ-only 엔진은 FFN 직결 커널과 고속 norm 융합을 쓰므로 중복 FP32/BF16 버퍼를
    // w8a8_out_i32/w8a8_out2_i32와 안전 공유해 M=4096에서도 VRAM 증가를 최소화한다.
    let (attn_norm_out_off, ffn_norm_q_off, gate_i32_off, up_i32_off, swiglu_out_off) = (
        w8a8_out_i32_off,
        w8a8_out_i32_off,
        w8a8_out_i32_off,
        w8a8_out2_i32_off,
        w8a8_out_i32_off,
    );
    let w8a8_workspace_off = take(MUSE_W8A8_WORKSPACE_BYTES)?;
    // FITQ-only 엔진은 레거시 NVFP4 W8A8 잔차 롤백 버퍼를 사용하지 않는다.
    let w8a8_residual_backup_off: Option<u64> = None;
    let attn_splitkv_scratch_off = take(ATTN_SPLITKV_SCRATCH_BYTES)?;

    let scratch_ptr = |offset: u64| -> Result<u64> {
        checked_add_u64(bases.scratch, offset, "스크래치 포인터").map_err(EngineError::InvalidConfig)
    };
    let kv_ptr = |offset: u64, bytes: u64, what: &str| -> Result<u64> {
        let end = checked_add_u64(offset, bytes, what)
            .map_err(EngineError::InvalidConfig)?;
        if end > regions.kv_pages.size {
            return Err(EngineError::InvalidConfig(format!(
                "Muse KV 아레나 범위 초과({what}): {end} B > {} B",
                regions.kv_pages.size
            )));
        }
        checked_add_u64(bases.kv, offset, "KV 포인터").map_err(EngineError::InvalidConfig)
    };
    let cell_bytes = plan.memory.kv_cell_bytes;
    if cell_bytes == 0 {
        return Err(EngineError::InvalidConfig("Muse KV 셀 바이트 0".into()));
    }
    // 3 SWA + 1 Global 패턴에서 각 종류별로 독립된 KV 이력을 유지한다.
    if layer >= MUSE_NUM_LAYERS || layer < layer_start {
        return Err(EngineError::InvalidConfig("Muse 레이어 범위 초과".into()));
    }
    let local = layer - layer_start;
    let globals_before = muse_pp::muse_globals_in(layer_start, layer);
    let global = matches!(MuseLayerPlan::from_index(layer).kind, ds_cuda::MuseLayerKind::GlobalNoPe);
    let global_idx = if global { u64::from(globals_before) } else { 0 };
    let swa_idx = if global { 0 } else { u64::from(local - globals_before) };
    let near_bytes = u64::from(plan.memory.near_cells) * cell_bytes;
    let ring_bytes = u64::from(meta.swa_window) * cell_bytes;
    let far_bytes = checked_mul_u64(u64::from(plan.memory.far_cells), cell_bytes, "Far KV")
        .map_err(EngineError::InvalidConfig)?;
    let near_kv_off = global_idx * near_bytes;
    let ring_base = plan.memory.near_kv_bytes;
    let swa_ring_off = ring_base + swa_idx * ring_bytes;
    let far_off = global_idx * far_bytes;
    if far_off + far_bytes > regions.pinned_host.size {
        return Err(EngineError::InvalidConfig("Muse Far KV 범위 초과".into()));
    }
    let far_stage_off = checked_add_u64(
        checked_add_u64(ring_base, plan.memory.swa_ring_bytes, "far stage")
            .map_err(EngineError::InvalidConfig)?,
        plan.memory.drafter_ring_bytes,
        "far stage",
    )
    .map_err(EngineError::InvalidConfig)?;
    let bounds_base = checked_add_u64(far_stage_off, plan.memory.far_stage_bytes, "global bounds")
        .map_err(EngineError::InvalidConfig)?;
    let per_layer_bounds_bytes =
        u64::from(plan.memory.max_context / 64) * u64::from(meta.num_kv_heads) * 272;
    let global_bounds_off = bounds_base + global_idx * per_layer_bounds_bytes;

    let mut bindings = *weight_binding;
    // 융합 `attn_qgkv` [Q|gate|K|V] 행 스택에서 Q/K/V 투영 포인터를 분리한다.
    let (qgkv, attn_gate) = if weight_binding.fitq_enabled {
        // FITQ 모드는 투영 가중치를 fitq_projs에 두므로 입출력 포인터만 사용한다.
        (
            [
                weight_binding.projections[MuseProjection::Q as usize],
                weight_binding.projections[MuseProjection::K as usize],
                weight_binding.projections[MuseProjection::V as usize],
            ],
            weight_binding.projections[MuseProjection::AttnGate as usize],
        )
    } else {
        let qgkv = qgkv_projection_bindings(
            &weight_binding.attn_qgkv,
            meta.hidden_size,
            q_dim as u32,
            kv_dim as u32,
        )
        .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;
        let attn_gate = qgkv_attn_gate_binding(
            &weight_binding.attn_qgkv,
            meta.hidden_size,
            q_dim as u32,
        )
        .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;
        (qgkv, attn_gate)
    };
    bindings.positions = scratch_ptr(positions_off)?;
    bindings.ancestor_mask = scratch_ptr(ancestor_off)?;
    bindings.attn_norm_in = scratch_ptr(attn_norm_in_off)?;
    bindings.attn_norm_out = scratch_ptr(attn_norm_out_off)?;
    bindings.q_rope_in = scratch_ptr(q_rope_in_off)?;
    bindings.q_rope_out = scratch_ptr(q_rope_out_off)?;
    bindings.k_rope_in = scratch_ptr(k_rope_in_off)?;
    bindings.k_rope_out = scratch_ptr(k_rope_out_off)?;
    bindings.v_in = scratch_ptr(v_in_off)?;
    bindings.attn_gate_out = scratch_ptr(attn_gate_out_off)?;
    bindings.attn_out = scratch_ptr(attn_out_off)?;
    bindings.ffn_norm_in = scratch_ptr(ffn_norm_in_off)?;
    bindings.ffn_norm_q = scratch_ptr(ffn_norm_q_off)?;
    bindings.rope_table = scratch_ptr(rope_table_off)?;
    bindings.gate_i32 = scratch_ptr(gate_i32_off)?;
    bindings.up_i32 = scratch_ptr(up_i32_off)?;
    bindings.swiglu_out = scratch_ptr(swiglu_out_off)?;
    bindings.w8a8_weight_i8 = scratch_ptr(w8a8_weight_i8_off)?;
    bindings.w8a8_weight_scale = scratch_ptr(w8a8_weight_scale_off)?;
    bindings.w8a8_gate_weight_scale = scratch_ptr(w8a8_gate_weight_scale_off)?;
    bindings.w8a8_up_weight_scale = scratch_ptr(w8a8_up_weight_scale_off)?;
    bindings.w8a8_act_i8 = scratch_ptr(w8a8_act_i8_off)?;
    bindings.w8a8_act_scale = scratch_ptr(w8a8_act_scale_off)?;
    bindings.w8a8_out_i32 = scratch_ptr(w8a8_out_i32_off)?;
    bindings.w8a8_out2_i32 = scratch_ptr(w8a8_out2_i32_off)?;
    bindings.w8a8_workspace = scratch_ptr(w8a8_workspace_off)?;
    bindings.w8a8_residual_backup = match w8a8_residual_backup_off {
        Some(off) => scratch_ptr(off)?,
        None => 0,
    };
    bindings.attn_bf16_scratch = 0;
    bindings.attn_splitkv_scratch = scratch_ptr(attn_splitkv_scratch_off)?;
    bindings.ctx = plan.memory.max_context;
    bindings.far_at = plan.memory.near_cells;
    bindings.kv_scratch = scratch_ptr(u64::from(local) * rows * cell_bytes)?;
    bindings.near_kv = kv_ptr(near_kv_off, near_bytes, "near KV")?;
    bindings.global_near = kv_ptr(near_kv_off, near_bytes, "global near KV")?;
    bindings.global_bounds = if global && per_layer_bounds_bytes > 0 {
        kv_ptr(global_bounds_off, per_layer_bounds_bytes, "global bounds")?
    } else {
        0
    };
    bindings.swa_ring = kv_ptr(swa_ring_off, ring_bytes, "SWA ring")?;
    bindings.far_host = if far_bytes == 0 {
        0
    } else {
        bases.pinned + far_off
    };
    if plan.memory.far_stage_bytes == 0 {
        // Zero-Copy Pinned Far KV: GPU 커널이 far_host를 직접 읽고 쓴다(VRAM 570+ MiB 절감).
        bindings.far_stage = bindings.far_host;
        bindings.far_kv = bindings.far_host;
    } else {
        let stage_ptr = kv_ptr(far_stage_off, plan.memory.far_stage_bytes, "far stage")?;
        bindings.far_stage = stage_ptr;
        bindings.far_kv = stage_ptr;
    }

    // M=1이면 64행 Q 공간의 앞부분에 [Q | gate | K | V]를 연속 기록한다.
    if (2 * q_dim + 2 * kv_dim) <= q_dim * rows {
        bindings.attn_qgkv.input = bindings.attn_norm_out;
        bindings.attn_qgkv.output = bindings.q_rope_in;
    }
    bindings.projections[MuseProjection::Q as usize] = qgkv[0];
    bindings.projections[MuseProjection::Q as usize].input = bindings.attn_norm_out;
    bindings.projections[MuseProjection::Q as usize].output = bindings.q_rope_in;
    bindings.projections[MuseProjection::K as usize] = qgkv[1];
    bindings.projections[MuseProjection::K as usize].input = bindings.attn_norm_out;
    bindings.projections[MuseProjection::K as usize].output = bindings.k_rope_in;
    bindings.projections[MuseProjection::V as usize] = qgkv[2];
    bindings.projections[MuseProjection::V as usize].input = bindings.attn_norm_out;
    bindings.projections[MuseProjection::V as usize].output = bindings.v_in;
    bindings.projections[MuseProjection::AttnGate as usize] = attn_gate;
    bindings.projections[MuseProjection::AttnGate as usize].input = bindings.attn_norm_out;
    bindings.projections[MuseProjection::AttnGate as usize].output = bindings.attn_gate_out;
    // Q 원본은 정규화 후 더 이상 읽지 않으므로 게이트의 BF16 출력으로 재사용한다.
    bindings.projections[MuseProjection::O as usize].input = bindings.q_rope_in;
    bindings.projections[MuseProjection::O as usize].output = bindings.ffn_norm_in;
    bindings.projections[MuseProjection::Gate as usize].input = bindings.ffn_norm_q;
    bindings.projections[MuseProjection::Gate as usize].output = bindings.gate_i32;
    bindings.projections[MuseProjection::Up as usize].input = bindings.ffn_norm_q;
    bindings.projections[MuseProjection::Up as usize].output = bindings.up_i32;
    bindings.projections[MuseProjection::Down as usize].input = bindings.swiglu_out;
    // Down-proj 결과는 post_ffw_norm을 거쳐 residual(attn_norm_in)에 더해진다.
    bindings.projections[MuseProjection::Down as usize].output = bindings.ffn_norm_in;
    bindings.scratch_base = bases.scratch;
    bindings.scratch_end = checked_add_u64(bases.scratch, regions.scratch.size, "스크래치 끝")
        .map_err(EngineError::InvalidConfig)?;
    bindings.kv_base = bases.kv;
    bindings.kv_end = checked_add_u64(bases.kv, regions.kv_pages.size, "KV 끝")
        .map_err(EngineError::InvalidConfig)?;
    bindings.pinned_base = bases.pinned;
    bindings.pinned_end = checked_add_u64(bases.pinned, regions.pinned_host.size, "Pinned 끝")
        .map_err(EngineError::InvalidConfig)?;
    Ok(bindings)
}

fn compose_muse_gpu_layer(
    gpu: &MuseGpuState,
    plan: &MuseExecutionPlan,
    layer: u32,
    regions: &ArenaRegions,
    bases: MuseArenaBases,
) -> Result<MuseLayerBindings> {
    let weight_binding = gpu
        .fitq
        .as_ref()
        .and_then(|fitq| fitq.layer(layer as usize))
        .ok_or_else(|| EngineError::Gpu(format!("FITQ 레이어 {layer} 가중치 바인딩 누락")))?;
    if let Some(batch) = &gpu.batch {
        let (regions, bases) = muse_batch::partition(batch.layout, *regions, bases, batch.active)?;
        return compose_layer_bindings(layer, weight_binding, &regions, bases, plan);
    }
    compose_layer_bindings(layer, weight_binding, regions, bases, plan)
}

/// DFlash2 프리필 5탭 누적 버퍼: Up c_i32(최대 2368행=180.4MiB)와 겹치지 않도록
/// w8a8_out2_i32(312MiB)의 182MiB 오프셋 후반부(130MiB=2048행×5탭)를 사용한다(추가 VRAM 0 B).
fn dflash_prefill_concat_buf(plan: &MuseExecutionPlan, bindings0: &MuseLayerBindings) -> u64 {
    let m = &plan.meta;
    let q_dim = u64::from(MUSE_NUM_Q_HEADS) * u64::from(m.head_dim);
    let kv_dim = u64::from(m.num_kv_heads) * u64::from(m.head_dim);
    let hidden = u64::from(m.hidden_size);
    let inter = u64::from(m.intermediate_size);
    let max_n = inter.max(2 * q_dim + 2 * kv_dim).max(hidden);
    let m_cap = (u64::from(m.spec_verify_rows.max(ds_cuda::muse_scratch_rows())) + 15) & !15;
    let (_, concat_off) = ds_cuda::out2_layout(m_cap, max_n, inter, hidden);
    bindings0.w8a8_out2_i32 + concat_off
}

/// 프리필 배치(소배치·대형배치 공용)의 타깃 5개 탭을 DFlash2 링 입력으로 수집한다.
fn capture_dflash_prefill_tap(
    gpu: &mut MuseGpuState,
    layer: u32,
    rows: u32,
    residual: u64,
    concat_buf: u64,
) {
    if !spec_decode_enabled() || rows == 0 {
        return;
    }
    let Some(tap_idx) = dflash_tap_index_for_layer(layer) else {
        return;
    };
    let MuseGpuState {
        dflash, session, ..
    } = gpu;
    if let Some(df) = dflash.as_mut() {
        if let Err(err) = df.capture_prefill_tap_into(session, tap_idx, residual, rows as usize, concat_buf) {
            eprintln!("[dflash-fallback] 프리필 탭 캡처 실패 layer={layer} rows={rows}: {err}");
        }
    }
}

/// 프리필 배치에서 수집한 5개 탭을 DFlash2 링에 무손실 커밋한다.
fn commit_dflash_prefill_rows(
    gpu: &mut MuseGpuState,
    start_pos: u32,
    rows: u32,
    concat_buf: u64,
) -> Result<()> {
    if !spec_decode_enabled() || rows == 0 {
        return Ok(());
    }
    let MuseGpuState {
        dflash, session, ..
    } = gpu;
    if let Some(df) = dflash.as_mut() {
        df.commit_prefill_rows_from(session, start_pos as i64, rows as usize, concat_buf)
            .map_err(|err| EngineError::Gpu(format!("DFlash 프리필 컨텍스트 커밋 실패: {err}")))?;
    }
    Ok(())
}

/// 타깃 52층 중 `target_layers`에서 캡처한 잔차를 DFlash2 드래프터 탭 버퍼로 복사한다.
fn capture_dflash_layer_tap(gpu: &mut MuseGpuState, layer: u32, rows: u32, residual: u64) {
    if !spec_decode_enabled() {
        return;
    }
    let rows_usize = rows as usize;
    if rows_usize == 0 {
        return;
    }
    let Some(tap_idx) = dflash_tap_index_for_layer(layer) else {
        return;
    };
    let MuseGpuState {
        dflash, session, ..
    } = gpu;
    if let Some(df) = dflash.as_mut() {
        if let Err(err) = df.capture_tap(session, tap_idx, residual, rows_usize) {
            eprintln!("[dflash-fallback] 탭 캡처 실패 layer={layer} rows={rows}: {err}");
        }
    }
}

/// 캡처된 탭을 드래프터 KV 링으로 커밋한다(캡처를 건너쀄 행은 내부에서 무시).
fn commit_dflash_rows(gpu: &mut MuseGpuState, start_pos: u32, rows: u32) -> Result<()> {
    if !spec_decode_enabled() {
        return Ok(());
    }
    let MuseGpuState {
        dflash, session, ..
    } = gpu;
    if let Some(df) = dflash.as_mut() {
        df.commit_rows(session, start_pos as i64, rows as usize)
            .map_err(|err| EngineError::Gpu(format!("DFlash 컨텍스트 커밋 실패: {err}")))?;
    }
    Ok(())
}

/// GPU 트리 검증 결과 버퍼의 비연속 경로 인덱스를 D2D Gather로 압축 커밋한다.
fn commit_dflash_rows_path_device(
    gpu: &mut MuseGpuState,
    start_pos: u32,
    path_len: usize,
    path_indices_dev: u64,
    source_rows: usize,
) -> Result<()> {
    if !spec_decode_enabled() {
        return Ok(());
    }
    let MuseGpuState {
        dflash, session, ..
    } = gpu;
    if let Some(df) = dflash.as_mut() {
        df.commit_rows_path_device(
            session,
            start_pos as i64,
            path_len,
            path_indices_dev,
            source_rows,
        )
            .map_err(|err| {
                EngineError::Gpu(format!("DFlash 트리 경로 GPU Gather 커밋 실패: {err}"))
            })?;
    }
    Ok(())
}

/// GPU DFlash2 5층 드래프터로 초안을 생성한다. 미적재/오류 시 `None`을 반환해
/// 호출자가 기존 bigram 폴백을 사용하도록 한다.
fn gpu_dflash_proposals(
    gpu: &mut MuseGpuState,
    anchor: u32,
    position: u32,
    max_drafts: usize,
    sampling: Option<DflashDraftSampling>,
) -> Option<ds_cuda::DflashDraftProposal> {
    let MuseGpuState {
        dflash,
        session,
        fitq,
        ..
    } = gpu;
    let df = dflash.as_mut()?;
    match df.draft(
        session,
        fitq.as_ref(),
        anchor,
        position,
        max_drafts,
        sampling,
    ) {
        Ok(proposal) if !proposal.tokens.is_empty() => Some(proposal),
        Ok(_) => None,
        Err(err) => {
            eprintln!("[dflash-fallback] 드래프터 순전파 실패, bigram 폴백: {err}");
            None
        }
    }
}

/// 검증 트리 최대 노드 수(`DS_VERIFY_TREE_SIZE`, 기본/상한 32).
fn verify_tree_size() -> usize {
    std::env::var("DS_VERIFY_TREE_SIZE")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|&n| n >= 2)
        .map(|n| n.min(MAX_TREE_NODES))
        .unwrap_or(MAX_TREE_NODES)
}

/// DFlash2 1회 포워드 후보·selector 호환성 점수에서 동적 M=32 DDTree를 구성한다.
fn build_engine_ddtree(
    root_token: u32,
    cands: &DflashTreeCandidates,
    max_nodes: usize,
) -> Option<DdTree> {
    let top_k = cands.top_k;
    if top_k == 0 || cands.depth_tokens.is_empty() {
        return None;
    }
    let depth_count = cands
        .depth_tokens
        .len()
        .min(cands.depth_logprobs.len())
        .min(crate::spec_decode::MAX_TREE_DEPTH as usize);
    let mut depth_sets = Vec::with_capacity(depth_count);
    for d in 0..depth_count {
        let toks = &cands.depth_tokens[d];
        let lps = &cands.depth_logprobs[d];
        let mut valid: Vec<(u32, f32)> = Vec::new();
        let mut max_lp = f32::NEG_INFINITY;
        for k in 0..top_k.min(toks.len()).min(lps.len()) {
            let tok = toks[k];
            let lp = lps[k];
            if tok < 0 || !lp.is_finite() {
                continue;
            }
            if lp > max_lp {
                max_lp = lp;
            }
            valid.push((tok as u32, lp));
        }
        let mut weights = Vec::with_capacity(valid.len());
        let mut sum = 0.0f32;
        for &(_, lp) in &valid {
            let w = (lp - max_lp).exp();
            weights.push(w);
            sum += w;
        }
        let candidates = valid
            .into_iter()
            .zip(weights)
            .map(|((token_id, logprob), w)| TreeCandidate {
                token_id,
                prob: if sum > 0.0 && sum.is_finite() {
                    w / sum
                } else {
                    1.0 / top_k as f32
                },
                logprob,
            })
            .collect();
        depth_sets.push(DepthCandidateSet { candidates });
    }
    if depth_sets.is_empty() {
        return None;
    }
    let compat = &cands.compat;
    let compat_stride = top_k + 1;
    let closure = |parent: &crate::spec_decode::DdTreeNode,
                   cand: &TreeCandidate,
                   child_depth: u32|
     -> f32 {
        let d = (child_depth.saturating_sub(1)) as usize;
        if d >= depth_count {
            return 0.0;
        }
        let child_idx = cands.depth_tokens[d]
            .iter()
            .position(|&t| t == cand.token_id as i32);
        let Some(child_idx) = child_idx else {
            return 0.0;
        };
        let p_idx = if child_depth <= 1 {
            top_k
        } else {
            cands.depth_tokens[d - 1]
                .iter()
                .position(|&t| t == parent.token_id as i32)
                .unwrap_or(top_k)
        };
        compat
            .get((d * compat_stride + p_idx) * top_k + child_idx)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
    };
    let tree = build_ddtree(root_token, &depth_sets, closure, max_nodes);
    if tree.validate() && tree.nodes.len() > 1 {
        Some(tree)
    } else {
        None
    }
}

/// CUDA Graph 토글: `DS_CUDA_GRAPH=0`이면 캡처/재생하지 않고 eager로 실행한다.
fn muse_cuda_graph_enabled() -> bool {
    std::env::var("DS_CUDA_GRAPH").ok().as_deref() != Some("0")
}

/// Near KV 구간의 `[position, position + rows)`가 경계 밖으로 넘치지 않는지.
fn near_kv_window_in_bounds(position: u32, near_cells: u32, rows: u32) -> bool {
    if near_cells == 0 || position >= near_cells {
        return false;
    }
    position
        .checked_add(rows)
        .is_some_and(|end| end <= near_cells)
}

/// Near KV 구간의 M=1 디코드 스텝이 그래프 캡처/재생 대상인지 판정한다.
pub fn muse_decode_graph_eligible(
    position: u32,
    near_cells: u32,
    rows: u32,
    far_needed: bool,
) -> bool {
    rows == 1 && !far_needed && near_kv_window_in_bounds(position, near_cells, rows)
}

/// Near KV 구간의 M=16 검증창이 전용 CUDA Graph 캡처/재생 대상인지 판정한다.
///
/// `position + rows > near_cells`(예: `pos + 16 > 32768`)이면 그래프 진입을
/// 차단해 즉시 Far KV/eager 경로로 폴백한다.
pub fn muse_verify_graph_eligible(
    position: u32,
    near_cells: u32,
    rows: u32,
    far_needed: bool,
) -> bool {
    rows == MUSE_VERIFY_GRAPH_ROWS
        && !far_needed
        && near_kv_window_in_bounds(position, near_cells, rows)
}

/// 프리필 시점의 링과 디코드 중 불변인 Global KV 앞부분을 한 슬롯으로 묶는다.
struct RamArchive {
    driver: &'static CudaDriver,
    context: usize,
    pinned: PinnedBuf<'static>,
    swa_bytes: usize,
    kv_base: u64,
    stride: u64,
    layer_bytes: usize,
    tokens: Vec<u32>,
    greedy_token: Option<u32>,
    dflash_range: Option<(i64, i64)>,
}

impl RamArchive {
    fn download(&mut self) -> ds_cuda::CudaResult<RamKvSlot> {
        self.driver.ctx_set_current(self.context as _)?;
        let stream = self.driver.stream_create(ds_cuda::CU_STREAM_NON_BLOCKING)?;
        let buf = self.pinned.as_mut_slice();
        let (swa, rings) = buf.split_at(self.swa_bytes);
        let swa = swa.to_vec();
        let dflash = self.dflash_range.map(|(ring_from, ring_end)| {
            let (k, v) = rings.split_at(rings.len() / 2);
            ds_cuda::DflashRingSnapshot {
                ring_k: k.to_vec(),
                ring_v: v.to_vec(),
                ring_from,
                ring_end,
            }
        });
        let mut layers = Vec::with_capacity((MUSE_NUM_LAYERS / 4) as usize);
        for g in 0..MUSE_NUM_LAYERS / 4 {
            let mut layer = Vec::with_capacity(self.layer_bytes);
            let base = self.kv_base + u64::from(g) * self.stride;
            while layer.len() < self.layer_bytes {
                let count = buf.len().min(self.layer_bytes - layer.len());
                self.driver.memcpy_d2h_async_at(
                    &mut buf[..count],
                    base + layer.len() as u64,
                    &stream,
                )?;
                stream.synchronize()?;
                layer.extend_from_slice(&buf[..count]);
            }
            layers.push(layer);
        }
        let len = self.tokens.len() as u32;
        let mut slot = RamKvSlot::new(
            std::mem::take(&mut self.tokens), len, layers, swa, dflash,
        );
        slot.greedy_token = self.greedy_token;
        Ok(slot)
    }
}

/// Near VRAM Direct Sparse 검증창 활성 여부(엔진 그래프 슬롯 선택용).
///
/// `try_launch_mma_attention`의 Near-Sparse 판정과 동일한 기준을 사용한다.
fn muse_near_sparse_window_enabled(
    position: u32,
    near_cells: u32,
    rows: u32,
    plan: &MuseExecutionPlan,
    bindings0: &MuseLayerBindings,
) -> bool {
    rows == MUSE_TREE_VERIFY_GRAPH_ROWS
        && ds_cuda::near_sparse_decode_eligible(
            position,
            near_cells,
            plan.memory.global_bounds_bytes > 0,
            bindings0.w8a8_out_i32 != 0,
        )
}

/// 디코드·트리 경로가 새로 완성한 64토큰 블록의 Exact-Bound 색인을 갱신한다.
///
/// M=1 AR 디코드(`kv_append_int8_kernel` 직접 기록)와 DDTree 비연속 경로 커밋은
/// `commit_batch_kv_rows`를 거치지 않으므로 완성 블록을 여기서 갱신해
/// 장기 디코드에서도 Near-Sparse 스크리닝이 손상되지 않게 한다.
fn update_muse_global_block_bounds_for_positions(
    gpu: &MuseGpuState,
    plan: &MuseExecutionPlan,
    regions: &ArenaRegions,
    bases: MuseArenaBases,
    start_pos: u32,
    rows: u32,
) -> Result<()> {
    update_global_block_bounds_with(
        &gpu.session,
        plan,
        0..gpu.stage0_layer_count(),
        |layer| compose_muse_gpu_layer(gpu, plan, layer, regions, bases),
        start_pos,
        rows,
    )
}

/// 층 범위 `layers`의 Global 층 64토큰 블록 바운드를 갱신한다(1장·PP 스테이지 공용).
fn update_global_block_bounds_with(
    session: &MuseGpuSession<'static>,
    plan: &MuseExecutionPlan,
    layers: std::ops::Range<u32>,
    compose: impl Fn(u32) -> Result<MuseLayerBindings>,
    start_pos: u32,
    rows: u32,
) -> Result<()> {
    if rows == 0 || plan.memory.global_bounds_bytes == 0 {
        return Ok(());
    }
    let b_start = start_pos / 64;
    let b_end = start_pos.saturating_add(rows) / 64;
    if b_end <= b_start {
        return Ok(());
    }
    let cell_bytes = u32::try_from(plan.memory.kv_cell_bytes)
        .map_err(|_| EngineError::InvalidConfig("Muse KV 셀 바이트 범위 초과".into()))?;
    for layer in layers {
        let layer_plan = MuseLayerPlan::from_index(layer);
        if !matches!(layer_plan.kind, ds_cuda::MuseLayerKind::GlobalNoPe) {
            continue;
        }
        let bindings = compose(layer)?;
        if bindings.global_bounds == 0 || bindings.global_near == 0 {
            continue;
        }
        session
            .update_global_block_bounds(
                bindings.global_near,
                bindings.far_host,
                bindings.global_bounds,
                b_start,
                b_end - b_start,
                bindings.far_at / 64,
                0,
                plan.meta.num_kv_heads,
                cell_bytes,
            )
            .map_err(|err| {
                EngineError::Gpu(format!("Muse Global 블록 바운드 갱신 실패: {err}"))
            })?;
    }
    Ok(())
}

/// 배치 프리필 적격 판정: 두 토큰 이상이고 배치를 허용한 경우에 사용한다.
pub fn muse_batch_prefill_eligible(remaining_tokens: usize, batch_enabled: bool) -> bool {
    batch_enabled && remaining_tokens >= MUSE_PREFILL_MIN_BATCH_TOKENS
}



fn push_online_verify(
    collector: &OnlineCollector,
    model_type: &str,
    config_sha: &str,
    step_counter: &mut u64,
    anchor: u32,
    drafts: &[u32],
    verified: &ds_core::VerifyResult,
    temperature: f32,
) {
    if !collector.is_enabled() {
        return;
    }
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let idx = *step_counter;
    *step_counter = step_counter.wrapping_add(1);
    let record = VerifyCollectRecord::new(
        model_type,
        config_sha,
        format!("step-{idx}"),
        idx,
        ts_ms,
        temperature,
        vec![anchor],
        drafts.to_vec(),
        verified.accepted_len as u32,
        if verified.accepted_len >= drafts.len() {
            drafts.len() as u32
        } else {
            verified.accepted_len as u32
        },
        verified.bonus_token,
    );
    let _ = collector.try_push(record);
}

/// 엔진 공용 임베딩 룩업(FITQ 호스트 임베딩 모드 분기 포함).
fn engine_embed_tokens(
    gpu: &MuseGpuState,
    token_ids: &[i32],
    token_ids_dev: &DeviceBuf<'_>,
    embed_packed: u64,
    embed_scales: u64,
    hidden_out: u64,
    vocab: u32,
    hidden: u32,
    embed_tensor_scale: f32,
) -> std::result::Result<(), ds_cuda::MuseExecError> {
    if gpu.fitq_host_embed {
        if let Some(fitq) = &gpu.fitq {
            let mut data = vec![0.0f32; token_ids.len() * hidden as usize];
            for (row, &tok) in token_ids.iter().enumerate() {
                if tok < 0 || tok >= 202_048 {
                    continue;
                }
                let row_dst = &mut data[row * hidden as usize..(row + 1) * hidden as usize];
                if fitq.read_embedding_host_row_f32(tok as u32, row_dst) {
                    let mut ss = 0.0f32;
                    for &x in row_dst.iter() {
                        ss = x.mul_add(x, ss);
                    }
                    // Muse normed embedding: 가중치 없는 RMSNorm(eps=1e-5).
                    let inv = 1.0f32 / (ss / hidden as f32 + 1e-5f32).sqrt();
                    for x in row_dst.iter_mut() {
                        *x *= inv;
                    }
                }
            }
            return gpu.session.upload_f32_rows(hidden_out, &data);
        }
    }
    gpu.session.embed_tokens(
        token_ids,
        token_ids_dev,
        embed_packed,
        embed_scales,
        hidden_out,
        vocab,
        hidden,
        embed_tensor_scale,
    )
}

/// 최종 norm·LM-head 가중치 포인터(1장 = 스테이지 0 FITQ, PP = 스테이지 1 FITQ).
#[derive(Debug, Clone, Copy)]
struct MuseHeadWeights {
    output_norm: u64,
    lm_head: u64,
    lm_head_scales: u64,
    lm_head_tensor_scale: f32,
}

/// 최종 norm → LM-head → GPU argmax / GPU Top-K·P 샘플 / 호스트 로짓 D2H 공용 헤드(1장·PP 스테이지 1 공용).
///
/// 반환: GPU가 확정한 다음 토큰(호스트 로짓 경로면 `None`). `label`은 오류 메시지 접두어.
#[allow(clippy::too_many_arguments)]
fn run_muse_head(
    session: &mut MuseGpuSession<'static>,
    logits_dev: Option<&DeviceBuf<'static>>,
    token_ids: Option<&DeviceBuf<'static>>,
    logits_host: &mut [f32],
    hidden_last: u64,
    norm_out: u64,
    eps: f32,
    head: MuseHeadWeights,
    hidden_dim: u32,
    sample_mode: GpuSampleMode,
    sampler_cfg: &SamplerConfig,
    step: u32,
    label: &str,
) -> Result<Option<u32>> {
    let vocab = MUSE_VOCAB_SIZE as u32;
    let sample_vocab = MUSE_LOGICAL_VOCAB_SIZE as u32;
    let logits_dev =
        logits_dev.ok_or_else(|| EngineError::Gpu("Muse 로짓 디바이스 버퍼 누락".into()))?;
    match sample_mode {
        GpuSampleMode::Argmax => session
            .final_norm_and_lm_head_argmax(
                hidden_last,
                head.output_norm,
                norm_out,
                head.lm_head,
                head.lm_head_scales,
                logits_dev,
                hidden_dim,
                vocab,
                sample_vocab,
                eps,
                head.lm_head_tensor_scale,
            )
            .map(Some)
            .map_err(|err| EngineError::Gpu(format!("{label} 최종 norm/LM-head argmax 실패: {err}"))),
        GpuSampleMode::Topkp => {
            let token_ids_dev = token_ids
                .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
            session
                .final_norm_and_lm_head_sample_topkp_single(
                    hidden_last,
                    head.output_norm,
                    norm_out,
                    head.lm_head,
                    head.lm_head_scales,
                    logits_dev,
                    token_ids_dev,
                    hidden_dim,
                    vocab,
                    sample_vocab,
                    eps,
                    head.lm_head_tensor_scale,
                    sampler_cfg.seed,
                    step,
                    sampler_cfg.top_k,
                    sampler_cfg.temperature,
                    sampler_cfg.top_p,
                    sampler_cfg.min_p,
                )
                .map(Some)
                .map_err(|err| {
                    EngineError::Gpu(format!("{label} 최종 norm/LM-head topkp 샘플 실패: {err}"))
                })
        }
        GpuSampleMode::Host => {
            let logits_len = MUSE_VOCAB_SIZE as usize;
            if logits_host.len() < logits_len {
                return Err(EngineError::Gpu("Muse 로짓 호스트 버퍼 부족".into()));
            }
            session
                .final_norm_and_lm_head(
                    hidden_last,
                    head.output_norm,
                    norm_out,
                    head.lm_head,
                    head.lm_head_scales,
                    logits_dev,
                    &mut logits_host[..logits_len],
                    hidden_dim,
                    vocab,
                    eps,
                    head.lm_head_tensor_scale,
                )
                .map(|_| None)
                .map_err(|err| EngineError::Gpu(format!("{label} 최종 norm/LM-head 실패: {err}")))
        }
    }
}

fn run_muse_gpu_prefill_batch(
    gpu: &mut MuseGpuState,
    plan: &MuseExecutionPlan,
    chunk_tokens: &[u32],
    start_pos: u32,
    last_batch: bool,
    capture_dflash: bool,
    sampler_cfg: &SamplerConfig,
) -> Result<()> {
    let rows = chunk_tokens.len();
    if rows < MUSE_PREFILL_MIN_BATCH_TOKENS || rows > MUSE_PREFILL_BATCH_ROWS as usize {
        return Err(EngineError::InvalidConfig(format!(
            "Muse 배치 프리필 행 수 오류: {rows}"
        )));
    }
    let rows_u32 = rows as u32;
    let end = (start_pos as u64)
        .checked_add(rows as u64)
        .ok_or_else(|| EngineError::InvalidConfig("배치 프리필 위치 오버플로".into()))?;
    if end > u64::from(plan.memory.max_context) {
        return Err(EngineError::InvalidConfig(format!(
            "배치 프리필 범위 {} > max_context {}",
            end, plan.memory.max_context
        )));
    }
    if !gpu.weights_loaded() {
        return Err(EngineError::Gpu("Muse VRAM 가중치 미적재".into()));
    }
    let regions = gpu
        .executor
        .arena()
        .regions()
        .ok_or_else(|| EngineError::Gpu("Muse 아레나 미할당".into()))?;
    let bases = MuseArenaBases {
        kv: gpu.kv_pool.as_ref().map_or(0, DeviceBuf::as_raw),
        scratch: gpu.scratch.as_ref().map_or(0, DeviceBuf::as_raw),
        pinned: gpu
            .pinned_host
            .as_ref()
            .map_or(0, |buf| buf.as_ptr() as u64),
    };
    let positions: [u32; MUSE_PREFILL_BATCH_ROWS as usize] =
        std::array::from_fn(|i| start_pos + i as u32);
    let bindings0 = compose_muse_gpu_layer(gpu, plan, 0, &regions, bases)?;
    gpu.session
        .write_step_positions(
            &positions[..rows],
            &[],
            &bindings0,
        )
        .map_err(|err| EngineError::Gpu(format!("Muse 배치 위치 H2D 실패: {err}")))?;

    let hidden_dim = plan.meta.hidden_size;
    let vocab = MUSE_VOCAB_SIZE as u32;
    let (
        embed_packed,
        embed_scales,
        embed_tensor_scale,
        output_norm_ptr,
        lm_head_ptr,
        lm_head_scales_ptr,
        lm_head_tensor_scale,
    ) = gpu
        .weight_params()
        .ok_or_else(|| EngineError::Gpu("Muse VRAM 가중치 미적재".into()))?;

    let mut token_ids = [0i32; MUSE_PREFILL_BATCH_ROWS as usize];
    for (slot, &token) in token_ids.iter_mut().zip(chunk_tokens.iter()) {
        *slot = token as i32;
    }
    {
        let token_ids_dev = gpu
            .token_ids
            .as_ref()
            .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
        engine_embed_tokens(
            gpu,
            &token_ids[..rows],
            token_ids_dev,
            embed_packed,
            embed_scales,
            bindings0.attn_norm_in,
            vocab,
            hidden_dim,
            embed_tensor_scale,
        )
        .map_err(|err| EngineError::Gpu(format!("Muse 배치 임베딩 룩업 실패: {err}")))?;
        overlay_image_embeds(gpu, start_pos, rows, bindings0.attn_norm_in, hidden_dim)
            .map_err(|err| EngineError::Gpu(format!("Muse 이미지 임베딩 덮어쓰기 실패: {err}")))?;
    }

    let cell_bytes = u32::try_from(plan.memory.kv_cell_bytes)
        .map_err(|_| EngineError::InvalidConfig("Muse KV 셀 바이트 범위 초과".into()))?;
    // PP면 스테이지 0은 층 [0..split)만 실행한다(단일 GPU = 52층 전체).
    let stage0_layers = gpu.stage0_layer_count();
    let mut layer_bindings = [bindings0; MUSE_NUM_LAYERS as usize];
    for layer in 1..stage0_layers {
        layer_bindings[layer as usize] = compose_muse_gpu_layer(gpu, plan, layer, &regions, bases)?;
    }
    // 프리필에서도 레이어 간 PostFfwNorm + 다음 층 AttnNorm을 단일 커널로 융합한다.
    gpu.session.link_fitq_graph_layers(&mut layer_bindings[..stage0_layers as usize]);
    let dflash_concat_buf = dflash_prefill_concat_buf(plan, &bindings0);
    let df_skip = rows.saturating_sub(2048);
    let df_rows_u32 = (rows - df_skip) as u32;
    let df_residual = bindings0.attn_norm_in + (df_skip as u64) * u64::from(hidden_dim) * 4;
    let df_start_pos = start_pos + df_skip as u32;
    for layer in 0..stage0_layers {
        let layer_plan = MuseLayerPlan::from_index(layer);
        let bindings = &layer_bindings[layer as usize];
        gpu.session
            .launch_prefill_layer_batch(
                layer_plan.kind,
                start_pos,
                rows_u32,
                bindings,
                cell_bytes,
            )
            .map_err(|err| {
                EngineError::Gpu(format!("Muse 배치 레이어 {layer} 실행 실패: {err}"))
            })?;
        if capture_dflash {
            capture_dflash_prefill_tap(
                gpu,
                layer,
                df_rows_u32,
                df_residual,
                dflash_concat_buf,
            );
        }
    }
    if capture_dflash {
        commit_dflash_prefill_rows(gpu, df_start_pos, df_rows_u32, dflash_concat_buf)?;
        // C4-P26-1: 5탭 BF16 concat(행 5·hidden·2 B)은 커밋이 같은 세션 스트림에서 다 읽었다 → dead scratch L2 discard.
        let concat_bytes = df_rows_u32 as usize * 5 * hidden_dim as usize * 2;
        gpu.session
            .l2_discard_dead(dflash_concat_buf, concat_bytes)
            .map_err(|err| EngineError::Gpu(format!("Muse 프리필 L2 discard 실패: {err}")))?;
    }

    let last_step = u32::try_from(end - 1)
        .map_err(|_| EngineError::InvalidConfig("배치 프리필 마지막 위치 범위 초과".into()))?;
    let sample_mode = head_sample_mode(gpu.json_host_logits, sampler_cfg);
    if gpu.pp_stage1.is_some() {
        // 2장 PP: 잔차를 스테이지 1로 넘겨 층 [split..52)과 (마지막 청크면) 헤드를 실행한다.
        let head = last_batch.then_some((sample_mode, sampler_cfg, last_step, "Muse 배치"));
        return muse_pp::pp_run_stage1(
            gpu,
            bindings0.attn_norm_in,
            rows_u32,
            muse_pp::Stage1Step::Prefill { start_pos },
            head,
        );
    }
    if !last_batch {
        return Ok(());
    }
    // 마지막 토큰 행의 은닉 상태에서 최종 norm → LM-head 로짓을 계산한다.
    let last_row_offset = (rows - 1) as u64 * u64::from(hidden_dim) * 4;
    let hidden_last = bindings0
        .attn_norm_in
        .checked_add(last_row_offset)
        .ok_or_else(|| EngineError::InvalidConfig("Muse 배치 마지막 행 포인터 오버플로".into()))?;
    let MuseGpuState {
        session,
        logits_dev,
        logits_host,
        precomputed_token,
        token_ids,
        ..
    } = gpu;
    *precomputed_token = run_muse_head(
        session,
        logits_dev.as_ref(),
        token_ids.as_ref(),
        logits_host,
        hidden_last,
        bindings0.attn_norm_out,
        bindings0.eps,
        MuseHeadWeights {
            output_norm: output_norm_ptr,
            lm_head: lm_head_ptr,
            lm_head_scales: lm_head_scales_ptr,
            lm_head_tensor_scale,
        },
        hidden_dim,
        sample_mode,
        sampler_cfg,
        last_step,
        "Muse 배치",
    )?;
    Ok(())
}

/// 1토큰 전체 실제 GPU 경로: 임베딩 룩업 → 52층 `launch_layer` → 최종 RMSNorm
/// → NVFP4 LM-head GEMV → FP32 로짓 D2H(선할당 `logits_host`).
///
/// Near KV M=1 스텝은 최초 1회 CUDA Graph로 캡처한 뒤, 매 스텝 고정 디바이스
/// `positions`/`token_ids`만 H2D 갱신하고 `cuGraphLaunch`로 재생한다.
/// `DS_CUDA_GRAPH=0`이거나 캡처/재생이 실패하면 기존 eager 경로로 폴백한다.
fn run_muse_gpu_token(
    gpu: &mut MuseGpuState,
    plan: &MuseExecutionPlan,
    token_id: u32,
    position: u32,
    debug_trace: bool,
    run_head: bool,
    sampler_cfg: &SamplerConfig,
) -> Result<()> {
    if !gpu.weights_loaded() {
        return Err(EngineError::Gpu("Muse VRAM 가중치 미적재".into()));
    }
    let sample_mode = if debug_trace {
        GpuSampleMode::Host
    } else {
        head_sample_mode(gpu.json_host_logits, sampler_cfg)
    };
    let regions = gpu
        .executor
        .arena()
        .regions()
        .ok_or_else(|| EngineError::Gpu("Muse 아레나 미할당".into()))?;
    let bases = MuseArenaBases {
        kv: gpu.kv_pool.as_ref().map_or(0, DeviceBuf::as_raw),
        scratch: gpu.scratch.as_ref().map_or(0, DeviceBuf::as_raw),
        pinned: gpu
            .pinned_host
            .as_ref()
            .map_or(0, |buf| buf.as_ptr() as u64),
    };
    let meta = StepMeta::single(position);
    let bindings0 = compose_muse_gpu_layer(gpu, plan, 0, &regions, bases)?;

    gpu.session
        .write_step_positions(
            &meta.pos[..1],
            &[],
            &bindings0,
        )
        .map_err(|err| EngineError::Gpu(format!("Muse GPU 위치 H2D 실패: {err}")))?;

    let hidden_dim = plan.meta.hidden_size;
    let vocab = MUSE_VOCAB_SIZE as u32;
    let sample_vocab = MUSE_LOGICAL_VOCAB_SIZE as u32;
    let (
        embed_packed,
        embed_scales,
        embed_tensor_scale,
        output_norm_ptr,
        lm_head_ptr,
        lm_head_scales_ptr,
        lm_head_tensor_scale,
    ) = gpu
        .weight_params()
        .ok_or_else(|| EngineError::Gpu("Muse VRAM 가중치 미적재".into()))?;

    let near_cells = bindings0.far_at;
    let far_needed = meta.max_pos >= near_cells
        || !near_kv_window_in_bounds(position, near_cells, meta.valid_rows);
    // M=1 AR 그래프도 장문 Near 구간에서는 Direct Sparse로 캡처한다.
    let want_sparse = ds_cuda::near_sparse_decode_eligible(
        position.saturating_add(1),
        near_cells,
        plan.memory.global_bounds_bytes > 0,
        bindings0.w8a8_out_i32 != 0,
    );
    let graph_eligible = run_head && !debug_trace
        && !in_image_span(gpu, position)
        && !gpu.fitq_host_embed
        && gpu.pp_stage1.is_none()
        && muse_cuda_graph_enabled()
        && !gpu.graph_capture_failed
        && muse_decode_graph_eligible(position, near_cells, meta.valid_rows, far_needed);
    if graph_eligible {
        // Dense ↔ Near-Sparse 모드 전환 시 기존 M=1 그래프를 1회 재캡처한다.
        if gpu.cuda_graph.is_some() && gpu.decode_graph_sparse != Some(want_sparse) {
            gpu.cuda_graph = None;
            gpu.decode_graph_taps = None;
            gpu.decode_graph_sparse = None;
            gpu.graph = GraphStateMachine::new();
        }
        {
            let token_ids_dev = gpu
                .token_ids
                .as_ref()
                .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
            gpu.session
                .upload_token_ids(&[token_id as i32], token_ids_dev)
                .map_err(|err| EngineError::Gpu(format!("Muse GPU 토큰 ID H2D 실패: {err}")))?;
        }

        if gpu.cuda_graph.is_none() {
            let mut layer_bindings = [bindings0; MUSE_NUM_LAYERS as usize];
            for layer in 1..MUSE_NUM_LAYERS {
                layer_bindings[layer as usize] =
                    compose_muse_gpu_layer(gpu, plan, layer, &regions, bases)?;
            }
            gpu.session.link_fitq_graph_layers(&mut layer_bindings);
            let capture_result = {
                let MuseGpuState {
                    session,
                    dflash,
                    token_ids,
                    logits_dev,
                    ..
                } = &mut *gpu;
                let session: &MuseGpuSession<'static> = session;
                let mut dflash_opt = if spec_decode_enabled() { dflash.as_mut() } else { None };
                let token_ids_dev = token_ids
                    .as_ref()
                    .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
                let logits_dev = logits_dev
                    .as_ref()
                    .ok_or_else(|| EngineError::Gpu("Muse 로짓 디바이스 버퍼 누락".into()))?;
                session.capture_graph(|session| {
                    session.embed_tokens_device(
                        1,
                        token_ids_dev,
                        embed_packed,
                        embed_scales,
                        bindings0.attn_norm_in,
                        vocab,
                        hidden_dim,
                        embed_tensor_scale,
                    )?;
                    for layer in 0..MUSE_NUM_LAYERS {
                        let layer_plan = MuseLayerPlan::from_index(layer);
                        session.launch_layer_graph_safe(
                            layer_plan.kind,
                            &meta,
                            &layer_bindings[layer as usize],
                        )?;
                        if let Some(df) = dflash_opt.as_deref_mut() {
                            if let Some(tap_idx) = dflash_tap_index_for_layer(layer) {
                                if let Err(err) = df.capture_tap(
                                    session,
                                    tap_idx,
                                    bindings0.attn_norm_in,
                                    1,
                                ) {
                                    eprintln!(
                                        "[dflash-fallback] 그래프 탭 캡처 실패 layer={layer}: {err}"
                                    );
                                }
                            }
                        }
                    }
                    session.enqueue_final_norm_and_lm_head_kernels(
                        bindings0.attn_norm_in,
                        output_norm_ptr,
                        bindings0.attn_norm_out,
                        lm_head_ptr,
                        lm_head_scales_ptr,
                        logits_dev,
                        hidden_dim,
                        vocab,
                        bindings0.eps,
                        lm_head_tensor_scale,
                    )?;
                    Ok(())
                })
            };
            match capture_result {
                Ok(exec) => {
                    let generation = gpu.executor.arena().generation();
                    if gpu.graph.capture(GraphBucket::M1, generation).is_ok() {
                        gpu.cuda_graph = Some(exec);
                        gpu.decode_graph_sparse = Some(want_sparse);
                        // 그래프 내부 D2D 탭 복사는 재생 시 디바이스에서만 수행되므로
                        // 캡처 시점의 호스트 캡처 상태를 스냅샷해 재생마다 복원한다.
                        gpu.decode_graph_taps = if spec_decode_enabled() { gpu.dflash.as_ref().map(|df| df.tap_capture_snapshot()) } else { None };
                        if want_sparse {
                            eprintln!(
                                "[near-sparse-graph] decode_sparse_graph captured position={}",
                                position
                            );
                        }
                    } else {
                        gpu.graph = GraphStateMachine::new();
                        gpu.decode_graph_taps = None;
                        gpu.decode_graph_sparse = None;
                        gpu.graph_capture_failed = true;
                    }
                }
                Err(_) => {
                    // 캡처 불가/실패: 이번 스텝과 이후 스텝은 eager로 안전 폴백한다.
                    gpu.decode_graph_taps = None;
                    gpu.decode_graph_sparse = None;
                    gpu.graph_capture_failed = true;
                }
            }
        }

        if gpu.cuda_graph.is_some() {
            let generation = gpu.executor.arena().generation();
            if gpu.graph.begin_replay(GraphBucket::M1, generation, &meta).is_ok() {
                let launch_result = (|| -> std::result::Result<(), String> {
                    let MuseGpuState {
                        session,
                        cuda_graph,
                        logits_dev,
                        logits_host,
                        precomputed_token,
                        token_ids,
                        ..
                    } = gpu;
                    let exec = cuda_graph
                        .as_ref()
                        .ok_or_else(|| "Muse CUDA Graph 핸들 누락".to_string())?;
                    session
                        .launch_graph(exec)
                        .map_err(|err| format!("Muse CUDA Graph 실행 실패: {err}"))?;
                    let logits_dev = logits_dev
                        .as_ref()
                        .ok_or_else(|| "Muse 로짓 디바이스 버퍼 누락".to_string())?;
                    match sample_mode {
                        GpuSampleMode::Argmax => {
                            session
                                .enqueue_fitq_m1_argmax_reduce_if_ready(logits_dev, sample_vocab)
                                .map_err(|err| format!("Muse GPU argmax 커널 실패: {err}"))?;
                            let token_id = session
                                .read_argmax_token_and_sync()
                                .map_err(|err| format!("Muse GPU argmax D2H 실패: {err}"))?;
                            *precomputed_token = Some(token_id);
                        }
                        GpuSampleMode::Topkp => {
                            let token_ids_dev = token_ids.as_ref().ok_or_else(|| {
                                "Muse 토큰 ID 디바이스 버퍼 누락".to_string()
                            })?;
                            session
                                .upload_sample_params(
                                    sampler_cfg.seed,
                                    position,
                                    sampler_cfg.top_k,
                                    sampler_cfg.temperature,
                                    sampler_cfg.top_p,
                                    sampler_cfg.min_p,
                                    false,
                                )
                                .map_err(|err| {
                                    format!("Muse GPU 샘플 파라미터 H2D 실패: {err}")
                                })?;
                            session
                                .enqueue_topkp_sample_verify_kernel(
                                    logits_dev,
                                    token_ids_dev,
                                    1,
                                    vocab,
                                    sample_vocab,
                                    0,
                                )
                                .map_err(|err| {
                                    format!("Muse GPU topkp 샘플 커널 실패: {err}")
                                })?;
                            let (tokens, _accepted) = session
                                .read_topkp_sample_and_sync(1)
                                .map_err(|err| {
                                    format!("Muse GPU topkp D2H 실패: {err}")
                                })?;
                            let token_id = tokens.first().copied().ok_or_else(|| {
                                "Muse GPU topkp 토큰 결과 누락".to_string()
                            })?;
                            *precomputed_token = Some(token_id);
                        }
                        GpuSampleMode::Host => {
                            let logits_len = MUSE_VOCAB_SIZE as usize;
                            if logits_host.len() < logits_len {
                                return Err("Muse 로짓 호스트 버퍼 부족".into());
                            }
                            session
                                .copy_logits_d2h_and_sync(
                                    logits_dev,
                                    &mut logits_host[..logits_len],
                                    vocab,
                                )
                                .map_err(|err| format!("Muse GPU 로짓 D2H 실패: {err}"))?;
                            *precomputed_token = None;
                        }
                    }
                    Ok(())
                })();
                match launch_result {
                    Ok(()) => {
                        let _ = gpu.graph.finish_replay(generation, GraphBucket::M1);
                        if let (Some((rows, mask)), Some(df)) =
                            (gpu.decode_graph_taps, gpu.dflash.as_mut())
                        {
                            df.mark_taps_captured(rows, mask);
                        }
                        if want_sparse && gpu.graph.status().replay_count == 1 {
                            eprintln!(
                                "[near-sparse-graph] decode_sparse_graph replayed position={}",
                                position
                            );
                        }
                        commit_dflash_rows(gpu, position, 1)?;
                        update_muse_global_block_bounds_for_positions(
                            gpu,
                            plan,
                            &regions,
                            bases,
                            position,
                            1,
                        )?;
                        return Ok(());
                    }
                    Err(_) => {
                        let _ = gpu.graph.finish_replay(generation, GraphBucket::M1);
                        gpu.cuda_graph = None;
                        gpu.decode_graph_taps = None;
                        gpu.decode_graph_sparse = None;
                        gpu.graph_capture_failed = true;
                    }
                }
            } else {
                // 세대/상태 불일치 시 그래프를 폐기하고 eager로 폴백한다.
                gpu.cuda_graph = None;
                gpu.decode_graph_taps = None;
                gpu.decode_graph_sparse = None;
                gpu.graph = GraphStateMachine::new();
            }
        }
    }

    {
        let token_ids_dev = gpu
            .token_ids
            .as_ref()
            .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
        engine_embed_tokens(
            gpu,
            &[token_id as i32],
            token_ids_dev,
            embed_packed,
            embed_scales,
            bindings0.attn_norm_in,
            vocab,
            hidden_dim,
            embed_tensor_scale,
        )
        .map_err(|err| EngineError::Gpu(format!("Muse GPU 임베딩 룩업 실패: {err}")))?;
        overlay_image_embeds(gpu, position, 1, bindings0.attn_norm_in, hidden_dim)
            .map_err(|err| EngineError::Gpu(format!("Muse 이미지 임베딩 덮어쓰기 실패: {err}")))?;
    }
    if debug_trace {
        let stats = gpu
            .session
            .debug_activation_stats(true, bindings0.attn_norm_in, hidden_dim)
            .map_err(|err| EngineError::Gpu(format!("Muse 디버그 임베딩 통계 실패: {err}")))?;
        eprintln!("{}", stats.format_line("after_embed"));
    }

    for layer in 0..gpu.stage0_layer_count() {
        let layer_plan = MuseLayerPlan::from_index(layer);
        let bindings = if layer == 0 {
            bindings0
        } else {
            compose_muse_gpu_layer(gpu, plan, layer, &regions, bases)?
        };
        gpu.session
            .launch_layer(layer_plan.kind, &meta, &bindings)
            .map_err(|err| {
                EngineError::Gpu(format!("Muse 레이어 {layer} launch_layer 실패: {err}"))
            })?;
        capture_dflash_layer_tap(gpu, layer, 1, bindings0.attn_norm_in);
        if debug_trace && layer == 0 {
            let stats = gpu
                .session
                .debug_activation_stats(true, bindings0.attn_norm_in, hidden_dim)
                .map_err(|err| {
                    EngineError::Gpu(format!("Muse 디버그 레이어0 통계 실패: {err}"))
                })?;
            eprintln!("{}", stats.format_line("after_layer0"));
        }
    }
    if debug_trace {
        let stats = gpu
            .session
            .debug_activation_stats(true, bindings0.attn_norm_in, hidden_dim)
            .map_err(|err| EngineError::Gpu(format!("Muse 디버그 레이어51 통계 실패: {err}")))?;
        eprintln!("{}", stats.format_line("after_layer51"));
    }
    commit_dflash_rows(gpu, position, 1)?;
    update_muse_global_block_bounds_for_positions(gpu, plan, &regions, bases, position, 1)?;
    if gpu.pp_stage1.is_some() {
        // 2장 PP: 잔차(20 KB)를 스테이지 1로 넘겨 층 [split..52) + 헤드를 실행한다.
        let head = run_head.then(|| (sample_mode, sampler_cfg, position, "Muse GPU"));
        return muse_pp::pp_run_stage1(
            gpu,
            bindings0.attn_norm_in,
            1,
            muse_pp::Stage1Step::Decode { meta: &meta },
            head,
        );
    }
    if !run_head { return Ok(()); }

    let MuseGpuState {
        session,
        logits_dev,
        logits_host,
        precomputed_token,
        token_ids,
        ..
    } = gpu;
    *precomputed_token = run_muse_head(
        session,
        logits_dev.as_ref(),
        token_ids.as_ref(),
        logits_host,
        bindings0.attn_norm_in,
        bindings0.attn_norm_out,
        bindings0.eps,
        MuseHeadWeights {
            output_norm: output_norm_ptr,
            lm_head: lm_head_ptr,
            lm_head_scales: lm_head_scales_ptr,
            lm_head_tensor_scale,
        },
        hidden_dim,
        sample_mode,
        sampler_cfg,
        position,
        "Muse GPU",
    )?;
    if debug_trace {
        let stats = gpu
            .session
            .debug_activation_stats(false, bindings0.attn_norm_out, hidden_dim)
            .map_err(|err| EngineError::Gpu(format!("Muse 디버그 최종 norm 통계 실패: {err}")))?;
        eprintln!("{}", stats.format_line("after_final_norm"));
    }
    Ok(())
}

/// Muse DFlash 투기적 검증 창(`루트 1 + 초안 K`, `M=K+1 <= 17`)을 1회 배치로 실행한다.
///
/// - 고정 `StepMeta::tree_verify`와 선할당 `WindowKvScratch`만 사용한다.
/// - greedy 검증은 배치 `argmax_f32_kernel`로 행별 토큰 ID만 계산해
///   `rows * 4B`(M=16이면 64B) Pinned D2H만 수행한다(13MB 로짓 D2H 제거).
/// `temp > 0`(공식 `top_k<=64`, `0<top_p<=1`, `0<=min_p<=1`) 검증은 GPU Top-K/Top-P +
///   거절 샘플링 커널로 68B Pinned D2H만 수행한다(13MB 로짓 D2H 제거).
/// - Near KV + `rows == 16`인 검증창은 `embed_tokens(16) → 52층 mma_m16 →
///   output_norm → lm_head(mma_m16) → argmax/topkp 샘플(16)` 전체를 세션의
///   전용 CUDA Graph 슬롯으로 캡처/재생한다(`DS_CUDA_GRAPH=0`이면 eager 폴백).
///   RNG seed/step 및 샘플 설정은 선할당 20B 디바이스 버퍼로 H2D 갱신해
///   그래프 재캡처 없이 재생한다.
/// - 거절 초안 행은 스크래치에만 존재하며 커밋하지 않는다(롤백 복사 0회).
/// - 수락 행(`루트 + accepted`)만 각 레이어 확정 KV로 커밋한다.
fn run_muse_gpu_spec_window(
    gpu: &mut MuseGpuState,
    plan: &MuseExecutionPlan,
    position: u32,
    root_token: u32,
    drafts: &[u32],
    verifier: &SpeculativeVerifier,
    draft_q_valid: bool,
) -> Result<Option<ds_core::VerifyResult>> {
    if !gpu.weights_loaded() {
        return Err(EngineError::Gpu("Muse VRAM 가중치 미적재".into()));
    }
    let k = drafts.len();
    if k == 0 || k > MAX_STEP_ROWS - 1 {
        return Err(EngineError::InvalidConfig(format!(
            "투기적 초안 수 오류: {k} (1..={})",
            MAX_STEP_ROWS - 1
        )));
    }
    let rows = (k + 1) as u32;
    let meta = StepMeta::try_tree_verify(position, k as u32)
        .map_err(|err| EngineError::Gpu(format!("Muse 검증 StepMeta 실패: {err}")))?;
    if u64::from(meta.max_pos) >= u64::from(plan.memory.max_context) {
        return Err(EngineError::InvalidConfig(format!(
            "Muse 검증 위치 {} >= max_context {}",
            meta.max_pos, plan.memory.max_context
        )));
    }
    let regions = gpu
        .executor
        .arena()
        .regions()
        .ok_or_else(|| EngineError::Gpu("Muse 아레나 미할당".into()))?;
    let bases = MuseArenaBases {
        kv: gpu.kv_pool.as_ref().map_or(0, DeviceBuf::as_raw),
        scratch: gpu.scratch.as_ref().map_or(0, DeviceBuf::as_raw),
        pinned: gpu
            .pinned_host
            .as_ref()
            .map_or(0, |buf| buf.as_ptr() as u64),
    };
    let bindings0 = compose_muse_gpu_layer(gpu, plan, 0, &regions, bases)?;
    gpu.session
        .write_step_positions(
            &meta.pos[..rows as usize],
            &meta.tree_mask[..rows as usize],
            &bindings0,
        )
        .map_err(|err| EngineError::Gpu(format!("Muse 검증 위치 H2D 실패: {err}")))?;

    let hidden_dim = plan.meta.hidden_size;
    let vocab = MUSE_VOCAB_SIZE as u32;
    let sample_vocab = MUSE_LOGICAL_VOCAB_SIZE as u32;
    let (
        embed_packed,
        embed_scales,
        embed_tensor_scale,
        output_norm_ptr,
        lm_head_ptr,
        lm_head_scales_ptr,
        lm_head_tensor_scale,
    ) = gpu
        .weight_params()
        .ok_or_else(|| EngineError::Gpu("Muse VRAM 가중치 미적재".into()))?;

    let mut token_ids = [0i32; MAX_STEP_ROWS];
    token_ids[0] = root_token as i32;
    for (slot, &token) in token_ids[1..].iter_mut().zip(drafts.iter()) {
        *slot = token as i32;
    }

    // greedy 검증은 GPU 배치 argmax + rows*4B Pinned D2H를 사용한다.
    // temp > 0은 공식 권장 범위에서 GPU Top-K/Top-P+거절 샘플링(68B Pinned D2H)을
    // 사용하고, DS_DEBUG_LOGITS/범위 밖 조건은 기존 전체 로짓 D2H로 폴백한다.
    let greedy_argmax = verifier.config.is_greedy() && !debug_logits_env_enabled();
    let topkp_sampling = !verifier.config.is_greedy()
        && gpu_topkp_sampling_supported(&verifier.config)
        && !debug_logits_env_enabled();
    let gpu_verify_fast = greedy_argmax || topkp_sampling;
    let near_cells = bindings0.far_at;
    let far_needed = meta.max_pos >= near_cells
        || !near_kv_window_in_bounds(position, near_cells, rows);
    // Near VRAM Direct Sparse는 장문(> threshold) 구간에서 별도 그래프 슬롯을 쓴다.
    // 짧은 문맥은 기존 Dense `verify_graph` 슬롯을 100% 그대로 재생한다.
    let sparse_slot = usize::from(muse_near_sparse_window_enabled(
        position,
        near_cells,
        rows,
        plan,
        &bindings0,
    ));
    let verify_graph_eligible = gpu_verify_fast
        && !gpu.fitq_host_embed
        && muse_cuda_graph_enabled()
        && !gpu.verify_graph_capture_failed[sparse_slot]
        && muse_verify_graph_eligible(position, near_cells, rows, far_needed);
    if verify_graph_eligible && gpu.verify_graph_topkp[sparse_slot] != Some(topkp_sampling) {
        // argmax 검증 그래프와 topkp 샘플링 그래프는 커널이 다르므로 모드 전환 시
        // 해당 그래프 슬롯만 비우고 한 번만 새로 캡처한다.
        gpu.session.clear_verify_graph_slot(sparse_slot != 0);
        gpu.verify_graph_state[sparse_slot] = GraphStateMachine::new();
        gpu.verify_graph_taps[sparse_slot] = None;
        gpu.verify_graph_topkp[sparse_slot] = Some(topkp_sampling);
    }

    let draft_q_ptr = gpu
        .dflash
        .as_ref()
        .map_or(0, |df| df.q_pairs_ptr());
    let mut graph_verified: Option<ds_core::VerifyResult> = None;
    if verify_graph_eligible {
        {
            let token_ids_dev = gpu
                .token_ids
                .as_ref()
                .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
            gpu.session
                .upload_token_ids(&token_ids[..rows as usize], token_ids_dev)
                .map_err(|err| {
                    EngineError::Gpu(format!("Muse 검증 토큰 ID H2D 실패: {err}"))
                })?;
        }

        if !gpu.session.has_verify_graph_slot(sparse_slot != 0) {
            let mut layer_bindings = [bindings0; MUSE_NUM_LAYERS as usize];
            for layer in 1..MUSE_NUM_LAYERS {
                layer_bindings[layer as usize] =
                    compose_muse_gpu_layer(gpu, plan, layer, &regions, bases)?;
            }
            gpu.session.link_fitq_graph_layers(&mut layer_bindings);
            let capture_result = {
                let MuseGpuState {
                    session,
                    dflash,
                    token_ids,
                    logits_dev,
                    ..
                } = &mut *gpu;
                let token_ids_dev = token_ids
                    .as_ref()
                    .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
                let logits_dev = logits_dev
                    .as_ref()
                    .ok_or_else(|| EngineError::Gpu("Muse 로짓 디바이스 버퍼 누락".into()))?;
                let mut dflash_opt = if spec_decode_enabled() { dflash.as_mut() } else { None };
                session.capture_verify_graph_slot(sparse_slot != 0, |session| {
                    session.embed_tokens_device(
                        rows as usize,
                        token_ids_dev,
                        embed_packed,
                        embed_scales,
                        bindings0.attn_norm_in,
                        vocab,
                        hidden_dim,
                        embed_tensor_scale,
                    )?;
                    for layer in 0..MUSE_NUM_LAYERS {
                        let layer_plan = MuseLayerPlan::from_index(layer);
                        session.launch_layer_graph_safe(
                            layer_plan.kind,
                            &meta,
                            &layer_bindings[layer as usize],
                        )?;
                        if let Some(df) = dflash_opt.as_deref_mut() {
                            if let Some(tap_idx) = dflash_tap_index_for_layer(layer) {
                                if let Err(err) = df.capture_tap(
                                    session,
                                    tap_idx,
                                    bindings0.attn_norm_in,
                                    rows as usize,
                                ) {
                                    eprintln!(
                                        "[dflash-fallback] 검증 그래프 탭 캡처 실패 layer={layer}: {err}"
                                    );
                                }
                            }
                        }
                    }
                    if greedy_argmax {
                        session.enqueue_fitq_final_lm_head_argmax_fused(
                            bindings0.attn_norm_in,
                            output_norm_ptr,
                            bindings0.attn_norm_out,
                            logits_dev,
                            rows,
                            hidden_dim,
                            vocab,
                            sample_vocab,
                            bindings0.eps,
                        )?;
                    } else {
                        session.enqueue_final_norm_and_lm_head_batch_kernels(
                            bindings0.attn_norm_in,
                            output_norm_ptr,
                            bindings0.attn_norm_out,
                            lm_head_ptr,
                            lm_head_scales_ptr,
                            logits_dev,
                            rows,
                            hidden_dim,
                            vocab,
                            bindings0.eps,
                            lm_head_tensor_scale,
                        )?;
                        session.enqueue_topkp_sample_verify_kernel(
                            logits_dev,
                            token_ids_dev,
                            rows,
                            vocab,
                            sample_vocab,
                            draft_q_ptr,
                        )?;
                    }
                    Ok(())
                })
            };
            match capture_result {
                Ok(()) => {
                    let generation = gpu.executor.arena().generation();
                    if gpu.verify_graph_state[sparse_slot]
                        .capture(GraphBucket::M17, generation)
                        .is_err()
                    {
                        gpu.verify_graph_state[sparse_slot] = GraphStateMachine::new();
                        gpu.verify_graph_taps[sparse_slot] = None;
                        gpu.session.clear_verify_graph_slot(sparse_slot != 0);
                        gpu.verify_graph_capture_failed[sparse_slot] = true;
                    } else {
                        // 그래프 내부 D2D 탭 복사는 재생 시 디바이스에서만 수행되므로
                        // 캡처 시점의 호스트 캡처 상태를 스냅샷해 재생마다 복원한다.
                        gpu.verify_graph_taps[sparse_slot] = if spec_decode_enabled() {
                            gpu.dflash.as_ref().map(|df| df.tap_capture_snapshot())
                        } else { None };
                        if sparse_slot != 0 {
                            eprintln!(
                                "[near-sparse-graph] verify_sparse_graph captured position={} rows={}",
                                position, rows
                            );
                        }
                    }
                }
                Err(err) => {
                    eprintln!(
                        "[cuda-graph-fallback] Muse 검증창 그래프 캡처 실패, eager 폴백: {err}"
                    );
                    gpu.verify_graph_taps[sparse_slot] = None;
                    gpu.session.clear_verify_graph_slot(sparse_slot != 0);
                    gpu.verify_graph_state[sparse_slot] = GraphStateMachine::new();
                    gpu.verify_graph_capture_failed[sparse_slot] = true;
                }
            }
        }

        if gpu.session.has_verify_graph_slot(sparse_slot != 0) {
            let generation = gpu.executor.arena().generation();
            if gpu.verify_graph_state[sparse_slot]
                .begin_replay(GraphBucket::M17, generation, &meta)
                .is_ok()
            {
                if topkp_sampling {
                    // 그래프 내부 샘플링 커널이 최신 seed/step/설정을 읽도록
                    // 재생 직전에 선할당 20B 디바이스 버퍼만 H2D 갱신한다.
                    gpu.session
                        .upload_sample_params(
                            verifier.config.seed,
                            position,
                            verifier.config.top_k,
                            verifier.config.temperature,
                            verifier.config.top_p,
                            verifier.config.min_p,
                            draft_q_valid,
                        )
                        .map_err(|err| {
                            EngineError::Gpu(format!(
                                "Muse 검증 그래프 샘플 파라미터 H2D 실패: {err}"
                            ))
                        })?;
                }
                let launch_result = (|| -> std::result::Result<ds_core::VerifyResult, String> {
                    gpu.session
                        .launch_verify_graph_slot(sparse_slot != 0)
                        .map_err(|err| format!("Muse 검증 CUDA Graph 실행 실패: {err}"))?;
                    if greedy_argmax {
                        let ids = gpu
                            .session
                            .read_argmax_tokens_and_sync(rows)
                            .map_err(|err| format!("Muse 검증 argmax D2H 실패: {err}"))?;
                        verify_greedy_argmax_ids(drafts, &ids).ok_or_else(|| {
                            "Muse 검증 그래프 argmax 결과 행 수 불일치".to_string()
                        })
                    } else {
                        let (tokens, accepted) = gpu
                            .session
                            .read_topkp_sample_and_sync(rows)
                            .map_err(|err| format!("Muse 검증 topkp D2H 실패: {err}"))?;
                        verify_topkp_output(drafts, &tokens, accepted).ok_or_else(|| {
                            "Muse 검증 그래프 topkp 결과 행 수/수락 불일치".to_string()
                        })
                    }
                })();
                match launch_result {
                    Ok(verified) => {
                        let _ = gpu.verify_graph_state[sparse_slot]
                            .finish_replay(generation, GraphBucket::M17);
                        graph_verified = Some(verified);
                        if sparse_slot != 0
                            && gpu.verify_graph_state[sparse_slot]
                                .status()
                                .replay_count
                                == 1
                        {
                            eprintln!(
                                "[near-sparse-graph] verify_sparse_graph replayed position={} rows={}",
                                position, rows
                            );
                        }
                        // 재생으로 그래프 내 D2D 탭 복사가 다시 기록됐음을 호스트에 반영한다.
                        if let (Some((rows, mask)), Some(df)) =
                            (gpu.verify_graph_taps[sparse_slot], gpu.dflash.as_mut())
                        {
                            df.mark_taps_captured(rows, mask);
                        }
                    }
                    Err(err) => {
                        eprintln!(
                            "[cuda-graph-fallback] Muse 검증 그래프 재생 실패, eager 폴백: {err}"
                        );
                        let _ = gpu.verify_graph_state[sparse_slot]
                            .finish_replay(generation, GraphBucket::M17);
                        gpu.verify_graph_state[sparse_slot] = GraphStateMachine::new();
                        gpu.verify_graph_taps[sparse_slot] = None;
                        gpu.session.clear_verify_graph_slot(sparse_slot != 0);
                        gpu.verify_graph_capture_failed[sparse_slot] = true;
                    }
                }
            } else {
                gpu.verify_graph_state[sparse_slot] = GraphStateMachine::new();
                gpu.verify_graph_taps[sparse_slot] = None;
                gpu.session.clear_verify_graph_slot(sparse_slot != 0);
            }
        }
    }

    let verified = if let Some(verified) = graph_verified {
        verified
    } else {
        {
            let token_ids_dev = gpu
                .token_ids
                .as_ref()
                .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
            engine_embed_tokens(
                gpu,
                &token_ids[..rows as usize],
                token_ids_dev,
                embed_packed,
                embed_scales,
                bindings0.attn_norm_in,
                vocab,
                hidden_dim,
                embed_tensor_scale,
            )
            .map_err(|err| EngineError::Gpu(format!("Muse 검증 임베딩 실패: {err}")))?;
        }
        for layer in 0..MUSE_NUM_LAYERS {
            let layer_plan = MuseLayerPlan::from_index(layer);
            let bindings = if layer == 0 {
                bindings0
            } else {
                compose_muse_gpu_layer(gpu, plan, layer, &regions, bases)?
            };
            gpu.session
                .launch_layer(layer_plan.kind, &meta, &bindings)
                .map_err(|err| {
                    EngineError::Gpu(format!("Muse 검증 레이어 {layer} 실행 실패: {err}"))
                })?;
            capture_dflash_layer_tap(gpu, layer, rows, bindings0.attn_norm_in);
        }

        if greedy_argmax {
            let logits_dev = gpu
                .logits_dev
                .as_ref()
                .ok_or_else(|| EngineError::Gpu("Muse 로짓 디바이스 버퍼 누락".into()))?;
            gpu.session
                .enqueue_final_norm_and_lm_head_batch_kernels(
                    bindings0.attn_norm_in,
                    output_norm_ptr,
                    bindings0.attn_norm_out,
                    lm_head_ptr,
                    lm_head_scales_ptr,
                    logits_dev,
                    rows,
                    hidden_dim,
                    vocab,
                    bindings0.eps,
                    lm_head_tensor_scale,
                )
                .map_err(|err| {
                    EngineError::Gpu(format!("Muse 검증 LM-head 배치 실패: {err}"))
                })?;
            gpu.session
                .enqueue_argmax_f32_batch_kernel(logits_dev, rows, vocab, sample_vocab)
                .map_err(|err| EngineError::Gpu(format!("Muse 검증 argmax 실패: {err}")))?;
            let ids = gpu
                .session
                .read_argmax_tokens_and_sync(rows)
                .map_err(|err| EngineError::Gpu(format!("Muse 검증 argmax D2H 실패: {err}")))?;
            verify_greedy_argmax_ids(drafts, &ids).ok_or_else(|| {
                EngineError::Gpu("Muse 검증 argmax 결과 행 수 불일치".into())
            })?
        } else if topkp_sampling {
            let logits_dev = gpu
                .logits_dev
                .as_ref()
                .ok_or_else(|| EngineError::Gpu("Muse 로짓 디바이스 버퍼 누락".into()))?;
            let token_ids_dev = gpu
                .token_ids
                .as_ref()
                .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
            // 호스트 임베딩 모드의 eager 경로는 임베딩만 H2D하므로, topkp 거절 커널이
            // `token_ids_dev+4`에서 읽는 초안 ID를 여기서 반드시 올린다(미업로드 시 stale ID로 500).
            if gpu.fitq_host_embed {
                gpu.session
                    .upload_token_ids(&token_ids[..rows as usize], token_ids_dev)
                    .map_err(|err| {
                        EngineError::Gpu(format!("Muse 검증 토큰 ID H2D 실패: {err}"))
                    })?;
            }
            gpu.session
                .upload_sample_params(
                    verifier.config.seed,
                    position,
                    verifier.config.top_k,
                    verifier.config.temperature,
                    verifier.config.top_p,
                    verifier.config.min_p,
                    draft_q_valid,
                )
                .map_err(|err| {
                    EngineError::Gpu(format!("Muse 검증 샘플 파라미터 H2D 실패: {err}"))
                })?;
            gpu.session
                .enqueue_final_norm_and_lm_head_batch_kernels(
                    bindings0.attn_norm_in,
                    output_norm_ptr,
                    bindings0.attn_norm_out,
                    lm_head_ptr,
                    lm_head_scales_ptr,
                    logits_dev,
                    rows,
                    hidden_dim,
                    vocab,
                    bindings0.eps,
                    lm_head_tensor_scale,
                )
                .map_err(|err| {
                    EngineError::Gpu(format!("Muse 검증 LM-head 배치 실패: {err}"))
                })?;
            gpu.session
                .enqueue_topkp_sample_verify_kernel(
                    logits_dev,
                    token_ids_dev,
                    rows,
                    vocab,
                    sample_vocab,
                    draft_q_ptr,
                )
                .map_err(|err| {
                    EngineError::Gpu(format!("Muse 검증 topkp 샘플 실패: {err}"))
                })?;
            let (tokens, accepted) = gpu
                .session
                .read_topkp_sample_and_sync(rows)
                .map_err(|err| EngineError::Gpu(format!("Muse 검증 topkp D2H 실패: {err}")))?;
            verify_topkp_output(drafts, &tokens, accepted).ok_or_else(|| {
                EngineError::Gpu("Muse 검증 topkp 결과 행 수/수락 불일치".into())
            })?
        } else {
            let stride = MUSE_VOCAB_SIZE as usize;
            let sample_len = (MUSE_LOGICAL_VOCAB_SIZE as usize).min(stride);
            let host_len = (rows as usize).checked_mul(stride).ok_or_else(|| {
                EngineError::InvalidConfig("Muse 검증 로짓 호스트 크기 오버플로".into())
            })?;
            if gpu.logits_host.len() < host_len {
                return Err(EngineError::Gpu("Muse 검증 로짓 호스트 버퍼 부족".into()));
            }
            {
                let logits_dev = gpu
                    .logits_dev
                    .as_ref()
                    .ok_or_else(|| EngineError::Gpu("Muse 로짓 디바이스 버퍼 누락".into()))?;
                gpu.session
                    .final_norm_and_lm_head_batch(
                        bindings0.attn_norm_in,
                        output_norm_ptr,
                        bindings0.attn_norm_out,
                        lm_head_ptr,
                        lm_head_scales_ptr,
                        logits_dev,
                        &mut gpu.logits_host[..host_len],
                        rows,
                        hidden_dim,
                        vocab,
                        bindings0.eps,
                        lm_head_tensor_scale,
                    )
                    .map_err(|err| {
                        EngineError::Gpu(format!("Muse 검증 LM-head 배치 실패: {err}"))
                    })?;
            }
            let target_logits: Vec<&[f32]> = (0..rows as usize)
                .map(|row| {
                    let start = row * stride;
                    &gpu.logits_host[start..start + sample_len]
                })
                .collect();
            if reject_non_finite_logits(
                "muse_verify_logits_batch",
                &gpu.logits_host[..host_len],
            ) {
                return Ok(None);
            }
            verifier.verify_greedy(&target_logits, drafts)
        }
    };

    // 거절 행은 WindowKvScratch에만 남기므로 롤백 복사가 필요 없다.
    // 수락 경로(루트 + accepted)만 확정 KV와 드래프터 링에 커밋한다.
    let commit_rows = verified.accepted_len as u32 + 1;
    commit_dflash_rows(gpu, position, commit_rows)?;
    let cell_bytes = u32::try_from(plan.memory.kv_cell_bytes)
        .map_err(|_| EngineError::InvalidConfig("Muse KV 셀 바이트 범위 초과".into()))?;
    for layer in 0..MUSE_NUM_LAYERS {
        let layer_plan = MuseLayerPlan::from_index(layer);
        let bindings = if layer == 0 {
            bindings0
        } else {
            compose_muse_gpu_layer(gpu, plan, layer, &regions, bases)?
        };
        gpu.session
            .commit_batch_kv_rows(
                layer_plan.kind,
                position,
                commit_rows,
                cell_bytes,
                &bindings,
            )
            .map_err(|err| {
                EngineError::Gpu(format!("Muse 검증 KV 커밋 레이어 {layer} 실패: {err}"))
            })?;
    }

    if gpu_verify_fast {
        // 다음 창 루트 토큰은 GPU argmax/topkp가 고른 보너스/교정 토큰을 재사용한다.
        gpu.precomputed_token = Some(verified.bonus_token);
    } else {
        // 다음 창은 accepted 위치의 보너스/교정 로짓을 루트 분포로 사용한다.
        let stride = MUSE_VOCAB_SIZE as usize;
        let src = verified.accepted_len * stride;
        gpu.logits_host.copy_within(src..src + stride, 0);
        gpu.precomputed_token = None;
    }
    Ok(Some(verified))
}

/// Muse DFlash 동적 `M=32` DDTree 검증 창을 1회 배치로 실행한다.
///
/// - 노드별 `positions[i] = position + depth[i]`, `tree_mask = ancestor_mask`를
///   업로드하고 52층을 M=32 전용 fused N64/K128 배치로 실행한다.
/// - 26 MB 로짓 D2H를 완전히 제거한다: greedy는 128B 배치 argmax, 확률적
///   모드는 `lm_head_tree_topk_f32_kernel`(노드별 Top-K 16KB VRAM) →
///   `tree_verify_sample_kernel`(1블록 GPU 거절 샘플링) → 136B Pinned D2H만 쓴다.
/// - Near KV M=32 검증창은 단일 CUDA Graph로 1회 캡처해 매 사이클
///   `d_pos/tree_tokens/tree_depths/ancestor_mask/node_q/RNG·설정`만 H2D 갱신 후
///   `cuGraphLaunch` 1회로 재생한다(`DS_CUDA_GRAPH=0`이면 eager 폴백).
/// - 수락된 비연속 경로 노드는 GPU 트리 결과의 디바이스 인덱스를 GPU D2D
///   Gather 커널로 KV 캐시와 DFlash2 링에 압축 커밋한다(인덱스 H2D 0회).
fn run_muse_gpu_tree_window(
    gpu: &mut MuseGpuState,
    plan: &MuseExecutionPlan,
    position: u32,
    root_token: u32,
    tree: &DdTree,
    verifier: &SpeculativeVerifier,
) -> Result<Option<(ds_core::VerifyResult, usize)>> {
    if !gpu.weights_loaded() {
        return Err(EngineError::Gpu("Muse VRAM 가중치 미적재".into()));
    }
    if !tree.validate() || tree.root_token() != root_token {
        return Err(EngineError::InvalidConfig(
            "DDTree 구조/루트 토큰 불일치".into(),
        ));
    }
    let rows = tree.nodes.len();
    if rows == 0 || rows > MAX_STEP_ROWS {
        return Err(EngineError::InvalidConfig(format!(
            "DDTree 노드 수 오류: {rows} (1..={MAX_STEP_ROWS})"
        )));
    }
    let depths: Vec<u32> = tree.nodes.iter().map(|n| n.depth).collect();
    let masks = tree.ancestor_masks();
    let meta = StepMeta::tree_nodes(position, &depths, &masks)
        .map_err(|err| EngineError::Gpu(format!("Muse DDTree StepMeta 실패: {err}")))?;
    if u64::from(meta.max_pos) >= u64::from(plan.memory.max_context) {
        return Err(EngineError::InvalidConfig(format!(
            "Muse DDTree 최대 위치 {} >= max_context {}",
            meta.max_pos, plan.memory.max_context
        )));
    }
    let greedy_argmax = verifier.config.is_greedy() && !debug_logits_env_enabled();
    let topkp_sampling = !greedy_argmax
        && gpu_topkp_sampling_supported(&verifier.config)
        && !debug_logits_env_enabled();
    if !greedy_argmax && !topkp_sampling {
        return Err(EngineError::InvalidConfig(
            "DDTree 검증은 greedy 또는 GPU TopK/TopP 샘플링만 지원합니다".into(),
        ));
    }
    let regions = gpu
        .executor
        .arena()
        .regions()
        .ok_or_else(|| EngineError::Gpu("Muse 아레나 미할당".into()))?;
    let bases = MuseArenaBases {
        kv: gpu.kv_pool.as_ref().map_or(0, DeviceBuf::as_raw),
        scratch: gpu.scratch.as_ref().map_or(0, DeviceBuf::as_raw),
        pinned: gpu
            .pinned_host
            .as_ref()
            .map_or(0, |buf| buf.as_ptr() as u64),
    };
    let bindings0 = compose_muse_gpu_layer(gpu, plan, 0, &regions, bases)?;
    gpu.session
        .write_step_positions(&meta.pos[..rows], &meta.tree_mask[..rows], &bindings0)
        .map_err(|err| EngineError::Gpu(format!("Muse DDTree 위치 H2D 실패: {err}")))?;

    let hidden_dim = plan.meta.hidden_size;
    let vocab = MUSE_VOCAB_SIZE as u32;
    let sample_vocab = MUSE_LOGICAL_VOCAB_SIZE as u32;
    let (
        embed_packed,
        embed_scales,
        embed_tensor_scale,
        output_norm_ptr,
        lm_head_ptr,
        lm_head_scales_ptr,
        lm_head_tensor_scale,
    ) = gpu
        .weight_params()
        .ok_or_else(|| EngineError::Gpu("Muse VRAM 가중치 미적재".into()))?;

    let mut token_ids = [0i32; MAX_STEP_ROWS];
    for (slot, node) in token_ids.iter_mut().zip(tree.nodes.iter()) {
        *slot = node.token_id as i32;
    }
    // 매 사이클 바뀌는 DDTree 메타데이터(656B) + 토큰 ID(128B)만 H2D 갱신한다.
    let mut tree_meta = ds_cuda::TreeVerifyMeta::default();
    tree_meta.valid_rows = rows as u32;
    tree_meta.root_pos = position;
    tree_meta.pos = meta.pos;
    tree_meta.depths[..rows].copy_from_slice(&depths[..rows]);
    for (i, node) in tree.nodes.iter().enumerate() {
        tree_meta.tokens[i] = node.token_id;
        tree_meta.ancestor_mask[i] = node.ancestor_mask;
        tree_meta.node_q[i] = tree.node_q.get(i).copied().unwrap_or(0.0);
    }
    gpu.session
        .upload_tree_verify_meta(&tree_meta)
        .map_err(|err| EngineError::Gpu(format!("Muse DDTree 메타 H2D 실패: {err}")))?;
    {
        let token_ids_dev = gpu
            .token_ids
            .as_ref()
            .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
        gpu.session
            .upload_token_ids(&token_ids[..rows], token_ids_dev)
            .map_err(|err| EngineError::Gpu(format!("Muse DDTree 토큰 ID H2D 실패: {err}")))?;
    }
    if topkp_sampling {
        let seed = verifier
            .config
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(u64::from(position));
        gpu.session
            .upload_sample_params(
                seed,
                position,
                verifier.config.top_k,
                verifier.config.temperature,
                verifier.config.top_p,
                verifier.config.min_p,
                false,
            )
            .map_err(|err| {
                EngineError::Gpu(format!("Muse DDTree 샘플 파라미터 H2D 실패: {err}"))
            })?;
    }

    let near_cells = bindings0.far_at;
    let span_rows = meta.max_pos.saturating_sub(position).saturating_add(1);
    let far_needed = meta.max_pos >= near_cells
        || !near_kv_window_in_bounds(position, near_cells, span_rows);
    let tree_sparse_slot = usize::from(muse_near_sparse_window_enabled(
        position,
        near_cells,
        rows as u32,
        plan,
        &bindings0,
    ));
    let tree_graph_eligible = rows as u32 == MUSE_TREE_VERIFY_GRAPH_ROWS
        && !debug_top2_env_enabled()
        && !gpu.fitq_host_embed
        && muse_cuda_graph_enabled()
        && !far_needed
        && !gpu.tree_verify_graph_capture_failed[tree_sparse_slot];
    if tree_graph_eligible
        && gpu.tree_verify_graph_topkp[tree_sparse_slot] != Some(topkp_sampling)
    {
        gpu.session.clear_tree_verify_graph_slot(tree_sparse_slot != 0);
        gpu.tree_verify_graph_state[tree_sparse_slot] = GraphStateMachine::new();
        gpu.tree_verify_graph_taps[tree_sparse_slot] = None;
        gpu.tree_verify_graph_topkp[tree_sparse_slot] = Some(topkp_sampling);
    }

    type TreeWindowOutcome = (ds_core::VerifyResult, Vec<usize>, u64, usize);
    let mut graph_outcome: Option<TreeWindowOutcome> = None;
    if tree_graph_eligible {
        if !gpu.session.has_tree_verify_graph_slot(tree_sparse_slot != 0) {
            let mut layer_bindings = [bindings0; MUSE_NUM_LAYERS as usize];
            for layer in 1..MUSE_NUM_LAYERS {
                layer_bindings[layer as usize] =
                    compose_muse_gpu_layer(gpu, plan, layer, &regions, bases)?;
            }
            gpu.session.link_fitq_graph_layers(&mut layer_bindings);
            let capture_result = {
                let MuseGpuState {
                    session,
                    dflash,
                    token_ids,
                    logits_dev,
                    ..
                } = &mut *gpu;
                let token_ids_dev = token_ids
                    .as_ref()
                    .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
                let logits_dev = logits_dev
                    .as_ref()
                    .ok_or_else(|| EngineError::Gpu("Muse 로짓 디바이스 버퍼 누락".into()))?;
                let mut dflash_opt = if spec_decode_enabled() { dflash.as_mut() } else { None };
                session.capture_tree_verify_graph_slot(tree_sparse_slot != 0, |session| {
                    session.embed_tokens_device(
                        rows,
                        token_ids_dev,
                        embed_packed,
                        embed_scales,
                        bindings0.attn_norm_in,
                        vocab,
                        hidden_dim,
                        embed_tensor_scale,
                    )?;
                    for layer in 0..MUSE_NUM_LAYERS {
                        let layer_plan = MuseLayerPlan::from_index(layer);
                        session.launch_layer_tree_graph_safe(
                            layer_plan.kind,
                            &meta,
                            &layer_bindings[layer as usize],
                        )?;
                        if let Some(df) = dflash_opt.as_deref_mut() {
                            if let Some(tap_idx) = dflash_tap_index_for_layer(layer) {
                                if let Err(err) = df.capture_tap(
                                    session,
                                    tap_idx,
                                    bindings0.attn_norm_in,
                                    rows,
                                ) {
                                    eprintln!(
                                        "[dflash-fallback] M32 검증 그래프 탭 캡처 실패 layer={layer}: {err}"
                                    );
                                }
                            }
                        }
                    }
                    if greedy_argmax {
                        session.enqueue_fitq_final_lm_head_argmax_fused(
                            bindings0.attn_norm_in,
                            output_norm_ptr,
                            bindings0.attn_norm_out,
                            logits_dev,
                            rows as u32,
                            hidden_dim,
                            vocab,
                            sample_vocab,
                            bindings0.eps,
                        )?;
                    } else {
                        session.enqueue_final_norm_and_lm_head_batch_kernels(
                            bindings0.attn_norm_in,
                            output_norm_ptr,
                            bindings0.attn_norm_out,
                            lm_head_ptr,
                            lm_head_scales_ptr,
                            logits_dev,
                            rows as u32,
                            hidden_dim,
                            vocab,
                            bindings0.eps,
                            lm_head_tensor_scale,
                        )?;
                        session.enqueue_tree_topk_kernel(
                            logits_dev,
                            rows as u32,
                            vocab,
                            sample_vocab,
                        )?;
                        session.enqueue_tree_verify_sample_kernel(rows as u32)?;
                    }
                    Ok(())
                })
            };
            match capture_result {
                Ok(()) => {
                    let generation = gpu.executor.arena().generation();
                    if gpu.tree_verify_graph_state[tree_sparse_slot]
                        .capture(GraphBucket::M32, generation)
                        .is_err()
                    {
                        gpu.tree_verify_graph_state[tree_sparse_slot] = GraphStateMachine::new();
                        gpu.tree_verify_graph_taps[tree_sparse_slot] = None;
                        gpu.session.clear_tree_verify_graph_slot(tree_sparse_slot != 0);
                        gpu.tree_verify_graph_capture_failed[tree_sparse_slot] = true;
                    } else {
                        gpu.tree_verify_graph_taps[tree_sparse_slot] = if spec_decode_enabled() {
                            gpu.dflash.as_ref().map(|df| df.tap_capture_snapshot())
                        } else { None };
                        if tree_sparse_slot != 0 {
                            eprintln!(
                                "[near-sparse-graph] tree_verify_sparse_graph captured position={} rows={}",
                                position, rows
                            );
                        }
                    }
                }
                Err(err) => {
                    eprintln!(
                        "[cuda-graph-fallback] Muse M32 DDTree 검증 그래프 캡처 실패, eager 폴백: {err}"
                    );
                    gpu.tree_verify_graph_taps[tree_sparse_slot] = None;
                    gpu.session.clear_tree_verify_graph_slot(tree_sparse_slot != 0);
                    gpu.tree_verify_graph_state[tree_sparse_slot] = GraphStateMachine::new();
                    gpu.tree_verify_graph_capture_failed[tree_sparse_slot] = true;
                }
            }
        }
        if gpu.session.has_tree_verify_graph_slot(tree_sparse_slot != 0) {
            let generation = gpu.executor.arena().generation();
            if gpu.tree_verify_graph_state[tree_sparse_slot]
                .begin_replay(GraphBucket::M32, generation, &meta)
                .is_ok()
            {
                let launch_result = (|| -> std::result::Result<TreeWindowOutcome, String> {
                    gpu.session
                        .launch_tree_verify_graph_slot(tree_sparse_slot != 0)
                        .map_err(|err| format!("Muse M32 검증 CUDA Graph 실행 실패: {err}"))?;
                    if greedy_argmax {
                        let ids = gpu
                            .session
                            .read_argmax_tokens_and_sync(rows as u32)
                            .map_err(|err| format!("Muse DDTree argmax D2H 실패: {err}"))?;
                        let (path, result) = greedy_tree_result(tree, &ids)
                            .ok_or_else(|| "Muse DDTree greedy 결과 오류".to_string())?;
                        let path_ptr = gpu
                            .session
                            .upload_tree_path_nodes(&path)
                            .map_err(|err| format!("Muse DDTree 경로 H2D 실패: {err}"))?;
                        let path_len = path.len();
                        Ok((result, path, path_ptr, path_len))
                    } else {
                        let sampled = gpu
                            .session
                            .read_tree_verify_result_and_sync()
                            .map_err(|err| format!("Muse DDTree 결과 D2H 실패: {err}"))?;
                        if sampled.accepted_len > TREE_VERIFY_MAX_ACCEPTED {
                            return Err("Muse DDTree 수락 길이 범위 초과".to_string());
                        }
                        let result = ds_core::VerifyResult {
                            accepted_tokens: sampled.accepted_tokens.clone(),
                            accepted_len: sampled.accepted_len,
                            bonus_token: sampled.bonus_token,
                        };
                        let path_len = sampled.path_nodes.len();
                        Ok((
                            result,
                            sampled.path_nodes,
                            gpu.session.tree_verify_path_indices_ptr(),
                            path_len,
                        ))
                    }
                })();
                match launch_result {
                    Ok(outcome) => {
                        let _ = gpu.tree_verify_graph_state[tree_sparse_slot]
                            .finish_replay(generation, GraphBucket::M32);
                        if tree_sparse_slot != 0
                            && gpu.tree_verify_graph_state[tree_sparse_slot]
                                .status()
                                .replay_count
                                == 1
                        {
                            eprintln!(
                                "[near-sparse-graph] tree_verify_sparse_graph replayed position={} rows={}",
                                position, rows
                            );
                        }
                        if let (Some((tap_rows, mask)), Some(df)) = (
                            gpu.tree_verify_graph_taps[tree_sparse_slot],
                            gpu.dflash.as_mut(),
                        ) {
                            df.mark_taps_captured(tap_rows, mask);
                        }
                        graph_outcome = Some(outcome);
                    }
                    Err(err) => {
                        eprintln!(
                            "[cuda-graph-fallback] Muse M32 DDTree 검증 그래프 재생 실패, eager 폴백: {err}"
                        );
                        let _ = gpu.tree_verify_graph_state[tree_sparse_slot]
                            .finish_replay(generation, GraphBucket::M32);
                        gpu.tree_verify_graph_state[tree_sparse_slot] = GraphStateMachine::new();
                        gpu.tree_verify_graph_taps[tree_sparse_slot] = None;
                        gpu.session.clear_tree_verify_graph_slot(tree_sparse_slot != 0);
                        gpu.tree_verify_graph_capture_failed[tree_sparse_slot] = true;
                    }
                }
            } else {
                gpu.tree_verify_graph_state[tree_sparse_slot] = GraphStateMachine::new();
                gpu.tree_verify_graph_taps[tree_sparse_slot] = None;
                gpu.session.clear_tree_verify_graph_slot(tree_sparse_slot != 0);
            }
        }
    }

    let (verified, path_nodes, path_indices_ptr, path_len) = if let Some(outcome) = graph_outcome {
        outcome
    } else {
        {
            let token_ids_dev = gpu
                .token_ids
                .as_ref()
                .ok_or_else(|| EngineError::Gpu("Muse 토큰 ID 디바이스 버퍼 누락".into()))?;
            engine_embed_tokens(
                gpu,
                &token_ids[..rows as usize],
                token_ids_dev,
                embed_packed,
                embed_scales,
                bindings0.attn_norm_in,
                vocab,
                hidden_dim,
                embed_tensor_scale,
            )
            .map_err(|err| EngineError::Gpu(format!("Muse DDTree 임베딩 실패: {err}")))?;
        }
        for layer in 0..MUSE_NUM_LAYERS {
            let layer_plan = MuseLayerPlan::from_index(layer);
            let bindings = if layer == 0 {
                bindings0
            } else {
                compose_muse_gpu_layer(gpu, plan, layer, &regions, bases)?
            };
            gpu.session
                .launch_layer(layer_plan.kind, &meta, &bindings)
                .map_err(|err| {
                    EngineError::Gpu(format!("Muse DDTree 레이어 {layer} 실행 실패: {err}"))
                })?;
            capture_dflash_layer_tap(gpu, layer, rows as u32, bindings0.attn_norm_in);
        }
        let logits_dev = gpu
            .logits_dev
            .as_ref()
            .ok_or_else(|| EngineError::Gpu("Muse 로짓 디바이스 버퍼 누락".into()))?;
        gpu.session
            .enqueue_final_norm_and_lm_head_batch_kernels(
                bindings0.attn_norm_in,
                output_norm_ptr,
                bindings0.attn_norm_out,
                lm_head_ptr,
                lm_head_scales_ptr,
                logits_dev,
                rows as u32,
                hidden_dim,
                vocab,
                bindings0.eps,
                lm_head_tensor_scale,
            )
            .map_err(|err| {
                EngineError::Gpu(format!("Muse DDTree LM-head 배치 실패: {err}"))
            })?;
        if greedy_argmax {
            gpu.session
                .enqueue_argmax_f32_batch_kernel(
                    logits_dev,
                    rows as u32,
                    vocab,
                    sample_vocab,
                )
                .map_err(|err| EngineError::Gpu(format!("Muse DDTree argmax 실패: {err}")))?;
            let ids = gpu
                .session
                .read_argmax_tokens_and_sync(rows as u32)
                .map_err(|err| EngineError::Gpu(format!("Muse DDTree argmax D2H 실패: {err}")))?;
            let (path, result) = greedy_tree_result(tree, &ids)
                .ok_or_else(|| EngineError::Gpu("Muse DDTree greedy 결과 오류".into()))?;
            if debug_top2_env_enabled() {
                let rows_pos: Vec<(usize, u32)> = path.iter().map(|&n| (n, meta.pos[n])).collect();
                debug_dump_top2(&gpu.session, logits_dev, rows as u32, vocab, sample_vocab, &rows_pos);
            }
            let path_ptr = gpu
                .session
                .upload_tree_path_nodes(&path)
                .map_err(|err| EngineError::Gpu(format!("Muse DDTree 경로 H2D 실패: {err}")))?;
            let path_len = path.len();
            (result, path, path_ptr, path_len)
        } else {
            gpu.session
                .enqueue_tree_topk_kernel(
                    logits_dev,
                    rows as u32,
                    vocab,
                    sample_vocab,
                )
                .map_err(|err| EngineError::Gpu(format!("Muse DDTree Top-K 실패: {err}")))?;
            gpu.session
                .enqueue_tree_verify_sample_kernel(rows as u32)
                .map_err(|err| {
                    EngineError::Gpu(format!("Muse DDTree GPU 거절 샘플링 실패: {err}"))
                })?;
            let sampled = gpu
                .session
                .read_tree_verify_result_and_sync()
                .map_err(|err| EngineError::Gpu(format!("Muse DDTree 결과 D2H 실패: {err}")))?;
            if sampled.accepted_len > TREE_VERIFY_MAX_ACCEPTED {
                return Err(EngineError::Gpu("Muse DDTree 수락 길이 범위 초과".into()));
            }
            let result = ds_core::VerifyResult {
                accepted_tokens: sampled.accepted_tokens.clone(),
                accepted_len: sampled.accepted_len,
                bonus_token: sampled.bonus_token,
            };
            let path_len = sampled.path_nodes.len();
            (
                result,
                sampled.path_nodes,
                gpu.session.tree_verify_path_indices_ptr(),
                path_len,
            )
        }
    };

    if path_len != path_nodes.len() || path_len == 0 || path_len > MAX_STEP_ROWS {
        return Err(EngineError::Gpu("Muse DDTree 경로 길이 불일치".into()));
    }
    commit_dflash_rows_path_device(gpu, position, path_len, path_indices_ptr, rows)?;
    let cell_bytes = u32::try_from(plan.memory.kv_cell_bytes)
        .map_err(|_| EngineError::InvalidConfig("Muse KV 셀 바이트 범위 초과".into()))?;
    let mut layer_bindings = Vec::with_capacity(MUSE_NUM_LAYERS as usize);
    for layer in 0..MUSE_NUM_LAYERS {
        let layer_plan = MuseLayerPlan::from_index(layer);
        let bindings = if layer == 0 {
            bindings0
        } else {
            compose_muse_gpu_layer(gpu, plan, layer, &regions, bases)?
        };
        layer_bindings.push((layer_plan.kind, bindings));
    }
    let layer_refs: Vec<_> = layer_bindings.iter().map(|(k, b)| (*k, b)).collect();
    if let Err(err) = gpu.session.commit_tree_kv_path_all_layers(
        position,
        path_len,
        path_indices_ptr,
        cell_bytes,
        &layer_refs,
    ) {
        for (layer, &(kind, ref bindings)) in layer_bindings.iter().enumerate() {
            gpu.session
                .commit_tree_kv_path_device(
                    kind,
                    position,
                    path_len,
                    path_indices_ptr,
                    cell_bytes,
                    bindings,
                )
                .map_err(|e| {
                    EngineError::Gpu(format!(
                        "Muse DDTree KV 커밋 레이어 {layer} 실패(일괄 {err}): {e}"
                    ))
                })?;
        }
    }
    update_muse_global_block_bounds_for_positions(
        gpu,
        plan,
        &regions,
        bases,
        position,
        path_len as u32,
    )?;
    gpu.precomputed_token = Some(verified.bonus_token);
    Ok(Some((verified, path_len)))
}

fn validate_muse_gpu_layers(position: u32) -> Result<()> {
    let meta = StepMeta::single(position);
    for layer in 0..MUSE_NUM_LAYERS {
        let plan = MuseLayerPlan::from_index(layer);
        let trace = plan
            .dispatch_trace(&meta)
            .map_err(|err| EngineError::Gpu(format!("Muse GPU 트레이스 생성 실패: {err}")))?;
        trace
            .validate()
            .map_err(|err| EngineError::Gpu(format!("Muse GPU 트레이스 검증 실패: {err}")))?;
    }
    Ok(())
}

struct DebugLogitsSnapshot {
    top5: Vec<u32>,
    min: f32,
    max: f32,
    nan_count: usize,
}

fn debug_logits_snapshot(logits: &[f32]) -> DebugLogitsSnapshot {
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(6);
    let mut nan_count = 0usize;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for (idx, &raw) in logits.iter().enumerate() {
        if raw.is_nan() {
            nan_count += 1;
            continue;
        }
        if raw < min {
            min = raw;
        }
        if raw > max {
            max = raw;
        }
        if top.len() == 5 && raw <= top[4].0 {
            continue;
        }
        let pos = top
            .iter()
            .position(|&(value, _)| raw > value)
            .unwrap_or(top.len());
        top.insert(pos, (raw, idx as u32));
        if top.len() > 5 {
            top.pop();
        }
    }
    if nan_count == logits.len() {
        min = f32::NAN;
        max = f32::NAN;
    }
    DebugLogitsSnapshot {
        top5: top.into_iter().map(|(_, id)| id).collect(),
        min,
        max,
        nan_count,
    }
}

fn debug_logits_env_enabled() -> bool {
    std::env::var("DS_DEBUG_LOGITS").ok().as_deref() == Some("1")
}

/// `DS_DEBUG_TOP2=1`: 위치별 argmax top-2 로짓을 stderr로 남긴다(M=1·트리 검증 비교용, 느림).
fn debug_top2_env_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_DEBUG_TOP2").ok().as_deref() == Some("1"))
}

/// 로짓 한 행의 (top1 id, top1, top2 id, top2).
/// `DS_DEBUG_TOP2` 전용: `[rows, ld]` 로짓을 D2H해 (행, 위치)별 top-2를 출력한다.
fn debug_dump_top2(
    session: &ds_cuda::MuseGpuSession<'_>,
    logits_dev: &ds_cuda::DeviceBuf<'_>,
    rows: u32,
    ld: u32,
    vocab: u32,
    rows_pos: &[(usize, u32)],
) {
    let mut host = vec![0.0f32; rows as usize * ld as usize];
    if session.copy_logits_rows_d2h_and_sync(logits_dev, &mut host, rows, ld).is_err() {
        return;
    }
    for &(row, pos) in rows_pos {
        let base = row * ld as usize;
        let (i1, v1, i2, v2) = debug_top2(&host[base..base + vocab as usize]);
        eprintln!("DS_TOP2 pos={pos} id={i1} v1={v1:.6} id2={i2} v2={v2:.6}");
    }
}

fn debug_top2(row: &[f32]) -> (usize, f32, usize, f32) {
    let (mut i1, mut v1, mut i2, mut v2) = (0usize, f32::NEG_INFINITY, 0usize, f32::NEG_INFINITY);
    for (i, &v) in row.iter().enumerate() {
        if v > v1 {
            i2 = i1;
            v2 = v1;
            i1 = i;
            v1 = v;
        } else if v > v2 {
            i2 = i;
            v2 = v;
        }
    }
    (i1, v1, i2, v2)
}

fn debug_spec_env_enabled() -> bool {
    matches!(
        std::env::var("DS_DEBUG_SPEC").ok().as_deref().map(str::trim),
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON")
    )
}

/// GPU 샘플링 모드: 호스트 샘플링 폴백 / greedy argmax / Top-K·Top-P+거절.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuSampleMode {
    Host,
    Argmax,
    Topkp,
}

/// 형식 위반 `<|eot|>`로 멈춘 패스가 돌려주는 "이어 쓰기" 정보.
struct ForcedResume {
    /// 이 패스에서 확정한 생성 토큰(위반 `<|eot|>` 제외).
    ids: Vec<u32>,
    /// 직전 토큰이 `<|eom|>`이 아니면 강제로 `<|eom|>`을 붙여야 한다.
    append_eom: bool,
}

/// 한 요청에서 형식 위반 `<|eot|>`를 `<|eom|>`으로 바꿔 이어 쓰는 최대 횟수(무한 반복 방지).
const MAX_FORCED_EOM_RESUMES: usize = 8;

/// `DS_EOM_GUARD=0`이면 Glimmer 형식 가드(위반 `<|eot|>` → `<|eom|>` 이어 쓰기)를 끈다(A/B 측정용).
fn eom_guard_enabled() -> bool {
    std::env::var("DS_EOM_GUARD").ok().as_deref() != Some("0")
}

/// 이어 쓰기 패스들의 통계를 합산한다(프리필/캐시는 첫 패스 기준, 디코드·라운드는 합산).
fn merge_completion_stats(first: CompletionStats, next: CompletionStats) -> CompletionStats {
    let secs = |toks: usize, tps: f64| if tps > 0.0 { toks as f64 / tps } else { 0.0 };
    let decode_toks = first.decode_toks + next.decode_toks;
    let decode_secs = secs(first.decode_toks, first.decode_tps) + secs(next.decode_toks, next.decode_tps);
    let rounds = first.decode_rounds + next.decode_rounds;
    let weighted = |a: f64, b: f64| {
        if rounds > 0 {
            (a * first.decode_rounds as f64 + b * next.decode_rounds as f64) / rounds as f64
        } else {
            0.0
        }
    };
    CompletionStats {
        prefill_toks: first.prefill_toks + next.prefill_toks,
        decode_toks,
        reached_length: next.reached_length,
        cached_toks: first.cached_toks,
        prefill_tps: first.prefill_tps,
        decode_tps: if decode_secs > 0.0 { decode_toks as f64 / decode_secs } else { 0.0 },
        cuda_graph_hits: first.cuda_graph_hits + next.cuda_graph_hits,
        cuda_graph_captures: first.cuda_graph_captures + next.cuda_graph_captures,
        decode_rounds: rounds,
        spec_rounds: first.spec_rounds + next.spec_rounds,
        engine_round_ms: weighted(first.engine_round_ms, next.engine_round_ms),
        http_round_ms: weighted(first.http_round_ms, next.http_round_ms),
        output: first.output + &next.output,
    }
}

/// 진단(`DS_DEBUG_STRUCT_PROBS=1`, 호스트 샘플링 경로 전용): 전체 어휘 softmax에서
/// `<|eom|>`/`<|eot|>`/`<|start|>` 확률과 상위 3개 토큰을 한 줄로 남긴다.
/// 구조 토큰 확률 합이 1% 이상이거나 선택 토큰이 구조 토큰인 스텝만 출력한다.
fn debug_struct_probs(tokenizer: &Tokenizer, logits: &[f32], temperature: f32, chosen: u32) {
    let t = if temperature > 0.0 { temperature } else { 1.0 };
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f64 = logits.iter().map(|&l| (((l - max) / t) as f64).exp()).sum();
    let prob = |id: u32| -> f64 {
        logits
            .get(id as usize)
            .map_or(0.0, |&l| (((l - max) / t) as f64).exp() / total)
    };
    let id_of = |name: &str| tokenizer.token_id(name).unwrap_or(u32::MAX);
    let (eom, eot, start) = (id_of("<|eom|>"), id_of("<|eot|>"), id_of("<|start|>"));
    let (p_eom, p_eot, p_start) = (prob(eom), prob(eot), prob(start));
    let structural = [eom, eot, start].contains(&chosen);
    if p_eom + p_eot + p_start < 0.01 && !structural {
        return;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let top: Vec<(u32, f64)> = idx.iter().take(3).map(|&i| (i as u32, prob(i as u32))).collect();
    eprintln!(
        "[struct-probs] chosen={chosen} p_eom={p_eom:.4} p_eot={p_eot:.4} p_start={p_start:.4} top3={top:?}"
    );
}

/// Muse 헤드 샘플 모드 단일 판정: JSON 제약(`json_host_logits`)이면 Host, 아니면 [`gpu_sample_mode`].
fn head_sample_mode(json_host_logits: bool, config: &SamplerConfig) -> GpuSampleMode {
    if json_host_logits {
        GpuSampleMode::Host
    } else {
        gpu_sample_mode(config)
    }
}

/// 샘플러 설정과 `DS_DEBUG_LOGITS`로 GPU 샘플링 모드를 결정한다.
///
/// `DS_DEBUG_LOGITS=1`이면 기존 전체 로짓 D2H 진단 경로를 유지한다.
fn gpu_sample_mode(config: &SamplerConfig) -> GpuSampleMode {
    if debug_logits_env_enabled() {
        return GpuSampleMode::Host;
    }
    if config.is_greedy() {
        GpuSampleMode::Argmax
    } else if gpu_topkp_sampling_supported(config) {
        GpuSampleMode::Topkp
    } else {
        GpuSampleMode::Host
    }
}

/// GPU 거절 샘플링 커널 출력(행별 최종 토큰 + 접두 수락 개수)을 검증 결과로 변환.
///
/// `tokens[0..accepted]`는 수락된 초안 접두와 일치해야 하며,
/// `tokens[accepted]`가 첫 거절 행의 잔여 샘플(또는 전부 수락 시 보너스 행 샘플)이다.
fn verify_topkp_output(
    drafts: &[u32],
    tokens: &[u32],
    accepted: u32,
) -> Option<ds_core::VerifyResult> {
    let n = drafts.len();
    if n + 1 > SAMPLE_TOPK_MAX_ROWS as usize || tokens.len() <= n {
        return None;
    }
    let accepted_len = accepted as usize;
    if accepted_len > n {
        return None;
    }
    if tokens[..accepted_len] != drafts[..accepted_len] {
        return None;
    }
    let bonus_token = *tokens.get(accepted_len)?;
    // 거절 행의 잔여 분포는 초안 토큰을 제외하므로 잔여 샘플이 초안과
    // 같을 수 없다. 커널 출력이 이 불변식을 어기면 손상으로 간주한다.
    if accepted_len < n && bonus_token == drafts[accepted_len] {
        return None;
    }
    Some(ds_core::VerifyResult {
        accepted_tokens: tokens[..accepted_len].to_vec(),
        accepted_len,
        bonus_token,
    })
}

fn temperature_milli(cfg: &SamplerConfig) -> u32 {
    if cfg.is_greedy() {
        return 0;
    }
    let scaled = f64::from(cfg.temperature) * 1000.0;
    scaled.round().clamp(0.0, f64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_constraint_forces_host_head_and_none_keeps_existing_mode() {
        // 제약 중이면 Argmax/GPU Top-K 헤드가 `logits_host`를 갱신하지 않으므로 항상 Host여야 한다.
        let greedy = SamplerConfig::greedy();
        let topk = SamplerConfig { temperature: 0.7, top_k: 20, top_p: 0.95, ..greedy };
        for cfg in [greedy, topk] {
            assert_eq!(head_sample_mode(true, &cfg), GpuSampleMode::Host);
            // 미지정(`false`)은 기존 판정과 비트 동일(제로 오버헤드·비회귀).
            assert_eq!(head_sample_mode(false, &cfg), gpu_sample_mode(&cfg));
        }
    }

    fn pack_header(arch: &str) -> PackHeader {
        PackHeader {
            magic: *b"BASALTMF",
            format_version: 1,
            arch: arch.to_string(),
            sha256: [0xAB; 32],
        }
    }

    fn cfg_small() -> RuntimeConfig {
        RuntimeConfig {
            max_context: 128,
            kv_resident: 64,
        }
    }

    /// 스톱/템플릿 특수 토큰과 기본 ASCII 문자를 가진 테스트 토크나이저.
    /// 토큰 ID 0은 평문 `"x"`이므로 모델 스텁의 확정 토큰 0이 `"x"`로 디코드된다.
    fn test_tokenizer() -> Tokenizer {
        let json_text = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "x": 0, "h": 10, "i": 11, " ": 12, "\n": 13
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true},
                {"id": 3, "content": "[INST]", "special": true},
                {"id": 4, "content": "[/INST]", "special": true},
                {"id": 5, "content": "[SYSTEM_PROMPT]", "special": true},
                {"id": 6, "content": "[/SYSTEM_PROMPT]", "special": true},
                {"id": 7, "content": "<|im_start|>", "special": true},
                {"id": 8, "content": "<|im_end|>", "special": true},
                {"id": 9, "content": "<|endoftext|>", "special": true}
            ]
        }"#;
        Tokenizer::from_json_str(json_text).expect("테스트 토크나이저 파싱")
    }

    /// ChatML 프롬프트의 ASCII 문자를 모두 포함한 테스트 토크나이저.
    fn test_tokenizer_chatml() -> Tokenizer {
        let json_text = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "x": 0, "h": 10, "i": 11, " ": 12, "\n": 13,
                    "u": 14, "s": 15, "e": 16, "r": 17, "a": 18, "t": 19, "n": 20
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true},
                {"id": 3, "content": "[INST]", "special": true},
                {"id": 4, "content": "[/INST]", "special": true},
                {"id": 5, "content": "[SYSTEM_PROMPT]", "special": true},
                {"id": 6, "content": "[/SYSTEM_PROMPT]", "special": true},
                {"id": 7, "content": "<|im_start|>", "special": true},
                {"id": 8, "content": "<|im_end|>", "special": true},
                {"id": 9, "content": "<|endoftext|>", "special": true}
            ]
        }"#;
        Tokenizer::from_json_str(json_text).expect("ChatML 테스트 토크나이저 파싱")
    }

    #[test]
    fn muse_e2e_exact_cache_hit_on_second_run() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_max_new_tokens(4);
        assert!(matches!(engine.weights(), LoadedModel::Muse(_)));
        assert_eq!(engine.kind(), ModelKind::Muse);

        let messages = vec![ChatMessage::user("hi")];
        let cfg = SamplerConfig::greedy();

        let mut streamed = String::new();
        let first = engine
            .run_completion_with_callback(&messages, cfg, false, |piece| {
                streamed.push_str(piece);
                true
            })
            .expect("1회차 완료");
        assert!(first.prefill_toks > 0);
        assert_eq!(first.cached_toks, 0);
        assert_eq!(first.decode_toks, 4);
        assert_eq!(first.output, "xxxx");
        assert_eq!(streamed, first.output);
        assert!(first.prefill_tps.is_finite());
        assert!(first.decode_tps.is_finite() && first.decode_tps > 0.0);
        assert_eq!(engine.sampler().config, cfg);
        assert_eq!(engine.verifier().config, cfg);

        let second = engine
            .run_completion(&messages, cfg, false)
            .expect("2회차 완료");
        // 레고 복원은 스텁(0 토큰)이라 콜드와 같은 경로로 재계산하고 정직하게 보고한다.
        assert_eq!(second.cached_toks, 0);
        assert_eq!(second.prefill_toks, first.prefill_toks);
        assert_eq!(second.decode_toks, 4);
        assert_eq!(second.output, "xxxx");

        // 샘플러/검증기 헬퍼 연동 확인.
        let mut logits = vec![0.1, 0.9, 0.2];
        assert_eq!(engine.sample_logits(&mut logits), 1);
    }

    #[test]
    fn qwen4_cpu_sim_load_and_completion_without_panic() {
        let pack = pack_header("Qwen4");
        let mut engine =
            InferenceEngine::load(ModelKind::Qwen4, &pack, cfg_small(), test_tokenizer_chatml())
                .expect("Qwen4 엔진 로드")
                .with_max_new_tokens(4);
        assert!(matches!(engine.weights(), LoadedModel::Qwen4(_)));
        assert_eq!(engine.kind(), ModelKind::Qwen4);
        assert_eq!(engine.backend(), ExecutionBackend::CpuSim);

        let messages = vec![ChatMessage::user("hi")];
        let stats = engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("Qwen4 CPU 시뮬레이션 완료");
        assert!(stats.prefill_toks > 0);
        assert_eq!(stats.decode_toks, 4);
        assert_eq!(stats.output, "xxxx");
    }

    #[test]
    fn streaming_callback_is_invoked_progressively_per_decoded_token() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_max_new_tokens(4);
        let messages = vec![ChatMessage::user("hi")];
        let mut pieces = Vec::new();
        let stats = engine
            .run_completion_streaming(&messages, SamplerConfig::greedy(), false, |piece| {
                pieces.push(piece.to_string());
                true
            })
            .expect("스트리밍 완료");
        // 토큰 4개가 일괄 1회가 아니라 토큰마다 순차 조각으로 전달되어야 한다.
        assert_eq!(pieces, vec!["x", "x", "x", "x"]);
        assert_eq!(pieces.len(), stats.decode_toks);
        assert_eq!(stats.output, "xxxx");
    }

    #[test]
    fn streaming_callback_false_aborts_early_and_cleans_session_state() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_max_new_tokens(8);
        let messages = vec![ChatMessage::user("hi")];
        let mut calls = 0usize;
        let stats = engine
            .run_completion_streaming(&messages, SamplerConfig::greedy(), false, |_| {
                calls += 1;
                calls < 2
            })
            .expect("조기 중단 완료");
        assert_eq!(calls, 2);
        assert_eq!(stats.decode_toks, 2);
        assert_eq!(stats.output, "xx");

        // 취소 후에도 ScopeDropGuard가 세션/KV 상태를 정리해 다음 요청이 정상 동작한다.
        let next = engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("취소 후 재요청 완료");
        assert_eq!(next.decode_toks, 8);
        assert_eq!(next.output, "xxxxxxxx");
    }

    fn long_muse_messages(content: &str) -> Vec<ChatMessage> {
        vec![ChatMessage::user(content)]
    }

    #[test]
    fn prefix_cache_lcp_hit_reuses_prefix_and_prefills_remainder() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_prefix_cache_enabled(true)
                .with_max_new_tokens(1)
                .with_prefill_chunk_tokens(7);
        let first_msgs = long_muse_messages(&"h".repeat(24));
        let first = engine
            .run_completion(&first_msgs, SamplerConfig::greedy(), false)
            .expect("1회차 완료");
        assert_eq!(first.cached_toks, 0);
        assert_eq!(first.prefill_toks, 27);
        assert_eq!(first.decode_toks, 1);
        assert!(engine.prefix_cache.valid);
        assert_eq!(engine.prefix_cache.committed_len, 28);

        // 24개 h 접두(템플릿 포함 26토큰)만 일치하고 마지막 'i'가 추가된 프롬프트.
        let second_msgs = long_muse_messages(&format!("{}i", "h".repeat(24)));
        let second = engine
            .run_completion(&second_msgs, SamplerConfig::greedy(), false)
            .expect("2회차 완료");
        assert_eq!(second.cached_toks, 26);
        assert_eq!(second.prefill_toks, 2);
        assert_eq!(second.decode_toks, 1);
        assert_eq!(second.cached_toks + second.prefill_toks, 28);
    }

    #[test]
    fn prefix_cache_full_mismatch_reuses_zero_tokens() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_prefix_cache_enabled(true)
                .with_max_new_tokens(1);
        let first = engine
            .run_completion(&long_muse_messages(&"h".repeat(24)), SamplerConfig::greedy(), false)
            .expect("1회차 완료");
        assert_eq!(first.prefill_toks, 27);

        let second = engine
            .run_completion(&long_muse_messages(&"i".repeat(24)), SamplerConfig::greedy(), false)
            .expect("불일치 2회차 완료");
        assert_eq!(second.cached_toks, 0);
        assert_eq!(second.prefill_toks, 27);
        assert_eq!(second.decode_toks, 1);
        // 프리픽스 LCP가 16 미만이면 재사용하지 않는다.
        assert_eq!(
            plan_prefix_reuse(true, true, &[1; 32], 32, &[2; 32], 64, None),
            0
        );
    }

    #[test]
    fn prefix_cache_lcp_equal_prompt_len_is_clamped_for_last_logit_token() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_prefix_cache_enabled(true)
                .with_max_new_tokens(1);
        let msgs = long_muse_messages(&"h".repeat(24));
        let first = engine
            .run_completion(&msgs, SamplerConfig::greedy(), false)
            .expect("1회차 완료");
        assert_eq!(first.prefill_toks, 27);

        // 샘플링 모드: lcp == prompt_len(27)이므로 마지막 1토큰을 남겨 26으로 클램프한다.
        let sampled = SamplerConfig { temperature: 0.7, ..SamplerConfig::greedy() };
        let second = engine
            .run_completion(&msgs, sampled, false)
            .expect("동일 프롬프트 2회차 완료");
        assert_eq!(second.cached_toks, 26);
        assert_eq!(second.prefill_toks, 1);
        assert_eq!(second.decode_toks, 1);
    }

    #[test]
    fn prefix_cache_exact_greedy_repeat_recomputes_like_cold_for_t0_determinism() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_prefix_cache_enabled(true)
                .with_max_new_tokens(1);
        let msgs = long_muse_messages(&"h".repeat(24));
        let first = engine
            .run_completion(&msgs, SamplerConfig::greedy(), false)
            .expect("1회차 완료");
        // 완전 일치 greedy 재요청은 M=1 단독 재계산 대신 콜드와 같은 전체 프리필을 탄다.
        let second = engine
            .run_completion(&msgs, SamplerConfig::greedy(), false)
            .expect("동일 프롬프트 2회차 완료");
        assert_eq!(second.cached_toks, 0);
        assert_eq!(second.prefill_toks, first.prefill_toks);
        assert_eq!(second.decode_toks, 1);
    }

    #[test]
    fn prefix_cache_invalidates_on_cancel_circuit_breaker_and_error_cleanup() {
        let pack = pack_header("Muse");
        let msgs = long_muse_messages(&"h".repeat(24));

        // (a) 콜백 false(클라이언트 취소) 시 슬롯과 KV 상태를 무효화한다.
        let mut cancelled_engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_prefix_cache_enabled(true)
                .with_max_new_tokens(4);
        let cancelled = cancelled_engine
            .run_completion_streaming(&msgs, SamplerConfig::greedy(), false, |_| false)
            .expect("취소 완료");
        assert_eq!(cancelled.output, "x");
        assert!(!cancelled_engine.prefix_cache.valid);
        assert_eq!(cancelled_engine.committed_kv_len(), 0);

        // 취소 전 슬롯이 살아 있었다면 26토큰 LCP 히트가 났을 프롬프트로 검증한다.
        let extended = long_muse_messages(&format!("{}i", "h".repeat(24)));
        let after_cancel = cancelled_engine
            .run_completion(&extended, SamplerConfig::greedy(), false)
            .expect("취소 후 요청 완료");
        assert_eq!(after_cancel.cached_toks, 0);
        assert_eq!(after_cancel.prefill_toks, 28);

        // (b) 반복 토큰 서킷 브레이커(CircuitBreaker)도 비정상 경로로 무효화한다.
        let mut breaker_engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_prefix_cache_enabled(true)
                .with_max_new_tokens(100);
        let broken = breaker_engine
            .run_completion(&msgs, SamplerConfig::greedy(), false)
            .expect("서킷 브레이커 완료");
        assert_eq!(broken.decode_toks, 64);
        assert!(!breaker_engine.prefix_cache.valid);
        assert_eq!(breaker_engine.committed_kv_len(), 0);

        // (c) 오류로 `?` 반환 시 Drop 가드가 호출하는 정리 경로도 슬롯을 지운다.
        let mut cleanup_engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_prefix_cache_enabled(true)
                .with_max_new_tokens(1);
        let ok = cleanup_engine
            .run_completion(&msgs, SamplerConfig::greedy(), false)
            .expect("정상 완료");
        assert_eq!(ok.prefill_toks, 27);
        assert!(cleanup_engine.prefix_cache.valid);
        cleanup_engine.finish_request_cleanup();
        assert!(!cleanup_engine.prefix_cache.valid);
        assert_eq!(cleanup_engine.committed_kv_len(), 0);
    }

    #[test]
    fn expand_image_tokens_replaces_each_placeholder_with_n_out_tokens() {
        let t = ds_core::IMAGE_TOKEN_ID;
        let (out, spans) = expand_image_tokens(&[1, t, 2, t, 3], &[3, 2]).unwrap();
        assert_eq!(out, vec![1, t, t, t, 2, t, t, 3]);
        assert_eq!(spans, vec![(1, 3), (5, 2)]);
        // 텍스트 전용(자리표시자 0, 이미지 0)은 무변경.
        let (same, none) = expand_image_tokens(&[1, 2, 3], &[]).unwrap();
        assert_eq!(same, vec![1, 2, 3]);
        assert!(none.is_empty());
        // 개수 불일치는 오류.
        assert!(expand_image_tokens(&[1, t], &[]).is_err());
        assert!(expand_image_tokens(&[1], &[4]).is_err());
    }

    #[test]
    fn vision_env_defaults_and_clamps() {
        assert_eq!(vision_max_tokens_from(None), 1024);
        assert_eq!(vision_max_tokens_from(Some("512")), 512);
        assert_eq!(vision_max_tokens_from(Some("99999")), 4096);
        assert_eq!(vision_max_tokens_from(Some("0")), 1024);
        assert_eq!(vision_max_tokens_from(Some("abc")), 1024);
        assert_eq!(vision_norm_from(None), ds_cuda::vision::VisionNorm::HALF);
        assert_eq!(
            vision_norm_from(Some(" ImageNet ")),
            ds_cuda::vision::VisionNorm::IMAGENET
        );
    }

    #[test]
    fn image_request_prefix_cache_keyed_by_image_hash() {
        // 이미지 요청도 Prefix/RAM/Block/Lego 캐시를 이미지 SHA-256 키로 재사용하는 배선을
        // 소스 계약으로 고정한다(키가 다르면 거절, 같으면 LCP 재사용).
        let src = include_str!("engine.rs");
        for needle in [
            "if self.prefix_cache.image_keys.as_slice() != image_keys {",
            "self.prefix_cache.image_keys == img_keys",
            "self.lego_image_keys != img_keys",
            "img_keys.clone(),",
        ] {
            assert!(src.contains(needle) || src.replace("\r\n", "\n").contains(needle), "{needle}");
        }
    }

    #[test]
    fn prefix_cache_disabled_by_env_and_builder() {
        assert!(prefix_cache_enabled_from(None));
        assert!(prefix_cache_enabled_from(Some("1")));
        assert!(prefix_cache_enabled_from(Some("")));
        assert!(!prefix_cache_enabled_from(Some("0")));
        assert!(!prefix_cache_enabled_from(Some(" 0 ")));
        assert!(!prefix_cache_enabled_from(Some("off")));
        assert!(!prefix_cache_enabled_from(Some("false")));

        let pack = pack_header("Muse");
        let previous = std::env::var_os("DS_PREFIX_CACHE");
        std::env::set_var("DS_PREFIX_CACHE", "0");
        let mut engine = InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
            .expect("Muse 엔진 로드")
            .with_backend(ExecutionBackend::CpuSim)
            .with_max_new_tokens(1);
        match previous {
            Some(value) => std::env::set_var("DS_PREFIX_CACHE", value),
            None => std::env::remove_var("DS_PREFIX_CACHE"),
        }
        assert!(!engine.prefix_cache_enabled);

        let first = engine
            .run_completion(&long_muse_messages(&"h".repeat(24)), SamplerConfig::greedy(), false)
            .expect("비활성 1회차 완료");
        assert_eq!(first.prefill_toks, 27);
        assert!(!engine.prefix_cache.valid);
        assert_eq!(engine.committed_kv_len(), 0);

        let second = engine
            .run_completion(
                &long_muse_messages(&format!("{}i", "h".repeat(24))),
                SamplerConfig::greedy(),
                false,
            )
            .expect("비활성 2회차 완료");
        assert_eq!(second.cached_toks, 0);
        assert_eq!(second.prefill_toks, 28);

        // 빌더 오버라이드도 동일하게 비활성화한다.
        let disabled = InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
            .expect("Muse 엔진 로드")
            .with_backend(ExecutionBackend::CpuSim)
            .with_prefix_cache_enabled(false);
        assert!(!disabled.prefix_cache_enabled);
    }

    #[test]
    fn adaptive_spec_gate_thrashing_cooldown_and_env() {
        assert!(!adaptive_spec_enabled_from(None));
        assert!(!adaptive_spec_enabled_from(Some("")));
        assert!(adaptive_spec_enabled_from(Some("1")));
        assert!(adaptive_spec_enabled_from(Some(" true ")));
        assert!(adaptive_spec_enabled_from(Some("on")));
        assert!(!adaptive_spec_enabled_from(Some("0")));
        assert!(!adaptive_spec_enabled_from(Some(" 0 ")));
        assert!(!adaptive_spec_enabled_from(Some("false")));
        assert!(!adaptive_spec_enabled_from(Some("off")));

        let mut gate = AdaptiveSpecGate::new(true);
        assert!(gate.should_speculate());
        for _ in 0..3 {
            gate.record_spec_window(0);
            assert!(gate.should_speculate());
        }
        gate.record_spec_window(0);
        assert!(!gate.should_speculate());
        for _ in 0..7 {
            gate.record_single_token();
            assert!(!gate.should_speculate());
        }
        gate.record_single_token();
        assert!(gate.should_speculate());

        // 평균 0.75(3/4)는 임계치 미만, 평균 1.0(4/4)은 유지.
        let mut low = AdaptiveSpecGate::new(true);
        for _ in 0..3 {
            low.record_spec_window(1);
        }
        low.record_spec_window(0);
        assert!(!low.should_speculate());
        let mut ok = AdaptiveSpecGate::new(true);
        for _ in 0..4 {
            ok.record_spec_window(1);
            assert!(ok.should_speculate());
        }
        let mut off = AdaptiveSpecGate::new(false);
        for _ in 0..4 {
            off.record_spec_window(0);
            assert!(off.should_speculate());
        }
    }
    #[test]
    fn max_new_tokens_zero_skips_decode_and_still_stores_prompt() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_max_new_tokens(0);
        let messages = vec![ChatMessage::user("hi")];
        let stats = engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("완료");
        assert_eq!(stats.decode_toks, 0);
        assert_eq!(stats.decode_tps, 0.0);
        assert!(stats.prefill_toks > 0);
        assert_eq!(stats.output, "");

        let cached = engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("재요청 완료");
        // 레고 복원 스텁(0 토큰) → 콜드와 같은 프리필로 재계산.
        assert_eq!(cached.cached_toks, 0);
        assert_eq!(cached.prefill_toks, stats.prefill_toks);
    }

    #[test]
    fn batch_prefill_eligibility_reserves_single_token_for_decode() {
        assert!(muse_batch_prefill_eligible(16, true));
        assert!(muse_batch_prefill_eligible(64, true));
        assert!(!muse_batch_prefill_eligible(1, true));
        assert!(!muse_batch_prefill_eligible(16, false));
        assert!(!muse_batch_prefill_eligible(0, true));
        assert_eq!(MUSE_PREFILL_BATCH_ROWS, 4096);
        assert_eq!(MUSE_PREFILL_MIN_BATCH_TOKENS, 2);
    }

    #[test]
    fn cuda_graph_eligibility_is_near_m1_only() {
        assert!(muse_decode_graph_eligible(0, 32_768, 1, false));
        assert!(muse_decode_graph_eligible(32_767, 32_768, 1, false));
        assert!(!muse_decode_graph_eligible(32_768, 32_768, 1, true));
        assert!(!muse_decode_graph_eligible(10, 32_768, 4, false));
        assert!(!muse_decode_graph_eligible(10, 32_768, 17, false));
        assert!(!muse_decode_graph_eligible(10, 32_768, 1, true));
        assert!(!muse_decode_graph_eligible(0, 0, 1, false));
    }

    #[test]
    fn verify_graph_eligibility_is_near_m16_only() {
        assert!(muse_verify_graph_eligible(0, 32_768, 16, false));
        assert!(muse_verify_graph_eligible(32_752, 32_768, 16, false));
        // pos + 16 > near_kv_limit(32,768) 경계는 그래프 진입을 차단한다.
        assert!(!muse_verify_graph_eligible(32_753, 32_768, 16, false));
        assert!(!muse_verify_graph_eligible(32_760, 32_768, 16, false));
        assert!(!muse_verify_graph_eligible(u32::MAX - 1, u32::MAX, 16, false));
        assert!(!muse_verify_graph_eligible(32_768, 32_768, 16, true));
        assert!(!muse_verify_graph_eligible(10, 32_768, 1, false));
        assert!(!muse_verify_graph_eligible(10, 32_768, 15, false));
        assert!(!muse_verify_graph_eligible(10, 32_768, 17, false));
        assert!(!muse_verify_graph_eligible(10, 0, 16, false));
    }

    #[test]
    fn repeat_token_circuit_breaker_stops_decode_after_64_repeats() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_max_new_tokens(100);
        let stats = engine
            .run_completion(&[ChatMessage::user("hi")], SamplerConfig::greedy(), false)
            .expect("반복 서킷 브레이커 완료");
        let limit = crate::guards::DEFAULT_MAX_REPEAT_TOKEN.min(engine.max_context());
        assert_eq!(stats.decode_toks, limit);
        assert_eq!(stats.output.len(), limit);
        assert_eq!(stats.output, "x".repeat(limit));
    }

    #[test]
    fn stop_sequence_stops_multi_token_window_and_flushes_unmatched_pending_tail() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_max_new_tokens(10)
                .with_stop_sequences(["xx"]);
        assert_eq!(engine.stop_sequences(), &["xx".to_string()]);
        let stats = engine
            .run_completion(&[ChatMessage::user("hi")], SamplerConfig::greedy(), false)
            .expect("스톱 시퀀스 완료");
        assert_eq!(stats.output, "");
        assert_eq!(stats.decode_toks, 2);

        // 스톱 접두가 매칭되지 않고 끝나면 보류분을 잃지 않고 방출한다.
        let mut pending_engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_max_new_tokens(2)
                .with_stop_sequences(["xxy"]);
        let stats = pending_engine
            .run_completion(&[ChatMessage::user("hi")], SamplerConfig::greedy(), false)
            .expect("보류분 방출 완료");
        assert_eq!(stats.output, "xx");
        assert_eq!(stats.decode_toks, 2);
        pending_engine.set_stop_sequences(Vec::<String>::new());
        assert!(pending_engine.stop_sequences().is_empty());
    }

    #[test]
    fn non_finite_logits_are_rejected_at_sampling_stage() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드");
        let mut nan_logits = vec![f32::NAN, 10.0, 1.0];
        assert_eq!(engine.sample_logits(&mut nan_logits), 0);
        let mut inf_logits = vec![1.0, f32::INFINITY, 2.0];
        assert_eq!(engine.sample_logits(&mut inf_logits), 0);
        let mut finite = vec![0.1, 0.9, 0.2];
        assert_eq!(engine.sample_logits(&mut finite), 1);
    }

    #[test]
    fn cancel_safe_cleanup_and_spec_sync_guards_are_wired() {
        let src = include_str!("engine.rs");
        assert!(src.contains("ScopeDropGuard::new"));
        assert!(src.contains("finish_request_cleanup"));
        assert!(src.contains("self.session.synchronize()?;"));
        assert!(src.contains("df.reset_session()"));
        // 동기화 완료 후 KV/DFlash 상태가 정리되는 순서인지 확인한다.
        let fn_start = src.find("fn finish_request_cleanup").unwrap();
        let fn_end = src[fn_start..]
            .find("\n}")
            .map(|off| fn_start + off)
            .unwrap();
        let body = &src[fn_start..fn_end];
        // 2장 PP 포함 단일 드레인 진입점(스테이지 1 → 스테이지 0 순서로 동기화).
        let sync_pos = body.find("gpu.drain_streams()").unwrap();
        let dflash_pos = body.find("df.reset_session()").unwrap();
        let kv_pos = body.find("<MuseGlimmer as ModelArch>::reset_session").unwrap();
        assert!(sync_pos < dflash_pos && sync_pos < kv_pos);
        assert!(src.contains("reject_non_finite_logits"));
        assert!(src.contains("gpu_spec_verify_enabled"));
        assert!(src.contains("near_kv_window_in_bounds"));
        let cuda_src = include_str!("../../ds-cuda/src/muse_gpu_exec.rs");
        assert!(cuda_src.contains("self.stream.synchronize()?;"));
    }

    #[test]
    fn batch_argmax_and_verify_graph_wiring_contract_present() {
        let src = include_str!("engine.rs");
        assert!(src.contains("enqueue_argmax_f32_batch_kernel"));
        assert!(src.contains("enqueue_final_norm_and_lm_head_batch_kernels"));
        assert!(src.contains("capture_verify_graph"));
        assert!(src.contains("launch_verify_graph"));
        assert!(src.contains("read_argmax_tokens_and_sync"));
        assert!(src.contains("verify_greedy_argmax_ids"));
        assert!(src.contains("verify_topkp_output"));
        assert!(src.contains("enqueue_topkp_sample_verify_kernel"));
        assert!(src.contains("read_topkp_sample_and_sync"));
        assert!(src.contains("upload_sample_params"));
        assert!(src.contains("verify_graph_topkp"));
        // greedy 검증 경로는 전체 로짓 D2H를 호출하지 않는다.
        let fn_start = src.find("fn run_muse_gpu_spec_window").unwrap();
        let fn_end = src[fn_start..]
            .find("\nfn validate_muse_gpu_layers")
            .map(|off| fn_start + off)
            .unwrap();
        let body = &src[fn_start..fn_end];
        assert!(!body.contains("copy_logits_rows_d2h_and_sync"));
        // 그래프 재생 시 호스트 capture_tap이 다시 호출되지 않으므로
        // 캡처 스냅샷을 재생 직후 복원해 DFlash 링 커밋이 끊기지 않아야 한다.
        assert!(src.contains("tap_capture_snapshot"));
        assert!(src.contains("mark_taps_captured"));
        assert!(src.contains("verify_graph_taps"));
        assert!(src.contains("decode_graph_taps"));
        assert!(body.contains("mark_taps_captured"));
    }

    #[test]
    fn cpu_completion_reports_zero_cuda_graph_counters() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_max_new_tokens(1);
        let stats = engine
            .run_completion(&[ChatMessage::user("hi")], SamplerConfig::greedy(), false)
            .expect("CPU 완료");
        assert_eq!(stats.cuda_graph_hits, 0);
        assert_eq!(stats.cuda_graph_captures, 0);
    }

    #[test]
    fn backend_selection_requires_muse_and_ready_cuda() {
        assert_eq!(
            select_backend(ModelKind::Muse, ExecutionBackend::CudaSm86, true),
            ExecutionBackend::CudaSm86
        );
        assert_eq!(
            select_backend(ModelKind::Muse, ExecutionBackend::CudaSm86, false),
            ExecutionBackend::CpuSim
        );
        assert_eq!(
            select_backend(ModelKind::Muse, ExecutionBackend::CpuSim, true),
            ExecutionBackend::CpuSim
        );
    }

    #[test]
    fn explicit_cuda_request_and_cpu_override_are_safe() {
        let pack = pack_header("Muse");
        let messages = vec![ChatMessage::user("hi")];

        let mut cpu_engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_max_new_tokens(1);
        assert_eq!(cpu_engine.backend(), ExecutionBackend::CpuSim);
        let stats = cpu_engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("CPU 오버라이드 완료");
        assert_eq!(stats.decode_toks, 1);

        let requested = if muse_gpu_available() {
            ExecutionBackend::CudaSm86
        } else {
            ExecutionBackend::CpuSim
        };
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CudaSm86)
                .with_max_new_tokens(1);
        assert_eq!(engine.backend(), requested);
        let stats = engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("요청 백엔드(또는 CPU 폴백) 완료");
        assert_eq!(stats.decode_toks, 1);
    }

    #[test]
    fn muse_weights_report_unloaded_by_default() {
        let pack = pack_header("Muse");
        let engine = InferenceEngine::load(
            ModelKind::Muse,
            &pack,
            cfg_small(),
            test_tokenizer(),
        )
        .expect("Muse 엔진 로드");
        assert!(!engine.weights_loaded());
        assert_eq!(engine.vram_weights_bytes(), 0);
    }
    /// 12GB(RTX A2000 12GB / 3060) 가중치 8.5~9.8 GiB 시나리오: 실가용으로 (행, Near) 자동 산정.
    #[test]
    fn g12_fit_plan_scenarios_for_12gb_cards() {
        use crate::models::muse_glimmer::MuseMeta;
        const MIB: u64 = 1024 * 1024;
        let meta = MuseMeta::from_static().expect("Muse 메타");
        let ctx = 262_144u32;
        // 총 12,288 MiB, 예산 11,776, 기준 사용(컨텍스트·모듈) 400 MiB + 가중치.
        let avail_for = |weights_mib: u64, total_mib: u64| {
            let total = total_mib * MIB;
            let used = (400 + weights_mib) * MIB;
            ds_cuda::g12_fit_avail_bytes(total - used, total, 11_776)
        };
        let fit = |avail: u64| {
            let (r, n, plan) = g12_fit_plan(&meta, ctx, avail, None, None).expect("산정");
            let c = muse_arena_config(0, &plan).expect("아레나");
            (r, n, plan, c.kv_pool_bytes + c.scratch_bytes)
        };
        let mut prev = (u32::MAX, u32::MAX);
        for (w_mib, total) in [(8_704u64, 12_288u64), (9_216, 12_288), (9_728, 12_288), (10_035, 12_288), (10_035, 11_909)] {
            let avail = avail_for(w_mib, total);
            let (r, n, plan, bytes) = fit(avail);
            eprintln!("w={w_mib} MiB total={total} avail={} MiB → rows {r}, near {n}, arena {} MiB", avail / MIB, bytes / MIB);
            assert!(crate::models::muse_glimmer::plan::plan_muse_with_rows(&meta, &RuntimeConfig { max_context: ctx, kv_resident: n }, r).is_ok());
            assert_eq!(plan.near_cells, n);
            assert!([2048, 1024, 512].contains(&r) && [32_768, 16_384, 8_192].contains(&n));
            // 맞는 조합이면 예산 안, 가중치가 늘수록 (Near, 행)은 단조 비증가.
            if bytes <= avail {
                assert!((n, r) <= prev, "단조성 위반: {:?} -> {:?}", prev, (n, r));
            }
            prev = (n, r);
        }
        // 가중치 8.5 GiB: 32K Near 확보.
        assert_eq!(fit(avail_for(8_704, 12_288)).1, 32_768);
        // 사용자 지정 차원은 그대로 유지.
        let (r, n, _) = g12_fit_plan(&meta, ctx, 0, Some(1024), Some(16_384)).unwrap();
        assert_eq!((r, n), (1024, 16_384));
    }

    #[test]
    fn muse_arena_config_preallocates_within_default_plan_budget() {
        use crate::models::muse_glimmer::plan::plan_muse;
        use crate::models::muse_glimmer::MuseMeta;

        let meta = MuseMeta::from_static().expect("Muse 메타");
        let plan = plan_muse(&meta, &RuntimeConfig::default()).expect("Muse 메모리 계획");
        let config = muse_arena_config(15_336_821_760, &plan).expect("아레나 설정");
        assert_eq!(config.weights_bytes, 15_336_821_760);
        assert_eq!(config.align, DEVICE_ALIGN);
        assert!(config.kv_pool_bytes > 0);
        assert!(config.scratch_bytes >= plan.workspace_bytes);

        let mut arena = GenerationArena::new(config);
        let layout = arena.plan(plan.budget).expect("예산 계획 통과");
        arena.allocate(layout).expect("아레나 선할당");
        assert_eq!(arena.allocation_count(), 1);
        let regions = arena.regions().expect("영역 배치");
        assert_eq!(regions.weights.offset, 0);
        assert_eq!(regions.weights.size, layout.weights);
        assert_eq!(regions.kv_pages.offset, layout.weights);
        assert_eq!(regions.scratch.offset, layout.weights + layout.kv_pages);
    }

    #[test]
    fn compose_layer_bindings_preserves_weights_and_uses_arena_pointers() {
        use crate::models::muse_glimmer::plan::plan_muse;
        use crate::models::muse_glimmer::MuseMeta;

        let meta = MuseMeta::from_static().expect("Muse 메타");
        let cfg = RuntimeConfig {
            max_context: 128,
            kv_resident: 64,
        };
        let memory = plan_muse(&meta, &cfg).expect("Muse 메모리 계획");
        let plan = MuseExecutionPlan {
            meta: meta.clone(),
            memory,
        };
        let config = muse_arena_config(1024, &plan.memory).expect("아레나 설정");
        let mut arena = GenerationArena::new(config);
        let layout = arena.plan(plan.memory.budget).expect("예산 계획");
        arena.allocate(layout).expect("아레나 할당");
        let regions = arena.regions().expect("아레나 영역");

        let mut weight_binding = MuseLayerBindings::default();
        weight_binding.attn_norm_weight = 0x1111_0000;
        weight_binding.post_attention_norm_weight = 0x1111_1000;
        weight_binding.ffn_norm_weight = 0x2222_0000;
        weight_binding.post_ffw_norm_weight = 0x2222_2000;
        weight_binding.attn_qgkv.packed = 0x3000_0000;
        weight_binding.attn_qgkv.scales = 0x4000_0000;
        weight_binding.attn_qgkv.tensor_scale = 0.25;
        for slot in 0..ds_cuda::MUSE_PROJECTION_COUNT {
            weight_binding.projections[slot].packed = 0x3000_0000 + slot as u64 * 0x100;
            weight_binding.projections[slot].scales = 0x4000_0000 + slot as u64 * 0x100;
            weight_binding.projections[slot].tensor_scale = 0.5;
        }
        let bases = MuseArenaBases {
            kv: 0x1_0000_0000,
            scratch: 0x2_0000_0000,
            pinned: 0x3_0000_0000,
        };
        let bindings =
            compose_layer_bindings(0, &weight_binding, &regions, bases, &plan).expect("바인딩 조합");

        let mut rings = std::collections::HashSet::new();
        let mut near = std::collections::HashSet::new();
        let mut far = std::collections::HashSet::new();
        let mut scratch = std::collections::HashSet::new();
        for layer in 0..MUSE_NUM_LAYERS {
            let b = compose_layer_bindings(layer, &weight_binding, &regions, bases, &plan).unwrap();
            assert_eq!((b.far_at, b.ctx), (64, 128));
            assert!(scratch.insert(b.kv_scratch));
            if layer % 4 == 3 {
                assert!(near.insert(b.global_near));
                assert!(far.insert(b.far_host));
                assert!(b.global_near + 64 * plan.memory.kv_cell_bytes <= bases.kv + plan.memory.near_kv_bytes);
                assert!(b.far_host + 64 * plan.memory.kv_cell_bytes <= bases.pinned + plan.memory.pinned_far_kv_bytes);
            } else {
                assert!(rings.insert(b.swa_ring));
                assert!(b.swa_ring + u64::from(meta.swa_window) * plan.memory.kv_cell_bytes <= bases.kv + regions.kv_pages.size);
            }
        }
        assert_eq!((rings.len(), near.len(), far.len()), (39, 13, 13));
        assert_ne!(bindings.attn_out, bindings.projections[MuseProjection::O as usize].input);
        assert!(bindings.attn_norm_out - bindings.attn_norm_in >= u64::from(meta.hidden_size) * 4 * u64::from(meta.spec_verify_rows));

        assert_eq!(bindings.attn_norm_weight, weight_binding.attn_norm_weight);
        assert_eq!(
            bindings.post_attention_norm_weight,
            weight_binding.post_attention_norm_weight
        );
        assert_eq!(bindings.ffn_norm_weight, weight_binding.ffn_norm_weight);
        assert_eq!(
            bindings.post_ffw_norm_weight,
            weight_binding.post_ffw_norm_weight
        );
        let q_dim = u64::from(MUSE_NUM_Q_HEADS) * u64::from(meta.head_dim);
        let kv_dim = u64::from(meta.num_kv_heads) * u64::from(meta.head_dim);
        let hidden = u64::from(meta.hidden_size);
        let packed_row = hidden / 2;
        let scale_row = hidden / 16;
        let q = &bindings.projections[MuseProjection::Q as usize];
        let k = &bindings.projections[MuseProjection::K as usize];
        let v = &bindings.projections[MuseProjection::V as usize];
        assert_eq!(q.packed, 0x3000_0000);
        assert_eq!(q.scales, 0x4000_0000);
        assert_eq!(k.packed, 0x3000_0000 + 2 * q_dim * packed_row);
        assert_eq!(k.scales, 0x4000_0000 + 2 * q_dim * scale_row);
        assert_eq!(v.packed, 0x3000_0000 + (2 * q_dim + kv_dim) * packed_row);
        assert_eq!(v.scales, 0x4000_0000 + (2 * q_dim + kv_dim) * scale_row);
        assert_eq!(q.tensor_scale, 0.25);
        assert_eq!(k.tensor_scale, 0.25);
        assert_eq!(v.tensor_scale, 0.25);
        for slot in 3..MuseProjection::AttnGate as usize {
            assert_eq!(
                bindings.projections[slot].packed,
                weight_binding.projections[slot].packed
            );
            assert_eq!(
                bindings.projections[slot].scales,
                weight_binding.projections[slot].scales
            );
            assert_eq!(
                bindings.projections[slot].tensor_scale,
                weight_binding.projections[slot].tensor_scale
            );
        }
        let attn_gate = &bindings.projections[MuseProjection::AttnGate as usize];
        assert_eq!(attn_gate.packed, 0x3000_0000 + q_dim * packed_row);
        assert_eq!(attn_gate.scales, 0x4000_0000 + q_dim * scale_row);
        assert_eq!(attn_gate.tensor_scale, 0.25);
        assert_eq!(bindings.scratch_base, bases.scratch);
        assert_eq!(bindings.kv_base, bases.kv);
        assert_eq!(bindings.pinned_base, bases.pinned);
        assert!(bindings.scratch_end > bindings.scratch_base);
        assert!(bindings.kv_end > bindings.kv_base);
        assert!(bindings.pinned_end > bindings.pinned_base);
        assert_eq!(bindings.near_kv, bases.kv);
        assert_eq!(bindings.global_near, bases.kv);
        assert!(bindings.swa_ring > bindings.near_kv);
        assert_eq!(bindings.far_stage, bindings.far_host);
        assert_eq!(bindings.kv_scratch, bases.scratch);
        assert!(bindings.attn_splitkv_scratch > bases.scratch);
        assert!(bindings.attn_splitkv_scratch < bases.scratch + regions.scratch.size);
        assert_eq!(bindings.far_host, bases.pinned);
        assert!(bindings.attn_norm_in >= bases.scratch);
        assert!(
            bindings.attn_norm_in < bases.scratch + regions.scratch.size,
            "활성화 포인터가 스크래치 영역 안이어야 함"
        );
        assert_ne!(bindings.attn_norm_in, bindings.attn_norm_out);
        assert_ne!(bindings.q_rope_in, bindings.q_rope_out);
        assert_ne!(bindings.gate_i32, bindings.up_i32);
        assert_eq!(
            bindings.projections[MuseProjection::Q as usize].input,
            bindings.attn_norm_out
        );
        assert_eq!(
            bindings.projections[MuseProjection::Q as usize].output,
            bindings.q_rope_in
        );
        assert_eq!(
            bindings.projections[MuseProjection::AttnGate as usize].input,
            bindings.attn_norm_out
        );
        assert_eq!(
            bindings.projections[MuseProjection::AttnGate as usize].output,
            bindings.attn_gate_out
        );
        assert_eq!(
            bindings.projections[MuseProjection::K as usize].output,
            bindings.k_rope_in
        );
        assert_eq!(
            bindings.projections[MuseProjection::V as usize].output,
            bindings.v_in
        );
        assert_eq!(
            bindings.projections[MuseProjection::O as usize].output,
            bindings.ffn_norm_in
        );
        assert_eq!(
            bindings.projections[MuseProjection::Gate as usize].input,
            bindings.ffn_norm_q
        );
        assert_eq!(
            bindings.projections[MuseProjection::Down as usize].input,
            bindings.swiglu_out
        );
        assert_eq!(
            bindings.projections[MuseProjection::Down as usize].output,
            bindings.ffn_norm_in
        );
        assert_eq!(bindings.w8a8_weight_i8_b, 0);
        assert_eq!(bindings.w8a8_weight_scale_b, 0);
        assert_eq!(bindings.w8a8_extra_base, 0);
        assert_eq!(bindings.w8a8_extra_end, 0);
        for ptr in [
            bindings.w8a8_weight_i8,
            bindings.w8a8_weight_scale,
            bindings.w8a8_gate_weight_scale,
            bindings.w8a8_up_weight_scale,
            bindings.w8a8_act_i8,
            bindings.w8a8_act_scale,
            bindings.w8a8_out_i32,
            bindings.w8a8_out2_i32,
            bindings.w8a8_workspace,
        ] {
            assert!(ptr >= bases.scratch);
            assert!(ptr < bases.scratch + regions.scratch.size);
        }
    }

    #[test]
    fn gpu_argmax_reference_matches_cpu_greedy_contract() {
        let cases: Vec<Vec<f32>> = vec![
            vec![],
            vec![0.0],
            vec![-1.0, -2.0, -3.0],
            vec![f32::NAN, f32::NAN, f32::NEG_INFINITY],
            vec![f32::NAN, -2.0, f32::NAN, -1.5],
            vec![1.0, 3.0, 3.0, 2.0],
            vec![-0.0, 0.0, 0.0],
            vec![f32::INFINITY, 5.0, f32::INFINITY],
            vec![0.5, f32::NAN, 3.0, 1.0, 2.0, 0.75],
        ];
        for logits in cases {
            let cfg = SamplerConfig::greedy();
            let mut rng = cfg.rng();
            let mut host = logits.clone();
            let cpu = ds_core::sample_logits(&mut host, &cfg, &mut rng);
            let gpu_ref = ds_cuda::argmax_f32_ref(&logits);
            assert_eq!(gpu_ref, cpu, "logits={logits:?}");
        }

        // 실제 Muse vocab 경계: 마지막 토큰 최대 및 동점 시 낮은 ID 우선.
        let mut big = vec![-3.0f32; 202_112];
        big[202_111] = 2.0;
        assert_eq!(ds_cuda::argmax_f32_ref(&big), 202_111);
        big[123] = 2.0;
        assert_eq!(ds_cuda::argmax_f32_ref(&big), 123);
    }

    #[test]
    fn debug_logits_snapshot_collects_top5_and_nan_stats() {
        let logits = vec![0.5_f32, f32::NAN, -2.0, 3.0, 1.0, 2.0, 0.75];
        let snap = debug_logits_snapshot(&logits);
        assert_eq!(snap.top5, vec![3, 5, 4, 6, 0]);
        assert_eq!(snap.nan_count, 1);
        assert_eq!(snap.min, -2.0);
        assert_eq!(snap.max, 3.0);
        let all_nan = debug_logits_snapshot(&[f32::NAN, f32::NAN]);
        assert_eq!(all_nan.nan_count, 2);
        assert!(all_nan.min.is_nan() && all_nan.max.is_nan());
        assert!(all_nan.top5.is_empty());
    }

    #[test]
    fn spec_decode_contract_caps_k_and_commits_only_accepted_rows() {
        // 기본 off, `1`에서만 on.
        assert!(!crate::spec_decode::spec_decode_enabled_from(None));
        assert!(!crate::spec_decode::spec_decode_enabled_from(Some("0")));
        assert!(crate::spec_decode::spec_decode_enabled_from(Some("1")));

        // K는 최대 16, 검증 배치 마지막 위치가 max_context 미만이어야 한다.
        assert_eq!(effective_draft_tokens(16, 0, 128), 16);
        assert_eq!(effective_draft_tokens(32, 0, 128), 16);
        assert_eq!(effective_draft_tokens(16, 125, 128), 2);
        assert_eq!(effective_draft_tokens(16, 127, 128), 0);

        // M=17 체인 검증 메타와 수락/거절 경계.
        let meta = StepMeta::try_tree_verify(1000, 16).unwrap();
        assert_eq!(meta.valid_rows, 17);
        assert_eq!(meta.max_pos, 1016);
        let drafts: Vec<u32> = (0..16).map(|i| i as u32).collect();
        let mut target: Vec<Vec<f32>> = (0..17)
            .map(|i| {
                let mut row = vec![0.0f32; 32];
                let winner = if i == 16 { 9 } else { drafts[i] as usize };
                row[winner] = 5.0;
                row
            })
            .collect();
        let verifier = SpeculativeVerifier::new(SamplerConfig::greedy());
        let full = verifier.verify_greedy(&target, &drafts);
        assert_eq!(full.accepted_len, 16);
        assert_eq!(committed_spec_tokens(7, &full).len(), 17);
        assert_eq!(full.bonus_token, 9);

        // 16번째 위치 거절 시 앞 15개만 커밋하고 16번째 초안은 커밋되지 않는다.
        target[15] = vec![0.0; 32];
        target[15][20] = 5.0;
        let partial = verifier.verify_greedy(&target, &drafts);
        assert_eq!(partial.accepted_len, 15);
        assert_eq!(partial.bonus_token, 20);
        let committed = committed_spec_tokens(7, &partial);
        assert_eq!(committed.len(), 1 + 15);
        assert!(!committed.contains(&drafts[15]));
        assert!(!committed.contains(&partial.bonus_token));
        // 롤백은 복사가 아니라 확정 길이 전진만으로 처리한다(루트+15수락=16행).
        assert_eq!(committed.len() as u32, partial.accepted_len as u32 + 1);

        // 실패한 GPU 경로도 초안 수 17은 즉시 거부한다.
        assert!(StepMeta::try_tree_verify(0, 17).is_err());
    }

    #[test]
    fn dflash_structure_matches_actual_gpu_contract() {
        let s = crate::spec_decode::DflashStructure::muse_glimmer_15();
        assert_eq!(u64::from(s.layers), ds_cuda::DFLASH_LAYERS as u64);
        assert_eq!(s.block_size, ds_cuda::DFLASH_BLOCK_SIZE);
        assert_eq!(s.mask_token_id, ds_cuda::DFLASH_MASK_TOKEN_ID);
        assert_eq!(s.target_layers, ds_cuda::DFLASH_TARGET_LAYERS);
        assert_eq!(u64::from(s.hidden_size), ds_cuda::DFLASH_HIDDEN_SIZE);
        assert_eq!(
            u64::from(s.intermediate_size),
            ds_cuda::DFLASH_INTERMEDIATE_SIZE
        );
        assert_eq!(u64::from(s.num_attention_heads), ds_cuda::DFLASH_NUM_Q_HEADS as u64);
        assert_eq!(u64::from(s.num_kv_heads), ds_cuda::DFLASH_NUM_KV_HEADS as u64);
        assert_eq!(u64::from(s.head_dim), ds_cuda::DFLASH_HEAD_DIM as u64);
        assert_eq!(u64::from(s.vocab_size), ds_cuda::DFLASH_VOCAB_SIZE);
        assert_eq!(s.selector_rank, ds_cuda::DFLASH_SELECTOR_RANK);
        assert_eq!(s.selector_top_k, ds_cuda::DFLASH_SELECTOR_TOP_K);
        assert_eq!(s.sliding_window, ds_cuda::DFLASH_SLIDING_WINDOW);
        assert_eq!(s.conv_kernel, ds_cuda::DFLASH_CONV_KERNEL);
        assert_eq!(s.conv_group, ds_cuda::DFLASH_CONV_GROUP);
    }

    #[test]
    fn verify_topkp_output_maps_accepted_prefix_and_bonus() {
        // 전부 수락: accepted_len=3, bonus는 마지막 행(토큰 9).
        let drafts = [3u32, 4, 5];
        let tokens = [3u32, 4, 5, 9];
        let res = verify_topkp_output(&drafts, &tokens, 3).expect("전부 수락 매핑");
        assert_eq!(res.accepted_len, 3);
        assert_eq!(res.accepted_tokens, vec![3, 4, 5]);
        assert_eq!(res.bonus_token, 9);

        // 중간 거절: accepted_len=1, bonus는 첫 거절 행 잔여 샘플(토큰 8).
        let tokens = [3u32, 8, 5, 9];
        let res = verify_topkp_output(&drafts, &tokens, 1).expect("부분 수락 매핑");
        assert_eq!(res.accepted_len, 1);
        assert_eq!(res.accepted_tokens, vec![3]);
        assert_eq!(res.bonus_token, 8);

        // 0 수락: bonus는 0행 잔여 샘플.
        let tokens = [7u32, 8, 5, 9];
        let res = verify_topkp_output(&drafts, &tokens, 0).expect("0 수락 매핑");
        assert_eq!(res.accepted_len, 0);
        assert!(res.accepted_tokens.is_empty());
        assert_eq!(res.bonus_token, 7);

        // 수락 개수 초과/토큰 불일치/행 수 부족은 안전하게 None.
        assert!(verify_topkp_output(&drafts, &[3, 4, 5, 9], 4).is_none());
        assert!(verify_topkp_output(&drafts, &[3, 4, 5, 9], 1).is_none());
        assert!(verify_topkp_output(&drafts, &[3, 4, 5], 2).is_none());
        assert!(verify_topkp_output(&[0u32; 16], &[0u32; 17], 0).is_none());
    }

    #[test]
    fn dflash_draft_graph_is_cleared_only_on_weight_reload() {
        let src = include_str!("engine.rs");
        let start = src.find("fn load_vram_weights(").unwrap();
        let rest = &src[start..];
        let end = rest.find("\n    fn ").unwrap();
        let body = &rest[..end];
        let clear = body
            .find("df.clear_draft_graphs();")
            .expect("가중치 재적재 시 드래프터 그래프 해제 누락");
        let drop_dflash = body
            .find("self.dflash = None;")
            .expect("드래프터 상태 해제 누락");
        assert!(clear < drop_dflash);
        let reset_start = src.find("fn reset_model_session(&mut self)").unwrap();
        let reset_rest = &src[reset_start..];
        let reset_end = reset_rest.find("\n    fn ").unwrap();
        let reset_body = &reset_rest[..reset_end];
        assert!(reset_body.contains("df.reset_session();"));
        assert!(!reset_body.contains("clear_draft_graphs"));
    }

    #[test]
    fn m32_tree_window_uses_gpu_topk_gpu_sampling_and_single_graph() {
        let src = include_str!("engine.rs");
        let fn_start = src.find("fn run_muse_gpu_tree_window").unwrap();
        let fn_end = src[fn_start..]
            .find("\nfn validate_muse_gpu_layers")
            .map(|off| fn_start + off)
            .unwrap();
        let body = &src[fn_start..fn_end];
        // 26 MB 로짓 D2H 완전 제거: tree window 본문에 로짓 호스트/전체 D2H가 없다.
        assert!(!body.contains("copy_logits_rows_d2h_and_sync"));
        assert!(!body.contains("logits_host"));
        assert!(!body.contains("final_norm_and_lm_head_batch("));
        assert!(!body.contains("sample_tree_rejection"));
        for needle in [
            "upload_tree_verify_meta",
            "enqueue_tree_topk_kernel",
            "enqueue_tree_verify_sample_kernel",
            "read_tree_verify_result_and_sync",
            "capture_tree_verify_graph",
            "launch_tree_verify_graph",
            "GraphBucket::M32",
            "MUSE_TREE_VERIFY_GRAPH_ROWS",
            "tree_verify_path_indices_ptr",
            "commit_tree_kv_path_device",
            "commit_dflash_rows_path_device",
            "tree_verify_graph_state",
            "tree_verify_graph_taps",
        ] {
            assert!(body.contains(needle), "M32 트리 창 계약 누락: {needle}");
        }
        // 그래프 재생 시 캡처 스냅샷을 복원하고 H2D 메타데이터만 갱신한다.
        assert!(src.contains("fn upload_tree_verify_meta"));
        assert!(src.contains("tree_verify_graph_capture_failed"));
        assert!(src.contains("tree_verify_graph_topkp"));
        // M=32 검증 경로가 W8A8/M64 프리필로 빠지지 않도록 명시 차단한다.
        let cuda_src = include_str!("../../ds-cuda/src/muse_gpu_exec.rs");
        assert!(cuda_src.contains("muse_w8a8_prefill_eligible_for"));
        assert!(cuda_src.contains("muse_m32_verify_isolated_from_w8a8"));
        assert!(cuda_src.contains("검증 창은 W8A8/M64 프리필 경로를 사용할 수 없습니다"));
    }

    #[test]
    fn ddtree_noncontiguous_commit_gather_matches_linear_chain() {
        // M=16 직선 체인 rows [0,1,2]와 DDTree 비연속 경로 [0,2,7]의
        // KV/DFlash 탭 압축 Gather 결과가 바이트 단위로 일치함을 잠근다.
        const ROWS: usize = 32;
        const ROW_BYTES: usize = 24;
        let chain_src: Vec<Vec<u8>> = (0..3)
            .map(|r| (0..ROW_BYTES).map(|b| (r * 37 + b * 11 + 3) as u8).collect())
            .collect();
        // 트리 스크래치: 노드 0/2/7에 체인 0/1/2의 셀을 동일하게 넣고
        // 나머지 노드는 다른 값으로 채워 형제/비경로 노드가 섞이지 않음을 확인한다.
        let mut tree_scratch: Vec<Vec<u8>> = (0..ROWS)
            .map(|r| (0..ROW_BYTES).map(|b| (r * 5 + b + 0x80) as u8).collect())
            .collect();
        tree_scratch[0] = chain_src[0].clone();
        tree_scratch[2] = chain_src[1].clone();
        tree_scratch[7] = chain_src[2].clone();
        let tree_path = [0usize, 2, 7];
        let gather = |src: &[Vec<u8>], indices: &[usize]| -> Vec<Vec<u8>> {
            indices.iter().map(|&idx| src[idx].clone()).collect()
        };
        let chain_compact = gather(&chain_src, &[0, 1, 2]);
        let tree_compact = gather(&tree_scratch, &tree_path);
        assert_eq!(chain_compact, tree_compact);
        assert_ne!(tree_compact[1], tree_scratch[1]);
        assert_ne!(tree_compact[2], tree_scratch[3]);

        // 커널은 디바이스 경로 인덱스를 읽어 KV 셀과 DFlash 탭을 Gather한다.
        let kv = include_str!("../../../kernels/sm86/kv_stage.cu");
        assert!(kv.contains("const int32_t node = path_nodes[step];"));
        assert!(kv.contains("start_pos + step"));
        let dflash = include_str!("../../../kernels/sm86/dflash2.cu");
        assert!(dflash.contains("dflash_tap_gather_rows_kernel"));
        assert!(dflash.contains("const int32_t node = indices[i];"));
        let cuda_src = include_str!("../../ds-cuda/src/muse_gpu_exec.rs");
        assert!(cuda_src.contains("commit_tree_kv_path_device"));
        assert!(cuda_src.contains("commit_rows_path_device"));
        assert!(cuda_src.contains("CommitPathSelection::Device"));
    }

    #[test]
    fn ddtree_rope_p0_depth_and_ancestor_mask_wiring_is_locked() {
        // RoPE는 노드별 `p0 + depth[i]` 위치를 사용하고, attention은
        // ancestor_mask로 형제 노드를 차단한다.
        let depths = [0u32, 1, 1, 2, 2, 2, 2, 2];
        let masks = [
            (1u32 << 0),
            (1u32 << 0) | (1u32 << 1),
            (1u32 << 0) | (1u32 << 2),
            (1u32 << 0) | (1u32 << 1) | (1u32 << 3),
            (1u32 << 0) | (1u32 << 1) | (1u32 << 4),
            (1u32 << 0) | (1u32 << 2) | (1u32 << 5),
            (1u32 << 0) | (1u32 << 2) | (1u32 << 6),
            (1u32 << 0) | (1u32 << 2) | (1u32 << 7),
        ];
        let meta = StepMeta::tree_nodes(1000, &depths, &masks).unwrap();
        for (i, _) in depths.iter().enumerate() {
            assert_eq!(meta.pos[i], 1000 + depths[i]);
            assert_eq!(meta.tree_mask[i], masks[i]);
        }
        // 같은 부모의 형제 노드는 서로의 비트를 갖지 않는다(형제 오염 차단).
        assert_eq!(masks[1] & (1u32 << 2), 0);
        assert_eq!(masks[2] & (1u32 << 1), 0);
        assert_eq!(masks[3] & (1u32 << 4), 0);
        assert_eq!(masks[4] & (1u32 << 3), 0);
        assert_eq!(masks[5] & (1u32 << 6), 0);
        assert_eq!(masks[6] & (1u32 << 5), 0);
        let rope = include_str!("../../../kernels/sm86/rmsnorm_rope.cu");
        assert!(rope.contains("const int pos = positions[blockIdx.x]"));
        assert!(rope.contains("table[(h / heads)*64 + d]"));
        let attn = include_str!("../../../kernels/sm86/attn_sm86.cu");
        assert!(attn.contains("const uint32_t mask = ancestor_mask[row];"));
        assert!(attn.contains("(mask & (1u << j)) == 0u"));
        let engine_src = include_str!("engine.rs");
        assert!(engine_src.contains("write_step_positions(&meta.pos[..rows], &meta.tree_mask[..rows]"));
    }

    #[test]
    fn pre_set_cancel_flag_aborts_prefill_with_cancelled_error() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_max_new_tokens(4);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        engine.set_cancel_flag(Some(cancel));
        let messages = vec![ChatMessage::user("hi")];
        let err = engine
            .run_completion_with_callback(&messages, SamplerConfig::greedy(), false, |_| true)
            .expect_err("사전 취소 플래그는 Cancelled 반환");
        assert!(matches!(err, EngineError::Cancelled), "예상 Cancelled, 실제 {err:?}");

        // 취소 후 정리되어 다음 정상 요청이 성공해야 한다.
        let ok = engine
            .run_completion_with_callback(&messages, SamplerConfig::greedy(), false, |_| true)
            .expect("취소 후 후속 요청 성공");
        assert!(ok.decode_toks > 0);
    }

    #[test]
    fn mid_decode_cancel_flag_stops_early_and_allows_clean_next_request() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_max_new_tokens(8);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        engine.set_cancel_flag(Some(cancel.clone()));
        let messages = vec![ChatMessage::user("hi")];
        let mut chunks = 0usize;
        let stats = engine
            .run_completion_with_callback(&messages, SamplerConfig::greedy(), false, |_| {
                chunks += 1;
                cancel.store(true, std::sync::atomic::Ordering::Release);
                true
            })
            .expect("디코드 중 취소 정상 종료");
        assert!(chunks >= 1);
        assert!(stats.decode_toks < 8, "조기 중단 예상: {}", stats.decode_toks);

        let next = engine
            .run_completion_with_callback(&messages, SamplerConfig::greedy(), false, |_| true)
            .expect("후속 요청 정상 완료");
        assert_eq!(next.decode_toks, 8);
    }

    #[test]
    fn cancel_flag_never_commits_partial_state_to_prefix_cache() {
        let pack = pack_header("Muse");
        let msgs = long_muse_messages(&"h".repeat(24));
        let extended = long_muse_messages(&format!("{}i", "h".repeat(24)));
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_prefix_cache_enabled(true)
                .with_max_new_tokens(4);

        // (a) 프리필 진입 전 취소: Prefix 슬롯·KV·취소 플래그가 모두 정리된다.
        let warm = engine.run_completion(&msgs, SamplerConfig::greedy(), false).expect("워밍 요청");
        assert!(warm.decode_toks > 0);
        engine.set_cancel_flag(Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true))));
        let err = engine
            .run_completion(&extended, SamplerConfig::greedy(), false)
            .expect_err("프리필 취소");
        assert!(matches!(err, EngineError::Cancelled), "예상 Cancelled, 실제 {err:?}");
        assert!(!engine.prefix_cache.valid, "취소된 요청은 Prefix 슬롯을 남기지 않는다");
        assert_eq!(engine.committed_kv_len(), 0);
        assert!(engine.cancel_flag.is_none(), "요청 종료 시 취소 플래그 해제");
        let after = engine.run_completion(&extended, SamplerConfig::greedy(), false).expect("취소 후 요청");
        assert_eq!(after.cached_toks, 0);
        assert_eq!(after.prefill_toks, 28);

        // (b) 디코드 도중 취소: 부분 생성 KV가 Prefix 슬롯으로 승격되지 않는다.
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        engine.set_cancel_flag(Some(flag.clone()));
        let partial = engine
            .run_completion_streaming(&msgs, SamplerConfig::greedy(), false, |_| {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                true
            })
            .expect("디코드 취소는 부분 통계로 정상 종료");
        assert!(partial.decode_toks < 4);
        assert!(!engine.prefix_cache.valid);
        assert_eq!(engine.committed_kv_len(), 0);
        let next = engine.run_completion(&extended, SamplerConfig::greedy(), false).expect("후속 요청");
        assert_eq!(next.cached_toks, 0);
        assert_eq!(next.decode_toks, 4);
    }

    #[test]
    fn cancelled_error_text_round_trips_through_cuda_layer() {
        assert!(ds_cuda::is_cancelled_err(ds_cuda::CANCELLED_ERR));
        assert!(ds_cuda::is_cancelled_err(&format!("Qwen4 프리필 실패: {}", ds_cuda::CANCELLED_ERR)));
        assert!(!ds_cuda::is_cancelled_err("Qwen4 청크 프리필 실패: OOM"));
    }
}
