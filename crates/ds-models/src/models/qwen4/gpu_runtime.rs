//! Qwen4 GPU 서빙 런타임(Phase 2C-1).
//!
//! `Qwen4Weights` + `Qwen4Exec`(AR M=1 단일 Graph / M=8 검증창) + `ChunkPrefill`(M=2048) +
//! `Qwen4Drafter`(DFlash2 5층) + 적응형 Spec 게이트를 하나의 요청 오케스트레이터로 묶는다.
//! Muse-Glimmer 경로는 전혀 건드리지 않는 Qwen4 전용 모듈이다.
//!
//! ## 요청 생명주기
//! 1. [`Qwen4GpuRuntime::begin_request`]: 프롬프트 전체를 리셋 후 프리필(≤64토큰은 M=8 창,
//!    그 외 M=2048 청크)하고 첫 토큰(탐욕 argmax 또는 샘플링)을 계산한다.
//! 2. [`Qwen4GpuRuntime::step_decode`]: 엔진이 토큰을 확정 요청할 때마다 1라운드를 실행한다.
//!    - 탐욕 + DFlash2 + Spec: M=8 검증창 투기적 디코드(무손실).
//!    - 샘플링(T>0) · 페널티 활성 · 드래프터 없음: AR M=1 샘플링.
//!    - 적응형 Spec(`DS_ADAPTIVE_SPEC`, 기본 1): 최근 6라운드 수락 초안 평균 < 0.9면 AR로
//!      전환하고, 40토큰마다(또는 코드/JSON 패턴 출현 시) 1~2라운드 Spec 프로브 후
//!      평균 ≥ 1.2면 Spec으로 복귀한다. AR 구간의 타깃 탭(row0)은 드래프터 컨텍스트에
//!      동기화해 프로브 시 상태 정합성을 보장한다.
//! 3. [`Qwen4GpuRuntime::end_request`]: 스트림 동기화 후 KV/GDN/PLE/QSA/드래프터 상태를 초기화한다.

mod pp;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::Instant;

use ds_core::{
    filtered_probs_sparse, proposal_probs_sparse, rejection_verify_step, sample_sparse, CommittedWindow,
    Sampler as CoreSampler, SamplerConfig, SparseDist, SparseDistError, SparseRejection,
};

use ds_cuda::driver::{CudaDriver, CUcontext, DeviceBuf};
use ds_cuda::qwen4_chunk_prefill::ChunkPrefill;
use ds_cuda::qwen4_dflash::{Qwen4Drafter, SpecStats};
use ds_cuda::qwen4_dflash_ref::DF_BLOCK;
use ds_cuda::qwen4_batch::BatchInput;
use ds_cuda::qwen4_gpu_exec::{ExecConfig, PrefixStateBuf, Qwen4Exec};
use ds_cuda::qwen4_vision::{
    qwen4_build_mrope_positions, Qwen4VisionExec, Q4V_OUT_DIM, QWEN4_IMAGE_TOKEN_ID,
};
use ds_cuda::qwen4_weights::Qwen4Weights;

use super::loader::ko_gate_alpha_from;
use super::prefix_shared::PrefixLru;
use super::slots;

/// 기본 512K 컨텍스트(INT8 KV + DFlash2 + 116 MiB O(1) GPU Prefix 캐시, 피크 VRAM ~22,493 MiB ≤ 23,000 MiB).
pub const QWEN4_DEFAULT_CTX: usize = 524_288;
/// FP16 KV 폴백 및 Windows WDDM/중간 여유 VRAM 시 기본 안전 컨텍스트(256K).
pub const QWEN4_FP16_DEFAULT_CTX: usize = 262_144;
/// 512K INT8 / 256K FP16 자동 선택에 필요한 최소 가용 VRAM(MiB).
pub const QWEN4_AUTO_512K_FREE_MIB: u64 = 22_500;
/// 256K INT8 자동 선택에 필요한 최소 가용 VRAM(MiB, Windows WDDM 24GB 대응).
pub const QWEN4_AUTO_256K_FREE_MIB: u64 = 20_000;
/// 64K INT8 자동 선택에 필요한 최소 가용 VRAM(MiB).
pub const QWEN4_AUTO_64K_FREE_MIB: u64 = 17_500;
/// 116 MiB GPU Prefix 스냅샷 캐시를 자동 활성화할 최소 가용 VRAM(MiB).
pub const QWEN4_PREFIX_CACHE_MIN_FREE_MIB: u64 = 16_000;
/// 이 길이 이하 프롬프트는 M=8 창 프리필, 초과는 ChunkPrefill(cuBLAS GEMM)을 사용한다.
pub const QWEN4_SHORT_PREFILL_MAX: usize = 64;
/// 청크 프리필 청크 크기.
pub const QWEN4_CHUNK_PREFILL_M: usize = 2048;
/// 적응형 Spec 슬라이딩 윈도 라운드 수.
const ADAPT_WINDOW: usize = 24;
/// AR 전환 임계(최근 윈도 평균 수락 초안 토큰; AR 7.3ms vs Spec 12.0ms에서 T=0/T>0 분산 고려 안전 임계).
const ADAPT_DOWN_AVG: f64 = 0.35;
/// Spec 복귀 임계(프로브 평균 수락 초안 토큰).
const ADAPT_UP_AVG: f64 = 0.55;
/// AR 구간 Spec 프로브 주기(토큰).
const ADAPT_PROBE_INTERVAL: usize = 16;
/// 프로브 최대 라운드 수.
const ADAPT_PROBE_MAX_ROUNDS: usize = 2;
/// 검증창 크기(= DFlash2 블록 크기 8).
const VERIFY_M: usize = DF_BLOCK;

/// `DS_SPEC_DECODE` 해석(Qwen4 기본 ON, `0`/`false`/`off`/`no`면 OFF).
pub fn qwen4_spec_decode_enabled_from(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0") | Some("false") | Some("off") | Some("no")
    )
}

/// 드래프트 통합 후 GPU0 B=4에서 AR 401.14 → Spec 487.82 tok/s.
/// 0은 배치 AR, 2·3은 명시 상한, 미지정·1·그 외는 4슬롯까지 허용한다.
pub fn qwen4_batch_spec_max_b_from(raw: Option<&str>) -> usize {
    match raw.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(0) => 0,
        Some(n @ 2..=3) => n,
        _ => ds_cuda::qwen4_slots::QWEN4_MAX_SLOTS,
    }
}

/// 공통 `sample_gumbel_max_top_k`의 greedy 임계(`T <= 0.01` 또는 비유한 → argmax).
fn spec_greedy_t(t: f32) -> bool {
    !(t.is_finite() && t > 0.01)
}

/// `DS_ADAPTIVE_SPEC` 해석(Qwen4 기본 ON, `0`/`false`/`off`/`no`면 OFF).
pub fn qwen4_adaptive_spec_enabled_from(raw: Option<&str>) -> bool {
    qwen4_spec_decode_enabled_from(raw)
}

/// `DS_PREFIX_CACHE` 해석(기본 ON — 116 MiB O(1) GPU Prefix 스냅샷 캐시, `0`/`false`/`off`/`no`면 OFF).
pub fn qwen4_prefix_cache_enabled_from(raw: Option<&str>) -> bool {
    qwen4_spec_decode_enabled_from(raw)
}

/// `DS_KV_DTYPE` 해석(Q2 기본 `int8`, `fp16`/`f16`/`16` 지정 시 FP16 폴백).
pub fn qwen4_kv_fp16_from(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("fp16") | Some("f16") | Some("16")
    )
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("true") | Some("on") | Some("yes")
    )
}

/// 요청의 반복/존재 페널티(메타 점수가 아닌 Qwen4 샘플링 전용).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4Penalties {
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
}

impl Default for Qwen4Penalties {
    fn default() -> Self {
        Self {
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
        }
    }
}

impl Qwen4Penalties {
    fn active(&self) -> bool {
        (self.repeat_penalty > 0.0 && (self.repeat_penalty - 1.0).abs() > 1e-9)
            || self.presence_penalty.abs() > 1e-9
    }
}

/// `/health` 등에 노출할 Qwen4 런타임 정적 정보.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4RuntimeInfo {
    pub model_kind: &'static str,
    pub ctx: usize,
    pub spec_decode: bool,
    pub adaptive_spec: bool,
    pub ko_gate_alpha: f32,
    pub ko_gate_loaded: bool,
    pub qsa_budget: u32,
    pub kv_dtype: &'static str,
    pub prefix_cache: bool,
    pub vram_weights_bytes: u64,
    pub cublas: bool,
    /// 동시 실행 슬롯 수(`DS_MAX_RUNNING`, 기본 1). `ctx`는 슬롯당 컨텍스트.
    pub max_running: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecMode {
    Spec,
    Ar,
}

struct ReqState {
    /// 커밋된 토큰 + 현재 root(인덱스 `committed`).
    seq: Vec<u32>,
    /// KV/GDN에 커밋된 토큰 수(= root 위치).
    committed: usize,
    /// 아직 KV에 커밋되지 않은 다음 타깃 토큰.
    root: u32,
    /// 호스트 로짓 샘플링 경로(T>0 또는 페널티 활성)면 true.
    sampling: bool,
    penalties: Qwen4Penalties,
    /// 프롬프트+컨텍스트 토큰 등장 횟수(repeat_penalty).
    counts: HashMap<u32, u32>,
    /// counts 키 목록(GPU 페널티 커널 입력, 중복 없음).
    counts_keys: Vec<u32>,
    /// 생성 토큰 등장 집합(presence_penalty).
    gen_seen: HashMap<u32, u32>,
    /// gen_seen 키 목록(GPU 페널티 커널 입력, 중복 없음).
    gen_keys: Vec<u32>,
    /// AR 구간에서 드래프터 컨텍스트에 아직 커밋하지 않은 타깃 탭 행 수.
    ctx_pending: usize,
    /// 배치의 첫 탭에 대응하는 위치.
    ctx_sync_pos: usize,
    /// 직전 Spec 라운드 종료 시 다음 라운드의 `draft_run`을 비동기 프리페치했는지 여부.
    prefetched_draft: bool,
    /// Suffix 매칭 오발 시 짧은 쿨다운(라운드 수).
    suffix_cooldown: usize,
    mode: SpecMode,
    /// Spec 모드 최근 6라운드 수락 초안 토큰(0..7).
    history: VecDeque<u32>,
    /// 마지막 프로브 이후 AR 토큰 수.
    ar_tokens: usize,
    /// 남은 프로브 라운드 수.
    probe_left: usize,
    /// 현재 프로브 라운드들의 수락 초안 토큰.
    probe_accepted: Vec<u32>,
    /// 코드 펜스/JSON 패턴 감지로 프로브 조기 트리거.
    probe_hint: bool,
    /// 진단 로그용 라운드/토큰 카운터(요청 1건).
    log_rounds: u64,
    log_spec_rounds: u64,
    log_ar_rounds: u64,
    log_tokens: u64,
    log_acc: u64,
    log_prop: u64,
}

impl ReqState {
    fn note_context_token(&mut self, token: u32) {
        if !self.counts.contains_key(&token) {
            self.counts_keys.push(token);
        }
        *self.counts.entry(token).or_insert(0) += 1;
        if !self.gen_seen.contains_key(&token) {
            self.gen_keys.push(token);
        }
        *self.gen_seen.entry(token).or_insert(0) += 1;
    }

    fn note_ar_round(&mut self) {
        self.log_rounds += 1;
        self.log_ar_rounds += 1;
        self.log_tokens += 1;
    }

    fn note_spec_round(&mut self, acc: u32, tokens: usize) {
        self.log_rounds += 1;
        self.log_spec_rounds += 1;
        self.log_acc += u64::from(acc);
        self.log_prop += (VERIFY_M - 1) as u64;
        self.log_tokens += tokens as u64;
    }

    fn apply_penalties(&self, logits: &mut [f32]) {
        let p = self.penalties;
        if p.repeat_penalty > 0.0 && (p.repeat_penalty - 1.0).abs() > 1e-9 {
            for (&tok, _) in self.counts.iter() {
                if let Some(v) = logits.get_mut(tok as usize) {
                    if *v > 0.0 {
                        *v /= p.repeat_penalty;
                    } else {
                        *v *= p.repeat_penalty;
                    }
                }
            }
        }
        if p.presence_penalty.abs() > 1e-9 {
            for &tok in self.gen_seen.keys() {
                if let Some(v) = logits.get_mut(tok as usize) {
                    *v -= p.presence_penalty;
                }
            }
        }
    }
}

struct PrefixCacheSlot {
    buf: PrefixStateBuf<'static>,
    tokens: Vec<u32>,
}

/// Qwen4 GPU 실행기·가중치·드래프터·청크 프리필을 소유하는 서빙 런타임.
///
/// PP는 두 GPU의 자원을 직접 소유한다. 단일 GPU는 프로세스 수명 동안 유지하도록 `Box::leak`로 'static 참조를 만든다
/// (서버는 프로세스당 단일 Qwen4 모델만 적재). 모든 GPU 진입점에서 호출 스레드에
/// Primary Context를 바인딩하므로 `spawn_blocking` 스레드 풀에서 안전하게 호출된다.
pub struct Qwen4GpuRuntime {
    pp: Option<pp::Pipeline>,
    drv: &'static CudaDriver,
    cx: usize,
    weights: &'static Qwen4Weights<'static>,
    exec: &'static Qwen4Exec<'static>,
    drafter: Option<&'static Qwen4Drafter<'static, 'static>>,
    chunk: Option<&'static ChunkPrefill<'static, 'static>>,
    vision: Option<&'static Qwen4VisionExec<'static>>,
    vision_max_tokens: Option<usize>,
    /// 이미지 임베딩 캐시(모델 무관, ds-core 공유).
    image_embed_cache: ds_core::vision_cache::ImageEmbedCache,
    ctx: usize,
    adaptive_spec: bool,
    ko_gate_alpha: f32,
    ko_gate_loaded: bool,
    qsa_budget: u32,
    kv_dtype: &'static str,
    model_dir: PathBuf,
    adapt_window: usize,
    adapt_down_avg: f64,
    adapt_up_avg: f64,
    adapt_probe_interval: usize,
    adapt_probe_max: usize,
    spec_log: bool,
    cond_sample: bool,
    cond_beta: f32,
    use_suffix: bool,
    use_tree: bool,
    tree_edge_scale: f32,
    prefix_cache: Option<PrefixCacheSlot>,
    req: Option<ReqState>,
    /// 동시 실행 슬롯 수(`DS_MAX_RUNNING`).
    max_running: usize,
    /// C4: 슬롯별 디코드 상태 보관소(활성 슬롯 처리 중에는 `req`로 옮겨진다).
    slot_reqs: Vec<Option<ReqState>>,
    /// C4: 슬롯별 진행 중 bounded 프리필.
    slot_prefill: Vec<Option<SlotPrefill>>,
    /// C4: 직전 작업이 이 슬롯의 B=1 디코드였는가(그 사이 다른 작업이 없으면 드래프트 프리페치를 그대로 쓴다).
    slot_last_b1: Option<usize>,
    /// C4-P27-1: `DS_QWEN4_BATCH_SPEC` → 배치 Spec 최대 B(0 = 끔, 기본 4).
    batch_spec_max_b: usize,
    /// C4-P2.5A: 다중 슬롯 공유 Prefix LRU(`DS_MAX_RUNNING ≥ 2`, `DS_SHARED_PREFIX_MIB`, 0이면 비활성).
    shared_prefix: PrefixLru<DeviceBuf<'static>>,
    /// C4-P2.5A: 슬롯별 공유 Prefix 복원 토큰 수(`cached_tokens` 보고).
    slot_cached: Vec<usize>,
}

/// C4 슬롯 프리필 진행 상태(bounded chunk로 나눠 전진).
struct SlotPrefill {
    prompt: Vec<u32>,
    pos: usize,
    /// 청크 프리필 구간 끝(`0..chunk_end`). 나머지 `chunk_end..len`은 M=8 검증창 꼬리([`slot_prefill_plan`]).
    chunk_end: usize,
    /// C4-P26-1: 시스템 프롬프트 경계 체크포인트(`sys_end & !3`, `256 ≤ · < chunk_end`, `≤ near_cap`).
    /// 이 위치에서도 공유 Prefix를 저장해 같은 시스템 + 다른 질문 요청이 적중하게 한다.
    sys_checkpoint: Option<usize>,
    pen: Qwen4Penalties,
    sampling: bool,
    need_host_logits: bool,
}

/// 단독 경로(Prefix MISS)와 같은 프리필 방식 분할 → `(청크 구간 끝, 마지막 창 행 수)`.
/// ≤64토큰은 전부 검증창, 256+ 비정렬은 4-정렬 체크포인트까지 청크 + 꼬리 창, 그 외는 전부 청크.
/// 같은 분할을 써야 다중 슬롯 출력이 단독(DS_MAX_RUNNING=1) 출력과 비트 동일하다(청크 GEMM과 검증창 산술이 다름).
fn slot_prefill_plan(len: usize) -> (usize, usize) {
    if len <= QWEN4_SHORT_PREFILL_MAX {
        let r = len % VERIFY_M;
        (0, if r == 0 { VERIFY_M } else { r })
    } else if len >= 256 && len % 4 != 0 {
        let chk = (len - 1) & !3;
        (chk, len - chk)
    } else {
        (len, 1)
    }
}

/// 페널티 입력 정규화(비정상 값 → 중립).
fn sanitize_penalties(p: Qwen4Penalties) -> Qwen4Penalties {
    Qwen4Penalties {
        repeat_penalty: if p.repeat_penalty > 0.0 && p.repeat_penalty.is_finite() { p.repeat_penalty } else { 1.0 },
        presence_penalty: if p.presence_penalty.is_finite() { p.presence_penalty } else { 0.0 },
    }
}

// SAFETY: 런타임은 `InferenceEngine`의 단일 소유자이며 서버에서는 뮤텍스로 직렬화된다.
// 각 GPU 호출 전에 Primary Context를 현재 스레드에 바인딩한다.
unsafe impl Send for Qwen4GpuRuntime {}

impl Qwen4GpuRuntime {
    /// 모델 디렉토리(`model.fitq`)와 선택 드래프터 디렉토리(`drafter.fitq`)를 적재한다.
    pub fn open(
        model_path: &Path,
        drafter_path: Option<&Path>,
        ctx_request: usize,
    ) -> Result<Self, String> {
        let dir = normalize_model_dir(model_path)?;
        let kv_fp16 = qwen4_kv_fp16_from(std::env::var("DS_KV_DTYPE").ok().as_deref());
        let devices = ds_cuda::parse_pp_devices(std::env::var("DS_PP_DEVICES").ok().as_deref())?;
        let max_running = slots::parse_max_running(std::env::var("DS_MAX_RUNNING").ok().as_deref())?;
        if devices.is_some() {
            pp::validate(max_running, dir.join("fitq_manifest.json").is_file())?;
        }
        let drv0 = CudaDriver::load().map_err(|e| format!("CUDA 드라이버 로드 실패: {e}"))?;
        drv0.init().map_err(|e| format!("CUDA 초기화 실패: {e}"))?;
        let t0 = Instant::now();
        let (drv, cx_addr, weights, free_mib, mut pp) = if let Some(devices) = devices {
            let pp = pp::Pipeline::load(drv0, devices, &dir)?;
            let (drv, cx, weights) = pp.stage0();
            (drv, cx, weights, Some(pp.free_mib()), Some(pp))
        } else {
            let dev = drv0.device(0).map_err(|e| format!("CUDA 디바이스 조회 실패: {e}"))?;
            let cx = drv0
                .primary_ctx_retain(dev)
                .map_err(|e| format!("CUDA Primary Context 획득 실패: {e}"))?;
            drv0.ctx_set_current(cx)
                .map_err(|e| format!("CUDA 컨텍스트 설정 실패: {e}"))?;
            let free_mib = drv0
                .mem_get_info()
                .ok()
                .map(|(free, _total)| free / (1024 * 1024));
            let drv: &'static CudaDriver = Box::leak(Box::new(drv0));
            let cx_addr = cx as usize;
            let weights: &'static Qwen4Weights<'static> = Box::leak(Box::new(
                Qwen4Weights::load(drv, &dir).map_err(|e| format!("Qwen4 가중치 적재 실패: {e}"))?,
            ));
            (drv, cx_addr, weights, free_mib, None)
        };
        let budget = std::env::var("DS_VRAM_BUDGET_MIB").ok()
            .and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0);
        let free_mib = if weights.fitq_version == 2 {
            free_mib.map(|f| f.min(budget.unwrap_or(f))).or(budget)
        } else { free_mib };
        let ctx_env = std::env::var("DS_QWEN4_CTX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0);
        if pp.is_some() && ctx_env.is_some_and(|n| n > slots::QWEN4_CTX_LIMIT) {
            return Err("Qwen4 PP DS_QWEN4_CTX는 최대 1048576이다".into());
        }
        let slot_ctx_env = slots::parse_slot_ctx(std::env::var("DS_SLOT_CTX").ok().as_deref())?;
        if max_running == 1 && slot_ctx_env.is_some() {
            eprintln!("[qwen4] DS_SLOT_CTX는 DS_MAX_RUNNING>1에서만 쓴다 — 단일 모드는 기존 ctx 결정(DS_QWEN4_CTX/자동) 유지");
        }
        let head = pp.as_ref().map_or(weights, pp::Pipeline::head_weights);
        let weights_total = weights.stats.resident_bytes + weights.stats.extra_bytes
            + pp.as_ref().map_or(0, |_| head.stats.resident_bytes + head.stats.extra_bytes);
        let pp_budget = pp.as_ref().map(|p| p.kv_budget(kv_fp16, budget)).transpose()?;
        let plan = slots::plan_qwen4_ctx(
            max_running,
            slot_ctx_env,
            || match (ctx_env, pp_budget) {
                (Some(v), _) => v,
                (None, Some(bytes)) => ctx_for_budget(bytes, ctx_request, kv_fp16),
                (None, None) if weights.fitq_version == 2 => fitq2_ctx(free_mib.unwrap_or(11776), weights_total, ctx_request, kv_fp16),
                (None, None) => select_qwen4_auto_ctx(free_mib, ctx_request, kv_fp16),
            },
            || {
                let free = free_mib.unwrap_or(11776);
                slots::auto_slot_ctx(free, weights_total, fitq2_reserve_mib(free, kv_fp16), max_running, ctx_request, kv_fp16)
            },
        )?;
        // C4-P2.5A: VRAM Near 최대화 → 가용 RAM 비례 Far Pinned RAM 확장 → 사용자 명시 최우선(DS_KV_FAR_RAM=0이면 기존 그대로).
        let far_ram = slots::parse_far_ram(std::env::var("DS_KV_FAR_RAM").ok().as_deref());
        let resident = slots::parse_kv_resident(std::env::var("DS_KV_RESIDENT").ok().as_deref())?;
        if pp.is_some() && resident.is_some_and(|n| n > slots::QWEN4_CTX_LIMIT) {
            return Err("Qwen4 PP DS_KV_RESIDENT는 최대 1048576이다".into());
        }
        let mem_available = std::fs::read_to_string("/proc/meminfo")
            .map(|s| ds_cuda::muse_slots::mem_available_bytes(&s))
            .unwrap_or(0);
        let free = free_mib.unwrap_or(11776);
        let kv = slots::plan_qwen4_slots(&slots::KvPlanInput {
            max_running,
            vram_avail: pp_budget.unwrap_or_else(||
                (free.saturating_sub(fitq2_reserve_mib(free, kv_fp16)) << 20).saturating_sub(weights_total)),
            mem_available,
            cap: ctx_request,
            base_ctx: plan.slot_ctx,
            slot_ctx: if max_running > 1 { slot_ctx_env } else { ctx_env },
            resident,
            far_enabled: far_ram && !kv_fp16 && weights.fitq_version == 2 && plan.slot_ctx > ds_cuda::qwen4_qsa::QSA_DENSE_MAX,
        })?;
        let ctx = kv.slot_ctx;
        if let Some(bytes) = pp_budget {
            let need = if kv_fp16 {
                ctx as u64 * slots::slot_token_bytes(true)
            } else {
                slots::slot_vram_bytes(1, kv.near_cap, ctx)?
            };
            if need > bytes {
                return Err(format!("Qwen4 PP KV VRAM 부족(10층 환산): {need} B > {bytes} B"));
            }
        }
        if kv.far_cap() > 0 {
            eprintln!(
                "[qwen4-far] {max_running}슬롯 × slot_ctx {ctx} = Near {} (VRAM) + Far {} (Pinned RAM {:.2} GiB, MemAvailable {:.1} GiB)",
                kv.near_cap,
                kv.far_cap(),
                kv.far_bytes() as f64 / (1u64 << 30) as f64,
                mem_available as f64 / (1u64 << 30) as f64
            );
        }
        if max_running > 1 {
            eprintln!(
                "[qwen4-c4] 동시성 {max_running}슬롯 × slot_ctx {ctx} ({}), kv={}",
                if slot_ctx_env.is_some() { "DS_SLOT_CTX" } else { "VRAM 자동" },
                if kv_fp16 { "fp16" } else { "int8" }
            );
        } else if ctx_env.is_none() {
            if let Some(f) = free_mib {
                eprintln!(
                    "[qwen4-vram] 가용 VRAM {f} MiB, kv={} → 자동 ctx={ctx} (DS_QWEN4_CTX로 직접 지정 가능)",
                    if kv_fp16 { "fp16" } else { "int8" }
                );
            }
        }
        let ko_gate_loaded = head.ko_gate.is_some();
        let alpha_env = ko_gate_alpha_from(std::env::var("DS_KO_GATE_ALPHA").ok().as_deref())
            .map_err(|e| e.to_string())?;
        let ko_gate_alpha = if ko_gate_loaded {
            alpha_env.unwrap_or(1.0)
        } else {
            if alpha_env.unwrap_or(0.0) != 0.0 {
                eprintln!("[qwen4] ko_gate_rank1.bin 없음 — KO-Gate 비활성(alpha=0)");
            }
            0.0
        };

        let kv_dtype = if kv_fp16 { "fp16" } else { "int8" };
        let cfg = ExecConfig {
            max_ctx: ctx,
            alpha: ko_gate_alpha,
            kv_fp16,
            gu_nw: 4,
            dn_nw: 2,
        };
        // M=4096 스크래치가 상호 배타 별칭으로 ~1.35 GiB로 절감되어 512K INT8에서도 기본 M=4096을 23 GiB 안에 수용한다.
        let default_chunk_m = if free_mib.is_some_and(|f| f < 13_000) {
            512
        } else if kv_fp16 || free_mib.is_some_and(|f| f < 21_500) {
            2048
        } else {
            4096
        };
        let chunk_m = env_usize("DS_QWEN4_CHUNK_M", default_chunk_m);
        let (exec, pp_chunk) = if let Some(p) = &mut pp {
            let (exec, chunk) = p.init(cfg, kv.near_cap, chunk_m)?;
            (exec, Some(chunk))
        } else {
            let exec = Qwen4Exec::new_slots_far(drv, weights, cfg, max_running, kv.near_cap)
                .map_err(|e| format!("Qwen4 GPU 실행기 초기화 실패: {e}"))?;
            (&*Box::leak(Box::new(exec)), None)
        };

        let spec_env = std::env::var("DS_SPEC_DECODE").ok();
        let spec_enabled = pp.is_none() && qwen4_spec_decode_enabled_from(spec_env.as_deref());
        let drafter = match drafter_path {
            Some(path) if spec_enabled => {
                let ddir = normalize_drafter_dir(path)?;
                let mut dr = Qwen4Drafter::load(exec, &ddir)
                    .map_err(|e| format!("Qwen4 DFlash2 드래프터 적재 실패: {e}"))?;
                if max_running > 1 {
                    // C4-P26-2B: 슬롯별 드래프터 컨텍스트 링(슬롯 간 오염 0). 실패 시 공유 링 + 배치 Spec 비활성(배치 AR 폴백).
                    match dr.enable_slots(max_running) {
                        Ok(()) => eprintln!(
                            "[qwen4-c4] 드래프터 슬롯 링 {max_running}개(+{} MiB)",
                            (max_running - 1) * 2 * dr.ring_bytes() / (1 << 20)
                        ),
                        Err(e) => eprintln!("[qwen4-c4] 드래프터 슬롯 링 할당 실패({e}) — 배치 Spec 비활성"),
                    }
                }
                let dr: &'static Qwen4Drafter<'static, 'static> = Box::leak(Box::new(dr));
                Some(dr)
            }
            None if spec_enabled => {
                eprintln!(
                    "[qwen4-spec] 안내: 드래프터 미지정(--drafter-path / DS_DRAFTER_PATH) — AR M=1 단독 모드로 동작합니다."
                );
                None
            }
            _ => None,
        };
        if drafter.is_some() {
            exec.set_taps(true);
        }
        let chunk = match pp_chunk {
            Some(cp) => Some(cp),
            None => Some(&*Box::leak(Box::new(ChunkPrefill::new(exec, chunk_m, drafter.is_some())
                .map_err(|e| format!("Qwen4 청크 프리필 초기화 실패: {e}"))?))),
        };
        let adaptive_env = std::env::var("DS_ADAPTIVE_SPEC").ok();
        let adaptive_spec = pp.is_none() && qwen4_adaptive_spec_enabled_from(adaptive_env.as_deref());
        let adapt_window = env_usize("DS_ADAPT_WINDOW", ADAPT_WINDOW);
        let adapt_down_avg = env_f64("DS_ADAPT_DOWN_AVG", ADAPT_DOWN_AVG);
        let adapt_up_avg = env_f64("DS_ADAPT_UP_AVG", ADAPT_UP_AVG);
        let adapt_probe_interval = env_usize("DS_ADAPT_PROBE_INTERVAL", ADAPT_PROBE_INTERVAL);
        let adapt_probe_max = env_usize("DS_ADAPT_PROBE_MAX", ADAPT_PROBE_MAX_ROUNDS);
        let spec_log = env_flag("DS_QWEN4_SPEC_LOG");
        let cond_sample = std::env::var("Q4D_COND_SAMPLE").map_or(true, |v| {
            !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
        });
        let cond_beta = env_f64("Q4D_COND_BETA", 0.6) as f32;
        let use_suffix = std::env::var("DS_QWEN4_SUFFIX").map_or(true, |v| {
            !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
        });
        let use_tree = weights.fitq_version == 1 && env_flag("DS_QWEN4_TREE") && kv.far_cap() == 0;
        let tree_edge_scale = env_f64("DS_QWEN4_TREE_SCALE", 0.6) as f32;
        let prefix_cache_env = std::env::var("DS_PREFIX_CACHE").ok();
        let prefix_cache_req = pp.is_none() && qwen4_prefix_cache_enabled_from(prefix_cache_env.as_deref());
        let prefix_cache_on = if max_running > 1 {
            // Prefix 스냅샷은 직전 요청 KV가 같은 슬롯에 상주한다는 전제 → 슬롯이 바뀌면 오염. 다중 슬롯에서는 끈다.
            if prefix_cache_req {
                eprintln!("[qwen4-c4] DS_MAX_RUNNING>1 — 단일 슬롯 전제 GPU Prefix 캐시 비활성");
            }
            false
        } else if prefix_cache_req
            && prefix_cache_env.is_none()
            && free_mib.is_some_and(|f| f < QWEN4_PREFIX_CACHE_MIN_FREE_MIB)
        {
            eprintln!(
                "[qwen4] 가용 VRAM 부족({} MiB < {} MiB) — GPU Prefix 캐시 자동 비활성(DS_PREFIX_CACHE=1로 강제 가능)",
                free_mib.unwrap_or(0),
                QWEN4_PREFIX_CACHE_MIN_FREE_MIB
            );
            false
        } else {
            prefix_cache_req
        };
        let prefix_cache = if prefix_cache_on {
            let buf = exec
                .alloc_prefix_buf(drafter)
                .map_err(|e| format!("Qwen4 GPU Prefix 캐시 할당 실패: {e}"))?;
            eprintln!(
                "[qwen4] O(1) GPU Prefix 스냅샷 캐시 활성 ({:.1} MiB)",
                buf.total_bytes as f64 / 1_048_576.0
            );
            Some(PrefixCacheSlot { buf, tokens: Vec::new() })
        } else {
            None
        };
        let qsa_budget = ds_cuda::qwen4_qsa::QSA_TOPK as u32 * 4;
        // Zero-VRAM Qwen4 ViT 초기화(model.fitq 내 model.visual.* 인덱싱만 수행, 상주 VRAM +0 B)
        let fitq_file = dir.join("model.fitq");
        let (vision, vision_max_tokens) = match chunk.and_then(|cp| cp.cublas().map(|_| cp.vision_scratch_pool())) {
            Some(pool) if pool.max_image_tokens() >= 64 => {
                let vision = match &weights.fitq2_pack {
                    Some(pack) => Qwen4VisionExec::new_v2(drv, pack.clone()),
                    None => Qwen4VisionExec::new(drv, &fitq_file),
                };
                match vision {
                    Ok(Some(v)) => {
                        let req_max = env_usize("DS_VISION_MAX_TOKENS", 1024).min(4096);
                        let cap = req_max.min(pool.max_image_tokens()).max(64);
                        eprintln!(
                            "[qwen4-vision] Zero-VRAM ViT 활성(상주 VRAM +0 MiB, 스크래치 재활용, max_tokens={cap})"
                        );
                        let v = match &mut pp {
                            Some(p) => p.vision(v),
                            None => &*Box::leak(Box::new(v)),
                        };
                        (Some(v), Some(cap))
                    }
                    Ok(None) => (None, None),
                    Err(e) => {
                        eprintln!("[qwen4-vision] 비전 초기화 경고(텍스트 전용 폴백): {e}");
                        (None, None)
                    }
                }
            }
            _ => (None, None),
        };
        if let Some(p) = &mut pp {
            p.finish(kv.near_cap)?;
        }
        eprintln!(
            "[qwen4] 적재 완료 {:.1}s dir={} ctx={} kv={} chunk={} spec={} adaptive={} ko_alpha={} qsa={} vision={} vram_weights={} MiB",
            t0.elapsed().as_secs_f64(),
            dir.display(),
            ctx,
            kv_dtype,
            chunk_m,
            drafter.is_some(),
            adaptive_spec,
            ko_gate_alpha,
            qsa_budget,
            vision.is_some(),
            (weights_total
                + drafter.map(|d| d.weight_bytes).unwrap_or(0)) / (1024 * 1024)
        );
        // 공유 Prefix LRU는 다중 슬롯 전용(단독은 기존 O(1) 스냅샷 캐시).
        let shared_prefix_env = if max_running > 1 { std::env::var("DS_SHARED_PREFIX_MIB").ok() } else { Some("0".into()) };
        let rt = Self {
            pp,
            drv,
            cx: cx_addr,
            weights,
            exec,
            drafter,
            chunk,
            vision,
            vision_max_tokens,
            image_embed_cache: ds_core::vision_cache::ImageEmbedCache::new(
                std::env::var("DS_VISION_CACHE_MB")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&v| v > 0)
                    .map(|mb| mb * 1024 * 1024)
                    .unwrap_or(1024 * 1024 * 1024), // 기본 1 GiB(Basalt-Ada와 동일)
            ),
            ctx,
            adaptive_spec,
            ko_gate_alpha,
            ko_gate_loaded,
            qsa_budget,
            kv_dtype,
            model_dir: dir,
            adapt_window,
            adapt_down_avg,
            adapt_up_avg,
            adapt_probe_interval,
            adapt_probe_max,
            spec_log,
            cond_sample,
            cond_beta,
            use_suffix,
            use_tree,
            tree_edge_scale,
            prefix_cache,
            req: None,
            max_running,
            slot_reqs: (0..max_running).map(|_| None).collect(),
            slot_prefill: (0..max_running).map(|_| None).collect(),
            slot_last_b1: None,
            batch_spec_max_b: qwen4_batch_spec_max_b_from(std::env::var("DS_QWEN4_BATCH_SPEC").ok().as_deref()),
            shared_prefix: PrefixLru::new(shared_prefix_env.as_deref()),
            slot_cached: vec![0; max_running],
        };
        if let Some(pack) = &weights.fitq2_pack {
            warm_host_tables(pack);
        }
        Ok(rt)
    }

    fn bind_ctx(&self) -> Result<(), String> {
        self.drv
            .ctx_set_current(self.cx as CUcontext)
            .map_err(|e| format!("CUDA 컨텍스트 바인딩 실패: {e}"))
    }

    pub fn pp_info(&self) -> Option<crate::engine::PpHealthInfo> {
        self.pp.as_ref()?.info
    }

    /// 전송 직후에는 두 번째 GPU가 현재 컨텍스트다. 헤드·페널티·샘플링을 모두 그곳에서 수행한다.
    fn output_exec(&self) -> &Qwen4Exec<'static> {
        self.pp.as_ref().map_or(self.exec, pp::Pipeline::head)
    }

    /// 정적 런타임 정보(/health용).
    pub fn info(&self) -> Qwen4RuntimeInfo {
        Qwen4RuntimeInfo {
            model_kind: "Qwen4",
            ctx: self.ctx,
            spec_decode: self.drafter.is_some(),
            adaptive_spec: self.adaptive_spec,
            ko_gate_alpha: self.ko_gate_alpha,
            ko_gate_loaded: self.ko_gate_loaded,
            qsa_budget: self.qsa_budget,
            kv_dtype: self.kv_dtype,
            prefix_cache: self.prefix_cache.is_some(),
            vram_weights_bytes: self.weights_bytes(),
            cublas: self.chunk.is_some_and(|c| c.has_cublas()),
            max_running: self.max_running,
        }
    }

    /// 동시 실행 슬롯 수(`DS_MAX_RUNNING`).
    pub fn max_running(&self) -> usize {
        self.max_running
    }

    /// GPU 실행기(Phase 1-B 스케줄러: `select_slot`·`reset_slot`·`step_batch_ar`).
    pub fn exec(&self) -> &'static Qwen4Exec<'static> {
        assert!(self.pp.is_none(), "PP 실행기는 단일 GPU 스케줄러에 전달할 수 없다");
        self.exec
    }

    /// 청크 프리필(Phase 1-B 스케줄러: `prefill_step`).
    pub fn chunk_prefill(&self) -> Option<&'static ChunkPrefill<'static, 'static>> {
        self.chunk.filter(|_| self.pp.is_none())
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn spec_decode(&self) -> bool {
        self.drafter.is_some()
    }

    pub fn adaptive_spec(&self) -> bool {
        self.adaptive_spec
    }

    pub fn ko_gate_alpha(&self) -> f32 {
        self.ko_gate_alpha
    }

    pub fn qsa_budget(&self) -> u32 {
        self.qsa_budget
    }

    pub fn cublas_available(&self) -> bool {
        self.chunk.is_some_and(|c| c.has_cublas())
    }

    pub fn weights_bytes(&self) -> u64 {
        self.weights.stats.resident_bytes
            + self.weights.stats.extra_bytes
            + self.pp.as_ref().map_or(0, |p| {
                let stats = &p.head_weights().stats;
                stats.resident_bytes + stats.extra_bytes
            })
            + self.drafter.map(|d| d.weight_bytes).unwrap_or(0)
    }

    pub fn state_bytes(&self) -> usize {
        self.exec.state_bytes()
            + self.pp.as_ref().map_or(0, pp::Pipeline::state_bytes)
            + self.drafter.map(|d| d.state_bytes()).unwrap_or(0)
            + self.chunk.map(|c| c.scratch_bytes()).unwrap_or(0)
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn vision_max_tokens(&self) -> Option<usize> {
        self.vision_max_tokens
    }

    /// 이미지 포함 요청을 처리한다(`images`가 비어 있으면 기존 `begin_request`와 100% 동일).
    /// 반환값: `(프리필 시간(초), 캐시 재사용 토큰 수, 실제 확장된 프롬프트 토큰 수)`.
    pub fn begin_request_with_images(
        &mut self,
        prompt: &[u32],
        images: &[ds_core::ChatImage],
        config: &SamplerConfig,
        penalties: Qwen4Penalties,
        sampler: &mut CoreSampler,
    ) -> Result<(f64, usize, usize), String> {
        self.begin_request_with_images_constrained(prompt, images, config, penalties, sampler, None, None)
    }

    /// 선택 JSON 문법 마스커(`masker`)와 요청 취소 플래그(`cancel`, 청크 경계 검사)를 적용하며 이미지 포함/텍스트 프리필을 처리한다.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_request_with_images_constrained(
        &mut self,
        prompt: &[u32],
        images: &[ds_core::ChatImage],
        config: &SamplerConfig,
        penalties: Qwen4Penalties,
        sampler: &mut CoreSampler,
        masker: Option<&mut ds_core::JsonLogitMasker>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(f64, usize, usize), String> {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(ds_cuda::CANCELLED_ERR.into());
        }
        if images.is_empty() {
            let (s, c) = self.begin_request_constrained(prompt, config, penalties, sampler, masker, cancel)?;
            return Ok((s, c, prompt.len()));
        }
        self.bind_ctx()?;
        let vis = self
            .vision
            .ok_or_else(|| "Qwen4 비전 실행기가 비활성 상태입니다".to_string())?;
        let cp = self.chunk.ok_or("Qwen4 청크 프리필 미초기화")?;
        let cb = cp.cublas().ok_or("Qwen4 비전은 cuBLAS가 필요합니다")?;
        let pool = cp.vision_scratch_pool();

        let t0 = Instant::now();
        // 1) 모든 이미지를 Zero-VRAM ViT 스트리밍으로 인코딩(캐시 히트 시 재인코딩 생략)
        let mut encoded: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(images.len());
        for img in images {
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                return Err(ds_cuda::CANCELLED_ERR.into());
            }
            let key = ds_core::vision_cache::image_embed_key(
                &img.raw, img.width, img.height, &img.rgb, Q4V_OUT_DIM,
            );
            self.image_embed_cache.pin(&key);
            if let Some(emb) = self.image_embed_cache.get(&key) {
                // 그리드 치수는 CPU 패치 추출로 복원(GPU 인코딩 생략)
                let (_, lh, lw) = ds_cuda::qwen4_vision::qwen4_extract_patches(&img.rgb, img.width, img.height)?;
                self.image_embed_cache.unpin(&key);
                encoded.push((lh, lw, emb));
                continue;
            }
            self.image_embed_cache.unpin(&key);
            let (lh, lw, emb) =
                vis.encode_image(self.exec.stream(), cb, pool, &img.rgb, img.width, img.height)?;
            self.image_embed_cache.put(key, emb.clone());
            encoded.push((lh, lw, emb));
        }
        // 2) 프롬프트 내 각 QWEN4_IMAGE_TOKEN_ID 1개를 (lh*lw)개로 확장 + 위치별 2048 임베딩 매핑
        let mut expanded: Vec<u32> = Vec::with_capacity(prompt.len() + encoded.len() * 256);
        let mut img_embeds: HashMap<usize, Vec<f32>> = HashMap::new();
        let mut grids: Vec<(usize, usize)> = Vec::with_capacity(encoded.len());
        let mut img_idx = 0usize;
        for &tok in prompt {
            if tok == QWEN4_IMAGE_TOKEN_ID {
                let (lh, lw, ref emb) = encoded
                    .get(img_idx)
                    .ok_or_else(|| format!("프롬프트의 이미지 토큰 수가 이미지 수({})를 초과", encoded.len()))?;
                let n = lh * lw;
                let base_pos = expanded.len();
                for k in 0..n {
                    expanded.push(QWEN4_IMAGE_TOKEN_ID);
                    img_embeds.insert(base_pos + k, emb[k * Q4V_OUT_DIM..(k + 1) * Q4V_OUT_DIM].to_vec());
                }
                grids.push((*lh, *lw));
                img_idx += 1;
            } else {
                expanded.push(tok);
            }
        }
        if img_idx != encoded.len() {
            return Err(format!("프롬프트 내 이미지 자리 수({img_idx}) != 이미지 수({})", encoded.len()));
        }
        if expanded.len() > self.ctx {
            return Err(format!("확장 프롬프트 {} 토큰 > ctx {}", expanded.len(), self.ctx));
        }
        let (mrope_pos, mrope_delta) = qwen4_build_mrope_positions(&expanded, &grids)?;

        // 3) 멀티모달 프리필 (Prefix 캐시 오염 방지: 캐시 무효화)
        if let Some(ref mut pc) = self.prefix_cache {
            pc.tokens.clear();
        }
        let pen = sanitize_penalties(penalties);
        let sampling = !config.is_greedy() || pen.active();
        let need_host_logits =
            masker.is_some() || (sampling && (config.is_greedy() || topk_k_for(config).is_none()));
        let out = if let Some(pp) = &self.pp {
            pp.prefill(&expanded, need_host_logits, Some((&img_embeds, &mrope_pos, mrope_delta)), cancel)
        } else {
            cp.prefill_mm_cancellable(&expanded, &img_embeds, &mrope_pos, mrope_delta, self.drafter, need_host_logits, cancel)
        }
        .map_err(|e| if ds_cuda::is_cancelled_err(&e) { e } else { format!("Qwen4 멀티모달 청크 프리필 실패: {e}") })?;
        let prefill_s = t0.elapsed().as_secs_f64();
        let eff_len = expanded.len();
        self.init_req_state(expanded, out, 1, pen, sampling, sampler, masker)?;
        Ok((prefill_s, 0, eff_len))
    }

    #[allow(clippy::too_many_arguments)]
    fn init_req_state(
        &mut self,
        mut seq: Vec<u32>,
        out: ds_cuda::qwen4_prefill::PrefillOut,
        last_win_rows: usize,
        pen: Qwen4Penalties,
        sampling: bool,
        sampler: &mut CoreSampler,
        masker: Option<&mut ds_core::JsonLogitMasker>,
    ) -> Result<(), String> {
        let prompt_len = seq.len();
        let mut counts: HashMap<u32, u32> = HashMap::new();
        let mut counts_keys: Vec<u32> = Vec::new();
        for &t in &seq {
            if !counts.contains_key(&t) {
                counts_keys.push(t);
            }
            *counts.entry(t).or_insert(0) += 1;
        }
        let root = if let Some(m) = masker {
            if out.last_logits.len() < VOCAB {
                return Err(format!("프리필 로짓 길이 부족: {}", out.last_logits.len()));
            }
            let mut logits = out.last_logits;
            if pen.active() {
                let tmp = ReqState {
                    seq: Vec::new(),
                    committed: prompt_len,
                    root: 0,
                    sampling: true,
                    penalties: pen,
                    counts: counts.clone(),
                    counts_keys: counts_keys.clone(),
                    gen_seen: HashMap::new(),
                    gen_keys: Vec::new(),
                    ctx_pending: 0,
                    ctx_sync_pos: prompt_len,
                    prefetched_draft: false,
                    suffix_cooldown: 0,
                    mode: SpecMode::Spec,
                    history: VecDeque::new(),
                    ar_tokens: 0,
                    probe_left: 0,
                    probe_accepted: Vec::new(),
                    probe_hint: false,
                    log_rounds: 0,
                    log_spec_rounds: 0,
                    log_ar_rounds: 0,
                    log_tokens: 0,
                    log_acc: 0,
                    log_prop: 0,
                };
                tmp.apply_penalties(&mut logits);
            }
            m.mask_logits(&mut logits);
            let tok = sampler.sample(&mut logits);
            m.accept_token(tok, (tok == ds_core::QWEN4_THINK_CLOSE_ID).then_some("</think>"));
            tok
        } else if sampling {
            let cfg = sampler.config;
            let mut gpu_tok: Option<u32> = None;
            if !cfg.is_greedy() {
                if let Some(k_top) = topk_k_for(&cfg) {
                    if pen.active() {
                        self.output_exec()
                            .apply_verify_penalties(
                                last_win_rows,
                                &counts_keys,
                                &[],
                                &[],
                                &[0],
                                &[],
                                &[0],
                                pen.repeat_penalty,
                                pen.presence_penalty,
                            )
                            .map_err(|e| format!("Qwen4 프리필 GPU 페널티 실패: {e}"))?;
                    }
                    let rows = self.output_exec()
                        .extract_verify_topk(last_win_rows, k_top, 1.0 / cfg.temperature)
                        .map_err(|e| format!("Qwen4 프리필 로짓 추출 실패: {e}"))?;
                    if let Some(row) = rows.last() {
                        if let Ok(p) = sparse_from_topk(row, &cfg) {
                            if !p.ids.is_empty() {
                                gpu_tok = Some(sample_sparse(&p, &mut sampler.rng));
                            }
                        }
                    }
                }
            }
            if let Some(tok) = gpu_tok {
                tok
            } else {
                if out.last_logits.len() < VOCAB {
                    return Err(format!("프리필 로짓 길이 부족: {}", out.last_logits.len()));
                }
                let mut logits = out.last_logits;
                let tmp = ReqState {
                    seq: Vec::new(),
                    committed: prompt_len,
                    root: 0,
                    sampling: true,
                    penalties: pen,
                    counts: counts.clone(),
                    counts_keys: counts_keys.clone(),
                    gen_seen: HashMap::new(),
                    gen_keys: Vec::new(),
                    ctx_pending: 0,
                    ctx_sync_pos: prompt_len,
                    prefetched_draft: false,
                    suffix_cooldown: 0,
                    mode: SpecMode::Spec,
                    history: VecDeque::new(),
                    ar_tokens: 0,
                    probe_left: 0,
                    probe_accepted: Vec::new(),
                    probe_hint: false,
                    log_rounds: 0,
                    log_spec_rounds: 0,
                    log_ar_rounds: 0,
                    log_tokens: 0,
                    log_acc: 0,
                    log_prop: 0,
                };
                tmp.apply_penalties(&mut logits);
                sampler.sample(&mut logits)
            }
        } else {
            out.next
        };
        seq.push(root);
        self.req = Some(ReqState {
            seq,
            committed: prompt_len,
            root,
            sampling,
            penalties: pen,
            counts,
            counts_keys,
            gen_seen: HashMap::new(),
            gen_keys: Vec::new(),
            ctx_pending: 0,
            ctx_sync_pos: prompt_len,
            prefetched_draft: false,
            suffix_cooldown: 0,
            mode: SpecMode::Spec,
            history: VecDeque::new(),
            ar_tokens: 0,
            probe_left: 0,
            probe_accepted: Vec::new(),
            probe_hint: false,
            log_rounds: 0,
            log_spec_rounds: 0,
            log_ar_rounds: 0,
            log_tokens: 0,
            log_acc: 0,
            log_prop: 0,
        });
        Ok(())
    }

    /// 프롬프트를 리셋·프리필하고 첫 토큰을 확정한다. 반환값은 `(프리필 시간(초), 캐시 재사용 토큰 수)`.
    pub fn begin_request(
        &mut self,
        prompt: &[u32],
        config: &SamplerConfig,
        penalties: Qwen4Penalties,
        sampler: &mut CoreSampler,
    ) -> Result<(f64, usize), String> {
        self.begin_request_constrained(prompt, config, penalties, sampler, None, None)
    }

    /// 선택 JSON 문법 마스커(`masker`)와 요청 취소 플래그(`cancel`, 청크·창 경계 검사)를 적용하며 프롬프트를 프리필한다.
    /// 중도 취소/실패 시 미완성 KV가 Prefix 캐시 HIT로 재사용되지 않도록 Prefix 토큰을 비운다.
    pub fn begin_request_constrained(
        &mut self,
        prompt: &[u32],
        config: &SamplerConfig,
        penalties: Qwen4Penalties,
        sampler: &mut CoreSampler,
        masker: Option<&mut ds_core::JsonLogitMasker>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(f64, usize), String> {
        self.bind_ctx()?;
        if prompt.is_empty() {
            return Err("빈 프롬프트".into());
        }
        if prompt.len() > self.ctx {
            return Err(format!("프롬프트 {} 토큰 > ctx {}", prompt.len(), self.ctx));
        }
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(ds_cuda::CANCELLED_ERR.into());
        }
        let pen = sanitize_penalties(penalties);
        let sampling = !config.is_greedy() || pen.active();
        // GPU Top-K로 샘플링할 때는 호스트로 4~8 MB 로짓 D2H 복사가 불필요하므로 want_logits=false로 생략한다.
        // JSON 문법 제약이 활성인 요청에서만 호스트 로짓을 요청한다(비제약 시 오버헤드 0).
        let need_host_logits =
            masker.is_some() || (sampling && (config.is_greedy() || topk_k_for(config).is_none()));
        let t0 = Instant::now();
        let last_win_rows: usize;
        let mut cached_toks: usize = 0;
        let map_pf_err = |ctx_msg: &str, e: String| {
            if ds_cuda::is_cancelled_err(&e) {
                e
            } else {
                format!("{ctx_msg}: {e}")
            }
        };
        let out = if let Some(pp) = &self.pp {
            last_win_rows = 1;
            pp.prefill(prompt, need_host_logits, None, cancel)?
        } else if let Some(ref mut pc) = self.prefix_cache {
            let cp = self.chunk.ok_or("Qwen4 청크 프리필 미초기화")?;
            if !pc.tokens.is_empty()
                && prompt.len() > pc.tokens.len()
                && prompt[..pc.tokens.len()] == pc.tokens[..]
            {
                // Prefix HIT: KV·QSA blkk는 위치 0..sp-1에 이미 VRAM 상주 → 재귀 상태 116 MiB만 D2D 복원(~0.14 ms)
                let sp = pc.tokens.len();
                cached_toks = sp;
                self.exec
                    .restore_prefix_state(&pc.buf, self.drafter)
                    .map_err(|e| format!("Qwen4 Prefix 복원 실패: {e}"))?;
                let rem = prompt.len() - sp;
                let chk2 = (prompt.len() - 1) & !3;
                if rem >= 16 && prompt.len() % 4 == 0 {
                    // 4-정렬 프롬프트: 풀 청크 1방 + 스냅샷 갱신(꼬리 M=4 창 프리필 생략: -10 ms TTFT!)
                    last_win_rows = 1;
                    let r = match cp.prefill_from_cancellable(prompt, sp, self.drafter, need_host_logits, true, cancel) {
                        Ok(v) => v,
                        Err(e) => {
                            pc.tokens.clear();
                            return Err(map_pf_err("Qwen4 Prefix 슬라이딩 청크 프리필 실패", e));
                        }
                    };
                    self.exec
                        .save_prefix_state(&pc.buf, self.drafter)
                        .map_err(|e| {
                            pc.tokens.clear();
                            format!("Qwen4 Prefix 슬라이딩 저장 실패: {e}")
                        })?;
                    pc.tokens.clear();
                    pc.tokens.extend_from_slice(prompt);
                    r
                } else if rem >= 16 && chk2 > sp {
                    // 다회차 대화 슬라이딩 전진: sp..chk2를 먼저 전진 후 스냅샷 갱신 → 100턴 연속 O(1) HIT 유지!
                    if chk2 - sp <= QWEN4_SHORT_PREFILL_MAX {
                        if let Err(e) = self.exec.prefill_windows_from_cancellable(&prompt[..chk2], sp, self.drafter, false, cancel) {
                            pc.tokens.clear();
                            return Err(map_pf_err("Qwen4 Prefix 슬라이딩 창 프리필 실패", e));
                        }
                    } else if let Err(e) = cp.prefill_from_cancellable(&prompt[..chk2], sp, self.drafter, false, false, cancel) {
                        pc.tokens.clear();
                        return Err(map_pf_err("Qwen4 Prefix 슬라이딩 청크 프리필 실패", e));
                    }
                    self.exec
                        .save_prefix_state(&pc.buf, self.drafter)
                        .map_err(|e| {
                            pc.tokens.clear();
                            format!("Qwen4 Prefix 슬라이딩 저장 실패: {e}")
                        })?;
                    pc.tokens.clear();
                    pc.tokens.extend_from_slice(&prompt[..chk2]);
                    last_win_rows = prompt.len() - chk2;
                    match self.exec.prefill_windows_from_cancellable(prompt, chk2, self.drafter, need_host_logits, cancel) {
                        Ok(v) => v,
                        Err(e) => {
                            pc.tokens.clear();
                            return Err(map_pf_err("Qwen4 Prefix 슬라이딩 꼬리 마무리 실패", e));
                        }
                    }
                } else if rem <= QWEN4_SHORT_PREFILL_MAX {
                    let r = rem % VERIFY_M;
                    last_win_rows = if r == 0 { VERIFY_M } else { r };
                    match self.exec.prefill_windows_from_cancellable(prompt, sp, self.drafter, need_host_logits, cancel) {
                        Ok(v) => v,
                        Err(e) => {
                            pc.tokens.clear();
                            return Err(map_pf_err("Qwen4 Prefix 꼬리 창 프리필 실패", e));
                        }
                    }
                } else {
                    last_win_rows = 1;
                    match cp.prefill_from_cancellable(prompt, sp, self.drafter, need_host_logits, true, cancel) {
                        Ok(v) => v,
                        Err(e) => {
                            pc.tokens.clear();
                            return Err(map_pf_err("Qwen4 Prefix 꼬리 청크 프리필 실패", e));
                        }
                    }
                }
            } else if prompt.len() >= 256 && prompt.len() % 4 == 0 {
                // Prefix MISS(4-정렬 긴 프롬프트): 풀 청크 1방 + 스냅샷 저장(꼬리 M=4 창 프리필 -10 ms 생략!)
                pc.tokens.clear();
                last_win_rows = 1;
                let r = cp
                    .prefill_from_cancellable(prompt, 0, self.drafter, need_host_logits, true, cancel)
                    .map_err(|e| map_pf_err("Qwen4 Prefix 풀 청크 프리필 실패", e))?;
                self.exec
                    .save_prefix_state(&pc.buf, self.drafter)
                    .map_err(|e| format!("Qwen4 Prefix 저장 실패: {e}"))?;
                pc.tokens.extend_from_slice(prompt);
                r
            } else if prompt.len() >= 256 {
                // Prefix MISS(비정렬 긴 프롬프트): 4-정렬 체크포인트 chk까지 청크 프리필 → 116 MiB 스냅샷 저장 → 꼬리 1~3토큰 마무리
                pc.tokens.clear();
                let chk = (prompt.len() - 1) & !3;
                cp.prefill_from_cancellable(&prompt[..chk], 0, self.drafter, false, false, cancel)
                    .map_err(|e| map_pf_err("Qwen4 Prefix 체크포인트 프리필 실패", e))?;
                self.exec
                    .save_prefix_state(&pc.buf, self.drafter)
                    .map_err(|e| format!("Qwen4 Prefix 저장 실패: {e}"))?;
                pc.tokens.extend_from_slice(&prompt[..chk]);
                let rem = prompt.len() - chk;
                last_win_rows = rem;
                match self.exec.prefill_windows_from_cancellable(prompt, chk, self.drafter, need_host_logits, cancel) {
                    Ok(v) => v,
                    Err(e) => {
                        pc.tokens.clear();
                        return Err(map_pf_err("Qwen4 Prefix 체크포인트 꼬리 마무리 실패", e));
                    }
                }
            } else {
                pc.tokens.clear();
                if prompt.len() <= QWEN4_SHORT_PREFILL_MAX {
                    let r = prompt.len() % VERIFY_M;
                    last_win_rows = if r == 0 { VERIFY_M } else { r };
                    self.exec
                        .prefill_windows_from_cancellable(prompt, 0, self.drafter, need_host_logits, cancel)
                        .map_err(|e| map_pf_err("Qwen4 창 프리필 실패", e))?
                } else {
                    last_win_rows = 1;
                    cp.prefill_from_cancellable(prompt, 0, self.drafter, need_host_logits, true, cancel)
                        .map_err(|e| map_pf_err("Qwen4 청크 프리필 실패", e))?
                }
            }
        } else if prompt.len() <= QWEN4_SHORT_PREFILL_MAX {
            let r = prompt.len() % VERIFY_M;
            last_win_rows = if r == 0 { VERIFY_M } else { r };
            self.exec
                .prefill_windows_from_cancellable(prompt, 0, self.drafter, need_host_logits, cancel)
                .map_err(|e| map_pf_err("Qwen4 창 프리필 실패", e))?
        } else {
            last_win_rows = 1;
            let cp = self.chunk.ok_or("Qwen4 청크 프리필 미초기화")?;
            cp.prefill_from_cancellable(prompt, 0, self.drafter, need_host_logits, true, cancel)
                .map_err(|e| map_pf_err("Qwen4 청크 프리필 실패", e))?
        };
        let prefill_s = t0.elapsed().as_secs_f64();
        if self.spec_log {
            let host_ms = self.exec.host_prep_s.replace(0.0) * 1e3
                + self.chunk.map_or(0.0, |c| c.host_s.replace(0.0) * 1e3);
            eprintln!("[qwen4-prefill] host_prep_ms={host_ms:.3}");
        }
        self.init_req_state(prompt.to_vec(), out, last_win_rows, pen, sampling, sampler, masker)?;
        Ok((prefill_s, cached_toks))
    }

    /// 디코드 1라운드를 실행하고 확정 토큰 창을 돌려준다.
    pub fn step_decode(&mut self, sampler: &mut CoreSampler) -> Result<CommittedWindow, String> {
        self.step_decode_constrained(sampler, None)
    }

    /// 선택 JSON 문법 마스커(`masker`)를 적용해 디코드 1라운드를 실행한다.
    /// 제약이 활성인 경우 호스트 로짓 AR 경로를 사용하고, `None`이면 기존 Spec/GPU 경로와 100% 동일하다.
    pub fn step_decode_constrained(
        &mut self,
        sampler: &mut CoreSampler,
        masker: Option<&mut ds_core::JsonLogitMasker>,
    ) -> Result<CommittedWindow, String> {
        self.bind_ctx()?;
        let mut st = self.req.take().ok_or("Qwen4 요청 상태 없음")?;
        let res = if let Some(m) = masker {
            self.ar_round_constrained(&mut st, sampler, m)
        } else {
            self.step_inner(&mut st, sampler)
        };
        self.req = Some(st);
        res
    }

    fn step_inner(&self, st: &mut ReqState, sampler: &mut CoreSampler) -> Result<CommittedWindow, String> {
        if st.committed >= self.ctx {
            return Err(format!("컨텍스트 한계 도달({})", self.ctx));
        }
        let greedy = !st.sampling;
        let Some(dr) = self.drafter else {
            return self.ar_round(st, sampler);
        };
        // 탐욕 + 페널티(T=0 페널티 활성)는 기존 호스트 AR 경로를 유지한다.
        if greedy && st.sampling {
            return self.ar_round(st, sampler);
        }
        // greedy(T=0)와 T>0 샘플링 모두 DFlash2 Spec + 적응형 게이트를 사용한다.
        let stochastic = !greedy;
        if !self.adaptive_spec {
            if st.committed + VERIFY_M <= self.ctx {
                if let Some((w, _acc)) = self.try_spec_round(st, dr, sampler, stochastic)? {
                    return Ok(w);
                }
            }
            return self.ar_round(st, sampler);
        }
        // 적응형 Spec: 최근 윈도 평균 수락 < 하향 임계 → AR 전환.
        if st.mode == SpecMode::Spec && st.history.len() >= self.adapt_window {
            let n = self.adapt_window.min(st.history.len());
            let sum: u32 = st.history.iter().rev().take(n).sum();
            let avg = (sum as f64) / (n as f64);
            if avg < self.adapt_down_avg {
                st.mode = SpecMode::Ar;
                st.history.clear();
                st.ar_tokens = 0;
                st.probe_left = 0;
                st.probe_accepted.clear();
            }
        }
        if st.mode == SpecMode::Ar {
            if st.probe_left == 0
                && (st.ar_tokens >= self.adapt_probe_interval || st.probe_hint)
                && st.committed + VERIFY_M <= self.ctx
            {
                self.flush_ctx(st, dr)?;
                st.probe_left = self.adapt_probe_max;
                st.probe_accepted.clear();
                st.ar_tokens = 0;
                st.probe_hint = false;
            }
            if st.probe_left > 0 && st.committed + VERIFY_M <= self.ctx {
                if let Some((w, acc)) = self.try_spec_round(st, dr, sampler, stochastic)? {
                    st.probe_accepted.push(acc);
                    st.probe_left -= 1;
                    let avg = st.probe_accepted.iter().sum::<u32>() as f64
                        / st.probe_accepted.len() as f64;
                    if avg >= self.adapt_up_avg {
                        st.mode = SpecMode::Spec;
                        st.history.clear();
                        st.probe_left = 0;
                        st.probe_accepted.clear();
                        st.ar_tokens = 0;
                    } else if st.probe_left == 0 {
                        st.probe_accepted.clear();
                        st.ar_tokens = 0;
                    }
                    return Ok(w);
                }
                st.probe_left = 0;
                st.probe_accepted.clear();
                st.ar_tokens = 0;
            }
            st.ar_tokens += 1;
            return self.ar_round(st, sampler);
        }
        // Spec 모드
        if st.committed + VERIFY_M <= self.ctx {
            if let Some((w, acc)) = self.try_spec_round(st, dr, sampler, stochastic)? {
                st.history.push_back(acc);
                while st.history.len() > self.adapt_window {
                    st.history.pop_front();
                }
                return Ok(w);
            }
        }
        self.ar_round(st, sampler)
    }

    fn try_spec_round(
        &self,
        st: &mut ReqState,
        dr: &'static Qwen4Drafter<'static, 'static>,
        sampler: &mut CoreSampler,
        stochastic: bool,
    ) -> Result<Option<(CommittedWindow, u32)>, String> {
        if self.use_tree {
            if stochastic {
                self.stochastic_tree_round(st, dr, sampler)
            } else {
                self.spec_tree_round(st, dr).map(Some)
            }
        } else if stochastic {
            self.stochastic_spec_round(st, dr, sampler)
        } else {
            self.spec_round(st, dr).map(Some)
        }
    }

    /// Phase B: M=16 확률-최적 트리 검증 투기적 디코드 1라운드(탐욕 T=0, 무손실).
    fn spec_tree_round(
        &self,
        st: &mut ReqState,
        dr: &'static Qwen4Drafter<'static, 'static>,
    ) -> Result<(CommittedWindow, u32), String> {
        let pos = st.committed;
        if pos + VERIFY_M > self.ctx {
            return Err(format!("트리 검증창 위치 {} + {} > ctx {}", pos, VERIFY_M, self.ctx));
        }
        let root = st.root;
        if !st.prefetched_draft {
            self.flush_ctx(st, dr)?;
            dr.upload_round(root, pos, 0, 0)
                .map_err(|e| format!("Qwen4 드래프트 입력 실패: {e}"))?;
            dr.draft_run(true)
                .map_err(|e| format!("Qwen4 드래프트 실행 실패: {e}"))?;
        } else {
            st.prefetched_draft = false;
        }
        let tree = dr
            .build_tree16(self.tree_edge_scale)
            .map_err(|e| format!("Qwen4 M=16 트리 구축 실패: {e}"))?;
        st.seq.truncate(pos);
        self.exec
            .verify_tree16_graph(&st.seq, &tree, pos)
            .map_err(|e| format!("Qwen4 트리 검증 실행 실패: {e}"))?;
        let g = self
            .exec
            .read_tree_tokens(tree.m)
            .map_err(|e| format!("Qwen4 트리 argmax 읽기 실패: {e}"))?;
        let mut path = Vec::with_capacity(VERIFY_M);
        let mut cur = 0usize;
        path.push(cur);
        let bonus = loop {
            let want = g[cur];
            if path.len() < VERIFY_M {
                if let Some(next_node) = tree.find_child(cur, want) {
                    path.push(next_node);
                    cur = next_node;
                    continue;
                }
            }
            break want;
        };
        let k = path.len();
        self.exec
            .commit_tree16(pos, &path, Some(dr.cstage_ptr()))
            .map_err(|e| format!("Qwen4 트리 커밋 실패: {e}"))?;
        dr.upload_round(bonus, pos + k, pos, k)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 메타 실패: {e}"))?;
        dr.ctx_run(true)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 실행 실패: {e}"))?;
        if pos + k + VERIFY_M <= self.ctx {
            dr.draft_run(true)
                .map_err(|e| format!("Qwen4 다음 라운드 드래프트 프리페치 실패: {e}"))?;
            st.prefetched_draft = true;
        }
        let accepted_toks: Vec<u32> = path.iter().map(|&ni| tree.tok[ni]).collect();
        st.seq.truncate(pos);
        st.seq.extend_from_slice(&accepted_toks);
        st.seq.push(bonus);
        st.committed = pos + k;
        st.root = bonus;
        st.ctx_pending = 0;
        st.ctx_sync_pos = pos + k;
        let accepted = (k - 1) as u32;
        st.note_spec_round(accepted, k);
        Ok((
            CommittedWindow {
                tokens: accepted_toks,
                accepted_draft_tokens: accepted,
                proposed_draft_tokens: (VERIFY_M - 1) as u32,
            },
            accepted,
        ))
    }

    /// Phase B: T>0 수학적 100% 무손실 M=16 트리 직접 샘플링 라운드.
    /// 트리는 타깃 분포와 독립적으로 드래프터만으로 결정론적 구축되므로, 각 노드에서 타깃 분포 `p`로부터
    /// `y ~ p`를 직접 샘플링하고 `y ∈ children(cur)`이면 해당 자식으로 전진한다(수락 확률 Σ_{c∈S} p(c) = Bayes-Optimal,
    /// `dr.draft_topk` 248K 스캔·D2H 완전 제거).
    fn stochastic_tree_round(
        &self,
        st: &mut ReqState,
        dr: &'static Qwen4Drafter<'static, 'static>,
        sampler: &mut CoreSampler,
    ) -> Result<Option<(CommittedWindow, u32)>, String> {
        let cfg = sampler.config;
        let Some(k_top) = topk_k_for(&cfg) else {
            st.prefetched_draft = false;
            return Ok(None);
        };
        let pos = st.committed;
        if pos + VERIFY_M > self.ctx {
            return Err(format!("트리 검증창 위치 {} + {} > ctx {}", pos, VERIFY_M, self.ctx));
        }
        let inv_t = 1.0f32 / cfg.temperature;
        let root = st.root;
        if !st.prefetched_draft {
            self.flush_ctx(st, dr)?;
            dr.upload_round(root, pos, 0, 0)
                .map_err(|e| format!("Qwen4 드래프트 입력 실패: {e}"))?;
            dr.draft_run(true)
                .map_err(|e| format!("Qwen4 드래프트 실행 실패: {e}"))?;
        } else {
            st.prefetched_draft = false;
        }
        let tree = dr
            .build_tree16(self.tree_edge_scale)
            .map_err(|e| format!("Qwen4 M=16 트리 구축 실패: {e}"))?;
        st.seq.truncate(pos);
        self.exec
            .verify_tree16_graph(&st.seq, &tree, pos)
            .map_err(|e| format!("Qwen4 트리 검증 실행 실패: {e}"))?;
        let rows = tree.m;
        if st.penalties.active() {
            let mut extra_rep = vec![0u32; rows * 8];
            let mut extra_rep_n = vec![0i32; rows];
            let mut extra_gen = vec![0u32; rows * 8];
            let mut extra_gen_n = vec![0i32; rows];
            for r in 0..rows {
                let mut nr = 0usize;
                let mut ng = 0usize;
                for ni in tree.path_to(r) {
                    let tok = tree.tok[ni];
                    if !st.counts.contains_key(&tok) && !extra_rep[r * 8..r * 8 + nr].contains(&tok) && nr < 8 {
                        extra_rep[r * 8 + nr] = tok;
                        nr += 1;
                    }
                    if !st.gen_seen.contains_key(&tok) && !extra_gen[r * 8..r * 8 + ng].contains(&tok) && ng < 8 {
                        extra_gen[r * 8 + ng] = tok;
                        ng += 1;
                    }
                }
                extra_rep_n[r] = nr as i32;
                extra_gen_n[r] = ng as i32;
            }
            self.exec
                .apply_tree_penalties(
                    rows,
                    &st.counts_keys,
                    &st.gen_keys,
                    &extra_rep,
                    &extra_rep_n,
                    &extra_gen,
                    &extra_gen_n,
                    st.penalties.repeat_penalty,
                    st.penalties.presence_penalty,
                )
                .map_err(|e| format!("Qwen4 트리 GPU 페널티 실패: {e}"))?;
        }
        let target_rows = self
            .exec
            .extract_tree_topk(rows, k_top, inv_t)
            .map_err(|e| format!("Qwen4 트리 타깃 로짓 추출 실패: {e}"))?;

        let mut path = Vec::with_capacity(VERIFY_M);
        let mut cur = 0usize;
        path.push(cur);
        let bonus = loop {
            let p = match sparse_from_topk(&target_rows[cur], &cfg) {
                Ok(d) if !d.ids.is_empty() => d,
                _ => {
                    st.seq.truncate(pos);
                    st.seq.push(root);
                    return Ok(None);
                }
            };
            let y = sample_sparse(&p, &mut sampler.rng);
            if path.len() < VERIFY_M {
                if let Some(next_node) = tree.find_child(cur, y) {
                    path.push(next_node);
                    cur = next_node;
                    continue;
                }
            }
            break y;
        };
        let k = path.len();
        self.exec
            .commit_tree16(pos, &path, Some(dr.cstage_ptr()))
            .map_err(|e| format!("Qwen4 트리 커밋 실패: {e}"))?;
        dr.upload_round(bonus, pos + k, pos, k)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 메타 실패: {e}"))?;
        dr.ctx_run(true)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 실행 실패: {e}"))?;
        if pos + k + VERIFY_M <= self.ctx {
            dr.draft_run(true)
                .map_err(|e| format!("Qwen4 다음 라운드 드래프트 프리페치 실패: {e}"))?;
            st.prefetched_draft = true;
        }
        let accepted_toks: Vec<u32> = path.iter().map(|&ni| tree.tok[ni]).collect();
        st.seq.truncate(pos);
        st.seq.extend_from_slice(&accepted_toks);
        st.seq.push(bonus);
        for &tok in &accepted_toks {
            st.note_context_token(tok);
        }
        st.committed = pos + k;
        st.root = bonus;
        st.ctx_pending = 0;
        st.ctx_sync_pos = pos + k;
        let acc = (k - 1) as u32;
        st.note_spec_round(acc, k);
        Ok(Some((
            CommittedWindow {
                tokens: accepted_toks,
                accepted_draft_tokens: acc,
                proposed_draft_tokens: (VERIFY_M - 1) as u32,
            },
            acc,
        )))
    }

    /// JSON 문법 제약 활성 시 호스트 로짓 기반 AR M=1 스텝.
    fn ar_round_constrained(
        &self,
        st: &mut ReqState,
        sampler: &mut CoreSampler,
        masker: &mut ds_core::JsonLogitMasker,
    ) -> Result<CommittedWindow, String> {
        st.prefetched_draft = false;
        let pos = st.committed;
        if pos >= self.ctx {
            return Err(format!("컨텍스트 한계 도달({})", self.ctx));
        }
        let root = st.root;
        // 2장 PP면 두 스테이지를 모두 실행하고 로짓은 마지막 스테이지(`output_exec`)에서 읽는다(`ar_round`와 동일).
        if let Some(pp) = &self.pp {
            pp.step(&st.seq, pos)
        } else {
            self.exec.step_graph(&st.seq, pos)
        }
        .map_err(|e| format!("Qwen4 AR 스텝 실패: {e}"))?;
        st.note_context_token(root);
        let mut logits = self
            .output_exec()
            .read_logits()
            .map_err(|e| format!("Qwen4 로짓 읽기 실패: {e}"))?;
        if logits.len() < VOCAB {
            return Err(format!("Qwen4 로짓 길이 {} < {VOCAB}", logits.len()));
        }
        if st.penalties.active() {
            st.apply_penalties(&mut logits);
        }
        masker.mask_logits(&mut logits);
        let next = sampler.sample(&mut logits);
        masker.accept_token(next, (next == ds_core::QWEN4_THINK_CLOSE_ID).then_some("</think>"));
        st.seq.truncate(pos);
        st.seq.push(root);
        st.seq.push(next);
        st.committed = pos + 1;
        st.root = next;
        st.note_ar_round();
        Ok(CommittedWindow {
            tokens: vec![root],
            accepted_draft_tokens: 0,
            proposed_draft_tokens: 0,
        })
    }

    /// AR M=1 한 토큰(탐욕 또는 호스트 샘플링).
    fn ar_round(&self, st: &mut ReqState, sampler: &mut CoreSampler) -> Result<CommittedWindow, String> {
        st.prefetched_draft = false;
        let pos = st.committed;
        if pos >= self.ctx {
            return Err(format!("컨텍스트 한계 도달({})", self.ctx));
        }
        let root = st.root;
        if let Some(pp) = &self.pp {
            pp.step(&st.seq, pos)
        } else {
            self.exec.step_graph(&st.seq, pos)
        }.map_err(|e| format!("Qwen4 AR 스텝 실패: {e}"))?;
        let next = if st.sampling {
            st.note_context_token(root);
            let cfg = sampler.config;
            let mut gpu_tok: Option<u32> = None;
            if !cfg.is_greedy() {
                if let Some(k_top) = topk_k_for(&cfg) {
                    if st.penalties.active() {
                        self.output_exec()
                            .apply_ar_penalties(
                                &st.counts_keys,
                                &st.gen_keys,
                                st.penalties.repeat_penalty,
                                st.penalties.presence_penalty,
                            )
                            .map_err(|e| format!("Qwen4 AR GPU 페널티 실패: {e}"))?;
                    }
                    let rows = self.output_exec()
                        .extract_ar_topk(k_top, 1.0 / cfg.temperature)
                        .map_err(|e| format!("Qwen4 AR 로짓 추출 실패: {e}"))?;
                    if let Some(row) = rows.first() {
                        if let Ok(p) = sparse_from_topk(row, &cfg) {
                            if !p.ids.is_empty() {
                                gpu_tok = Some(sample_sparse(&p, &mut sampler.rng));
                            }
                        }
                    }
                }
            }
            if let Some(tok) = gpu_tok {
                tok
            } else {
                let mut logits = self.output_exec()
                    .read_logits()
                    .map_err(|e| format!("Qwen4 로짓 읽기 실패: {e}"))?;
                if logits.len() < VOCAB {
                    return Err(format!("Qwen4 로짓 길이 {} < {VOCAB}", logits.len()));
                }
                // GPU 페널티를 이미 적용했을 수 있으므로(present), 호스트 페널티는 미적용인 경우만.
                if !st.penalties.active() || cfg.is_greedy() || topk_k_for(&cfg).is_none() {
                    st.apply_penalties(&mut logits);
                }
                sampler.sample(&mut logits)
            }
        } else {
            self.output_exec()
                .read_next_token()
                .map_err(|e| format!("Qwen4 argmax 읽기 실패: {e}"))?
        };
        st.seq.truncate(pos);
        st.seq.push(root);
        st.seq.push(next);
        st.committed = pos + 1;
        st.root = next;
        st.note_ar_round();
        // T>0 AR 구간/폴백에서도 드래프터 컨텍스트 탭을 유지한다(AR↔Spec 전환 정합성).
        if let Some(dr) = self.drafter {
            let row = st.ctx_pending;
            if row == 0 {
                st.ctx_sync_pos = pos;
            }
            dr.stage_tap_row0(row)
                .map_err(|e| format!("Qwen4 드래프터 탭 스테이징 실패: {e}"))?;
            st.ctx_pending += 1;
            if st.ctx_pending == VERIFY_M {
                self.flush_ctx(st, dr)?;
            }
        }
        Ok(CommittedWindow {
            tokens: vec![root],
            accepted_draft_tokens: 0,
            proposed_draft_tokens: 0,
        })
    }

    /// M=8 검증창 투기적 디코드 1라운드(탐욕 전용, 무손실 + Suffix 하이브리드).
    fn spec_round(
        &self,
        st: &mut ReqState,
        dr: &'static Qwen4Drafter<'static, 'static>,
    ) -> Result<(CommittedWindow, u32), String> {
        let pos = st.committed;
        if pos + VERIFY_M > self.ctx {
            return Err(format!("검증창 위치 {} + {} > ctx {}", pos, VERIFY_M, self.ctx));
        }
        let root = st.root;
        // Suffix 매칭(≥8-gram, 쿨다운 0): 확실한 반복 구간에서만 드래프터 실행 생략(-2.0 ms/rnd)
        let suffix_drafts = if self.use_suffix && st.suffix_cooldown == 0 {
            suffix_draft_m8(&st.seq[..=pos], 8)
        } else {
            None
        };
        let used_suffix = suffix_drafts.is_some();
        let draft_toks = if let Some(sd) = suffix_drafts {
            st.prefetched_draft = false;
            sd
        } else {
            if !st.prefetched_draft {
                self.flush_ctx(st, dr)?;
                dr.upload_round(root, pos, 0, 0)
                    .map_err(|e| format!("Qwen4 드래프트 입력 실패: {e}"))?;
                dr.draft_run(true)
                    .map_err(|e| format!("Qwen4 드래프트 실행 실패: {e}"))?;
            } else {
                st.prefetched_draft = false;
            }
            dr.read_drafts()
                .map_err(|e| format!("Qwen4 드래프트 읽기 실패: {e}"))?
                .0
        };
        let mut window = [0u32; VERIFY_M];
        window[0] = root;
        window[1..].copy_from_slice(&draft_toks);
        st.seq.truncate(pos);
        st.seq.extend_from_slice(&window);
        self.exec
            .verify_graph(&st.seq, pos, VERIFY_M)
            .map_err(|e| format!("Qwen4 검증창 실행 실패: {e}"))?;
        let g = self
            .exec
            .read_verify_tokens(VERIFY_M)
            .map_err(|e| format!("Qwen4 검증 토큰 읽기 실패: {e}"))?;
        let k = ds_cuda::qwen4_dflash_ref::accept_len(&window, &g);
        if !(1..=VERIFY_M).contains(&k) {
            return Err(format!("검증 수락 길이 오류: {k}"));
        }
        let bonus = g[k - 1];
        // GDN 롤백 커밋(side 스트림) ∥ 드래프터 탭 복사·컨텍스트 갱신(main 스트림) 병렬 겹침(-0.16 ms/rnd)
        self.exec
            .commit_accepted_on_side(k)
            .map_err(|e| format!("Qwen4 GDN 수락 커밋 실패: {e}"))?;
        dr.stage_taps_from_exec()
            .map_err(|e| format!("Qwen4 드래프터 수락 탭 복사 실패: {e}"))?;
        dr.upload_round(bonus, pos + k, pos, k)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 메타 실패: {e}"))?;
        dr.ctx_run(true)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 실행 실패: {e}"))?;
        self.exec
            .wait_side()
            .map_err(|e| format!("Qwen4 GDN 커밋 합류 실패: {e}"))?;
        st.seq.truncate(pos);
        st.seq.extend_from_slice(&window[..k]);
        st.seq.push(bonus);
        st.committed = pos + k;
        st.root = bonus;
        st.ctx_pending = 0;
        st.ctx_sync_pos = pos + k;
        let accepted = (k - 1) as u32;
        if used_suffix && accepted < 2 {
            st.suffix_cooldown = 2;
        } else if st.suffix_cooldown > 0 {
            st.suffix_cooldown -= 1;
        }
        let next_is_suffix = self.use_suffix
            && st.suffix_cooldown == 0
            && suffix_draft_m8(&st.seq[..=pos + k], 8).is_some();
        if !next_is_suffix && pos + k + VERIFY_M <= self.ctx {
            dr.draft_run(true)
                .map_err(|e| format!("Qwen4 다음 라운드 드래프트 프리페치 실패: {e}"))?;
            st.prefetched_draft = true;
        }
        st.note_spec_round(accepted, k);
        Ok((
            CommittedWindow {
                tokens: window[..k].to_vec(),
                accepted_draft_tokens: accepted,
                proposed_draft_tokens: (VERIFY_M - 1) as u32,
            },
            accepted,
        ))
    }

    /// T>0 무손실 Leviathan 거부 샘플링 + Suffix 직접 샘플링 하이브리드 투기적 라운드.
    /// 전제조건 미충족(또는 희소 후보가 필터 지지집합을 못 담으면) `Ok(None)`을 반환해
    /// 호출자가 정확한 AR 호스트 샘플링으로 폴백한다.
    fn stochastic_spec_round(
        &self,
        st: &mut ReqState,
        dr: &'static Qwen4Drafter<'static, 'static>,
        sampler: &mut CoreSampler,
    ) -> Result<Option<(CommittedWindow, u32)>, String> {
        let cfg = sampler.config;
        let Some(k_top) = topk_k_for(&cfg) else {
            st.prefetched_draft = false;
            return Ok(None);
        };
        let pos = st.committed;
        if pos + VERIFY_M > self.ctx {
            return Err(format!("검증창 위치 {} + {} > ctx {}", pos, VERIFY_M, self.ctx));
        }
        let inv_t = 1.0f32 / cfg.temperature;
        let root = st.root;
        // T>0 Suffix 매칭(≥10-gram): 타깃과 독립인 결정론적 제안 → 타깃 직접 샘플링(y ~ p, y == s_i)으로 100% 수학적 무손실!
        let suffix_drafts = if self.use_suffix && st.suffix_cooldown == 0 {
            suffix_draft_m8(&st.seq[..=pos], 10)
        } else {
            None
        };
        let used_suffix = suffix_drafts.is_some();
        let mut draft_q: Vec<SparseDist> = Vec::with_capacity(VERIFY_M - 1);
        let mut drafts = [0u32; VERIFY_M - 1];
        if let Some(sd) = suffix_drafts {
            st.prefetched_draft = false;
            drafts = sd;
        } else {
            if !st.prefetched_draft {
                self.flush_ctx(st, dr)?;
                dr.upload_round(root, pos, 0, 0)
                    .map_err(|e| format!("Qwen4 드래프트 입력 실패: {e}"))?;
                dr.draft_run(true)
                    .map_err(|e| format!("Qwen4 드래프트 실행 실패: {e}"))?;
            } else {
                st.prefetched_draft = false;
            }
            if self.cond_sample {
                let mut u_rand = [0.0f64; VERIFY_M - 1];
                for u in &mut u_rand {
                    *u = sampler.rng.next_f64();
                }
                let (sampled, dists) = dr
                    .sample_cond_drafts(&u_rand, inv_t, self.cond_beta, cfg.top_k, cfg.top_p, cfg.min_p)
                    .map_err(|e| format!("Qwen4 조건부 드래프트 샘플링 실패: {e}"))?;
                for (i, (ids, probs)) in dists.into_iter().enumerate() {
                    if ids.is_empty() {
                        return Ok(None);
                    }
                    drafts[i] = sampled[i];
                    draft_q.push(SparseDist { ids, probs });
                }
            } else {
                let draft_rows = dr
                    .draft_topk(k_top, inv_t)
                    .map_err(|e| format!("Qwen4 드래프트 로짓 추출 실패: {e}"))?;
                if draft_rows.len() != (VERIFY_M - 1) {
                    return Err(format!("드래프트 행 수 {} != {}", draft_rows.len(), VERIFY_M - 1));
                }
                for i in 0..(VERIFY_M - 1) {
                    let q = match sparse_from_topk_proposal(&draft_rows[i], &cfg) {
                        Ok(d) if !d.ids.is_empty() => d,
                        _ => return Ok(None),
                    };
                    drafts[i] = sample_sparse(&q, &mut sampler.rng);
                    draft_q.push(q);
                }
            }
        }
        let mut window = [0u32; VERIFY_M];
        window[0] = root;
        window[1..].copy_from_slice(&drafts);
        st.seq.truncate(pos);
        st.seq.extend_from_slice(&window);
        self.exec
            .verify_graph_noargmax(&st.seq, pos, VERIFY_M)
            .map_err(|e| format!("Qwen4 검증창 실행 실패: {e}"))?;

        if st.penalties.active() {
            let rows = VERIFY_M;
            let mut extra_rep = vec![0u32; rows * 8];
            let mut extra_rep_n = vec![0i32; rows];
            let mut extra_gen = vec![0u32; rows * 8];
            let mut extra_gen_n = vec![0i32; rows];
            for r in 0..rows {
                let mut nr = 0usize;
                let mut ng = 0usize;
                for j in 0..=r {
                    let tok = window[j];
                    if !st.counts.contains_key(&tok) && !extra_rep[r * 8..r * 8 + nr].contains(&tok) {
                        if nr < 8 {
                            extra_rep[r * 8 + nr] = tok;
                            nr += 1;
                        }
                    }
                    if !st.gen_seen.contains_key(&tok) && !extra_gen[r * 8..r * 8 + ng].contains(&tok) {
                        if ng < 8 {
                            extra_gen[r * 8 + ng] = tok;
                            ng += 1;
                        }
                    }
                }
                extra_rep_n[r] = nr as i32;
                extra_gen_n[r] = ng as i32;
            }
            self.exec
                .apply_verify_penalties(
                    rows,
                    &st.counts_keys,
                    &st.gen_keys,
                    &extra_rep,
                    &extra_rep_n,
                    &extra_gen,
                    &extra_gen_n,
                    st.penalties.repeat_penalty,
                    st.penalties.presence_penalty,
                )
                .map_err(|e| format!("Qwen4 GPU 페널티 적용 실패: {e}"))?;
        }
        let target_rows = self
            .exec
            .extract_verify_topk(VERIFY_M, k_top, inv_t)
            .map_err(|e| format!("Qwen4 타깃 로짓 추출 실패: {e}"))?;

        let mut accepted = 0usize;
        let mut correction: Option<u32> = None;
        for i in 0..(VERIFY_M - 1) {
            let p = match sparse_from_topk(&target_rows[i], &cfg) {
                Ok(d) if !d.ids.is_empty() => d,
                _ => {
                    st.seq.truncate(pos);
                    st.seq.push(root);
                    return Ok(None);
                }
            };
            if used_suffix {
                let y = sample_sparse(&p, &mut sampler.rng);
                if y == drafts[i] {
                    accepted += 1;
                } else {
                    correction = Some(y);
                    break;
                }
            } else {
                match rejection_verify_step(&p, &draft_q[i], drafts[i], &mut sampler.rng) {
                    SparseRejection::Accepted => accepted += 1,
                    SparseRejection::Rejected { token } => {
                        correction = Some(token);
                        break;
                    }
                }
            }
        }
        let (k, bonus) = if let Some(tok) = correction {
            (accepted + 1, tok)
        } else {
            let p7 = match sparse_from_topk(&target_rows[VERIFY_M - 1], &cfg) {
                Ok(d) if !d.ids.is_empty() => d,
                _ => {
                    st.seq.truncate(pos);
                    st.seq.push(root);
                    return Ok(None);
                }
            };
            let b = sample_sparse(&p7, &mut sampler.rng);
            (VERIFY_M, b)
        };
        if !(1..=VERIFY_M).contains(&k) {
            return Err(format!("검증 수락 길이 오류: {k}"));
        }
        // GDN 롤백 커밋(side 스트림) ∥ 드래프터 탭 복사·컨텍스트 갱신(main 스트림) 병렬 겹침(-0.16 ms/rnd)
        self.exec
            .commit_accepted_on_side(k)
            .map_err(|e| format!("Qwen4 GDN 수락 커밋 실패: {e}"))?;
        dr.stage_taps_from_exec()
            .map_err(|e| format!("Qwen4 드래프터 수락 탭 복사 실패: {e}"))?;
        dr.upload_round(bonus, pos + k, pos, k)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 메타 실패: {e}"))?;
        dr.ctx_run(true)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 실행 실패: {e}"))?;
        self.exec
            .wait_side()
            .map_err(|e| format!("Qwen4 GDN 커밋 합류 실패: {e}"))?;
        st.seq.truncate(pos);
        st.seq.extend_from_slice(&window[..k]);
        st.seq.push(bonus);
        for j in 0..k {
            st.note_context_token(window[j]);
        }
        st.committed = pos + k;
        st.root = bonus;
        st.ctx_pending = 0;
        st.ctx_sync_pos = pos + k;
        let acc = (k - 1) as u32;
        if used_suffix && acc < 2 {
            st.suffix_cooldown = 2;
        } else if st.suffix_cooldown > 0 {
            st.suffix_cooldown -= 1;
        }
        let next_is_suffix = self.use_suffix
            && st.suffix_cooldown == 0
            && suffix_draft_m8(&st.seq[..=pos + k], 10).is_some();
        if !next_is_suffix && pos + k + VERIFY_M <= self.ctx {
            dr.draft_run(true)
                .map_err(|e| format!("Qwen4 다음 라운드 드래프트 프리페치 실패: {e}"))?;
            st.prefetched_draft = true;
        }
        st.note_spec_round(acc, k);
        Ok(Some((
            CommittedWindow {
                tokens: window[..k].to_vec(),
                accepted_draft_tokens: acc,
                proposed_draft_tokens: (VERIFY_M - 1) as u32,
            },
            acc,
        )))
    }

    /// AR 중 누적된 타깃 탭 행을 드래프터 컨텍스트에 반영한다.
    fn flush_ctx(
        &self,
        st: &mut ReqState,
        dr: &'static Qwen4Drafter<'static, 'static>,
    ) -> Result<(), String> {
        if st.ctx_pending == 0 {
            return Ok(());
        }
        let rows = st.ctx_pending;
        let pos0 = st.ctx_sync_pos;
        dr.ctx_prefill(pos0, rows, true)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 동기화 실패: {e}"))?;
        st.ctx_sync_pos = pos0 + rows;
        st.ctx_pending = 0;
        st.prefetched_draft = false;
        Ok(())
    }

    // ───────────────────────────── C4 다중 슬롯(DS_MAX_RUNNING ≥ 2) ─────────────────────────────

    /// 슬롯 작업 전 공통 준비: 컨텍스트 바인딩 + 드래프트 프리페치 무효화
    /// (다른 슬롯 작업이 드래프터·검증창 스크래치를 바꾸므로 프리페치 결과를 재사용하지 않는다).
    /// 보조 스트림 GDN 커밋은 Spec 라운드 안에서 이미 합류(`wait_side`)하므로 여기서 다시 기다리지 않는다
    /// (`ev_join`은 그래프 캡처 중에도 기록되는 이벤트라 캡처 밖 대기는 INVALID_VALUE).
    fn slot_prepare(&mut self) -> Result<(), String> {
        self.bind_ctx()?;
        self.slot_last_b1 = None;
        for st in self.slot_reqs.iter_mut().flatten() {
            st.prefetched_draft = false;
        }
        Ok(())
    }

    fn check_slot(&self, slot: usize) -> Result<(), String> {
        if self.pp.is_some() {
            return Err("Qwen4 PP에서는 배치 슬롯을 사용할 수 없다".into());
        }
        if slot >= self.max_running {
            return Err(format!("슬롯 {slot} ≥ DS_MAX_RUNNING {}", self.max_running));
        }
        Ok(())
    }

    /// 슬롯 요청 시작. 텍스트는 bounded 프리필 대기 상태로 두고 `false`, 이미지는 단독 경로로 즉시 프리필하고 `true`.
    /// 반환 `(디코드 준비 여부, 실제 프롬프트 길이)`. 이미지 요청은 호출자가 다른 활성 슬롯이 없을 때만 넣는다.
    /// `masker`: JSON 제약 요청이면 프리필 마지막 로짓을 호스트로 받도록 표시한다(이미지 경로는 즉시 첫 토큰까지 적용).
    #[allow(clippy::too_many_arguments)]
    pub fn slot_begin(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ds_core::ChatImage],
        config: &SamplerConfig,
        penalties: Qwen4Penalties,
        sampler: &mut CoreSampler,
        masker: Option<&mut ds_core::JsonLogitMasker>,
    ) -> Result<(bool, usize), String> {
        self.check_slot(slot)?;
        self.slot_prepare()?;
        self.slot_reqs[slot] = None;
        self.slot_prefill[slot] = None;
        self.slot_cached[slot] = 0;
        self.exec.select_slot(slot)?;
        if !images.is_empty() {
            self.req = None;
            let r = self.begin_request_with_images_constrained(prompt, images, config, penalties, sampler, masker, None);
            self.slot_reqs[slot] = self.req.take();
            return r.map(|(_, _, eff)| (true, eff));
        }
        if prompt.is_empty() {
            return Err("빈 프롬프트".into());
        }
        if prompt.len() > self.ctx {
            return Err(format!("프롬프트 {} 토큰 > 슬롯 ctx {}", prompt.len(), self.ctx));
        }
        let pen = sanitize_penalties(penalties);
        let sampling = !config.is_greedy() || pen.active();
        let need_host_logits =
            masker.is_some() || (sampling && (config.is_greedy() || topk_k_for(config).is_none()));
        let (chunk_end, _) = slot_prefill_plan(prompt.len());
        let sys_checkpoint = if self.shared_prefix.enabled() {
            super::prefix_shared::system_checkpoint(prompt, chunk_end, self.exec.slot_layout().near_cap)
        } else {
            None
        };
        self.slot_prefill[slot] = Some(SlotPrefill {
            prompt: prompt.to_vec(),
            pos: 0,
            chunk_end,
            sys_checkpoint,
            pen,
            sampling,
            need_host_logits,
        });
        Ok((false, prompt.len()))
    }

    /// 슬롯 프리필을 최대 `max_chunk` 토큰 전진한다. 끝나면 첫 토큰을 확정하고 `true`(디코드 준비).
    /// `with_drafter`면 드래프터 컨텍스트도 채운다(다른 슬롯이 디코드 중일 때는 끄는 것이 호출자 정책).
    /// `masker`: JSON 제약 요청이면 첫 토큰을 호스트 로짓 마스킹으로 확정한다(`slot_begin`과 같은 값).
    pub fn slot_prefill_step(
        &mut self,
        slot: usize,
        max_chunk: usize,
        with_drafter: bool,
        sampler: &mut CoreSampler,
        masker: Option<&mut ds_core::JsonLogitMasker>,
    ) -> Result<bool, String> {
        self.check_slot(slot)?;
        self.slot_prepare()?;
        let mut p = self.slot_prefill[slot].take().ok_or_else(|| format!("슬롯 {slot} 프리필 대기 없음"))?;
        let cp = self.chunk.ok_or("Qwen4 청크 프리필 미초기화")?;
        // 드래프터 링이 슬롯별이면 다른 슬롯 디코드 중에도 이 슬롯 링만 채운다(슬롯 격리, 배치 Spec 수락률).
        let dr = if with_drafter || self.drafter.is_some_and(|d| d.slot_rings() > 1) { self.drafter } else { None };
        let len = p.prompt.len();
        let (_, last_rows) = slot_prefill_plan(len);
        if p.pos == 0 {
            // 동시 입장한 다른 슬롯이 방금 저장한 스냅샷도 첫 프리필 직전에 조회한다(L < len, L ≤ chunk_end 보장).
            p.pos = self.restore_shared_prefix(slot, &p.prompt)?;
            self.slot_cached[slot] = p.pos;
        }
        let out = if p.pos < p.chunk_end {
            // 청크 구간: bounded 전진. 꼬리 창이 남으면 head 없이 체크포인트까지만(단독 경로와 같은 드래프터 창 기준).
            let head = p.chunk_end == len;
            // 시스템 경계 전이면 이번 스텝 끝을 경계에 맞춰 캡한다(정확히 `pos == sys_chk`에서 저장).
            let sys_chk = p.sys_checkpoint.filter(|&c| p.pos < c);
            let step_cap = sys_chk.map_or(max_chunk, |c| max_chunk.min(c - p.pos));
            let step = cp
                .prefill_step(slot, &p.prompt[..p.chunk_end], p.pos, step_cap, head, dr, head && p.need_host_logits)
                .map_err(|e| format!("Qwen4 슬롯 {slot} 청크 프리필 실패: {e}"))?;
            p.pos = step.next_pos;
            if sys_chk == Some(p.pos) {
                self.save_shared_prefix(slot, &p.prompt[..p.pos])?;
            }
            if p.pos == p.chunk_end {
                self.save_shared_prefix(slot, &p.prompt[..p.chunk_end])?;
            }
            if !(step.done && head) {
                self.slot_prefill[slot] = Some(p);
                return Ok(false);
            }
            step.out
        } else {
            // 검증창 구간(≤64토큰 전체 또는 비정렬 꼬리 1~3토큰): 단독 경로와 같은 `prefill_windows_from`.
            self.exec.select_slot(slot)?;
            self.exec
                .prefill_windows_from(&p.prompt, p.pos, dr, p.need_host_logits)
                .map_err(|e| format!("Qwen4 슬롯 {slot} 창 프리필 실패: {e}"))?
        };
        self.req = None;
        let r = self.init_req_state(p.prompt, out, last_rows, p.pen, p.sampling, sampler, masker);
        self.slot_reqs[slot] = self.req.take();
        r.map(|()| true)
    }

    /// 디코드 1라운드(슬롯 B개). `B == 1`은 단독 경로(Spec/AR, 검증↔커밋 원자) 그대로, `B ≥ 2`는 배치 AR(M=B).
    /// `samplers[i]`는 `slots[i]`의 샘플러.
    /// `masker`: JSON 제약 슬롯(배타 입장이라 항상 B=1)의 마스커. B≥2 배치(AR/Spec)에는 마스킹 경로가 없으므로 거부한다.
    pub fn slot_decode(
        &mut self,
        slots: &[usize],
        samplers: &mut [&mut CoreSampler],
        masker: Option<&mut ds_core::JsonLogitMasker>,
    ) -> Result<Vec<CommittedWindow>, String> {
        if slots.is_empty() || slots.len() != samplers.len() {
            return Err(format!("슬롯 {}개 / 샘플러 {}개 불일치", slots.len(), samplers.len()));
        }
        if masker.is_some() && slots.len() > 1 {
            return Err("JSON 제약 슬롯은 단독(B=1)으로만 디코드한다".into());
        }
        for &s in slots {
            self.check_slot(s)?;
        }
        if let [s] = *slots {
            // 같은 슬롯 B=1 연속이면 프리페치 유지(단독 경로와 같은 비동기 드래프트 겹침), 아니면 무효화.
            if self.slot_last_b1 == Some(s) {
                self.bind_ctx()?;
            } else {
                self.slot_prepare()?;
            }
            self.exec.select_slot(s)?;
            self.req = Some(self.slot_reqs[s].take().ok_or_else(|| format!("슬롯 {s} 디코드 상태 없음"))?);
            let r = self.step_decode_constrained(samplers[0], masker);
            self.slot_reqs[s] = self.req.take();
            self.slot_last_b1 = r.is_ok().then_some(s);
            return r.map(|w| vec![w]);
        }
        self.slot_prepare()?;
        let mut sts = Vec::with_capacity(slots.len());
        for &s in slots {
            match self.slot_reqs[s].take() {
                Some(st) => sts.push(st),
                None => {
                    for (&t, st) in slots.iter().zip(sts) {
                        self.slot_reqs[t] = Some(st);
                    }
                    return Err(format!("슬롯 {s} 디코드 상태 없음"));
                }
            }
        }
        let r = match self.batch_spec_k(slots, &sts, samplers) {
            Some(k) => self.batch_spec_round(slots, &mut sts, samplers, k),
            None => self.batch_round(slots, &mut sts, samplers),
        };
        for (&s, st) in slots.iter().zip(sts) {
            self.slot_reqs[s] = Some(st);
        }
        r
    }

    /// 배치 AR 1라운드: 진입 전 드래프터 미반영 탭 flush(활성 슬롯에서) → `step_batch_ar` → 슬롯별 샘플링·커밋.
    fn batch_round(
        &self,
        slots: &[usize],
        sts: &mut [ReqState],
        samplers: &mut [&mut CoreSampler],
    ) -> Result<Vec<CommittedWindow>, String> {
        if let Some(dr) = self.drafter {
            for (&s, st) in slots.iter().zip(sts.iter_mut()) {
                if st.ctx_pending > 0 {
                    self.exec.select_slot(s)?;
                    self.flush_ctx(st, dr)?;
                }
            }
        }
        for st in sts.iter() {
            if st.committed >= self.ctx {
                return Err(format!("컨텍스트 한계 도달({})", self.ctx));
            }
        }
        let rows: Vec<BatchInput<'_>> = slots
            .iter()
            .zip(sts.iter())
            .map(|(&slot, st)| BatchInput { slot, tokens: &st.seq, pos: st.committed })
            .collect();
        self.exec.step_batch_ar(&rows).map_err(|e| format!("Qwen4 배치 AR 실패: {e}"))?;
        drop(rows);
        let b = slots.len();
        let greedy_toks = if sts.iter().any(|st| !st.sampling) {
            self.exec.read_batch_tokens(b).map_err(|e| format!("Qwen4 배치 argmax 읽기 실패: {e}"))?
        } else {
            Vec::new()
        };
        let logits = if sts.iter().any(|st| st.sampling) {
            self.exec.read_batch_logits(b).map_err(|e| format!("Qwen4 배치 로짓 읽기 실패: {e}"))?
        } else {
            Vec::new()
        };
        let mut out = Vec::with_capacity(b);
        for (i, st) in sts.iter_mut().enumerate() {
            let pos = st.committed;
            let root = st.root;
            let next = if st.sampling {
                st.note_context_token(root);
                let mut row = logits[i * VOCAB..(i + 1) * VOCAB].to_vec();
                st.apply_penalties(&mut row);
                samplers[i].sample(&mut row)
            } else {
                greedy_toks[i]
            };
            st.prefetched_draft = false;
            st.seq.truncate(pos);
            st.seq.push(root);
            st.seq.push(next);
            st.committed = pos + 1;
            st.root = next;
            st.note_ar_round();
            out.push(CommittedWindow { tokens: vec![root], accepted_draft_tokens: 0, proposed_draft_tokens: 0 });
        }
        Ok(out)
    }

    /// 배치 Spec 가능 여부 → 슬롯당 K(C4-P26-2B). 조건: `B ≤ DS_QWEN4_BATCH_SPEC`(기본 4), 드래프터 슬롯별 링, QSA 활성,
    /// B=2..4, 모든 슬롯 페널티 없음·`min_p = 0`·`pos + K ≤ ctx`. 아니면 `None` → 기존 배치 AR 폴백.
    fn batch_spec_k(&self, slots: &[usize], sts: &[ReqState], samplers: &[&mut CoreSampler]) -> Option<usize> {
        let k = ds_cuda::qwen4_slots::batch_spec_k(slots.len())?;
        let dr = self.drafter?;
        let ok = slots.len() <= self.batch_spec_max_b
            && dr.slot_rings() >= self.max_running
            && self.exec.qsa_enabled()
            && sts.iter().zip(samplers).all(|(st, sm)| {
                !st.penalties.active()
                    && st.committed + k <= self.ctx
                    && (!st.sampling || sm.config.min_p <= 0.0)
            });
        ok.then_some(k)
    }

    /// 배치 Spec 1라운드(C4-P26-2B): ① B×K DFlash2 한 번(슬롯별 링·합성곱 경계) → ② M=B·K 검증 그래프 1회(슬롯 상태 읽기 전용)
    /// → ③ 슬롯별 공통 `spec_accept_by`(T≤0.01 argmax 비트 동일, T>0 Coupled Gumbel-Max `(seed, pos+i+1)`) → 수락 행만
    /// GDN S 커밋 + 슬롯 드래프터 링에 수락 탭 커밋. 방출 토큰은 항상 타깃 표본이라 무편향.
    fn batch_spec_round(
        &self,
        slots: &[usize],
        sts: &mut [ReqState],
        samplers: &mut [&mut CoreSampler],
        k: usize,
    ) -> Result<Vec<CommittedWindow>, String> {
        let dr = self.drafter.ok_or("배치 Spec 드래프터 없음")?;
        let n = slots.len();
        let mut inputs = Vec::with_capacity(n);
        for ((&s, st), sm) in slots.iter().zip(sts.iter_mut()).zip(samplers.iter()) {
            self.exec.select_slot(s)?;
            self.flush_ctx(st, dr)?;
            let mut cfg = sm.config;
            if !st.sampling || spec_greedy_t(cfg.temperature) {
                cfg.temperature = 0.0;
            }
            inputs.push(ds_cuda::qwen4_dflash::DraftSlot { slot: s, anchor: st.root, pos: st.committed, cfg });
        }
        let drafts = dr.draft_batch(&inputs).map_err(|e| format!("Qwen4 다중 슬롯 초안 실패: {e}"))?;
        for (st, d) in sts.iter_mut().zip(drafts.chunks_exact(k - 1)) {
            st.seq.truncate(st.committed);
            st.seq.push(st.root);
            st.seq.extend_from_slice(d);
        }
        let rows: Vec<BatchInput<'_>> = slots
            .iter()
            .zip(sts.iter())
            .map(|(&slot, st)| BatchInput { slot, tokens: &st.seq, pos: st.committed })
            .collect();
        self.exec.step_batch_spec(&rows, k).map_err(|e| format!("Qwen4 배치 Spec 검증 실패: {e}"))?;
        drop(rows);
        let targets = dr.batch_targets(&inputs)?;
        let mut commits = Vec::with_capacity(n);
        let mut outs = Vec::with_capacity(n);
        for (b, st) in sts.iter().enumerate() {
            let (row0, pos) = (b * k, st.committed);
            let (acc, emitted) = ds_core::spec_accept_by(&st.seq[pos + 1..pos + k], |i| targets[row0 + i]);
            commits.push((slots[b], row0, acc));
            outs.push(emitted);
        }
        self.exec.commit_batch_spec(&commits).map_err(|e| format!("Qwen4 배치 Spec GDN 커밋 실패: {e}"))?;
        let mut windows = Vec::with_capacity(n);
        for (((&s, st), &(_, row0, acc)), emitted) in slots.iter().zip(sts.iter_mut()).zip(&commits).zip(outs) {
            let pos = st.committed;
            let bonus = *emitted.last().ok_or("배치 Spec 방출 토큰 없음")?;
            self.exec.select_slot(s)?;
            dr.stage_taps_rows(row0, acc).map_err(|e| format!("Qwen4 배치 Spec 탭 스테이징 실패: {e}"))?;
            dr.upload_round(bonus, pos + acc, pos, acc).map_err(|e| format!("Qwen4 배치 Spec 컨텍스트 메타 실패: {e}"))?;
            dr.ctx_run(true).map_err(|e| format!("Qwen4 배치 Spec 컨텍스트 실행 실패: {e}"))?;
            let committed = st.seq[pos..pos + acc].to_vec();
            if st.sampling {
                for &t in &committed {
                    st.note_context_token(t);
                }
            }
            st.seq.truncate(pos + acc);
            st.seq.push(bonus);
            st.committed = pos + acc;
            st.root = bonus;
            st.ctx_pending = 0;
            st.ctx_sync_pos = pos + acc;
            st.prefetched_draft = false;
            st.log_rounds += 1;
            st.log_spec_rounds += 1;
            st.log_acc += (acc - 1) as u64;
            st.log_prop += (k - 1) as u64;
            st.log_tokens += acc as u64;
            windows.push(CommittedWindow {
                tokens: committed,
                accepted_draft_tokens: (acc - 1) as u32,
                proposed_draft_tokens: (k - 1) as u32,
            });
        }
        Ok(windows)
    }

    /// 슬롯 `slot`이 공유 Prefix에서 복원한 토큰 수(`cached_tokens`).
    pub fn slot_cached_tokens(&self, slot: usize) -> usize {
        self.slot_cached.get(slot).copied().unwrap_or(0)
    }

    /// 공유 Prefix 적중 시 슬롯 파티션으로 D2D 복원하고 복원 길이(미적중 0)를 돌려준다.
    fn restore_shared_prefix(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, String> {
        let ex = self.exec;
        let Some(hit) = self.shared_prefix.lookup(prompt) else { return Ok(0) };
        let len = hit.tokens.len();
        ex.restore_slot_prefix(slot, hit.data.as_raw(), len)
            .map_err(|e| format!("Qwen4 슬롯 {slot} 공유 Prefix 복원 실패: {e}"))?;
        Ok(len)
    }

    /// 슬롯 `[0, len)`(4 배수, `≤ near_cap`)을 공유 Prefix로 저장한다. 예산·VRAM 여유(512 MiB 마진)가 없으면 생략.
    fn save_shared_prefix(&mut self, slot: usize, tokens: &[u32]) -> Result<(), String> {
        let len = tokens.len();
        if !self.shared_prefix.enabled() || len == 0 || len % 4 != 0 || len > self.exec.slot_layout().near_cap {
            return Ok(());
        }
        let bytes = self.exec.slot_prefix_bytes(len)? as u64;
        if !self.shared_prefix.reserve(bytes, tokens) {
            return Ok(());
        }
        let free = self.drv.mem_get_info().map_err(|e| e.to_string())?.0;
        if free < bytes + (512 << 20) {
            return Ok(());
        }
        let Ok(buf) = self.drv.mem_alloc(bytes as usize) else { return Ok(()) };
        self.exec
            .save_slot_prefix(slot, buf.as_raw(), len)
            .map_err(|e| format!("Qwen4 슬롯 {slot} 공유 Prefix 저장 실패: {e}"))?;
        self.shared_prefix.insert(tokens, bytes, buf);
        Ok(())
    }

    /// 슬롯 요청 종료/취소: 스트림 동기화 후 그 슬롯의 GPU·호스트 상태만 초기화(다른 슬롯 무접촉).
    pub fn slot_end(&mut self, slot: usize) {
        if self.check_slot(slot).is_err() {
            return;
        }
        let _ = self.bind_ctx();
        self.slot_last_b1 = None;
        if let Err(e) = self.exec.synchronize() {
            eprintln!("[qwen4-c4] 슬롯 {slot} 종료 동기화 실패: {e}");
        }
        self.slot_reqs[slot] = None;
        self.slot_prefill[slot] = None;
        self.slot_cached[slot] = 0;
        if let Err(e) = self.exec.reset_slot(slot) {
            eprintln!("[qwen4-c4] 슬롯 {slot} 상태 초기화 실패: {e}");
        }
    }

    /// 코드 펜스/JSON 패턴 등장 시 AR 구간에서 Spec 프로브를 조기 트리거한다.
    pub fn note_output_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let trigger = text.contains("```")
            || text.contains("{\"")
            || text.contains("\n{")
            || text.contains("def ")
            || text.contains("class ")
            || text.contains("import ");
        if trigger {
            if let Some(st) = self.req.as_mut() {
                if st.mode == SpecMode::Ar && self.adaptive_spec {
                    st.probe_hint = true;
                }
            }
        }
    }

    /// 요청 종료/취소 시 스트림을 동기화하고 KV/GDN/PLE/QSA/드래프터 상태를 초기화한다.
    pub fn end_request(&mut self) {
        if self.spec_log {
            if let Some(st) = &self.req {
                // 명시적인 검증 모드에서만 생성 ID를 남긴다. 프롬프트와 다음 미확정 root는 제외한다.
                if env_flag("DS_QWEN4_LOG_TOKEN_IDS") {
                    let start = st.committed.saturating_sub(st.log_tokens as usize);
                    if let Some(ids) = st.seq.get(start..st.committed) {
                        eprintln!("[qwen4-ids] {ids:?}");
                    }
                }
                let avg = if st.log_spec_rounds > 0 {
                    st.log_acc as f64 / st.log_spec_rounds as f64
                } else {
                    0.0
                };
                eprintln!(
                    "[qwen4-spec] tokens={} rounds={} spec={} ar={} acc={} prop={} avg_acc={:.3} committed={} host_prep_ms={:.3}",
                    st.log_tokens,
                    st.log_rounds,
                    st.log_spec_rounds,
                    st.log_ar_rounds,
                    st.log_acc,
                    st.log_prop,
                    avg,
                    st.committed,
                    self.exec.host_prep_s.replace(0.0) * 1e3
                );
            }
        }
        self.req = None;
        if let Some(pp) = &self.pp {
            if let Err(e) = pp.reset_head() {
                eprintln!("[qwen4-pp] 두 번째 GPU 요청 종료 실패: {e}");
            }
        }
        if self.bind_ctx().is_err() {
            return;
        }
        if let Err(e) = self.exec.synchronize() {
            eprintln!("[qwen4] 요청 종료 동기화 실패: {e}");
        }
        if let Err(e) = self.exec.reset() {
            eprintln!("[qwen4] 요청 종료 상태 초기화 실패: {e}");
        }
    }

    /// 벤치/진단용 누적 통계 요약(현재 테스트 가드 확인용).
    pub fn debug_spec_stats(&self) -> SpecStats {
        SpecStats::default()
    }
}

/// `VOCAB` 재노출(샘플링 경로 검증용).
const VOCAB: usize = 248_320;

/// T>0 고속 경로에서 GPU가 추출할 상위 K. 조건 미충족이면 None(정확 AR 폴백).
fn topk_k_for(cfg: &SamplerConfig) -> Option<usize> {
    if cfg.is_greedy() {
        return None;
    }
    if cfg.top_k > 0 {
        if cfg.top_k > 128 {
            return None;
        }
        Some(((cfg.top_k as usize).max(64)).min(128))
    } else {
        let apply_top_p = cfg.top_p.is_finite() && cfg.top_p > 0.0 && cfg.top_p < 1.0;
        let apply_min_p = cfg.min_p.is_finite() && cfg.min_p > 0.0;
        if apply_top_p || apply_min_p { Some(256) } else { None }
    }
}

/// GPU 상위-K 추출 결과를 ds-core 희소 필터로 변환한다.
fn sparse_from_topk_proposal(
    row: &ds_cuda::qwen4_sampling::TopkRow,
    cfg: &SamplerConfig,
) -> Result<SparseDist, SparseDistError> {
    proposal_probs_sparse(&row.cands, cfg)
}

fn sparse_from_topk(
    row: &ds_cuda::qwen4_sampling::TopkRow,
    cfg: &SamplerConfig,
) -> Result<SparseDist, SparseDistError> {
    let temp = cfg.temperature as f64;
    let total = if row.lse_scaled.is_finite() && row.max_logit.is_finite() && temp > 0.0 {
        let max_scaled = row.max_logit as f64 / temp;
        let t = ((row.lse_scaled as f64) - max_scaled).exp();
        if t.is_finite() && t > 0.0 { Some(t) } else { None }
    } else {
        None
    };
    filtered_probs_sparse(&row.cands, cfg, total)
}

// 가중치가 이미 소유한 요청용 mmap과 선택 샤드만 공유한다. GPU 포인터는 전달하지 않는다.
fn warm_host_tables(pack: &std::sync::Arc<ds_core::fitq2_pack::Fitq2Pack>) {
    if !cfg!(target_os = "linux") || std::env::var("DS_QWEN4_PLE_WARM").as_deref() == Ok("0") {
        return;
    }
    let pack = pack.clone();
    let run = move || {
        let start = Instant::now();
        let mf = pack.manifest();
        let mut ids: Vec<_> = mf.tensors.values()
            .filter(|t| matches!(t.role.as_str(), "embedding" | "table"))
            .map(|t| t.shard).collect();
        ids.sort_unstable();
        ids.dedup();
        let bytes: u64 = ids.iter().map(|&i| mf.shards[i].bytes).sum();
        let available = ds_core::fitq2_pack::meminfo_bytes("MemAvailable").unwrap_or(0);
        if !warm_fits(available, bytes) {
            eprintln!("[qwen4-ple] 워밍 생략 가용={available} B 대상={bytes} B");
            return;
        }
        let loaded = pack.warm_host_shards(&ids);
        let status = if loaded == bytes { "완료" } else { "일부 적재" };
        eprintln!("[qwen4-ple] 워밍 {status} {:.3}s {loaded}/{bytes} B 샤드={}", start.elapsed().as_secs_f64(), ids.len());
    };
    if let Err(e) = std::thread::Builder::new().name("q4-ple-warm".into()).spawn(run) {
        eprintln!("[qwen4-ple] 워밍 스레드 생성 실패 {e}");
    }
}

fn warm_fits(available: u64, bytes: u64) -> bool {
    // 워밍은 선택 사항이다. 다른 요청·프로세스용으로 최소 4 GiB를 남긴다.
    available.saturating_sub(bytes) >= 4 << 30
}

// 10개 전역 어텐션층의 K/V, 2×16 FP16 스케일, QSA 4토큰당 128 FP16 블록 키.
// 드래프터, 청크 스크래치, GDN, CUDA 컨텍스트 및 그래프를 위한 고정 여유를 뺀다.
fn fitq2_ctx(free_mib: u64, weights: u64, requested: usize, fp16: bool) -> usize {
    let reserve = fitq2_reserve_mib(free_mib, fp16);
    ctx_for_budget((free_mib.saturating_sub(reserve) << 20).saturating_sub(weights), requested, fp16)
}

fn ctx_for_budget(bytes: u64, requested: usize, fp16: bool) -> usize {
    let capacity = bytes / slots::slot_token_bytes(fp16);
    let cap = [1048576, 524288, 393216, 262144, 131072, 65536, 32768, 16384]
        .into_iter()
        .find(|&n| n <= capacity)
        .unwrap_or(8192);
    requested.min(cap as usize).max(1)
}

/// 드래프터·청크 스크래치·GDN·CUDA 컨텍스트·그래프 공유 예약(MiB). 단일(`fitq2_ctx`)·다중 슬롯 산정 공용.
fn fitq2_reserve_mib(free_mib: u64, fp16: bool) -> u64 {
    if !fp16 && free_mib >= 21_500 {
        3_200
    } else if !fp16 && free_mib < 13_000 {
        // M=512에서 드래프터·그래프 포함 실측 약 1,320 MiB에 여유 30 MiB를 둔다.
        1_350
    } else {
        2_400
    }
}

/// 가용 VRAM(`free_mib`)과 KV dtype에 따른 Qwen4 자동 컨텍스트 결정(`DS_QWEN4_CTX` 미지정 시).
///
/// - Linux 헤드리스 24GB(`free >= 22,500 MiB`): INT8 KV `512K`, FP16 KV `256K`
/// - Windows WDDM / 데스크톱 24GB(`20,000..22,499 MiB`): INT8 KV `256K`, FP16 KV `128K` (OOM 방지)
/// - 저여유 VRAM: 단계적 안전 하향(`64K` / `32K` / `16K`)
pub fn select_qwen4_auto_ctx(
    free_mib: Option<u64>,
    requested_max_context: usize,
    kv_fp16: bool,
) -> usize {
    let cap = match (kv_fp16, free_mib) {
        (true, Some(f)) if f >= QWEN4_AUTO_512K_FREE_MIB => QWEN4_FP16_DEFAULT_CTX,
        (true, Some(f)) if f >= 19_500 => 131_072,
        (true, Some(_)) => 32_768,
        (true, None) => QWEN4_FP16_DEFAULT_CTX,
        (false, Some(f)) if f >= QWEN4_AUTO_512K_FREE_MIB => QWEN4_DEFAULT_CTX,
        (false, Some(f)) if f >= QWEN4_AUTO_256K_FREE_MIB => QWEN4_FP16_DEFAULT_CTX,
        (false, Some(f)) if f >= QWEN4_AUTO_64K_FREE_MIB => 65_536,
        (false, Some(_)) => 16_384,
        (false, None) => QWEN4_DEFAULT_CTX,
    };
    requested_max_context.min(cap).max(1)
}

/// 런타임 ctx 결정: `DS_QWEN4_CTX` 우선, 없으면 요청 상한과 524,288 중 작은 값.
pub fn qwen4_ctx_from(requested_max_context: usize) -> usize {
    match std::env::var("DS_QWEN4_CTX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        Some(v) => v,
        None => requested_max_context.min(QWEN4_DEFAULT_CTX).max(1),
    }
}

#[cfg(test)]
mod auto_ctx_tests {
    use super::*;

    #[test]
    fn warm_guard() {
        assert!(!warm_fits(0, 39 << 30));
        assert!(!warm_fits((43 << 30) - 1, 39 << 30));
        assert!(warm_fits(43 << 30, 39 << 30));
    }

    #[test]
    fn fitq2_24gb_auto_ctx() {
        // 384K INT8 KV + 스케일 + QSA = 4320 MiB.
        let limit = (23_847 - 3_200 - 4_320) << 20;
        assert_eq!(fitq2_ctx(23_847, 16_521_128_704, 524_288, false), 393_216);
        assert_eq!(fitq2_ctx(23_847, limit, 524_288, false), 393_216);
        assert_eq!(fitq2_ctx(23_847, limit + 1, 524_288, false), 262_144);
    }

    #[test]
    fn slot_prefill_plan_mirrors_single_path_prefix_miss() {
        // ≤64: 전부 검증창(마지막 창 행 = len % 8, 0이면 8)
        assert_eq!(slot_prefill_plan(1), (0, 1));
        assert_eq!(slot_prefill_plan(40), (0, 8));
        assert_eq!(slot_prefill_plan(64), (0, 8));
        assert_eq!(slot_prefill_plan(63), (0, 7));
        // 65..255: 전부 청크
        assert_eq!(slot_prefill_plan(65), (65, 1));
        assert_eq!(slot_prefill_plan(255), (255, 1));
        // 256+ 정렬: 전부 청크 / 비정렬: 4-정렬 체크포인트 + 꼬리 창
        assert_eq!(slot_prefill_plan(8192), (8192, 1));
        assert_eq!(slot_prefill_plan(8193), (8192, 1));
        assert_eq!(slot_prefill_plan(8195), (8192, 3));
        assert_eq!(slot_prefill_plan(257), (256, 1));
    }

    #[test]
    fn multi_slot_reserve_tiers_match_single_slot() {
        // 다중 슬롯 자동 산정은 단일 경로와 같은 공유 예약을 쓴다(24GB 3,200 / 16GB 2,400 / 12GB 1,350 MiB).
        assert_eq!(fitq2_reserve_mib(23_847, false), 3_200);
        assert_eq!(fitq2_reserve_mib(16_384, false), 2_400);
        assert_eq!(fitq2_reserve_mib(11_776, false), 1_350);
        assert_eq!(fitq2_reserve_mib(23_847, true), 2_400);
        let w375 = 16_521_128_704u64;
        let w175 = 7_540u64 << 20;
        for (free, w, want) in [(23_847u64, w375, 65_536usize), (23_847, w175, 262_144), (16_384, w175, 131_072), (11_776, w175, 32_768)] {
            let got = slots::auto_slot_ctx(free, w, fitq2_reserve_mib(free, false), 4, 1_048_576, false).unwrap();
            assert_eq!(got, want, "free={free}");
        }
        // max_running=1 비회귀: 단일 경로 결과는 그대로(24GB 384K / 12GB 256K).
        assert_eq!(slots::plan_qwen4_ctx(1, None, || fitq2_ctx(23_847, w375, 524_288, false), || unreachable!()).unwrap().slot_ctx, 393_216);
        assert_eq!(slots::plan_qwen4_ctx(1, None, || fitq2_ctx(11_776, w175, 524_288, false), || unreachable!()).unwrap().slot_ctx, 262_144);
    }

    #[test]
    fn fitq2_12gb_auto_ctx() {
        // 256K INT8 KV + 스케일 + QSA = 2,880 MiB. 경계에서 한 바이트라도 부족하면 하향한다.
        let weights = 7_540 << 20;
        assert_eq!(fitq2_ctx(11_776, weights, 524_288, false), 262_144);
        let limit = (11_776 - 1_350 - 2_880) << 20;
        assert_eq!(fitq2_ctx(11_776, limit, 524_288, false), 262_144);
        assert_eq!(fitq2_ctx(11_776, limit + 1, 524_288, false), 131_072);
        assert_eq!(fitq2_ctx(11_776, weights, 524_288, true), 65_536);
    }

    #[test]
    fn auto_ctx_scales_by_free_vram_and_kv_dtype() {
        // Linux 헤드리스 RTX 3090 (가용 ~23,788 MiB)
        assert_eq!(select_qwen4_auto_ctx(Some(23_788), 524_288, false), 524_288);
        assert_eq!(select_qwen4_auto_ctx(Some(23_788), 524_288, true), 262_144);
        // Windows WDDM / 모니터 연결 RTX 3090 (가용 ~21,500 MiB) → 256K 안전 하향
        assert_eq!(select_qwen4_auto_ctx(Some(21_500), 524_288, false), 262_144);
        assert_eq!(select_qwen4_auto_ctx(Some(21_500), 524_288, true), 131_072);
        // 16~18 GiB 가용
        assert_eq!(select_qwen4_auto_ctx(Some(18_000), 524_288, false), 65_536);
        assert_eq!(select_qwen4_auto_ctx(Some(16_000), 524_288, false), 16_384);
        // 요청 상한이 더 작으면 요청 상한 준수
        assert_eq!(select_qwen4_auto_ctx(Some(23_788), 65_536, false), 65_536);
    }

    #[test]
    fn batch_spec_toggle_greedy_threshold_and_routing() {
        assert_eq!(qwen4_batch_spec_max_b_from(None), 4);
        assert_eq!(qwen4_batch_spec_max_b_from(Some("1")), 4);
        assert_eq!(qwen4_batch_spec_max_b_from(Some("2")), 2);
        assert_eq!(qwen4_batch_spec_max_b_from(Some(" 0 ")), 0);
        assert_eq!(qwen4_batch_spec_max_b_from(Some("3")), 3);
        assert_eq!(qwen4_batch_spec_max_b_from(Some("4")), 4);
        assert_eq!(qwen4_batch_spec_max_b_from(Some("9")), 4);
        assert_eq!(qwen4_batch_spec_max_b_from(Some("x")), 4);
        assert!(spec_greedy_t(0.0) && spec_greedy_t(0.01) && spec_greedy_t(f32::NAN) && !spec_greedy_t(0.7));
        // B≥2: 배치 Spec 우선, 미지원 조건은 배치 AR 폴백. B=1 단독 경로는 그 앞에서 반환(무변경).
        let src = include_str!("gpu_runtime.rs");
        let b1 = src.find("let r = self.step_decode_constrained(samplers[0], masker);").unwrap();
        let spec = src.find("Some(k) => self.batch_spec_round(").unwrap();
        let ar = src.find("None => self.batch_round(").unwrap();
        assert!(b1 < spec && spec < ar);
    }

    #[test]
    fn suffix_draft_m8_matches_recent_longest_suffix() {
        let seq = [10, 20, 30, 40, 50, 1, 2, 3, 4, 5, 6, 7, 99, 10, 20, 30, 40, 50];
        assert_eq!(suffix_draft_m8(&seq, 4), Some([1, 2, 3, 4, 5, 6, 7]));
        assert_eq!(suffix_draft_m8(&seq, 6), None);
    }
}

/// 최근 컨텍스트(최대 32,768토큰)에서 `seq` 꼬리와 `min_match`개 이상 연속 일치하는
/// 가장 최근/최장 과거 위치를 찾아 후속 7토큰 초안을 반환한다(CPU ~2 µs, 드래프터 0 ms).
fn suffix_draft_m8(seq: &[u32], min_match: usize) -> Option<[u32; VERIFY_M - 1]> {
    let n = seq.len();
    let k = VERIFY_M - 1;
    if n < min_match + k + 1 {
        return None;
    }
    let last = seq[n - 1];
    let prev1 = seq[n - 2];
    let prev2 = seq[n - 3];
    let start_min = n.saturating_sub(32_768).max(min_match - 1);
    let end_max = n - k - 1; // 후속 k개(idx+1..=idx+k)가 유효해야 한다
    let mut best_len = min_match - 1;
    let mut best_idx: Option<usize> = None;
    let mut i = end_max;
    while i >= start_min {
        if seq[i] == last && seq[i - 1] == prev1 && seq[i - 2] == prev2 {
            let max_l = (i + 1).min(16).min(n - 1);
            let mut l = 3usize;
            while l < max_l && seq[i - l] == seq[n - 1 - l] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
                best_idx = Some(i);
                if l >= 12 {
                    break;
                }
            }
        }
        if i == start_min {
            break;
        }
        i -= 1;
    }
    let idx = best_idx?;
    let mut out = [0u32; VERIFY_M - 1];
    out.copy_from_slice(&seq[idx + 1..idx + 1 + k]);
    Some(out)
}

fn normalize_model_dir(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let parent = path.parent().unwrap_or(Path::new("."));
        if name.eq_ignore_ascii_case("model.fitq") || name == "fitq_manifest.json" {
            return Ok(parent.to_path_buf());
        }
        if parent.join("model.fitq").is_file() {
            return Ok(parent.to_path_buf());
        }
        return Err(format!(
            "Qwen4 모델 파일은 model.fitq여야 합니다(지정: {})",
            path.display()
        ));
    }
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    Err(format!("Qwen4 모델 경로가 없습니다: {}", path.display()))
}

fn normalize_drafter_dir(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        let parent = path.parent().unwrap_or(Path::new("."));
        if parent.join("drafter.fitq").is_file() {
            return Ok(parent.to_path_buf());
        }
        return Err(format!(
            "Qwen4 드래프터는 drafter.fitq가 있는 디렉토리여야 합니다: {}",
            path.display()
        ));
    }
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    Err(format!("Qwen4 드래프터 경로가 없습니다: {}", path.display()))
}

#[cfg(test)]
mod fitq2_tests {
    use super::*;
    use ds_core::{ChatMessage, Qwen4ChatOptions, ReasoningEffort, Tokenizer};

    #[test]
    fn fitq2_auto_budget() {
        for (mib, weight, expected) in [(16384, 11000, 262144), (24000, 7540, 1048576)] {
            assert_eq!(fitq2_ctx(mib, weight << 20, 1048576, false), expected);
        }
        assert_eq!(fitq2_ctx(11776, 7540 << 20, 4096, false), 4096);
    }

    // 전용 프로세스에서 실행. 실제 가중치/토크나이저 경로 및 GPU 잠금은 호출자가 지정한다.
    #[test]
    #[ignore = "Qwen4 실모델 및 CUDA GPU 필요"]
    fn qwen4_live() -> Result<(), String> {
        let path = PathBuf::from(std::env::var_os("Q4_MODEL").unwrap());
        let draft = std::env::var_os("Q4_DRAFT").map(PathBuf::from);
        let tokenizer = Tokenizer::from_file(std::env::var_os("Q4_TOKENIZER").unwrap()).map_err(|e| e.to_string())?;
        let mut rt = Qwen4GpuRuntime::open(&path, draft.as_deref(), 1048576)?;
        assert_eq!(
            rt.spec_decode(),
            draft.is_some() && qwen4_spec_decode_enabled_from(std::env::var("DS_SPEC_DECODE").ok().as_deref())
        );
        let st = &rt.weights.stats;
        assert!(st.unclaimed.is_empty(), "{:?}", st.unclaimed);
        eprintln!(
            "실측 pid={} 본체={:.2} MiB 부가={:.2} MiB 호스트={} 테이블={} ctx={} spec={} 상태={:.2} MiB",
            std::process::id(),
            st.resident_bytes as f64 / 1048576.,
            st.extra_bytes as f64 / 1048576.,
            st.host_table_bytes,
            st.host_tables,
            rt.ctx,
            rt.spec_decode(),
            rt.state_bytes() as f64 / 1048576.
        );
        let cfg = SamplerConfig {
            temperature: 0.,
            ..Default::default()
        };
        let mut sampler = CoreSampler::new(cfg);
        let opts = Qwen4ChatOptions {
            reasoning_effort: Some(ReasoningEffort::None),
            ..Default::default()
        };
        let length = env_usize("Q4_OUTPUT", 32);
        // 최초 CUDA 그래프 캡처·모듈 지연 로드 시간을 제외한다.
        let warm = tokenizer.encode("1 + 1 =").map_err(|e| e.to_string())?;
        rt.begin_request(&warm, &cfg, Default::default(), &mut sampler)?;
        for _ in 0..3 {
            rt.step_decode(&mut sampler)?;
        }
        rt.end_request();
        for (i, q) in [
            "대한민국의 수도는 어디인가요? 한 문장으로 답하세요.",
            "What is the capital of France? Answer in one sentence.",
            "Write a Python function that adds two numbers. Only output code.",
        ]
        .iter()
        .enumerate()
        {
            let prompt = ds_core::render_qwen4_chat(&[ChatMessage::user(*q)], &[], &opts).map_err(|e| e.to_string())?;
            let ids = tokenizer.encode(&prompt).map_err(|e| e.to_string())?;
            rt.begin_request(&ids, &cfg, Default::default(), &mut sampler)?;
            let mut out = Vec::new();
            let mut proposed = 0;
            let start = Instant::now();
            while out.len() < length {
                let win = rt.step_decode(&mut sampler)?;
                proposed += win.proposed_draft_tokens;
                assert!(!win.tokens.is_empty());
                out.extend(win.tokens);
                if let Some(eos) = out.iter().position(|&t| matches!(t, 248044 | 248046)) {
                    out.truncate(eos + 1);
                    break;
                }
            }
            rt.exec.synchronize()?;
            let secs = start.elapsed().as_secs_f64();
            assert_eq!(proposed > 0, rt.spec_decode());
            eprintln!(
                "생성 {i} n={} sec={secs:.6} tok/s={:.2} 제안={proposed}",
                out.len(),
                out.len() as f64 / secs
            );
            out.truncate(length);
            eprintln!("ID{i} {out:?}");
            let end = out
                .iter()
                .position(|&t| t == 248046 || t == 248044)
                .unwrap_or(out.len());
            let text = tokenizer.decode(&out[..end], true).map_err(|e| e.to_string())?;
            eprintln!("출력{i} {text:?}");
            assert!(!text.is_empty() && !text.contains('�'));
            rt.end_request();
        }
        let requested = env_usize("Q4_PREFILL", 0);
        let mut sizes = vec![2048, 16384];
        if requested > 16384 {
            sizes.push(requested);
        }
        for n in sizes {
            if requested < n {
                continue;
            }
            let ids = tokenizer
                .encode("The quick brown fox jumps over the lazy dog. ")
                .map_err(|e| e.to_string())?;
            let offset = if n > 16384 { 2 } else { usize::from(n > 2048) };
            let input: Vec<_> = ids.iter().copied().cycle().skip(offset).take(n).collect();
            let (secs, hit) = rt.begin_request(&input, &cfg, Default::default(), &mut sampler)?;
            assert_eq!(hit, 0);
            let start = Instant::now();
            let mut tok = rt.step_decode(&mut sampler)?.tokens;
            if n > 16384 {
                while tok.len() < 32 {
                    tok.extend(rt.step_decode(&mut sampler)?.tokens);
                }
                rt.exec.synchronize()?;
                eprintln!(
                    "장문 뒤 생성 n={} tok/s={:.2}",
                    tok.len(),
                    tok.len() as f64 / start.elapsed().as_secs_f64()
                );
            }
            eprintln!(
                "프리필 n={n} hit={hit} sec={secs:.5} tok/s={:.2} 다음={tok:?}",
                (n - hit) as f64 / secs
            );
            rt.end_request();
        }
        if env_flag("Q4_VISION") {
            let cp = rt.chunk.unwrap();
            let before = rt.drv.mem_get_info().unwrap().0;
            let rgb = [255u8, 0, 0].repeat(512 * 512);
            let (h, w, emb) = rt.vision.ok_or("비전 미활성")?.encode_image(
                rt.exec.stream(),
                cp.cublas().unwrap(),
                cp.vision_scratch_pool(),
                &rgb,
                512,
                512,
            )?;
            rt.exec.synchronize()?;
            let after = rt.drv.mem_get_info().unwrap().0;
            assert_eq!((h, w, emb.len()), (16, 16, 256 * 2048));
            assert!(emb.iter().all(|x| x.is_finite()) && emb.iter().any(|&x| x != 0.));
            eprintln!("비전 512x512 → {h}x{w}, 추가 VRAM={} B", before as i64 - after as i64);
            assert!(after >= before, "비전 실행 뒤 추가 VRAM 상주");
            let q = format!("{}What color is this image? Answer in one word.", ds_core::IMAGE_MARKER);
            let prompt = ds_core::render_qwen4_chat(&[ChatMessage::user(q)], &[], &opts).map_err(|e| e.to_string())?;
            let ids = tokenizer.encode(&prompt).map_err(|e| e.to_string())?;
            let image = ds_core::ChatImage {
                width: 512,
                height: 512,
                rgb: rgb.clone(),
                raw: vec![],
            };
            let (_, _, n) = rt.begin_request_with_images(&ids, &[image], &cfg, Default::default(), &mut sampler)?;
            assert_eq!(n, ids.len() + 255);
            let mut out = Vec::new();
            while out.len() < 8 {
                out.extend(rt.step_decode(&mut sampler)?.tokens);
                if out.contains(&248046) {
                    break;
                }
            }
            let end = out
                .iter()
                .position(|&t| matches!(t, 248044 | 248046))
                .unwrap_or(out.len());
            let text = tokenizer.decode(&out[..end], true).map_err(|e| e.to_string())?;
            eprintln!("빨강 이미지 응답 {text:?}");
            assert!(text.to_ascii_lowercase().contains("red"));
            rt.end_request();
        }
        Ok(())
    }
}
