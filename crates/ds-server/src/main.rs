//! HTTP/SSE 서버 + `rust-embed` 내장 UI.
//!
//! Phase 1-14: `ds-models::InferenceEngine` 실제 연동. OpenAI/Anthropic 호환 API,
//! `/metrics`, 실시간 텔레메트리 SSE, CLI 설정(`--config`, `--bind`, `--model-kind`,
//! `--lego-kv`)과 오프라인 한국어 UI를 단일 바이너리로 제공한다.

mod anthropic;
mod batch_scheduler;
mod responses;
mod watchdog;

use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ds_core::{
    ChannelDelta, ChatImage, ChatMessage, ChatTemplate, EngineConfig, Hy41StreamParser,
    Hy41ToolCall, MuseGlimmerOutputParser, OutputChannel, PackHeader, Qwen4StreamParser,
    Qwen4ToolCall, ReasoningEffort, Role, SamplerConfig, Tokenizer,
};
use ds_models::contract::RuntimeConfig;
use ds_models::models::qwen4::gpu_runtime::Qwen4RuntimeInfo;
use ds_models::models::ModelKind;
use ds_models::{CompletionStats, ExecutionBackend, InferenceEngine, LoadedPackInfo};
use rust_embed::RustEmbed;
use serde_json::{json, Value};
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};
use tokio_stream::wrappers::{IntervalStream, ReceiverStream};
use tokio_stream::StreamExt;

#[derive(RustEmbed)]
#[folder = "../../ui/"]
struct Assets;

const STAGE: &str = "phase-1-server-wire";

/// 호스트 물리 RAM 사용량(바이트).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HostRam {
    total_bytes: u64,
    used_bytes: u64,
}

/// Linux `/proc/meminfo` 텍스트에서 `(total_bytes, used_bytes)`를 파싱한다.
/// `MemAvailable`이 있으면 우선 사용하고, 없으면 `MemFree + Buffers + Cached`로 근사한다.
#[cfg(any(target_os = "linux", test))]
fn parse_proc_meminfo(contents: &str) -> Option<HostRam> {
    let mut total: Option<u64> = None;
    let mut avail: Option<u64> = None;
    let mut free: u64 = 0;
    let mut buffers: u64 = 0;
    let mut cached: u64 = 0;
    for line in contents.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let Some(num) = parts.next().and_then(|v| v.parse::<u64>().ok()) else {
            continue;
        };
        let scale = match parts.next() {
            Some("kB") | Some("KB") => 1024u64,
            Some("mB") | Some("MB") => 1024 * 1024,
            _ => 1,
        };
        let bytes = num.saturating_mul(scale);
        match key.trim() {
            "MemTotal" => total = Some(bytes),
            "MemAvailable" => avail = Some(bytes),
            "MemFree" => free = bytes,
            "Buffers" => buffers = bytes,
            "Cached" => cached = bytes,
            _ => {}
        }
    }
    let total_bytes = total.filter(|&t| t > 0)?;
    let avail_bytes = avail
        .unwrap_or_else(|| free.saturating_add(buffers).saturating_add(cached))
        .min(total_bytes);
    Some(HostRam {
        total_bytes,
        used_bytes: total_bytes.saturating_sub(avail_bytes),
    })
}

/// OS별 실제 호스트 물리 RAM 사용량을 조회한다(실패 시 0 반환).
fn query_host_ram() -> HostRam {
    #[cfg(target_os = "linux")]
    {
        if let (Some(total), Some(avail)) = (
            ds_core::fitq2_pack::meminfo_bytes("MemTotal"),
            ds_core::fitq2_pack::meminfo_bytes("MemAvailable"),
        ) {
            return HostRam {
                total_bytes: total,
                used_bytes: total.saturating_sub(avail.min(total)),
            };
        }
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(ram) = parse_proc_meminfo(&text) {
                return ram;
            }
        }
        HostRam::default()
    }
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        #[derive(Default)]
        struct VmStats64 {
            free_count: u32,
            active_count: u32,
            inactive_count: u32,
            wire_count: u32,
            zero_fill_count: u64,
            reactivations: u64,
            pageins: u64,
            pageouts: u64,
            faults: u64,
            cow_faults: u64,
            lookups: u64,
            hits: u64,
            purges: u64,
            purgeable_count: u32,
            speculative_count: u32,
            decompressions: u64,
            compressions: u64,
            swapins: u64,
            swapouts: u64,
            compressor_page_count: u32,
            throttled_count: u32,
            external_page_count: u32,
            internal_page_count: u32,
            total_uncompressed_pages_in_compressor: u64,
        }
        // macOS SDK <mach/host_info.h> HOST_VM_INFO64_REV1_COUNT == 38 (152 bytes).
        const _: () = assert!(std::mem::size_of::<VmStats64>() == 38 * std::mem::size_of::<i32>());
        extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *mut std::ffi::c_void,
                newlen: usize,
            ) -> i32;
            fn mach_host_self() -> u32;
            fn host_statistics64(
                host_priv: u32,
                flavor: i32,
                host_info64_out: *mut i32,
                host_info64_out_cnt: *mut u32,
            ) -> i32;
            fn sysconf(name: i32) -> isize;
        }
        const HOST_VM_INFO64: i32 = 4;
        const _SC_PAGESIZE: i32 = 29;
        let mut total: u64 = 0;
        let mut size = std::mem::size_of::<u64>();
        let ok = unsafe {
            sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&mut total as *mut u64).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            ) == 0
        };
        if !ok || total == 0 {
            return HostRam::default();
        }
        let page_size = unsafe { sysconf(_SC_PAGESIZE) }.max(4096) as u64;
        let mut vm = VmStats64::default();
        let mut count = (std::mem::size_of::<VmStats64>() / std::mem::size_of::<i32>()) as u32;
        let kr = unsafe {
            host_statistics64(
                mach_host_self(),
                HOST_VM_INFO64,
                (&mut vm as *mut VmStats64).cast(),
                &mut count,
            )
        };
        let used = if kr == 0 {
            let used_pages = (vm.active_count as u64)
                .saturating_add(vm.wire_count as u64)
                .saturating_add(vm.compressor_page_count as u64);
            used_pages.saturating_mul(page_size).min(total)
        } else {
            0
        };
        HostRam {
            total_bytes: total,
            used_bytes: used,
        }
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 {
            HostRam {
                total_bytes: st.ull_total_phys,
                used_bytes: st.ull_total_phys.saturating_sub(st.ull_avail_phys),
            }
        } else {
            HostRam::default()
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        HostRam::default()
    }
}
const DEFAULT_MAX_QUEUE_DEPTH: usize = 4;
const DEFAULT_MAX_PROMPT_TOKENS: usize = 32_768;
const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 180;
/// Hy41 롱컨텍스트 프리필 하한 처리량(tok/s): S35B PM981 128K 정식 벤치 2K 구간 최저 432.6 t/s 내림.
/// 기본 타임아웃 = 디코드 몫 180 s + cap/400 s(128K → 508 s).
const HY41_PREFILL_FLOOR_TPS: usize = 400;
const DEFAULT_MAX_BODY_MIB: usize = 32;

/// P0 안전장치 설정(환경변수 오버레이, 모두 요청당/전역 상한).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GuardConfig {
    max_queue_depth: usize,
    max_prompt_tokens: usize,
    request_timeout: Duration,
}

impl Default for GuardConfig {
    fn default() -> Self {
        Self {
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            max_prompt_tokens: DEFAULT_MAX_PROMPT_TOKENS,
            request_timeout: Duration::from_secs(DEFAULT_REQUEST_TIMEOUT_SECS),
        }
    }
}

fn env_positive_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(v) if v > 0 => v,
            _ => {
                eprintln!("{name}={raw:?} 무시 — 기본값 {default} 사용");
                default
            }
        },
        Err(_) => default,
    }
}

impl GuardConfig {
    fn from_env_with_cap(cap: Option<usize>, configured: Option<usize>, scale_timeout: bool) -> Self {
        Self::from_env(configured).clamp_to_cap(
            cap,
            configured.is_some() || std::env::var("DS_MAX_PROMPT_TOKENS").is_ok(),
            !scale_timeout || std::env::var("DS_REQUEST_TIMEOUT_SECS").is_ok(),
        )
    }

    /// `cap` 전파 규칙(순수 함수): 프롬프트 상한 = 명시값과 cap 중 작은 값(미지정이면 cap),
    /// 타임아웃 = 명시값 또는 180 s + ⌈cap/400⌉ s.
    fn clamp_to_cap(mut self, cap: Option<usize>, explicit_prompt: bool, explicit_timeout: bool) -> Self {
        if let Some(cap) = cap.filter(|&c| c > 0) {
            self.max_prompt_tokens = if explicit_prompt { self.max_prompt_tokens.min(cap) } else { cap };
            if !explicit_timeout {
                self.request_timeout = Duration::from_secs(
                    DEFAULT_REQUEST_TIMEOUT_SECS + cap.div_ceil(HY41_PREFILL_FLOOR_TPS) as u64,
                );
            }
        }
        self
    }

    fn from_env(configured: Option<usize>) -> Self {
        let max_queue_depth = env_positive_usize("DS_MAX_QUEUE_DEPTH", DEFAULT_MAX_QUEUE_DEPTH);
        let max_prompt_tokens =
            env_positive_usize("DS_MAX_PROMPT_TOKENS", configured.unwrap_or(DEFAULT_MAX_PROMPT_TOKENS));
        let timeout_secs = env_positive_usize(
            "DS_REQUEST_TIMEOUT_SECS",
            DEFAULT_REQUEST_TIMEOUT_SECS as usize,
        );
        Self {
            max_queue_depth,
            max_prompt_tokens,
            request_timeout: Duration::from_secs(timeout_secs as u64),
        }
    }
}

/// 모델 팩 없이도 서버가 기동하도록 제공하는 내장 최소 BPE 토크나이저.
/// 알 수 없는 문자는 `unk_token`("x"=id 0)로 매핑된다.
const BUILTIN_TOKENIZER_JSON: &str = r#"{
    "model": {
        "type": "BPE",
        "unk_token": "x",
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

#[derive(Default)]
struct Counters {
    requests_total: AtomicU64,
    tokens_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    cached_tokens_total: AtomicU64,
    cuda_graph_hits: AtomicU64,
    cuda_graph_captures: AtomicU64,
    prefill_tps_milli: AtomicU64,
    decode_tps_milli: AtomicU64,
    last_prefill_toks: AtomicU64,
    last_decode_toks: AtomicU64,
    last_cached_toks: AtomicU64,
}

impl Counters {
    fn record_stats(&self, stats: &CompletionStats) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.tokens_total
            .fetch_add(stats.decode_toks as u64, Ordering::Relaxed);
        self.prompt_tokens_total.fetch_add(
            (stats.prefill_toks + stats.cached_toks) as u64,
            Ordering::Relaxed,
        );
        self.cached_tokens_total
            .fetch_add(stats.cached_toks as u64, Ordering::Relaxed);
        self.cuda_graph_hits
            .fetch_add(stats.cuda_graph_hits, Ordering::Relaxed);
        self.cuda_graph_captures
            .fetch_add(stats.cuda_graph_captures, Ordering::Relaxed);
        self.prefill_tps_milli.store(
            (stats.prefill_tps * 1000.0).round().max(0.0) as u64,
            Ordering::Relaxed,
        );
        self.decode_tps_milli.store(
            (stats.decode_tps * 1000.0).round().max(0.0) as u64,
            Ordering::Relaxed,
        );
        self.last_prefill_toks
            .store(stats.prefill_toks as u64, Ordering::Relaxed);
        self.last_decode_toks
            .store(stats.decode_toks as u64, Ordering::Relaxed);
        self.last_cached_toks
            .store(stats.cached_toks as u64, Ordering::Relaxed);
    }
}

struct ServerInner {
    engine: Arc<Mutex<InferenceEngine>>,
    /// C4: `DS_MAX_RUNNING ≥ 2` + Qwen4/Muse GPU일 때만 존재하는 단일 GPU 스케줄러 창구(없으면 기존 단독 경로).
    scheduler: Option<batch_scheduler::SchedHandle<batch_scheduler::Qwen4Req, CompletionStats>>,
    /// 동시 실행 슬롯 수(1 = 기존 단독 경로).
    max_running: usize,
    muse_layout: Option<ds_cuda::muse_slots::MuseSlotLayout>,
    tokenizer: Tokenizer,
    counters: Counters,
    model_kind: ModelKind,
    model_id: String,
    cfg: EngineConfig,
    lego_on: bool,
    backend: &'static str,
    pack_info: Option<LoadedPackInfo>,
    /// FITQ 포맷 버전(`1` = 기존 `.fitq`, `2` = FITQ 2.0 `fitq_manifest.json`).
    fitq_version: u32,
    weights_loaded: bool,
    vram_weights_bytes: u64,
    /// cuBLAS(`libcublas`) 프리필 가속 라이브러리 로드 여부.
    cublas_available: bool,
    draft_svd_loaded: bool,
    /// 투기적 디코드(DFlash2 드래프터) 실제 활성 여부(Muse·Qwen4 공통).
    spec_decode_active: bool,
    /// GPU Prefix 캐시 활성 여부(Muse·Qwen4 공통).
    prefix_cache_active: bool,
    /// KV 캐시 정밀도 라벨(`"fp16"`/`"int8"`).
    kv_dtype: &'static str,
    /// GPU 초기화/가중치 적재 실패 원문.
    gpu_error: Option<String>,
    /// 실모델(.fitq) 경로가 지정됐는데 GPU 적재에 실패한 상태(가짜 정상 서버 방지).
    degraded: bool,
    /// 비전 로드 시 이미지 리사이즈 최대 출력 토큰(미로드면 `None` → 이미지 요청 400).
    vision_max_tokens: Option<usize>,
    /// Qwen4 GPU 런타임 정적 정보(미적재면 `None`).
    qwen4_info: Option<Qwen4RuntimeInfo>,
    /// 적재한 모델의 요청별 컨텍스트 상한(미적재면 `None`).
    serving_ctx: Option<usize>,
    /// Muse 재산정 후의 Near 셀 수. 다중 슬롯에서는 슬롯별 상한을 우선한다.
    muse_near: Option<usize>,
    /// Muse·Qwen4 2장 Pipeline Parallel 상태(`DS_PP_DEVICES` 미지정이면 `None`).
    pp: Option<ds_models::engine::PpHealthInfo>,
    /// 워밍업 스모크 테스트 통과 전에는 false.
    ready: AtomicBool,
}

#[derive(Clone)]
struct AppState {
    inner: Arc<ServerInner>,
    /// 단일 GPU 아레나·KV 보호를 위한 전역 추론 직렬화 세마포어(용량 1).
    infer_sem: Arc<Semaphore>,
    /// 현재 추론 슬롯을 기다리는 요청 수(대기열 상한 판정용).
    waiting: Arc<AtomicUsize>,
    guards: GuardConfig,
}

/// 대기열 카운터를 취소/에러 경로에서도 안전하게 감소시키는 가드.
struct WaitingGuard {
    waiting: Arc<AtomicUsize>,
}

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        self.waiting.fetch_sub(1, Ordering::SeqCst);
    }
}

impl AppState {
    /// 테스트 전용 생성자(내장 테스트 토크나이저 사용).
    #[cfg(test)]
    fn new(
        engine: InferenceEngine,
        model_kind: ModelKind,
        cfg: EngineConfig,
        lego_on: bool,
    ) -> Self {
        let tokenizer = Tokenizer::from_json_str(BUILTIN_TOKENIZER_JSON)
            .expect("내장 테스트 토크나이저 초기화");
        Self::with_tokenizer(
            engine,
            tokenizer,
            model_kind,
            cfg,
            lego_on,
            GuardConfig::default(),
        )
    }

    fn with_tokenizer(
        engine: InferenceEngine,
        tokenizer: Tokenizer,
        model_kind: ModelKind,
        cfg: EngineConfig,
        lego_on: bool,
        guards: GuardConfig,
    ) -> Self {
        let backend = backend_label(engine.backend());
        let pack_info = engine.pack_info().cloned();
        let fitq_version = if pack_info
            .as_ref()
            .is_some_and(|p| p.format == "fitq2" && p.format_version == 2)
        {
            2
        } else {
            cfg.model_path
                .as_deref()
                .map(|p| ds_models::models::detect_fitq_version(Path::new(p)))
                .unwrap_or(1)
        };
        let weights_loaded = engine.weights_loaded();
        let vram_weights_bytes = engine.vram_weights_bytes();
        let cublas_available = engine.cublas_available();
        let draft_svd_loaded = engine.draft_svd_loaded();
        let spec_decode_active = engine.spec_decode_active();
        let muse_layout = engine.muse_slot_layout();
        let prefix_cache_active = if muse_layout.is_some() { engine.shared_prefix_enabled() } else { engine.prefix_cache_active() };
        let kv_dtype = engine.kv_dtype_label();
        let gpu_error = engine.gpu_init_error().map(str::to_string);
        let degraded = (is_fitq_model_path(cfg.model_path.as_deref())
            || model_kind == ModelKind::Qwen4 && cfg.model_path.is_some()
            || model_kind == ModelKind::Hy41 && cfg.model_path.is_some())
            && !weights_loaded
            && gpu_error.is_some();
        let vision_max_tokens = engine.vision_max_tokens();
        let qwen4_info = engine.qwen4_runtime_info();
        let serving_ctx = engine.serving_context_cap();
        let muse_near = engine.muse_near_cells().map(|n| n as usize);
        let pp = engine.pp_info();
        let engine = Arc::new(Mutex::new(engine));
        let want_running = qwen4_info.as_ref().map_or(1, |i| i.max_running);
        let scheduler = if let Some(layout) = muse_layout {
            let cfg = batch_scheduler::SchedConfig::from_env_muse(layout.n_slots);
            Some(batch_scheduler::spawn_muse(engine.clone(), cfg, guards.request_timeout)
                .expect("Muse 다중 슬롯 스케줄러 시작 실패"))
        } else if want_running > 1 && model_kind == ModelKind::Qwen4 && weights_loaded {
            match batch_scheduler::spawn_qwen4(
                engine.clone(),
                batch_scheduler::SchedConfig::from_env(want_running),
                guards.request_timeout,
            ) {
                Ok(h) => Some(h),
                Err(e) => {
                    eprintln!("[c4] 스케줄러 시작 실패 — 단독 경로로 동작: {e}");
                    None
                }
            }
        } else {
            None
        };
        let max_running = scheduler.as_ref().map_or(1, |h| h.max_slots());
        Self {
            inner: Arc::new(ServerInner {
                engine,
                scheduler,
                max_running,
                muse_layout,
                tokenizer,
                counters: Counters::default(),
                model_kind,
                model_id: model_id_for(model_kind).to_string(),
                cfg,
                lego_on,
                backend,
                pack_info,
                fitq_version,
                weights_loaded,
                vram_weights_bytes,
                cublas_available,
                draft_svd_loaded,
                spec_decode_active,
                prefix_cache_active,
                kv_dtype,
                gpu_error,
                degraded,
                vision_max_tokens,
                qwen4_info,
                serving_ctx,
                muse_near,
                pp,
                ready: AtomicBool::new(false),
            }),
            infer_sem: Arc::new(Semaphore::new(max_running)),
            waiting: Arc::new(AtomicUsize::new(0)),
            guards,
        }
    }

    fn is_ready(&self) -> bool {
        !self.inner.degraded && self.inner.ready.load(Ordering::Acquire)
    }

    fn mark_ready(&self) {
        self.inner.ready.store(true, Ordering::Release);
    }

    fn model_id(&self) -> &str {
        &self.inner.model_id
    }

    /// 헬스·모델 목록과 프롬프트 가드가 같은 런타임 상한을 사용한다.
    fn context_len(&self) -> usize {
        self.inner.muse_layout.map(|l| l.slot_ctx)
            .or(self.inner.serving_ctx)
            .unwrap_or(self.inner.cfg.max_context)
    }

    fn backend_name(&self) -> &'static str {
        self.inner.backend
    }

    fn pack_summary(&self) -> (Option<&'static str>, u32, usize, u64) {
        match &self.inner.pack_info {
            Some(info) => (
                Some(info.format),
                info.format_version,
                info.tensor_count,
                info.total_bytes,
            ),
            None => (None, 0, 0, 0),
        }
    }

    fn telemetry(&self) -> Value {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let c = &self.inner.counters;
        let prefill_tps = c.prefill_tps_milli.load(Ordering::Relaxed) as f64 / 1000.0;
        let decode_tps = c.decode_tps_milli.load(Ordering::Relaxed) as f64 / 1000.0;
        let (pack_format, pack_format_version, pack_tensors, pack_total_bytes) =
            self.pack_summary();
        let vram_weights_bytes = self.inner.vram_weights_bytes;
        let gpu = ds_cuda::query_gpu_telemetry();
        let ram = query_host_ram();
        json!({
            "ready": self.is_ready(),
            "stage": STAGE,
            "model": self.inner.model_id,
            "model_kind": self.inner.model_kind.arch_id(),
            "backend": self.inner.backend,
            "model_path": self.inner.cfg.model_path,
            "pack_format": pack_format,
            "pack_format_version": pack_format_version,
            "pack_tensors": pack_tensors,
            "pack_total_bytes": pack_total_bytes,
            "weights_loaded": self.inner.weights_loaded,
            "vram_weights_bytes": vram_weights_bytes,
            "lego_kv": if self.inner.lego_on { "on" } else { "off" },
            "timestamp_ms": now_ms,
            "gpu_name": gpu.as_ref().map(|g| g.name.clone()),
            "gpu_error": self.inner.gpu_error,
            "vram_total_bytes": gpu.as_ref().map(|g| g.total_bytes),
            "vram_used_bytes": gpu.as_ref().map(|g| g.used_bytes),
            "vram_free_bytes": gpu.as_ref().map(|g| g.free_bytes),
            "ram_total_bytes": ram.total_bytes,
            "ram_used_bytes": ram.used_bytes,
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "requests_total": c.requests_total.load(Ordering::Relaxed),
            "tokens_total": c.tokens_total.load(Ordering::Relaxed),
            "prompt_tokens_total": c.prompt_tokens_total.load(Ordering::Relaxed),
            "cached_tokens_total": c.cached_tokens_total.load(Ordering::Relaxed),
            "cuda_graph_hits": c.cuda_graph_hits.load(Ordering::Relaxed),
            "cuda_graph_captures": c.cuda_graph_captures.load(Ordering::Relaxed),
            "last_prefill_toks": c.last_prefill_toks.load(Ordering::Relaxed),
            "last_decode_toks": c.last_decode_toks.load(Ordering::Relaxed),
            "last_cached_toks": c.last_cached_toks.load(Ordering::Relaxed),
        })
    }

    /// 요청 프롬프트의 토큰 수를 엔진과 동일한 템플릿/토크나이저 규칙으로 계산해 상한을 검사한다.
    fn prompt_tokens_vec(
        &self,
        messages: &[ChatMessage],
        reasoning: ReasoningEffort,
    ) -> Result<Vec<u32>, String> {
        let prompt = format_chat_prompt(self.inner.model_kind, &self.inner.tokenizer, messages, reasoning)?;
        self.inner
            .tokenizer
            .encode(&prompt)
            .map_err(|e| format!("프롬프트 토큰화 실패: {e}"))
    }

    #[cfg(test)]
    fn prompt_token_count(
        &self,
        messages: &[ChatMessage],
        reasoning: ReasoningEffort,
    ) -> Result<usize, String> {
        Ok(self.prompt_tokens_vec(messages, reasoning)?.len())
    }

    fn check_prompt_limit(
        &self,
        messages: &[ChatMessage],
        reasoning: ReasoningEffort,
    ) -> Result<usize, Response> {
        let tokens = self
            .prompt_tokens_vec(messages, reasoning)
            .map_err(|e| json_error(StatusCode::BAD_REQUEST, &e))?;
        let sel_cfg = ds_models::selective_prefill::SelectivePrefillConfig::from_env();
        let count = if sel_cfg.enabled {
            let sel = ds_models::selective_prefill::select_prompt_tokens(&tokens, sel_cfg);
            sel.selected_tokens
        } else {
            tokens.len()
        };
        if count > self.guards.max_prompt_tokens {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                &format!(
                    "프롬프트 토큰 {count}개가 최대 허용치 {}개를 초과합니다",
                    self.guards.max_prompt_tokens
                ),
            ));
        }
        Ok(count)
    }

    /// 전역 추론 직렬화 슬롯을 획득한다. 대기열 상한 초과는 즉시 429로 거부한다.
    async fn acquire_inference(
        &self,
        deadline: tokio::time::Instant,
    ) -> Result<OwnedSemaphorePermit, Response> {
        if let Ok(permit) = self.infer_sem.clone().try_acquire_owned() {
            return Ok(permit);
        }
        let prev = self.waiting.fetch_add(1, Ordering::SeqCst);
        let _wait_guard = WaitingGuard {
            waiting: self.waiting.clone(),
        };
        if prev >= self.guards.max_queue_depth {
            return Err(json_error(
                StatusCode::TOO_MANY_REQUESTS,
                &format!(
                    "추론 대기열이 가득 찼습니다(최대 {}건)",
                    self.guards.max_queue_depth
                ),
            ));
        }
        match tokio::time::timeout_at(deadline, self.infer_sem.clone().acquire_owned()).await {
            Ok(Ok(permit)) => Ok(permit),
            Ok(Err(_)) => Err(json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "추론 세마포어가 닫혔습니다",
            )),
            Err(_) => Err(json_error(
                StatusCode::GATEWAY_TIMEOUT,
                "추론 대기 시간이 타임아웃을 초과했습니다",
            )),
        }
    }

    /// 안전장치(직렬화·대기열 상한·Wall-clock 타임아웃)를 적용해 추론을 실행한다.
    ///
    /// 추론은 `spawn_blocking` 태스크가 세마포어 permit을 소유한 채 실행하므로,
    /// 핸들러가 타임아웃/클라이언트 단절로 취소되어도 다음 요청은 실제 추론이
    /// 끝나 permit이 반환된 뒤에만 슬롯을 획득한다.
    async fn run_completion_guarded(
        &self,
        messages: Vec<ChatMessage>,
        max_tokens: Option<usize>,
        sampler: SamplerConfig,
        reasoning: ReasoningEffort,
        stops: Vec<String>,
        penalties: (f32, f32),
    ) -> Result<CompletionStats, Response> {
        let deadline = tokio::time::Instant::now() + self.guards.request_timeout;
        let permit = self.acquire_inference(deadline).await?;
        let inner = self.inner.clone();
        let cancel = Arc::<AtomicBool>::default();
        let _disconnect = CancelOnDrop(cancel.clone());
        let mut join = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            if stops.is_empty() { return inner.run_completion_streaming_sync(&messages, max_tokens, sampler, reasoning, penalties, cancel, |_| true); }
            let template = chat_template_for(inner.model_kind, &inner.tokenizer);
            let tools = messages.first().map(|m| m.tools.as_slice()).unwrap_or(&[]);
            let mut parser = OutputParser::new(template, inner.model_kind, reasoning, tools);
            let mut filter = ContentStopFilter::new(stops);
            inner.run_completion_streaming_sync(&messages, max_tokens, sampler, reasoning, penalties, cancel, |piece| {
                if let Some(p) = parser.as_mut() {
                    for delta in p.feed(piece) { if delta.channel == OutputChannel::Content { filter.push(&delta.text); } }
                } else { filter.push(piece); }
                !filter.hit
            })
        });
        match tokio::time::timeout_at(deadline, &mut join).await {
            Ok(Ok(Ok(stats))) => Ok(stats),
            Ok(Ok(Err((status, message)))) => Err(json_error(status, &message)),
            Ok(Err(e)) => Err(json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("추론 태스크 실패: {e}"),
            )),
            Err(_) => Err(json_error(
                StatusCode::GATEWAY_TIMEOUT,
                "요청 처리 시간이 타임아웃을 초과했습니다",
            )),
        }
    }
}

/// 실시간 스트리밍 추론 작업을 `spawn_blocking`으로 띄우고 이벤트 수신자를 반환한다.
///
/// 워커는 확정 텍스트 조각마다 `blocking_send`로 즉시 이벤트를 채널(용량 64)에
/// 밀어 넣는다. HTTP 수신자가 중도에 드롭되면 `blocking_send`가 실패하고,
/// 엔진 콜백이 `false`를 반환해 디코드 루프를 즉시 중단한 뒤 세마포어 permit을
/// 반환한다.
struct ContentStopFilter { stops: Vec<String>, pending: String, hit: bool, matched: Option<String> }
impl ContentStopFilter {
    fn new(stops: Vec<String>) -> Self { Self { stops, pending: String::new(), hit: false, matched: None } }
    fn push(&mut self, text: &str) -> String {
        if self.hit { return String::new(); }
        self.pending.push_str(text);
        if let Some((pos, stop)) = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s).map(|p| (p, s)))
            .min_by_key(|(p, _)| *p)
        {
            let out = self.pending[..pos].to_string();
            self.matched = Some(stop.clone());
            self.pending.clear();
            self.hit = true;
            return out;
        }
        let mut hold = 0;
        for stop in &self.stops { for (i, _) in self.pending.char_indices() {
            let suffix = &self.pending[i..]; if stop.starts_with(suffix) { hold = hold.max(suffix.len()); }
        }}
        let end = self.pending.len() - hold; self.pending.drain(..end).collect()
    }
    fn finish(&mut self) -> String { std::mem::take(&mut self.pending) }
}
fn parse_stop(req: &Value) -> Result<Vec<String>, Response> {
    let values = match req.get("stop") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items.iter().filter(|v| !v.is_null()).map(|v| v.as_str().map(str::to_owned).ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "stop은 문자열 배열이어야 합니다"))).collect::<Result<Vec<_>, _>>()?,
        _ => return Err(json_error(StatusCode::BAD_REQUEST, "stop은 문자열 또는 문자열 배열이어야 합니다")),
    };
    Ok(values.into_iter().filter(|s| !s.is_empty()).collect())
}

// 첫 텍스트가 나오기 전에도 HTTP 핸들러/SSE 스트림 드롭을 스케줄러·엔진(프리필 청크 경계)에 전달한다.
struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) { self.0.store(true, Ordering::Relaxed); }
}

/// 추론 워커 종료 시 스트리밍 타임아웃 워치독 태스크를 함께 정리한다.
struct AbortOnDrop(tokio::task::AbortHandle);
impl Drop for AbortOnDrop {
    fn drop(&mut self) { self.0.abort(); }
}

async fn spawn_streaming_response<FDelta, FDone>(
    state: &AppState,
    messages: Vec<ChatMessage>,
    max_tokens: Option<usize>,
    sampler: SamplerConfig,
    reasoning: ReasoningEffort,
    initial_events: Vec<Event>,
    stops: Vec<String>,
    stop_hit: Arc<AtomicBool>,
    penalties: (f32, f32),
    delta_event: FDelta,
    done_events: FDone,
) -> Result<(mpsc::Receiver<Event>, CancelOnDrop), Response>
where
    FDelta: FnMut(OutputChannel, &str) -> Vec<Event> + Send + 'static,
    FDone: FnOnce(Result<CompletionStats, (StatusCode, String)>) -> Vec<Event> + Send + 'static,
{
    spawn_streaming_response_with_stop(
        state,
        messages,
        max_tokens,
        sampler,
        reasoning,
        initial_events,
        stops,
        stop_hit,
        None,
        penalties,
        delta_event,
        done_events,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn spawn_streaming_response_with_stop<FDelta, FDone>(
    state: &AppState,
    messages: Vec<ChatMessage>,
    max_tokens: Option<usize>,
    sampler: SamplerConfig,
    reasoning: ReasoningEffort,
    initial_events: Vec<Event>,
    stops: Vec<String>,
    stop_hit: Arc<AtomicBool>,
    stop_matched: Option<Arc<Mutex<Option<String>>>>,
    penalties: (f32, f32),
    mut delta_event: FDelta,
    done_events: FDone,
) -> Result<(mpsc::Receiver<Event>, CancelOnDrop), Response>
where
    FDelta: FnMut(OutputChannel, &str) -> Vec<Event> + Send + 'static,
    FDone: FnOnce(Result<CompletionStats, (StatusCode, String)>) -> Vec<Event> + Send + 'static,
{
    let timeout = state.guards.request_timeout;
    let started_at = std::time::Instant::now();
    let deadline = tokio::time::Instant::now() + timeout;
    let worker_deadline = started_at + timeout;
    let permit = state.acquire_inference(deadline).await?;
    let (tx, rx) = mpsc::channel::<Event>(64);
    let cancel = Arc::<AtomicBool>::default();
    let disconnect = CancelOnDrop(cancel.clone());
    // 스트리밍은 핸들러가 즉시 반환하므로, 프리필 도중 타임아웃도 같은 취소 플래그로 전파한다.
    let timeout_watchdog = tokio::spawn({
        let cancel = cancel.clone();
        async move {
            tokio::time::sleep_until(deadline).await;
            cancel.store(true, Ordering::Relaxed);
        }
    });
    let inner = state.inner.clone();
    let _ = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _watchdog = AbortOnDrop(timeout_watchdog.abort_handle());
        for event in initial_events {
            if tx.blocking_send(event).is_err() {
                return;
            }
        }
        let template = chat_template_for(inner.model_kind, &inner.tokenizer);
        let tools = messages.first().map(|m| m.tools.as_slice()).unwrap_or(&[]);
        let mut parser = OutputParser::new(template, inner.model_kind, reasoning, tools);
        let mut timed_out = false;
        let mut stop_filter = ContentStopFilter::new(stops);
        let result = inner.run_completion_streaming_sync(
            &messages,
            max_tokens,
            sampler,
            reasoning,
            penalties,
            cancel.clone(),
            |piece| {
                if std::time::Instant::now() >= worker_deadline {
                    timed_out = true;
                    return false;
                }
                if piece.is_empty() {
                    return true;
                }
                let deltas = match parser.as_mut() {
                    Some(parser) => parser.feed(piece),
                    None => vec![ds_core::ChannelDelta {
                        channel: OutputChannel::Content,
                        text: piece.to_string(),
                    }],
                };
                for delta in deltas {
                    let text = if delta.channel == OutputChannel::Content { stop_filter.push(&delta.text) } else { delta.text };
                    if text.is_empty() { continue; }
                    for event in delta_event(delta.channel, &text) {
                        if tx.blocking_send(event).is_err() {
                            return false;
                        }
                    }
                }
                if stop_filter.hit {
                    stop_hit.store(true, Ordering::Relaxed);
                    if let Some(ref slot) = stop_matched {
                        if let Ok(mut g) = slot.lock() {
                            *g = stop_filter.matched.clone();
                        }
                    }
                    return false;
                }
                true
            },
        );
        // 워치독/스케줄러가 기한에 취소했으면(프리필 중 포함) 콜백을 거치지 않았어도 타임아웃으로 확정한다.
        timed_out |= std::time::Instant::now() >= worker_deadline;
        if !timed_out && result.is_ok() && !stop_filter.hit {
            if let Some(parser) = parser.as_mut() {
                for delta in parser.finish() {
                    let text = if delta.channel == OutputChannel::Content { stop_filter.push(&delta.text) } else { delta.text };
                    if text.is_empty() { continue; }
                    for event in delta_event(delta.channel, &text) {
                        if tx.blocking_send(event).is_err() {
                            break;
                        }
                    }
                }
            }
        }
        if stop_filter.hit {
            stop_hit.store(true, Ordering::Relaxed);
            if let Some(ref slot) = stop_matched {
                if let Ok(mut g) = slot.lock() {
                    *g = stop_filter.matched.clone();
                }
            }
        }
        else {
            let tail = stop_filter.finish();
            if !tail.is_empty() { for event in delta_event(OutputChannel::Content, &tail) { if tx.blocking_send(event).is_err() { break; } } }
        }
        let final_result = if timed_out {
            Err((
                StatusCode::GATEWAY_TIMEOUT,
                "요청 처리 시간이 타임아웃을 초과했습니다".to_string(),
            ))
        } else {
            result
        };
        for event in done_events(final_result) {
            if tx.blocking_send(event).is_err() {
                break;
            }
        }
    });
    Ok((rx, disconnect))
}

/// `mpsc::Receiver<Event>`를 axum SSE 응답으로 감싼다(청크 도착 즉시 flush).
fn sse_response((rx, disconnect): (mpsc::Receiver<Event>, CancelOnDrop)) -> Response {
    Sse::new(ReceiverStream::new(rx).map(move |event| {
        let _keep_alive = &disconnect;
        Ok::<Event, Infallible>(event)
    }))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

impl ServerInner {
    /// 엔진 뮤텍스를 잡고 비스트리밍 동기 추론 1건을 실행한다(블로킹 태스크 전용).
    fn run_completion_sync(
        &self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        sampler: SamplerConfig,
        reasoning: ReasoningEffort,
        penalties: (f32, f32),
    ) -> Result<CompletionStats, (StatusCode, String)> {
        self.run_completion_streaming_sync(messages, max_tokens, sampler, reasoning, penalties, Arc::default(), |_| true)
    }

    /// 엔진 뮤텍스를 잡고 동기 추론 1건을 실행하며 확정 조각마다 콜백을 호출한다.
    fn run_completion_streaming_sync<F>(
        &self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        sampler: SamplerConfig,
        reasoning: ReasoningEffort,
        penalties: (f32, f32),
        cancel: Arc<AtomicBool>,
        mut on_text: F,
    ) -> Result<CompletionStats, (StatusCode, String)>
    where
        F: FnMut(&str) -> bool,
    {
        // 모든 엔드포인트(chat/messages/responses)·두 실행 경로(단독/다중 슬롯) 공통 검증: 잘못된 스키마는 400.
        let rf = messages
            .first()
            .and_then(|m| m.response_format.as_ref())
            .map(|v| ds_core::parse_response_format(Some(v)))
            .transpose()
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?
            .flatten();
        if let Some(sched) = &self.scheduler {
            // C4 다중 슬롯: 스케줄러 스레드에 제출하고 확정 조각을 그대로 콜백에 흘린다(false면 슬롯 즉시 회수).
            let req = batch_scheduler::Qwen4Req {
                messages: messages.to_vec(),
                sampler,
                max_tokens,
                reasoning,
                penalties,
            };
            // 이미지·JSON 제약 요청은 단독(B=1) 입장: 배치 AR/Spec·통합 1-Pass에는 호스트 로짓 마스킹 경로가 없다.
            let exclusive = messages.iter().any(|m| !m.images.is_empty())
                || rf.as_ref().is_some_and(ds_core::ResponseFormat::is_constrained);
            let stats = sched
                .run(req, exclusive, cancel, |piece| on_text(piece))
                .map_err(|e| {
                    let msg = format!("추론 실패: {e}");
                    watchdog::observe_error_text(&msg);
                    (StatusCode::INTERNAL_SERVER_ERROR, msg)
                })?;
            self.counters.record_stats(&stats);
            return Ok(stats);
        }
        let mut engine = self.engine.lock().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "추론 엔진 잠금 실패".to_string(),
            )
        })?;
        let previous_max = engine.max_new_tokens();
        if let Some(limit) = max_tokens {
            engine.set_max_new_tokens(limit);
        }
        let previous_reasoning = engine.reasoning_effort();
        engine.set_reasoning_effort(reasoning);
        engine.set_qwen4_penalties(penalties.0, penalties.1);
        engine.set_response_format(rf);
        // 단일 취소 계약: 핸들러/SSE 드롭(`CancelOnDrop`)·타임아웃 워치독이 세우는 같은 플래그를
        // 엔진이 프리필 청크·디코드 라운드 경계에서 검사한다(다중 슬롯은 스케줄러 tick이 같은 플래그를 검사).
        engine.set_cancel_flag(Some(cancel));
        let allow_approx = self.lego_on && self.cfg.lego_kv_approx;
        let result = engine.run_completion_streaming(
            messages,
            sampler,
            allow_approx,
            |piece| {
                if piece.is_empty() {
                    true
                } else {
                    on_text(piece)
                }
            },
        );
        engine.set_response_format(None);
        engine.set_cancel_flag(None);
        if max_tokens.is_some() {
            engine.set_max_new_tokens(previous_max);
        }
        engine.set_reasoning_effort(previous_reasoning);
        let stats = result.map_err(|e| match e {
            // 취소는 엔진 오류가 아니다(클라이언트 단절·타임아웃): 감시 오류 카운트에 넣지 않는다.
            ds_core::EngineError::Cancelled => (StatusCode::REQUEST_TIMEOUT, "요청이 취소되었습니다".to_string()),
            e => {
                let msg = format!("추론 실패: {e}");
                watchdog::observe_error_text(&msg);
                (StatusCode::INTERNAL_SERVER_ERROR, msg)
            }
        })?;
        self.counters.record_stats(&stats);
        Ok(stats)
    }
}

fn chat_template_for(kind: ModelKind, tokenizer: &Tokenizer) -> ds_core::ChatTemplate {
    match kind {
        ModelKind::Muse if tokenizer.token_id("<|message|>").is_some() => {
            ds_core::ChatTemplate::MuseGlimmer
        }
        ModelKind::Muse => ds_core::ChatTemplate::Muse,
        ModelKind::Qwen4 => ds_core::ChatTemplate::ChatML,
        ModelKind::Hy41 => ds_core::ChatTemplate::Hy41,
    }
}

/// 모델 종류별 요청 프롬프트를 렌더링한다(엔진의 포맷 규칙과 동일).
fn format_chat_prompt(
    kind: ModelKind,
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    reasoning: ReasoningEffort,
) -> Result<String, String> {
    let tools = messages.first().map(|m| m.tools.as_slice()).unwrap_or(&[]);
    if kind == ModelKind::Qwen4 {
        return ds_core::render_qwen4_chat(
            messages,
            tools,
            &ds_core::Qwen4ChatOptions {
                reasoning_effort: Some(reasoning),
                add_generation_prompt: true,
                preserve_thinking: true,
            },
        )
        .map_err(|e| format!("프롬프트 포맷 실패: {e}"));
    }
    if kind == ModelKind::Hy41 {
        return ds_core::render_hy41_chat(
            messages,
            tools,
            &ds_core::Hy41ChatOptions {
                enable_thinking: reasoning != ReasoningEffort::None,
                reasoning_effort: Some(reasoning),
                add_generation_prompt: true,
                preserve_thinking: None,
            },
        )
        .map_err(|e| format!("프롬프트 포맷 실패: {e}"));
    }
    let template = chat_template_for(kind, tokenizer);
    let mut prompt = template
        .format_with_reasoning(messages, reasoning)
        .map_err(|e| format!("프롬프트 포맷 실패: {e}"))?;
    if template == ChatTemplate::MuseGlimmer
        && reasoning == ReasoningEffort::None
        && messages.first().is_none_or(|m| m.tools.is_empty())
    {
        prompt.push_str(" to=user<|message|>");
    }
    Ok(prompt)
}

/// Qwen4 `<tool_call>` 를 OpenAI `tool_calls[]` 항목으로 변환한다.
fn qwen4_tool_call_json(call: &Qwen4ToolCall, id: String) -> String {
    json!({
        "id": id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": call.arguments_json(),
        }
    })
    .to_string()
}

fn qwen4_normalize_deltas(
    parser: &mut Qwen4StreamParser,
    next_id: &mut usize,
    raw: Vec<ChannelDelta>,
) -> Vec<ChannelDelta> {
    let calls = parser.take_tool_calls();
    let mut call_deltas: Vec<ChannelDelta> = Vec::new();
    for call in &calls {
        let id = format!("call_{}", *next_id);
        *next_id += 1;
        call_deltas.push(ChannelDelta {
            channel: OutputChannel::Tool,
            text: qwen4_tool_call_json(call, id),
        });
    }
    let mut out = Vec::new();
    let mut inserted = false;
    for delta in raw {
        if delta.channel == OutputChannel::Tool {
            if !inserted {
                out.append(&mut call_deltas);
                inserted = true;
            }
        } else {
            out.push(delta);
        }
    }
    out.append(&mut call_deltas);
    out
}

/// Hy41 `<tool_call:opensource>` 를 OpenAI `tool_calls[]` 항목으로 변환한다.
fn hy41_tool_call_json(call: &Hy41ToolCall, id: String) -> String {
    json!({
        "id": id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": call.arguments_json(),
        }
    })
    .to_string()
}

fn hy41_normalize_deltas(
    parser: &mut Hy41StreamParser,
    next_id: &mut usize,
    raw: Vec<ChannelDelta>,
) -> Vec<ChannelDelta> {
    let calls = parser.take_tool_calls();
    let mut call_deltas: Vec<ChannelDelta> = Vec::new();
    for call in &calls {
        let id = format!("call_{}", *next_id);
        *next_id += 1;
        call_deltas.push(ChannelDelta {
            channel: OutputChannel::Tool,
            text: hy41_tool_call_json(call, id),
        });
    }
    let mut out = Vec::new();
    let mut inserted = false;
    for delta in raw {
        if delta.channel == OutputChannel::Tool {
            if !inserted {
                out.append(&mut call_deltas);
                inserted = true;
            }
        } else {
            out.push(delta);
        }
    }
    out.append(&mut call_deltas);
    out
}

/// Muse Glimmer / Qwen4 / Hy41 출력을 채널별 조각으로 분해하는 통합 파서.
enum OutputParser {
    Muse(MuseGlimmerOutputParser),
    Qwen4 {
        parser: Qwen4StreamParser,
        next_id: usize,
    },
    Hy41 {
        parser: Hy41StreamParser,
        next_id: usize,
    },
}

impl OutputParser {
    fn new(
        template: ChatTemplate,
        kind: ModelKind,
        reasoning: ReasoningEffort,
        tools: &[Value],
    ) -> Option<Self> {
        if template == ChatTemplate::MuseGlimmer {
            let mut p = MuseGlimmerOutputParser::new(reasoning.is_enabled() || !tools.is_empty());
            p.set_tools(tools);
            Some(Self::Muse(p))
        } else if kind == ModelKind::Qwen4 {
            Some(Self::Qwen4 {
                parser: Qwen4StreamParser::new(reasoning.is_enabled()),
                next_id: 0,
            })
        } else if kind == ModelKind::Hy41 {
            Some(Self::Hy41 {
                parser: Hy41StreamParser::new(reasoning.is_enabled()),
                next_id: 0,
            })
        } else {
            None
        }
    }

    fn feed(&mut self, piece: &str) -> Vec<ChannelDelta> {
        match self {
            Self::Muse(p) => p.feed(piece),
            Self::Qwen4 { parser, next_id } => {
                let raw = parser.feed(piece);
                qwen4_normalize_deltas(parser, next_id, raw)
            }
            Self::Hy41 { parser, next_id } => {
                let raw = parser.feed(piece);
                hy41_normalize_deltas(parser, next_id, raw)
            }
        }
    }

    fn finish(&mut self) -> Vec<ChannelDelta> {
        match self {
            Self::Muse(p) => p.finish(),
            Self::Qwen4 { parser, next_id } => {
                let raw = parser.finish();
                qwen4_normalize_deltas(parser, next_id, raw)
            }
            Self::Hy41 { parser, next_id } => {
                let raw = parser.finish();
                hy41_normalize_deltas(parser, next_id, raw)
            }
        }
    }
}

/// Muse Glimmer 원시 출력에서 Reasoning(`to=self`)과 최종 답변을 분리한다.
#[cfg(test)]
fn split_glimmer_output(raw: &str, thinking: bool) -> (String, String) {
    let mut parser = MuseGlimmerOutputParser::new(thinking);
    let mut deltas = parser.feed(raw);
    deltas.extend(parser.finish());
    let mut reasoning = String::new();
    let mut content = String::new();
    for delta in deltas {
        match delta.channel {
            OutputChannel::Reasoning => reasoning.push_str(&delta.text),
            OutputChannel::Content => content.push_str(&delta.text),
            OutputChannel::Tool => {},
        }
    }
    (reasoning, content)
}

/// `--model-path`가 실모델(`.fitq` 파일, `model.fitq` 디렉토리, 또는 FITQ 2.0 `fitq_manifest.json`)을 가리키는지 여부.
fn is_fitq_model_path(path: Option<&str>) -> bool {
    path.is_some_and(|raw| {
        let p = Path::new(raw);
        resolve_fitq_file_path(p, "model.fitq").is_some()
            || ds_models::models::resolve_fitq2_dir(p).is_some()
    })
}

fn backend_label(backend: ExecutionBackend) -> &'static str {
    match backend {
        ExecutionBackend::CudaSm86 => "cuda_sm86",
        ExecutionBackend::CpuSim => "cpu_sim",
    }
}

fn escape_prom_label(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn model_id_for(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Muse => "muse-glimmer-1.5",
        ModelKind::Qwen4 => "qwen4-35b-a3b",
        ModelKind::Hy41 => "hy41-flash",
    }
}

fn stats_json(stats: &CompletionStats) -> Value {
    json!({
        "prefill_toks": stats.prefill_toks,
        "decode_toks": stats.decode_toks,
        "cached_toks": stats.cached_toks,
        "cached_tokens": stats.cached_toks,
        "prefill_tps": stats.prefill_tps,
        "decode_tps": stats.decode_tps,
        "cuda_graph_hits": stats.cuda_graph_hits,
        "cuda_graph_captures": stats.cuda_graph_captures,
        "decode_rounds": stats.decode_rounds,
        "spec_rounds": stats.spec_rounds,
        "engine_round_ms": stats.engine_round_ms,
        "http_round_ms": stats.http_round_ms,
    })
}

fn prompt_tokens(stats: &CompletionStats) -> usize {
    stats.prefill_toks + stats.cached_toks
}

fn chat_finish_event(id: &str, created: u64, model: &str, stats: &CompletionStats, reason: &str, include_usage: bool) -> Event {
    let input_tokens = prompt_tokens(stats);
    let output_tokens = stats.decode_toks;
    let mut done = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "prompt_tokens_details": { "cached_tokens": stats.cached_toks },
        },
        "ds_sm86": stats_json(stats),
    });
    if !include_usage { done.as_object_mut().unwrap().remove("usage"); }
    Event::default().data(done.to_string())
}

fn sse_error_event(message: &str) -> Event {
    Event::default()
        .event("error")
        .data(json!({ "error": { "message": message } }).to_string())
}

async fn index() -> Response {
    match Assets::get("index.html") {
        Some(asset) => (
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            asset.data.into_owned(),
        )
            .into_response(),
        None => (StatusCode::NOT_FOUND, "index.html 없음").into_response(),
    }
}

async fn health(State(state): State<AppState>) -> Response {
    let (pack_format, pack_format_version, pack_tensors, pack_total_bytes) =
        state.pack_summary();
    let ready = state.is_ready();
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    let gpu = ds_cuda::query_gpu_telemetry();
    let body = json!({
        "status": if ready {
            "ok"
        } else if state.inner.degraded {
            "degraded"
        } else {
            "starting"
        },
        "stage": STAGE,
        "ready": ready,
        "model": state.model_id(),
        "model_kind": state.inner.model_kind.arch_id(),
        "ctx": state.context_len(),
        "max_running": state.inner.max_running,
        "slot_ctx": state.context_len(),
        "near_cap": (state.inner.model_kind == ModelKind::Muse).then(|| {
            state.inner.muse_layout.map(|l| l.near_cap)
                .or(state.inner.muse_near)
                .unwrap_or(state.inner.cfg.kv_resident)
        }),
        "spec_decode": state.inner.spec_decode_active,
        "adaptive_spec": state.inner.qwen4_info.as_ref().is_some_and(|i| i.adaptive_spec),
        "ko_gate_alpha": state.inner.qwen4_info.as_ref().map(|i| i.ko_gate_alpha).unwrap_or(0.0),
        "qsa_budget": state.inner.qwen4_info.as_ref().map(|i| i.qsa_budget).unwrap_or(0),
        "kv_dtype": state.inner.kv_dtype,
        "prefix_cache": state.inner.prefix_cache_active,
        "version": env!("CARGO_PKG_VERSION"),
        "backend": state.backend_name(),
        "model_path": state.inner.cfg.model_path,
        "pack_format": pack_format,
        "pack_format_version": pack_format_version,
        "fitq_version": state.inner.fitq_version,
        "pack_tensors": pack_tensors,
        "pack_total_bytes": pack_total_bytes,
        "weights_loaded": state.inner.weights_loaded,
        "vram_weights_bytes": state.inner.vram_weights_bytes,
        "cublas": state.inner.cublas_available,
        "draft_svd": state.inner.draft_svd_loaded,
        "gpu_name": gpu.as_ref().map(|g| g.name.clone()),
        "gpu_error": state.inner.gpu_error,
        "vram_total_bytes": gpu.as_ref().map(|g| g.total_bytes),
        "vram_used_bytes": gpu.as_ref().map(|g| g.used_bytes),
        "vram_free_bytes": gpu.as_ref().map(|g| g.free_bytes),
        "vision": state.inner.vision_max_tokens.is_some(),
        "pp": pp_health_json(state.inner.pp.as_ref()),
        "default_reasoning_effort": default_reasoning_effort().as_str(),
        "watchdog": watchdog::snapshot_json(),
    });
    (status, Json(body)).into_response()
}

/// `/health` `pp` 필드: 단일 GPU면 `null`, 2장 PP면 디바이스·분할점·전송 방식·스테이지별 VRAM.
fn pp_health_json(pp: Option<&ds_models::engine::PpHealthInfo>) -> Value {
    pp.map_or(Value::Null, |p| {
        json!({
            "devices": p.devices,
            "split_layer": p.split_layer,
            "transport": p.transport,
            "stage0_vram_bytes": p.stage0_vram_bytes,
            "stage1_vram_bytes": p.stage1_vram_bytes,
            "near_cells": p.near_cells,
        })
    })
}

async fn metrics(State(state): State<AppState>) -> Response {
    let t = state.telemetry();
    let (pack_format, pack_format_version, pack_tensors, pack_total_bytes) =
        state.pack_summary();
    let model_path = escape_prom_label(state.inner.cfg.model_path.as_deref().unwrap_or(""));
    let pack_format_label = escape_prom_label(pack_format.unwrap_or("none"));
    let body = format!(
        "# DS_SM86 Phase 1 server metrics\n\
         ds_sm86_up 1\n\
         ds_sm86_ready {}\n\
         ds_sm86_backend_info{{backend=\"{backend}\"}} 1\n\
         ds_sm86_model_path_info{{path=\"{model_path}\"}} 1\n\
         ds_sm86_pack_info{{format=\"{pack_format_label}\",version=\"{pack_format_version}\"}} 1\n\
         ds_sm86_pack_tensors {pack_tensors}\n\
         ds_sm86_pack_format_version {pack_format_version}\n\
         ds_sm86_pack_total_bytes {pack_total_bytes}\n\
         ds_sm86_weights_loaded {}\n\
         ds_sm86_vram_weights_bytes {}\n\
         ds_sm86_vram_total_bytes {}\n\
         ds_sm86_vram_used_bytes {}\n\
         ds_sm86_vram_free_bytes {}\n\
         ds_sm86_ram_total_bytes {}\n\
         ds_sm86_ram_used_bytes {}\n\
         ds_sm86_prefill_tps {}\n\
         ds_sm86_decode_tps {}\n\
         ds_sm86_requests_total {}\n\
         ds_sm86_tokens_total {}\n\
         ds_sm86_prompt_tokens_total {}\n\
         ds_sm86_cached_tokens_total {}\n\
         ds_sm86_cuda_graph_hits {}\n\
         ds_sm86_cuda_graph_captures {}\n",
        u64::from(t["ready"].as_bool().unwrap_or(false)),
        u64::from(t["weights_loaded"].as_bool().unwrap_or(false)),
        t["vram_weights_bytes"],
        t["vram_total_bytes"].as_u64().unwrap_or(0),
        t["vram_used_bytes"].as_u64().unwrap_or(0),
        t["vram_free_bytes"].as_u64().unwrap_or(0),
        t["ram_total_bytes"],
        t["ram_used_bytes"],
        t["prefill_tps"],
        t["decode_tps"],
        t["requests_total"],
        t["tokens_total"],
        t["prompt_tokens_total"],
        t["cached_tokens_total"],
        t["cuda_graph_hits"],
        t["cuda_graph_captures"],
        backend = state.backend_name(),
    );
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn admin_events(
    State(state): State<AppState>,
) -> Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>> {
    let ticker = tokio::time::interval(Duration::from_secs(1));
    let stream = IntervalStream::new(ticker)
        .map(move |_| Ok(Event::default().data(state.telemetry().to_string())));
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

async fn list_models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id(),
            "object": "model",
            "created": 0,
            "owned_by": "ds-sm86",
            "max_model_len": state.context_len(),
        }],
    }))
}

fn content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

/// `image_url` 파트(`{"image_url":{"url":..}}` 또는 문자열)에서 URL을 꺼낸다.
fn image_part_url(part: &Value) -> Option<&str> {
    let v = part
        .get("image_url")
        .or_else(|| part.get("image"))
        .or_else(|| part.get("url"))?;
    v.as_str().or_else(|| v.get("url").and_then(Value::as_str))
}

/// `content`를 (본문, 이미지)로 해석한다. 배열이면 텍스트/이미지 순서를 보존하며,
/// 이미지 자리에는 `<|patch|>` 1개를 넣는다. 비전 미로드(`None`)에서 이미지가 오면 400.
#[cfg(test)]
fn parse_content(
    content: Option<&Value>,
    vision_max_tokens: Option<usize>,
    allow_images: bool,
) -> Result<(String, Vec<ChatImage>), Response> {
    parse_content_for_kind(content, vision_max_tokens, allow_images, ModelKind::Muse)
}

fn parse_content_for_kind(
    content: Option<&Value>,
    vision_max_tokens: Option<usize>,
    allow_images: bool,
    model_kind: ModelKind,
) -> Result<(String, Vec<ChatImage>), Response> {
    let strip = |s: &str| s.replace(ds_core::IMAGE_MARKER, "");
    let Some(Value::Array(parts)) = content else {
        return Ok((strip(&content_text(content)), Vec::new()));
    };
    let mut pieces: Vec<String> = Vec::new();
    let mut images = Vec::new();
    for part in parts {
        let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
        if matches!(kind, "image_url" | "image" | "input_image") {
            if !allow_images {
                return Err(json_error(
                    StatusCode::BAD_REQUEST,
                    "이미지는 user 메시지에서만 지원합니다",
                ));
            }
            let Some(max_tokens) = vision_max_tokens else {
                return Err(json_error(
                    StatusCode::BAD_REQUEST,
                    "이 서버는 비전 모델이 로드되지 않아 이미지 입력을 지원하지 않습니다(vision=false)",
                ));
            };
            let url = image_part_url(part).ok_or_else(|| {
                json_error(StatusCode::BAD_REQUEST, "image_url.url 누락")
            })?;
            let img = match model_kind {
                ModelKind::Qwen4 | ModelKind::Hy41 => {
                    ds_models::vision_input::load_image_url_qwen4(url, max_tokens)
                }
                ModelKind::Muse => ds_models::vision_input::load_image_url(url, max_tokens),
            }
            .map_err(|e| json_error(StatusCode::BAD_REQUEST, &format!("이미지 처리 실패: {e}")))?;
            images.push(img);
            if model_kind == ModelKind::Hy41 {
                // Hy41 공식 이미지 자리(토큰 120118/120120/120119). `render_hy41_chat`의
                // IMAGE_MARKER 치환과 동일하지만 서버 파싱 단계에서 직접 삽입한다.
                pieces.push(
                    "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>"
                        .to_string(),
                );
            } else {
                pieces.push(ds_core::IMAGE_MARKER.to_string());
            }
        } else if let Some(t) = part.get("text").and_then(Value::as_str) {
            pieces.push(strip(t));
        }
    }
    // chat_template.jinja는 파트를 구분자 없이 이어 붙인다. 이미지가 있으면 그대로 따르고,
    // 텍스트 전용 배열은 기존 동작(공백 결합)을 유지한다.
    let sep = if images.is_empty() { " " } else { "" };
    Ok((pieces.join(sep), images))
}

#[cfg(test)]
fn parse_messages(
    req: &Value,
    vision_max_tokens: Option<usize>,
) -> Result<Vec<ChatMessage>, Response> {
    parse_messages_for_kind(req, vision_max_tokens, ModelKind::Muse)
}

fn parse_messages_for_kind(
    req: &Value,
    vision_max_tokens: Option<usize>,
    model_kind: ModelKind,
) -> Result<Vec<ChatMessage>, Response> {
    let arr = req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "messages 배열 누락"))?;
    if arr.is_empty() {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "messages가 비어 있습니다",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for msg in arr {
        let role_str = msg.get("role").and_then(Value::as_str).unwrap_or("");
        let role = match role_str {
            "system" => Role::System,
            "developer" => Role::Developer,
            "tool" => Role::Tool,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            other => {
                return Err(json_error(
                    StatusCode::BAD_REQUEST,
                    &format!("지원하지 않는 role: {other}"),
                ))
            }
        };
        let (text, images) =
            parse_content_for_kind(msg.get("content"), vision_max_tokens, role == Role::User, model_kind)?;
        let mut parsed = ChatMessage::new(role, text).with_images(images);
        parsed.tool_calls = msg.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
        parsed.tool_call_id = msg.get("tool_call_id").and_then(Value::as_str).map(str::to_string);
        parsed.tool_name = msg.get("name").and_then(Value::as_str).map(str::to_string);
        if role == Role::Assistant {
            let reasoning = msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if !reasoning.is_empty() {
                parsed = parsed.with_reasoning_content(reasoning);
            }
        }
        out.push(parsed);
    }
    let choice = req.get("tool_choice");
    let mut tools = req.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();
    match choice {
        None | Some(Value::Null) | Some(Value::String(_)) => {
            if choice.and_then(Value::as_str) == Some("none") { tools.clear(); }
            else if let Some(c) = choice.and_then(Value::as_str) {
                if !matches!(c, "auto" | "required") { return Err(json_error(StatusCode::BAD_REQUEST, "잘못된 tool_choice")); }
            }
        }
        Some(Value::Object(_)) => {
            let name = choice.and_then(|v| v.get("function")).and_then(|v| v.get("name")).and_then(Value::as_str).ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "tool_choice 함수 이름 누락"))?;
            tools.retain(|t| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) == Some(name));
            if tools.is_empty() { return Err(json_error(StatusCode::BAD_REQUEST, "선택한 도구가 없습니다")); }
        }
        _ => return Err(json_error(StatusCode::BAD_REQUEST, "잘못된 tool_choice")),
    }
    out[0].tools = tools;
    out[0].tool_choice = choice.cloned();
    out[0].response_format = req.get("response_format").cloned();
    Ok(out)
}

/// `DS_FA2_SPARSE_TOPK=0`(프리필 전부 읽기)인데 허용 프롬프트가 Near(`DS_KV_RESIDENT`)를 넘으면 경고문을 만든다.
///
/// Near를 넘는 구간의 프리필 어텐션은 Far KV를 PCIe로 전량 읽어 처리량이 급락한다
/// (RTX 3090 실측: 20K `3,004 tok/s` → 64K `891 tok/s`, 90K는 기본 요청 타임아웃 180초 초과 `504`).
fn far_prefill_warning(
    kv_resident: usize,
    max_prompt_tokens: usize,
    fa2_sparse_topk: Option<&str>,
) -> Option<String> {
    let dense = fa2_sparse_topk.and_then(|v| v.trim().parse::<i32>().ok()) == Some(0);
    (dense && max_prompt_tokens > kv_resident).then(|| {
        format!(
            "[far-prefill] 경고: DS_FA2_SPARSE_TOPK=0(프리필 전부 읽기)인데 DS_KV_RESIDENT={kv_resident} < DS_MAX_PROMPT_TOKENS={max_prompt_tokens}입니다. \
             {kv_resident} 토큰을 넘는 프리필은 Far KV를 PCIe로 전량 읽어 처리량이 급락해(64K에서 약 891 tok/s) 90K 요청이 DS_REQUEST_TIMEOUT_SECS(기본 180) 안에 끝나지 않을 수 있습니다. \
             DS_KV_RESIDENT를 프롬프트 길이 이상으로 올리거나(24GB는 자동 262144/524288), DS_REQUEST_TIMEOUT_SECS를 늘리거나, DS_FA2_SPARSE_TOPK=64를 사용하세요."
        )
    })
}

/// 요청 원문의 `tools` 키 순서를 첫 메시지에 붙인다(공식 템플릿 `tojson`의 순서 보존 재현).
///
/// `serde_json::Value`는 키를 알파벳순으로 정렬하므로, 이를 그대로 렌더링하면 도구 스키마의
/// `type`/`properties`/`required` 순서가 학습 분포와 달라진다. 도구가 없으면 본문을 다시 읽지 않는다.
fn attach_ordered_tools(messages: &mut [ChatMessage], body: &[u8]) {
    if let Some(first) = messages.first_mut() {
        if !first.tools.is_empty() {
            let text = std::str::from_utf8(body).unwrap_or("");
            first.tools_ordered = ds_core::glimmer_tools::ordered_tools_from_body(text, &first.tools);
        }
    }
}

/// `reasoning_effort`(none|low|medium|high)와 `enable_thinking`(bool)을 해석한다.
///
/// `enable_thinking: true`만 지정된 경우 기본 `medium` 수준으로 활성화한다.
/// 잘못된 타입/값은 400으로 거부한다.
fn parse_reasoning_effort(req: &Value) -> Result<ReasoningEffort, Response> {
    let kwargs = match req.get("chat_template_kwargs") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(map),
        Some(_) => {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "chat_template_kwargs는 객체여야 합니다",
            ))
        }
    };
    let effort_value = match req.get("reasoning_effort") {
        Some(v) => Some(v),
        None => kwargs.and_then(|m| m.get("reasoning_effort")),
    };
    let effort = match effort_value {
        None | Some(Value::Null) => ReasoningEffort::None,
        Some(Value::String(raw)) => ReasoningEffort::parse(raw).ok_or_else(|| {
            json_error(
                StatusCode::BAD_REQUEST,
                "reasoning_effort는 none|minimal|low|medium|high|xhigh 중 하나여야 합니다",
            )
        })?,
        Some(_) => {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "reasoning_effort는 문자열이어야 합니다",
            ))
        }
    };
    let enable_value = match req.get("enable_thinking") {
        Some(v) => Some(v),
        None => kwargs.and_then(|m| m.get("enable_thinking")),
    };
    let enable_thinking = match enable_value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(v)) => *v,
        Some(_) => {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "enable_thinking은 불리언이어야 합니다",
            ))
        }
    };
    Ok(if enable_thinking && effort == ReasoningEffort::None {
        ReasoningEffort::Medium
    } else {
        effort
    })
}

/// 요청에 reasoning_effort/enable_thinking(또는 chat_template_kwargs)이 명시됐는지.
fn reasoning_explicit(req: &Value) -> bool {
    req.get("reasoning_effort").is_some_and(|v| !v.is_null())
        || req
            .get("enable_thinking")
            .is_some_and(|v| !v.is_null())
        || req
            .get("chat_template_kwargs")
            .and_then(Value::as_object)
            .is_some_and(|m| {
                m.get("reasoning_effort").is_some_and(|v| !v.is_null())
                    || m.get("enable_thinking").is_some_and(|v| !v.is_null())
            })
}

fn default_reasoning_effort() -> ReasoningEffort {
    std::env::var("DS_DEFAULT_REASONING_EFFORT")
        .ok()
        .and_then(|value| ReasoningEffort::parse(&value))
        .unwrap_or(ReasoningEffort::High)
}

fn json_error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({ "error": { "message": message } }))).into_response()
}

fn parse_body(body: &Bytes) -> Result<Value, Response> {
    serde_json::from_slice::<Value>(body)
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, &format!("잘못된 JSON: {e}")))
}

/// 요청의 `max_tokens`/`max_completion_tokens`를 해석한다(없으면 엔진 기본값 유지).
fn parse_max_tokens(req: &Value) -> Result<Option<usize>, Response> {
    for key in ["max_tokens", "max_completion_tokens"] {
        let Some(value) = req.get(key) else {
            continue;
        };
        if value.is_null() {
            continue;
        }
        if value.as_i64() == Some(-1) || value.as_i64() == Some(0) {
            return Ok(None);
        }
        let raw = value.as_u64().ok_or_else(|| {
            json_error(
                StatusCode::BAD_REQUEST,
                &format!("{key}는 0 이상의 정수여야 합니다"),
            )
        })?;
        let limit = usize::try_from(raw).map_err(|_| {
            json_error(
                StatusCode::BAD_REQUEST,
                &format!("{key}가 플랫폼 범위를 초과합니다"),
            )
        })?;
        return Ok(Some(limit));
    }
    Ok(None)
}

/// 선택적 유한 실수 필드를 해석한다(미지정/null이면 기본값 유지).
fn parse_optional_finite_f32(
    req: &Value,
    key: &str,
    default: f32,
) -> Result<f32, Response> {
    let Some(value) = req.get(key) else {
        return Ok(default);
    };
    if value.is_null() {
        return Ok(default);
    }
    let raw = value.as_f64().ok_or_else(|| {
        json_error(
            StatusCode::BAD_REQUEST,
            &format!("{key}는 숫자여야 합니다"),
        )
    })?;
    let cast = raw as f32;
    if !raw.is_finite() || !cast.is_finite() {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            &format!("{key}는 유한한 숫자여야 합니다"),
        ));
    }
    Ok(cast)
}

/// 프로세스 첫 샘플링 시각으로 시작해 같은 시각의 동시 요청도 서로 다른 시드를 받는다.
/// 실제 난수열은 SamplerRng가 이 값을 SplitMix64로 확장해 생성한다.
fn next_sampler_seed() -> u64 {
    static NEXT: OnceLock<AtomicU64> = OnceLock::new();
    NEXT.get_or_init(|| {
        let elapsed = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        AtomicU64::new(elapsed.as_nanos() as u64)
    })
    .fetch_add(1, Ordering::Relaxed)
}

/// 요청의 샘플링 파라미터(`temperature`·`top_p`·`top_k`·`min_p`·`seed`)를 해석한다.
///
/// 미지정 필드는 기존 서버 기본값인 greedy(`temperature=0`, `top_p=1`, `top_k=0`,
/// `min_p=0`)를 유지한다.
fn parse_sampler_config(req: &Value) -> Result<SamplerConfig, Response> {
    let defaults = SamplerConfig::greedy();
    let temperature = parse_optional_finite_f32(req, "temperature", defaults.temperature)?;
    let top_p = parse_optional_finite_f32(req, "top_p", defaults.top_p)?;
    let min_p = parse_optional_finite_f32(req, "min_p", defaults.min_p)?;
    if !(0.0..=1.0).contains(&min_p) {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "min_p는 0.0 이상 1.0 이하여야 합니다",
        ));
    }
    let top_k = match req.get("top_k") {
        None => defaults.top_k,
        Some(Value::Null) => defaults.top_k,
        Some(value) => {
            let raw = value.as_u64().ok_or_else(|| {
                json_error(
                    StatusCode::BAD_REQUEST,
                    "top_k는 0 이상의 정수여야 합니다",
                )
            })?;
            u32::try_from(raw).map_err(|_| {
                json_error(
                    StatusCode::BAD_REQUEST,
                    "top_k가 u32 범위를 초과합니다",
                )
            })?
        }
    };
    let seed = match req.get("seed") {
        None | Some(Value::Null) if temperature > 0.0 => next_sampler_seed(),
        None | Some(Value::Null) => defaults.seed,
        Some(value) => value.as_u64().ok_or_else(|| {
            json_error(StatusCode::BAD_REQUEST, "seed는 u64 범위의 정수여야 합니다")
        })?,
    };
    Ok(SamplerConfig {
        temperature,
        top_k,
        top_p,
        min_p,
        seed,
    })
}

fn parse_penalties(req: &Value) -> Result<(f32, f32), Response> {
    let repeat = parse_optional_finite_f32(req, "repeat_penalty", 1.0)?;
    if repeat <= 0.0 {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "repeat_penalty는 0보다 큰 실수여야 합니다",
        ));
    }
    let presence = parse_optional_finite_f32(req, "presence_penalty", 0.0)?;
    Ok((repeat, presence))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn completions(State(state): State<AppState>, body: Bytes) -> Response {
    let req = match parse_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(state.model_id())
        .to_string();
    let prompt = match req.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .first()
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        _ => return json_error(StatusCode::BAD_REQUEST, "prompt 문자열 누락"),
    };
    if prompt.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "prompt가 비어 있습니다");
    }
    let reasoning = ReasoningEffort::None;
    let messages = vec![ChatMessage::user(prompt)];
    let max_tokens = match parse_max_tokens(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let sampler = match parse_sampler_config(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let penalties = match parse_penalties(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if let Err(resp) = state.check_prompt_limit(&messages, reasoning) {
        return resp;
    }
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let stops = match parse_stop(&req) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let include_usage = req
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let id = format!("cmpl-{}", now_secs());
    if stream {
        let created = now_secs();
        let delta_id = id.clone();
        let delta_model = model.clone();
        let delta_event = move |channel: OutputChannel, piece: &str| {
            if channel == OutputChannel::Tool {
                return Vec::new();
            }
            let payload = json!({
                "id": &delta_id,
                "object": "text_completion",
                "created": created,
                "model": &delta_model,
                "choices": [{ "index": 0, "text": piece, "logprobs": null, "finish_reason": null }],
            });
            vec![Event::default().data(payload.to_string())]
        };
        let done_id = id;
        let done_model = model;
        let done_events = move |result: Result<CompletionStats, (StatusCode, String)>| match result {
            Ok(stats) => {
                let finish = if stats.reached_length { "length" } else { "stop" };
                let mut done = json!({
                    "id": &done_id,
                    "object": "text_completion",
                    "created": created,
                    "model": &done_model,
                    "choices": [{ "index": 0, "text": "", "logprobs": null, "finish_reason": finish }],
                    "usage": {
                        "prompt_tokens": prompt_tokens(&stats),
                        "completion_tokens": stats.decode_toks,
                        "total_tokens": prompt_tokens(&stats) + stats.decode_toks,
                    },
                    "ds_sm86": stats_json(&stats),
                });
                if !include_usage {
                    done.as_object_mut().unwrap().remove("usage");
                }
                vec![Event::default().data(done.to_string()), Event::default().data("[DONE]")]
            }
            Err((code, message)) => {
                eprintln!("[ds-server][sse-error] status={} {message}", code.as_u16());
                vec![sse_error_event(&message), Event::default().data("[DONE]")]
            }
        };
        return match spawn_streaming_response(
            &state,
            messages,
            max_tokens,
            sampler,
            reasoning,
            Vec::new(),
            stops,
            Arc::new(AtomicBool::new(false)),
            penalties,
            delta_event,
            done_events,
        )
        .await
        {
            Ok(rx) => sse_response(rx),
            Err(resp) => resp,
        };
    }
    let stats = match state
        .run_completion_guarded(messages, max_tokens, sampler, reasoning, stops.clone(), penalties)
        .await
    {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let template = chat_template_for(state.inner.model_kind, &state.inner.tokenizer);
    let mut text = String::new();
    if let Some(mut parser) = OutputParser::new(template, state.inner.model_kind, reasoning, &[]) {
        let mut deltas = parser.feed(&stats.output);
        deltas.extend(parser.finish());
        for delta in deltas {
            if delta.channel == OutputChannel::Content {
                text.push_str(&delta.text);
            }
        }
    } else {
        text = stats.output.clone();
    }
    let mut filter = ContentStopFilter::new(stops);
    let mut visible = filter.push(&text);
    visible.push_str(&filter.finish());
    let finish = if stats.reached_length { "length" } else { "stop" };
    let input_tokens = prompt_tokens(&stats);
    let output_tokens = stats.decode_toks;
    Json(json!({
        "id": id,
        "object": "text_completion",
        "created": now_secs(),
        "model": model,
        "choices": [{ "index": 0, "text": visible, "logprobs": null, "finish_reason": finish }],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "ds_sm86": stats_json(&stats),
    }))
    .into_response()
}

async fn chat_completions(State(state): State<AppState>, body: Bytes) -> Response {
    let req = match parse_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(state.model_id())
        .to_string();
    if let Err(e) = ds_core::parse_response_format(req.get("response_format")) {
        return json_error(StatusCode::BAD_REQUEST, &e);
    }
    let mut messages = match parse_messages_for_kind(&req, state.inner.vision_max_tokens, state.inner.model_kind) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    attach_ordered_tools(&mut messages, &body);
    let reasoning = match parse_reasoning_effort(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let reasoning = if !reasoning_explicit(&req) {
        default_reasoning_effort()
    } else {
        reasoning
    };
    let max_tokens = match parse_max_tokens(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let sampler = match parse_sampler_config(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let penalties = match parse_penalties(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if let Err(resp) = state.check_prompt_limit(&messages, reasoning) {
        return resp;
    }
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let stops = match parse_stop(&req) { Ok(v) => v, Err(e) => return e };
    let tools = messages.first().map(|m| m.tools.clone()).unwrap_or_default();
    let include_usage = req.get("stream_options").and_then(|v| v.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let id = format!("chatcmpl-{}", now_secs());

    if stream {
        let created = now_secs();
        let delta_id = id.clone();
        let delta_model = model.clone();
        let mut first = true;
        let tool_count = Arc::new(AtomicUsize::new(0));
        let delta_count = tool_count.clone();
        let stop_hit = Arc::new(AtomicBool::new(false));
        let done_stop = stop_hit.clone();
        let delta_event = move |channel: OutputChannel, piece: &str| {
            let mut delta = serde_json::Map::new();
            if first {
                first = false;
                delta.insert("role".to_string(), json!("assistant"));
            }
            match channel {
                OutputChannel::Reasoning => {
                    delta.insert("reasoning_content".to_string(), json!(piece));
                }
                OutputChannel::Content => {
                    delta.insert("content".to_string(), json!(piece));
                }
                OutputChannel::Tool => {
                    if let Ok(mut call) = serde_json::from_str::<Value>(piece) {
                        call["index"] = json!(delta_count.fetch_add(1, Ordering::Relaxed));
                        delta.insert("tool_calls".to_string(), json!([call]));
                    }
                }
            }
            let payload = json!({
                "id": &delta_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": &delta_model,
                "choices": [{ "index": 0, "delta": Value::Object(delta), "finish_reason": null }],
            });
            vec![Event::default().data(payload.to_string())]
        };
        let done_id = id;
        let done_model = model;
        let done_events = move |result: Result<CompletionStats, (StatusCode, String)>| match result {
            Ok(stats) => vec![
                chat_finish_event(&done_id, created, &done_model, &stats,
                    if tool_count.load(Ordering::Relaxed) > 0 { "tool_calls" } else if done_stop.load(Ordering::Relaxed) { "stop" } else if stats.reached_length { "length" } else { "stop" }, include_usage),
                Event::default().data("[DONE]"),
            ],
            Err((code, message)) => {
                eprintln!("[ds-server][sse-error] status={} {message}", code.as_u16());
                vec![sse_error_event(&message), Event::default().data("[DONE]")]
            }
        };
        return match spawn_streaming_response(
            &state,
            messages,
            max_tokens,
            sampler,
            reasoning,
            Vec::new(),
            stops,
            stop_hit,
            penalties,
            delta_event,
            done_events,
        )
        .await
        {
            Ok(rx) => sse_response(rx),
            Err(resp) => resp,
        };
    }

    let stats = match state
        .run_completion_guarded(messages, max_tokens, sampler, reasoning, stops.clone(), penalties)
        .await
    {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let template = chat_template_for(state.inner.model_kind, &state.inner.tokenizer);
    let mut reasoning_text = String::new();
    let mut answer = String::new();
    let mut calls = Vec::new();
    if let Some(mut parser) = OutputParser::new(template, state.inner.model_kind, reasoning, &tools) {
        let mut deltas = parser.feed(&stats.output);
        deltas.extend(parser.finish());
        for delta in deltas {
            match delta.channel {
                OutputChannel::Reasoning => reasoning_text.push_str(&delta.text),
                OutputChannel::Content => answer.push_str(&delta.text),
                OutputChannel::Tool => {
                    if let Ok(call) = serde_json::from_str::<Value>(&delta.text) {
                        calls.push(call);
                    }
                }
            }
        }
    } else {
        answer = stats.output.clone();
    }
    let mut filter = ContentStopFilter::new(stops);
    let mut visible = filter.push(&answer); visible.push_str(&filter.finish());
    let finish = if !calls.is_empty() { "tool_calls" } else if filter.hit { "stop" } else if stats.reached_length { "length" } else { "stop" };
    let mut message = json!({ "role": "assistant", "content": visible });
    if !calls.is_empty() { if visible.is_empty() { message["content"] = Value::Null; } message["tool_calls"] = json!(calls); }
    if !reasoning_text.is_empty() { message["reasoning_content"] = json!(reasoning_text); }
    let input_tokens = prompt_tokens(&stats);
    let output_tokens = stats.decode_toks;
    Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": now_secs(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "prompt_tokens_details": { "cached_tokens": stats.cached_toks },
        },
        "ds_sm86": stats_json(&stats),
    }))
    .into_response()
}

async fn cors(req: Request<axum::body::Body>, next: Next) -> Response {
    let mut response = if req.method() == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    let headers = response.headers_mut();
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*".parse().unwrap());
    headers.insert(header::ACCESS_CONTROL_ALLOW_METHODS, "GET, POST, OPTIONS".parse().unwrap());
    headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, "*".parse().unwrap());
    response
}

fn app(state: AppState) -> Router {
    let max_body_mib = env_positive_usize("DS_MAX_BODY_MIB", DEFAULT_MAX_BODY_MIB);
    let max_body_bytes = max_body_mib.saturating_mul(1024 * 1024);
    Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/admin/events", get(admin_events))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/messages", post(anthropic::anthropic_messages))
        .route("/v1/responses", post(responses::openai_responses))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(middleware::from_fn(cors))
        .with_state(state)
}

// ---------------------------------------------------------------------------
// CLI 파싱 및 엔진 부팅
// ---------------------------------------------------------------------------

#[derive(Debug, Default, PartialEq, Eq)]
struct CliArgs {
    config: Option<String>,
    bind: Option<String>,
    model_kind: Option<String>,
    model_path: Option<String>,
    drafter_path: Option<String>,
    tokenizer_path: Option<String>,
    lego_kv: Option<String>,
    require_gpu: bool,
    help: bool,
}

fn parse_cli_args<I: IntoIterator<Item = String>>(args: I) -> Result<CliArgs, String> {
    let mut out = CliArgs::default();
    let mut iter = args.into_iter().peekable();
    while let Some(arg) = iter.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) => (f.to_string(), Some(v.to_string())),
            None => (arg.clone(), None),
        };
        let mut take_value = |name: &str| -> Result<String, String> {
            if let Some(v) = inline.clone() {
                return Ok(v);
            }
            iter.next()
                .ok_or_else(|| format!("{name} 인자 값 누락"))
        };
        match flag.as_str() {
            "-h" | "--help" => out.help = true,
            "--require-gpu" => out.require_gpu = true,
            "--config" => out.config = Some(take_value("--config")?),
            "--bind" => out.bind = Some(take_value("--bind")?),
            "--model-kind" => out.model_kind = Some(take_value("--model-kind")?),
            "--model" => out.model_path = Some(take_value("--model")?),
            "--model-path" => out.model_path = Some(take_value("--model-path")?),
            "--drafter-path" => out.drafter_path = Some(take_value("--drafter-path")?),
            "--tokenizer-path" => out.tokenizer_path = Some(take_value("--tokenizer-path")?),
            "--lego-kv" => out.lego_kv = Some(take_value("--lego-kv")?),
            other => return Err(format!("알 수 없는 인자: {other}")),
        }
    }
    Ok(out)
}

/// `DS_REQUIRE_GPU` 값 해석(`1`/`true`/`on`/`yes`, 대소문자 무시).
fn parse_truthy(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Hy41 GPU 적재 실패 시 cpu_sim 폴백 명시 허용(`DS_HY41_ALLOW_CPU_SIM=1`). 기본은 금지(require-gpu 기본):
/// 시뮬레이터 응답이 운영 출력으로 나가는 것을 막는다.
fn hy41_cpu_sim_allowed() -> bool {
    std::env::var("DS_HY41_ALLOW_CPU_SIM")
        .map(|v| parse_truthy(&v))
        .unwrap_or(false)
}

/// Hy4.1-flash(`config.json` `dfly_logit_correction_rank == 128`) 3.05bpw 운영 기본값(미지정 env만 채움).
/// S35 검증 설정: 디코드 Cache-Aware Routing δ=0.02(QA 5/5·NIAH 2/2), 프리필 무손실(δ_pf=0),
/// CPU 고속 슬랩 끔(3.05bpw 원본 2.5/3.0 bpw에서 슬랩 변환이 기동 +64 s·프리필 4~6배 저하).
/// 하드웨어 의존 값(스레드·ctx·청크·VRAM)은 `ds_cuda::hy41_hw_profile`이 정한다.
fn apply_hy41_production_defaults(model_path: Option<&str>) {
    let Some(dir) = model_path.and_then(|p| ds_models::models::resolve_fitq2_dir(Path::new(p))) else {
        return;
    };
    if !ds_cuda::hy41_hw_profile::identify(&dir).hy41_flash {
        return;
    }
    let mut applied = Vec::new();
    for (key, val) in [
        ("HY41_CACHE_BIAS", "0.02"),
        ("HY41_PREFILL_CACHE_BIAS", "0"),
        ("HY41_CPU_FAST_FMT", "off"),
    ] {
        if std::env::var(key).is_err() {
            // 서버 기동 초기(모델 적재·워커 생성 전)에만 호출된다(apply_heavy_fitq2_muse_defaults와 같은 방식).
            std::env::set_var(key, val);
            applied.push(format!("{key}={val}"));
        }
    }
    if !applied.is_empty() {
        eprintln!("[hy41-defaults] Hy4.1-flash 운영 기본값: {}", applied.join(" "));
    }
}

/// `--require-gpu` 또는 `DS_REQUIRE_GPU` 활성 여부.
fn require_gpu_enabled(cli: &CliArgs) -> bool {
    cli.require_gpu
        || std::env::var("DS_REQUIRE_GPU")
            .map(|v| parse_truthy(&v))
            .unwrap_or(false)
}

fn parse_model_kind(raw: &str) -> Result<ModelKind, String> {
    match raw.to_ascii_lowercase().as_str() {
        "muse" | "muse-glimmer" => Ok(ModelKind::Muse),
        "qwen4" | "qwen4-moe" | "qwen4-35b-a3b" => Ok(ModelKind::Qwen4),
        "hy41" | "hy41-flash" | "hy4.1-flash" | "hy_v4_flash" => Ok(ModelKind::Hy41),
        other => Err(format!(
            "지원하지 않는 --model-kind: {other} (muse|qwen4|hy41)"
        )),
    }
}

fn parse_lego_flag(raw: &str) -> Result<bool, String> {
    match raw.to_ascii_lowercase().as_str() {
        "on" | "true" | "1" => Ok(true),
        "off" | "false" | "0" => Ok(false),
        other => Err(format!(
            "지원하지 않는 --lego-kv: {other} (on|off)"
        )),
    }
}

/// `.fitq` 파일 경로이거나 `default_name`(`model.fitq`/`drafter.fitq`)을 담은 디렉토리면
/// 실제 `.fitq` 파일 경로를 돌려준다.
fn resolve_fitq_file_path(path: &Path, default_name: &str) -> Option<std::path::PathBuf> {
    ds_models::models::resolve_fitq1_file(path, default_name)
}

fn detect_model_kind(model_path: Option<&str>) -> ModelKind {
    ds_models::models::detect_model_kind_and_fitq_version(model_path).0
}

/// CLI 인자 + TOML + 환경변수를 병합한 `EngineConfig`를 만들고 검증한다.
fn resolve_config(cli: &CliArgs) -> Result<EngineConfig, String> {
    let raw = match &cli.config {
        Some(path) => std::fs::read_to_string(path)
            .map_err(|e| format!("설정 파일 읽기 실패({path}): {e}"))?,
        None => String::new(),
    };
    let mut cfg =
        EngineConfig::from_toml_str(&raw).map_err(|e| format!("설정 파싱 실패: {e}"))?;
    if let Some(bind) = &cli.bind {
        cfg.bind_addr = bind.clone();
    }
    if let Some(model_path) = &cli.model_path {
        cfg.model_path = Some(model_path.clone());
    }
    // CLI·DS_MODEL_PATH·TOML 어느 경로든 `~/…`를 홈으로 확장한다.
    cfg.model_path = cfg.model_path.as_deref().map(ds_core::paths::expand_tilde);
    if let Some(lego) = &cli.lego_kv {
        let on = parse_lego_flag(lego)?;
        cfg.lego_kv_exact = on;
        if !on {
            cfg.lego_kv_approx = false;
        }
    }
    cfg.validate().map_err(|e| format!("설정 검증 실패: {e}"))?;
    Ok(cfg)
}

/// 실모델 `.fitq` 파일 최소 크기 기준(16 MiB). 이 미만은 단위 테스트용 합성 파일로 간주한다.
const REAL_FITQ_MIN_BYTES: u64 = 16 * 1024 * 1024;

fn missing_tokenizer_error(dir: &Path) -> String {
    format!(
        "모델 디렉토리({})에서 tokenizer.json 또는 tiktoken.model을 찾을 수 없습니다. \
         --tokenizer-path <경로> 옵션이나 DS_TOKENIZER_PATH 환경변수로 토크나이저 경로를 지정하세요.",
        dir.display()
    )
}

fn load_tokenizer_from_dir(dir: &Path) -> Result<Option<Tokenizer>, String> {
    let json_path = dir.join("tokenizer.json");
    if json_path.is_file() {
        return Tokenizer::from_file(&json_path)
            .map(Some)
            .map_err(|e| format!("토크나이저 로드 실패({}): {e}", json_path.display()));
    }
    let tiktoken_path = dir.join("tiktoken.model");
    if tiktoken_path.is_file() {
        return Tokenizer::from_tiktoken_dir(dir)
            .map(Some)
            .map_err(|e| format!("tiktoken 토크나이저 로드 실패({}): {e}", tiktoken_path.display()));
    }
    Ok(None)
}

fn load_tokenizer_from_explicit_path(path: &Path) -> Result<Tokenizer, String> {
    if path.is_dir() {
        return match load_tokenizer_from_dir(path)? {
            Some(tok) => Ok(tok),
            None => Err(missing_tokenizer_error(path)),
        };
    }
    if path.is_file() {
        let is_tiktoken = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("tiktoken.model"))
            || path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("model") || e.eq_ignore_ascii_case("tiktoken"));
        return if is_tiktoken {
            Tokenizer::from_tiktoken_file(path)
                .map_err(|e| format!("tiktoken 토크나이저 로드 실패({}): {e}", path.display()))
        } else {
            Tokenizer::from_file(path)
                .map_err(|e| format!("토크나이저 로드 실패({}): {e}", path.display()))
        };
    }
    Err(format!(
        "지정된 토크나이저 경로를 찾을 수 없습니다: {}",
        path.display()
    ))
}

fn load_tokenizer(cfg: &EngineConfig, tokenizer_override: Option<&str>) -> Result<Tokenizer, String> {
    // 1. CLI --tokenizer-path / DS_TOKENIZER_PATH 명시 우선
    if let Some(raw) = tokenizer_override.map(str::trim).filter(|s| !s.is_empty()) {
        return load_tokenizer_from_explicit_path(Path::new(raw));
    }
    match &cfg.model_path {
        Some(p) => {
            let path = Path::new(p);
            // 2~4. FITQ 2.0 모델 디렉토리: tokenizer.json -> tiktoken.model -> 명확한 에러
            if let Some(v2_dir) = ds_models::models::resolve_fitq2_dir(path) {
                return match load_tokenizer_from_dir(&v2_dir)? {
                    Some(tok) => Ok(tok),
                    None => Err(missing_tokenizer_error(&v2_dir)),
                };
            }
            // FITQ 1.0 모델(.fitq 파일 또는 model.fitq 디렉토리)
            if let Some(fitq_file) = resolve_fitq_file_path(path, "model.fitq") {
                let dir = ds_core::paths::parent_or_cwd(&fitq_file).unwrap_or(path);
                if let Some(tok) = load_tokenizer_from_dir(dir)? {
                    return Ok(tok);
                }
                let size = std::fs::metadata(&fitq_file).map(|m| m.len()).unwrap_or(0);
                if size >= REAL_FITQ_MIN_BYTES {
                    return Err(missing_tokenizer_error(dir));
                }
                return Tokenizer::from_json_str(BUILTIN_TOKENIZER_JSON)
                    .map_err(|e| format!("내장 토크나이저 초기화 실패: {e}"));
            }
            // 일반 모델 디렉토리 / 토크나이저 파일
            load_tokenizer_from_explicit_path(path)
        }
        None => Tokenizer::from_json_str(BUILTIN_TOKENIZER_JSON)
            .map_err(|e| format!("내장 토크나이저 초기화 실패: {e}")),
    }
}

fn load_engine(
    cfg: &EngineConfig,
    kind: ModelKind,
    drafter_path: Option<&str>,
    tokenizer_override: Option<&str>,
    require_gpu: bool,
) -> Result<(InferenceEngine, Tokenizer), String> {
    let fitq2_target_dir = cfg
        .model_path
        .as_deref()
        .and_then(|raw| ds_models::models::resolve_fitq2_dir(Path::new(raw)));
    let qwen4_pp = kind == ModelKind::Qwen4
        && ds_cuda::parse_pp_devices(std::env::var("DS_PP_DEVICES").ok().as_deref())?.is_some();
    if qwen4_pp && fitq2_target_dir.is_none() {
        return Err("Qwen4 DS_PP_DEVICES 2장은 FITQ 2.0(fitq_manifest.json) 팩 전용입니다".into());
    }
    let fitq_target_path = if fitq2_target_dir.is_some() {
        None
    } else {
        cfg.model_path
            .as_deref()
            .and_then(|raw| resolve_fitq_file_path(Path::new(raw), "model.fitq"))
    };
    let tokenizer = load_tokenizer(cfg, tokenizer_override)?;
    let pack = PackHeader {
        magic: *b"FITQFILE",
        format_version: 1,
        arch: kind.arch_id().to_string(),
        sha256: [0u8; 32],
    };
    let runtime = RuntimeConfig {
        max_context: u32::try_from(cfg.max_context)
            .map_err(|_| "max_context가 u32 범위를 초과".to_string())?,
        kv_resident: u32::try_from(cfg.kv_resident)
            .map_err(|_| "kv_resident가 u32 범위를 초과".to_string())?,
    };
    let engine_tokenizer = tokenizer.clone();
    let mut engine = InferenceEngine::load(kind, &pack, runtime, tokenizer)
        .map_err(|e| format!("추론 엔진 로드 실패: {e}"))?;
    engine.set_max_new_tokens(env_positive_usize("DS_DEFAULT_MAX_TOKENS", 8192));
    if kind == ModelKind::Qwen4 {
        if let Some(path) = cfg.model_path.as_deref().map(Path::new) {
            let drafter_path = drafter_path
                .map(str::to_string)
                .or_else(|| std::env::var("DS_DRAFTER_PATH").ok())
                .filter(|s| !s.trim().is_empty());
            let drafter_path = drafter_path.as_deref().map(Path::new);
            match engine.load_qwen4_weights(path, drafter_path) {
                Ok(()) => {
                    let info = engine.qwen4_runtime_info();
                    eprintln!(
                        "Qwen4 GPU 가중치 적재 완료: {} B (ctx={}, spec={}, adaptive={}, ko_alpha={})",
                        engine.vram_weights_bytes(),
                        info.as_ref().map(|i| i.ctx).unwrap_or(0),
                        info.as_ref().is_some_and(|i| i.spec_decode),
                        info.as_ref().is_some_and(|i| i.adaptive_spec),
                        info.as_ref().map(|i| i.ko_gate_alpha).unwrap_or(0.0),
                    );
                }
                Err(err) => {
                    if qwen4_pp {
                        return Err(format!("Qwen4 DS_PP_DEVICES 2장 적재 실패: {err}"));
                    }
                    if require_gpu {
                        return Err(format!("--require-gpu: Qwen4 GPU 적재 실패: {err}"));
                    }
                    eprintln!(
                        "Qwen4 GPU 적재 실패: {err} — 안전하게 cpu_sim 백엔드로 폴백합니다"
                    );
                    engine.record_gpu_error(format!("Qwen4 GPU 적재 실패: {err}"));
                }
            }
        }
    }
    if kind == ModelKind::Hy41 {
        if let Some(path) = cfg.model_path.as_deref().map(Path::new) {
            let spec_decode = match std::env::var("DS_SPEC_DECODE") {
                Ok(v) => !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no"
                ),
                Err(_) => true,
            };
            match engine.load_hy41_weights(path, spec_decode) {
                Ok(()) => {
                    if let Some(v2_dir) = fitq2_target_dir.as_deref() {
                        let manifest_path = v2_dir.join("fitq_manifest.json");
                        let parsed = std::fs::read(&manifest_path)
                            .map_err(|e| format!("fitq_manifest.json 읽기 실패: {e}"))
                            .and_then(|bytes| {
                                serde_json::from_slice::<Value>(&bytes)
                                    .map_err(|e| format!("fitq_manifest.json JSON 오류: {e}"))
                            })
                            .and_then(|val| {
                                ds_core::fitq2_pack::Fitq2Manifest::parse(&val)
                                    .map_err(|e| e.to_string())
                            });
                        match parsed {
                            Ok(manifest) => {
                                let total_bytes =
                                    manifest.shards.iter().map(|s| s.bytes).sum::<u64>();
                                engine = engine.with_pack_info(LoadedPackInfo {
                                    format: "fitq2",
                                    format_version: ds_core::fitq2_pack::CONTAINER_VERSION,
                                    tensor_count: manifest.tensors.len(),
                                    total_bytes,
                                });
                            }
                            Err(err) => {
                                eprintln!("Hy41 fitq_manifest.json 요약 실패(무시): {err}");
                            }
                        }
                    }
                    eprintln!(
                        "Hy41 GPU 가중치 적재 완료: {} B (ctx={}, spec={}, engram={})",
                        engine.vram_weights_bytes(),
                        engine.hy41_context_cap().unwrap_or(0),
                        engine.spec_decode_active(),
                        engine.hy41_engram_enabled(),
                    );
                }
                Err(err) => {
                    if require_gpu || !hy41_cpu_sim_allowed() {
                        return Err(format!(
                            "Hy41 GPU 적재 실패(require-gpu 기본, cpu_sim 폴백은 DS_HY41_ALLOW_CPU_SIM=1로만 허용): {err}"
                        ));
                    }
                    eprintln!(
                        "Hy41 GPU 적재 실패: {err} — 안전하게 cpu_sim 백엔드로 폴백합니다"
                    );
                    engine.record_gpu_error(format!("Hy41 GPU 적재 실패: {err}"));
                }
            }
        }
    }
    if require_gpu && engine.backend() != ExecutionBackend::CudaSm86 {
        return Err(format!(
            "--require-gpu: CUDA sm_86 백엔드를 사용할 수 없음: {}",
            engine
                .gpu_init_error()
                .unwrap_or("모델 종류가 CUDA 경로를 지원하지 않음")
        ));
    }
    if let Some(v2_dir) = fitq2_target_dir.as_deref() {
        if kind == ModelKind::Muse && engine.backend() == ExecutionBackend::CudaSm86 {
            let target = Arc::new(
                ds_core::fitq2_pack::Fitq2Pack::open(v2_dir)
                    .map_err(|e| format!("FITQ2 타깃 열기 실패({}): {e}", v2_dir.display()))?,
            );
            engine = engine.with_pack_info(LoadedPackInfo::from_fitq2(&target));
            let drafter_path = drafter_path
                .map(str::to_string)
                .or_else(|| std::env::var("DS_DRAFTER_PATH").ok())
                .filter(|s| !s.trim().is_empty());
            let mut drafter_v1 = None;
            let drafter = match drafter_path {
                Some(dp) => {
                    let dp_path = Path::new(&dp);
                    match ds_models::models::resolve_fitq2_dir(dp_path) {
                        Some(resolved) => Some(Arc::new(
                            ds_core::fitq2_pack::Fitq2Pack::open(&resolved).map_err(|e| {
                                format!("FITQ2 드래프터 열기 실패({}): {e}", resolved.display())
                            })?,
                        )),
                        None => {
                            // 크로스 페어링: FITQ 1.0 DFlash2 드래프터(`drafter.fitq`)를 FITQ 2.0 본체에 연결.
                            let f1 = ds_models::models::resolve_fitq1_file(dp_path, "drafter.fitq")
                                .ok_or_else(|| format!("드래프터 경로 형식 인식 실패: {dp}"))?;
                            drafter_v1 = Some(ds_core::FitqFile::open(&f1).map_err(|e| {
                                format!("FITQ1 드래프터 열기 실패({}): {e}", f1.display())
                            })?);
                            eprintln!("FITQ2 본체 + FITQ1 드래프터 크로스 페어링: {}", f1.display());
                            None
                        }
                    }
                }
                None => None,
            };
            match engine.load_muse_fitq2_weights(target, drafter, drafter_v1) {
                Ok(()) => {
                    eprintln!(
                        "FITQ2 가중치 VRAM 업로드 완료(fitq_manifest.json): {} B",
                        engine.vram_weights_bytes()
                    );
                    if let Err(err) = engine.warmup_gpu_decode() {
                        eprintln!("FITQ2 GPU 워밍업 경고(무시하고 계속): {err}");
                    }
                    let vision_path = std::env::var("DS_VISION_PATH")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                        .map(std::path::PathBuf::from)
                        .or_else(|| {
                            let p = v2_dir.join("vision.safetensors");
                            p.is_file().then_some(p)
                        })
                        .or_else(|| ds_models::models::fitq2_vision_shard(v2_dir));
                    if let Some(vp) = vision_path {
                        match engine.load_vision(&vp) {
                            Ok(()) => eprintln!(
                                "비전 활성화: {} (max_tokens={})",
                                vp.display(),
                                engine.vision_max_tokens().unwrap_or(0)
                            ),
                            Err(err) => eprintln!("비전 로드 실패(비활성화): {err}"),
                        }
                    }
                }
                Err(err) => {
                    if require_gpu {
                        return Err(format!("--require-gpu: FITQ2 가중치 적재 실패: {err}"));
                    }
                    eprintln!(
                        "FITQ2 가중치 적재 실패: {err} — 안전하게 cpu_sim 백엔드로 폴백합니다"
                    );
                    engine = engine.with_backend(ExecutionBackend::CpuSim);
                    engine.record_gpu_error(format!("FITQ2 가중치 적재 실패: {err}"));
                }
            }
        }
    } else if let Some(target_path) = fitq_target_path.as_deref() {
        if kind == ModelKind::Muse && engine.backend() == ExecutionBackend::CudaSm86 {
            let target = ds_core::FitqFile::open(target_path)
                .map_err(|e| format!("FITQ 타깃 열기 실패({}): {e}", target_path.display()))?;
            engine = engine.with_pack_info(LoadedPackInfo::from_fitq(&target));
            let drafter_path = drafter_path
                .map(str::to_string)
                .or_else(|| std::env::var("DS_DRAFTER_PATH").ok())
                .filter(|s| !s.trim().is_empty());
            let drafter = match drafter_path {
                Some(dp) => {
                    let resolved = resolve_fitq_file_path(Path::new(&dp), "drafter.fitq")
                        .unwrap_or_else(|| std::path::PathBuf::from(&dp));
                    Some(
                        ds_core::FitqFile::open(&resolved)
                            .map_err(|e| format!("FITQ 드래프터 열기 실패({}): {e}", resolved.display()))?,
                    )
                }
                None => None,
            };
            match engine.load_muse_fitq_weights(target, drafter) {
                Ok(()) => {
                    eprintln!(
                        "FITQ 가중치 VRAM 업로드 완료(.fitq): {} B",
                        engine.vram_weights_bytes()
                    );
                    if let Err(err) = engine.warmup_gpu_decode() {
                        eprintln!("FITQ GPU 워밍업 경고(무시하고 계속): {err}");
                    }
                    // 비전: DS_VISION_PATH 또는 모델 디렉터리의 vision.safetensors 자동 탐색.
                    // 없으면 비전 비활성화(텍스트 전용 100% 호환).
                    let vision_path = std::env::var("DS_VISION_PATH")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                        .map(std::path::PathBuf::from)
                        .or_else(|| {
                            ds_core::paths::parent_or_cwd(target_path)
                                .map(|d| d.join("vision.safetensors"))
                                .filter(|p| p.is_file())
                        });
                    if let Some(vp) = vision_path {
                        match engine.load_vision(&vp) {
                            Ok(()) => eprintln!(
                                "비전 활성화: {} (max_tokens={})",
                                vp.display(),
                                engine.vision_max_tokens().unwrap_or(0)
                            ),
                            Err(err) => eprintln!("비전 로드 실패(비활성화): {err}"),
                        }
                    }
                }
                Err(err) => {
                    if require_gpu {
                        return Err(format!("--require-gpu: FITQ 가중치 적재 실패: {err}"));
                    }
                    eprintln!(
                        "FITQ 가중치 적재 실패: {err} — 안전하게 cpu_sim 백엔드로 폴백합니다"
                    );
                    engine = engine.with_backend(ExecutionBackend::CpuSim);
                    engine.record_gpu_error(format!("FITQ 가중치 적재 실패: {err}"));
                }
            }
        }
    }
    Ok((engine, engine_tokenizer))
}

/// 24 GB에서 대형 FITQ2 Muse(텍스트 상주 > 18 GiB, 예: 6bit K6 20.1 GiB)는 기본 프리필 스크래치(4096행
/// 1.47 GB)·Near KV 65536셀을 다 올리면 피크가 23.2 GiB를 넘으므로, 사용자 미지정 시 2048행·32768셀로 낮춘다.
fn apply_heavy_fitq2_muse_defaults(model_path: Option<&str>) {
    const HEAVY_RESIDENT_BYTES: u64 = 18 << 30;
    let Some(dir) = model_path.and_then(|p| ds_models::models::resolve_fitq2_dir(Path::new(p))) else {
        return;
    };
    let Some(resident) = ds_models::models::fitq2_muse_resident_bytes(&dir) else {
        return;
    };
    if resident <= HEAVY_RESIDENT_BYTES || std::env::var("DS_VRAM_BUDGET_MIB").is_ok() {
        return;
    }
    let max_ctx = std::env::var("DS_MAX_CONTEXT")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(u32::MAX);
    let defaults = [
        ("DS_FITQ_PREFILL_ROWS", "2048".to_string()),
        ("DS_KV_RESIDENT", 32_768u32.min(max_ctx).to_string()),
    ];
    for (key, val) in defaults {
        if std::env::var(key).is_err() {
            eprintln!("[fitq2-heavy] 텍스트 상주 {:.1} GiB → {key}={val}", resident as f64 / (1u64 << 30) as f64);
            // 서버 기동 초기(다른 스레드 생성 전)에만 호출된다(gpu_profile과 같은 방식).
            std::env::set_var(key, val);
        }
    }
}

const USAGE: &str = "사용법: ds-server [--config <toml>] [--bind <addr>] [--model-kind muse|qwen4|hy41] [--model <path>] [--model-path <path>] [--drafter-path <path>] [--tokenizer-path <path>] [--lego-kv on|off] [--require-gpu]
  --tokenizer-path (또는 DS_TOKENIZER_PATH): tokenizer.json 또는 tiktoken.model 파일/디렉토리 경로 명시
  --require-gpu (또는 DS_REQUIRE_GPU=1|true|on): CUDA sm_86 초기화/가중치 적재 실패 시 cpu_sim 폴백 없이 즉시 종료(exit 1)
  Hy41은 require-gpu가 기본이며 DS_HY41_ALLOW_CPU_SIM=1일 때만 cpu_sim 폴백을 허용";

fn auto_enable_muse_spec(kind: ModelKind, drafter: Option<&str>, explicit: bool, pp: Option<&str>) -> bool {
    kind == ModelKind::Muse
        && !explicit
        && drafter.is_some_and(|path| !path.trim().is_empty())
        && !pp.is_some_and(|devices| devices.contains(','))
}

fn main() {
    // C4-P26-1: GPU 워커·스케줄러 스레드 패닉 → 카운터 기록 후 exit(2)(HTTP 스레드 패닉은 격리 유지).
    watchdog::install_worker_panic_hook();
    let cli = match parse_cli_args(std::env::args().skip(1)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
    };
    if cli.help {
        println!("{USAGE}");
        return;
    }
    // 모델 종류를 먼저 확정한다(FITQ 헤더 기반). Muse 전용 gpu_profile은 Muse일 때만 적용해
    // Qwen4 기동 시 Muse 전용 환경변수(DS_KV_RESIDENT/DS_DDTREE 등) 주입과 로그 혼선을 막는다.
    let preview_cfg = match resolve_config(&cli) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let kind = match cli.model_kind.as_deref() {
        Some(raw) => match parse_model_kind(raw) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2);
            }
        },
        None => detect_model_kind(preview_cfg.model_path.as_deref()),
    };
    if kind == ModelKind::Hy41 {
        apply_hy41_production_defaults(preview_cfg.model_path.as_deref());
    }
    let cfg = if kind == ModelKind::Muse {
        apply_heavy_fitq2_muse_defaults(preview_cfg.model_path.as_deref());
        let _ = ds_cuda::gpu_profile::apply_from_env();
        match resolve_config(&cli) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2);
            }
        }
    } else {
        preview_cfg
    };
    let drafter_override = cli
        .drafter_path
        .as_deref()
        .map(str::to_string)
        .or_else(|| std::env::var("DS_DRAFTER_PATH").ok())
        .map(|p| ds_core::paths::expand_tilde(&p));
    // CUDA 적재와 디코드가 같은 토글을 읽도록 런타임 스레드 생성 전에 한 번만 적용한다.
    if auto_enable_muse_spec(
        kind,
        drafter_override.as_deref(),
        std::env::var_os("DS_SPEC_DECODE").is_some(),
        std::env::var("DS_PP_DEVICES").ok().as_deref(),
    ) {
        std::env::set_var("DS_SPEC_DECODE", "1");
    }
    serve(cfg, kind, cli, drafter_override);
}

#[tokio::main]
async fn serve(cfg: EngineConfig, kind: ModelKind, cli: CliArgs, drafter_override: Option<String>) {
    let lego_on = cfg.lego_kv_exact || cfg.lego_kv_approx;
    let tokenizer_override = cli
        .tokenizer_path
        .as_deref()
        .map(str::to_string)
        .or_else(|| std::env::var("DS_TOKENIZER_PATH").ok())
        .map(|p| ds_core::paths::expand_tilde(&p));
    let (engine, tokenizer) = match load_engine(
        &cfg,
        kind,
        drafter_override.as_deref(),
        tokenizer_override.as_deref(),
        require_gpu_enabled(&cli),
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    // 기존 Hy41·Muse 다중 슬롯에만 프리필 시간 보정을 적용한다.
    let scale_timeout = engine.hy41_context_cap().is_some() || engine.muse_slot_layout().is_some();
    let guards = GuardConfig::from_env_with_cap(engine.serving_context_cap(), cfg.max_prompt_tokens, scale_timeout);
    if kind == ModelKind::Muse {
        if let Some(msg) = far_prefill_warning(
            engine.muse_near_cells().map_or(cfg.kv_resident, |n| n as usize),
            guards.max_prompt_tokens,
            std::env::var("DS_FA2_SPARSE_TOPK").ok().as_deref(),
        ) {
            eprintln!("{msg}");
        }
    }
    let skip_warmup = std::env::var("DS_SKIP_WARMUP").ok().as_deref() == Some("1");
    let addr = cfg.bind_addr.clone();
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("주소 바인딩 실패");
    eprintln!(
        "DS_SM86 server listening on http://{addr} (model={}, kind={}, lego={}, max_queue={}, max_prompt_tokens={}, timeout={}s, skip_warmup={})",
        model_id_for(kind),
        kind.arch_id(),
        if lego_on { "on" } else { "off" },
        guards.max_queue_depth,
        guards.max_prompt_tokens,
        guards.request_timeout.as_secs(),
        skip_warmup
    );
    let state = AppState::with_tokenizer(engine, tokenizer, kind, cfg, lego_on, guards);
    let warm_state = state.clone();
    tokio::spawn(async move {
        run_warmup(warm_state, skip_warmup).await;
    });
    axum::serve(listener, app(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("서버 실행 실패");
}

/// 짧은 워밍업 스모크 테스트(1토큰 추론) 통과 후에만 ready=true로 전환한다.
async fn run_warmup(state: AppState, skip: bool) {
    if skip {
        state.mark_ready();
        eprintln!("DS_SKIP_WARMUP=1 — 워밍업 생략, 즉시 ready=true");
        return;
    }
    let permit = match state.infer_sem.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => return,
    };
    let inner = state.inner.clone();
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        if inner.scheduler.is_some() {
            // C4 다중 슬롯: 워밍업도 스케줄러 경유(슬롯 상태를 단독 경로가 건드리지 않게).
            return inner
                .run_completion_sync(&[ChatMessage::user("hi")], Some(1), SamplerConfig::greedy(), default_reasoning_effort(), (1.0, 0.0))
                .map(|_| ())
                .map_err(|(_, e)| e);
        }
        let allow_approx = inner.lego_on && inner.cfg.lego_kv_approx;
        let mut engine = inner
            .engine
            .lock()
            .map_err(|_| "추론 엔진 잠금 실패".to_string())?;
        let prev = engine.max_new_tokens();
        engine.set_max_new_tokens(1);
        let res = engine.run_completion(
            &[ChatMessage::user("hi")],
            SamplerConfig::greedy(),
            allow_approx,
        );
        engine.set_max_new_tokens(prev);
        res.map(|_| ()).map_err(|e| e.to_string())
    })
    .await;
    match result {
        Ok(Ok(())) => {
            state.mark_ready();
            eprintln!("워밍업 완료 — /health ready=true");
        }
        Ok(Err(e)) => eprintln!("워밍업 실패 — ready=false 유지: {e}"),
        Err(e) => eprintln!("워밍업 태스크 실패 — ready=false 유지: {e}"),
    }
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    #[test]
    fn 중단_문자열은_조각_경계를_넘어도_숨긴다() {
        assert_eq!(parse_stop(&json!({"stop":"중단"})).unwrap(), vec!["중단"]);
        assert_eq!(parse_stop(&json!({"stop":["3",null,"끝"]})).unwrap(), vec!["3", "끝"]);
        let mut filter = ContentStopFilter::new(vec!["중단".to_string()]);
        assert_eq!(filter.push("안녕 중"), "안녕 ");
        assert_eq!(filter.push("단 이후"), "");
        assert!(filter.hit);
    }

    #[test]
    fn 도구_요청과_역할을_해석한다() {
        let req = json!({"messages":[{"role":"developer","content":"지시"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","function":{"name":"날씨","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_1","content":"맑음"}],"tools":[{"type":"function","function":{"name":"날씨"}}]});
        let messages = parse_messages(&req, None).unwrap();
        assert_eq!(messages[0].role, Role::Developer);
        assert_eq!(messages[2].role, Role::Tool);
        assert_eq!(messages[1].tool_calls.len(), 1);
        assert_eq!(messages[0].tools.len(), 1);
        let mut none = req.clone(); none["tool_choice"] = json!("none");
        assert!(parse_messages(&none, None).unwrap()[0].tools.is_empty());
    }

    fn test_tokenizer() -> Tokenizer {
        Tokenizer::from_json_str(BUILTIN_TOKENIZER_JSON).expect("테스트 토크나이저")
    }

    fn test_engine_with_context(kind: ModelKind, max_context: u32) -> InferenceEngine {
        let pack = PackHeader {
            magic: *b"BASALTMF",
            format_version: 1,
            arch: kind.arch_id().to_string(),
            sha256: [0xAB; 32],
        };
        let cfg = RuntimeConfig {
            max_context,
            kv_resident: 64,
        };
        InferenceEngine::load(kind, &pack, cfg, test_tokenizer())
            .expect("테스트 엔진 로드")
            .with_max_new_tokens(4)
    }

    fn test_engine(kind: ModelKind) -> InferenceEngine {
        test_engine_with_context(kind, 128)
    }

    fn test_state_with_context(kind: ModelKind, max_context: u32) -> AppState {
        let mut cfg = EngineConfig::default();
        cfg.max_context = max_context as usize;
        cfg.kv_resident = 64;
        cfg.lego_kv_exact = true;
        cfg.lego_kv_approx = false;
        let state = AppState::with_tokenizer(
            test_engine_with_context(kind, max_context),
            test_tokenizer(),
            kind,
            cfg,
            true,
            GuardConfig::default(),
        );
        state.mark_ready();
        state
    }

    fn test_state(kind: ModelKind, lego_on: bool) -> AppState {
        let state = test_state_with_guards(kind, lego_on, GuardConfig::default());
        state.mark_ready();
        state
    }

    fn test_state_with_guards(
        kind: ModelKind,
        lego_on: bool,
        guards: GuardConfig,
    ) -> AppState {
        let mut cfg = EngineConfig::default();
        cfg.max_context = 128;
        cfg.kv_resident = 64;
        cfg.lego_kv_exact = lego_on;
        cfg.lego_kv_approx = false;
        AppState::with_tokenizer(
            test_engine(kind),
            test_tokenizer(),
            kind,
            cfg,
            lego_on,
            guards,
        )
    }

    async fn spawn_server_with_state(state: AppState) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("바인딩 실패");
        let addr = listener.local_addr().expect("주소 조회 실패");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app(state)).await;
        });
        addr
    }

    async fn spawn_server_with(kind: ModelKind, lego_on: bool) -> std::net::SocketAddr {
        spawn_server_with_state(test_state(kind, lego_on)).await
    }

    async fn spawn_server() -> std::net::SocketAddr {
        spawn_server_with(ModelKind::Muse, true).await
    }

    async fn request(addr: std::net::SocketAddr, raw: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.expect("연결 실패");
        stream
            .write_all(raw.as_bytes())
            .await
            .expect("요청 쓰기 실패");
        let mut buf = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(3), stream.read_to_end(&mut buf)).await;
        String::from_utf8_lossy(&buf).to_string()
    }

    fn get_req(path: &str) -> String {
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    }

    fn post_req(path: &str, body: &str) -> String {
        format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    #[test]
    fn 기본_토큰_요청값_처리() {
        for value in [json!(-1), json!(0), Value::Null] {
            assert_eq!(parse_max_tokens(&json!({"max_tokens": value})).unwrap(), None);
        }
        assert_eq!(parse_max_tokens(&json!({"max_completion_tokens": 10})).unwrap(), Some(10));
        assert!(parse_max_tokens(&json!({"max_tokens": -2})).is_err());
    }

    #[tokio::test]
    async fn cors_프리플라이트와_일반_응답() {
        let addr = spawn_server().await;
        let req = "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        let response = request(addr, req).await.to_ascii_lowercase();
        assert!(response.starts_with("http/1.1 204"));
        assert!(response.contains("access-control-allow-origin: *"));
        assert!(response.contains("access-control-allow-methods: get, post, options"));
        assert!(response.contains("access-control-allow-headers: *"));
        let response = request(addr, &get_req("/health")).await.to_ascii_lowercase();
        assert!(response.contains("access-control-allow-origin: *"));
    }

    #[tokio::test]
    async fn health_ok() {
        let addr = spawn_server().await;
        let res = request(addr, &get_req("/health")).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("\"status\":\"ok\""));
        assert!(res.contains("\"ready\":true"));
        assert!(res.contains("muse-glimmer-1.5"));
        assert!(res.contains("\"cublas\":false"));
        assert!(res.contains("\"fitq_version\":1"));
    }

    #[tokio::test]
    async fn health_exposes_default_single_slot_concurrency() {
        // DS_MAX_RUNNING 미지정 = 1: 스케줄러 없음 + 기존 세마포어(1) 단독 경로 + /health max_running·slot_ctx 노출.
        let addr = spawn_server().await;
        let res = request(addr, &get_req("/health")).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("\"max_running\":1"), "{res}");
        assert!(res.contains("\"slot_ctx\":"), "{res}");
        let state = test_state(ModelKind::Muse, false);
        assert!(state.inner.scheduler.is_none());
        assert_eq!(state.inner.max_running, 1);
        assert_eq!(state.infer_sem.available_permits(), 1);
    }

    #[tokio::test]
    async fn muse_health_uses_single_slot_plan_over_initial_config() {
        let mut state = test_state(ModelKind::Muse, false);
        let inner = Arc::get_mut(&mut state.inner).unwrap();
        // 테스트 엔진은 Near 64셀을 할당한다. 초기 설정만 절반으로 달리 둔다.
        inner.cfg.kv_resident = 32;
        let res = health(State(state)).await;
        let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["near_cap"], 64);
    }

    #[test]
    fn muse_spec_auto_requires_explicit_path_and_no_override_or_pp() {
        let path = Some("draft.fitq");
        assert!(auto_enable_muse_spec(ModelKind::Muse, path, false, None));
        assert!(!auto_enable_muse_spec(ModelKind::Muse, None, false, None));
        assert!(!auto_enable_muse_spec(ModelKind::Muse, Some(" "), false, None));
        assert!(!auto_enable_muse_spec(ModelKind::Muse, path, false, Some("0,1")));
        assert!(!auto_enable_muse_spec(ModelKind::Muse, path, true, None));
        for raw in ["0", "false", "off"] {
            assert!(!ds_models::spec_decode::spec_decode_enabled_from(Some(raw)));
        }
        for kind in [ModelKind::Qwen4, ModelKind::Hy41] {
            assert!(!auto_enable_muse_spec(kind, path, false, None));
        }
    }

    #[test]
    fn prompt_guard_tracks_loaded_context_and_toml_override() {
        let base = GuardConfig::default();
        let cap = Some(262_144);
        let long = GuardConfig::from_env_with_cap(cap, None, false);
        assert_eq!(long.max_prompt_tokens, 262_144);
        assert_eq!(long.request_timeout, base.request_timeout);
        let cfg = EngineConfig::from_toml_str("max_prompt_tokens = 65536").unwrap();
        let custom = GuardConfig::from_env_with_cap(cap, cfg.max_prompt_tokens, false);
        assert_eq!(custom.max_prompt_tokens, 65_536);
        assert_eq!(custom.clamp_to_cap(Some(4096), true, true).max_prompt_tokens, 4096);
        for kind in [ModelKind::Muse, ModelKind::Qwen4, ModelKind::Hy41] {
            let engine = test_engine(kind);
            assert_eq!(engine.serving_context_cap(), None);
            assert_eq!(base.clamp_to_cap(engine.serving_context_cap(), false, true).max_prompt_tokens, 32_768);
        }
    }

    #[tokio::test]
    async fn health_pp_field_is_null_on_single_gpu_and_object_on_pp() {
        // DS_PP_DEVICES 미지정(기본 1장): `pp: null`.
        let state = test_state(ModelKind::Muse, false);
        assert!(state.inner.pp.is_none());
        let res = health(State(state)).await;
        let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(v["pp"].is_null(), "{v}");
        // 2장 PP: 계약 필드 노출.
        let info = ds_models::engine::PpHealthInfo {
            devices: [0, 1],
            split_layer: 36,
            transport: "pinned",
            stage0_vram_bytes: 20 << 30,
            stage1_vram_bytes: 9 << 30,
            near_cells: 32_768,
        };
        let pp = pp_health_json(Some(&info));
        assert_eq!(pp["devices"], json!([0, 1]));
        assert_eq!(pp["split_layer"], 36);
        assert_eq!(pp["transport"], "pinned");
        assert_eq!(pp["stage0_vram_bytes"], 20u64 << 30);
        assert_eq!(pp["stage1_vram_bytes"], 9u64 << 30);
        assert_eq!(pp["near_cells"], 32_768);
    }

    #[tokio::test]
    async fn qwen4_health_reports_common_pp_fields() {
        let mut state = test_state(ModelKind::Qwen4, false);
        assert!(state.inner.pp.is_none());
        let info = ds_models::engine::PpHealthInfo {
            devices: [1, 0], split_layer: 28, transport: "peer",
            stage0_vram_bytes: 15 << 30, stage1_vram_bytes: 8 << 30, near_cells: 65536,
        };
        Arc::get_mut(&mut state.inner).unwrap().pp = Some(info);
        let res = health(State(state)).await;
        let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["pp"], json!({
            "devices": [1, 0], "split_layer": 28, "transport": "peer",
            "stage0_vram_bytes": 15u64 << 30, "stage1_vram_bytes": 8u64 << 30,
            "near_cells": 65536
        }));
    }

    #[tokio::test]
    async fn muse_health_uses_allocated_slot_layout() {
        let mut state = test_state(ModelKind::Muse, false);
        let inner = Arc::get_mut(&mut state.inner).unwrap();
        inner.muse_layout = Some(ds_cuda::muse_slots::MuseSlotLayout { n_slots: 4, near_cap: 131072, slot_ctx: 1048576 });
        inner.max_running = 4;
        let res = health(State(state)).await;
        let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["max_running"], 4);
        assert_eq!(v["near_cap"], 131072);
        assert_eq!(v["slot_ctx"], 1048576);
        assert_eq!(v["ctx"], v["slot_ctx"]);
    }

    #[tokio::test]
    async fn health_and_detect_model_kind_support_fitq2_manifests() {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir_q = std::env::temp_dir().join(format!("ds_srv_v2_q_{}_{ns}", std::process::id()));
        let dir_m = std::env::temp_dir().join(format!("ds_srv_v2_m_{}_{ns}", std::process::id()));
        std::fs::create_dir_all(&dir_q).unwrap();
        std::fs::create_dir_all(&dir_m).unwrap();
        let write_m = |dir: &Path, mt: &str| {
            let zero_sha = "0000000000000000000000000000000000000000000000000000000000000000";
            let mut tensors = serde_json::Map::new();
            tensors.insert(
                "model.norm.weight".to_string(),
                json!({
                    "kind": "exact",
                    "layer": -1,
                    "dtype": "BF16",
                    "parts": { "data": "model.norm.weight" },
                    "role": "norm",
                    "shape": [16],
                    "shard": 0
                }),
            );
            let mut sha_map = std::collections::BTreeMap::new();
            sha_map.insert("model.norm.weight".to_string(), zero_sha.to_string());
            let wsha = ds_core::fitq2_pack::compute_weights_sha256(&tensors, &sha_map).unwrap();
            let doc = json!({
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "meta": {
                    "snapshot": "2.0",
                    "partial": null,
                    "a8_block_size": 128,
                    "names": {
                        "layers": "model.layers.",
                        "embedding": "model.embed_tokens.weight",
                        "head": "lm_head.weight",
                        "experts": "mlp.experts."
                    },
                    "model": {
                        "model_type": mt,
                        "config_sha256": zero_sha
                    },
                    "shards": [
                        {
                            "file": "model-00001-of-00001.safetensors",
                            "bytes": 512,
                            "data_offset": 256,
                            "sha256": zero_sha
                        }
                    ],
                    "weights_sha256": wsha,
                    "signature": zero_sha,
                    "tensor_sha256": sha_map
                },
                "tensors": tensors
            });
            assert!(ds_core::fitq2_pack::Fitq2Manifest::parse(&doc).is_ok());
            std::fs::write(
                dir.join("fitq_manifest.json"),
                serde_json::to_vec(&doc).unwrap(),
            )
            .unwrap();
        };
        write_m(&dir_q, "qwen4_moe");
        write_m(&dir_m, "muse_glimmer");

        assert_eq!(detect_model_kind(dir_q.to_str()), ModelKind::Qwen4);
        assert_eq!(detect_model_kind(dir_m.to_str()), ModelKind::Muse);
        assert!(is_fitq_model_path(dir_m.to_str()));

        // /health에서 fitq_version=2 노출 확인
        let mut cfg = EngineConfig::default();
        cfg.max_context = 128;
        cfg.kv_resident = 64;
        cfg.model_path = Some(dir_m.to_string_lossy().into_owned());
        let engine = test_engine(ModelKind::Muse).with_pack_info(LoadedPackInfo {
            format: "fitq2",
            format_version: 2,
            tensor_count: 10,
            total_bytes: 8192,
        });
        let state = AppState::with_tokenizer(
            engine,
            test_tokenizer(),
            ModelKind::Muse,
            cfg,
            true,
            GuardConfig::default(),
        );
        state.mark_ready();
        let addr = spawn_server_with_state(state).await;
        let res = request(addr, &get_req("/health")).await;
        assert!(res.contains("\"fitq_version\":2"), "{res}");
        assert!(res.contains("\"pack_format\":\"fitq2\""), "{res}");
        assert!(res.contains("\"pack_format_version\":2"), "{res}");

        let _ = std::fs::remove_dir_all(&dir_q);
        let _ = std::fs::remove_dir_all(&dir_m);
    }

    #[tokio::test]
    async fn index_serves_offline_korean_ui() {
        let addr = spawn_server().await;
        let res = request(addr, &get_req("/")).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("text/html"));
        assert!(res.contains("DS_SM86"));
        assert!(res.contains("/admin/events"));
        assert!(!res.contains("https://"));
        assert!(!res.contains("http://"));
    }

    #[tokio::test]
    async fn models_and_metrics() {
        let addr = spawn_server().await;
        let models = request(addr, &get_req("/v1/models")).await;
        assert!(models.starts_with("HTTP/1.1 200"));
        assert!(models.contains("muse-glimmer-1.5"));
        let metrics = request(addr, &get_req("/metrics")).await;
        assert!(metrics.starts_with("HTTP/1.1 200"));
        assert!(metrics.contains("ds_sm86_up 1"));
        assert!(metrics.contains("ds_sm86_decode_tps"));
        assert!(metrics.contains("ds_sm86_cached_tokens_total"));
        assert!(metrics.contains("ds_sm86_cuda_graph_hits"));
        assert!(metrics.contains("ds_sm86_cuda_graph_captures"));
    }

    async fn assert_chat_and_messages(kind: ModelKind, model_id: &str) {
        let addr = spawn_server_with(kind, true).await;
        let body = format!(
            r#"{{"model":"{model_id}","messages":[{{"role":"user","content":"hi"}}],"stream":false}}"#
        );
        let res = request(addr, &post_req("/v1/chat/completions", &body)).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("chat.completion"));
        assert!(res.contains("xxxx"));
        assert!(res.contains("\"ds_sm86\""));
        assert!(res.contains("\"decode_toks\":4"));
        assert!(res.contains("\"prefill_toks\""));

        let stream_body = format!(
            r#"{{"model":"{model_id}","messages":[{{"role":"user","content":"hi"}}],"stream":true}}"#
        );
        let res = request(addr, &post_req("/v1/chat/completions", &stream_body)).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("text/event-stream"));
        assert!(!res.contains("event:"), "OpenAI SSE에 event 필드가 없어야 합니다: {res}");
        assert!(res.contains("data: [DONE]"));
        assert!(res.contains("chat.completion.chunk"));
        assert_eq!(res.matches("\"content\":\"x\"").count(), 4);
        assert!(res.contains("\"decode_toks\":4"));

        let body = format!(
            r#"{{"model":"{model_id}","max_tokens":64,"messages":[{{"role":"user","content":"hi"}}]}}"#
        );
        let res = request(addr, &post_req("/v1/messages", &body)).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("\"type\":\"message\""));
        assert!(res.contains("xxxx"));
        assert!(res.contains("\"decode_toks\":64"));
        assert!(res.contains("\"cache_read_input_tokens\""));

        let stream_body = format!(
            r#"{{"model":"{model_id}","max_tokens":64,"messages":[{{"role":"user","content":"hi"}}],"stream":true}}"#
        );
        let res = request(addr, &post_req("/v1/messages", &stream_body)).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("event: message_start"));
        assert!(res.contains("event: content_block_delta"));
        assert!(res.contains("event: message_stop"));

        let metrics = request(addr, &get_req("/metrics")).await;
        assert!(metrics.starts_with("HTTP/1.1 200"));
        assert!(metrics.contains("ds_sm86_requests_total 4"));
        // 기본 4토큰 2회 + max_tokens=64 2회 = 136토큰
        assert!(metrics.contains("ds_sm86_tokens_total 136"));
        let res = request(addr, &get_req("/")).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("DS_SM86"));
    }

    #[tokio::test]
    async fn muse_mode_chat_sse_messages_metrics_ui() {
        assert_chat_and_messages(ModelKind::Muse, "muse-glimmer-1.5").await;
    }

    #[tokio::test]
    async fn exact_cache_hit_reflected_in_second_response() {
        let addr = spawn_server().await;
        // greedy 완전 일치 재요청은 T=0 결정론을 위해 전체 재계산하므로 샘플링 모드로 확인한다.
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hello world, this is a longer prompt for the prefix cache reuse test"}],"stream":false,"temperature":0.7}"#;
        let first = request(addr, &post_req("/v1/chat/completions", body)).await;
        assert!(first.contains("\"cached_toks\":0"));
        let second = request(addr, &post_req("/v1/chat/completions", body)).await;
        assert!(!second.contains("\"cached_toks\":0"));
        let metrics = request(addr, &get_req("/metrics")).await;
        assert!(metrics.contains("ds_sm86_cached_tokens_total"));
        assert!(!metrics.contains("ds_sm86_cached_tokens_total 0\n"));
    }

    #[tokio::test]
    async fn weights_status_exposed_in_health_metrics_and_telemetry() {
        let addr = spawn_server().await;
        let health = request(addr, &get_req("/health")).await;
        assert!(health.contains("\"weights_loaded\":false"));
        assert!(health.contains("\"vram_weights_bytes\":0"));

        let metrics = request(addr, &get_req("/metrics")).await;
        assert!(metrics.contains("ds_sm86_weights_loaded 0"));
        assert!(metrics.contains("ds_sm86_vram_weights_bytes 0"));

        let state = test_state(ModelKind::Muse, true);
        let t = state.telemetry();
        assert_eq!(t["weights_loaded"], json!(false));
        assert_eq!(t["vram_weights_bytes"], json!(0));
        // 장치 전체 사용량은 CUDA 실측(없으면 null) — 하드코드 24 GiB 금지.
        assert!(t["vram_total_bytes"].is_null() || t["vram_total_bytes"].as_u64().unwrap() > 0);
        assert!(t["vram_used_bytes"].is_null() || t["vram_used_bytes"].is_u64());
        assert!(t.get("gpu_name").is_some() && t.get("gpu_error").is_some());
        assert!(t["vram_total_bytes"] != json!(24u64 * 1024 * 1024 * 1024) || t["gpu_name"].is_string());
    }

    #[test]
    fn ui_dom_ids_referenced_by_script_exist() {
        let html = include_str!("../../../ui/index.html");
        let (markup, script) = html.split_once("<script>").expect("script 블록");
        let mut defined: std::collections::HashSet<String> = std::collections::HashSet::new();
        // 정적 HTML id="..."
        for part in markup.split("id=\"").skip(1) {
            if let Some(end) = part.find('"') {
                defined.insert(part[..end].to_string());
            }
        }
        // 스크립트가 동적으로 만드는 샘플링 필드 id(`{ id: 'temperature', ...`).
        for part in script.split("{ id: '").skip(1) {
            if let Some(end) = part.find('\'') {
                defined.insert(part[..end].to_string());
            }
        }
        let mut referenced: Vec<String> = Vec::new();
        for needle in ["$('", "getElementById('"] {
            for part in script.split(needle).skip(1) {
                if let Some(end) = part.find('\'') {
                    referenced.push(part[..end].to_string());
                }
            }
        }
        assert!(referenced.len() > 30, "참조 ID 추출 실패: {}", referenced.len());
        let missing: Vec<&String> = referenced.iter().filter(|id| !defined.contains(*id)).collect();
        assert!(missing.is_empty(), "HTML에 없는 ID 참조: {missing:?}");
        for must in ["mode-normal", "mode-wide", "mode-collapsed", "m-meta", "vram-title"] {
            assert!(defined.contains(must), "{must} 없음");
        }
        assert!(!script.contains("24 * GiB"), "24 GiB 하드코드 금지");
    }

    #[test]
    fn ui_defaults_and_interaction_listeners_v212() {
        let html = include_str!("../../../ui/index.html");
        assert!(html.contains("v: 8192"), "Max Tokens 기본 8192 누락");
        assert!(html.contains("$('settings-toggle').addEventListener"), "설정 드로어 토글 리스너 누락");
        assert!(html.contains("$('reset-settings').addEventListener"), "설정 초기화 리스너 누락");
        assert!(html.contains("$('chips').addEventListener"), "추천 칩 리스너 누락");
        assert!(html.contains("$('jump').addEventListener"), "스크롤 점프 리스너 누락");
        assert!(html.contains("data-v=\"xhigh\""), "XHigh 버튼 누락");
        assert!(html.contains("finishReason === 'length'"), "length 종료 처리 누락");
        assert!(html.contains("길이 제한 도달 (max_tokens)"), "length 경고 배지 누락");
        assert!(html.contains("추론 도중 max_tokens 한도에 도달해"), "length 중단 안내 누락");
        assert!(html.contains("id=\"drawer\" hidden"), "설정 드로어 초기 닫힘 누락");
    }

    /// 컨텍스트 상한 단일화: Hy41 cap 하나가 프롬프트 가드·타임아웃을 정하고, 명시 env도 cap을 넘지 못한다.
    #[test]
    fn hy41_ctx_single_source_guard() {
        let base = GuardConfig::default();
        let g = base.clamp_to_cap(Some(131_072), false, false);
        assert_eq!(g.max_prompt_tokens, 131_072, "8K~128K 요청이 가드·엔진에서 같은 판정");
        assert_eq!(g.request_timeout, Duration::from_secs(180 + 328));
        let explicit = GuardConfig { max_prompt_tokens: 32_768, ..base };
        assert_eq!(explicit.clamp_to_cap(Some(131_072), true, false).max_prompt_tokens, 32_768);
        let too_big = GuardConfig { max_prompt_tokens: 200_000, ..base };
        assert_eq!(too_big.clamp_to_cap(Some(131_072), true, false).max_prompt_tokens, 131_072);
        let timeout = GuardConfig { request_timeout: Duration::from_secs(60), ..base };
        assert_eq!(timeout.clamp_to_cap(Some(131_072), false, true).request_timeout, Duration::from_secs(60));
        assert_eq!(base.clamp_to_cap(None, false, false), base, "Hy41 외 모델은 기존 가드 유지");
        assert_eq!(base.clamp_to_cap(Some(32_768), false, false).max_prompt_tokens, 32_768);
    }

    #[test]
    fn require_gpu_flag_and_env_parsing() {
        let cli = parse_cli_args(["--require-gpu".to_string(), "--bind=0.0.0.0:1".to_string()])
            .expect("파싱");
        assert!(cli.require_gpu);
        assert_eq!(cli.bind.as_deref(), Some("0.0.0.0:1"));
        assert!(!parse_cli_args(Vec::<String>::new()).unwrap().require_gpu);
        for on in ["1", "true", "ON", " True "] {
            assert!(parse_truthy(on), "{on}");
        }
        for off in ["0", "false", "off", "", "no2"] {
            assert!(!parse_truthy(off), "{off}");
        }
        assert!(USAGE.contains("--require-gpu") && USAGE.contains("DS_REQUIRE_GPU"));
    }

    #[test]
    fn fitq_load_failure_reports_not_ready_with_gpu_error() {
        let mut engine = test_engine(ModelKind::Muse);
        engine.record_gpu_error("FITQ 가중치 적재 실패: VRAM 예산 초과");
        let mut cfg = EngineConfig::default();
        cfg.model_path = Some("/models/muse.fitq".to_string());
        let state = AppState::with_tokenizer(
            engine, test_tokenizer(), ModelKind::Muse, cfg, true, GuardConfig::default(),
        );
        state.mark_ready();
        assert!(!state.is_ready(), "실모델 적재 실패 시 ready=false");
        let t = state.telemetry();
        assert_eq!(t["ready"], json!(false));
        assert_eq!(t["weights_loaded"], json!(false));
        assert!(t["gpu_error"].as_str().unwrap().contains("초과"));
    }

    #[tokio::test]
    async fn health_degraded_when_fitq_load_failed_but_mock_stays_ready() {
        let mut engine = test_engine(ModelKind::Muse);
        engine.record_gpu_error("FITQ 가중치 적재 실패: VRAM 예산 초과");
        let mut cfg = EngineConfig::default();
        cfg.model_path = Some("/models/muse.fitq".to_string());
        let state = AppState::with_tokenizer(
            engine, test_tokenizer(), ModelKind::Muse, cfg, true, GuardConfig::default(),
        );
        state.mark_ready();
        let addr = spawn_server_with_state(state).await;
        let health = request(addr, &get_req("/health")).await;
        assert!(health.starts_with("HTTP/1.1 503"), "{health}");
        assert!(health.contains("\"ready\":false"));
        assert!(health.contains("\"status\":\"degraded\""));
        assert!(health.contains("\"weights_loaded\":false"));
        assert!(health.contains("초과"));

        // 모델 경로 없는 순수 mock/cpu_sim은 기존대로 ready=true.
        let mut engine = test_engine(ModelKind::Muse);
        engine.record_gpu_error("임의 GPU 오류");
        let state = AppState::with_tokenizer(
            engine, test_tokenizer(), ModelKind::Muse, EngineConfig::default(), true, GuardConfig::default(),
        );
        state.mark_ready();
        assert!(state.is_ready());
    }

    #[tokio::test]
    async fn admin_events_emits_telemetry() {
        let addr = spawn_server().await;
        let mut stream = TcpStream::connect(addr).await.expect("연결 실패");
        stream
            .write_all(get_req("/admin/events").as_bytes())
            .await
            .expect("요청 실패");
        let mut buf = [0u8; 4096];
        let n = tokio::time::timeout(Duration::from_secs(3), stream.read(&mut buf))
            .await
            .expect("타임아웃")
            .expect("읽기 실패");
        let text = String::from_utf8_lossy(&buf[..n]);
        assert!(text.contains("text/event-stream"));
    }

    #[test]
    fn cli_parsing_and_validation() {
        let cli = parse_cli_args(
            [
                "--config",
                "ds.toml",
                "--bind",
                "127.0.0.1:9999",
                "--model-kind",
                "nano",
                "--model-path",
                "models/muse.basalt",
                "--lego-kv",
                "off",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("CLI 파싱");
        assert_eq!(cli.config.as_deref(), Some("ds.toml"));
        assert_eq!(cli.bind.as_deref(), Some("127.0.0.1:9999"));
        assert_eq!(cli.model_path.as_deref(), Some("models/muse.basalt"));
        assert_eq!(parse_model_kind("muse").unwrap(), ModelKind::Muse);
        assert_eq!(parse_model_kind("qwen4").unwrap(), ModelKind::Qwen4);
        assert_eq!(parse_model_kind("qwen4-moe").unwrap(), ModelKind::Qwen4);
        assert_eq!(parse_model_kind("qwen4-35b-a3b").unwrap(), ModelKind::Qwen4);
        assert_eq!(parse_model_kind("QWEN4").unwrap(), ModelKind::Qwen4);
        assert_eq!(model_id_for(ModelKind::Qwen4), "qwen4-35b-a3b");
        assert_eq!(
            chat_template_for(ModelKind::Qwen4, &test_tokenizer()),
            ds_core::ChatTemplate::ChatML
        );
        assert!(parse_model_kind("other").is_err());
        assert!(!parse_lego_flag("off").unwrap());
        assert!(parse_lego_flag("maybe").is_err());
        assert!(parse_cli_args(["--unknown".to_string()]).is_err());
        assert!(parse_cli_args(["--bind".to_string()]).is_err());
    }

    #[test]
    fn resolve_config_applies_cli_overrides_and_validates() {
        let cli = CliArgs {
            bind: Some("127.0.0.1:18096".into()),
            lego_kv: Some("off".into()),
            ..CliArgs::default()
        };
        let cfg = resolve_config(&cli).expect("설정 병합");
        assert_eq!(cfg.bind_addr, "127.0.0.1:18096");
        assert!(!cfg.lego_kv_exact);
        assert!(!cfg.lego_kv_approx);

        let bad = CliArgs {
            lego_kv: Some("off".into()),
            ..CliArgs::default()
        };
        let ok = resolve_config(&bad).expect("기본 설정");
        ok.validate().expect("유효 설정");
    }

    #[test]
    fn resolve_config_cli_model_path_overrides_toml() {
        let dir = std::env::temp_dir().join(format!(
            "ds_server_cfg_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("ds.toml");
        std::fs::write(&cfg_path, "model_path = \"toml.basalt\"\n").unwrap();
        let cli = CliArgs {
            config: Some(cfg_path.to_string_lossy().into_owned()),
            model_path: Some("cli.basalt".into()),
            ..CliArgs::default()
        };
        let cfg = resolve_config(&cli).expect("설정 병합");
        assert_eq!(cfg.model_path.as_deref(), Some("cli.basalt"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn health_and_metrics_expose_backend_model_path_and_pack_meta() {
        let mut cfg = EngineConfig::default();
        cfg.max_context = 128;
        cfg.kv_resident = 64;
        cfg.lego_kv_exact = true;
        cfg.model_path = Some("/models/muse.basalt".into());
        let engine = test_engine(ModelKind::Muse).with_pack_info(LoadedPackInfo {
            format: "basalt",
            format_version: 2,
            tensor_count: 3,
            total_bytes: 4096,
        });
        let expected_backend = backend_label(engine.backend());
        let state = AppState::new(engine, ModelKind::Muse, cfg, true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("바인딩 실패");
        let addr = listener.local_addr().expect("주소 조회 실패");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app(state)).await;
        });

        let health = request(addr, &get_req("/health")).await;
        assert!(health.contains("\"backend\":\""));
        assert!(health.contains(expected_backend));
        assert!(health.contains("\"model_path\":\"/models/muse.basalt\""));
        assert!(health.contains("\"pack_format\":\"basalt\""));
        assert!(health.contains("\"pack_format_version\":2"));
        assert!(health.contains("\"pack_tensors\":3"));

        let metrics = request(addr, &get_req("/metrics")).await;
        assert!(metrics.contains(&format!(
            "ds_sm86_backend_info{{backend=\"{expected_backend}\"}} 1"
        )));
        assert!(metrics.contains(
            "ds_sm86_model_path_info{path=\"/models/muse.basalt\"} 1"
        ));
        assert!(metrics.contains("ds_sm86_pack_format_version 2"));
        assert!(metrics.contains("ds_sm86_pack_tensors 3"));
        assert!(metrics.contains("ds_sm86_pack_total_bytes 4096"));
    }

    #[tokio::test]
    async fn health_is_503_until_warmup_completes_then_200() {
        let state = test_state_with_guards(ModelKind::Muse, true, GuardConfig::default());
        assert!(!state.is_ready());
        let addr = spawn_server_with_state(state.clone()).await;

        let before = request(addr, &get_req("/health")).await;
        assert!(before.starts_with("HTTP/1.1 503"), "before={before}");
        assert!(before.contains("\"ready\":false"));

        let metrics = request(addr, &get_req("/metrics")).await;
        assert!(metrics.contains("ds_sm86_ready 0"));

        run_warmup(state.clone(), false).await;
        assert!(state.is_ready());

        let after = request(addr, &get_req("/health")).await;
        assert!(after.starts_with("HTTP/1.1 200"), "after={after}");
        assert!(after.contains("\"ready\":true"));
        let metrics = request(addr, &get_req("/metrics")).await;
        assert!(metrics.contains("ds_sm86_ready 1"));

        let skipped = test_state_with_guards(ModelKind::Muse, true, GuardConfig::default());
        run_warmup(skipped.clone(), true).await;
        assert!(skipped.is_ready());
    }

    #[tokio::test]
    async fn prompt_token_limit_rejects_with_400_before_inference() {
        let base = test_state_with_guards(ModelKind::Muse, true, GuardConfig::default());
        let prompt_len = base
            .prompt_token_count(&[ChatMessage::user("hi")], ReasoningEffort::None)
            .expect("프롬프트 토큰 수");
        assert!(prompt_len > 0);

        let too_small = GuardConfig {
            max_prompt_tokens: prompt_len - 1,
            ..GuardConfig::default()
        };
        let state = test_state_with_guards(ModelKind::Muse, true, too_small);
        state.mark_ready();
        let addr = spawn_server_with_state(state).await;
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}]}"#;
        let res = request(addr, &post_req("/v1/chat/completions", body)).await;
        assert!(res.starts_with("HTTP/1.1 400"), "res={res}");
        assert!(res.contains("최대 허용치"));
        let res = request(addr, &post_req("/v1/messages", body)).await;
        assert!(res.starts_with("HTTP/1.1 400"), "res={res}");

        let exact = GuardConfig {
            max_prompt_tokens: prompt_len,
            ..GuardConfig::default()
        };
        let state = test_state_with_guards(ModelKind::Muse, true, exact);
        state.mark_ready();
        let addr = spawn_server_with_state(state).await;
        let res = request(addr, &post_req("/v1/chat/completions", body)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
    }

    #[tokio::test]
    async fn inference_is_serialized_until_permit_released() {
        let state = test_state_with_guards(ModelKind::Muse, true, GuardConfig::default());
        let addr = spawn_server_with_state(state.clone()).await;
        let held = state
            .infer_sem
            .clone()
            .acquire_owned()
            .await
            .expect("세마포어 획득");
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}]}"#;
        let raw = post_req("/v1/chat/completions", body);
        let mut handle = tokio::spawn(async move { request(addr, &raw).await });
        for _ in 0..100 {
            if state.waiting.load(Ordering::SeqCst) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(state.waiting.load(Ordering::SeqCst), 1);
        assert!(
            tokio::time::timeout(Duration::from_millis(150), &mut handle)
                .await
                .is_err(),
            "슬롯 대기 요청이 permit 해제 전에 완료되면 안 됩니다"
        );
        drop(held);
        let res = handle.await.expect("요청 태스크");
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
        assert_eq!(state.waiting.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn queue_depth_overflow_returns_429_and_waiter_completes_after_release() {
        let guards = GuardConfig {
            max_queue_depth: 1,
            request_timeout: Duration::from_secs(5),
            ..GuardConfig::default()
        };
        let state = test_state_with_guards(ModelKind::Muse, true, guards);
        let addr = spawn_server_with_state(state.clone()).await;
        let held = state
            .infer_sem
            .clone()
            .acquire_owned()
            .await
            .expect("세마포어 획득");
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}]}"#;
        let raw_a = post_req("/v1/chat/completions", body);
        let handle_a = tokio::spawn(async move { request(addr, &raw_a).await });
        for _ in 0..100 {
            if state.waiting.load(Ordering::SeqCst) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(state.waiting.load(Ordering::SeqCst), 1);

        let raw_b = post_req("/v1/chat/completions", body);
        let res_b = request(addr, &raw_b).await;
        assert!(res_b.starts_with("HTTP/1.1 429"), "res_b={res_b}");
        assert!(res_b.contains("대기열"));

        drop(held);
        let res_a = handle_a.await.expect("대기 요청 태스크");
        assert!(res_a.starts_with("HTTP/1.1 200"), "res_a={res_a}");
        assert_eq!(state.waiting.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn request_timeout_returns_504_and_releases_waiting_slot() {
        let guards = GuardConfig {
            max_queue_depth: 4,
            request_timeout: Duration::from_millis(120),
            ..GuardConfig::default()
        };
        let state = test_state_with_guards(ModelKind::Muse, true, guards);
        let addr = spawn_server_with_state(state.clone()).await;
        let held = state
            .infer_sem
            .clone()
            .acquire_owned()
            .await
            .expect("세마포어 획득");
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}]}"#;
        let res = request(addr, &post_req("/v1/chat/completions", body)).await;
        assert!(res.starts_with("HTTP/1.1 504"), "res={res}");
        assert_eq!(state.waiting.load(Ordering::SeqCst), 0);

        drop(held);
        let res = request(addr, &post_req("/v1/chat/completions", body)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
    }

    #[test]
    fn parse_sampler_config_defaults_to_greedy_and_parses_request_fields() {
        assert_eq!(
            parse_sampler_config(&json!({})).expect("기본 샘플러"),
            SamplerConfig::greedy()
        );
        assert_eq!(
            parse_sampler_config(&json!({"temperature": null, "top_p": null, "top_k": null, "min_p": null}))
                .expect("null 필드 기본값"),
            SamplerConfig::greedy()
        );

        let cfg = parse_sampler_config(&json!({
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05
        }))
        .expect("샘플링 파라미터 파싱");
        assert_eq!(cfg.temperature, 0.6);
        assert_eq!(cfg.top_p, 0.95);
        assert_eq!(cfg.top_k, 40);
        assert_eq!(cfg.min_p, 0.05);
        assert!(!cfg.is_greedy());

        // 일부 필드만 지정해도 나머지는 기존 greedy 기본값을 유지한다.
        let partial = parse_sampler_config(&json!({"temperature": 0.7})).expect("부분 지정");
        assert_eq!(partial.temperature, 0.7);
        assert_eq!(partial.top_p, 1.0);
        assert_eq!(partial.top_k, 0);
        assert_eq!(partial.min_p, 0.0);
        // min_p 경계값 0.0/1.0 허용.
        assert_eq!(
            parse_sampler_config(&json!({"min_p": 0.0})).unwrap().min_p,
            0.0
        );
        assert_eq!(
            parse_sampler_config(&json!({"min_p": 1.0})).unwrap().min_p,
            1.0
        );
    }

    #[test]
    fn sampler_seed_varies_only_for_unseeded_sampling() {
        let req = json!({"temperature": 0.6});
        let first = parse_sampler_config(&req).unwrap().seed;
        let second = parse_sampler_config(&req).unwrap().seed;
        assert_ne!(first, second);
        for seed in [0, 42, u64::MAX] {
            let req = json!({"temperature": 0.6, "seed": seed});
            assert_eq!(parse_sampler_config(&req).unwrap().seed, seed);
            assert_eq!(parse_sampler_config(&req).unwrap().seed, seed);
        }
        let greedy = json!({"temperature": 0.0, "seed": null});
        assert_eq!(parse_sampler_config(&greedy).unwrap(), SamplerConfig::greedy());
    }

    #[test]
    fn parse_sampler_config_rejects_invalid_or_out_of_range_fields() {
        for bad in [
            json!({"temperature": "0.6"}),
            json!({"temperature": true}),
            json!({"top_p": "0.9"}),
            json!({"seed": -1}),
            json!({"seed": 0.5}),
            json!({"seed": "42"}),
            json!({"seed": 18446744073709551616.0}),
            json!({"top_k": -1}),
            json!({"top_k": 1.5}),
            json!({"top_k": 4_294_967_296u64}),
            json!({"min_p": "0.5"}),
            json!({"min_p": true}),
            json!({"min_p": -0.01}),
            json!({"min_p": 1.01}),
        ] {
            assert!(
                parse_sampler_config(&bad).is_err(),
                "잘못된 요청이 허용됨: {bad}"
            );
        }
    }

    #[tokio::test]
    async fn chat_completions_wires_sampling_params_to_engine() {
        let state = test_state(ModelKind::Muse, true);
        let addr = spawn_server_with_state(state.clone()).await;
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0.6,"top_p":0.95,"top_k":40,"min_p":0.05}"#;
        let res = request(addr, &post_req("/v1/chat/completions", body)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
        let cfg = state.inner.engine.lock().expect("엔진 잠금").sampler().config;
        assert_eq!(cfg.temperature, 0.6);
        assert_eq!(cfg.top_p, 0.95);
        assert_eq!(cfg.top_k, 40);
        assert_eq!(cfg.min_p, 0.05);
        assert!(!cfg.is_greedy());

        // 샘플링 필드가 없는 요청은 기존 greedy 설정을 유지한다.
        let default_body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#;
        let default_state = test_state(ModelKind::Muse, true);
        let addr = spawn_server_with_state(default_state.clone()).await;
        let res = request(addr, &post_req("/v1/chat/completions", default_body)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
        assert_eq!(
            default_state
                .inner
                .engine
                .lock()
                .expect("엔진 잠금")
                .sampler()
                .config,
            SamplerConfig::greedy()
        );
    }

    #[tokio::test]
    async fn chat_completions_stream_emits_chunks_finish_and_done_in_order() {
        let addr = spawn_server_with_state(test_state(ModelKind::Muse, true)).await;
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
        let res = request(addr, &post_req("/v1/chat/completions", body)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
        assert!(res.contains("text/event-stream"));
        assert!(!res.contains("event:"));
        assert_eq!(res.matches("chat.completion.chunk").count(), 5);
        assert_eq!(res.matches("\"content\":\"x\"").count(), 4);
        assert_eq!(res.matches("\"finish_reason\":null").count(), 4);
        let finish_pos = res
            .find("\"finish_reason\":\"length\"")
            .expect("finish_reason 청크 누락");
        let done_pos = res.find("data: [DONE]").expect("[DONE] 누락");
        assert!(finish_pos < done_pos, "finish_reason 뒤에 [DONE]이어야 합니다");
        assert!(res.contains("\"decode_toks\":4"));
    }

    #[tokio::test]
    async fn 스트리밍_사용량은_요청한_경우에만_포함한다() {
        let addr = spawn_server().await;
        for (options, expected) in [("", false), (",\"stream_options\":{\"include_usage\":true}", true)] {
            let body = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"stream\":true{options}}}");
            let res = request(addr, &post_req("/v1/chat/completions", &body)).await;
            assert!(res.starts_with("HTTP/1.1 200"), "{res}");
            assert_eq!(res.contains("\"usage\":"), expected);
            assert!(!res.contains("event:"));
        }
    }

    #[tokio::test]
    async fn anthropic_messages_stream_emits_protocol_events_and_done() {
        let addr = spawn_server_with_state(test_state(ModelKind::Muse, true)).await;
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
        let res = request(addr, &post_req("/v1/messages", body)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
        assert!(res.contains("text/event-stream"));
        let positions: Vec<usize> = [
            "event: message_start",
            "event: content_block_start",
            "event: content_block_delta",
            "event: content_block_stop",
            "event: message_delta",
            "event: message_stop",
        ]
        .iter()
        .map(|needle| {
            res.find(needle)
                .unwrap_or_else(|| panic!("SSE 이벤트 누락: {needle}"))
        })
        .collect();
        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "SSE 이벤트 순서 오류: {positions:?}"
        );
        assert!(!res.contains("data: [DONE]"), "Anthropic SSE에는 [DONE]이 없어야 합니다: {res}");
        assert_eq!(res.matches("\"type\":\"text_delta\"").count(), 4);
        assert_eq!(res.matches("\"text\":\"x\"").count(), 4);
        assert!(res.contains("\"stop_reason\":\"max_tokens\""), "{res}");
        assert!(res.contains("\"cache_read_input_tokens\""));
    }

    #[test]
    fn parse_reasoning_effort_accepts_levels_and_enable_thinking() {
        assert_eq!(parse_reasoning_effort(&json!({})).unwrap(), ReasoningEffort::None);
        assert_eq!(
            parse_reasoning_effort(&json!({"reasoning_effort": "none"})).unwrap(),
            ReasoningEffort::None
        );
        for (raw, expected) in [
            ("low", ReasoningEffort::Low),
            ("medium", ReasoningEffort::Medium),
            ("high", ReasoningEffort::High),
            (" HIGH ", ReasoningEffort::High),
        ] {
            assert_eq!(
                parse_reasoning_effort(&json!({"reasoning_effort": raw})).unwrap(),
                expected
            );
        }
        assert_eq!(
            parse_reasoning_effort(&json!({"enable_thinking": true})).unwrap(),
            ReasoningEffort::Medium
        );
        assert_eq!(
            parse_reasoning_effort(&json!({"enable_thinking": false})).unwrap(),
            ReasoningEffort::None
        );
        assert_eq!(
            parse_reasoning_effort(&json!({"reasoning_effort": "high", "enable_thinking": true}))
                .unwrap(),
            ReasoningEffort::High
        );
    }

    #[test]
    fn parse_reasoning_effort_rejects_invalid_values() {
        for bad in [
            json!({"reasoning_effort": "extreme"}),
            json!({"reasoning_effort": ""}),
            json!({"reasoning_effort": 1}),
            json!({"reasoning_effort": true}),
            json!({"enable_thinking": "true"}),
            json!({"enable_thinking": 1}),
        ] {
            assert!(
                parse_reasoning_effort(&bad).is_err(),
                "잘못된 Reasoning 요청이 허용됨: {bad}"
            );
        }
    }

    #[test]
    fn reasoning_levels_render_native_glimmer_strength_without_fake_thought_instruction() {
        for (effort, strength) in [
            (ReasoningEffort::Low, 8),
            (ReasoningEffort::Medium, 32),
            (ReasoningEffort::High, 256),
        ] {
            let messages = vec![ChatMessage::system("기존 지침"), ChatMessage::user("hi")];
            let prompt = ChatTemplate::MuseGlimmer
                .format_with_reasoning(&messages, effort)
                .unwrap();
            assert!(prompt.contains(&format!("Reasoning strength: {strength}.")));
            assert!(!prompt.contains("<thought>"));
            assert!(prompt.ends_with("<|start|>assistant"));
        }

        let disabled = vec![ChatMessage::user("hi")];
        let prompt = ChatTemplate::MuseGlimmer
            .format_with_reasoning(&disabled, ReasoningEffort::None)
            .unwrap();
        assert!(prompt.contains("Reasoning strength: 8."));
        assert!(prompt.ends_with("<|start|>assistant"));
    }

    const PNG_1X1: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

    #[test]
    fn parse_content_keeps_text_image_order_and_inserts_one_placeholder() {
        let content = json!([
            {"type": "text", "text": "앞"},
            {"type": "image_url", "image_url": {"url": PNG_1X1}},
            {"type": "input_text", "text": "뒤"},
            {"type": "input_image", "image_url": PNG_1X1}
        ]);
        let (text, images) = parse_content(Some(&content), Some(1024), true).unwrap();
        assert_eq!(images.len(), 2);
        assert_eq!(text, "앞\u{E000}뒤\u{E000}");
        for img in &images {
            assert_eq!(img.width % 28, 0);
            assert_eq!(img.rgb.len(), img.width * img.height * 3);
        }
        // 템플릿 렌더링: 마커 → `<|patch|>` 1개씩, 이미지 없는 메시지는 마커 제거.
        let msg = ChatMessage::user(text.clone()).with_images(images.clone());
        let prompt = ChatTemplate::MuseGlimmer
            .format_with_reasoning(&[msg], ReasoningEffort::None)
            .unwrap();
        assert!(prompt.contains("앞<|patch|>뒤<|patch|><|eot|>"), "{prompt}");
        let plain = ChatTemplate::MuseGlimmer
            .format_with_reasoning(&[ChatMessage::user("a<|patch|>b")], ReasoningEffort::None)
            .unwrap();
        assert!(plain.contains("a< |patch|>b"));
        // 문자열 content는 기존 그대로.
        let (t, i) = parse_content(Some(&json!("hi")), None, true).unwrap();
        assert_eq!((t.as_str(), i.len()), ("hi", 0));
    }

    #[test]
    fn parse_content_without_vision_rejects_image_with_400() {
        let content = json!([{"type": "image_url", "image_url": {"url": PNG_1X1}}]);
        let err = parse_content(Some(&content), None, true).unwrap_err();
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
        // 텍스트 전용 배열은 비전 없이도 통과.
        let ok = json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]);
        assert_eq!(parse_content(Some(&ok), None, true).unwrap().0, "a b");
        let bad = json!([{"type": "image_url", "image_url": {"url": "http://x/y.png"}}]);
        assert_eq!(
            parse_content(Some(&bad), Some(1024), true).unwrap_err().status(),
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn parse_messages_preserves_assistant_reasoning_content() {
        let messages = parse_messages(&json!({
            "messages": [
                {"role": "user", "content": "질문"},
                {"role": "assistant", "content": "답변", "reasoning_content": "사고"},
                {"role": "user", "content": "후속"}
            ]
        }), None)
        .unwrap();
        assert_eq!(messages[1].content, "답변");
        assert_eq!(messages[1].reasoning_content.as_deref(), Some("사고"));
        let prompt = ChatTemplate::MuseGlimmer
            .format_with_reasoning(&messages, ReasoningEffort::High)
            .unwrap();
        assert!(prompt.contains(
            "<|start|>assistant to=self<|message|>사고<|eom|><|start|>assistant to=user<|message|>답변<|eot|>"
        ));
    }

    #[test]
    fn split_glimmer_output_separates_reasoning_and_answer() {
        let raw = concat!(
            " to=self<|message|>사고 과정<|eom|>",
            "<|start|>assistant to=user<|message|>최종 답변<|eot|>"
        );
        let (reasoning, content) = split_glimmer_output(raw, true);
        assert_eq!(reasoning, "사고 과정");
        assert_eq!(content, "최종 답변");

        let (reasoning, content) = split_glimmer_output("바로 답변<|eot|>", false);
        assert!(reasoning.is_empty());
        assert_eq!(content, "바로 답변");
    }

    #[tokio::test]
    async fn chat_completions_rejects_invalid_reasoning_fields_with_400() {
        let addr = spawn_server().await;
        for body in [
            r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"extreme"}"#,
            r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"reasoning_effort":2}"#,
            r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"enable_thinking":"yes"}"#,
        ] {
            let res = request(addr, &post_req("/v1/chat/completions", body)).await;
            assert!(res.starts_with("HTTP/1.1 400"), "body={body} res={res}");
        }

        let ok_body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"reasoning_effort":"high"}"#;
        let ok_addr = spawn_server_with_state(test_state_with_context(ModelKind::Muse, 2048)).await;
        let res = request(ok_addr, &post_req("/v1/chat/completions", ok_body)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
    }

    #[tokio::test]
    async fn anthropic_messages_wires_sampling_params_to_engine() {
        let state = test_state(ModelKind::Muse, true);
        let addr = spawn_server_with_state(state.clone()).await;
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0.3,"top_p":0.8,"top_k":5,"min_p":0.05}"#;
        let res = request(addr, &post_req("/v1/messages", body)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
        let cfg = state.inner.engine.lock().expect("엔진 잠금").sampler().config;
        assert_eq!(cfg.temperature, 0.3);
        assert_eq!(cfg.top_p, 0.8);
        assert_eq!(cfg.top_k, 5);
        assert_eq!(cfg.min_p, 0.05);
    }

    #[tokio::test]
    async fn sampling_min_p_out_of_range_returns_400() {
        let addr = spawn_server_with_state(test_state(ModelKind::Muse, true)).await;
        for body in [
            r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"min_p":-0.01}"#,
            r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"min_p":1.01}"#,
            r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"min_p":"0.05"}"#,
        ] {
            let res = request(addr, &post_req("/v1/chat/completions", body)).await;
            assert!(res.starts_with("HTTP/1.1 400"), "body={body} res={res}");
            let res = request(addr, &post_req("/v1/messages", body)).await;
            assert!(res.starts_with("HTTP/1.1 400"), "body={body} res={res}");
        }
    }

    #[test]
    fn far_prefill_warning_only_when_dense_prefill_exceeds_near() {
        let w = far_prefill_warning(32_768, 131_072, Some("0")).expect("경고");
        assert!(w.contains("DS_KV_RESIDENT=32768") && w.contains("891 tok/s"));
        assert!(far_prefill_warning(131_072, 131_072, Some("0")).is_none());
        assert!(far_prefill_warning(32_768, 131_072, Some("64")).is_none());
        assert!(far_prefill_warning(32_768, 131_072, None).is_none());
    }

    fn write_fake_fitq(path: &Path, header_json: &str) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FITQ");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header_json.as_bytes());
        std::fs::write(path, bytes).expect("가짜 FITQ 작성");
    }

    #[test]
    fn detect_model_kind_reads_fitq_header_regardless_of_dir_name() {
        let root = std::env::temp_dir().join(format!(
            "ds_sm86_detect_kind_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let generic_qwen = root.join("my-custom-llm");
        let misleading_muse = root.join("qwen4-alias-dir");
        std::fs::create_dir_all(&generic_qwen).unwrap();
        std::fs::create_dir_all(&misleading_muse).unwrap();

        let q_fitq = generic_qwen.join("model.fitq");
        write_fake_fitq(&q_fitq, r#"{"format":"FITQ","meta":{"model":{"model_type":"qwen4_moe"}}}"#);
        let m_fitq = misleading_muse.join("model.fitq");
        write_fake_fitq(&m_fitq, r#"{"format":"FITQ","meta":{"model":{"model_type":"muse_glimmer"}}}"#);

        // 폴더명에 qwen4가 없어도 헤더에서 Qwen4로 정확 분기
        assert_eq!(detect_model_kind(generic_qwen.to_str()), ModelKind::Qwen4);
        assert_eq!(detect_model_kind(q_fitq.to_str()), ModelKind::Qwen4);
        // 폴더명에 qwen4가 있어도 헤더가 muse_glimmer면 Muse로 정확 분기
        assert_eq!(detect_model_kind(misleading_muse.to_str()), ModelKind::Muse);
        assert_eq!(detect_model_kind(m_fitq.to_str()), ModelKind::Muse);
        // 디렉토리·파일 모두 FITQ 파일 경로 해석
        assert_eq!(resolve_fitq_file_path(&misleading_muse, "model.fitq"), Some(m_fitq.clone()));
        assert_eq!(resolve_fitq_file_path(&m_fitq, "model.fitq"), Some(m_fitq));
        assert!(is_fitq_model_path(misleading_muse.to_str()));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn health_reports_accurate_kv_dtype_and_prefix_cache_for_muse() {
        let addr = spawn_server_with_state(test_state(ModelKind::Muse, true)).await;
        let res = request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
        assert!(res.starts_with("HTTP/1.1 200"), "res={res}");
        let body: Value = serde_json::from_str(res.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(body["model_kind"], "Muse");
        assert_eq!(body["kv_dtype"], "int8");
        assert_eq!(body["prefix_cache"], true);
    }

    #[test]
    fn cli_parses_tokenizer_path_and_usage_documents_it() {
        let cli = parse_cli_args([
            "--tokenizer-path".to_string(),
            "/models/tok/tiktoken.model".to_string(),
        ])
        .expect("CLI 파싱");
        assert_eq!(
            cli.tokenizer_path.as_deref(),
            Some("/models/tok/tiktoken.model")
        );
        let cli_eq = parse_cli_args(["--tokenizer-path=/models/tok".to_string()]).expect("=");
        assert_eq!(cli_eq.tokenizer_path.as_deref(), Some("/models/tok"));
        assert!(USAGE.contains("--tokenizer-path") && USAGE.contains("DS_TOKENIZER_PATH"));
    }

    #[test]
    fn load_tokenizer_priority_and_no_silent_builtin_fallback_for_v2() {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("ds_srv_tok_prio_{}_{ns}", std::process::id()));
        let v2_empty = root.join("v2_empty");
        let v2_tik = root.join("v2_tik");
        let v2_both = root.join("v2_both");
        let override_dir = root.join("override");
        for d in [&v2_empty, &v2_tik, &v2_both, &override_dir] {
            std::fs::create_dir_all(d).unwrap();
        }
        // FITQ2 디렉토리 표식: fitq_manifest.json
        for d in [&v2_empty, &v2_tik, &v2_both] {
            std::fs::write(d.join("fitq_manifest.json"), "{}").unwrap();
        }

        // 1) model_path=None이면 기존 내장 토크나이저 폴백 유지
        let mut cfg = EngineConfig::default();
        assert!(load_tokenizer(&cfg, None).is_ok());

        // 2) FITQ2 모델 디렉토리에 tokenizer.json/tiktoken.model 둘 다 없으면 명확한 한국어 에러
        cfg.model_path = Some(v2_empty.to_string_lossy().into_owned());
        let err = load_tokenizer(&cfg, None).unwrap_err();
        assert!(
            err.contains("--tokenizer-path") && err.contains("DS_TOKENIZER_PATH"),
            "에러 메시지에 안내 누락: {err}"
        );

        // 3) FITQ2 모델 디렉토리에 tiktoken.model만 있으면 네이티브 로드 성공
        std::fs::write(v2_tik.join("tiktoken.model"), "YQ== 0\nYg== 1\nYWI= 2\n").unwrap();
        std::fs::write(
            v2_tik.join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{"3":{"content":"<|im_end|>","special":true}},"eos_token":"<|im_end|>"}"#,
        )
        .unwrap();
        cfg.model_path = Some(v2_tik.to_string_lossy().into_owned());
        let tok_tik = load_tokenizer(&cfg, None).expect("v2 tiktoken 네이티브 로드");
        assert_eq!(tok_tik.encode("ab<|im_end|>").unwrap(), vec![2, 3]);
        assert_eq!(tok_tik.eos_id(), Some(3));

        // 4) 둘 다 있으면 tokenizer.json 우선
        std::fs::write(v2_both.join("tiktoken.model"), "YQ== 0\n").unwrap();
        std::fs::write(
            v2_both.join("tokenizer.json"),
            r#"{"model":{"type":"BPE","vocab":{"a":10},"merges":[]}}"#,
        )
        .unwrap();
        cfg.model_path = Some(v2_both.to_string_lossy().into_owned());
        let tok_both = load_tokenizer(&cfg, None).expect("tokenizer.json 우선 로드");
        assert_eq!(tok_both.encode("a").unwrap(), vec![10]);

        // 5) --tokenizer-path / DS_TOKENIZER_PATH 명시 시 모델 디렉토리보다 최우선
        let ov_file = override_dir.join("tokenizer.json");
        std::fs::write(
            &ov_file,
            r#"{"model":{"type":"BPE","vocab":{"a":77},"merges":[]}}"#,
        )
        .unwrap();
        let tok_ov = load_tokenizer(&cfg, Some(ov_file.to_str().unwrap())).expect("명시 파일 우선");
        assert_eq!(tok_ov.encode("a").unwrap(), vec![77]);

        // tiktoken.model 파일 직접 지정도 지원
        let tok_ov_tik =
            load_tokenizer(&cfg, Some(v2_tik.join("tiktoken.model").to_str().unwrap()))
                .expect("tiktoken.model 파일 직접 지정");
        assert_eq!(tok_ov_tik.encode("ab").unwrap(), vec![2]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_proc_meminfo_handles_memavailable_fallback_and_malformed() {
        let with_avail = "MemTotal:       196608000 kB\nMemFree:        10000000 kB\nMemAvailable:   120000000 kB\n";
        let ram = parse_proc_meminfo(with_avail).expect("MemAvailable 파싱");
        assert_eq!(ram.total_bytes, 196_608_000 * 1024);
        assert_eq!(ram.used_bytes, (196_608_000 - 120_000_000) * 1024);

        let fallback = "MemTotal:       16384000 kB\nMemFree:        2000000 kB\nBuffers:        1000000 kB\nCached:         3000000 kB\n";
        let ram2 = parse_proc_meminfo(fallback).expect("fallback 파싱");
        assert_eq!(ram2.total_bytes, 16_384_000 * 1024);
        assert_eq!(ram2.used_bytes, (16_384_000 - 6_000_000) * 1024);

        assert!(parse_proc_meminfo("invalid").is_none());
    }

    #[test]
    fn query_host_ram_reports_real_nonzero_memory_on_host() {
        let ram = query_host_ram();
        assert!(ram.total_bytes > 0, "실제 호스트 RAM 총량 > 0 예상");
        assert!(ram.used_bytes > 0, "실제 호스트 RAM 사용량 > 0 예상");
        assert!(ram.used_bytes <= ram.total_bytes);
    }

    #[test]
    fn anthropic_parses_system_thinking_tools_and_tool_results() {
        let req = json!({
            "model": "muse-glimmer-1.5",
            "system": [
                {"type": "text", "text": "sys1", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "sys2"}
            ],
            "thinking": {"type": "enabled", "budget_tokens": 10000},
            "tools": [{
                "name": "get_weather",
                "description": "날씨 조회",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }],
            "tool_choice": {"type": "auto"},
            "messages": [
                {"role": "user", "content": "서울 날씨?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "도구 호출 필요"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Seoul"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "맑음 20도"},
                    {"type": "text", "text": "요약해줘"}
                ]}
            ]
        });
        let raw = serde_json::to_vec(&req).unwrap();
        let msgs = anthropic::parse_anthropic_messages(&req, &raw, None, ModelKind::Muse).unwrap();
        assert_eq!(msgs[0].role, Role::System);
        assert_eq!(msgs[0].content, "sys1\nsys2");
        assert_eq!(msgs[0].tools.len(), 1);
        assert_eq!(msgs[2].role, Role::Assistant);
        assert_eq!(msgs[2].reasoning_content.as_deref(), Some("도구 호출 필요"));
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[3].role, Role::Tool);
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(msgs[3].tool_name.as_deref(), Some("get_weather"));
        assert_eq!(msgs[4].role, Role::User);
        assert_eq!(msgs[4].content, "요약해줘");
        assert_eq!(anthropic::parse_anthropic_thinking(&req).unwrap(), ReasoningEffort::High);
    }

    #[test]
    fn anthropic_image_base64_decodes_and_rejects_without_vision() {
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        let req = json!({
            "model": "muse-glimmer-1.5",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "이 그림은?"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}}
                ]
            }]
        });
        let raw = serde_json::to_vec(&req).unwrap();
        assert_eq!(
            anthropic::parse_anthropic_messages(&req, &raw, None, ModelKind::Muse)
                .unwrap_err()
                .status(),
            StatusCode::BAD_REQUEST
        );
        let msgs = anthropic::parse_anthropic_messages(&req, &raw, Some(1024), ModelKind::Muse).unwrap();
        assert_eq!(msgs[0].images.len(), 1);
        assert!(msgs[0].content.contains(ds_core::IMAGE_MARKER));
    }

    #[tokio::test]
    async fn anthropic_messages_supports_stop_sequences_and_rejects_bad_thinking() {
        let addr = spawn_server_with_state(test_state(ModelKind::Muse, true)).await;
        let bad = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"thinking":{"type":"invalid"}}"#;
        let res_bad = request(addr, &post_req("/v1/messages", bad)).await;
        assert!(res_bad.starts_with("HTTP/1.1 400"), "{res_bad}");
        assert!(res_bad.contains("invalid_request_error"), "{res_bad}");

        // 공용 헬퍼(본문 JSON 파싱·max_tokens 검증) 오류도 Anthropic 오류 형식이어야 한다.
        for bad_shared in [
            r#"{not json"#,
            r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"max_tokens":"abc"}"#,
        ] {
            let r = request(addr, &post_req("/v1/messages", bad_shared)).await;
            assert!(r.starts_with("HTTP/1.1 400"), "bad={bad_shared} res={r}");
            assert!(r.contains("\"type\":\"error\""), "bad={bad_shared} res={r}");
            assert!(r.contains("\"type\":\"invalid_request_error\""), "bad={bad_shared} res={r}");
        }

        let stop_req = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stop_sequences":["xx"]}"#;
        let res = request(addr, &post_req("/v1/messages", stop_req)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "{res}");
        assert!(res.contains("\"stop_reason\":\"stop_sequence\""), "{res}");
        assert!(res.contains("\"stop_sequence\":\"xx\""), "{res}");

        let stop_stream_req = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stop_sequences":["xx"],"stream":true}"#;
        let sres = request(addr, &post_req("/v1/messages", stop_stream_req)).await;
        assert!(sres.starts_with("HTTP/1.1 200"), "{sres}");
        assert!(sres.contains("\"stop_reason\":\"stop_sequence\""), "{sres}");
        assert!(sres.contains("\"stop_sequence\":\"xx\""), "{sres}");
        assert!(!sres.contains("data: [DONE]"), "Anthropic SSE에는 [DONE]이 없어야 합니다: {sres}");
    }

    #[tokio::test]
    async fn openai_responses_non_streaming_and_streaming_lifecycle() {
        let addr = spawn_server_with_state(test_state(ModelKind::Muse, true)).await;

        // 1) 문자열 input + instructions + max_output_tokens 비스트리밍
        let body = r#"{"model":"muse-glimmer-1.5","instructions":"간결히 답하라","input":"hi","max_output_tokens":4}"#;
        let res = request(addr, &post_req("/v1/responses", body)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "{res}");
        assert!(res.contains("\"object\":\"response\""), "{res}");
        assert!(res.contains("\"output_text\":\"xxxx\""), "{res}");
        assert!(res.contains("\"type\":\"output_text\""), "{res}");
        assert!(res.contains("\"cached_tokens\""), "{res}");

        // 2) 구조화 배열 input(function_call + function_call_output) 파싱 및 streaming SSE 라이프사이클
        let parsed_req = json!({
            "model":"muse-glimmer-1.5",
            "input":[
                {"role":"user","content":[{"type":"input_text","text":"도구 써줘"}]},
                {"type":"function_call","call_id":"call_1","name":"ping","arguments":"{}"},
                {"type":"function_call_output","call_id":"call_1","output":"pong"}
            ],
            "tools":[{"type":"function","name":"ping","description":"ping","parameters":{"type":"object","properties":{}}}]
        });
        let raw_parsed = serde_json::to_vec(&parsed_req).unwrap();
        let parsed_msgs = responses::parse_responses_input(&parsed_req, &raw_parsed, None, ModelKind::Muse).unwrap();
        assert_eq!(parsed_msgs.len(), 3);
        assert_eq!(parsed_msgs[1].role, Role::Assistant);
        assert_eq!(parsed_msgs[1].tool_calls.len(), 1);
        assert_eq!(parsed_msgs[2].role, Role::Tool);
        assert_eq!(parsed_msgs[2].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(parsed_msgs[2].tool_name.as_deref(), Some("ping"));

        let stream_body = r#"{
            "model":"muse-glimmer-1.5",
            "input":[
                {"role":"user","content":[{"type":"input_text","text":"도구 써줘"}]}
            ],
            "tools":[{"type":"function","name":"ping","description":"ping","parameters":{"type":"object","properties":{}}}],
            "max_output_tokens":4,
            "stream":true
        }"#;
        let sres = request(addr, &post_req("/v1/responses", stream_body)).await;
        assert!(sres.starts_with("HTTP/1.1 200"), "{sres}");
        assert!(sres.contains("text/event-stream"), "{sres}");
        let positions: Vec<usize> = [
            "event: response.created",
            "event: response.in_progress",
            "event: response.output_item.added",
            "event: response.content_part.added",
            "event: response.output_text.delta",
            "event: response.output_text.done",
            "event: response.content_part.done",
            "event: response.output_item.done",
            "event: response.incomplete",
        ]
        .iter()
        .map(|needle| {
            sres.find(needle)
                .unwrap_or_else(|| panic!("Responses SSE 이벤트 누락: {needle}\n{sres}"))
        })
        .collect();
        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "Responses SSE 이벤트 순서 오류: {positions:?}"
        );
        assert!(!sres.contains("data: [DONE]"), "Responses SSE에는 [DONE]이 없어야 합니다: {sres}");

        // 3) 잘못된 입력/형식은 400
        for bad in [
            r#"{"model":"muse-glimmer-1.5"}"#,
            r#"{"model":"muse-glimmer-1.5","input":""}"#,
            r#"{"model":"muse-glimmer-1.5","input":"hi","reasoning":{"effort":"extreme"}}"#,
            r#"{"model":"muse-glimmer-1.5","input":"hi","text":{"format":{"type":"json_schema"}}}"#,
        ] {
            let r = request(addr, &post_req("/v1/responses", bad)).await;
            assert!(r.starts_with("HTTP/1.1 400"), "bad={bad} res={r}");
        }
    }

    #[tokio::test]
    async fn chat_completions_validates_and_accepts_response_format() {
        let addr = spawn_server_with_state(test_state(ModelKind::Muse, true)).await;

        let ok_obj = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"response_format":{"type":"json_object"}}"#;
        let r1 = request(addr, &post_req("/v1/chat/completions", ok_obj)).await;
        assert!(r1.starts_with("HTTP/1.1 200"), "{r1}");

        let ok_schema = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"response_format":{"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}}}"#;
        let r2 = request(addr, &post_req("/v1/chat/completions", ok_schema)).await;
        assert!(r2.starts_with("HTTP/1.1 200"), "{r2}");

        for bad in [
            r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"xml"}}"#,
            r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad"}}}"#,
            r##"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":{"$ref":"#/$defs/Missing"}}}}"##,
        ] {
            let rb = request(addr, &post_req("/v1/chat/completions", bad)).await;
            assert!(rb.starts_with("HTTP/1.1 400"), "bad={bad} res={rb}");
        }
    }

    #[tokio::test]
    async fn cancel_and_abort_guards_fire_on_drop() {
        let flag = Arc::new(AtomicBool::new(false));
        drop(CancelOnDrop(flag.clone()));
        assert!(flag.load(Ordering::Relaxed), "핸들러/SSE 드롭은 취소 플래그를 세운다");

        let task = tokio::spawn(async { tokio::time::sleep(Duration::from_secs(3600)).await });
        drop(AbortOnDrop(task.abort_handle()));
        assert!(task.await.unwrap_err().is_cancelled(), "워커 종료 시 타임아웃 워치독도 정리된다");
    }

    #[test]
    fn engine_path_honours_cancel_flag_and_next_request_is_clean() {
        let state = test_state(ModelKind::Muse, true);
        assert!(state.inner.scheduler.is_none(), "단일 엔진 경로 검증");
        let msgs = vec![ChatMessage::user("hi")];
        let pre = Arc::new(AtomicBool::new(true));
        let err = state
            .inner
            .run_completion_streaming_sync(&msgs, Some(4), SamplerConfig::greedy(), ReasoningEffort::None, (1.0, 0.0), pre, |_| true)
            .expect_err("사전 취소는 프리필 전에 중단");
        assert_eq!(err.0, StatusCode::REQUEST_TIMEOUT, "{err:?}");

        // 디코드 중 취소: 첫 조각 직후 플래그만 세워도(콜백은 계속 true) 라운드 경계에서 멈춘다.
        let mid = Arc::new(AtomicBool::new(false));
        let stats = state
            .inner
            .run_completion_streaming_sync(&msgs, Some(8), SamplerConfig::greedy(), ReasoningEffort::None, (1.0, 0.0), mid.clone(), |_| {
                mid.store(true, Ordering::Relaxed);
                true
            })
            .expect("디코드 취소는 부분 통계로 종료");

        // 엔진에 남은 플래그가 없어 다음 요청은 끝까지 생성한다.
        let next = state
            .inner
            .run_completion_streaming_sync(&msgs, Some(8), SamplerConfig::greedy(), ReasoningEffort::None, (1.0, 0.0), Arc::default(), |_| true)
            .expect("후속 요청 정상");
        assert!(stats.decode_toks < next.decode_toks, "조기 중단: {} vs {}", stats.decode_toks, next.decode_toks);
    }

    #[tokio::test]
    async fn client_disconnect_mid_stream_releases_slot_for_next_request() {
        let state = test_state(ModelKind::Muse, true);
        let addr = spawn_server_with_state(state.clone()).await;
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
        {
            let mut stream = TcpStream::connect(addr).await.expect("연결");
            stream.write_all(post_req("/v1/chat/completions", body).as_bytes()).await.expect("전송");
            // 응답을 읽지 않고 즉시 끊는다 → SSE 스트림 드롭 → CancelOnDrop 취소 전파.
        }
        let body2 = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"next"}],"max_tokens":2}"#;
        let res = request(addr, &post_req("/v1/chat/completions", body2)).await;
        assert!(res.starts_with("HTTP/1.1 200"), "후속 요청 실패: {res}");
    }
}
