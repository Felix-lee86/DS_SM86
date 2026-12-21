//! HTTP/SSE 서버 + `rust-embed` 내장 UI.
//!
//! Phase 1-14: `ds-models::InferenceEngine` 실제 연동. OpenAI/Anthropic 호환 API,
//! `/metrics`, 실시간 텔레메트리 SSE, CLI 설정(`--config`, `--bind`, `--model-kind`,
//! `--lego-kv`)과 오프라인 한국어 UI를 단일 바이너리로 제공한다.

use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ds_core::{
    BasaltPack, ChatMessage, ChatTemplate, EngineConfig, MuseGlimmerOutputParser, OutputChannel,
    PackHeader, ReasoningEffort, Role, SamplerConfig, Tokenizer, WeightPack,
};
use ds_models::contract::RuntimeConfig;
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

const VRAM_TOTAL_BYTES: u64 = 24 * 1024 * 1024 * 1024;
const RAM_TOTAL_BYTES: u64 = 125 * 1024 * 1024 * 1024;
const STAGE: &str = "phase-1-server-wire";
const DEFAULT_MAX_QUEUE_DEPTH: usize = 4;
const DEFAULT_MAX_PROMPT_TOKENS: usize = 32_768;
const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 180;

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
    fn from_env() -> Self {
        let max_queue_depth = env_positive_usize("DS_MAX_QUEUE_DEPTH", DEFAULT_MAX_QUEUE_DEPTH);
        let max_prompt_tokens =
            env_positive_usize("DS_MAX_PROMPT_TOKENS", DEFAULT_MAX_PROMPT_TOKENS);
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
    engine: Mutex<InferenceEngine>,
    tokenizer: Tokenizer,
    counters: Counters,
    model_kind: ModelKind,
    model_id: String,
    cfg: EngineConfig,
    lego_on: bool,
    backend: &'static str,
    pack_info: Option<LoadedPackInfo>,
    weights_loaded: bool,
    vram_weights_bytes: u64,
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
        let weights_loaded = engine.weights_loaded();
        let vram_weights_bytes = engine.vram_weights_bytes();
        Self {
            inner: Arc::new(ServerInner {
                engine: Mutex::new(engine),
                tokenizer,
                counters: Counters::default(),
                model_kind,
                model_id: model_id_for(model_kind).to_string(),
                cfg,
                lego_on,
                backend,
                pack_info,
                weights_loaded,
                vram_weights_bytes,
                ready: AtomicBool::new(false),
            }),
            infer_sem: Arc::new(Semaphore::new(1)),
            waiting: Arc::new(AtomicUsize::new(0)),
            guards,
        }
    }

    fn is_ready(&self) -> bool {
        self.inner.ready.load(Ordering::Acquire)
    }

    fn mark_ready(&self) {
        self.inner.ready.store(true, Ordering::Release);
    }

    fn model_id(&self) -> &str {
        &self.inner.model_id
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
        let vram_used_bytes = vram_weights_bytes.min(VRAM_TOTAL_BYTES);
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
            "vram_total_bytes": VRAM_TOTAL_BYTES,
            "vram_used_bytes": vram_used_bytes,
            "vram_free_bytes": VRAM_TOTAL_BYTES - vram_used_bytes,
            "ram_total_bytes": RAM_TOTAL_BYTES,
            "ram_used_bytes": 0,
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
    fn prompt_token_count(
        &self,
        messages: &[ChatMessage],
        reasoning: ReasoningEffort,
    ) -> Result<usize, String> {
        let template = chat_template_for(self.inner.model_kind, &self.inner.tokenizer);
        let mut prompt = template
            .format_with_reasoning(messages, reasoning)
            .map_err(|e| format!("프롬프트 포맷 실패: {e}"))?;
        if template == ChatTemplate::MuseGlimmer && reasoning == ReasoningEffort::None {
            prompt.push_str(" to=user<|message|>");
        }
        let tokens = self
            .inner
            .tokenizer
            .encode(&prompt)
            .map_err(|e| format!("프롬프트 토큰화 실패: {e}"))?;
        Ok(tokens.len())
    }

    fn check_prompt_limit(
        &self,
        messages: &[ChatMessage],
        reasoning: ReasoningEffort,
    ) -> Result<usize, Response> {
        let count = self
            .prompt_token_count(messages, reasoning)
            .map_err(|e| json_error(StatusCode::BAD_REQUEST, &e))?;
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
    ) -> Result<CompletionStats, Response> {
        let deadline = tokio::time::Instant::now() + self.guards.request_timeout;
        let permit = self.acquire_inference(deadline).await?;
        let inner = self.inner.clone();
        let mut join = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            inner.run_completion_sync(&messages, max_tokens, sampler, reasoning)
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
async fn spawn_streaming_response<FDelta, FDone>(
    state: &AppState,
    messages: Vec<ChatMessage>,
    max_tokens: Option<usize>,
    sampler: SamplerConfig,
    reasoning: ReasoningEffort,
    initial_events: Vec<Event>,
    mut delta_event: FDelta,
    done_events: FDone,
) -> Result<mpsc::Receiver<Event>, Response>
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
    let inner = state.inner.clone();
    let _ = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        for event in initial_events {
            if tx.blocking_send(event).is_err() {
                return;
            }
        }
        let template = chat_template_for(inner.model_kind, &inner.tokenizer);
        let mut parser = if template == ChatTemplate::MuseGlimmer {
            Some(MuseGlimmerOutputParser::new(reasoning.is_enabled()))
        } else {
            None
        };
        let mut timed_out = false;
        let result = inner.run_completion_streaming_sync(
            &messages,
            max_tokens,
            sampler,
            reasoning,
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
                    if delta.text.is_empty() {
                        continue;
                    }
                    for event in delta_event(delta.channel, &delta.text) {
                        if tx.blocking_send(event).is_err() {
                            return false;
                        }
                    }
                }
                true
            },
        );
        if !timed_out && result.is_ok() {
            if let Some(parser) = parser.as_mut() {
                for delta in parser.finish() {
                    if delta.text.is_empty() {
                        continue;
                    }
                    for event in delta_event(delta.channel, &delta.text) {
                        if tx.blocking_send(event).is_err() {
                            break;
                        }
                    }
                }
            }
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
    Ok(rx)
}

/// `mpsc::Receiver<Event>`를 axum SSE 응답으로 감싼다(청크 도착 즉시 flush).
fn sse_response(rx: mpsc::Receiver<Event>) -> Response {
    Sse::new(ReceiverStream::new(rx).map(|event| Ok::<Event, Infallible>(event)))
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
    ) -> Result<CompletionStats, (StatusCode, String)> {
        self.run_completion_streaming_sync(messages, max_tokens, sampler, reasoning, |_| true)
    }

    /// 엔진 뮤텍스를 잡고 동기 추론 1건을 실행하며 확정 조각마다 콜백을 호출한다.
    fn run_completion_streaming_sync<F>(
        &self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        sampler: SamplerConfig,
        reasoning: ReasoningEffort,
        mut on_text: F,
    ) -> Result<CompletionStats, (StatusCode, String)>
    where
        F: FnMut(&str) -> bool,
    {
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
        if max_tokens.is_some() {
            engine.set_max_new_tokens(previous_max);
        }
        engine.set_reasoning_effort(previous_reasoning);
        let stats = result.map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("추론 실패: {e}"),
            )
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
        ModelKind::Mistral5Nano => ds_core::ChatTemplate::Mistral,
    }
}

/// Muse Glimmer 원시 출력에서 Reasoning(`to=self`)과 최종 답변을 분리한다.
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
        }
    }
    (reasoning, content)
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
        ModelKind::Mistral5Nano => "mistral-5-nano-95b-a7b",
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
    })
}

fn prompt_tokens(stats: &CompletionStats) -> usize {
    stats.prefill_toks + stats.cached_toks
}

fn chat_finish_event(id: &str, created: u64, model: &str, stats: &CompletionStats) -> Event {
    let input_tokens = prompt_tokens(stats);
    let output_tokens = stats.decode_toks;
    let done = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "prompt_tokens_details": { "cached_tokens": stats.cached_toks },
        },
        "ds_sm86": stats_json(stats),
    });
    Event::default().event("message").data(done.to_string())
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
    let body = json!({
        "status": if ready { "ok" } else { "starting" },
        "stage": STAGE,
        "ready": ready,
        "model": state.model_id(),
        "version": env!("CARGO_PKG_VERSION"),
        "backend": state.backend_name(),
        "model_path": state.inner.cfg.model_path,
        "pack_format": pack_format,
        "pack_format_version": pack_format_version,
        "pack_tensors": pack_tensors,
        "pack_total_bytes": pack_total_bytes,
        "weights_loaded": state.inner.weights_loaded,
        "vram_weights_bytes": state.inner.vram_weights_bytes,
    });
    (status, Json(body)).into_response()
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
        t["vram_total_bytes"],
        t["vram_used_bytes"],
        t["vram_free_bytes"],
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

fn parse_messages(req: &Value) -> Result<Vec<ChatMessage>, Response> {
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
            "user" => Role::User,
            "assistant" => Role::Assistant,
            other => {
                return Err(json_error(
                    StatusCode::BAD_REQUEST,
                    &format!("지원하지 않는 role: {other}"),
                ))
            }
        };
        let text = content_text(msg.get("content"));
        let mut parsed = ChatMessage::new(role, text);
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
    Ok(out)
}

/// `reasoning_effort`(none|low|medium|high)와 `enable_thinking`(bool)을 해석한다.
///
/// `enable_thinking: true`만 지정된 경우 기본 `medium` 수준으로 활성화한다.
/// 잘못된 타입/값은 400으로 거부한다.
fn parse_reasoning_effort(req: &Value) -> Result<ReasoningEffort, Response> {
    let effort = match req.get("reasoning_effort") {
        None | Some(Value::Null) => ReasoningEffort::None,
        Some(Value::String(raw)) => ReasoningEffort::parse(raw).ok_or_else(|| {
            json_error(
                StatusCode::BAD_REQUEST,
                "reasoning_effort는 none|low|medium|high 중 하나여야 합니다",
            )
        })?,
        Some(_) => {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "reasoning_effort는 문자열이어야 합니다",
            ))
        }
    };
    let enable_thinking = match req.get("enable_thinking") {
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

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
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
    let messages = match parse_messages(&req) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let reasoning = match parse_reasoning_effort(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let max_tokens = match parse_max_tokens(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let sampler = match parse_sampler_config(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if let Err(resp) = state.check_prompt_limit(&messages, reasoning) {
        return resp;
    }
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let id = format!("chatcmpl-{}", now_secs());

    if stream {
        let created = now_secs();
        let delta_id = id.clone();
        let delta_model = model.clone();
        let mut first = true;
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
            }
            let payload = json!({
                "id": &delta_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": &delta_model,
                "choices": [{ "index": 0, "delta": Value::Object(delta), "finish_reason": null }],
            });
            vec![Event::default().event("message").data(payload.to_string())]
        };
        let done_id = id;
        let done_model = model;
        let done_events = move |result: Result<CompletionStats, (StatusCode, String)>| match result {
            Ok(stats) => vec![
                chat_finish_event(&done_id, created, &done_model, &stats),
                Event::default().data("[DONE]"),
            ],
            Err((_, message)) => vec![sse_error_event(&message), Event::default().data("[DONE]")],
        };
        return match spawn_streaming_response(
            &state,
            messages,
            max_tokens,
            sampler,
            reasoning,
            Vec::new(),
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
        .run_completion_guarded(messages, max_tokens, sampler, reasoning)
        .await
    {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let template = chat_template_for(state.inner.model_kind, &state.inner.tokenizer);
    let (reasoning_text, answer) = if template == ChatTemplate::MuseGlimmer {
        split_glimmer_output(&stats.output, reasoning.is_enabled())
    } else {
        (String::new(), stats.output.clone())
    };
    let mut message = json!({ "role": "assistant", "content": answer });
    if !reasoning_text.is_empty() {
        message["reasoning_content"] = json!(reasoning_text);
    }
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
            "finish_reason": "stop",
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

async fn anthropic_messages(State(state): State<AppState>, body: Bytes) -> Response {
    let req = match parse_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(state.model_id())
        .to_string();
    let messages = match parse_messages(&req) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let max_tokens = match parse_max_tokens(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let sampler = match parse_sampler_config(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let input_tokens_estimate = match state.check_prompt_limit(&messages, ReasoningEffort::None) {
        Ok(n) => n,
        Err(resp) => return resp,
    };
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let id = format!("msg_{}", now_secs());

    if stream {
        let initial_events = vec![
            Event::default().event("message_start").data(
                json!({
                    "type": "message_start",
                    "message": {
                        "id": &id,
                        "type": "message",
                        "role": "assistant",
                        "model": &model,
                        "content": [],
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {
                            "input_tokens": input_tokens_estimate,
                            "output_tokens": 0,
                            "cache_read_input_tokens": 0,
                        },
                    },
                })
                .to_string(),
            ),
            Event::default().event("content_block_start").data(
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": { "type": "text", "text": "" },
                })
                .to_string(),
            ),
        ];
        let delta_event = |_channel: OutputChannel, piece: &str| {
            vec![Event::default().event("content_block_delta").data(
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": { "type": "text_delta", "text": piece },
                })
                .to_string(),
            )]
        };
        let done_events = |result: Result<CompletionStats, (StatusCode, String)>| match result {
            Ok(stats) => vec![
                Event::default().event("content_block_stop").data(
                    json!({ "type": "content_block_stop", "index": 0 }).to_string(),
                ),
                Event::default().event("message_delta").data(
                    json!({
                        "type": "message_delta",
                        "delta": { "stop_reason": "end_turn", "stop_sequence": null },
                        "usage": {
                            "input_tokens": prompt_tokens(&stats),
                            "output_tokens": stats.decode_toks,
                            "cache_read_input_tokens": stats.cached_toks,
                        },
                        "ds_sm86": stats_json(&stats),
                    })
                    .to_string(),
                ),
                Event::default()
                    .event("message_stop")
                    .data(json!({ "type": "message_stop" }).to_string()),
                Event::default().data("[DONE]"),
            ],
            Err((_, message)) => vec![sse_error_event(&message), Event::default().data("[DONE]")],
        };
        return match spawn_streaming_response(
            &state,
            messages,
            max_tokens,
            sampler,
            ReasoningEffort::None,
            initial_events,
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
        .run_completion_guarded(messages, max_tokens, sampler, ReasoningEffort::None)
        .await
    {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let input_tokens = prompt_tokens(&stats);
    let output_tokens = stats.decode_toks;
    Json(json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{ "type": "text", "text": stats.output }],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": stats.cached_toks,
        },
        "ds_sm86": stats_json(&stats),
    }))
    .into_response()
}

fn app(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/admin/events", get(admin_events))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(anthropic_messages))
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
    lego_kv: Option<String>,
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
            "--config" => out.config = Some(take_value("--config")?),
            "--bind" => out.bind = Some(take_value("--bind")?),
            "--model-kind" => out.model_kind = Some(take_value("--model-kind")?),
            "--model-path" => out.model_path = Some(take_value("--model-path")?),
            "--drafter-path" => out.drafter_path = Some(take_value("--drafter-path")?),
            "--lego-kv" => out.lego_kv = Some(take_value("--lego-kv")?),
            other => return Err(format!("알 수 없는 인자: {other}")),
        }
    }
    Ok(out)
}

fn parse_model_kind(raw: &str) -> Result<ModelKind, String> {
    match raw.to_ascii_lowercase().as_str() {
        "muse" | "muse-glimmer" => Ok(ModelKind::Muse),
        "nano" | "mistral5-nano" | "mistral5nano" => Ok(ModelKind::Mistral5Nano),
        other => Err(format!(
            "지원하지 않는 --model-kind: {other} (muse|nano)"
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

fn is_weight_pack_path(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("basalt") | Some("ds86") | Some("safetensors")
    )
}

fn embedded_section_str<'a>(
    pack: &'a BasaltPack,
    primary: &str,
    fallback: &str,
) -> Result<Option<&'a str>, String> {
    match pack
        .section_bytes(primary)
        .or_else(|| pack.section_bytes(fallback))
    {
        Some(bytes) => std::str::from_utf8(bytes)
            .map(Some)
            .map_err(|e| format!("내장 토크나이저 섹션 {primary} UTF-8 오류: {e}")),
        None => Ok(None),
    }
}

/// 내장 토크나이저 조각(`tokenizer.json`/`vocab.json`/`merges.txt`)을 해석한다.
///
/// `tokenizer.json`이 완전한 HF JSON(`model.vocab` 포함)이면 그대로 쓰고,
/// 아니면 `vocab.json` + `merges.txt`(+ 설정 `tokenizer.json`)로 조립한다.
fn parse_embedded_tokenizer(
    tokenizer_json: Option<&str>,
    vocab: Option<&str>,
    merges: Option<&str>,
) -> Result<Option<Tokenizer>, String> {
    let Some(json) = tokenizer_json else {
        return assemble_split_tokenizer(vocab, merges, None);
    };
    let is_hf = serde_json::from_str::<Value>(json)
        .ok()
        .is_some_and(|v| v.get("model").and_then(|m| m.get("vocab")).is_some());
    if is_hf {
        return Tokenizer::from_json_str(json)
            .map(Some)
            .map_err(|e| format!("내장 토크나이저 파싱 실패: {e}"));
    }
    assemble_split_tokenizer(vocab, merges, Some(json))
}

fn assemble_split_tokenizer(
    vocab: Option<&str>,
    merges: Option<&str>,
    config_json: Option<&str>,
) -> Result<Option<Tokenizer>, String> {
    let (Some(vocab), Some(merges)) = (vocab, merges) else {
        return Ok(None);
    };
    Tokenizer::from_vocab_and_merges(vocab, merges, config_json)
        .map(Some)
        .map_err(|e| format!("내장 토크나이저 조립 실패: {e}"))
}

/// `.basalt` v2 `tokenizer/*` 섹션에서 내장 토크나이저를 찾아 로드한다.
fn embedded_tokenizer(pack: &BasaltPack) -> Result<Option<Tokenizer>, String> {
    let bytes = pack
        .section_bytes("tokenizer/tokenizer.json")
        .or_else(|| pack.section_bytes("tokenizer.json"))
        .or_else(|| {
            pack.sections()
                .iter()
                .find(|s| {
                    s.name.starts_with("tokenizer/") && s.name.ends_with("tokenizer.json")
                })
                .and_then(|s| pack.section_bytes(&s.name))
        });
    let json = match bytes {
        Some(bytes) => Some(
            std::str::from_utf8(bytes)
                .map_err(|e| format!("내장 토크나이저 UTF-8 오류: {e}"))?,
        ),
        None => None,
    };
    let vocab = embedded_section_str(pack, "tokenizer/vocab.json", "vocab.json")?;
    let merges = embedded_section_str(pack, "tokenizer/merges.txt", "merges.txt")?;
    parse_embedded_tokenizer(json, vocab, merges)
}

/// `.ds86` 메타데이터의 `tokenizer_sections` 객체에서 내장 토크나이저를 로드한다.
fn embedded_ds86_tokenizer(
    reader: &ds_core::Ds86PackReader,
) -> Result<Option<Tokenizer>, String> {
    let Some(sections) = reader
        .metadata()
        .get("tokenizer_sections")
        .and_then(|v| v.as_object())
    else {
        return Ok(None);
    };
    let get = |name: &str| -> Option<&str> {
        sections.get(name).and_then(|v| v.as_str())
    };
    let json = get("tokenizer/tokenizer.json")
        .or_else(|| get("tokenizer.json"))
        .or_else(|| {
            sections
                .iter()
                .find(|(name, value)| {
                    name.starts_with("tokenizer/")
                        && name.ends_with("tokenizer.json")
                        && value.is_string()
                })
                .and_then(|(_, value)| value.as_str())
        });
    let vocab = get("tokenizer/vocab.json").or_else(|| get("vocab.json"));
    let merges = get("tokenizer/merges.txt").or_else(|| get("merges.txt"));
    parse_embedded_tokenizer(json, vocab, merges)
}

fn load_tokenizer(
    cfg: &EngineConfig,
    weight_pack: Option<&WeightPack>,
) -> Result<Tokenizer, String> {
    match &cfg.model_path {
        Some(p) => {
            let path = Path::new(p);
            if path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("fitq"))
                .unwrap_or(false)
            {
                if let Some(parent) = path.parent() {
                    let sibling = parent.join("tokenizer.json");
                    if sibling.is_file() {
                        return Tokenizer::from_file(&sibling).map_err(|e| {
                            format!("토크나이저 로드 실패({}): {e}", sibling.display())
                        });
                    }
                }
                return Tokenizer::from_json_str(BUILTIN_TOKENIZER_JSON)
                    .map_err(|e| format!("내장 토크나이저 초기화 실패: {e}"));
            }
            if let Some(pack) = weight_pack {
                let embedded = match pack {
                    WeightPack::Basalt(pack) => embedded_tokenizer(pack)?,
                    WeightPack::Ds86(reader) => embedded_ds86_tokenizer(reader)?,
                    WeightPack::Safetensors(_) => None,
                };
                if let Some(tokenizer) = embedded {
                    return Ok(tokenizer);
                }
            }
            if weight_pack.is_some() {
                // 팩은 열었지만 내장 토크나이저가 없으면 인접 tokenizer.json을 시도하고,
                // 없으면 서버 기동을 위해 최소 내장 토크나이저로 폴백한다.
                if let Some(parent) = path.parent() {
                    let sibling = parent.join("tokenizer.json");
                    if sibling.is_file() {
                        return Tokenizer::from_file(&sibling).map_err(|e| {
                            format!("토크나이저 로드 실패({}): {e}", sibling.display())
                        });
                    }
                }
                return Tokenizer::from_json_str(BUILTIN_TOKENIZER_JSON)
                    .map_err(|e| format!("내장 토크나이저 초기화 실패: {e}"));
            }
            let tok_path = if path.is_file() {
                path.to_path_buf()
            } else {
                path.join("tokenizer.json")
            };
            Tokenizer::from_file(&tok_path)
                .map_err(|e| format!("토크나이저 로드 실패({}): {e}", tok_path.display()))
        }
        None => Tokenizer::from_json_str(BUILTIN_TOKENIZER_JSON)
            .map_err(|e| format!("내장 토크나이저 초기화 실패: {e}")),
    }
}

fn is_muse_vram_weights_pack(pack: &WeightPack) -> bool {
    match pack {
        WeightPack::Basalt(basalt) => {
            basalt.header().format_version == ds_core::basalt_pack::FORMAT_VERSION_V2
        }
        WeightPack::Ds86(_) => true,
        WeightPack::Safetensors(_) => false,
    }
}

fn load_engine(
    cfg: &EngineConfig,
    kind: ModelKind,
    drafter_path: Option<&str>,
) -> Result<(InferenceEngine, Tokenizer), String> {
    let fitq_target_path = cfg
        .model_path
        .as_deref()
        .map(Path::new)
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("fitq"))
                .unwrap_or(false)
        });
    let weight_pack = if fitq_target_path.is_some() {
        None
    } else {
        match cfg.model_path.as_deref().map(Path::new) {
            Some(path) if is_weight_pack_path(path) => Some(
                WeightPack::open(path)
                    .map_err(|e| format!("가중치 팩 로드 실패({}): {e}", path.display()))?,
            ),
            _ => None,
        }
    };
    let tokenizer = load_tokenizer(cfg, weight_pack.as_ref())?;
    let pack = PackHeader {
        magic: *b"BASALTMF",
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
    if let Some(pack) = &weight_pack {
        engine = engine.with_pack_info(LoadedPackInfo::from_weight_pack(pack));
    }
    if let Some(target_path) = fitq_target_path {
        if kind == ModelKind::Muse && engine.backend() == ExecutionBackend::CudaSm86 {
            let target = ds_core::FitqFile::open(target_path)
                .map_err(|e| format!("FITQ 타깃 열기 실패({}): {e}", target_path.display()))?;
            let drafter_path = drafter_path
                .map(str::to_string)
                .or_else(|| std::env::var("DS_DRAFTER_PATH").ok())
                .filter(|s| !s.trim().is_empty());
            let drafter = match drafter_path {
                Some(dp) => Some(
                    ds_core::FitqFile::open(&dp)
                        .map_err(|e| format!("FITQ 드래프터 열기 실패({dp}): {e}"))?,
                ),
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
                }
                Err(err) => {
                    eprintln!(
                        "FITQ 가중치 적재 실패: {err} — 안전하게 cpu_sim 백엔드로 폴백합니다"
                    );
                    engine = engine.with_backend(ExecutionBackend::CpuSim);
                }
            }
        }
    }
    if kind == ModelKind::Muse && engine.backend() == ExecutionBackend::CudaSm86 {
        match weight_pack.as_ref() {
            Some(pack_ref) if is_muse_vram_weights_pack(pack_ref) => {
                match engine.load_muse_vram_weights(pack_ref) {
                    Ok(()) => {
                        eprintln!(
                            "Muse 가중치 VRAM 업로드 완료({}): {} B",
                            LoadedPackInfo::from_weight_pack(pack_ref).format,
                            engine.vram_weights_bytes()
                        );
                        if let Err(err) = engine.warmup_gpu_decode() {
                            eprintln!("Muse GPU 워밍업 경고(무시하고 계속): {err}");
                        }
                    }
                    Err(err) => {
                        eprintln!(
                            "Muse VRAM 가중치 업로드 실패: {err} — 안전하게 cpu_sim 백엔드로 폴백합니다"
                        );
                        engine = engine.with_backend(ExecutionBackend::CpuSim);
                    }
                }
            }
            Some(WeightPack::Basalt(basalt)) => {
                eprintln!(
                    "Muse 가중치 VRAM 업로드 생략: .basalt v{}는 v2가 아닙니다",
                    basalt.header().format_version
                );
            }
            Some(other) => {
                eprintln!(
                    "Muse 가중치 VRAM 업로드 생략: .basalt v2 또는 .ds86 팩이 아닙니다(format={})",
                    LoadedPackInfo::from_weight_pack(other).format
                );
            }
            None => {
                eprintln!("Muse 가중치 VRAM 업로드 생략: --model-path 가중치 팩이 없습니다");
            }
        }
    }
    Ok((engine, engine_tokenizer))
}

const USAGE: &str = "사용법: ds-server [--config <toml>] [--bind <addr>] [--model-kind muse|nano] [--model-path <path>] [--drafter-path <path>] [--lego-kv on|off]";

#[tokio::main]
async fn main() {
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
    let cfg = match resolve_config(&cli) {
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
        None => ModelKind::Muse,
    };
    let lego_on = cfg.lego_kv_exact || cfg.lego_kv_approx;
    let drafter_override = cli
        .drafter_path
        .as_deref()
        .map(str::to_string)
        .or_else(|| std::env::var("DS_DRAFTER_PATH").ok());
    let (engine, tokenizer) = match load_engine(&cfg, kind, drafter_override.as_deref()) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let guards = GuardConfig::from_env();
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

    #[tokio::test]
    async fn health_ok() {
        let addr = spawn_server().await;
        let res = request(addr, &get_req("/health")).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("\"status\":\"ok\""));
        assert!(res.contains("\"ready\":true"));
        assert!(res.contains("muse-glimmer-1.5"));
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
    async fn nano_mode_chat_sse_messages_metrics_ui() {
        assert_chat_and_messages(ModelKind::Mistral5Nano, "mistral-5-nano-95b-a7b").await;
    }

    #[tokio::test]
    async fn exact_cache_hit_reflected_in_second_response() {
        let addr = spawn_server().await;
        let body = r#"{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"hi"}],"stream":false}"#;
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
        assert_eq!(t["vram_used_bytes"], json!(0));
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
        assert_eq!(
            parse_model_kind("nano").unwrap(),
            ModelKind::Mistral5Nano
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

    fn build_v2_basalt(tokenizer_json: &str) -> Vec<u8> {
        build_v2_basalt_with_sections(&[("tokenizer/tokenizer.json", tokenizer_json.as_bytes())])
    }

    fn build_v2_basalt_with_sections(sections: &[(&str, &[u8])]) -> Vec<u8> {
        use ds_core::basalt_pack::{
            FORMAT_VERSION_V2, HEADER_SIZE, MAGIC, V2_ENTRY_SIZE, V2_HEADER_SIZE,
        };
        let meta = json!({
            "format": "basalt",
            "version": 2,
            "arch": "Muse",
            "tensors": {
                "a.weight": {"type": "BF16", "type_id": 30, "shape": [4, 2], "bytes": 16, "offset": 0},
                "b.weight": {"type": "F32", "type_id": 0, "shape": [8], "bytes": 32, "offset": 4096}
            }
        });
        let meta_bytes = serde_json::to_vec(&meta).unwrap();
        let gguf = vec![0u8; 8192];
        let mut all: Vec<(&str, &[u8])> = sections.to_vec();
        all.push(("gguf", &gguf));
        all.push(("meta", &meta_bytes));
        let align_up = |v: usize, a: usize| (v + a - 1) / a * a;
        let mut offsets = Vec::with_capacity(all.len());
        let mut cursor = HEADER_SIZE as usize;
        for (_, data) in &all {
            offsets.push(cursor);
            cursor = align_up(cursor + data.len(), 4096);
        }
        let file_len = offsets[all.len() - 1] + all[all.len() - 1].1.len();
        let mut buf = vec![0u8; file_len];
        buf[0..8].copy_from_slice(&MAGIC);
        buf[8..12].copy_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
        buf[12..16].copy_from_slice(&(all.len() as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&(file_len as u64).to_le_bytes());
        buf[24] = 0;
        buf[25] = 0;
        for (idx, ((name, data), off)) in all.iter().zip(&offsets).enumerate() {
            let e = V2_HEADER_SIZE + idx * V2_ENTRY_SIZE;
            let nb = name.as_bytes();
            buf[e..e + nb.len()].copy_from_slice(nb);
            buf[e + 64..e + 72].copy_from_slice(&(*off as u64).to_le_bytes());
            buf[e + 72..e + 80].copy_from_slice(&(data.len() as u64).to_le_bytes());
            buf[e + 112] = 0;
            buf[*off..*off + data.len()].copy_from_slice(data);
        }
        buf
    }

    fn temp_model_path(name: &str) -> std::path::PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ds_server_model_{}_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn load_engine_autoloads_basalt_v2_embedded_tokenizer_and_meta() {
        let tokenizer_json = BUILTIN_TOKENIZER_JSON
            .replace("\"unk_token\": \"x\"", "\"unk_token\": \"q\"")
            .replace("\"x\": 0", "\"q\": 0");
        let path = temp_model_path("model.basalt");
        std::fs::write(&path, build_v2_basalt(&tokenizer_json)).unwrap();
        let mut cfg = EngineConfig::default();
        cfg.max_context = 128;
        cfg.kv_resident = 64;
        cfg.model_path = Some(path.to_string_lossy().into_owned());

        let (engine, _) = load_engine(&cfg, ModelKind::Muse, None).expect("v2 팩 엔진 로드");
        let info = engine.pack_info().expect("팩 메타");
        assert_eq!(info.format, "basalt");
        assert_eq!(info.format_version, 2);
        assert_eq!(info.tensor_count, 2);
        assert_eq!(info.total_bytes, 48);

        // 내장 토크나이저를 별도 파일 없이 사용했는지 출력 문자로 확인한다.
        let stats = engine
            .with_max_new_tokens(2)
            .run_completion(
                &[ChatMessage::user("hi")],
                SamplerConfig::greedy(),
                false,
            )
            .expect("완료");
        assert_eq!(stats.output, "qq");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn embedded_tokenizer_assembles_split_vocab_and_merges_sections() {
        let config = r#"{"model":"gpt2","pre":"museglimmer","vocab_size":4,"merges":1,"special_ids":{"tokenizer.ggml.eos_token_id":3}}"#;
        let vocab = r#"{"a":0,"b":1,"ab":2,"<|end_of_text|>":3}"#;
        let merges = "a b\n";
        let path = temp_model_path("split.basalt");
        std::fs::write(
            &path,
            build_v2_basalt_with_sections(&[
                ("tokenizer/tokenizer.json", config.as_bytes()),
                ("tokenizer/vocab.json", vocab.as_bytes()),
                ("tokenizer/merges.txt", merges.as_bytes()),
            ]),
        )
        .unwrap();
        let pack = WeightPack::open(&path).expect("v2 팩 열기");
        let WeightPack::Basalt(pack) = pack else {
            panic!("basalt 팩이 아닙니다");
        };
        let tok = embedded_tokenizer(&pack)
            .expect("내장 토크나이저 로드")
            .expect("분리 섹션 토크나이저 존재");
        assert_eq!(tok.encode("ab").unwrap(), vec![2]);
        assert_eq!(tok.decode(&[2], false).unwrap(), "ab");
        let ids = tok.encode("a<|end_of_text|>").unwrap();
        assert_eq!(ids, vec![0, 3]);
        assert_eq!(tok.decode(&ids, true).unwrap(), "a");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_engine_opens_ds86_and_exposes_pack_meta() {
        use ds_core::{DType, Ds86PackWriter};
        let path = temp_model_path("model.ds86");
        let mut writer = Ds86PackWriter::create(&path, json!({"model_name": "test"})).unwrap();
        writer
            .write_tensor("w.weight", DType::Fp32, &[2], &[0u8; 8])
            .unwrap();
        writer.finish().unwrap();

        let mut cfg = EngineConfig::default();
        cfg.max_context = 128;
        cfg.kv_resident = 64;
        cfg.model_path = Some(path.to_string_lossy().into_owned());
        let (engine, _) = load_engine(&cfg, ModelKind::Muse, None).expect("ds86 엔진 로드");
        let info = engine.pack_info().expect("팩 메타");
        assert_eq!(info.format, "ds86");
        assert_eq!(info.format_version, 1);
        assert_eq!(info.tensor_count, 1);
        assert_eq!(info.total_bytes, 8);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_engine_ds86_autoloads_embedded_tokenizer_sections() {
        use ds_core::{DType, Ds86PackWriter};
        let path = temp_model_path("model-tok.ds86");
        let mut writer = Ds86PackWriter::create(
            &path,
            json!({
                "model": "test",
                "tokenizer_sections": {
                    "tokenizer/tokenizer.json": BUILTIN_TOKENIZER_JSON,
                },
            }),
        )
        .unwrap();
        writer
            .write_tensor("w.weight", DType::Fp32, &[2], &[0u8; 8])
            .unwrap();
        writer.finish().unwrap();

        let mut cfg = EngineConfig::default();
        cfg.max_context = 128;
        cfg.kv_resident = 64;
        cfg.model_path = Some(path.to_string_lossy().into_owned());
        let (_, tokenizer) = load_engine(&cfg, ModelKind::Muse, None).expect("ds86 토크나이저 로드");
        let expected = Tokenizer::from_json_str(BUILTIN_TOKENIZER_JSON).unwrap();
        assert_eq!(
            tokenizer.encode("hi").unwrap(),
            expected.encode("hi").unwrap()
        );
        assert_eq!(tokenizer.token_id("<|im_end|>"), Some(8));
        let _ = std::fs::remove_file(&path);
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
        assert_eq!(res.matches("chat.completion.chunk").count(), 5);
        assert_eq!(res.matches("\"content\":\"x\"").count(), 4);
        assert_eq!(res.matches("\"finish_reason\":null").count(), 4);
        let finish_pos = res
            .find("\"finish_reason\":\"stop\"")
            .expect("finish_reason 청크 누락");
        let done_pos = res.find("data: [DONE]").expect("[DONE] 누락");
        assert!(finish_pos < done_pos, "finish_reason 뒤에 [DONE]이어야 합니다");
        assert!(res.contains("\"decode_toks\":4"));
    }

    #[tokio::test]
    async fn anthropic_messages_stream_emits_protocol_events_and_done() {
        let addr = spawn_server_with_state(test_state(ModelKind::Mistral5Nano, true)).await;
        let body = r#"{"model":"mistral-5-nano-95b-a7b","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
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
            "data: [DONE]",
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
        assert_eq!(res.matches("\"type\":\"text_delta\"").count(), 4);
        assert_eq!(res.matches("\"text\":\"x\"").count(), 4);
        assert!(res.contains("\"stop_reason\":\"end_turn\""));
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

    #[test]
    fn parse_messages_preserves_assistant_reasoning_content() {
        let messages = parse_messages(&json!({
            "messages": [
                {"role": "user", "content": "질문"},
                {"role": "assistant", "content": "답변", "reasoning_content": "사고"},
                {"role": "user", "content": "후속"}
            ]
        }))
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
}
