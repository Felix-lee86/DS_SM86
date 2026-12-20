//! HTTP/SSE 서버 + `rust-embed` 내장 UI.
//!
//! Phase 1-14: `ds-models::InferenceEngine` 실제 연동. OpenAI/Anthropic 호환 API,
//! `/metrics`, 실시간 텔레메트리 SSE, CLI 설정(`--config`, `--bind`, `--model-kind`,
//! `--lego-kv`)과 오프라인 한국어 UI를 단일 바이너리로 제공한다.

use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ds_core::{
    ChatMessage, EngineConfig, PackHeader, Role, SamplerConfig, Tokenizer,
};
use ds_models::contract::RuntimeConfig;
use ds_models::models::ModelKind;
use ds_models::{CompletionStats, InferenceEngine};
use rust_embed::RustEmbed;
use serde_json::{json, Value};
use tokio_stream::wrappers::IntervalStream;
use tokio_stream::StreamExt;

#[derive(RustEmbed)]
#[folder = "../../ui/"]
struct Assets;

const VRAM_TOTAL_BYTES: u64 = 24 * 1024 * 1024 * 1024;
const RAM_TOTAL_BYTES: u64 = 125 * 1024 * 1024 * 1024;
const STAGE: &str = "phase-1-server-wire";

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
    counters: Counters,
    model_kind: ModelKind,
    model_id: String,
    cfg: EngineConfig,
    lego_on: bool,
}

#[derive(Clone)]
struct AppState {
    inner: Arc<ServerInner>,
}

impl AppState {
    fn new(
        engine: InferenceEngine,
        model_kind: ModelKind,
        cfg: EngineConfig,
        lego_on: bool,
    ) -> Self {
        Self {
            inner: Arc::new(ServerInner {
                engine: Mutex::new(engine),
                counters: Counters::default(),
                model_kind,
                model_id: model_id_for(model_kind).to_string(),
                cfg,
                lego_on,
            }),
        }
    }

    fn model_id(&self) -> &str {
        &self.inner.model_id
    }

    fn telemetry(&self) -> Value {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let c = &self.inner.counters;
        let prefill_tps = c.prefill_tps_milli.load(Ordering::Relaxed) as f64 / 1000.0;
        let decode_tps = c.decode_tps_milli.load(Ordering::Relaxed) as f64 / 1000.0;
        json!({
            "ready": true,
            "stage": STAGE,
            "model": self.inner.model_id,
            "model_kind": self.inner.model_kind.arch_id(),
            "lego_kv": if self.inner.lego_on { "on" } else { "off" },
            "timestamp_ms": now_ms,
            "vram_total_bytes": VRAM_TOTAL_BYTES,
            "vram_used_bytes": 0,
            "vram_free_bytes": VRAM_TOTAL_BYTES,
            "ram_total_bytes": RAM_TOTAL_BYTES,
            "ram_used_bytes": 0,
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "requests_total": c.requests_total.load(Ordering::Relaxed),
            "tokens_total": c.tokens_total.load(Ordering::Relaxed),
            "prompt_tokens_total": c.prompt_tokens_total.load(Ordering::Relaxed),
            "cached_tokens_total": c.cached_tokens_total.load(Ordering::Relaxed),
            "last_prefill_toks": c.last_prefill_toks.load(Ordering::Relaxed),
            "last_decode_toks": c.last_decode_toks.load(Ordering::Relaxed),
            "last_cached_toks": c.last_cached_toks.load(Ordering::Relaxed),
        })
    }

    /// 요청 1건을 실제 추론 엔진으로 실행하고 (토큰 조각들, 완료 통계)를 반환한다.
    fn run_completion(
        &self,
        messages: &[ChatMessage],
    ) -> Result<(Vec<String>, CompletionStats), Response> {
        let mut engine = self.inner.engine.lock().map_err(|_| {
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "추론 엔진 잠금 실패",
            )
        })?;
        let mut pieces = Vec::new();
        let allow_approx = self.inner.lego_on && self.inner.cfg.lego_kv_approx;
        let stats = engine
            .run_completion_streaming(messages, SamplerConfig::greedy(), allow_approx, |piece| {
                if !piece.is_empty() {
                    pieces.push(piece.to_string());
                }
            })
            .map_err(|e| {
                json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    &format!("추론 실패: {e}"),
                )
            })?;
        self.inner.counters.record_stats(&stats);
        Ok((pieces, stats))
    }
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
        "prefill_tps": stats.prefill_tps,
        "decode_tps": stats.decode_tps,
    })
}

fn prompt_tokens(stats: &CompletionStats) -> usize {
    stats.prefill_toks + stats.cached_toks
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

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "stage": STAGE,
        "ready": true,
        "model": state.model_id(),
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn metrics(State(state): State<AppState>) -> Response {
    let t = state.telemetry();
    let body = format!(
        "# DS_SM86 Phase 1 server metrics\n\
         ds_sm86_up 1\n\
         ds_sm86_ready 1\n\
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
         ds_sm86_cached_tokens_total {}\n",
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
        out.push(ChatMessage::new(role, text));
    }
    Ok(out)
}

fn json_error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({ "error": { "message": message } }))).into_response()
}

fn parse_body(body: &Bytes) -> Result<Value, Response> {
    serde_json::from_slice::<Value>(body)
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, &format!("잘못된 JSON: {e}")))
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
    let (pieces, stats) = match state.run_completion(&messages) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let id = format!("chatcmpl-{}", now_secs());
    let input_tokens = prompt_tokens(&stats);
    let output_tokens = stats.decode_toks;

    if stream {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        if let Some(first) = pieces.first() {
            let delta = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": now_secs(),
                "model": model,
                "choices": [{ "index": 0, "delta": { "role": "assistant", "content": first }, "finish_reason": null }],
            });
            events.push(Ok(Event::default().event("message").data(delta.to_string())));
        }
        let rest_start = usize::from(!pieces.is_empty());
        for piece in pieces.iter().skip(rest_start) {
            let delta = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": now_secs(),
                "model": model,
                "choices": [{ "index": 0, "delta": { "content": piece }, "finish_reason": null }],
            });
            events.push(Ok(Event::default().event("message").data(delta.to_string())));
        }
        let done = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": now_secs(),
            "model": model,
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            "ds_sm86": stats_json(&stats),
        });
        events.push(Ok(Event::default().event("message").data(done.to_string())));
        events.push(Ok(Event::default().data("[DONE]")));
        Sse::new(tokio_stream::iter(events))
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response()
    } else {
        Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": now_secs(),
            "model": model,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": stats.output },
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            "ds_sm86": stats_json(&stats),
        }))
        .into_response()
    }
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
    let (pieces, stats) = match state.run_completion(&messages) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let id = format!("msg_{}", now_secs());
    let input_tokens = prompt_tokens(&stats);
    let output_tokens = stats.decode_toks;

    if stream {
        let mut events: Vec<(&str, Value)> = vec![
            ("message_start", json!({
                "type": "message_start",
                "message": {
                    "id": id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": 0,
                        "cache_read_input_tokens": stats.cached_toks,
                    },
                },
            })),
            ("content_block_start", json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" },
            })),
        ];
        for piece in &pieces {
            events.push((
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": { "type": "text_delta", "text": piece },
                }),
            ));
        }
        events.push(("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })));
        events.push((
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "end_turn", "stop_sequence": null },
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cache_read_input_tokens": stats.cached_toks,
                },
                "ds_sm86": stats_json(&stats),
            }),
        ));
        events.push(("message_stop", json!({ "type": "message_stop" })));
        let mut body = String::new();
        for (ev, payload) in events {
            body.push_str(&format!("event: {ev}\ndata: {payload}\n\n"));
        }
        (
            [(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")],
            body,
        )
            .into_response()
    } else {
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

fn load_tokenizer(cfg: &EngineConfig) -> Result<Tokenizer, String> {
    match &cfg.model_path {
        Some(p) => {
            let path = Path::new(p);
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

fn load_engine(
    cfg: &EngineConfig,
    kind: ModelKind,
) -> Result<InferenceEngine, String> {
    let tokenizer = load_tokenizer(cfg)?;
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
    InferenceEngine::load(kind, &pack, runtime, tokenizer)
        .map_err(|e| format!("추론 엔진 로드 실패: {e}"))
}

const USAGE: &str = "사용법: ds-server [--config <toml>] [--bind <addr>] [--model-kind muse|nano] [--lego-kv on|off]";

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
    let engine = match load_engine(&cfg, kind) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let addr = cfg.bind_addr.clone();
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("주소 바인딩 실패");
    eprintln!(
        "DS_SM86 server listening on http://{addr} (model={}, kind={}, lego={})",
        model_id_for(kind),
        kind.arch_id(),
        if lego_on { "on" } else { "off" }
    );
    let state = AppState::new(engine, kind, cfg, lego_on);
    axum::serve(listener, app(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("서버 실행 실패");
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

    fn test_engine(kind: ModelKind) -> InferenceEngine {
        let pack = PackHeader {
            magic: *b"BASALTMF",
            format_version: 1,
            arch: kind.arch_id().to_string(),
            sha256: [0xAB; 32],
        };
        let cfg = RuntimeConfig {
            max_context: 128,
            kv_resident: 64,
        };
        InferenceEngine::load(kind, &pack, cfg, test_tokenizer())
            .expect("테스트 엔진 로드")
            .with_max_new_tokens(4)
    }

    fn test_state(kind: ModelKind, lego_on: bool) -> AppState {
        let mut cfg = EngineConfig::default();
        cfg.max_context = 128;
        cfg.kv_resident = 64;
        cfg.lego_kv_exact = lego_on;
        cfg.lego_kv_approx = false;
        AppState::new(test_engine(kind), kind, cfg, lego_on)
    }

    async fn spawn_server_with(kind: ModelKind, lego_on: bool) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("바인딩 실패");
        let addr = listener.local_addr().expect("주소 조회 실패");
        let state = test_state(kind, lego_on);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app(state)).await;
        });
        addr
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
        assert!(metrics.contains("ds_sm86_tokens_total 16"));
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
                "--lego-kv",
                "off",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("CLI 파싱");
        assert_eq!(cli.config.as_deref(), Some("ds.toml"));
        assert_eq!(cli.bind.as_deref(), Some("127.0.0.1:9999"));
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
}
