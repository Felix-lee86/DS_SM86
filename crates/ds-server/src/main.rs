//! HTTP/SSE 서버 + `rust-embed` 내장 UI.
//!
//! Phase 0 스텁: OpenAI/Anthropic 호환 API, 헬스/메트릭, 실시간 텔레메트리 SSE,
//! 외부 요청 0건의 오프라인 한국어 UI를 단일 바이너리에 제공한다.

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rust_embed::RustEmbed;
use serde_json::{json, Value};
use tokio_stream::wrappers::IntervalStream;
use tokio_stream::StreamExt;

#[derive(RustEmbed)]
#[folder = "../../ui/"]
struct Assets;

const MODEL_ID: &str = "ds-sm86-stub";
const VRAM_TOTAL_BYTES: u64 = 24 * 1024 * 1024 * 1024;
const RAM_TOTAL_BYTES: u64 = 125 * 1024 * 1024 * 1024;
const STAGE: &str = "phase-0-server-ui";

#[derive(Default)]
struct Counters {
    requests_total: AtomicU64,
    tokens_total: AtomicU64,
    prefill_tps_milli: AtomicU64,
    decode_tps_milli: AtomicU64,
}

#[derive(Clone)]
struct AppState {
    counters: Arc<Counters>,
}

impl AppState {
    fn new() -> Self {
        Self {
            counters: Arc::new(Counters::default()),
        }
    }

    fn telemetry(&self) -> Value {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let prefill_tps = self.counters.prefill_tps_milli.load(Ordering::Relaxed) as f64 / 1000.0;
        let decode_tps = self.counters.decode_tps_milli.load(Ordering::Relaxed) as f64 / 1000.0;
        json!({
            "ready": true,
            "stage": STAGE,
            "model": MODEL_ID,
            "timestamp_ms": now_ms,
            "vram_total_bytes": VRAM_TOTAL_BYTES,
            "vram_used_bytes": 0,
            "vram_free_bytes": VRAM_TOTAL_BYTES,
            "ram_total_bytes": RAM_TOTAL_BYTES,
            "ram_used_bytes": 0,
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "requests_total": self.counters.requests_total.load(Ordering::Relaxed),
            "tokens_total": self.counters.tokens_total.load(Ordering::Relaxed),
        })
    }

    fn record_request(&self, prompt_tokens: u64, output_tokens: u64, elapsed: Duration) {
        let secs = elapsed.as_secs_f64().max(0.000_001);
        self.counters.requests_total.fetch_add(1, Ordering::Relaxed);
        self.counters
            .tokens_total
            .fetch_add(output_tokens, Ordering::Relaxed);
        let prefill = (prompt_tokens as f64 / secs * 1000.0).round() as u64;
        let decode = (output_tokens as f64 / secs * 1000.0).round() as u64;
        self.counters
            .prefill_tps_milli
            .store(prefill.min(u64::MAX / 1000), Ordering::Relaxed);
        self.counters
            .decode_tps_milli
            .store(decode.min(u64::MAX / 1000), Ordering::Relaxed);
    }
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

async fn health(State(_state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "stage": STAGE,
        "ready": true,
        "model": MODEL_ID,
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn metrics(State(state): State<AppState>) -> Response {
    let t = state.telemetry();
    let body = format!(
        "# DS_SM86 Phase 0 server metrics\n\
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
         ds_sm86_tokens_total {}\n",
        t["vram_total_bytes"],
        t["vram_used_bytes"],
        t["vram_free_bytes"],
        t["ram_total_bytes"],
        t["ram_used_bytes"],
        t["prefill_tps"],
        t["decode_tps"],
        t["requests_total"],
        t["tokens_total"],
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

async fn list_models() -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": MODEL_ID,
            "object": "model",
            "created": 0,
            "owned_by": "ds-sm86",
        }],
    }))
}

fn last_user_text(messages: &Value) -> String {
    let mut out = String::new();
    if let Some(arr) = messages.as_array() {
        for msg in arr {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
            if role != "user" {
                continue;
            }
            match msg.get("content") {
                Some(Value::String(s)) => out = s.clone(),
                Some(Value::Array(parts)) => {
                    let joined = parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !joined.is_empty() {
                        out = joined;
                    }
                }
                _ => {}
            }
        }
    }
    out
}

fn stub_reply(prompt: &str) -> String {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        "안녕하세요. DS_SM86 Phase 0 스텁 서버입니다.".to_string()
    } else {
        format!("[스텁 응답] 요청을 접수했습니다: {trimmed}")
    }
}

fn approx_tokens(text: &str) -> u64 {
    ((text.chars().count() as u64) / 4).max(1)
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
    let started = Instant::now();
    let req = match parse_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(MODEL_ID)
        .to_string();
    let prompt = last_user_text(req.get("messages").unwrap_or(&Value::Null));
    let reply = stub_reply(&prompt);
    let prompt_tokens = approx_tokens(&prompt);
    let output_tokens = approx_tokens(&reply);
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let id = format!("chatcmpl-stub-{}", now_secs());
    state.record_request(prompt_tokens, output_tokens, started.elapsed());

    if stream {
        let delta = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": now_secs(),
            "model": model,
            "choices": [{ "index": 0, "delta": { "role": "assistant", "content": reply }, "finish_reason": null }],
        });
        let done = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": now_secs(),
            "model": model,
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
        });
        let events = vec![
            Ok::<Event, Infallible>(
                Event::default()
                    .event("message")
                    .data(delta.to_string()),
            ),
            Ok(Event::default().event("message").data(done.to_string())),
            Ok(Event::default().data("[DONE]")),
        ];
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
                "message": { "role": "assistant", "content": reply },
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": prompt_tokens + output_tokens,
            },
        }))
        .into_response()
    }
}

async fn anthropic_messages(State(state): State<AppState>, body: Bytes) -> Response {
    let started = Instant::now();
    let req = match parse_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(MODEL_ID)
        .to_string();
    let prompt = last_user_text(req.get("messages").unwrap_or(&Value::Null));
    let reply = stub_reply(&prompt);
    let prompt_tokens = approx_tokens(&prompt);
    let output_tokens = approx_tokens(&reply);
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let id = format!("msg_stub_{}", now_secs());
    state.record_request(prompt_tokens, output_tokens, started.elapsed());

    if stream {
        let events = [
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
                    "usage": { "input_tokens": prompt_tokens, "output_tokens": 0 },
                },
            })),
            ("content_block_start", json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" },
            })),
            ("content_block_delta", json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": reply },
            })),
            ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
            ("message_delta", json!({
                "type": "message_delta",
                "delta": { "stop_reason": "end_turn", "stop_sequence": null },
                "usage": { "output_tokens": output_tokens },
            })),
            ("message_stop", json!({ "type": "message_stop" })),
        ];
        let mut body = String::new();
        for (ev, payload) in events {
            body.push_str(&format!("event: {ev}\ndata: {payload}\n\n"));
        }
        (
            [(
                header::CONTENT_TYPE,
                "text/event-stream; charset=utf-8",
            )],
            body,
        )
            .into_response()
    } else {
        Json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{ "type": "text", "text": reply }],
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": output_tokens,
            },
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

#[tokio::main]
async fn main() {
    let addr = std::env::var("DS_SM86_ADDR").unwrap_or_else(|_| "127.0.0.1:8096".to_string());
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("주소 바인딩 실패");
    eprintln!("DS_SM86 server listening on http://{addr}");
    axum::serve(listener, app(AppState::new()))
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

    async fn spawn_server() -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("바인딩 실패");
        let addr = listener.local_addr().expect("주소 조회 실패");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app(AppState::new())).await;
        });
        addr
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
        assert!(models.contains(MODEL_ID));
        let metrics = request(addr, &get_req("/metrics")).await;
        assert!(metrics.starts_with("HTTP/1.1 200"));
        assert!(metrics.contains("ds_sm86_up 1"));
        assert!(metrics.contains("ds_sm86_decode_tps"));
    }

    #[tokio::test]
    async fn chat_completions_non_stream_and_stream() {
        let addr = spawn_server().await;
        let body = r#"{"model":"ds-sm86-stub","messages":[{"role":"user","content":"안녕"}],"stream":false}"#;
        let res = request(addr, &post_req("/v1/chat/completions", body)).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("chat.completion"));
        assert!(res.contains("스텁 응답"));

        let stream_body = r#"{"model":"ds-sm86-stub","messages":[{"role":"user","content":"스트리밍"}],"stream":true}"#;
        let res = request(addr, &post_req("/v1/chat/completions", stream_body)).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("text/event-stream"));
        assert!(res.contains("data: [DONE]"));
        assert!(res.contains("chat.completion.chunk"));
    }

    #[tokio::test]
    async fn anthropic_messages_non_stream_and_stream() {
        let addr = spawn_server().await;
        let body = r#"{"model":"ds-sm86-stub","max_tokens":64,"messages":[{"role":"user","content":"질문"}]}"#;
        let res = request(addr, &post_req("/v1/messages", body)).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("\"type\":\"message\""));
        assert!(res.contains("스텁 응답"));

        let stream_body = r#"{"model":"ds-sm86-stub","max_tokens":64,"messages":[{"role":"user","content":"질문"}],"stream":true}"#;
        let res = request(addr, &post_req("/v1/messages", stream_body)).await;
        assert!(res.starts_with("HTTP/1.1 200"));
        assert!(res.contains("event: message_start"));
        assert!(res.contains("event: content_block_delta"));
        assert!(res.contains("event: message_stop"));
    }

    #[tokio::test]
    async fn admin_events_emits_telemetry() {
        let addr = spawn_server().await;
        let mut stream = TcpStream::connect(addr).await.expect("연결 실패");
        stream
            .write_all(get_req("/admin/events").as_bytes())
            .await
            .expect("요청 실패");
        let mut buf = [0u8; 2048];
        let n = tokio::time::timeout(Duration::from_secs(3), stream.read(&mut buf))
            .await
            .expect("타임아웃")
            .expect("읽기 실패");
        let text = String::from_utf8_lossy(&buf[..n]);
        assert!(text.contains("text/event-stream"));
    }
}
