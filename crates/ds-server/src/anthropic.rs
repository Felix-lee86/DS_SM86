//! Anthropic Messages API (`/v1/messages`) 완전 호환 계층.
//!
//! Claude Code · `@anthropic-ai/sdk` · `anthropic` Python SDK가 기대하는
//! 요청/응답/SSE 스트리밍 스펙을 Muse · Qwen4 · Hy4.1 통합 `OutputParser` 위에 구현한다.
//!
//! 지원 항목:
//! - 요청: `system`(문자열/텍스트 블록 배열), `messages`(`text`/`thinking`/`tool_use`/`tool_result`/`image` base64),
//!   `thinking`(`enabled`+`budget_tokens`/`disabled`/`adaptive`) 및 `output_config.effort`,
//!   `tools`(`input_schema` → OpenAI `function.parameters` 변환) + `tool_choice`(`auto`/`any`/`none`/`tool`), `stop_sequences`.
//! - 비스트리밍 응답: `thinking` → `text` → `tool_use` 블록 배열, 정확한 `stop_reason`
//!   (`tool_use`/`stop_sequence`/`max_tokens`/`end_turn`)·`stop_sequence`, `usage` + `ds_sm86`.
//! - 스트리밍 SSE: `message_start` → 동적 `content_block_start`/`content_block_delta`
//!   (`thinking_delta`/`text_delta`/`input_json_delta`)/`content_block_stop` → `message_delta` → `message_stop`
//!   (Anthropic 공식 스펙 준수: 후행 `data: [DONE]` 없음).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use axum::Json;
use ds_core::{ChatImage, ChatMessage, OutputChannel, ReasoningEffort, Role};
use ds_models::models::ModelKind;
use ds_models::CompletionStats;
use serde_json::{json, Value};

use crate::{
    chat_template_for, now_secs, parse_body, parse_max_tokens, parse_penalties,
    parse_sampler_config, prompt_tokens, spawn_streaming_response_with_stop, sse_response,
    stats_json, AppState, ContentStopFilter, OutputParser,
};

fn anthropic_error(status: StatusCode, err_type: &str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message,
            }
        })),
    )
        .into_response()
}

/// HTTP 상태 코드를 Anthropic 공식 오류 `error.type`으로 매핑한다.
fn anthropic_error_type(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        504 => "timeout_error",
        _ => "api_error",
    }
}

/// 공용 헬퍼(`json_error`: `{"error":{"message"}}`)가 만든 오류 응답을
/// Anthropic 형식(`{"type":"error","error":{"type","message"}}`)으로 변환한다.
/// 이미 Anthropic 형식이면 그대로 유지한다.
async fn to_anthropic_error(resp: Response) -> Response {
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap_or_default();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    if v.get("type").and_then(Value::as_str) == Some("error") {
        return (status, Json(v)).into_response();
    }
    let message = v
        .pointer("/error/message")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned());
    anthropic_error(status, anthropic_error_type(status), &message)
}

fn anthropic_sse_error(err_type: &str, message: &str) -> Event {
    Event::default().event("error").data(
        json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message,
            }
        })
        .to_string(),
    )
}

/// Anthropic `thinking` / `output_config.effort` 필드를 `ReasoningEffort`로 변환한다.
pub(crate) fn parse_anthropic_thinking(req: &Value) -> Result<ReasoningEffort, Response> {
    if let Some(thinking) = req.get("thinking") {
        if !thinking.is_null() {
            let obj = thinking.as_object().ok_or_else(|| {
                anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "thinking은 객체여야 합니다",
                )
            })?;
            let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
                anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "thinking.type이 필요합니다",
                )
            })?;
            return match kind {
                "disabled" => Ok(ReasoningEffort::None),
                "adaptive" => Ok(ReasoningEffort::Medium),
                "enabled" => {
                    let budget = match obj.get("budget_tokens") {
                        None | Some(Value::Null) => 4096u64,
                        Some(v) => v.as_u64().filter(|&n| n >= 1).ok_or_else(|| {
                            anthropic_error(
                                StatusCode::BAD_REQUEST,
                                "invalid_request_error",
                                "thinking.budget_tokens는 양의 정수여야 합니다",
                            )
                        })?,
                    };
                    if budget <= 2048 {
                        Ok(ReasoningEffort::Low)
                    } else if budget <= 8192 {
                        Ok(ReasoningEffort::Medium)
                    } else {
                        Ok(ReasoningEffort::High)
                    }
                }
                other => Err(anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    &format!("지원하지 않는 thinking.type: {other}"),
                )),
            };
        }
    }
    if let Some(effort) = req
        .get("output_config")
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str)
    {
        return match effort.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(ReasoningEffort::None),
            "low" => Ok(ReasoningEffort::Low),
            "medium" => Ok(ReasoningEffort::Medium),
            "high" | "max" => Ok(ReasoningEffort::High),
            other => Err(anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("지원하지 않는 output_config.effort: {other}"),
            )),
        };
    }
    Ok(ReasoningEffort::None)
}

fn parse_anthropic_stop_sequences(req: &Value) -> Result<Vec<String>, Response> {
    match req.get("stop_sequences") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let s = item.as_str().ok_or_else(|| {
                    anthropic_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "stop_sequences는 문자열 배열이어야 합니다",
                    )
                })?;
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        _ => Err(anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "stop_sequences는 문자열 배열이어야 합니다",
        )),
    }
}

fn parse_anthropic_system(req: &Value) -> Result<Option<String>, Response> {
    match req.get("system") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok((!s.is_empty()).then(|| s.clone())),
        Some(Value::Array(blocks)) => {
            let mut parts = Vec::new();
            for block in blocks {
                let kind = block.get("type").and_then(Value::as_str).unwrap_or("text");
                if kind == "text" {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        parts.push(t.to_string());
                    }
                }
            }
            let joined = parts.join("\n");
            Ok((!joined.is_empty()).then_some(joined))
        }
        _ => Err(anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "system은 문자열 또는 텍스트 블록 배열이어야 합니다",
        )),
    }
}

fn decode_anthropic_image(
    block: &Value,
    vision_max_tokens: Option<usize>,
    model_kind: ModelKind,
) -> Result<(ChatImage, String), Response> {
    let Some(max_tokens) = vision_max_tokens else {
        return Err(anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "이 서버는 비전 모델이 로드되지 않아 이미지 입력을 지원하지 않습니다(vision=false)",
        ));
    };
    let source = block.get("source").and_then(Value::as_object).ok_or_else(|| {
        anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "image.source 객체 누락",
        )
    })?;
    let src_type = source.get("type").and_then(Value::as_str).unwrap_or("");
    if src_type != "base64" {
        return Err(anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &format!("지원하지 않는 image.source.type: {src_type} (base64만 지원)"),
        ));
    }
    let media_type = source
        .get("media_type")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "image.source.media_type 누락",
            )
        })?;
    let data = source
        .get("data")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "image.source.data 누락",
            )
        })?;
    let data_url = format!("data:{media_type};base64,{data}");
    let img = match model_kind {
        ModelKind::Qwen4 | ModelKind::Hy41 => {
            ds_models::vision_input::load_image_url_qwen4(&data_url, max_tokens)
        }
        ModelKind::Muse => ds_models::vision_input::load_image_url(&data_url, max_tokens),
    }
    .map_err(|e| {
        anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &format!("이미지 처리 실패: {e}"),
        )
    })?;
    let placeholder = if model_kind == ModelKind::Hy41 {
        "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>"
            .to_string()
    } else {
        ds_core::IMAGE_MARKER.to_string()
    };
    Ok((img, placeholder))
}

fn tool_result_content_text(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|b| {
                if b.get("type").and_then(Value::as_str).unwrap_or("text") == "text" {
                    b.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
    }
}

/// Anthropic `tools` 배열을 OpenAI 호환 `ChatMessage::tools` 형태로 변환한다.
fn parse_anthropic_tools(req: &Value) -> Result<(Vec<Value>, Option<Value>), Response> {
    let mut tools = Vec::new();
    if let Some(raw_tools) = req.get("tools") {
        if !raw_tools.is_null() {
            let arr = raw_tools.as_array().ok_or_else(|| {
                anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "tools는 배열이어야 합니다",
                )
            })?;
            for t in arr {
                // Anthropic 형식 `{name, description, input_schema}` 또는 OpenAI 호환 `{type:"function", function:{...}}` 모두 허용
                if let Some(name) = t.get("name").and_then(Value::as_str) {
                    let desc = t.get("description").and_then(Value::as_str).unwrap_or("");
                    let params = t
                        .get("input_schema")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                    tools.push(json!({
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": desc,
                            "parameters": params,
                        }
                    }));
                } else if t.get("function").is_some() {
                    tools.push(t.clone());
                } else {
                    return Err(anthropic_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "tools 항목에 name이 필요합니다",
                    ));
                }
            }
        }
    }
    let choice = req.get("tool_choice");
    let mut mapped_choice: Option<Value> = None;
    if let Some(tc) = choice {
        if !tc.is_null() {
            let obj = tc.as_object().ok_or_else(|| {
                anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "tool_choice는 객체여야 합니다",
                )
            })?;
            let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
            match kind {
                "auto" => mapped_choice = Some(json!("auto")),
                "any" => mapped_choice = Some(json!("required")),
                "none" => {
                    tools.clear();
                    mapped_choice = Some(json!("none"));
                }
                "tool" => {
                    let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                        anthropic_error(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            "tool_choice.name 누락",
                        )
                    })?;
                    tools.retain(|t| {
                        t.get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            == Some(name)
                    });
                    if tools.is_empty() {
                        return Err(anthropic_error(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            &format!("선택한 도구가 없습니다: {name}"),
                        ));
                    }
                    mapped_choice = Some(json!({"type": "function", "function": {"name": name}}));
                }
                other => {
                    return Err(anthropic_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        &format!("지원하지 않는 tool_choice.type: {other}"),
                    ));
                }
            }
        }
    }
    Ok((tools, mapped_choice))
}

/// Anthropic `/v1/messages` 요청의 `system` + `messages` + `tools`를 내부 `Vec<ChatMessage>`로 변환한다.
pub(crate) fn parse_anthropic_messages(
    req: &Value,
    body: &[u8],
    vision_max_tokens: Option<usize>,
    model_kind: ModelKind,
) -> Result<Vec<ChatMessage>, Response> {
    let arr = req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "messages 배열 누락",
            )
        })?;
    if arr.is_empty() {
        return Err(anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages가 비어 있습니다",
        ));
    }

    let mut out = Vec::with_capacity(arr.len() + 1);
    if let Some(sys) = parse_anthropic_system(req)? {
        out.push(ChatMessage::system(sys));
    }

    let mut tool_id_to_name: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();

    for msg in arr {
        let role_str = msg.get("role").and_then(Value::as_str).unwrap_or("");
        let role = match role_str {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            other => {
                return Err(anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    &format!("Anthropic messages에서 지원하지 않는 role: {other}"),
                ));
            }
        };
        match msg.get("content") {
            Some(Value::String(s)) => {
                out.push(ChatMessage::new(role, s.replace(ds_core::IMAGE_MARKER, "")));
            }
            Some(Value::Array(blocks)) => {
                let mut text_parts: Vec<String> = Vec::new();
                let mut images: Vec<ChatImage> = Vec::new();
                let mut reasoning_parts: Vec<String> = Vec::new();
                let mut tool_calls: Vec<Value> = Vec::new();
                let mut tool_results: Vec<ChatMessage> = Vec::new();

                for block in blocks {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(Value::as_str) {
                                text_parts.push(t.replace(ds_core::IMAGE_MARKER, ""));
                            }
                        }
                        "thinking" => {
                            if role == Role::Assistant {
                                if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                                    if !t.is_empty() {
                                        reasoning_parts.push(t.to_string());
                                    }
                                }
                            }
                        }
                        "image" => {
                            if role != Role::User {
                                return Err(anthropic_error(
                                    StatusCode::BAD_REQUEST,
                                    "invalid_request_error",
                                    "이미지는 user 메시지에서만 지원합니다",
                                ));
                            }
                            let (img, placeholder) =
                                decode_anthropic_image(block, vision_max_tokens, model_kind)?;
                            images.push(img);
                            text_parts.push(placeholder);
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("toolu_0")
                                .to_string();
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .ok_or_else(|| {
                                    anthropic_error(
                                        StatusCode::BAD_REQUEST,
                                        "invalid_request_error",
                                        "tool_use.name 누락",
                                    )
                                })?
                                .to_string();
                            let input = block
                                .get("input")
                                .cloned()
                                .unwrap_or_else(|| json!({}));
                            let args_str = serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
                            tool_id_to_name.insert(id.clone(), name.clone());
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": args_str,
                                }
                            }));
                        }
                        "tool_result" => {
                            let tool_use_id = block
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .ok_or_else(|| {
                                    anthropic_error(
                                        StatusCode::BAD_REQUEST,
                                        "invalid_request_error",
                                        "tool_result.tool_use_id 누락",
                                    )
                                })?
                                .to_string();
                            let mut body_text = tool_result_content_text(block.get("content"));
                            if block.get("is_error").and_then(Value::as_bool) == Some(true)
                                && !body_text.starts_with("Error:")
                            {
                                body_text = format!("Error: {body_text}");
                            }
                            let mut tm = ChatMessage::new(Role::Tool, body_text);
                            tm.tool_call_id = Some(tool_use_id.clone());
                            tm.tool_name = tool_id_to_name.get(&tool_use_id).cloned();
                            tool_results.push(tm);
                        }
                        _ => {}
                    }
                }

                // user 턴에 tool_result가 있으면 먼저 Role::Tool 메시지로 방출하고, 남은 text/image가 있으면 user 메시지 추가
                let had_tool_results = !tool_results.is_empty();
                if had_tool_results {
                    out.extend(tool_results);
                }
                let sep = if images.is_empty() { "\n" } else { "" };
                let joined_text = text_parts.join(sep);
                if role == Role::Assistant
                    || !joined_text.is_empty()
                    || !images.is_empty()
                    || !had_tool_results
                {
                    let mut parsed = ChatMessage::new(role, joined_text).with_images(images);
                    if !tool_calls.is_empty() {
                        parsed.tool_calls = tool_calls;
                    }
                    if !reasoning_parts.is_empty() {
                        parsed = parsed.with_reasoning_content(reasoning_parts.join("\n"));
                    }
                    out.push(parsed);
                }
            }
            None | Some(Value::Null) => {
                out.push(ChatMessage::new(role, String::new()));
            }
            Some(_) => {
                return Err(anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "content는 문자열 또는 블록 배열이어야 합니다",
                ));
            }
        }
    }

    let (tools, tool_choice) = parse_anthropic_tools(req)?;
    if let Some(first) = out.first_mut() {
        first.tools = tools;
        first.tool_choice = tool_choice;
        if !first.tools.is_empty() {
            let text = std::str::from_utf8(body).unwrap_or("");
            first.tools_ordered =
                ds_core::glimmer_tools::ordered_tools_from_body(text, &first.tools);
        }
    }
    Ok(out)
}

/// OpenAI 스타일 도구 호출 JSON(`{"id","function":{"name","arguments"}}`)을
/// Anthropic `tool_use` 블록 `(id, name, input_json_string, input_value)`로 변환한다.
fn parse_tool_call_for_anthropic(raw: &str, idx: usize) -> Option<(String, String, String, Value)> {
    let v: Value = serde_json::from_str(raw).ok()?;
    let func = v.get("function")?;
    let name = func.get("name").and_then(Value::as_str)?.to_string();
    let id = v
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| {
            if s.starts_with("toolu_") {
                s.to_string()
            } else {
                format!("toolu_{s}")
            }
        })
        .unwrap_or_else(|| format!("toolu_{}_{idx}", now_secs()));
    let args_val = func.get("arguments");
    let (args_str, input_val) = match args_val {
        Some(Value::String(s)) => {
            let parsed = serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({}));
            let obj = if parsed.is_object() { parsed } else { json!({"value": parsed}) };
            let canonical = serde_json::to_string(&obj).unwrap_or_else(|_| "{}".into());
            (canonical, obj)
        }
        Some(Value::Object(_)) => {
            let obj = args_val.cloned().unwrap();
            let canonical = serde_json::to_string(&obj).unwrap_or_else(|_| "{}".into());
            (canonical, obj)
        }
        _ => ("{}".to_string(), json!({})),
    };
    Some((id, name, args_str, input_val))
}

/// 스트리밍 블록 상태 머신(thinking / text / tool_use 인덱스 자동 관리).
struct AnthropicStreamState {
    next_index: usize,
    open_block: Option<(usize, &'static str)>,
    tool_calls: usize,
}

impl AnthropicStreamState {
    fn new() -> Self {
        Self {
            next_index: 0,
            open_block: None,
            tool_calls: 0,
        }
    }

    fn close_open(&mut self, events: &mut Vec<Event>) {
        if let Some((idx, _)) = self.open_block.take() {
            events.push(
                Event::default()
                    .event("content_block_stop")
                    .data(json!({ "type": "content_block_stop", "index": idx }).to_string()),
            );
        }
    }

    fn push_delta(&mut self, channel: OutputChannel, piece: &str) -> Vec<Event> {
        let mut events = Vec::new();
        match channel {
            OutputChannel::Reasoning => {
                if self.open_block.map(|(_, k)| k) != Some("thinking") {
                    self.close_open(&mut events);
                    let idx = self.next_index;
                    self.next_index += 1;
                    self.open_block = Some((idx, "thinking"));
                    events.push(
                        Event::default().event("content_block_start").data(
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": { "type": "thinking", "thinking": "" },
                            })
                            .to_string(),
                        ),
                    );
                }
                let idx = self.open_block.unwrap().0;
                events.push(
                    Event::default().event("content_block_delta").data(
                        json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": { "type": "thinking_delta", "thinking": piece },
                        })
                        .to_string(),
                    ),
                );
            }
            OutputChannel::Content => {
                if self.open_block.map(|(_, k)| k) != Some("text") {
                    self.close_open(&mut events);
                    let idx = self.next_index;
                    self.next_index += 1;
                    self.open_block = Some((idx, "text"));
                    events.push(
                        Event::default().event("content_block_start").data(
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": { "type": "text", "text": "" },
                            })
                            .to_string(),
                        ),
                    );
                }
                let idx = self.open_block.unwrap().0;
                events.push(
                    Event::default().event("content_block_delta").data(
                        json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": { "type": "text_delta", "text": piece },
                        })
                        .to_string(),
                    ),
                );
            }
            OutputChannel::Tool => {
                if let Some((id, name, args_str, _)) =
                    parse_tool_call_for_anthropic(piece, self.tool_calls)
                {
                    self.close_open(&mut events);
                    let idx = self.next_index;
                    self.next_index += 1;
                    self.tool_calls += 1;
                    events.push(
                        Event::default().event("content_block_start").data(
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": id,
                                    "name": name,
                                    "input": {},
                                },
                            })
                            .to_string(),
                        ),
                    );
                    events.push(
                        Event::default().event("content_block_delta").data(
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": args_str,
                                },
                            })
                            .to_string(),
                        ),
                    );
                    events.push(
                        Event::default()
                            .event("content_block_stop")
                            .data(json!({ "type": "content_block_stop", "index": idx }).to_string()),
                    );
                }
            }
        }
        events
    }
}

/// `/v1/messages` 진입점. 공용 헬퍼 경로(본문 파싱·프롬프트 상한·대기열 429·타임아웃 504 등)의
/// 오류까지 모두 Anthropic 오류 형식으로 반환한다(SSE 200 응답은 그대로 통과).
pub(crate) async fn anthropic_messages(state: State<AppState>, body: Bytes) -> Response {
    let resp = anthropic_messages_inner(state, body).await;
    if resp.status().is_client_error() || resp.status().is_server_error() {
        to_anthropic_error(resp).await
    } else {
        resp
    }
}

async fn anthropic_messages_inner(State(state): State<AppState>, body: Bytes) -> Response {
    let req = match parse_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(state.model_id())
        .to_string();
    let messages = match parse_anthropic_messages(
        &req,
        &body,
        state.inner.vision_max_tokens,
        state.inner.model_kind,
    ) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let reasoning = match parse_anthropic_thinking(&req) {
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
    let penalties = match parse_penalties(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let stops = match parse_anthropic_stop_sequences(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let input_tokens_estimate = match state.check_prompt_limit(&messages, reasoning) {
        Ok(n) => n,
        Err(resp) => return resp,
    };
    let tools = messages.first().map(|m| m.tools.clone()).unwrap_or_default();
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let id = format!("msg_{}", now_secs());

    if stream {
        let initial_events = vec![Event::default().event("message_start").data(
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
        )];
        let stream_state = Arc::new(Mutex::new(AnthropicStreamState::new()));
        let delta_state = stream_state.clone();
        let stop_hit = Arc::new(AtomicBool::new(false));
        let done_stop = stop_hit.clone();
        let stop_matched: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let done_stop_matched = stop_matched.clone();
        let delta_event = move |channel: OutputChannel, piece: &str| {
            let mut st = delta_state.lock().expect("anthropic stream state lock");
            st.push_delta(channel, piece)
        };
        let done_events = move |result: Result<CompletionStats, (StatusCode, String)>| match result {
            Ok(stats) => {
                let mut events = Vec::new();
                let tool_calls = {
                    let mut st = stream_state.lock().expect("anthropic stream state lock");
                    st.close_open(&mut events);
                    st.tool_calls
                };
                let stop_reason = if tool_calls > 0 {
                    "tool_use"
                } else if done_stop.load(Ordering::Relaxed) {
                    "stop_sequence"
                } else if stats.reached_length {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                let stop_sequence = done_stop_matched.lock().ok().and_then(|g| g.clone());
                events.push(Event::default().event("message_delta").data(
                    json!({
                        "type": "message_delta",
                        "delta": { "stop_reason": stop_reason, "stop_sequence": stop_sequence },
                        "usage": {
                            "input_tokens": prompt_tokens(&stats),
                            "output_tokens": stats.decode_toks,
                            "cache_read_input_tokens": stats.cached_toks,
                        },
                        "ds_sm86": stats_json(&stats),
                    })
                    .to_string(),
                ));
                events.push(
                    Event::default()
                        .event("message_stop")
                        .data(json!({ "type": "message_stop" }).to_string()),
                );
                events
            }
            Err((code, message)) => {
                eprintln!("[ds-server][anthropic-sse-error] status={} {message}", code.as_u16());
                vec![anthropic_sse_error(anthropic_error_type(code), &message)]
            }
        };
        return match spawn_streaming_response_with_stop(
            &state,
            messages,
            max_tokens,
            sampler,
            reasoning,
            initial_events,
            stops,
            stop_hit,
            Some(stop_matched),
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
    let mut tool_blocks = Vec::new();
    if let Some(mut parser) = OutputParser::new(template, state.inner.model_kind, reasoning, &tools) {
        let mut deltas = parser.feed(&stats.output);
        deltas.extend(parser.finish());
        for delta in deltas {
            match delta.channel {
                OutputChannel::Reasoning => reasoning_text.push_str(&delta.text),
                OutputChannel::Content => answer.push_str(&delta.text),
                OutputChannel::Tool => {
                    if let Some((tid, name, _, input_val)) =
                        parse_tool_call_for_anthropic(&delta.text, tool_blocks.len())
                    {
                        tool_blocks.push(json!({
                            "type": "tool_use",
                            "id": tid,
                            "name": name,
                            "input": input_val,
                        }));
                    }
                }
            }
        }
    } else {
        answer = stats.output.clone();
    }
    let mut filter = ContentStopFilter::new(stops);
    let mut visible = filter.push(&answer);
    visible.push_str(&filter.finish());

    let mut content = Vec::new();
    if !reasoning_text.is_empty() {
        content.push(json!({ "type": "thinking", "thinking": reasoning_text }));
    }
    if !visible.is_empty() || (content.is_empty() && tool_blocks.is_empty()) {
        content.push(json!({ "type": "text", "text": visible }));
    }
    content.extend(tool_blocks.iter().cloned());

    let stop_reason = if !tool_blocks.is_empty() {
        "tool_use"
    } else if filter.hit {
        "stop_sequence"
    } else if stats.reached_length {
        "max_tokens"
    } else {
        "end_turn"
    };
    let stop_sequence = filter.matched.clone();

    Json(json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": prompt_tokens(&stats),
            "output_tokens": stats.decode_toks,
            "cache_read_input_tokens": stats.cached_toks,
        },
        "ds_sm86": stats_json(&stats),
    }))
    .into_response()
}
