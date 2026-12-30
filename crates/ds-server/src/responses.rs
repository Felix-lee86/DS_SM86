//! OpenAI Responses API (`/v1/responses`) 구현.
//!
//! OpenAI 공식 Responses API 스펙(문자열/구조화 `input`, `instructions`, `tools`,
//! `tool_choice`, `max_output_tokens`, `reasoning.effort`, `text.format`, 비스트리밍
//! `object: "response"` 및 전체 SSE 이벤트 라이프사이클)을 제공한다.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use axum::Json;
use ds_core::{ChatMessage, OutputChannel, ReasoningEffort, Role};
use ds_models::models::ModelKind;
use ds_models::CompletionStats;
use serde_json::{json, Value};

use crate::{
    chat_template_for, json_error, now_secs, parse_body, parse_content_for_kind, parse_max_tokens,
    parse_penalties, parse_sampler_config, parse_stop, prompt_tokens, spawn_streaming_response,
    sse_response, stats_json, AppState, ContentStopFilter, OutputParser,
};

fn parse_responses_reasoning(req: &Value) -> Result<ReasoningEffort, Response> {
    let Some(r) = req.get("reasoning") else {
        return Ok(ReasoningEffort::None);
    };
    if r.is_null() {
        return Ok(ReasoningEffort::None);
    }
    let obj = r
        .as_object()
        .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "reasoning은 객체여야 합니다"))?;
    let Some(effort) = obj.get("effort") else {
        return Ok(ReasoningEffort::Medium);
    };
    if effort.is_null() {
        return Ok(ReasoningEffort::None);
    }
    let s = effort
        .as_str()
        .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "reasoning.effort는 문자열이어야 합니다"))?;
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "off" => Ok(ReasoningEffort::None),
        "low" => Ok(ReasoningEffort::Low),
        "medium" => Ok(ReasoningEffort::Medium),
        "high" | "max" => Ok(ReasoningEffort::High),
        other => Err(json_error(
            StatusCode::BAD_REQUEST,
            &format!("지원하지 않는 reasoning.effort: {other}"),
        )),
    }
}

fn parse_responses_max_tokens(req: &Value) -> Result<Option<usize>, Response> {
    if let Some(v) = req.get("max_output_tokens") {
        if !v.is_null() {
            let n = v.as_u64().filter(|&x| x >= 1).ok_or_else(|| {
                json_error(
                    StatusCode::BAD_REQUEST,
                    "max_output_tokens는 양의 정수여야 합니다",
                )
            })?;
            return Ok(Some(n as usize));
        }
    }
    parse_max_tokens(req)
}

fn validate_responses_text_format(req: &Value) -> Result<Option<Value>, Response> {
    let Some(text) = req.get("text") else {
        return Ok(None);
    };
    if text.is_null() {
        return Ok(None);
    }
    let obj = text
        .as_object()
        .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "text는 객체여야 합니다"))?;
    let Some(fmt) = obj.get("format") else {
        return Ok(None);
    };
    if fmt.is_null() {
        return Ok(None);
    }
    let fmt_obj = fmt
        .as_object()
        .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "text.format은 객체여야 합니다"))?;
    let kind = fmt_obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "text.format.type 누락"))?;
    match kind {
        "text" | "json_object" => Ok(Some(fmt.clone())),
        "json_schema" => {
            if !fmt_obj.get("schema").is_some_and(Value::is_object) {
                return Err(json_error(
                    StatusCode::BAD_REQUEST,
                    "text.format(json_schema)에는 schema 객체가 필요합니다",
                ));
            }
            // 미해결 $ref·잘못된 스키마는 스트리밍 시작 전에 400으로 막는다(평면 Responses 형식 그대로 파싱).
            ds_core::parse_response_format(Some(fmt)).map_err(|e| json_error(StatusCode::BAD_REQUEST, &e))?;
            Ok(Some(fmt.clone()))
        }
        other => Err(json_error(
            StatusCode::BAD_REQUEST,
            &format!("지원하지 않는 text.format.type: {other}"),
        )),
    }
}

fn parse_responses_tools(req: &Value) -> Result<(Vec<Value>, Option<Value>), Response> {
    let mut tools = Vec::new();
    if let Some(raw_tools) = req.get("tools") {
        if !raw_tools.is_null() {
            let arr = raw_tools
                .as_array()
                .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "tools는 배열이어야 합니다"))?;
            for t in arr {
                if let Some(f) = t.get("function") {
                    if f.is_object() {
                        tools.push(t.clone());
                        continue;
                    }
                }
                let kind = t.get("type").and_then(Value::as_str).unwrap_or("function");
                if kind == "function" {
                    let name = t
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "function 도구에 name 누락"))?;
                    let desc = t.get("description").and_then(Value::as_str).unwrap_or("");
                    let params = t
                        .get("parameters")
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
                }
            }
        }
    }
    let choice = req.get("tool_choice");
    match choice {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => match s.as_str() {
            "none" => tools.clear(),
            "auto" | "required" => {}
            other => {
                return Err(json_error(
                    StatusCode::BAD_REQUEST,
                    &format!("지원하지 않는 tool_choice: {other}"),
                ));
            }
        },
        Some(Value::Object(obj)) => {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| obj.get("function").and_then(|f| f.get("name")).and_then(Value::as_str))
                .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "tool_choice 함수 이름 누락"))?;
            tools.retain(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    == Some(name)
            });
            if tools.is_empty() {
                return Err(json_error(StatusCode::BAD_REQUEST, "선택한 도구가 없습니다"));
            }
        }
        _ => return Err(json_error(StatusCode::BAD_REQUEST, "잘못된 tool_choice")),
    }
    Ok((tools, choice.cloned()))
}

pub(crate) fn parse_responses_input(
    req: &Value,
    body: &[u8],
    vision_max_tokens: Option<usize>,
    model_kind: ModelKind,
) -> Result<Vec<ChatMessage>, Response> {
    let mut out = Vec::new();
    if let Some(inst) = req.get("instructions") {
        if !inst.is_null() {
            let s = inst.as_str().ok_or_else(|| {
                json_error(StatusCode::BAD_REQUEST, "instructions는 문자열이어야 합니다")
            })?;
            if !s.is_empty() {
                out.push(ChatMessage::system(s));
            }
        }
    }

    let input = req
        .get("input")
        .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "input 필드가 필요합니다"))?;
    let mut call_names: std::collections::HashMap<String, String> = std::collections::HashMap::new();

    match input {
        Value::String(s) => {
            if s.is_empty() {
                return Err(json_error(StatusCode::BAD_REQUEST, "input이 비어 있습니다"));
            }
            out.push(ChatMessage::user(s.replace(ds_core::IMAGE_MARKER, "")));
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err(json_error(StatusCode::BAD_REQUEST, "input 배열이 비어 있습니다"));
            }
            for item in items {
                let item_type = item.get("type").and_then(Value::as_str).unwrap_or("message");
                match item_type {
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("call_0")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "function_call.name 누락"))?
                            .to_string();
                        let args = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => "{}".to_string(),
                        };
                        call_names.insert(call_id.clone(), name.clone());
                        let mut msg = ChatMessage::new(Role::Assistant, String::new());
                        msg.tool_calls = vec![json!({
                            "id": call_id,
                            "type": "function",
                            "function": { "name": name, "arguments": args }
                        })];
                        out.push(msg);
                    }
                    "function_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .ok_or_else(|| json_error(StatusCode::BAD_REQUEST, "function_call_output.call_id 누락"))?
                            .to_string();
                        let output_str = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => String::new(),
                        };
                        let mut msg = ChatMessage::new(Role::Tool, output_str);
                        msg.tool_call_id = Some(call_id.clone());
                        msg.tool_name = call_names.get(&call_id).cloned();
                        out.push(msg);
                    }
                    _ => {
                        let role_str = item.get("role").and_then(Value::as_str).unwrap_or("user");
                        let role = match role_str {
                            "system" => Role::System,
                            "developer" => Role::Developer,
                            "user" => Role::User,
                            "assistant" => Role::Assistant,
                            "tool" => Role::Tool,
                            other => {
                                return Err(json_error(
                                    StatusCode::BAD_REQUEST,
                                    &format!("지원하지 않는 role: {other}"),
                                ));
                            }
                        };
                        let (text, images) = parse_content_for_kind(
                            item.get("content"),
                            vision_max_tokens,
                            role == Role::User,
                            model_kind,
                        )?;
                        out.push(ChatMessage::new(role, text).with_images(images));
                    }
                }
            }
        }
        _ => {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "input은 문자열 또는 항목 배열이어야 합니다",
            ));
        }
    }

    if out.is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "유효한 입력 메시지가 없습니다"));
    }

    let (tools, tool_choice) = parse_responses_tools(req)?;
    let text_format = validate_responses_text_format(req)?;
    if let Some(first) = out.first_mut() {
        first.tools = tools;
        first.tool_choice = tool_choice;
        if text_format.is_some() {
            first.response_format = text_format;
        }
        if !first.tools.is_empty() {
            let text = std::str::from_utf8(body).unwrap_or("");
            first.tools_ordered =
                ds_core::glimmer_tools::ordered_tools_from_body(text, &first.tools);
        }
    }
    Ok(out)
}

fn parse_tool_call_for_responses(raw: &str, idx: usize) -> Option<(String, String, String, String)> {
    let v: Value = serde_json::from_str(raw).ok()?;
    let func = v.get("function")?;
    let name = func.get("name").and_then(Value::as_str)?.to_string();
    let call_id = v
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("call_{}_{idx}", now_secs()));
    let item_id = format!("fc_{}_{idx}", now_secs());
    let args = match func.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => "{}".to_string(),
    };
    Some((item_id, call_id, name, args))
}

fn build_response_object(
    id: &str,
    created_at: u64,
    model: &str,
    status: &str,
    incomplete_reason: Option<&str>,
    output_items: Vec<Value>,
    output_text: &str,
    stats: Option<&CompletionStats>,
) -> Value {
    let usage = match stats {
        Some(st) => {
            let inp = prompt_tokens(st);
            let out = st.decode_toks;
            json!({
                "input_tokens": inp,
                "output_tokens": out,
                "total_tokens": inp + out,
                "input_tokens_details": { "cached_tokens": st.cached_toks },
                "output_tokens_details": { "reasoning_tokens": 0 },
            })
        }
        None => Value::Null,
    };
    let mut obj = json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "incomplete_details": incomplete_reason.map(|r| json!({"reason": r})),
        "model": model,
        "output": output_items,
        "output_text": output_text,
        "usage": usage,
    });
    if let Some(st) = stats {
        obj["ds_sm86"] = stats_json(st);
    }
    obj
}

struct ResponsesStreamState {
    resp_id: String,
    msg_id: String,
    reasoning_id: String,
    next_output_index: usize,
    reasoning_index: Option<usize>,
    reasoning_text: String,
    message_index: Option<usize>,
    output_text: String,
    tool_items: Vec<Value>,
}

impl ResponsesStreamState {
    fn new(resp_id: String, created_at: u64) -> Self {
        Self {
            resp_id,
            msg_id: format!("msg_{created_at}"),
            reasoning_id: format!("rs_{created_at}"),
            next_output_index: 0,
            reasoning_index: None,
            reasoning_text: String::new(),
            message_index: None,
            output_text: String::new(),
            tool_items: Vec::new(),
        }
    }

    fn ensure_reasoning(&mut self, events: &mut Vec<Event>) -> usize {
        if let Some(idx) = self.reasoning_index {
            return idx;
        }
        let idx = self.next_output_index;
        self.next_output_index += 1;
        self.reasoning_index = Some(idx);
        events.push(Event::default().event("response.output_item.added").data(
            json!({
                "type": "response.output_item.added",
                "output_index": idx,
                "item": {
                    "id": &self.reasoning_id,
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                },
            })
            .to_string(),
        ));
        idx
    }

    fn ensure_message(&mut self, events: &mut Vec<Event>) -> usize {
        if let Some(idx) = self.message_index {
            return idx;
        }
        let idx = self.next_output_index;
        self.next_output_index += 1;
        self.message_index = Some(idx);
        events.push(Event::default().event("response.output_item.added").data(
            json!({
                "type": "response.output_item.added",
                "output_index": idx,
                "item": {
                    "id": &self.msg_id,
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            })
            .to_string(),
        ));
        events.push(Event::default().event("response.content_part.added").data(
            json!({
                "type": "response.content_part.added",
                "item_id": &self.msg_id,
                "output_index": idx,
                "content_index": 0,
                "part": { "type": "output_text", "text": "", "annotations": [] },
            })
            .to_string(),
        ));
        idx
    }

    fn push_delta(&mut self, channel: OutputChannel, piece: &str) -> Vec<Event> {
        let mut events = Vec::new();
        match channel {
            OutputChannel::Reasoning => {
                let idx = self.ensure_reasoning(&mut events);
                self.reasoning_text.push_str(piece);
                events.push(
                    Event::default()
                        .event("response.reasoning_summary_text.delta")
                        .data(
                            json!({
                                "type": "response.reasoning_summary_text.delta",
                                "item_id": &self.reasoning_id,
                                "output_index": idx,
                                "summary_index": 0,
                                "delta": piece,
                            })
                            .to_string(),
                        ),
                );
            }
            OutputChannel::Content => {
                let idx = self.ensure_message(&mut events);
                self.output_text.push_str(piece);
                events.push(Event::default().event("response.output_text.delta").data(
                    json!({
                        "type": "response.output_text.delta",
                        "item_id": &self.msg_id,
                        "output_index": idx,
                        "content_index": 0,
                        "delta": piece,
                    })
                    .to_string(),
                ));
            }
            OutputChannel::Tool => {
                if let Some((item_id, call_id, name, args)) =
                    parse_tool_call_for_responses(piece, self.tool_items.len())
                {
                    let idx = self.next_output_index;
                    self.next_output_index += 1;
                    events.push(Event::default().event("response.output_item.added").data(
                        json!({
                            "type": "response.output_item.added",
                            "output_index": idx,
                            "item": {
                                "id": &item_id,
                                "type": "function_call",
                                "status": "in_progress",
                                "call_id": &call_id,
                                "name": &name,
                                "arguments": "",
                            },
                        })
                        .to_string(),
                    ));
                    events.push(
                        Event::default()
                            .event("response.function_call_arguments.delta")
                            .data(
                                json!({
                                    "type": "response.function_call_arguments.delta",
                                    "item_id": &item_id,
                                    "output_index": idx,
                                    "delta": &args,
                                })
                                .to_string(),
                            ),
                    );
                    events.push(
                        Event::default()
                            .event("response.function_call_arguments.done")
                            .data(
                                json!({
                                    "type": "response.function_call_arguments.done",
                                    "item_id": &item_id,
                                    "output_index": idx,
                                    "arguments": &args,
                                })
                                .to_string(),
                            ),
                    );
                    let done_item = json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": "completed",
                        "call_id": call_id,
                        "name": name,
                        "arguments": args,
                    });
                    events.push(Event::default().event("response.output_item.done").data(
                        json!({
                            "type": "response.output_item.done",
                            "output_index": idx,
                            "item": &done_item,
                        })
                        .to_string(),
                    ));
                    self.tool_items.push(done_item);
                }
            }
        }
        events
    }

    fn finish_items(&mut self, events: &mut Vec<Event>) -> Vec<Value> {
        let mut final_items = Vec::new();
        if let Some(idx) = self.reasoning_index {
            let item = json!({
                "id": &self.reasoning_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{ "type": "summary_text", "text": &self.reasoning_text }],
            });
            events.push(Event::default().event("response.output_item.done").data(
                json!({
                    "type": "response.output_item.done",
                    "output_index": idx,
                    "item": &item,
                })
                .to_string(),
            ));
            final_items.push(item);
        }
        if let Some(idx) = self.message_index {
            events.push(Event::default().event("response.output_text.done").data(
                json!({
                    "type": "response.output_text.done",
                    "item_id": &self.msg_id,
                    "output_index": idx,
                    "content_index": 0,
                    "text": &self.output_text,
                })
                .to_string(),
            ));
            events.push(Event::default().event("response.content_part.done").data(
                json!({
                    "type": "response.content_part.done",
                    "item_id": &self.msg_id,
                    "output_index": idx,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": &self.output_text, "annotations": [] },
                })
                .to_string(),
            ));
            let item = json!({
                "id": &self.msg_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": &self.output_text, "annotations": [] }],
            });
            events.push(Event::default().event("response.output_item.done").data(
                json!({
                    "type": "response.output_item.done",
                    "output_index": idx,
                    "item": &item,
                })
                .to_string(),
            ));
            final_items.push(item);
        }
        final_items.extend(self.tool_items.iter().cloned());
        final_items
    }
}

pub(crate) async fn openai_responses(State(state): State<AppState>, body: Bytes) -> Response {
    let req = match parse_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(state.model_id())
        .to_string();
    let messages = match parse_responses_input(
        &req,
        &body,
        state.inner.vision_max_tokens,
        state.inner.model_kind,
    ) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let reasoning = match parse_responses_reasoning(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let max_tokens = match parse_responses_max_tokens(&req) {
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
    let stops = match parse_stop(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if let Err(resp) = state.check_prompt_limit(&messages, reasoning) {
        return resp;
    }
    let tools = messages.first().map(|m| m.tools.clone()).unwrap_or_default();
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let created_at = now_secs();
    let resp_id = format!("resp_{created_at}");

    if stream {
        let initial_resp = build_response_object(
            &resp_id,
            created_at,
            &model,
            "in_progress",
            None,
            Vec::new(),
            "",
            None,
        );
        let initial_events = vec![
            Event::default().event("response.created").data(
                json!({
                    "type": "response.created",
                    "response": &initial_resp,
                })
                .to_string(),
            ),
            Event::default().event("response.in_progress").data(
                json!({
                    "type": "response.in_progress",
                    "response": &initial_resp,
                })
                .to_string(),
            ),
        ];
        let stream_state = Arc::new(Mutex::new(ResponsesStreamState::new(
            resp_id.clone(),
            created_at,
        )));
        let delta_state = stream_state.clone();
        let stop_hit = Arc::new(AtomicBool::new(false));
        let done_stop = stop_hit.clone();
        let delta_event = move |channel: OutputChannel, piece: &str| {
            let mut st = delta_state.lock().expect("responses stream state lock");
            st.push_delta(channel, piece)
        };
        let done_model = model.clone();
        let done_events = move |result: Result<CompletionStats, (StatusCode, String)>| match result {
            Ok(stats) => {
                let mut events = Vec::new();
                let mut st = stream_state.lock().expect("responses stream state lock");
                let items = st.finish_items(&mut events);
                let incomplete = stats.reached_length && !done_stop.load(Ordering::Relaxed);
                let (status, reason, ev_name) = if incomplete {
                    ("incomplete", Some("max_output_tokens"), "response.incomplete")
                } else {
                    ("completed", None, "response.completed")
                };
                let resp_obj = build_response_object(
                    &st.resp_id,
                    created_at,
                    &done_model,
                    status,
                    reason,
                    items,
                    &st.output_text,
                    Some(&stats),
                );
                events.push(Event::default().event(ev_name).data(
                    json!({
                        "type": ev_name,
                        "response": resp_obj,
                    })
                    .to_string(),
                ));
                events
            }
            Err((code, message)) => {
                eprintln!("[ds-server][responses-sse-error] status={} {message}", code.as_u16());
                let st = stream_state.lock().expect("responses stream state lock");
                let mut failed = build_response_object(
                    &st.resp_id,
                    created_at,
                    &done_model,
                    "failed",
                    None,
                    Vec::new(),
                    "",
                    None,
                );
                failed["error"] = json!({ "code": code.as_u16().to_string(), "message": message });
                vec![Event::default().event("response.failed").data(
                    json!({
                        "type": "response.failed",
                        "response": failed,
                    })
                    .to_string(),
                )]
            }
        };
        return match spawn_streaming_response(
            &state,
            messages,
            max_tokens,
            sampler,
            reasoning,
            initial_events,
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
    let mut tool_items = Vec::new();
    if let Some(mut parser) = OutputParser::new(template, state.inner.model_kind, reasoning, &tools) {
        let mut deltas = parser.feed(&stats.output);
        deltas.extend(parser.finish());
        for delta in deltas {
            match delta.channel {
                OutputChannel::Reasoning => reasoning_text.push_str(&delta.text),
                OutputChannel::Content => answer.push_str(&delta.text),
                OutputChannel::Tool => {
                    if let Some((item_id, call_id, name, args)) =
                        parse_tool_call_for_responses(&delta.text, tool_items.len())
                    {
                        tool_items.push(json!({
                            "id": item_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": call_id,
                            "name": name,
                            "arguments": args,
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

    let mut output_items = Vec::new();
    if !reasoning_text.is_empty() {
        output_items.push(json!({
            "id": format!("rs_{created_at}"),
            "type": "reasoning",
            "status": "completed",
            "summary": [{ "type": "summary_text", "text": reasoning_text }],
        }));
    }
    if !visible.is_empty() || tool_items.is_empty() {
        output_items.push(json!({
            "id": format!("msg_{created_at}"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": visible, "annotations": [] }],
        }));
    }
    output_items.extend(tool_items);

    let (status, reason) = if stats.reached_length && !filter.hit {
        ("incomplete", Some("max_output_tokens"))
    } else {
        ("completed", None)
    };
    Json(build_response_object(
        &resp_id,
        created_at,
        &model,
        status,
        reason,
        output_items,
        &visible,
        Some(&stats),
    ))
    .into_response()
}
