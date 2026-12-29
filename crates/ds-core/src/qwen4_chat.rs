//! Qwen4 전용 채팅 템플릿 렌더러·`<think>`/`<tool_call>` 출력 파서.
//!
//! 공식 `chat_template.jinja`(Qwen4-35B-A3B)를 그대로 반영한다. Muse Glimmer 경로
//! (`chat_template.rs`·`glimmer_tools.rs`)와는 타입(`ReasoningEffort`·`OutputChannel`·
//! `ChannelDelta`)만 읽기 전용으로 공유하고 로직은 완전히 분리한다.
//!
//! - 렌더링: `<|im_start|>role\n본문<|im_end|>\n`. 맨 앞에 항상
//!   `system\nReasoning effort is set to {effort}.`(+도구 블록) 메시지가 붙는다.
//! - 사고: 생성 프롬프트는 `<|im_start|>assistant\n<think>`로 끝나고(effort=off면 `</think>`까지),
//!   모델 출력은 `사고</think>답변[<tool_call>…]` 순서다.
//! - 도구: `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`.
//!
//! 요청 원문의 도구 스키마·이전 턴 도구 호출 인자 키 순서는 [`crate::ordered_json::OJson`]으로
//! 보존한다(`tools_ordered`가 비어 있을 때만 `serde_json::Value`로 폴백).

use serde_json::Value;

use crate::chat_template::{ChannelDelta, OutputChannel, ReasoningEffort};
use crate::error::{EngineError, Result};
use crate::ordered_json::OJson;
use crate::tokenizer::{ChatMessage, Role};

/// `<think>` 토큰 ID.
pub const QWEN4_THINK_OPEN_ID: u32 = 248068;
/// `</think>` 토큰 ID.
pub const QWEN4_THINK_CLOSE_ID: u32 = 248069;
/// `<tool_call>` 토큰 ID.
pub const QWEN4_TOOL_CALL_OPEN_ID: u32 = 248058;
/// `</tool_call>` 토큰 ID.
pub const QWEN4_TOOL_CALL_CLOSE_ID: u32 = 248059;

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const IM_END: &str = "<|im_end|>";
const END_OF_TEXT: &str = "<|endoftext|>";

fn chat_err(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("qwen4_chat: {}", msg.into()))
}

/// Qwen4 렌더링 옵션.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4ChatOptions {
    /// `None`이면 템플릿 기본값 `high`. `Some(ReasoningEffort::None)`은 `off`.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// 마지막 턴에 `<|im_start|>assistant\n<think>`를 붙인다.
    pub add_generation_prompt: bool,
    /// `false`면 마지막 user 턴 이전 assistant의 reasoning을 제거한다(템플릿 기본 `true`).
    pub preserve_thinking: bool,
}

impl Default for Qwen4ChatOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: None,
            add_generation_prompt: true,
            preserve_thinking: true,
        }
    }
}

/// 템플릿이 허용하는 effort 문자열(`xhigh`/`high`/`low`/`off`)로 변환한다.
///
/// 공식 템플릿은 `medium`을 지원하지 않고 예외를 던진다. 요청 단계에서 `Medium`이
/// 들어와도 실패시키지 않도록, 지원하는 이웃 중 템플릿 기본값인 `high`로 안전하게 매핑한다.
pub fn qwen4_effort_str(effort: Option<ReasoningEffort>) -> &'static str {
    match effort {
        None => "high",
        Some(ReasoningEffort::None) => "off",
        Some(ReasoningEffort::Low) => "low",
        // 공식 규약 미지원 → 기본값 high로 매핑.
        Some(ReasoningEffort::Medium) | Some(ReasoningEffort::High) => "high",
        Some(ReasoningEffort::XHigh) => "xhigh",
    }
}

/// 파이썬 `json.dumps(x, ensure_ascii=False)`와 같은 구분자(`", "`·`": "`)의 JSON 직렬화.
fn tojson(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => out.push_str(&serde_json::to_string(s).expect("string json")),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(key).expect("key json"));
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

/// `# Tools` 블록(`render_tools` 매크로).
///
/// `ordered`에 요청 원문 키 순서가 담겨 있으면(`OJson::Obj`) 그대로 `py_json()`으로 직렬화하고,
/// 없거나 `OJson::Null`이면 `Value` 직렬화로 폴백한다.
fn render_tools_ordered(tools: &[Value], ordered: &[OJson]) -> Result<String> {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for (idx, tool) in tools.iter().enumerate() {
        let Some(map) = tool.as_object() else {
            return Err(chat_err(format!(
                "Unexpected tool spec {tool}. Expected a function schema dict."
            )));
        };
        let ord = ordered.get(idx).filter(|o| matches!(o, OJson::Obj(_)));
        // 래핑 분기는 파이썬 dict 삽입 순서(`type` → `function`)를 문자열로 직접 구성한다.
        let rendered = if map.get("type").and_then(Value::as_str) == Some("function")
            && map.contains_key("function")
        {
            match ord {
                Some(o) => o.py_json(),
                None => tojson(tool),
            }
        } else if let Some(function) = map.get("function") {
            let fn_json = match ord.and_then(|o| o.get("function")) {
                Some(o) => o.py_json(),
                None => tojson(function),
            };
            format!("{{\"type\": \"function\", \"function\": {fn_json}}}")
        } else {
            let fn_json = match ord {
                Some(o) => o.py_json(),
                None => tojson(tool),
            };
            format!("{{\"type\": \"function\", \"function\": {fn_json}}}")
        };
        out.push_str(&rendered);
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    Ok(out)
}

/// assistant `tool_calls` 렌더링(`render_tool_calls` 매크로).
fn render_tool_calls(calls: &[Value]) -> Result<String> {
    let mut out = String::new();
    for call in calls {
        let function = call.get("function").filter(|f| f.is_object()).unwrap_or(call);
        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
        // 템플릿은 dict만 허용한다. OpenAI 형식(JSON 문자열)은 OJson으로 파싱해 파라미터 키 순서를 보존한다.
        let ordered_args: Option<OJson> = match function.get("arguments") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if s.trim().is_empty() => None,
            Some(Value::String(s)) => {
                let parsed = OJson::parse(s)
                    .filter(|v| matches!(v, OJson::Obj(_)))
                    .ok_or_else(|| chat_err("Unexpected argument types. Expected dict."))?;
                Some(parsed)
            }
            Some(v) if v.is_object() => Some(OJson::from_value(v)),
            Some(_) => return Err(chat_err("Unexpected argument types. Expected dict.")),
        };
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        if let Some(OJson::Obj(entries)) = ordered_args {
            for (key, value) in entries {
                out.push_str("<parameter=");
                out.push_str(&key);
                out.push_str(">\n");
                match value {
                    OJson::Str(s) => out.push_str(&s),
                    other => out.push_str(&other.py_json()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(out)
}

/// `tool_calls[].id`를 문자열로 변환한다(없으면 `None`).
fn call_id(call: &Value) -> Option<String> {
    match call.get("id")? {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        other => Some(other.to_string()),
    }
}

fn flush_tool_run<'a>(
    ordered: &mut Vec<&'a ChatMessage>,
    pending: &mut Vec<(usize, &'a ChatMessage)>,
    unresolved: &mut bool,
) {
    if !*unresolved {
        pending.sort_by_key(|(pos, _)| *pos); // 안정 정렬
    }
    ordered.extend(pending.drain(..).map(|(_, m)| m));
    *unresolved = false;
}

/// 연속된 `tool` 결과를 직전 assistant `tool_calls` 순서로 정렬한다.
/// `tool_call_id`가 하나라도 매칭되지 않으면 그 구간은 입력 순서를 유지한다.
fn order_messages(messages: &[ChatMessage]) -> Vec<&ChatMessage> {
    let mut ordered: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(usize, &ChatMessage)> = Vec::new();
    let mut unresolved = false;
    for message in messages {
        if message.role != Role::Tool {
            flush_tool_run(&mut ordered, &mut pending, &mut unresolved);
            if message.role == Role::Assistant {
                call_ids = message.tool_calls.iter().filter_map(call_id).collect();
            }
            ordered.push(message);
        } else {
            let position = message
                .tool_call_id
                .as_deref()
                .and_then(|cid| call_ids.iter().position(|id| id == cid));
            let position = position.unwrap_or_else(|| {
                unresolved = true;
                usize::MAX
            });
            pending.push((position, message));
        }
    }
    flush_tool_run(&mut ordered, &mut pending, &mut unresolved);
    ordered
}

/// Qwen4 채팅 프롬프트를 렌더링한다(`chat_template.jinja`와 문자 단위 동일).
pub fn render_qwen4_chat(
    messages: &[ChatMessage],
    tools: &[Value],
    options: &Qwen4ChatOptions,
) -> Result<String> {
    let effort = qwen4_effort_str(options.reasoning_effort);
    let mut out = String::new();
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if !tools.is_empty() {
        let ordered = messages
            .first()
            .map(|m| m.tools_ordered.as_slice())
            .unwrap_or(&[]);
        out.push_str("\n\n");
        out.push_str(&render_tools_ordered(tools, ordered)?);
    }
    if let Some(rf) = messages.first().and_then(|m| m.response_format.as_ref()) {
        if let Ok(Some(fmt)) = crate::json_grammar::parse_response_format(Some(rf)) {
            if let Some(guidance) = fmt.prompt_guidance() {
                out.push_str("\n\n");
                out.push_str(&guidance);
            }
        }
    }
    out.push_str("<|im_end|>\n");

    let ordered = order_messages(messages);
    let last_user = if options.preserve_thinking {
        None
    } else {
        ordered.iter().rposition(|m| m.role == Role::User)
    };
    for (index, message) in ordered.iter().enumerate() {
        match message.role {
            Role::System | Role::Developer => {
                out.push_str("<|im_start|>system\n");
                out.push_str(&message.content);
                out.push_str("<|im_end|>\n");
            }
            Role::User => {
                out.push_str("<|im_start|>user\n");
                if message.content.contains(crate::IMAGE_MARKER) {
                    out.push_str(&message.content.replace(
                        crate::IMAGE_MARKER,
                        "<|vision_start|><|image_pad|><|vision_end|>",
                    ));
                } else {
                    out.push_str(&message.content);
                }
                out.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                let reasoning = match (&message.reasoning_content, last_user) {
                    (Some(_), Some(last)) if index < last => "",
                    (Some(r), _) => r.trim(),
                    (None, _) => "",
                };
                out.push_str("<|im_start|>assistant\n<think>");
                // effort=off 이고 reasoning이 비면 `</think>`를 선채움하고, 그 외에는 `reasoning</think>`.
                // 두 경우 모두 결과 문자열은 `reasoning + </think>`로 동일하다.
                out.push_str(reasoning);
                out.push_str("</think>");
                out.push_str(message.content.trim());
                if !message.tool_calls.is_empty() {
                    out.push_str(&render_tool_calls(&message.tool_calls)?);
                }
                out.push_str("<|im_end|>\n");
            }
            Role::Tool => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&message.content);
                out.push_str("\n<|im_end|>\n");
            }
        }
    }
    if options.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 도구 호출 파서
// ---------------------------------------------------------------------------

/// 모델이 생성한 도구 호출 1건(파라미터는 원문 그대로, 선언 순서 유지).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4ToolCall {
    pub name: String,
    pub params: Vec<(String, String)>,
}

impl Qwen4ToolCall {
    /// OpenAI `arguments` 객체. 값이 JSON 객체·배열·숫자·불리언·null로 해석되면 그 값,
    /// 아니면 문자열로 둔다(템플릿이 문자열 인자는 따옴표 없이, 그 외는 `tojson`으로 렌더링하므로).
    pub fn arguments(&self) -> Value {
        let mut map = serde_json::Map::new();
        for (key, raw) in &self.params {
            let value = match serde_json::from_str::<Value>(raw.trim()) {
                Ok(v) if !v.is_string() => v,
                _ => Value::String(raw.clone()),
            };
            map.insert(key.clone(), value);
        }
        Value::Object(map)
    }

    /// OpenAI `function.arguments`(JSON 문자열).
    pub fn arguments_json(&self) -> String {
        serde_json::to_string(&self.arguments()).unwrap_or_else(|_| "{}".to_string())
    }
}

/// 한 줄 개행(`\n` 또는 `\r\n`)을 앞뒤에서 최대 1개씩 제거한다.
fn strip_one_newline(raw: &str) -> &str {
    let s = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

/// `<function=NAME>…</function>` 블록을 순서대로 파싱한다(`<tool_call>` 래퍼는 있어도 없어도 된다).
///
/// 닫는 태그가 빠진 절단 출력도 가능한 만큼 복구한다.
pub fn parse_qwen4_tool_calls(text: &str) -> Vec<Qwen4ToolCall> {
    const FN_OPEN: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    const PARAM_OPEN: &str = "<parameter=";
    const PARAM_CLOSE: &str = "</parameter>";
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(FN_OPEN) {
        let after = &rest[start + FN_OPEN.len()..];
        let Some(name_end) = after.find('>') else { break };
        let name = after[..name_end].trim().to_string();
        let body_all = &after[name_end + 1..];
        let (body, next) = match body_all.find(FN_CLOSE) {
            Some(end) => (&body_all[..end], &body_all[end + FN_CLOSE.len()..]),
            // 닫는 태그가 없으면 다음 함수 시작(또는 끝)까지를 본문으로 본다.
            None => match body_all.find(FN_OPEN) {
                Some(end) => (&body_all[..end], &body_all[end..]),
                None => (body_all, ""),
            },
        };
        let mut params = Vec::new();
        let mut cursor = body;
        while let Some(p) = cursor.find(PARAM_OPEN) {
            let after_p = &cursor[p + PARAM_OPEN.len()..];
            let Some(key_end) = after_p.find('>') else { break };
            let key = after_p[..key_end].trim().to_string();
            let value_all = &after_p[key_end + 1..];
            let (value, tail) = match value_all.find(PARAM_CLOSE) {
                Some(end) => (&value_all[..end], &value_all[end + PARAM_CLOSE.len()..]),
                None => match value_all.find(PARAM_OPEN) {
                    Some(end) => (&value_all[..end], &value_all[end..]),
                    None => (value_all, ""),
                },
            };
            params.push((key, strip_one_newline(value).to_string()));
            cursor = tail;
        }
        calls.push(Qwen4ToolCall { name, params });
        rest = next;
    }
    calls
}

// ---------------------------------------------------------------------------
// 스트리밍 출력 파서
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    Tool,
    Done,
}

/// Qwen4 응답을 `Reasoning`/`Content`/`Tool` 채널로 나누는 증분 파서.
///
/// - `thinking=true`: 생성 프롬프트가 `<think>`로 끝났으므로 사고 본문부터 시작한다.
/// - `thinking=false`: `<think></think>`가 선채움됐으므로 답변 본문부터 시작한다.
/// - 모델이 `<think>`/`</think>`를 텍스트로 다시 내보내도 채널 전환으로 처리한다.
/// - `<tool_call>…</tool_call>`는 닫힐 때(또는 `finish`)까지 모아 파싱하고,
///   `Tool` 채널 조각(원문 블록)과 [`Self::take_tool_calls`] 구조체로 노출한다.
/// - `<|im_end|>`/`<|endoftext|>`를 만나면 종료한다.
#[derive(Debug, Clone)]
pub struct Qwen4StreamParser {
    state: State,
    buf: String,
    tool_buf: String,
    calls: Vec<Qwen4ToolCall>,
}

impl Qwen4StreamParser {
    pub fn new(thinking: bool) -> Self {
        Self {
            state: if thinking { State::Reasoning } else { State::Content },
            buf: String::new(),
            tool_buf: String::new(),
            calls: Vec::new(),
        }
    }

    /// 지금까지 완성된 도구 호출을 꺼낸다.
    pub fn take_tool_calls(&mut self) -> Vec<Qwen4ToolCall> {
        std::mem::take(&mut self.calls)
    }

    /// 토큰 ID와 그 디코드 조각을 함께 공급한다. 태그 토큰은 `skip_special_tokens` 디코드로
    /// 조각이 비어 있어도 ID로 태그 텍스트를 복원해 처리한다.
    pub fn feed_token(&mut self, id: u32, piece: &str) -> Vec<ChannelDelta> {
        let tag = match id {
            QWEN4_THINK_OPEN_ID => THINK_OPEN,
            QWEN4_THINK_CLOSE_ID => THINK_CLOSE,
            QWEN4_TOOL_CALL_OPEN_ID => TOOL_OPEN,
            QWEN4_TOOL_CALL_CLOSE_ID => TOOL_CLOSE,
            _ => piece,
        };
        self.feed(tag)
    }

    /// 생성 텍스트 조각을 추가하고 확정된 채널별 텍스트를 반환한다.
    pub fn feed(&mut self, piece: &str) -> Vec<ChannelDelta> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        self.drain(&mut out, false);
        out
    }

    /// 생성 종료 시 보류 버퍼(부분 태그·미완성 도구 블록)를 정리한다.
    pub fn finish(&mut self) -> Vec<ChannelDelta> {
        let mut out = Vec::new();
        self.drain(&mut out, true);
        if self.state == State::Tool {
            self.close_tool(&mut out, false);
        }
        self.state = State::Done;
        out
    }

    fn tags(&self) -> &'static [&'static str] {
        match self.state {
            State::Reasoning | State::Content => {
                &[THINK_OPEN, THINK_CLOSE, TOOL_OPEN, IM_END, END_OF_TEXT]
            }
            State::Tool => &[TOOL_CLOSE, IM_END, END_OF_TEXT],
            State::Done => &[],
        }
    }

    fn drain(&mut self, out: &mut Vec<ChannelDelta>, flush: bool) {
        loop {
            if self.state == State::Done {
                self.buf.clear();
                return;
            }
            let tags = self.tags();
            // 가장 앞에 있는 태그를 찾는다.
            let found = tags
                .iter()
                .filter_map(|tag| self.buf.find(tag).map(|pos| (pos, *tag)))
                .min_by_key(|(pos, _)| *pos);
            let Some((pos, tag)) = found else {
                // 태그가 없다: 부분 태그로 끝나는 꼬리는 보류하고 나머지는 방출한다.
                let keep = if flush { 0 } else { partial_tag_len(&self.buf, tags) };
                let emit_len = self.buf.len() - keep;
                let text: String = self.buf.drain(..emit_len).collect();
                self.emit(out, text);
                return;
            };
            let before: String = self.buf.drain(..pos + tag.len()).collect();
            let text = before[..pos].to_string();
            self.emit(out, text);
            match (self.state, tag) {
                (_, THINK_OPEN) => self.state = State::Reasoning,
                (_, THINK_CLOSE) => self.state = State::Content,
                (_, TOOL_OPEN) => {
                    self.tool_buf.clear();
                    self.tool_buf.push_str(TOOL_OPEN);
                    self.state = State::Tool;
                }
                (State::Tool, TOOL_CLOSE) => self.close_tool(out, true),
                // IM_END / END_OF_TEXT: 턴 종료.
                _ => {
                    if self.state == State::Tool {
                        self.close_tool(out, false);
                    }
                    self.state = State::Done;
                }
            }
        }
    }

    fn emit(&mut self, out: &mut Vec<ChannelDelta>, text: String) {
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Reasoning => push(out, OutputChannel::Reasoning, text),
            State::Content => push(out, OutputChannel::Content, text),
            State::Tool => self.tool_buf.push_str(&text),
            State::Done => {}
        }
    }

    fn close_tool(&mut self, out: &mut Vec<ChannelDelta>, closed: bool) {
        let mut block = std::mem::take(&mut self.tool_buf);
        if closed {
            block.push_str(TOOL_CLOSE);
        }
        let calls = parse_qwen4_tool_calls(&block);
        if calls.is_empty() {
            // 도구 호출로 해석할 수 없으면 원문을 답변으로 되돌려 보낸다(유실 방지).
            push(out, OutputChannel::Content, block);
        } else {
            self.calls.extend(calls);
            push(out, OutputChannel::Tool, block);
        }
        self.state = State::Content;
    }
}

fn push(out: &mut Vec<ChannelDelta>, channel: OutputChannel, text: String) {
    if let Some(last) = out.last_mut() {
        if last.channel == channel {
            last.text.push_str(&text);
            return;
        }
    }
    out.push(ChannelDelta { channel, text });
}

/// `buf` 꼬리 중 어떤 태그의 진접두사와 일치하는 가장 긴 길이(바이트).
fn partial_tag_len(buf: &str, tags: &[&str]) -> usize {
    let mut best = 0;
    for tag in tags {
        let max = (tag.len() - 1).min(buf.len());
        for len in (best + 1..=max).rev() {
            if buf.is_char_boundary(buf.len() - len) && buf.ends_with(&tag[..len]) {
                best = len;
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn opts(effort: Option<ReasoningEffort>) -> Qwen4ChatOptions {
        Qwen4ChatOptions {
            reasoning_effort: effort,
            ..Default::default()
        }
    }

    #[test]
    fn 기본_대화는_high_사고_프롬프트로_끝난다() {
        let msgs = [ChatMessage::system("규칙"), ChatMessage::user("안녕")];
        let got = render_qwen4_chat(&msgs, &[], &opts(None)).unwrap();
        assert_eq!(
            got,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\n규칙<|im_end|>\n<|im_start|>user\n안녕<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn effort_매핑과_off_선채움() {
        let msgs = [ChatMessage::user("hi")];
        for (effort, name, tail) in [
            (Some(ReasoningEffort::None), "off", "<think></think>"),
            (Some(ReasoningEffort::Low), "low", "<think>"),
            (Some(ReasoningEffort::Medium), "high", "<think>"),
            (Some(ReasoningEffort::High), "high", "<think>"),
            (Some(ReasoningEffort::XHigh), "xhigh", "<think>"),
        ] {
            let got = render_qwen4_chat(&msgs, &[], &opts(effort)).unwrap();
            assert!(got.starts_with(&format!(
                "<|im_start|>system\nReasoning effort is set to {name}.<|im_end|>\n"
            )));
            assert!(got.ends_with(&format!("<|im_start|>assistant\n{tail}")), "{got}");
        }
    }

    #[test]
    fn assistant_이력은_사고와_도구호출을_렌더링한다() {
        let mut assistant = ChatMessage::assistant("  답변 ");
        assistant.reasoning_content = Some("\n생각\n".into());
        assistant.tool_calls = vec![json!({
            "id": "c1",
            "function": {"name": "f", "arguments": {"b": [1, "x"], "a": "text"}}
        })];
        let msgs = [ChatMessage::user("q"), assistant];
        let got = render_qwen4_chat(&msgs, &[], &Qwen4ChatOptions {
            add_generation_prompt: false,
            ..Default::default()
        })
        .unwrap();
        assert!(got.ends_with(
            "<|im_start|>assistant\n<think>생각</think>답변<tool_call>\n<function=f>\n\
             <parameter=a>\ntext\n</parameter>\n<parameter=b>\n[1, \"x\"]\n</parameter>\n\
             </function>\n</tool_call><|im_end|>\n"
        ), "{got}");
    }

    #[test]
    fn preserve_thinking_false는_마지막_user_이전_사고를_제거한다() {
        let mut a1 = ChatMessage::assistant("a1");
        a1.reasoning_content = Some("r1".into());
        let mut a2 = ChatMessage::assistant("a2");
        a2.reasoning_content = Some("r2".into());
        let msgs = [ChatMessage::user("u1"), a1, ChatMessage::user("u2"), a2];
        let got = render_qwen4_chat(&msgs, &[], &Qwen4ChatOptions {
            preserve_thinking: false,
            add_generation_prompt: false,
            ..Default::default()
        })
        .unwrap();
        assert!(got.contains("<think></think>a1"));
        assert!(got.contains("<think>r2</think>a2"));
    }

    #[test]
    fn tools_블록과_tool_결과_순서_정렬() {
        let tools = [json!({"function": {"name": "w", "parameters": {}}})];
        let mut a = ChatMessage::assistant("");
        a.tool_calls = vec![
            json!({"id": "A", "function": {"name": "w", "arguments": {}}}),
            json!({"id": "B", "function": {"name": "w", "arguments": {}}}),
        ];
        let mut t_b = ChatMessage::new(Role::Tool, "rb");
        t_b.tool_call_id = Some("B".into());
        let mut t_a = ChatMessage::new(Role::Tool, "ra");
        t_a.tool_call_id = Some("A".into());
        let msgs = [ChatMessage::user("q"), a, t_b, t_a];
        let got = render_qwen4_chat(&msgs, &tools, &opts(None)).unwrap();
        assert!(got.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"w\", \"parameters\": {}}}\n</tools>"));
        let pos_a = got.find("<|im_start|>tool\nra\n").unwrap();
        let pos_b = got.find("<|im_start|>tool\nrb\n").unwrap();
        assert!(pos_a < pos_b, "A가 B보다 먼저여야 한다: {got}");
        // id 미매칭이면 입력 순서 유지.
        let mut t_x = ChatMessage::new(Role::Tool, "rx");
        t_x.tool_call_id = Some("X".into());
        let mut t_a2 = ChatMessage::new(Role::Tool, "ra");
        t_a2.tool_call_id = Some("A".into());
        let msgs2 = [ChatMessage::user("q"), ChatMessage::assistant(""), t_x, t_a2];
        let got2 = render_qwen4_chat(&msgs2, &[], &opts(None)).unwrap();
        assert!(got2.find("rx").unwrap() < got2.find("ra").unwrap());
    }

    #[test]
    fn 잘못된_도구_스펙과_인자는_오류() {
        assert!(render_qwen4_chat(&[], &[json!("x")], &opts(None)).is_err());
        let mut a = ChatMessage::assistant("");
        a.tool_calls = vec![json!({"function": {"name": "f", "arguments": 5}})];
        assert!(render_qwen4_chat(&[a], &[], &opts(None)).is_err());
    }

    #[test]
    fn 도구호출_파서_단일_복수_개행_json() {
        let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nSeoul\n</parameter>\n\
                    <parameter=opts>\n{\"unit\": \"c\", \"days\": 3}\n</parameter>\n\
                    <parameter=n>\n42\n</parameter>\n</function>\n</tool_call>\n\
                    <tool_call>\n<function=write>\n<parameter=body>\n줄1\n줄2\n</parameter>\n\
                    </function>\n</tool_call>";
        let calls = parse_qwen4_tool_calls(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].params[0], ("city".into(), "Seoul".into()));
        assert_eq!(
            calls[0].arguments(),
            json!({"city": "Seoul", "opts": {"unit": "c", "days": 3}, "n": 42})
        );
        assert_eq!(calls[1].params[0].1, "줄1\n줄2");
        // 인자 없음 / 닫는 태그 누락 복구.
        let bare = parse_qwen4_tool_calls("<tool_call>\n<function=ping>\n</function>\n</tool_call>");
        assert_eq!(bare, vec![Qwen4ToolCall { name: "ping".into(), params: vec![] }]);
        let cut = parse_qwen4_tool_calls("<function=f>\n<parameter=a>\nv\n</parameter>");
        assert_eq!(cut[0].params, vec![("a".to_string(), "v".to_string())]);
        assert!(parse_qwen4_tool_calls("그냥 텍스트").is_empty());
    }

    #[test]
    fn 렌더링한_도구호출은_파서로_왕복된다() {
        let mut a = ChatMessage::assistant("");
        a.tool_calls = vec![json!({"function": {"name": "f", "arguments": {"k": "a\nb", "n": 1.5}}})];
        let got = render_qwen4_chat(&[a], &[], &Qwen4ChatOptions {
            add_generation_prompt: false,
            ..Default::default()
        })
        .unwrap();
        let calls = parse_qwen4_tool_calls(&got);
        assert_eq!(calls[0].arguments(), json!({"k": "a\nb", "n": 1.5}));
    }

    fn collect(parser: &mut Qwen4StreamParser, pieces: &[&str]) -> Vec<ChannelDelta> {
        let mut all: Vec<ChannelDelta> = Vec::new();
        let mut absorb = |deltas: Vec<ChannelDelta>| {
            for d in deltas {
                push(&mut all, d.channel, d.text);
            }
        };
        for p in pieces {
            absorb(parser.feed(p));
        }
        absorb(parser.finish());
        all
    }

    #[test]
    fn 스트림_파서는_어떤_분할에도_같은_결과() {
        let full = "생각 중<think>x</think>\n\n답변입니다<tool_call>\n<function=f>\n\
                    <parameter=a>\n1\n</parameter>\n</function>\n</tool_call>끝<|im_end|>무시";
        let mut reference = Qwen4StreamParser::new(true);
        let want = collect(&mut reference, &[full]);
        let reasoning: String = want
            .iter()
            .filter(|d| d.channel == OutputChannel::Reasoning)
            .map(|d| d.text.as_str())
            .collect();
        assert_eq!(reasoning, "생각 중x");
        assert_eq!(want.iter().filter(|d| d.channel == OutputChannel::Tool).count(), 1);
        assert!(want.iter().any(|d| d.channel == OutputChannel::Content && d.text.ends_with("끝")));
        // 문자 단위·바이트 경계(문자 단위) 분할.
        let chars: Vec<String> = full.chars().map(String::from).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let mut p = Qwen4StreamParser::new(true);
        assert_eq!(collect(&mut p, &refs), want);
        assert_eq!(p.take_tool_calls().len(), 1);
    }

    #[test]
    fn 사고_끄면_답변부터_시작하고_토큰_id로도_전환된다() {
        let mut p = Qwen4StreamParser::new(false);
        let mut out = p.feed("바로 답변");
        out.extend(p.feed_token(QWEN4_TOOL_CALL_OPEN_ID, ""));
        out.extend(p.feed("<function=f>\n</function>\n"));
        out.extend(p.feed_token(QWEN4_TOOL_CALL_CLOSE_ID, ""));
        out.extend(p.finish());
        assert_eq!(out[0], ChannelDelta { channel: OutputChannel::Content, text: "바로 답변".into() });
        assert_eq!(out[1].channel, OutputChannel::Tool);
        assert_eq!(p.take_tool_calls()[0].name, "f");

        let mut t = Qwen4StreamParser::new(true);
        let mut o = t.feed("추론");
        o.extend(t.feed_token(QWEN4_THINK_CLOSE_ID, ""));
        o.extend(t.feed("답"));
        assert_eq!(o[0].channel, OutputChannel::Reasoning);
        assert_eq!(o[1], ChannelDelta { channel: OutputChannel::Content, text: "답".into() });
    }

    #[test]
    fn 해석_불가한_도구블록은_답변으로_되돌리고_부분태그는_flush된다() {
        let mut p = Qwen4StreamParser::new(false);
        let out = collect(&mut p, &["a <tool_call>깨진</tool_call> b <thi"]);
        let text: String = out.iter().map(|d| d.text.as_str()).collect();
        assert_eq!(text, "a <tool_call>깨진</tool_call> b <thi");
        assert!(out.iter().all(|d| d.channel == OutputChannel::Content));
    }

    #[test]
    fn 도구_스키마와_이전턴_인자의_원문_키순서를_보존한다() {
        let body = r#"{
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "파일 읽기",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "경로"},
                                "limit": {"type": "integer"}
                            },
                            "required": ["path"]
                        }
                    }
                }
            ]
        }"#;
        let parsed: Value = serde_json::from_str(body).unwrap();
        let tools = parsed["tools"].as_array().unwrap().clone();
        let mut user = ChatMessage::user("hi");
        user.tools = tools.clone();
        user.tools_ordered = crate::glimmer_tools::ordered_tools_from_body(body, &tools);

        let mut assistant = ChatMessage::assistant("");
        assistant.tool_calls = vec![json!({
            "id": "call_0",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": r#"{"path":"a.txt","limit":5,"opts":{"z":1,"a":2}}"#
            }
        })];

        let rendered = render_qwen4_chat(
            &[user, assistant],
            &tools,
            &Qwen4ChatOptions {
                add_generation_prompt: false,
                ..Default::default()
            },
        )
        .unwrap();
        // 도구 스키마: 알파벳순(function→type, description→name→parameters)이 아니라 요청 원문 순서를 유지한다.
        let type_pos = rendered.find("\"type\": \"function\"").unwrap();
        let fn_pos = rendered.find("\"function\": {\"name\": \"read_file\"").unwrap();
        assert!(type_pos < fn_pos);
        let p_type = rendered.find("\"parameters\": {\"type\": \"object\"").unwrap();
        let p_props = rendered.find("\"properties\": {\"path\"").unwrap();
        let p_req = rendered.find("\"required\": [\"path\"]").unwrap();
        assert!(p_type < p_props && p_props < p_req);
        // 이전 턴 도구 호출 인자: path → limit → opts({"z": 1, "a": 2}) 순서 유지.
        let k_path = rendered.find("<parameter=path>\na.txt\n</parameter>").unwrap();
        let k_limit = rendered.find("<parameter=limit>\n5\n</parameter>").unwrap();
        let k_opts = rendered.find("<parameter=opts>\n{\"z\": 1, \"a\": 2}\n</parameter>").unwrap();
        assert!(k_path < k_limit && k_limit < k_opts);
    }

    #[test]
    fn user_image_marker_expands_to_qwen4_vision_tags() {
        let user = ChatMessage::user(format!("앞{}뒤", crate::IMAGE_MARKER));
        let rendered = render_qwen4_chat(&[user], &[], &Qwen4ChatOptions::default()).unwrap();
        assert!(rendered.contains("앞<|vision_start|><|image_pad|><|vision_end|>뒤"));
        assert!(!rendered.contains(crate::IMAGE_MARKER));
    }
}
