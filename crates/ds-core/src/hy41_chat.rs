//! Hy4.1-flash (`hy_v4_flash`) 전용 채팅 템플릿 렌더러·`think`/`tool_calls` 출력 파서.
//!
//! 공식 `chat_template.jinja`(Hy4.1-flash)의 텍스트·도구 대화 경로를 KISS 원칙으로
//! 반영한다. Muse/Qwen4 경로와 타입(`ReasoningEffort`·`OutputChannel`·`ChannelDelta`)만
//! 읽기 전용으로 공유하며 로직은 완전히 분리한다.
//!
//! - 메시지: `<｜hy_start:opensource｜>{role}<｜hy_middle:opensource｜>{body}<｜hy_end:opensource｜>`.
//! - 생성 프롬프트: `<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>` 뒤
//!   no-think면 `<think:opensource></think:opensource>`, high면 `<think:opensource>`.
//! - 도구 호출: `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K`
//!   `</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource>`
//!   `</tool_calls:opensource>`.
//! - 연속 `tool` 메시지는 하나의 `tool` 턴으로 병합해
//!   `<tool_response:opensource>…</tool_response:opensource>` 블록으로 렌더링한다.
//!
//! 도구 스키마·이전 턴 도구 호출 인자의 원문 키 순서는 [`crate::ordered_json::OJson`]으로
//! 보존한다.

use serde_json::Value;

use crate::chat_template::{ChannelDelta, OutputChannel, ReasoningEffort};
use crate::error::{EngineError, Result};
use crate::ordered_json::OJson;
use crate::tokenizer::{ChatMessage, Role};

/// `<｜hy_start:opensource｜>` 토큰 ID(BOS).
pub const HY41_BOS_ID: u32 = 120_000;
/// `<｜hy_middle:opensource｜>` 토큰 ID.
pub const HY41_MIDDLE_ID: u32 = 120_001;
/// `<｜hy_pad:opensource｜>` 토큰 ID.
pub const HY41_PAD_ID: u32 = 120_002;
/// `<｜hy_end:opensource｜>` 토큰 ID(EOS).
pub const HY41_EOS_ID: u32 = 120_025;
/// `<think:opensource>` 토큰 ID.
pub const HY41_THINK_OPEN_ID: u32 = 120_029;
/// `</think:opensource>` 토큰 ID.
pub const HY41_THINK_CLOSE_ID: u32 = 120_030;
/// `<tool_call:opensource>` 토큰 ID.
pub const HY41_TOOL_CALL_OPEN_ID: u32 = 120_033;
/// `</tool_call:opensource>` 토큰 ID.
pub const HY41_TOOL_CALL_CLOSE_ID: u32 = 120_034;
/// `<tool_calls:opensource>` 토큰 ID.
pub const HY41_TOOL_CALLS_OPEN_ID: u32 = 120_035;
/// `</tool_calls:opensource>` 토큰 ID.
pub const HY41_TOOL_CALLS_CLOSE_ID: u32 = 120_036;
/// `<tool_response:opensource>` 토큰 ID.
pub const HY41_TOOL_RESPONSE_OPEN_ID: u32 = 120_037;
/// `</tool_response:opensource>` 토큰 ID.
pub const HY41_TOOL_RESPONSE_CLOSE_ID: u32 = 120_038;
/// `<｜reasoning_mode:opensource｜>` 토큰 ID.
pub const HY41_REASONING_MODE_ID: u32 = 120_039;
/// `<arg_key:opensource>` 토큰 ID.
pub const HY41_ARG_KEY_OPEN_ID: u32 = 120_040;
/// `</arg_key:opensource>` 토큰 ID.
pub const HY41_ARG_KEY_CLOSE_ID: u32 = 120_041;
/// `<arg_value:opensource>` 토큰 ID.
pub const HY41_ARG_VALUE_OPEN_ID: u32 = 120_042;
/// `</arg_value:opensource>` 토큰 ID.
pub const HY41_ARG_VALUE_CLOSE_ID: u32 = 120_043;

const HY_START: &str = "<｜hy_start:opensource｜>";
const HY_MIDDLE: &str = "<｜hy_middle:opensource｜>";
const HY_END: &str = "<｜hy_end:opensource｜>";
const THINK_OPEN: &str = "<think:opensource>";
const THINK_CLOSE: &str = "</think:opensource>";
const TOOL_CALLS_OPEN: &str = "<tool_calls:opensource>";
const TOOL_CALLS_CLOSE: &str = "</tool_calls:opensource>";
const TOOL_CALL_OPEN: &str = "<tool_call:opensource>";
const TOOL_CALL_CLOSE: &str = "</tool_call:opensource>";
const TOOL_RESPONSE_OPEN: &str = "<tool_response:opensource>";
const TOOL_RESPONSE_CLOSE: &str = "</tool_response:opensource>";
const ARG_KEY_OPEN: &str = "<arg_key:opensource>";
const ARG_KEY_CLOSE: &str = "</arg_key:opensource>";
const ARG_VALUE_OPEN: &str = "<arg_value:opensource>";
const ARG_VALUE_CLOSE: &str = "</arg_value:opensource>";
const REASONING_MODE: &str = "<｜reasoning_mode:opensource｜>";
const IMAGE_PLACEHOLDER: &str =
    "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>";

/// Hy4.1-flash 특수·구조 토큰 문자열 목록.
pub const HY41_SPECIAL_TOKENS: &[&str] = &[
    HY_START,
    HY_MIDDLE,
    HY_END,
    "<｜hy_pad:opensource｜>",
    THINK_OPEN,
    THINK_CLOSE,
    TOOL_CALLS_OPEN,
    TOOL_CALLS_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
    ARG_KEY_OPEN,
    ARG_KEY_CLOSE,
    ARG_VALUE_OPEN,
    ARG_VALUE_CLOSE,
    TOOL_RESPONSE_OPEN,
    TOOL_RESPONSE_CLOSE,
    REASONING_MODE,
];

fn chat_err(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("hy41_chat: {}", msg.into()))
}

/// Hy4.1-flash 렌더링 옵션.
#[derive(Debug, Clone, Copy)]
pub struct Hy41ChatOptions {
    /// `false`면 사고를 끈다(`<think:opensource></think:opensource>`).
    pub enable_thinking: bool,
    /// `Some(ReasoningEffort::None)`도 사고 끄기로 취급한다. 그 외는 공식값 `high`.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// 마지막에 assistant 생성 프롬프트를 붙인다.
    pub add_generation_prompt: bool,
    /// `None`이면 공식 기본값(도구 있음 `true`, 없음 `false`).
    pub preserve_thinking: Option<bool>,
}

impl Default for Hy41ChatOptions {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            reasoning_effort: None,
            add_generation_prompt: true,
            preserve_thinking: None,
        }
    }
}

fn is_no_think(options: &Hy41ChatOptions) -> bool {
    !options.enable_thinking || matches!(options.reasoning_effort, Some(ReasoningEffort::None))
}

fn render_content_text(content: &str) -> String {
    content.replace(crate::IMAGE_MARKER, IMAGE_PLACEHOLDER)
}

fn is_system_role(role: Role) -> bool {
    matches!(role, Role::System | Role::Developer)
}

/// 요청 도구 1건을 공식 `tool_to_json`(키 순서 보존, `defer_loading`/`strict` 제외)으로 직렬화한다.
fn render_tool_json(tool: &Value, ord: Option<&OJson>) -> Result<String> {
    let map = tool
        .as_object()
        .ok_or_else(|| chat_err(format!("Unexpected tool spec {tool}. Expected a function schema dict.")))?;
    let (target, target_ord) = match map.get("function") {
        Some(function) if function.is_object() => (function, ord.and_then(|o| o.get("function"))),
        _ => (tool, ord),
    };
    if !target.is_object() {
        return Err(chat_err("도구 스키마 function은 객체여야 합니다"));
    }
    let entries: Vec<(String, OJson)> = match target_ord {
        Some(OJson::Obj(entries)) => entries
            .iter()
            .filter(|(k, _)| k != "defer_loading" && k != "strict")
            .cloned()
            .collect(),
        _ => match OJson::from_value(target) {
            OJson::Obj(entries) => entries
                .into_iter()
                .filter(|(k, _)| k != "defer_loading" && k != "strict")
                .collect(),
            _ => Vec::new(),
        },
    };
    Ok(OJson::Obj(entries).py_json())
}

fn render_tools_prompt(tools: &[Value], ordered: &[OJson]) -> Result<String> {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for (idx, tool) in tools.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let ord = ordered.get(idx).filter(|o| matches!(o, OJson::Obj(_)));
        out.push_str(&render_tool_json(tool, ord)?);
    }
    out.push_str("\n</tools>\n\nFor function call returns, you should first print ");
    out.push_str(TOOL_CALLS_OPEN);
    out.push_str("\nFor each function call, you should return object like:\n");
    out.push_str(TOOL_CALL_OPEN);
    out.push_str("{function-name}");
    out.push_str(ARG_KEY_OPEN);
    out.push_str("{arg-key-1}");
    out.push_str(ARG_KEY_CLOSE);
    out.push_str(ARG_VALUE_OPEN);
    out.push_str("{arg-value-1}");
    out.push_str(ARG_VALUE_CLOSE);
    out.push_str(ARG_KEY_OPEN);
    out.push_str("{arg-key-2}");
    out.push_str(ARG_KEY_CLOSE);
    out.push_str(ARG_VALUE_OPEN);
    out.push_str("{arg-value-2}");
    out.push_str(ARG_VALUE_CLOSE);
    out.push_str("...");
    out.push_str(TOOL_CALL_CLOSE);
    out.push_str("\nAt the end of function call returns, you should print ");
    out.push_str(TOOL_CALLS_CLOSE);
    Ok(out)
}

fn arguments_object(function: &Value) -> Result<OJson> {
    let raw = function.get("arguments");
    match raw {
        None | Some(Value::Null) => Ok(OJson::Obj(Vec::new())),
        Some(Value::String(s)) if s.trim().is_empty() => Ok(OJson::Obj(Vec::new())),
        Some(Value::String(s)) => OJson::parse(s)
            .filter(|v| matches!(v, OJson::Obj(_)))
            .ok_or_else(|| chat_err("Unexpected argument types. Expected dict.")),
        Some(v) if v.is_object() => Ok(OJson::from_value(v)),
        Some(_) => Err(chat_err("Unexpected argument types. Expected dict.")),
    }
}

fn render_tool_calls(calls: &[Value]) -> Result<String> {
    let mut out = String::new();
    out.push_str(TOOL_CALLS_OPEN);
    for call in calls {
        let function = call.get("function").filter(|f| f.is_object()).unwrap_or(call);
        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
        out.push_str(TOOL_CALL_OPEN);
        out.push_str(name);
        if let OJson::Obj(entries) = arguments_object(function)? {
            for (key, value) in entries {
                out.push_str(ARG_KEY_OPEN);
                out.push_str(&key);
                out.push_str(ARG_KEY_CLOSE);
                out.push_str(ARG_VALUE_OPEN);
                match value {
                    OJson::Str(s) => out.push_str(&s),
                    other => out.push_str(&other.py_json()),
                }
                out.push_str(ARG_VALUE_CLOSE);
            }
        }
        out.push_str(TOOL_CALL_CLOSE);
    }
    out.push_str(TOOL_CALLS_CLOSE);
    Ok(out)
}

fn call_id(call: &Value) -> Option<String> {
    match call.get("id")? {
        Value::Null => None,
        Value::String(s) if s.is_empty() => None,
        Value::String(s) => Some(s.clone()),
        other => Some(other.to_string()),
    }
}

enum NormMessage<'a> {
    Single(&'a ChatMessage),
    ToolCluster(Vec<&'a ChatMessage>),
}

/// 연속 `tool` 메시지를 하나의 `ToolCluster`로 병합한다(공식 `merge_tool_responses`).
fn normalize_messages(messages: &[ChatMessage]) -> Vec<NormMessage<'_>> {
    let mut out = Vec::new();
    let mut cluster: Vec<&ChatMessage> = Vec::new();
    for message in messages {
        if message.role == Role::Tool {
            cluster.push(message);
        } else {
            if !cluster.is_empty() {
                out.push(NormMessage::ToolCluster(std::mem::take(&mut cluster)));
            }
            out.push(NormMessage::Single(message));
        }
    }
    if !cluster.is_empty() {
        out.push(NormMessage::ToolCluster(cluster));
    }
    out
}

fn order_tool_cluster<'a>(
    cluster: &[&'a ChatMessage],
    call_ids: &[String],
) -> Vec<&'a ChatMessage> {
    if !call_ids.is_empty() && call_ids.len() == cluster.len() {
        let mut ordered = Vec::with_capacity(cluster.len());
        let mut ok = true;
        for id in call_ids {
            let mut hits = cluster
                .iter()
                .copied()
                .filter(|m| m.tool_call_id.as_deref() == Some(id.as_str()));
            match (hits.next(), hits.next()) {
                (Some(hit), None) => ordered.push(hit),
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return ordered;
        }
    }
    cluster.to_vec()
}

/// Hy4.1-flash 채팅 프롬프트를 공식 템플릿 규칙대로 렌더링한다.
pub fn render_hy41_chat(
    messages: &[ChatMessage],
    tools: &[Value],
    options: &Hy41ChatOptions,
) -> Result<String> {
    if messages.is_empty() {
        return Err(chat_err("messages must not be empty"));
    }
    let no_think = is_no_think(options);
    let effort = if no_think { "no_think" } else { "high" };
    let ordered_tools = messages
        .first()
        .map(|m| m.tools_ordered.as_slice())
        .unwrap_or(&[]);
    let tools_prompt = if tools.is_empty() {
        String::new()
    } else {
        render_tools_prompt(tools, ordered_tools)?
    };
    let rf_guidance = messages
        .first()
        .and_then(|m| m.response_format.as_ref())
        .and_then(|rf| crate::json_grammar::parse_response_format(Some(rf)).ok().flatten())
        .and_then(|fmt| fmt.prompt_guidance());
    let preserve_thinking = options
        .preserve_thinking
        .unwrap_or(!tools.is_empty());

    let normalized = normalize_messages(messages);
    let has_leading_system = matches!(
        normalized.first(),
        Some(NormMessage::Single(m)) if is_system_role(m.role)
    );
    let last_user_index = normalized
        .iter()
        .rposition(|m| matches!(m, NormMessage::Single(msg) if msg.role == Role::User));

    let mut out = String::new();
    if !has_leading_system {
        out.push_str(HY_START);
        out.push_str("system");
        out.push_str(HY_MIDDLE);
        if !tools_prompt.is_empty() {
            out.push_str(&tools_prompt);
        }
        if let Some(ref guidance) = rf_guidance {
            if !tools_prompt.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(guidance);
        }
        out.push_str(REASONING_MODE);
        out.push_str("reasoning_effort:");
        out.push_str(effort);
        out.push_str(HY_END);
    }

    let mut prev_tool_call_ids: Vec<String> = Vec::new();
    for (index, message) in normalized.iter().enumerate() {
        match message {
            NormMessage::Single(msg) if is_system_role(msg.role) => {
                out.push_str(HY_START);
                out.push_str("system");
                out.push_str(HY_MIDDLE);
                let is_leading = index == 0;
                if is_leading && !tools_prompt.is_empty() {
                    out.push_str(&tools_prompt);
                }
                let content = render_content_text(&msg.content);
                if is_leading && !tools_prompt.is_empty() && !content.is_empty() {
                    out.push_str("\n\n");
                }
                out.push_str(&content);
                if is_leading {
                    if let Some(ref guidance) = rf_guidance {
                        if !content.is_empty() || !tools_prompt.is_empty() {
                            out.push_str("\n\n");
                        }
                        out.push_str(guidance);
                    }
                    out.push_str(REASONING_MODE);
                    out.push_str("reasoning_effort:");
                    out.push_str(effort);
                }
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
            NormMessage::Single(msg) if msg.role == Role::User => {
                out.push_str(HY_START);
                out.push_str("user");
                out.push_str(HY_MIDDLE);
                out.push_str(&render_content_text(&msg.content));
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
            NormMessage::Single(msg) if msg.role == Role::Assistant => {
                let content_body = render_content_text(&msg.content);
                let reasoning = msg
                    .reasoning_content
                    .as_deref()
                    .filter(|s| !s.is_empty());
                let after_last_user = last_user_index.map_or(true, |u| index > u);
                let has_reasoning = !no_think
                    && (preserve_thinking || after_last_user)
                    && reasoning.is_some();
                out.push_str(HY_START);
                out.push_str("assistant");
                out.push_str(HY_MIDDLE);
                if has_reasoning {
                    out.push_str(THINK_OPEN);
                    out.push_str(reasoning.unwrap_or(""));
                    out.push_str(THINK_CLOSE);
                } else {
                    out.push_str(THINK_OPEN);
                    out.push_str(THINK_CLOSE);
                }
                out.push_str(&content_body);
                if !msg.tool_calls.is_empty() {
                    let ids: Vec<Option<String>> =
                        msg.tool_calls.iter().map(call_id).collect();
                    prev_tool_call_ids = if ids.iter().all(Option::is_some) {
                        ids.into_iter().flatten().collect()
                    } else {
                        Vec::new()
                    };
                    out.push_str(&render_tool_calls(&msg.tool_calls)?);
                } else {
                    prev_tool_call_ids.clear();
                }
                out.push_str(HY_END);
            }
            NormMessage::ToolCluster(cluster) => {
                out.push_str(HY_START);
                out.push_str("tool");
                out.push_str(HY_MIDDLE);
                for tool_msg in order_tool_cluster(cluster, &prev_tool_call_ids) {
                    out.push_str(TOOL_RESPONSE_OPEN);
                    out.push_str(&render_content_text(&tool_msg.content));
                    out.push_str(TOOL_RESPONSE_CLOSE);
                }
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
            NormMessage::Single(msg) => {
                out.push_str(HY_START);
                out.push_str(msg.role.as_str());
                out.push_str(HY_MIDDLE);
                out.push_str(&render_content_text(&msg.content));
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
        }
    }

    let last_is_assistant = matches!(
        normalized.last(),
        Some(NormMessage::Single(m)) if m.role == Role::Assistant
    );
    if options.add_generation_prompt && !last_is_assistant {
        out.push_str(HY_START);
        out.push_str("assistant");
        out.push_str(HY_MIDDLE);
        if no_think {
            out.push_str(THINK_OPEN);
            out.push_str(THINK_CLOSE);
        } else {
            out.push_str(THINK_OPEN);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 도구 호출 파서
// ---------------------------------------------------------------------------

/// 모델이 생성한 도구 호출 1건(인자 키 순서 보존).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy41ToolCall {
    pub name: String,
    pub params: Vec<(String, String)>,
}

impl Hy41ToolCall {
    /// 인자를 키 순서까지 보존한 [`OJson`] 객체로 변환한다.
    pub fn arguments_ordered(&self) -> OJson {
        let entries = self
            .params
            .iter()
            .map(|(key, raw)| {
                let value = match OJson::parse(raw.trim()) {
                    Some(v) if !matches!(v, OJson::Str(_)) => v,
                    _ => OJson::Str(raw.clone()),
                };
                (key.clone(), value)
            })
            .collect();
        OJson::Obj(entries)
    }

    /// OpenAI `arguments` 객체(순서는 `serde_json::Value` 특성상 사라진다).
    pub fn arguments(&self) -> Value {
        self.arguments_ordered().to_value()
    }

    /// OpenAI `function.arguments`(JSON 문자열, 키 순서 보존).
    pub fn arguments_json(&self) -> String {
        self.arguments_ordered().py_json()
    }
}

/// `<tool_call:opensource>…</tool_call:opensource>` 블록들을 순서대로 파싱한다.
///
/// `<tool_calls:opensource>` 래퍼는 있어도 없어도 되며, 닫는 태그가 빠진 절단 출력도
/// 가능한 만큼 복구한다.
pub fn parse_hy41_tool_calls(text: &str) -> Vec<Hy41ToolCall> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(TOOL_CALL_OPEN) {
        let after = &rest[start + TOOL_CALL_OPEN.len()..];
        let name_end = [after.find(ARG_KEY_OPEN), after.find(TOOL_CALL_CLOSE), after.find(TOOL_CALL_OPEN)]
            .into_iter()
            .flatten()
            .min()
            .unwrap_or(after.len());
        let name = after[..name_end].trim().to_string();
        let body_all = &after[name_end..];
        let (body, next) = match body_all.find(TOOL_CALL_CLOSE) {
            Some(end) => (
                &body_all[..end],
                &body_all[end + TOOL_CALL_CLOSE.len()..],
            ),
            None => match body_all.find(TOOL_CALL_OPEN) {
                Some(end) => (&body_all[..end], &body_all[end..]),
                None => (body_all, ""),
            },
        };
        let mut params = Vec::new();
        let mut cursor = body;
        while let Some(kpos) = cursor.find(ARG_KEY_OPEN) {
            let after_k = &cursor[kpos + ARG_KEY_OPEN.len()..];
            let Some(kend) = after_k.find(ARG_KEY_CLOSE) else {
                break;
            };
            let key = after_k[..kend].to_string();
            let after_key = &after_k[kend + ARG_KEY_CLOSE.len()..];
            let Some(vpos) = after_key.find(ARG_VALUE_OPEN) else {
                break;
            };
            let after_v = &after_key[vpos + ARG_VALUE_OPEN.len()..];
            let (value, tail) = match after_v.find(ARG_VALUE_CLOSE) {
                Some(end) => (
                    &after_v[..end],
                    &after_v[end + ARG_VALUE_CLOSE.len()..],
                ),
                None => match after_v.find(ARG_KEY_OPEN) {
                    Some(end) => (&after_v[..end], &after_v[end..]),
                    None => (after_v, ""),
                },
            };
            params.push((key, value.to_string()));
            cursor = tail;
        }
        calls.push(Hy41ToolCall { name, params });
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
    ToolCalls,
    Done,
}

/// Hy4.1-flash 응답을 `Reasoning`/`Content`/`Tool` 채널로 나누는 증분 파서.
///
/// - `thinking=true`: 생성 프롬프트가 `<think:opensource>`로 끝났으므로 사고 본문부터 시작한다.
/// - `thinking=false`: `<think:opensource></think:opensource>`가 선채움됐으므로 답변부터 시작한다.
/// - 모델이 태그를 텍스트로 다시 내보내도 채널 전환으로 처리한다.
/// - `<tool_calls:opensource>…</tool_calls:opensource>`는 닫힐 때(또는 `finish`)까지 모아
///   파싱하고, `Tool` 채널 조각(원문 블록)과 [`Self::take_tool_calls`] 구조체로 노출한다.
/// - `<｜hy_end:opensource｜>`를 만나면 종료한다.
#[derive(Debug, Clone)]
pub struct Hy41StreamParser {
    state: State,
    buf: String,
    tool_buf: String,
    calls: Vec<Hy41ToolCall>,
}

impl Hy41StreamParser {
    pub fn new(thinking: bool) -> Self {
        Self {
            state: if thinking { State::Reasoning } else { State::Content },
            buf: String::new(),
            tool_buf: String::new(),
            calls: Vec::new(),
        }
    }

    /// 지금까지 완성된 도구 호출을 꺼낸다.
    pub fn take_tool_calls(&mut self) -> Vec<Hy41ToolCall> {
        std::mem::take(&mut self.calls)
    }

    /// 토큰 ID와 그 디코드 조각을 함께 공급한다. 특수 토큰이 디코드에서 생략돼
    /// 조각이 비어도 ID로 태그 텍스트를 복원한다.
    pub fn feed_token(&mut self, id: u32, piece: &str) -> Vec<ChannelDelta> {
        let tag = match id {
            HY41_EOS_ID => HY_END,
            HY41_THINK_OPEN_ID => THINK_OPEN,
            HY41_THINK_CLOSE_ID => THINK_CLOSE,
            HY41_TOOL_CALLS_OPEN_ID => TOOL_CALLS_OPEN,
            HY41_TOOL_CALLS_CLOSE_ID => TOOL_CALLS_CLOSE,
            HY41_TOOL_CALL_OPEN_ID => TOOL_CALL_OPEN,
            HY41_TOOL_CALL_CLOSE_ID => TOOL_CALL_CLOSE,
            HY41_ARG_KEY_OPEN_ID => ARG_KEY_OPEN,
            HY41_ARG_KEY_CLOSE_ID => ARG_KEY_CLOSE,
            HY41_ARG_VALUE_OPEN_ID => ARG_VALUE_OPEN,
            HY41_ARG_VALUE_CLOSE_ID => ARG_VALUE_CLOSE,
            HY41_TOOL_RESPONSE_OPEN_ID => TOOL_RESPONSE_OPEN,
            HY41_TOOL_RESPONSE_CLOSE_ID => TOOL_RESPONSE_CLOSE,
            HY41_REASONING_MODE_ID => REASONING_MODE,
            HY41_BOS_ID => HY_START,
            HY41_MIDDLE_ID => HY_MIDDLE,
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
        if self.state == State::ToolCalls {
            self.close_tool(&mut out, false);
        }
        self.state = State::Done;
        out
    }

    fn tags(&self) -> &'static [&'static str] {
        match self.state {
            State::Reasoning | State::Content => {
                &[THINK_OPEN, THINK_CLOSE, TOOL_CALLS_OPEN, HY_END]
            }
            State::ToolCalls => &[TOOL_CALLS_CLOSE, HY_END],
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
            let found = tags
                .iter()
                .filter_map(|tag| self.buf.find(tag).map(|pos| (pos, *tag)))
                .min_by_key(|(pos, _)| *pos);
            let Some((pos, tag)) = found else {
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
                (_, TOOL_CALLS_OPEN) => {
                    self.tool_buf.clear();
                    self.tool_buf.push_str(TOOL_CALLS_OPEN);
                    self.state = State::ToolCalls;
                }
                (State::ToolCalls, TOOL_CALLS_CLOSE) => self.close_tool(out, true),
                _ => {
                    if self.state == State::ToolCalls {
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
            State::ToolCalls => self.tool_buf.push_str(&text),
            State::Done => {}
        }
    }

    fn close_tool(&mut self, out: &mut Vec<ChannelDelta>, closed: bool) {
        let mut block = std::mem::take(&mut self.tool_buf);
        if closed {
            block.push_str(TOOL_CALLS_CLOSE);
        }
        let calls = parse_hy41_tool_calls(&block);
        if calls.is_empty() {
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
            if tag.is_char_boundary(len)
                && buf.is_char_boundary(buf.len() - len)
                && buf.ends_with(&tag[..len])
            {
                best = len;
                break;
            }
        }
    }
    best
}

/// 비스트리밍 응답 원문을 reasoning / content / tool_calls로 분리한다.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Hy41Response {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<Hy41ToolCall>,
}

/// Hy4.1-flash 응답 원문 전체를 파싱한다.
pub fn parse_hy41_response(text: &str) -> Hy41Response {
    let thinking = text.contains(THINK_OPEN) || text.contains(THINK_CLOSE);
    let mut parser = Hy41StreamParser::new(thinking);
    let mut deltas = parser.feed(text);
    deltas.extend(parser.finish());
    let mut response = Hy41Response {
        tool_calls: parser.take_tool_calls(),
        ..Default::default()
    };
    for delta in deltas {
        match delta.channel {
            OutputChannel::Reasoning => response.reasoning.push_str(&delta.text),
            OutputChannel::Content => response.content.push_str(&delta.text),
            OutputChannel::Tool => {}
        }
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn opts_high() -> Hy41ChatOptions {
        Hy41ChatOptions::default()
    }

    #[test]
    fn 고수준_대화는_high_사고_프롬프트로_끝난다() {
        let msgs = [ChatMessage::system("규칙"), ChatMessage::user("안녕")];
        let got = render_hy41_chat(&msgs, &[], &opts_high()).unwrap();
        assert_eq!(
            got,
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>규칙\
             <｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜>\
             <｜hy_start:opensource｜>user<｜hy_middle:opensource｜>안녕<｜hy_end:opensource｜>\
             <｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
        );
    }

    #[test]
    fn 시스템_없으면_합성_시스템과_no_think_선채움() {
        let msgs = [ChatMessage::user("hi")];
        let high = render_hy41_chat(&msgs, &[], &opts_high()).unwrap();
        assert!(high.starts_with(
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>\
             <｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜>"
        ));
        assert!(high.ends_with(
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
        ));

        let no_think = Hy41ChatOptions {
            enable_thinking: false,
            ..Default::default()
        };
        let got = render_hy41_chat(&msgs, &[], &no_think).unwrap();
        assert!(got.contains("reasoning_effort:no_think"));
        assert!(got.ends_with(
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>\
             <think:opensource></think:opensource>"
        ));

        let effort_none = Hy41ChatOptions {
            reasoning_effort: Some(ReasoningEffort::None),
            ..Default::default()
        };
        let got = render_hy41_chat(&msgs, &[], &effort_none).unwrap();
        assert!(got.ends_with(
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>\
             <think:opensource></think:opensource>"
        ));
    }

    #[test]
    fn 도구_스키마와_어시스턴트_도구호출을_키순서째_렌더링한다() {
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
                                "path": {"type": "string"},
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
        assistant.reasoning_content = Some("추론".into());
        assistant.tool_calls = vec![json!({
            "id": "call_0",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": r#"{"path":"a.txt","limit":5,"opts":{"z":1,"a":2}}"#
            }
        })];
        let got = render_hy41_chat(
            &[user, assistant],
            &tools,
            &Hy41ChatOptions {
                add_generation_prompt: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(got.contains("# Tools\n\n"));
        assert!(got.contains("<｜reasoning_mode:opensource｜>reasoning_effort:high"));
        assert!(!got.contains("\"type\": \"function\""));
        let name_pos = got.find("\"name\": \"read_file\"").unwrap();
        let desc_pos = got.find("\"description\": \"파일 읽기\"").unwrap();
        let params_pos = got.find("\"parameters\": {\"type\": \"object\"").unwrap();
        assert!(name_pos < desc_pos && desc_pos < params_pos);
        let p_type = got.find("\"parameters\": {\"type\": \"object\"").unwrap();
        let p_props = got.find("\"properties\": {\"path\"").unwrap();
        let p_req = got.find("\"required\": [\"path\"]").unwrap();
        assert!(p_type < p_props && p_props < p_req);
        assert!(got.contains(
            "<tool_calls:opensource><tool_call:opensource>read_file\
             <arg_key:opensource>path</arg_key:opensource>\
             <arg_value:opensource>a.txt</arg_value:opensource>\
             <arg_key:opensource>limit</arg_key:opensource>\
             <arg_value:opensource>5</arg_value:opensource>\
             <arg_key:opensource>opts</arg_key:opensource>\
             <arg_value:opensource>{\"z\": 1, \"a\": 2}</arg_value:opensource>\
             </tool_call:opensource></tool_calls:opensource>"
        ));
    }

    #[test]
    fn 연속_tool_응답은_하나의_턴으로_병합하고_호출순서로_정렬한다() {
        let mut assistant = ChatMessage::assistant("");
        assistant.tool_calls = vec![
            json!({"id": "A", "function": {"name": "w", "arguments": {}}}),
            json!({"id": "B", "function": {"name": "w", "arguments": {}}}),
        ];
        let mut t_b = ChatMessage::new(Role::Tool, "rb");
        t_b.tool_call_id = Some("B".into());
        let mut t_a = ChatMessage::new(Role::Tool, "ra");
        t_a.tool_call_id = Some("A".into());
        let msgs = [ChatMessage::user("q"), assistant, t_b, t_a];
        let got = render_hy41_chat(
            &msgs,
            &[],
            &Hy41ChatOptions {
                add_generation_prompt: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(got.matches("<｜hy_start:opensource｜>tool").count(), 1, "{got}");
        let ra_pos = got.find("<tool_response:opensource>ra</tool_response:opensource>").unwrap();
        let rb_pos = got.find("<tool_response:opensource>rb</tool_response:opensource>").unwrap();
        assert!(ra_pos < rb_pos, "A가 B보다 먼저여야 한다: {got}");

        // id 미매칭이면 입력 순서 유지.
        let mut t_x = ChatMessage::new(Role::Tool, "rx");
        t_x.tool_call_id = Some("X".into());
        let mut t_a2 = ChatMessage::new(Role::Tool, "ra");
        t_a2.tool_call_id = Some("A".into());
        let msgs2 = [ChatMessage::user("q"), ChatMessage::assistant(""), t_x, t_a2];
        let got2 = render_hy41_chat(&msgs2, &[], &opts_high()).unwrap();
        assert!(got2.find("rx").unwrap() < got2.find("ra").unwrap());
    }

    #[test]
    fn 잘못된_도구_스펙과_인자는_오류() {
        assert!(render_hy41_chat(&[ChatMessage::user("q")], &[json!("x")], &opts_high()).is_err());
        let mut a = ChatMessage::assistant("");
        a.tool_calls = vec![json!({"function": {"name": "f", "arguments": 5}})];
        assert!(render_hy41_chat(&[a], &[], &opts_high()).is_err());
    }

    #[test]
    fn 도구호출_파서_다중인자_복구_json순서() {
        let text = "<tool_calls:opensource>\
            <tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource>\
            <arg_value:opensource>Seoul</arg_value:opensource>\
            <arg_key:opensource>opts</arg_key:opensource>\
            <arg_value:opensource>{\"unit\": \"c\", \"days\": 3}</arg_value:opensource>\
            </tool_call:opensource>\
            <tool_call:opensource>ping</tool_call:opensource>\
            </tool_calls:opensource>";
        let calls = parse_hy41_tool_calls(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].params[0], ("city".into(), "Seoul".into()));
        assert_eq!(
            calls[0].arguments(),
            json!({"city": "Seoul", "opts": {"unit": "c", "days": 3}})
        );
        assert_eq!(
            calls[0].arguments_json(),
            r#"{"city": "Seoul", "opts": {"unit": "c", "days": 3}}"#
        );
        assert_eq!(calls[1].params, Vec::<(String, String)>::new());
        // 래퍼 없음·닫는 태그 누락 복구.
        let cut = parse_hy41_tool_calls(
            "<tool_call:opensource>f<arg_key:opensource>a</arg_key:opensource>\
             <arg_value:opensource>v</arg_value:opensource>",
        );
        assert_eq!(cut[0].params, vec![("a".to_string(), "v".to_string())]);
        assert!(parse_hy41_tool_calls("그냥 텍스트").is_empty());
    }

    fn collect(parser: &mut Hy41StreamParser, pieces: &[&str]) -> Vec<ChannelDelta> {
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
    fn 스트림_파서는_1바이트_분할에도_같은_결과() {
        let full = "<think:opensource>thinking</think:opensource>answer\
            <tool_calls:opensource><tool_call:opensource>f\
            <arg_key:opensource>a</arg_key:opensource>\
            <arg_value:opensource>1</arg_value:opensource>\
            </tool_call:opensource></tool_calls:opensource>tail";
        let mut reference = Hy41StreamParser::new(true);
        let want = collect(&mut reference, &[full]);
        let reasoning: String = want
            .iter()
            .filter(|d| d.channel == OutputChannel::Reasoning)
            .map(|d| d.text.as_str())
            .collect();
        assert_eq!(reasoning, "thinking");
        let content: String = want
            .iter()
            .filter(|d| d.channel == OutputChannel::Content)
            .map(|d| d.text.as_str())
            .collect();
        assert_eq!(content, "answertail");
        assert_eq!(want.iter().filter(|d| d.channel == OutputChannel::Tool).count(), 1);

        // ASCII 응답을 정확히 1바이트씩 공급.
        let bytes: Vec<&str> = full
            .as_bytes()
            .iter()
            .map(|b| std::str::from_utf8(std::slice::from_ref(b)).unwrap())
            .collect();
        let mut parser = Hy41StreamParser::new(true);
        assert_eq!(collect(&mut parser, &bytes), want);
        assert_eq!(parser.take_tool_calls()[0].name, "f");
        assert_eq!(
            parser_retake_guard(&mut parser),
            0,
            "take_tool_calls는 이미 꺼낸 호출을 비운다"
        );

        // 한글·전각 태그 응답은 문자 경계 단위로 공급해도 동일하며 EOS에서 종료.
        let korean = "<think:opensource>생각</think:opensource>답변<｜hy_end:opensource｜>무시";
        let chars: Vec<String> = korean.chars().map(String::from).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let mut p = Hy41StreamParser::new(true);
        let got = collect(&mut p, &refs);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], ChannelDelta { channel: OutputChannel::Reasoning, text: "생각".into() });
        assert_eq!(got[1], ChannelDelta { channel: OutputChannel::Content, text: "답변".into() });
    }

    fn parser_retake_guard(parser: &mut Hy41StreamParser) -> usize {
        parser.take_tool_calls().len()
    }

    #[test]
    fn 사고_끄면_답변부터_시작하고_토큰id로_전환된다() {
        let mut p = Hy41StreamParser::new(false);
        let mut out = p.feed("바로 답변");
        out.extend(p.feed_token(HY41_TOOL_CALLS_OPEN_ID, ""));
        out.extend(p.feed(
            "<tool_call:opensource>f<arg_key:opensource>k</arg_key:opensource>\
             <arg_value:opensource>v</arg_value:opensource></tool_call:opensource>",
        ));
        out.extend(p.feed_token(HY41_TOOL_CALLS_CLOSE_ID, ""));
        out.extend(p.finish());
        assert_eq!(out[0], ChannelDelta { channel: OutputChannel::Content, text: "바로 답변".into() });
        assert_eq!(out[1].channel, OutputChannel::Tool);
        assert_eq!(p.take_tool_calls()[0].name, "f");

        let mut t = Hy41StreamParser::new(true);
        let mut o = t.feed("추론");
        o.extend(t.feed_token(HY41_THINK_CLOSE_ID, ""));
        o.extend(t.feed("답"));
        assert_eq!(o[0].channel, OutputChannel::Reasoning);
        assert_eq!(o[1], ChannelDelta { channel: OutputChannel::Content, text: "답".into() });
    }

    #[test]
    fn 원문_파서는_reasoning_content_tool_calls를_분리한다() {
        let raw = "<think:opensource>생각</think:opensource>본문<tool_calls:opensource>\
            <tool_call:opensource>f<arg_key:opensource>b</arg_key:opensource>\
            <arg_value:opensource>2</arg_value:opensource>\
            <arg_key:opensource>a</arg_key:opensource>\
            <arg_value:opensource>x</arg_value:opensource>\
            </tool_call:opensource></tool_calls:opensource>";
        let resp = parse_hy41_response(raw);
        assert_eq!(resp.reasoning, "생각");
        assert_eq!(resp.content, "본문");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].arguments_json(), r#"{"b": 2, "a": "x"}"#);

        // 태그 없는 응답은 content로 둔다.
        let plain = parse_hy41_response("그냥 답변");
        assert_eq!(plain.content, "그냥 답변");
        assert!(plain.reasoning.is_empty());
    }

    #[test]
    fn 해석_불가한_도구블록은_답변으로_되돌리고_부분태그는_flush된다() {
        let mut p = Hy41StreamParser::new(false);
        let out = collect(&mut p, &["a <tool_calls:opensource>깨진</tool_calls:opensource> b <thi"]);
        let text: String = out.iter().map(|d| d.text.as_str()).collect();
        assert_eq!(
            text,
            "a <tool_calls:opensource>깨진</tool_calls:opensource> b <thi"
        );
        assert!(out.iter().all(|d| d.channel == OutputChannel::Content));
    }

    #[test]
    fn user_image_marker_expands_to_hy41_vision_tags() {
        let user = ChatMessage::user(format!("앞{}뒤", crate::IMAGE_MARKER));
        let rendered = render_hy41_chat(&[user], &[], &opts_high()).unwrap();
        assert!(rendered.contains(&format!("앞{IMAGE_PLACEHOLDER}뒤")));
        assert!(!rendered.contains(crate::IMAGE_MARKER));
    }
}
