//! Muse Glimmer 공식 `chat_template.jinja`의 도구 호출 계약.
//!
//! - 렌더링: `render_tool_defs`, `render_valid_recipients`, `render_atem`, `esc*` 매크로.
//! - 파싱: 모델 출력의 `<atem:function_calls>`/`<atem:invoke>`/`<atem:parameter>` 블록을
//!   OpenAI `tool_calls`로 변환한다(`parse_atem_calls`).
//!
//! 공식 템플릿의 `tojson`은 `json.dumps(ensure_ascii=False)`(구분자 `", "`/`": "`)이므로
//! `py_json`이 같은 문자열을 만든다. 키 순서는 `ordered_json::OJson`(요청 원문 순서 보존)으로 맞춘다.
//! `serde_json::Value`는 키를 알파벳순으로 정렬하므로, 원문 순서가 없을 때만 알파벳순으로 폴백한다.

use crate::error::{EngineError, Result};
use crate::ordered_json::OJson;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// 템플릿 `esc`: 제어 시퀀스·미디어 자리표시자를 무력화한다.
pub fn esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

/// 템플릿 `esc_header`: 개행을 공백으로 바꾼 헤더용 이스케이프.
pub fn esc_header(value: &str) -> String {
    esc(value).replace('\r', " ").replace('\n', " ")
}

/// 템플릿 `esc_attr`: XML 속성용 이스케이프.
pub fn esc_attr(value: &str) -> String {
    esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Python `json.dumps(value, ensure_ascii=False)`와 같은 직렬화(구분자 `", "`, `": "`).
///
/// `Value`는 키가 알파벳순이다. 클라이언트 원문 순서가 필요하면 `OJson::py_json`을 쓴다.
pub fn py_json(value: &Value) -> String {
    OJson::from_value(value).py_json()
}

fn json_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_default()
}

fn is_namespace(tool: &Value) -> bool {
    tool.get("type").and_then(Value::as_str) == Some("namespace")
}

/// OpenAI `{"type":"function","function":{..}}` 또는 평탄한 함수 정의의 본체.
fn function_of(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

fn fn_name(tool: &Value) -> &str {
    function_of(tool)
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
}

fn fn_line(name: &str, func: &Value, deferred: bool, ordered: Option<&OJson>) -> String {
    let desc = func
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");
    if deferred {
        let description = format!("{desc} [deferred: use tool_search to load full schema]");
        return format!("\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}", esc(&json_str(name)), esc(&json_str(&description)));
    }
    // 원문 순서가 있으면(같은 도구로 확인된 경우) `parameters`를 그 순서대로 렌더링한다.
    let ordered_params = ordered
        .map(|o| o.get("function").unwrap_or(o))
        .and_then(|o| o.get("parameters"))
        .filter(|p| p.as_object().is_some_and(|m| !m.is_empty()));
    let params = match func.get("parameters") {
        Some(Value::Object(map)) if !map.is_empty() => {
            let mut s = match ordered_params {
                Some(p) if p.to_value() == Value::Object(map.clone()) => p.py_json(),
                _ => py_json(&Value::Object(map.clone())),
            };
            if !map.contains_key("additionalProperties") {
                s.pop();
                s.push_str(", \"additionalProperties\": false}");
            }
            s
        }
        Some(v) if !v.is_object() && !v.is_null() => py_json(v),
        _ => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
            .to_string(),
    };
    format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        esc(&json_str(name)),
        esc(&json_str(desc)),
        esc(&params)
    )
}

/// 시스템 프롬프트의 도구 정의 절(`render_tool_defs`).
pub fn render_tool_defs(tools: &[Value]) -> String {
    render_tool_defs_ordered(tools, &[])
}

/// `render_tool_defs`와 같되, `ordered[i]`가 `tools[i]`와 같은 도구이면 스키마 키를 원문 순서로 렌더링한다.
pub fn render_tool_defs_ordered(tools: &[Value], ordered: &[OJson]) -> String {
    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;
    for (tool_idx, tool) in tools.iter().enumerate() {
        let ordered_tool = ordered.get(tool_idx).filter(|o| o.to_value() == *tool);
        if is_namespace(tool) {
            let ns_name = tool.get("name").and_then(Value::as_str).unwrap_or("");
            let ns_desc = tool.get("description").and_then(Value::as_str).unwrap_or("");
            let deferred = tool.get("defer_loading").and_then(Value::as_bool).unwrap_or(false);
            let ns_desc = if deferred { format!("{}[deferred: use tool_search to discover functions]", if ns_desc.is_empty() { String::new() } else { format!("{ns_desc} ") }) } else { ns_desc.to_string() };
            meta.push_str(&format!(
                "\n{{\"name\": {}, \"description\": {}{}}}",
                esc(&json_str(ns_name)),
                esc(&json_str(&ns_desc)),
                if deferred { ", \"has_deferred_functions\": true" } else { "" }
            ));
            let members = tool
                .get("tools")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let any_eager = members.iter().any(|m| function_of(m).get("defer_loading") == Some(&Value::Bool(false)));
            let any_deferred = members.iter().any(|m| function_of(m).get("defer_loading") != Some(&Value::Bool(false)));
            let ordered_members = ordered_tool.and_then(|o| o.get("tools")).and_then(OJson::as_array);
            for (member_idx, member) in members.iter().enumerate() {
                let ordered_member = ordered_members.and_then(|m| m.get(member_idx));
                let func = function_of(member);
                let full = format!("{ns_name}.{}", fn_name(member));
                let eager = any_eager && any_deferred && func.get("defer_loading") == Some(&Value::Bool(false));
                if !deferred || eager {
                    fns.push_str(&fn_line(&full, func, !eager && func.get("defer_loading").and_then(Value::as_bool).unwrap_or(false), ordered_member));
                }
            }
        } else {
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            let func = function_of(tool);
            fns.push_str(&fn_line(fn_name(tool), func, func.get("defer_loading").and_then(Value::as_bool).unwrap_or(false), ordered_tool));
        }
    }
    let mut out = String::new();
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");
    out.push_str(&format!(
        "// Tool metadata{meta}\n// Function schemas{fns}"
    ));
    out.push_str("\n\n");
    out.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out.trim().to_string()
}

/// 시스템 프롬프트의 수신자 목록 절(`render_valid_recipients`). `tools`가 비면 도구 항목이 없다.
pub fn render_valid_recipients(tools: &[Value]) -> String {
    let mut recipients: Vec<String> = vec!["\"self\"".into(), "\"commentary\"".into()];
    let mut out = String::from("Use the appropriate recipient for each message:\n\n");
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if !tools.is_empty() {
        let mut names: Vec<String> = Vec::new();
        let mut first_seen = false;
        for tool in tools {
            if is_namespace(tool) {
                names.push(format!(
                    "{}.*",
                    tool.get("name").and_then(Value::as_str).unwrap_or("")
                ));
            } else if !first_seen {
                first_seen = true;
                names.push(format!("[func_name] (e.g., {})", fn_name(tool)));
            }
        }
        names.sort();
        names.dedup();
        for name in names {
            recipients.push(format!("\"{}\"", esc_header(&name)));
        }
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".into());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str(&format!("\n# Valid recipients: {}.", recipients.join(", ")));
    out.trim().to_string()
}

/// 이전 턴 assistant `tool_calls` 1건을 `<atem:function_calls>` 블록으로 렌더링한다.
///
/// `Value` 인자는 키가 알파벳순이므로 원문 순서가 필요하면 `render_atem_ordered`를 쓴다.
pub fn render_atem(name: &str, arguments: &Value) -> Result<String> {
    render_atem_ordered(name, &OJson::from_value(arguments))
}

/// `render_atem`의 원문 키 순서 보존 버전(공식 템플릿은 `args.items()` 순서대로 렌더링한다).
pub fn render_atem_ordered(name: &str, arguments: &OJson) -> Result<String> {
    let Some(args) = arguments.as_object() else {
        return Err(EngineError::InvalidConfig(
            "tool_call.function.arguments는 JSON 객체여야 합니다".into(),
        ));
    };
    let mut out = String::from("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&esc_attr(name));
    out.push_str("\">\n");
    for (key, value) in args {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&esc_attr(key));
        out.push_str("\">");
        match value {
            OJson::Bool(true) => out.push_str("true"),
            OJson::Bool(false) => out.push_str("false"),
            OJson::Null => out.push_str("null"),
            OJson::Obj(_) | OJson::Arr(_) => out.push_str(&esc(&value.py_json())),
            OJson::Str(s) => out.push_str(&esc(s)),
            OJson::Num(n) => out.push_str(&esc(n)),
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(out)
}

/// 요청 본문에서 `tools` 원문(키 순서 보존)을 읽어, 파싱된 `tools`와 같은 도구끼리 정렬해 돌려준다.
///
/// 같은 도구를 찾지 못하면 그 자리는 `OJson::Null`(= 알파벳순 폴백)이다. `tools`가 비면 본문을 읽지 않는다.
pub fn ordered_tools_from_body(body: &str, tools: &[Value]) -> Vec<OJson> {
    if tools.is_empty() {
        return Vec::new();
    }
    let raw = OJson::parse(body);
    let Some(raw_tools) = raw.as_ref().and_then(|r| r.get("tools")).and_then(OJson::as_array) else {
        return Vec::new();
    };
    let mut used = vec![false; raw_tools.len()];
    tools
        .iter()
        .map(|tool| {
            let hit = raw_tools
                .iter()
                .enumerate()
                .find(|(i, r)| !used[*i] && r.to_value() == *tool);
            match hit {
                Some((i, r)) => {
                    used[i] = true;
                    r.clone()
                }
                None => OJson::Null,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 출력 파싱
// ---------------------------------------------------------------------------

/// 모델이 생성한 도구 호출 1건.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    /// OpenAI `tool_calls[].id`(`call_` + 16자리 16진수).
    pub id: String,
    pub name: String,
    /// 항상 JSON 객체.
    pub arguments: Value,
}

impl ParsedToolCall {
    /// OpenAI `function.arguments`(JSON 문자열).
    pub fn arguments_json(&self) -> String {
        serde_json::to_string(&self.arguments).unwrap_or_else(|_| "{}".to_string())
    }
}

/// 함수명 → (파라미터명 → JSON Schema `type`) 힌트.
pub type SchemaHints = HashMap<String, HashMap<String, String>>;

/// 요청 `tools`에서 파라미터 타입 힌트를 만든다.
pub fn schema_hints(tools: &[Value]) -> SchemaHints {
    let mut hints = SchemaHints::new();
    let mut add = |name: String, func: &Value| {
        let mut params = HashMap::new();
        if let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
        {
            for (key, schema) in props {
                let ty = match schema.get("type") {
                    Some(Value::String(t)) => Some(t.clone()),
                    Some(Value::Array(ts)) => ts
                        .iter()
                        .filter_map(Value::as_str)
                        .find(|t| *t != "null")
                        .map(str::to_string),
                    _ => None,
                };
                if let Some(ty) = ty {
                    params.insert(key.clone(), ty);
                }
            }
        }
        hints.insert(name, params);
    };
    for tool in tools {
        if is_namespace(tool) {
            let ns = tool.get("name").and_then(Value::as_str).unwrap_or("");
            for member in tool
                .get("tools")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[])
            {
                add(format!("{ns}.{}", fn_name(member)), function_of(member));
            }
        } else {
            add(fn_name(tool).to_string(), function_of(tool));
        }
    }
    hints
}

/// XML 엔티티 언이스케이프(`&amp;`는 마지막에 처리해 이중 해석을 막는다).
pub fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

fn coerce_value(raw: &str, hint: Option<&str>) -> Value {
    let text = xml_unescape(raw);
    let trimmed = text.trim();
    if hint == Some("string") {
        return Value::String(text);
    }
    match trimmed {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        "null" => return Value::Null,
        _ => {}
    }
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }
    }
    let numeric_hint = matches!(hint, Some("integer") | Some("number"));
    if numeric_hint || hint.is_none() {
        if let Ok(n) = trimmed.parse::<i64>() {
            if numeric_hint || n.to_string() == trimmed {
                return Value::from(n);
            }
        }
        if let Ok(f) = trimmed.parse::<f64>() {
            if f.is_finite() && (numeric_hint || f.to_string() == trimmed) {
                if let Some(num) = serde_json::Number::from_f64(f) {
                    return Value::Number(num);
                }
            }
        }
    }
    Value::String(text)
}

fn invoke_regex() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(r#"(?s)<atem:invoke\s+name="([^"]*)"\s*>(.*?)</atem:invoke>"#)
            .expect("invoke regex")
    })
}

fn param_regex() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(r#"(?s)<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>"#)
            .expect("parameter regex")
    })
}

fn next_call_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mixed = nanos
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(17)
        ^ n.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    format!("call_{mixed:016x}")
}

/// 도구 메시지 본문(`<atem:function_calls>…`)에서 호출 목록을 추출한다.
/// 단일/다중 `<atem:invoke>`를 모두 처리하며, 호출이 없으면 빈 목록이다.
pub fn parse_atem_calls(body: &str, hints: &SchemaHints) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    for invoke in invoke_regex().captures_iter(body) {
        let name = xml_unescape(&invoke[1]);
        let fn_hints = hints.get(&name);
        let mut args = serde_json::Map::new();
        for param in param_regex().captures_iter(&invoke[2]) {
            let key = xml_unescape(&param[1]);
            let hint = fn_hints.and_then(|h| h.get(&key)).map(String::as_str);
            args.insert(key, coerce_value(&param[2], hint));
        }
        calls.push(ParsedToolCall {
            id: next_call_id(),
            name,
            arguments: Value::Object(args),
        });
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn weather_tool() -> Value {
        json!({"type":"function","function":{
            "name":"get_weather","description":"도시 날씨 조회",
            "parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}})
    }

    #[test]
    fn py_json_uses_python_separators_and_keeps_unicode() {
        assert_eq!(
            py_json(&json!({"a":[1,2],"b":{"c":"한"},"d":{}})),
            r#"{"a": [1, 2], "b": {"c": "한"}, "d": {}}"#
        );
    }

    #[test]
    fn tool_defs_follow_official_template_shape() {
        let defs = render_tool_defs(&[weather_tool()]);
        assert!(defs.starts_with("In this environment you have access to a set of tools"));
        assert!(defs.contains("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas\n{\"name\": \"get_weather\""));
        assert!(defs.contains("\"description\": \"도시 날씨 조회\""));
        assert!(defs.contains(
            "\"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": [\"city\"], \"type\": \"object\", \"additionalProperties\": false}}"
        ));
        assert!(defs.ends_with("one per message."));
    }

    #[test]
    fn empty_parameters_render_empty_object_schema() {
        let defs = render_tool_defs(&[json!({"type":"function","function":{"name":"ping"}})]);
        assert!(defs.contains(
            "\"parameters\": {\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}}"
        ));
    }

    #[test]
    fn recipients_list_functions_and_sorts_names() {
        assert!(render_valid_recipients(&[]).ends_with("# Valid recipients: \"self\", \"commentary\", \"user\"."));
        let r = render_valid_recipients(&[weather_tool()]);
        assert!(r.contains("- \"tool\" or \"[tool name]\": the name of the tool to call.\n"));
        assert!(r.ends_with(
            "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\"."
        ));
    }

    #[test]
    fn atem_renders_scalars_json_and_escapes_names() {
        let s = render_atem(
            "get_weather",
            &json!({"city":"서울","days":3,"ok":true,"none":null,"opts":{"a":1},"q\"":"x"}),
        )
        .unwrap();
        assert_eq!(
            s,
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
<atem:parameter name=\"city\">서울</atem:parameter>\n\
<atem:parameter name=\"days\">3</atem:parameter>\n\
<atem:parameter name=\"none\">null</atem:parameter>\n\
<atem:parameter name=\"ok\">true</atem:parameter>\n\
<atem:parameter name=\"opts\">{\"a\": 1}</atem:parameter>\n\
<atem:parameter name=\"q&quot;\">x</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>"
        );
        assert!(render_atem("f", &json!("not-object")).is_err());
    }

    #[test]
    fn parse_single_invoke_with_schema_hints() {
        let hints = schema_hints(&[weather_tool()]);
        let body = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">서울</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let calls = parse_atem_calls(body, &hints);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert!(calls[0].id.starts_with("call_") && calls[0].id.len() == 21);
        assert_eq!(calls[0].arguments, json!({"city":"서울","days":3}));
        assert_eq!(calls[0].arguments_json(), r#"{"city":"서울","days":3}"#);
    }

    #[test]
    fn parse_multi_invoke_entities_and_typed_values() {
        let body = "<atem:invoke name=\"a\"><atem:parameter name=\"t\">x &amp; y &lt;b&gt; &quot;q&quot; &#39;s&#39;</atem:parameter><atem:parameter name=\"f\">true</atem:parameter><atem:parameter name=\"n\">null</atem:parameter><atem:parameter name=\"o\">{\"k\": [1, 2]}</atem:parameter></atem:invoke>\n<atem:invoke name=\"b\"><atem:parameter name=\"v\">007</atem:parameter><atem:parameter name=\"w\">1.5</atem:parameter></atem:invoke>";
        let calls = parse_atem_calls(body, &SchemaHints::new());
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[0].arguments,
            json!({"t":"x & y <b> \"q\" 's'","f":true,"n":null,"o":{"k":[1,2]}})
        );
        assert_eq!(calls[1].arguments, json!({"v":"007","w":1.5}));
        assert_ne!(calls[0].id, calls[1].id);
    }

    #[test]
    fn string_hint_keeps_numeric_looking_text() {
        let hints = schema_hints(&[json!({"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"zip":{"type":"string"}}}}})]);
        let calls = parse_atem_calls(
            "<atem:invoke name=\"f\"><atem:parameter name=\"zip\">12345</atem:parameter></atem:invoke>",
            &hints,
        );
        assert_eq!(calls[0].arguments, json!({"zip":"12345"}));
    }

    const ORDERED_BODY: &str = r#"{"tools":[{"type":"function","function":{"name":"read_file","description":"d","parameters":{"type":"object","properties":{"path":{"type":"string"},"mode":{"type":"string"}},"required":["path"]}}}]}"#;

    fn ordered_fixture() -> (Vec<Value>, Vec<OJson>) {
        let tools: Vec<Value> = serde_json::from_str::<Value>(ORDERED_BODY).unwrap()["tools"]
            .as_array()
            .unwrap()
            .clone();
        let ordered = ordered_tools_from_body(ORDERED_BODY, &tools);
        (tools, ordered)
    }

    #[test]
    fn tool_schema_keeps_request_key_order_like_official_tojson() {
        let (tools, ordered) = ordered_fixture();
        let defs = render_tool_defs_ordered(&tools, &ordered);
        assert!(
            defs.contains("\"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}, \"mode\": {\"type\": \"string\"}}, \"required\": [\"path\"], \"additionalProperties\": false}"),
            "{defs}"
        );
        // 원문 순서가 없으면 `Value`의 알파벳순으로 폴백한다(기존 동작).
        let fallback = render_tool_defs(&tools);
        assert!(fallback.contains("\"parameters\": {\"properties\": {\"mode\""), "{fallback}");
    }

    #[test]
    fn mismatched_ordered_tool_is_ignored() {
        let (tools, _) = ordered_fixture();
        // 다른 도구의 순서본(또는 Null)은 스키마가 달라 쓰지 않고 알파벳순으로 폴백한다.
        let other = OJson::parse(r#"{"type":"function","function":{"name":"x","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}"#).unwrap();
        assert_eq!(render_tool_defs_ordered(&tools, &[other]), render_tool_defs(&tools));
        assert_eq!(render_tool_defs_ordered(&tools, &[OJson::Null]), render_tool_defs(&tools));
        assert!(ordered_tools_from_body("{\"messages\":[]}", &tools).is_empty());
        assert!(ordered_tools_from_body("not json", &tools).is_empty());
    }

    #[test]
    fn history_tool_call_arguments_keep_order() {
        let args = OJson::parse(r#"{"path":"a.txt","limit":5,"opts":{"z":1,"a":[3,2]}}"#).unwrap();
        let block = render_atem_ordered("read_file", &args).unwrap();
        let p = block.find("name=\"path\"").unwrap();
        let l = block.find("name=\"limit\"").unwrap();
        let o = block.find("name=\"opts\"").unwrap();
        assert!(p < l && l < o, "{block}");
        assert!(block.contains("{\"z\": 1, \"a\": [3, 2]}"), "{block}");
        // `Value` 경로는 기존처럼 알파벳순이다.
        let sorted = render_atem("read_file", &args.to_value()).unwrap();
        assert!(sorted.find("name=\"limit\"").unwrap() < sorted.find("name=\"path\"").unwrap());
    }
}
