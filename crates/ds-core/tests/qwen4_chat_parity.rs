//! `render_qwen4_chat` ↔ 공식 `chat_template.jinja`(jinja2) 문자 단위 일치 검증.
//!
//! 픽스처는 `scripts/qwen4/gen_chat_parity.py`가 jinja2로 렌더링한 정답을 담는다.

use ds_core::chat_template::ReasoningEffort;
use ds_core::qwen4_chat::{render_qwen4_chat, Qwen4ChatOptions};
use ds_core::tokenizer::{ChatMessage, Role};
use serde_json::Value;

const CASES: &str = include_str!("fixtures/qwen4_chat_cases.json");

fn to_message(v: &Value) -> ChatMessage {
    let role = v["role"].as_str().unwrap().parse::<Role>().unwrap();
    let mut m = ChatMessage::new(role, v["content"].as_str().unwrap_or(""));
    m.reasoning_content = v["reasoning_content"].as_str().map(str::to_string);
    m.tool_call_id = v["tool_call_id"].as_str().map(str::to_string);
    if let Some(calls) = v["tool_calls"].as_array() {
        m.tool_calls = calls.clone();
    }
    m
}

#[test]
fn qwen4_chat_템플릿은_jinja_렌더링과_문자_단위로_일치한다() {
    let cases: Vec<Value> = serde_json::from_str(CASES).unwrap();
    assert!(cases.len() >= 5);
    let mut matched = 0;
    for case in &cases {
        let messages: Vec<ChatMessage> = case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(to_message)
            .collect();
        let tools = case["tools"].as_array().unwrap().clone();
        let effort = match case["effort"].as_str() {
            None => None,
            Some("off") => Some(ReasoningEffort::None),
            Some("low") => Some(ReasoningEffort::Low),
            Some("high") => Some(ReasoningEffort::High),
            Some("xhigh") => Some(ReasoningEffort::XHigh),
            Some(other) => panic!("알 수 없는 effort {other}"),
        };
        let options = Qwen4ChatOptions {
            reasoning_effort: effort,
            add_generation_prompt: case["add_generation_prompt"].as_bool().unwrap(),
            preserve_thinking: case["preserve_thinking"].as_bool().unwrap(),
        };
        let got = render_qwen4_chat(&messages, &tools, &options).unwrap();
        let want = case["expected"].as_str().unwrap();
        assert_eq!(got, want, "케이스 {}", case["name"]);
        matched += 1;
    }
    eprintln!("jinja 일치 {matched}/{}", cases.len());
}
