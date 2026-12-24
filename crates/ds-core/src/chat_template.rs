//! Muse Glimmer 1.5 네이티브 채팅 템플릿 보조 정책과 출력 채널 파서.
//!
//! 공식 `tokenizer/chat_template.jinja` 계약을 그대로 반영한다.
//! - `reasoning_effort`: `low`=8, `medium`=32, `high`=256, 기본 `xhigh`=512.
//! - 응답 프로토콜: `<|start|>assistant to=RECIPIENT<|message|>본문` 뒤
//!   `<|eom|>`(다음 메시지 이어짐) 또는 `<|eot|>`(턴 종료).
//! - 사고 채널 수신자: `self`(비공개 Reasoning), `user`/`commentary`(최종 답변·중간 안내).
//!
//! 템플릿에는 추론을 끄는 별도 스위치가 없으므로 Off(`None`)는 공식 런타임과 같이
//! `low`(강도 8)로 렌더링하고, 엔진이 생성 프롬프트 뒤에 ` to=user<|message|>`를
//! 프리필해 사고 메시지 없이 답변 본문부터 생성하도록 강제한다.

/// 요청의 Reasoning 조절 수준. 기본값은 `None`(Off).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReasoningEffort {
    #[default]
    None,
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    /// CLI/API에서 허용하는 전체 수준.
    pub const ALL: [Self; 5] = [Self::None, Self::Low, Self::Medium, Self::High, Self::XHigh];

    /// 소문자/공백을 정리한 API 문자열을 해석한다.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "low" | "minimal" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            _ => None,
        }
    }

    /// API 응답·로그용 표준 표기.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// 사고 채널 생성 여부.
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    /// 공식 템플릿의 `reasoning_effort` 값. Off는 공식 런타임 매핑대로 `low`.
    pub fn glimmer_effort(self) -> &'static str {
        match self {
            Self::None | Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// 공식 템플릿 `reasoning_effort_map`의 강도 값.
    pub fn glimmer_strength(self) -> u32 {
        match self {
            Self::None | Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::XHigh => 512,
        }
    }

    /// 공식 템플릿의 기본(`xhigh`) 강도 값.
    pub const GLIMMER_DEFAULT_STRENGTH: u32 = 512;
}

/// 스트리밍 출력이 속한 채널.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputChannel {
    /// `to=self` 사고 과정(OpenAI `delta.reasoning_content`).
    Reasoning,
    /// `to=user`/`to=commentary` 최종·중간 답변(`delta.content`).
    Content,
    /// ??? ?? ??? OpenAI JSON ??.
    Tool,
}

/// 채널별 확정 텍스트 조각.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelDelta {
    pub channel: OutputChannel,
    pub text: String,
}

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const STRUCTURAL: [&str; 4] = [START, MESSAGE, EOM, EOT];
const BODY_MARKERS: [&str; 3] = [EOM, EOT, START];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Header,
    Body,
    Done,
}

/// Muse Glimmer 1.5 응답의 네이티브 채널 마커를 제거하고
/// Reasoning/Content 조각으로 분리하는 증분 파서.
#[derive(Debug, Clone)]
pub struct MuseGlimmerOutputParser {
    state: ParserState,
    recipient: String,
    buf: String,
    hints: crate::glimmer_tools::SchemaHints,
    calls: Vec<crate::glimmer_tools::ParsedToolCall>,
    tool_had_invoke: bool,
}

impl MuseGlimmerOutputParser {
    pub fn set_tools(&mut self, tools: &[serde_json::Value]) {
        self.hints = crate::glimmer_tools::schema_hints(tools);
    }

    pub fn take_tool_calls(&mut self) -> Vec<crate::glimmer_tools::ParsedToolCall> {
        std::mem::take(&mut self.calls)
    }

    fn is_tool(&self) -> bool {
        !self.recipient.is_empty() && !matches!(self.recipient.as_str(), "self" | "user" | "commentary")
    }
    /// `thinking=true`면 `to=self` 헤더부터 기대하고, `false`면
    /// 프리필된 `to=user<|message|>` 이후의 답변 본문으로 바로 시작한다.
    pub fn new(thinking: bool) -> Self {
        Self {
            state: if thinking {
                ParserState::Header
            } else {
                ParserState::Body
            },
            recipient: if thinking {
                String::new()
            } else {
                "user".to_string()
            },
            buf: String::new(),
            hints: Default::default(),
            calls: Vec::new(),
            tool_had_invoke: false,
        }
    }

    /// 생성 조각을 추가하고 확정된 채널별 텍스트를 반환한다.
    pub fn feed(&mut self, piece: &str) -> Vec<ChannelDelta> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        self.drain(&mut out);
        out
    }

    /// 생성 종료 시 보류 버퍼를 정리해 방출한다.
    pub fn finish(&mut self) -> Vec<ChannelDelta> {
        let mut out = Vec::new();
        let buf = std::mem::take(&mut self.buf);
        match self.state {
            ParserState::Body => {
                if self.is_tool() {
                    self.emit_unwrapped_tool(&buf, &mut out);
                } else if !buf.is_empty() {
                    let channel = self.channel();
                    push_delta(&mut out, channel, buf);
                }
            }
            ParserState::Header => {
                let trimmed = buf.trim();
                if !trimmed.is_empty()
                    && !is_partial_marker(trimmed)
                    && !header_prefix_plausible(trimmed)
                {
                    push_delta(&mut out, OutputChannel::Content, buf);
                }
            }
            ParserState::Done => {}
        }
        self.state = ParserState::Done;
        out
    }

    fn channel(&self) -> OutputChannel {
        if self.recipient == "self" {
            OutputChannel::Reasoning
        } else {
            OutputChannel::Content
        }
    }

    fn emit_unwrapped_tool(&mut self, body: &str, out: &mut Vec<ChannelDelta>) {
        if self.tool_had_invoke || !body.trim_start().starts_with("<atem:parameter")
            || !body.trim_end().ends_with("</atem:parameter>") { return; }
        let wrapped = format!("<atem:invoke name=\"{}\">{body}</atem:invoke>", crate::glimmer_tools::esc_attr(&self.recipient));
        let calls = crate::glimmer_tools::parse_atem_calls(&wrapped, &self.hints);
        for call in &calls {
            let value = serde_json::json!({"id":call.id,"type":"function","function":{"name":call.name,"arguments":call.arguments_json()}});
            out.push(ChannelDelta { channel: OutputChannel::Tool, text: value.to_string() });
        }
        self.calls.extend(calls);
        self.tool_had_invoke = true;
    }

    fn drain(&mut self, out: &mut Vec<ChannelDelta>) {
        loop {
            let keep_going = match self.state {
                ParserState::Header => self.header_step(out),
                ParserState::Body => self.body_step(out),
                ParserState::Done => {
                    self.buf.clear();
                    false
                }
            };
            if !keep_going {
                break;
            }
        }
    }

    /// 헤더 상태 처리. 진행 가능하면 `true`.
    fn header_step(&mut self, out: &mut Vec<ChannelDelta>) -> bool {
        let trim = self.buf.len() - self.buf.trim_start().len();
        if trim > 0 {
            self.buf.drain(..trim);
        }
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(EOM) {
            self.buf.drain(..EOM.len());
            self.recipient.clear();
            return true;
        }
        if self.buf.starts_with(EOT) {
            self.buf.drain(..EOT.len());
            self.state = ParserState::Done;
            return false;
        }
        if self.buf.starts_with(START) {
            self.buf.drain(..START.len());
            return true;
        }
        if is_partial_marker(&self.buf) {
            return false;
        }
        if let Some(pos) = self.buf.find(MESSAGE) {
            let head = self.buf[..pos].to_string();
            let after = self.buf[pos + MESSAGE.len()..].to_string();
            self.recipient = parse_header_recipient(&head);
            self.tool_had_invoke = false;
            self.buf = after;
            self.state = ParserState::Body;
            return true;
        }
        if header_prefix_plausible(&self.buf) {
            return false;
        }
        // 프로토콜 헤더가 아닌 일반 텍스트로 폴백한다.
        self.recipient = "user".to_string();
        self.state = ParserState::Body;
        let _ = out;
        true
    }

    /// 본문 상태 처리. 진행 가능하면 `true`.
    fn body_step(&mut self, out: &mut Vec<ChannelDelta>) -> bool {
        if self.is_tool() {
            if let Some(end) = self.buf.find("</atem:invoke>") {
                let end = end + "</atem:invoke>".len();
                let text: String = self.buf.drain(..end).collect();
                let calls = crate::glimmer_tools::parse_atem_calls(&text, &self.hints);
                for call in &calls {
                    let value = serde_json::json!({"id":call.id,"type":"function","function":{"name":call.name,"arguments":call.arguments_json()}});
                    out.push(ChannelDelta { channel: OutputChannel::Tool, text: value.to_string() });
                }
                self.calls.extend(calls);
                self.tool_had_invoke = true;
                return true;
            }
            for marker in [EOM, EOT, START] {
                if let Some(i) = self.buf.find(marker) {
                    let body = self.buf[..i].to_string();
                    self.emit_unwrapped_tool(&body, out);
                    self.buf.drain(..i + marker.len());
                    self.recipient.clear();
                    self.state = if marker == EOT { ParserState::Done } else { ParserState::Header };
                    return self.state != ParserState::Done;
                }
            }
            return false;
        }
        let mut earliest: Option<(usize, &'static str)> = None;
        for marker in BODY_MARKERS {
            if let Some(i) = self.buf.find(marker) {
                if earliest.map_or(true, |(ei, _)| i < ei) {
                    earliest = Some((i, marker));
                }
            }
        }
        if let Some((i, marker)) = earliest {
            let channel = self.channel();
            if i > 0 {
                let text = self.buf[..i].to_string();
                push_delta(out, channel, text);
            }
            let n = marker.len();
            self.buf.drain(..i + n);
            match marker {
                EOM => {
                    self.recipient.clear();
                    self.state = ParserState::Header;
                    return true;
                }
                START => {
                    self.recipient.clear();
                    self.state = ParserState::Header;
                    return true;
                }
                EOT => {
                    self.state = ParserState::Done;
                    self.buf.clear();
                    return false;
                }
                _ => unreachable!(),
            }
        }
        let hold = suffix_prefix_len(&self.buf, &BODY_MARKERS);
        let split = self.buf.len().saturating_sub(hold);
        if split > 0 {
            let channel = self.channel();
            let text = self.buf[..split].to_string();
            self.buf.drain(..split);
            push_delta(out, channel, text);
        }
        false
    }
}

fn push_delta(out: &mut Vec<ChannelDelta>, channel: OutputChannel, text: String) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = out.last_mut() {
        if last.channel == channel {
            last.text.push_str(&text);
            return;
        }
    }
    out.push(ChannelDelta { channel, text });
}

/// 생성 원문(구조 토큰 포함)에서 가장 마지막 메시지의 수신자(`to=...`)를 돌려준다.
///
/// 생성 프롬프트(`<|start|>assistant`) 뒤부터의 원문을 받으며, 아직 `<|message|>`가 없으면 `None`이다.
pub fn last_message_recipient(raw: &str) -> Option<String> {
    let msg = raw.rfind(MESSAGE)?;
    let head_start = raw[..msg].rfind(START).map_or(0, |i| i + START.len());
    Some(parse_header_recipient(&raw[head_start..msg]))
}

/// `<|eot|>`(턴 종료)로 끝낼 수 없는 상태인지 판정한다.
///
/// 공식 템플릿은 `to=self`(사고)·`to=commentary`(중간 안내) 메시지를 항상 `<|eom|>`으로 닫고
/// (`end_turn=false`) 그 뒤에 다음 메시지(도구 호출·`to=user`)를 잇는다. 이 두 수신자의 메시지 직후
/// `<|eot|>`는 학습 형식에 없는 종료이므로, 샘플링 꼬리에서 뽑히면 "확인하겠습니다"만 말하고 턴이 끝난다.
/// `after_forced_eom`은 이미 강제 `<|eom|>`로 이어 붙인 뒤라 새 메시지 헤더가 아직 없는 경우다.
pub fn eot_is_invalid_turn_end(raw: &str, after_forced_eom: bool) -> bool {
    match last_message_recipient(raw) {
        Some(r) => matches!(r.as_str(), "self" | "commentary"),
        None => after_forced_eom,
    }
}

fn parse_header_recipient(head: &str) -> String {
    let mut h = head.trim();
    if let Some(rest) = h.strip_prefix("assistant") {
        h = rest.trim_start();
    }
    if let Some(rest) = h.strip_prefix("to=") {
        rest.trim().to_string()
    } else {
        String::new()
    }
}

fn header_prefix_plausible(s: &str) -> bool {
    let s = s.trim_start();
    if s.is_empty() {
        return true;
    }
    if s.len() > 512 {
        return false;
    }
    if let Some(rest) = s.strip_prefix("assistant") {
        let rest = rest.trim_start();
        return rest.is_empty() || "to=".starts_with(rest) || rest.starts_with("to=");
    }
    if "assistant".starts_with(s) {
        return true;
    }
    if "to=".starts_with(s) {
        return true;
    }
    if let Some(rest) = s.strip_prefix("to=") {
        return !rest.contains('\n') && rest.len() <= 256;
    }
    false
}

fn is_partial_marker(s: &str) -> bool {
    STRUCTURAL
        .iter()
        .any(|marker| s.len() < marker.len() && marker.starts_with(s))
}

fn suffix_prefix_len(s: &str, markers: &[&str]) -> usize {
    let mut hold = 0usize;
    for marker in markers {
        let max_len = marker.len().min(s.len());
        for len in (1..=max_len).rev() {
            if marker.is_char_boundary(len)
                && s.is_char_boundary(s.len() - len)
                && s.ends_with(&marker[..len])
            {
                if len > hold {
                    hold = len;
                }
                break;
            }
        }
    }
    hold
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 도구_스트리밍은_완성된_호출만_방출한다() {
        let mut parser = MuseGlimmerOutputParser::new(true);
        let raw = concat!(" to=self<|message|>생각<|eom|>",
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>",
            "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">서울 &amp; 부산</atem:parameter></atem:invoke>",
            "<atem:invoke name=\"get_weather\"><atem:parameter name=\"days\">3</atem:parameter></atem:invoke>",
            "</atem:function_calls><|eot|>");
        let mut out = Vec::new();
        for ch in raw.chars() { out.extend(parser.feed(&ch.to_string())); }
        out.extend(parser.finish());
        let calls: Vec<_> = out.iter().filter(|d| d.channel == OutputChannel::Tool).collect();
        assert_eq!(calls.len(), 2);
        assert!(calls[0].text.contains("서울 & 부산"));
        assert!(out.iter().filter(|d| d.channel == OutputChannel::Content).all(|d| !d.text.contains("atem")));
    }

    #[test]
    fn 래퍼_없는_모델_도구_출력도_수신자와_함께_해석한다() {
        let mut parser = MuseGlimmerOutputParser::new(true);
        let raw = " to=get_weather<|message|><atem:parameter name=\"city\">서울</atem:parameter>";
        let mut deltas = parser.feed(raw);
        assert!(deltas.is_empty());
        deltas.extend(parser.finish());
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].channel, OutputChannel::Tool);
        let call: serde_json::Value = serde_json::from_str(&deltas[0].text).unwrap();
        assert_eq!(call["function"]["name"], "get_weather");
        assert_eq!(serde_json::from_str::<serde_json::Value>(call["function"]["arguments"].as_str().unwrap()).unwrap()["city"], "서울");
    }

    #[test]
    fn 연속된_서로_다른_도구_블록을_분리한다() {
        let raw = concat!(" to=first<|message|><atem:parameter name=\"x\">true</atem:parameter><|eom|>",
            "<|start|>assistant to=second<|message|><atem:parameter name=\"y\">&lt;x&gt;</atem:parameter><|eot|>");
        let mut parser = MuseGlimmerOutputParser::new(true);
        let mut deltas = Vec::new();
        for ch in raw.chars() { deltas.extend(parser.feed(&ch.to_string())); }
        deltas.extend(parser.finish());
        let calls: Vec<_> = deltas.iter().filter(|d| d.channel == OutputChannel::Tool)
            .map(|d| serde_json::from_str::<serde_json::Value>(&d.text).unwrap()).collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], "first");
        assert_eq!(calls[1]["function"]["name"], "second");
        assert!(calls[1]["function"]["arguments"].as_str().unwrap().contains("<x>"));
    }

    fn collect(parser: &mut MuseGlimmerOutputParser, raw: &str, step: usize) -> (String, String) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut pieces: Vec<&str> = Vec::new();
        let mut rest = raw;
        while !rest.is_empty() {
            let mut split = step.min(rest.len());
            while !rest.is_char_boundary(split) {
                split -= 1;
            }
            if split == 0 {
                split = rest.chars().next().map(char::len_utf8).unwrap_or(rest.len());
            }
            pieces.push(&rest[..split]);
            rest = &rest[split..];
        }
        for piece in pieces {
            for d in parser.feed(piece) {
                match d.channel {
                    OutputChannel::Reasoning => reasoning.push_str(&d.text),
                    OutputChannel::Content => content.push_str(&d.text),
                    OutputChannel::Tool => {},
                }
            }
        }
        for d in parser.finish() {
            match d.channel {
                OutputChannel::Reasoning => reasoning.push_str(&d.text),
                OutputChannel::Content => content.push_str(&d.text),
                OutputChannel::Tool => {},
            }
        }
        (reasoning, content)
    }

    #[test]
    fn reasoning_effort_maps_to_official_template_values() {
        assert_eq!(ReasoningEffort::parse(" none "), Some(ReasoningEffort::None));
        assert_eq!(ReasoningEffort::parse("LOW"), Some(ReasoningEffort::Low));
        assert_eq!(ReasoningEffort::parse("medium"), Some(ReasoningEffort::Medium));
        assert_eq!(ReasoningEffort::parse("high"), Some(ReasoningEffort::High));
        assert_eq!(ReasoningEffort::parse("xhigh"), Some(ReasoningEffort::XHigh));
        assert_eq!(ReasoningEffort::parse("minimal"), Some(ReasoningEffort::Low));
        assert_eq!(ReasoningEffort::None.as_str(), "none");
        assert!(!ReasoningEffort::None.is_enabled());
        assert!(ReasoningEffort::High.is_enabled());
        assert_eq!(ReasoningEffort::None.glimmer_effort(), "low");
        assert_eq!(ReasoningEffort::Low.glimmer_strength(), 8);
        assert_eq!(ReasoningEffort::Medium.glimmer_strength(), 32);
        assert_eq!(ReasoningEffort::High.glimmer_strength(), 256);
        assert_eq!(ReasoningEffort::XHigh.glimmer_strength(), 512);
        assert_eq!(ReasoningEffort::GLIMMER_DEFAULT_STRENGTH, 512);
    }

    #[test]
    fn parser_splits_native_reasoning_and_answer_channels() {
        let raw = concat!(
            " to=self<|message|>생각 중입니다<|eom|>",
            "<|start|>assistant to=user<|message|>최종 답변입니다<|eot|>"
        );
        for step in [1, 2, 3, 5, 7, 64] {
            let (reasoning, content) = collect(&mut MuseGlimmerOutputParser::new(true), raw, step);
            assert_eq!(reasoning, "생각 중입니다", "step={step}");
            assert_eq!(content, "최종 답변입니다", "step={step}");
        }
    }

    #[test]
    fn parser_routes_commentary_and_multiple_self_messages_without_marker_leak() {
        let raw = concat!(
            " to=self<|message|>사고1<|eom|>",
            "<|start|>assistant to=self<|message|>사고2<|eom|>",
            "<|start|>assistant to=commentary<|message|>중간 안내<|eom|>",
            "<|start|>assistant to=user<|message|>본문<|eot|>"
        );
        let (reasoning, content) = collect(&mut MuseGlimmerOutputParser::new(true), raw, 2);
        assert_eq!(reasoning, "사고1사고2");
        assert_eq!(content, "중간 안내본문");
        assert!(!reasoning.contains("<|"));
        assert!(!content.contains("<|"));
    }

    #[test]
    fn parser_off_mode_streams_answer_directly_and_strips_turn_end() {
        let raw = "바로 답변합니다<|eot|>";
        let (reasoning, content) = collect(&mut MuseGlimmerOutputParser::new(false), raw, 1);
        assert!(reasoning.is_empty());
        assert_eq!(content, "바로 답변합니다");
    }

    #[test]
    fn parser_falls_back_to_content_when_header_is_missing() {
        let raw = "헤더 없는 일반 답변";
        let (reasoning, content) = collect(&mut MuseGlimmerOutputParser::new(true), raw, 2);
        assert!(reasoning.is_empty());
        assert_eq!(content, "헤더 없는 일반 답변");
    }

    #[test]
    fn parser_flushes_pending_body_text_on_finish() {
        let mut parser = MuseGlimmerOutputParser::new(true);
        let deltas = parser.feed(" to=self<|message|>끝나지 않은 사고");
        assert!(deltas.iter().any(|d| d.channel == OutputChannel::Reasoning));
        let tail = parser.finish();
        let mut all = String::new();
        for d in deltas.into_iter().chain(tail) {
            assert_eq!(d.channel, OutputChannel::Reasoning);
            all.push_str(&d.text);
        }
        assert_eq!(all, "끝나지 않은 사고");
    }

    #[test]
    fn eot_after_self_or_commentary_is_invalid_turn_end() {
        // 사고 직후 / 안내문 직후 `<|eot|>`는 형식 위반.
        assert!(eot_is_invalid_turn_end(" to=self<|message|>생각 중", false));
        assert!(eot_is_invalid_turn_end(
            " to=self<|message|>생각<|eom|><|start|>assistant to=commentary<|message|>확인하겠습니다.",
            false
        ));
        // 이미 `<|eom|>`으로 닫힌 직후 `<|eot|>`도 다음 메시지가 없으므로 위반이다.
        assert!(eot_is_invalid_turn_end(" to=self<|message|>생각<|eom|>", false));
        // 도구 호출·최종 답변은 `<|eot|>`로 끝나는 것이 정상.
        assert!(!eot_is_invalid_turn_end(
            " to=self<|message|>생각<|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>\n</atem:function_calls>",
            false
        ));
        assert!(!eot_is_invalid_turn_end(" to=self<|message|>x<|eom|><|start|>assistant to=user<|message|>답", false));
        // 헤더 전: 평소엔 정상, 강제 `<|eom|>` 직후면 위반.
        assert!(!eot_is_invalid_turn_end("바로 답변", false));
        assert!(eot_is_invalid_turn_end("", true));
        assert_eq!(last_message_recipient("<|start|>assistant to=commentary<|message|>a"), Some("commentary".into()));
    }
}
