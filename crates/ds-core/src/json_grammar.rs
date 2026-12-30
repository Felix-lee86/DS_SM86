//! 제로-의존성 `response_format` (`json_object` / `json_schema`) 증분 바이트 FSM 및 로짓 마스커.
//!
//! - 외부 크레이트 추가 없이 RFC 8259 JSON 문법과 JSON Schema 핵심 부분집합
//!   (`type`, `properties`, `required`, `additionalProperties` + 중복 키 방지, `enum`, `const`,
//!   `items`, `minItems`, `maxItems`, `$defs`/`definitions` + `$ref`, `anyOf`/`oneOf`)을
//!   바이트 단위 증분 상태 머신으로 강제한다.
//! - [`VocabByteIndex`]: 토크나이저 어휘를 첫 바이트 256버킷으로 1회 색인해,
//!   스텝마다 [`JsonGrammarState::allowed_first_bytes`] 256비트 마스크로 후보 버킷만 검사한다.
//! - [`JsonLogitMasker`]: Muse(`to=user<|message|>`), Qwen4(`</think>`), Hy4.1(`</think:opensource>`)
//!   사고 채널 종료 시점을 감지해 JSON 마스킹을 활성화하며, 후보가 0개인 막다른 길(dead-end)에서는
//!   원본 로짓을 복원해 NaN/`-inf` 붕괴를 방지한다.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde_json::Value;

use crate::tokenizer::Tokenizer;

const MAX_REF_DEPTH: usize = 32;
const MAX_ACTIVE_BRANCHES: usize = 32;

/// OpenAI/Responses 호환 `response_format` 설정.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
        strict: bool,
    },
}

impl ResponseFormat {
    /// 제약 디코딩이 필요한 JSON 모드인지 여부.
    pub fn is_constrained(&self) -> bool {
        matches!(self, Self::JsonObject | Self::JsonSchema { .. })
    }

    /// 시스템 프롬프트에 덧붙일 간결한 JSON 출력 안내 문구(`Text`면 `None`).
    pub fn prompt_guidance(&self) -> Option<String> {
        match self {
            Self::Text => None,
            Self::JsonObject => Some(
                "Respond with a single valid JSON object only, without markdown code fences or extra text."
                    .to_string(),
            ),
            Self::JsonSchema { name, schema, .. } => {
                let compact = serde_json::to_string(schema).unwrap_or_else(|_| "{}".into());
                Some(format!(
                    "Respond with a single valid JSON value conforming strictly to schema `{name}`: {compact}. Output raw JSON only without markdown fences."
                ))
            }
        }
    }

    /// 컴파일된 [`JsonGrammar`]를 생성한다(`Text`면 `Ok(None)`).
    pub fn compile_grammar(&self) -> Result<Option<JsonGrammar>, String> {
        match self {
            Self::Text => Ok(None),
            Self::JsonObject => Ok(Some(JsonGrammar::json_object())),
            Self::JsonSchema { schema, .. } => JsonGrammar::from_schema(schema).map(Some),
        }
    }
}

/// 요청 JSON의 `response_format` 필드를 파싱하고 스키마를 즉시 검증/컴파일한다.
pub fn parse_response_format(val: Option<&Value>) -> Result<Option<ResponseFormat>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let obj = v
        .as_object()
        .ok_or_else(|| "response_format은 JSON 객체여야 합니다".to_string())?;
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "response_format.type이 필요합니다".to_string())?;
    match kind {
        "text" => Ok(Some(ResponseFormat::Text)),
        "json_object" => Ok(Some(ResponseFormat::JsonObject)),
        "json_schema" => {
            let spec = obj
                .get("json_schema")
                .and_then(Value::as_object)
                .unwrap_or(obj);
            let name = spec
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("response")
                .to_string();
            let strict = spec
                .get("strict")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let schema = spec
                .get("schema")
                .filter(|s| s.is_object())
                .cloned()
                .ok_or_else(|| "response_format(json_schema)에는 schema 객체가 필요합니다".to_string())?;
            // 잘못된 스키마·미해결 $ref를 요청 시점(400)에 즉시 차단한다.
            let _ = JsonGrammar::from_schema(&schema)?;
            Ok(Some(ResponseFormat::JsonSchema {
                name,
                schema,
                strict,
            }))
        }
        other => Err(format!("지원하지 않는 response_format.type: {other}")),
    }
}

// ---------------------------------------------------------------------------
// 컴파일된 스키마 IR
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String,
    Literal(Vec<u8>),
    Enum(Vec<Vec<u8>>),
    Object {
        properties: BTreeMap<String, usize>,
        required: BTreeSet<String>,
        additional: AdditionalProps,
    },
    Array {
        items: Option<usize>,
        min_items: usize,
        max_items: Option<usize>,
    },
    Union(Vec<usize>),
}

#[derive(Debug, Clone, Copy)]
enum AdditionalProps {
    AllowAny,
    Disallow,
    Schema(usize),
}

/// 컴파일된 JSON Schema 문법.
#[derive(Debug, Clone)]
pub struct JsonGrammar {
    nodes: Arc<Vec<SchemaNode>>,
    root: usize,
}

impl JsonGrammar {
    /// 임의의 유효한 JSON 객체(`{...}`)를 허용하는 문법.
    pub fn json_object() -> Self {
        let nodes = vec![SchemaNode::Object {
            properties: BTreeMap::new(),
            required: BTreeSet::new(),
            additional: AdditionalProps::AllowAny,
        }];
        Self {
            nodes: Arc::new(nodes),
            root: 0,
        }
    }

    /// 임의의 유효한 JSON 값을 허용하는 문법.
    pub fn any_json() -> Self {
        Self {
            nodes: Arc::new(vec![SchemaNode::Any]),
            root: 0,
        }
    }

    /// JSON Schema 객체에서 증분 FSM 문법을 컴파일한다.
    pub fn from_schema(root_schema: &Value) -> Result<Self, String> {
        if !root_schema.is_object() {
            return Err("JSON 스키마 루트는 객체여야 합니다".into());
        }
        let mut compiler = SchemaCompiler {
            root_doc: root_schema,
            nodes: Vec::new(),
            ref_cache: BTreeMap::new(),
        };
        let root = compiler.compile(root_schema, 0)?;
        Ok(Self {
            nodes: Arc::new(compiler.nodes),
            root,
        })
    }

    /// 초기 증분 FSM 상태를 반환한다.
    pub fn initial_state(&self) -> JsonGrammarState {
        JsonGrammarState {
            nodes: self.nodes.clone(),
            branches: vec![Branch::start(self.root)],
        }
    }
}

struct SchemaCompiler<'a> {
    root_doc: &'a Value,
    nodes: Vec<SchemaNode>,
    ref_cache: BTreeMap<String, usize>,
}

impl<'a> SchemaCompiler<'a> {
    fn push(&mut self, node: SchemaNode) -> usize {
        let id = self.nodes.len();
        self.nodes.push(node);
        id
    }

    fn resolve_pointer(&self, pointer: &str) -> Result<&'a Value, String> {
        if pointer == "#" {
            return Ok(self.root_doc);
        }
        let Some(rest) = pointer.strip_prefix("#/") else {
            return Err(format!("로컬 JSON Pointer($ref)만 지원합니다: {pointer}"));
        };
        let mut cur = self.root_doc;
        for raw_seg in rest.split('/') {
            let seg = raw_seg.replace("~1", "/").replace("~0", "~");
            cur = cur
                .get(&seg)
                .ok_or_else(|| format!("미해결 $ref 경로: {pointer}"))?;
        }
        Ok(cur)
    }

    fn compile(&mut self, schema: &'a Value, depth: usize) -> Result<usize, String> {
        if depth > MAX_REF_DEPTH {
            return Err("JSON 스키마 재귀 깊이 상한 초과".into());
        }
        let obj = schema
            .as_object()
            .ok_or_else(|| "스키마 노드는 객체여야 합니다".to_string())?;

        if let Some(ref_val) = obj.get("$ref") {
            let ptr = ref_val
                .as_str()
                .ok_or_else(|| "$ref는 문자열이어야 합니다".to_string())?;
            if let Some(&id) = self.ref_cache.get(ptr) {
                return Ok(id);
            }
            let target = self.resolve_pointer(ptr)?;
            // 순환 참조 대비: placeholder를 먼저 등록한 뒤 실제 노드로 치환한다.
            let placeholder = self.push(SchemaNode::Any);
            self.ref_cache.insert(ptr.to_string(), placeholder);
            let compiled_id = self.compile(target, depth + 1)?;
            let node = self.nodes[compiled_id].clone();
            self.nodes[placeholder] = node;
            return Ok(placeholder);
        }

        if let Some(c) = obj.get("const") {
            let bytes = serde_json::to_vec(c).map_err(|e| format!("const 직렬화 실패: {e}"))?;
            return Ok(self.push(SchemaNode::Literal(bytes)));
        }

        if let Some(e) = obj.get("enum") {
            let arr = e
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| "enum은 비어 있지 않은 배열이어야 합니다".to_string())?;
            let mut lits = Vec::with_capacity(arr.len());
            for v in arr {
                lits.push(serde_json::to_vec(v).map_err(|err| format!("enum 직렬화 실패: {err}"))?);
            }
            return Ok(self.push(SchemaNode::Enum(lits)));
        }

        for comb in ["anyOf", "oneOf"] {
            if let Some(v) = obj.get(comb) {
                let arr = v
                    .as_array()
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| format!("{comb}는 비어 있지 않은 배열이어야 합니다"))?;
                let mut ids = Vec::with_capacity(arr.len());
                for sub in arr {
                    ids.push(self.compile(sub, depth + 1)?);
                }
                return Ok(self.push(SchemaNode::Union(ids)));
            }
        }

        if let Some(ty) = obj.get("type") {
            match ty {
                Value::String(s) => return self.compile_typed(s, obj, depth),
                Value::Array(arr) => {
                    if arr.is_empty() {
                        return Err("type 배열이 비어 있습니다".into());
                    }
                    let mut ids = Vec::with_capacity(arr.len());
                    for item in arr {
                        let s = item
                            .as_str()
                            .ok_or_else(|| "type 배열 원소는 문자열이어야 합니다".to_string())?;
                        ids.push(self.compile_typed(s, obj, depth)?);
                    }
                    return Ok(self.push(SchemaNode::Union(ids)));
                }
                _ => return Err("type은 문자열 또는 문자열 배열이어야 합니다".into()),
            }
        }

        if obj.contains_key("properties") || obj.contains_key("required") {
            return self.compile_typed("object", obj, depth);
        }
        if obj.contains_key("items") {
            return self.compile_typed("array", obj, depth);
        }
        Ok(self.push(SchemaNode::Any))
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        obj: &'a serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<usize, String> {
        match ty {
            "null" => Ok(self.push(SchemaNode::Null)),
            "boolean" => Ok(self.push(SchemaNode::Bool)),
            "integer" => Ok(self.push(SchemaNode::Integer)),
            "number" => Ok(self.push(SchemaNode::Number)),
            "string" => Ok(self.push(SchemaNode::String)),
            "object" => {
                let mut properties = BTreeMap::new();
                if let Some(props) = obj.get("properties") {
                    let map = props
                        .as_object()
                        .ok_or_else(|| "properties는 객체여야 합니다".to_string())?;
                    for (k, v) in map {
                        let id = self.compile(v, depth + 1)?;
                        properties.insert(k.clone(), id);
                    }
                }
                let mut required = BTreeSet::new();
                if let Some(req) = obj.get("required") {
                    let arr = req
                        .as_array()
                        .ok_or_else(|| "required는 문자열 배열이어야 합니다".to_string())?;
                    for item in arr {
                        let k = item
                            .as_str()
                            .ok_or_else(|| "required 원소는 문자열이어야 합니다".to_string())?;
                        required.insert(k.to_string());
                    }
                }
                let additional = match obj.get("additionalProperties") {
                    None | Some(Value::Bool(true)) => AdditionalProps::AllowAny,
                    Some(Value::Bool(false)) => AdditionalProps::Disallow,
                    Some(sub) if sub.is_object() => {
                        AdditionalProps::Schema(self.compile(sub, depth + 1)?)
                    }
                    _ => return Err("additionalProperties는 불리언 또는 스키마 객체여야 합니다".into()),
                };
                Ok(self.push(SchemaNode::Object {
                    properties,
                    required,
                    additional,
                }))
            }
            "array" => {
                let items = match obj.get("items") {
                    None | Some(Value::Null) => None,
                    Some(sub) if sub.is_object() => Some(self.compile(sub, depth + 1)?),
                    _ => return Err("items는 스키마 객체여야 합니다".into()),
                };
                let min_items = obj
                    .get("minItems")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let max_items = obj
                    .get("maxItems")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize);
                if let Some(max) = max_items {
                    if max < min_items {
                        return Err("maxItems는 minItems보다 크거나 같아야 합니다".into());
                    }
                }
                Ok(self.push(SchemaNode::Array {
                    items,
                    min_items,
                    max_items,
                }))
            }
            other => Err(format!("지원하지 않는 JSON Schema type: {other}")),
        }
    }
}

// ---------------------------------------------------------------------------
// 증분 바이트 FSM 상태
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Frame {
    /// 스키마 노드 `node`의 값을 시작하기 전(앞 공백 허용).
    ExpectValue(usize),
    /// 고정 바이트열 리터럴(예: `true`, `false`, `null`, `const`, `enum`) 매칭 중.
    Literal { bytes: Vec<u8>, pos: usize },
    /// 문자열 본문(여는 `"` 소비 직후).
    InString {
        escaped: bool,
        hex_left: u8,
        hex_acc: u16,
        /// 객체 키 문자열인 경우 현재까지 수집된 UTF-8 키 바이트.
        key_buf: Option<Vec<u8>>,
    },
    /// 숫자 파싱 상태.
    InNumber { integer_only: bool, phase: NumPhase },
    /// 객체 내부 상태.
    InObject {
        node: usize,
        seen: BTreeSet<String>,
        phase: ObjPhase,
    },
    /// 배열 내부 상태.
    InArray {
        node: usize,
        count: usize,
        phase: ArrPhase,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NumPhase {
    AfterMinus,
    AfterZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum ObjPhase {
    /// `{` 직후: 공백, `}`(required 충족 시), 또는 `"`(키 시작).
    Start,
    /// 키 문자열 완료 후: 공백 또는 `:`.
    AfterKey(String),
    /// `:` 직후: 값 완료 후 돌아올 상태(실제 값은 스택 위 `ExpectValue`).
    AfterValue,
    /// `,` 직후: 공백 또는 `"`(다음 키 시작).
    AfterComma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ArrPhase {
    Start,
    AfterValue,
    AfterComma,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Branch {
    stack: Vec<Frame>,
}

impl Branch {
    fn start(root: usize) -> Self {
        Self {
            stack: vec![Frame::ExpectValue(root)],
        }
    }
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

fn set_bit(mask: &mut [u64; 4], b: u8) {
    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
}

fn set_ws_bits(mask: &mut [u64; 4]) {
    set_bit(mask, b' ');
    set_bit(mask, b'\t');
    set_bit(mask, b'\r');
    set_bit(mask, b'\n');
}

fn can_close_object(nodes: &[SchemaNode], node: usize, seen: &BTreeSet<String>) -> bool {
    match &nodes[node] {
        SchemaNode::Object { required, .. } => required.iter().all(|k| seen.contains(k)),
        _ => true,
    }
}

fn object_allows_more_keys(nodes: &[SchemaNode], node: usize, seen: &BTreeSet<String>) -> bool {
    match &nodes[node] {
        SchemaNode::Object {
            properties,
            additional,
            ..
        } => {
            !matches!(additional, AdditionalProps::Disallow)
                || properties.keys().any(|k| !seen.contains(k))
        }
        _ => true,
    }
}

fn object_value_schema_for_key(
    nodes: &[SchemaNode],
    node: usize,
    seen: &BTreeSet<String>,
    key: &str,
) -> Option<usize> {
    if seen.contains(key) {
        return None;
    }
    match &nodes[node] {
        SchemaNode::Object {
            properties,
            additional,
            ..
        } => {
            if let Some(&prop_id) = properties.get(key) {
                Some(prop_id)
            } else {
                match additional {
                    AdditionalProps::AllowAny => Some(usize::MAX), // Any sentinel
                    AdditionalProps::Disallow => None,
                    AdditionalProps::Schema(id) => Some(*id),
                }
            }
        }
        _ => Some(usize::MAX),
    }
}

/// 증분 바이트 단위 JSON Schema FSM 상태.
#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    nodes: Arc<Vec<SchemaNode>>,
    branches: Vec<Branch>,
}

impl JsonGrammarState {
    /// 유효한 완전한 JSON 값이 완성되었는지 여부.
    pub fn is_complete(&self) -> bool {
        self.branches.iter().any(|b| match b.stack.as_slice() {
            [] => true,
            [Frame::InNumber { phase, .. }] => matches!(
                phase,
                NumPhase::AfterZero
                    | NumPhase::IntDigits
                    | NumPhase::FracDigits
                    | NumPhase::ExpDigits
            ),
            _ => false,
        })
    }

    /// 아직 추가 토큰을 이어 붙일 수 있는 미종료 분기(예: 루트 숫자, 접두 중복 enum)가 있는지 여부.
    pub fn has_open_branch(&self) -> bool {
        self.branches.iter().any(|b| !b.stack.is_empty())
    }

    /// 다음 바이트로 허용되는 바이트들의 256비트 마스크(빠른 어휘 버킷 필터용).
    pub fn allowed_first_bytes(&self) -> [u64; 4] {
        let mut mask = [0u64; 4];
        for branch in &self.branches {
            self.branch_allowed_bytes(branch, &mut mask);
        }
        mask
    }

    fn branch_allowed_bytes(&self, branch: &Branch, mask: &mut [u64; 4]) {
        let Some(top) = branch.stack.last() else {
            set_ws_bits(mask);
            return;
        };
        match top {
            Frame::ExpectValue(node) => {
                set_ws_bits(mask);
                self.node_start_bytes(*node, mask, 0);
            }
            Frame::Literal { bytes, pos } => {
                if let Some(&b) = bytes.get(*pos) {
                    set_bit(mask, b);
                }
            }
            Frame::InString {
                escaped, hex_left, ..
            } => {
                if *hex_left > 0 {
                    for b in b'0'..=b'9' {
                        set_bit(mask, b);
                    }
                    for b in b'a'..=b'f' {
                        set_bit(mask, b);
                    }
                    for b in b'A'..=b'F' {
                        set_bit(mask, b);
                    }
                } else if *escaped {
                    for &b in b"\"\\/bfnrtu" {
                        set_bit(mask, b);
                    }
                } else {
                    for b in 0x20u8..=0xFF {
                        set_bit(mask, b);
                    }
                }
            }
            Frame::InNumber {
                integer_only,
                phase,
            } => {
                match phase {
                    NumPhase::AfterMinus => {
                        for b in b'0'..=b'9' {
                            set_bit(mask, b);
                        }
                    }
                    NumPhase::AfterZero => {
                        if !*integer_only {
                            set_bit(mask, b'.');
                            set_bit(mask, b'e');
                            set_bit(mask, b'E');
                        }
                        self.after_value_bytes(&branch.stack[..branch.stack.len() - 1], mask);
                    }
                    NumPhase::IntDigits => {
                        for b in b'0'..=b'9' {
                            set_bit(mask, b);
                        }
                        if !*integer_only {
                            set_bit(mask, b'.');
                            set_bit(mask, b'e');
                            set_bit(mask, b'E');
                        }
                        self.after_value_bytes(&branch.stack[..branch.stack.len() - 1], mask);
                    }
                    NumPhase::AfterDot => {
                        for b in b'0'..=b'9' {
                            set_bit(mask, b);
                        }
                    }
                    NumPhase::FracDigits => {
                        for b in b'0'..=b'9' {
                            set_bit(mask, b);
                        }
                        set_bit(mask, b'e');
                        set_bit(mask, b'E');
                        self.after_value_bytes(&branch.stack[..branch.stack.len() - 1], mask);
                    }
                    NumPhase::AfterExp => {
                        set_bit(mask, b'+');
                        set_bit(mask, b'-');
                        for b in b'0'..=b'9' {
                            set_bit(mask, b);
                        }
                    }
                    NumPhase::AfterExpSign => {
                        for b in b'0'..=b'9' {
                            set_bit(mask, b);
                        }
                    }
                    NumPhase::ExpDigits => {
                        for b in b'0'..=b'9' {
                            set_bit(mask, b);
                        }
                        self.after_value_bytes(&branch.stack[..branch.stack.len() - 1], mask);
                    }
                }
            }
            Frame::InObject { node, seen, phase } => {
                set_ws_bits(mask);
                match phase {
                    ObjPhase::Start => {
                        if can_close_object(&self.nodes, *node, seen) {
                            set_bit(mask, b'}');
                        }
                        if object_allows_more_keys(&self.nodes, *node, seen) {
                            set_bit(mask, b'"');
                        }
                    }
                    ObjPhase::AfterKey(_) => {
                        set_bit(mask, b':');
                    }
                    ObjPhase::AfterValue => {
                        if can_close_object(&self.nodes, *node, seen) {
                            set_bit(mask, b'}');
                        }
                        if object_allows_more_keys(&self.nodes, *node, seen) {
                            set_bit(mask, b',');
                        }
                    }
                    ObjPhase::AfterComma => {
                        set_bit(mask, b'"');
                    }
                }
            }
            Frame::InArray { node, count, phase } => {
                set_ws_bits(mask);
                let (min_items, max_items) = match &self.nodes[*node] {
                    SchemaNode::Array {
                        min_items,
                        max_items,
                        ..
                    } => (*min_items, *max_items),
                    _ => (0, None),
                };
                match phase {
                    ArrPhase::Start => {
                        if *count >= min_items {
                            set_bit(mask, b']');
                        }
                        if max_items.is_none_or(|m| *count < m) {
                            let item_node = match &self.nodes[*node] {
                                SchemaNode::Array { items, .. } => items.unwrap_or(usize::MAX),
                                _ => usize::MAX,
                            };
                            self.node_start_bytes(item_node, mask, 0);
                        }
                    }
                    ArrPhase::AfterValue => {
                        if *count >= min_items {
                            set_bit(mask, b']');
                        }
                        if max_items.is_none_or(|m| *count < m) {
                            set_bit(mask, b',');
                        }
                    }
                    ArrPhase::AfterComma => {
                        let item_node = match &self.nodes[*node] {
                            SchemaNode::Array { items, .. } => items.unwrap_or(usize::MAX),
                            _ => usize::MAX,
                        };
                        self.node_start_bytes(item_node, mask, 0);
                    }
                }
            }
        }
    }

    fn after_value_bytes(&self, parent_stack: &[Frame], mask: &mut [u64; 4]) {
        set_ws_bits(mask);
        match parent_stack.last() {
            None => {}
            Some(Frame::InObject { node, seen, .. }) => {
                if can_close_object(&self.nodes, *node, seen) {
                    set_bit(mask, b'}');
                }
                if object_allows_more_keys(&self.nodes, *node, seen) {
                    set_bit(mask, b',');
                }
            }
            Some(Frame::InArray { node, count, .. }) => {
                let (min_items, max_items) = match &self.nodes[*node] {
                    SchemaNode::Array {
                        min_items,
                        max_items,
                        ..
                    } => (*min_items, *max_items),
                    _ => (0, None),
                };
                if *count >= min_items {
                    set_bit(mask, b']');
                }
                if max_items.is_none_or(|m| *count < m) {
                    set_bit(mask, b',');
                }
            }
            _ => {}
        }
    }

    fn node_start_bytes(&self, node: usize, mask: &mut [u64; 4], depth: usize) {
        if depth > MAX_REF_DEPTH {
            return;
        }
        if node == usize::MAX {
            self.set_any_start_bytes(mask);
            return;
        }
        match &self.nodes[node] {
            SchemaNode::Any => self.set_any_start_bytes(mask),
            SchemaNode::Null => set_bit(mask, b'n'),
            SchemaNode::Bool => {
                set_bit(mask, b't');
                set_bit(mask, b'f');
            }
            SchemaNode::Integer | SchemaNode::Number => {
                set_bit(mask, b'-');
                for b in b'0'..=b'9' {
                    set_bit(mask, b);
                }
            }
            SchemaNode::String => set_bit(mask, b'"'),
            SchemaNode::Literal(l) => {
                if let Some(&b) = l.first() {
                    set_bit(mask, b);
                }
            }
            SchemaNode::Enum(lits) => {
                for l in lits {
                    if let Some(&b) = l.first() {
                        set_bit(mask, b);
                    }
                }
            }
            SchemaNode::Object { .. } => set_bit(mask, b'{'),
            SchemaNode::Array { .. } => set_bit(mask, b'['),
            SchemaNode::Union(subs) => {
                for &s in subs {
                    self.node_start_bytes(s, mask, depth + 1);
                }
            }
        }
    }

    fn set_any_start_bytes(&self, mask: &mut [u64; 4]) {
        set_bit(mask, b'{');
        set_bit(mask, b'[');
        set_bit(mask, b'"');
        set_bit(mask, b't');
        set_bit(mask, b'f');
        set_bit(mask, b'n');
        set_bit(mask, b'-');
        for b in b'0'..=b'9' {
            set_bit(mask, b);
        }
    }

    /// 바이트 시퀀스를 소비한 다음 상태를 반환한다(어느 바이트라도 거부되면 `None`).
    pub fn advance_bytes(&self, bytes: &[u8]) -> Option<Self> {
        let mut cur = self.branches.clone();
        for &b in bytes {
            let mut next = Vec::new();
            for br in cur {
                self.step_branch(br, b, &mut next);
            }
            if next.is_empty() {
                return None;
            }
            next.sort();
            next.dedup();
            if next.len() > MAX_ACTIVE_BRANCHES {
                next.truncate(MAX_ACTIVE_BRANCHES);
            }
            cur = next;
        }
        Some(Self {
            nodes: self.nodes.clone(),
            branches: cur,
        })
    }

    /// 현재 상태를 제자리에서 전진시킨다. 거부되면 상태를 변경하지 않고 `false`를 반환한다.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> bool {
        if let Some(next) = self.advance_bytes(bytes) {
            self.branches = next.branches;
            true
        } else {
            false
        }
    }

    fn step_branch(&self, mut br: Branch, b: u8, out: &mut Vec<Branch>) {
        let Some(top) = br.stack.pop() else {
            if is_ws(b) {
                out.push(br);
            }
            return;
        };
        match top {
            Frame::ExpectValue(node) => {
                if is_ws(b) {
                    br.stack.push(Frame::ExpectValue(node));
                    out.push(br);
                    return;
                }
                self.start_value(br, node, b, out, 0);
            }
            Frame::Literal { bytes, pos } => {
                if bytes.get(pos) == Some(&b) {
                    if pos + 1 < bytes.len() {
                        br.stack.push(Frame::Literal {
                            bytes,
                            pos: pos + 1,
                        });
                    }
                    out.push(br);
                }
            }
            Frame::InString {
                escaped,
                hex_left,
                hex_acc,
                mut key_buf,
            } => {
                if hex_left > 0 {
                    let digit = match b {
                        b'0'..=b'9' => (b - b'0') as u16,
                        b'a'..=b'f' => (b - b'a' + 10) as u16,
                        b'A'..=b'F' => (b - b'A' + 10) as u16,
                        _ => return,
                    };
                    let next_acc = (hex_acc << 4) | digit;
                    let next_left = hex_left - 1;
                    if next_left == 0 {
                        if let Some(ref mut kb) = key_buf {
                            let Some(ch) = char::from_u32(next_acc as u32) else {
                                return;
                            };
                            let mut enc = [0u8; 4];
                            kb.extend_from_slice(ch.encode_utf8(&mut enc).as_bytes());
                            if let Some(Frame::InObject { node, seen, .. }) = br.stack.last() {
                                if !self.key_prefix_possible(*node, seen, kb) {
                                    return;
                                }
                            }
                        }
                    }
                    br.stack.push(Frame::InString {
                        escaped: false,
                        hex_left: next_left,
                        hex_acc: if next_left == 0 { 0 } else { next_acc },
                        key_buf,
                    });
                    out.push(br);
                } else if escaped {
                    if b"\"\\/bfnrtu".contains(&b) {
                        if b == b'u' {
                            br.stack.push(Frame::InString {
                                escaped: false,
                                hex_left: 4,
                                hex_acc: 0,
                                key_buf,
                            });
                            out.push(br);
                            return;
                        }
                        if let Some(ref mut kb) = key_buf {
                            match b {
                                b'"' => kb.push(b'"'),
                                b'\\' => kb.push(b'\\'),
                                b'/' => kb.push(b'/'),
                                b'b' => kb.push(0x08),
                                b'f' => kb.push(0x0c),
                                b'n' => kb.push(b'\n'),
                                b'r' => kb.push(b'\r'),
                                b't' => kb.push(b'\t'),
                                _ => {}
                            }
                            if let Some(Frame::InObject { node, seen, .. }) = br.stack.last() {
                                if !self.key_prefix_possible(*node, seen, kb) {
                                    return;
                                }
                            }
                        }
                        br.stack.push(Frame::InString {
                            escaped: false,
                            hex_left: 0,
                            hex_acc: 0,
                            key_buf,
                        });
                        out.push(br);
                    }
                } else if b == b'\\' {
                    br.stack.push(Frame::InString {
                        escaped: true,
                        hex_left: 0,
                        hex_acc: 0,
                        key_buf,
                    });
                    out.push(br);
                } else if b == b'"' {
                    if let Some(key_bytes) = key_buf {
                        // 객체 키 문자열 완성 → UTF-8 검증 후 부모 InObject의 허용 키 검증!
                        let Ok(key) = String::from_utf8(key_bytes) else {
                            return;
                        };
                        if let Some(Frame::InObject { node, seen, phase }) = br.stack.last_mut() {
                            if object_value_schema_for_key(&self.nodes, *node, seen, &key).is_some() {
                                *phase = ObjPhase::AfterKey(key);
                                out.push(br);
                            }
                        }
                    } else {
                        out.push(br);
                    }
                } else if b >= 0x20 {
                    if let Some(ref mut kb) = key_buf {
                        // 키 조기 가지치기: 바이트 접두 비교로 분할된 UTF-8 BPE 토큰도 안전하게 처리한다.
                        kb.push(b);
                        if let Some(Frame::InObject { node, seen, .. }) = br.stack.last() {
                            if !self.key_prefix_possible(*node, seen, kb) {
                                return;
                            }
                        }
                    }
                    br.stack.push(Frame::InString {
                        escaped: false,
                        hex_left: 0,
                        hex_acc: 0,
                        key_buf,
                    });
                    out.push(br);
                }
            }
            Frame::InNumber {
                integer_only,
                phase,
            } => {
                let next_phase = match (phase, b) {
                    (NumPhase::AfterMinus, b'0') => Some(NumPhase::AfterZero),
                    (NumPhase::AfterMinus, b'1'..=b'9') => Some(NumPhase::IntDigits),
                    (NumPhase::AfterZero, b'.') if !integer_only => Some(NumPhase::AfterDot),
                    (NumPhase::AfterZero, b'e' | b'E') if !integer_only => Some(NumPhase::AfterExp),
                    (NumPhase::IntDigits, b'0'..=b'9') => Some(NumPhase::IntDigits),
                    (NumPhase::IntDigits, b'.') if !integer_only => Some(NumPhase::AfterDot),
                    (NumPhase::IntDigits, b'e' | b'E') if !integer_only => Some(NumPhase::AfterExp),
                    (NumPhase::AfterDot, b'0'..=b'9') => Some(NumPhase::FracDigits),
                    (NumPhase::FracDigits, b'0'..=b'9') => Some(NumPhase::FracDigits),
                    (NumPhase::FracDigits, b'e' | b'E') => Some(NumPhase::AfterExp),
                    (NumPhase::AfterExp, b'+' | b'-') => Some(NumPhase::AfterExpSign),
                    (NumPhase::AfterExp, b'0'..=b'9') => Some(NumPhase::ExpDigits),
                    (NumPhase::AfterExpSign, b'0'..=b'9') => Some(NumPhase::ExpDigits),
                    (NumPhase::ExpDigits, b'0'..=b'9') => Some(NumPhase::ExpDigits),
                    _ => None,
                };
                if let Some(np) = next_phase {
                    br.stack.push(Frame::InNumber {
                        integer_only,
                        phase: np,
                    });
                    out.push(br);
                    return;
                }
                // 숫자가 종료될 수 있는 상태이면 현재 바이트를 부모 프레임으로 넘긴다.
                let can_finish = matches!(
                    phase,
                    NumPhase::AfterZero
                        | NumPhase::IntDigits
                        | NumPhase::FracDigits
                        | NumPhase::ExpDigits
                );
                if can_finish {
                    self.step_branch(br, b, out);
                }
            }
            Frame::InObject {
                node,
                mut seen,
                phase,
            } => {
                if is_ws(b) {
                    br.stack.push(Frame::InObject { node, seen, phase });
                    out.push(br);
                    return;
                }
                match phase {
                    ObjPhase::Start => {
                        if b == b'}' && can_close_object(&self.nodes, node, &seen) {
                            out.push(br);
                        } else if b == b'"' && object_allows_more_keys(&self.nodes, node, &seen) {
                            br.stack.push(Frame::InObject {
                                node,
                                seen,
                                phase: ObjPhase::AfterValue,
                            });
                            br.stack.push(Frame::InString {
                                escaped: false,
                                hex_left: 0,
                                hex_acc: 0,
                                key_buf: Some(Vec::new()),
                            });
                            out.push(br);
                        }
                    }
                    ObjPhase::AfterKey(key) => {
                        if b == b':' {
                            if let Some(val_node) =
                                object_value_schema_for_key(&self.nodes, node, &seen, &key)
                            {
                                seen.insert(key);
                                br.stack.push(Frame::InObject {
                                    node,
                                    seen,
                                    phase: ObjPhase::AfterValue,
                                });
                                br.stack.push(Frame::ExpectValue(val_node));
                                out.push(br);
                            }
                        }
                    }
                    ObjPhase::AfterValue => {
                        if b == b'}' && can_close_object(&self.nodes, node, &seen) {
                            out.push(br);
                        } else if b == b',' && object_allows_more_keys(&self.nodes, node, &seen) {
                            br.stack.push(Frame::InObject {
                                node,
                                seen,
                                phase: ObjPhase::AfterComma,
                            });
                            out.push(br);
                        }
                    }
                    ObjPhase::AfterComma => {
                        if b == b'"' && object_allows_more_keys(&self.nodes, node, &seen) {
                            br.stack.push(Frame::InObject {
                                node,
                                seen,
                                phase: ObjPhase::AfterValue,
                            });
                            br.stack.push(Frame::InString {
                                escaped: false,
                                hex_left: 0,
                                hex_acc: 0,
                                key_buf: Some(Vec::new()),
                            });
                            out.push(br);
                        }
                    }
                }
            }
            Frame::InArray { node, count, phase } => {
                if is_ws(b) {
                    br.stack.push(Frame::InArray { node, count, phase });
                    out.push(br);
                    return;
                }
                let (item_node, min_items, max_items) = match &self.nodes[node] {
                    SchemaNode::Array {
                        items,
                        min_items,
                        max_items,
                    } => (items.unwrap_or(usize::MAX), *min_items, *max_items),
                    _ => (usize::MAX, 0, None),
                };
                match phase {
                    ArrPhase::Start => {
                        if b == b']' && count >= min_items {
                            out.push(br);
                        } else if max_items.is_none_or(|m| count < m) {
                            br.stack.push(Frame::InArray {
                                node,
                                count: count + 1,
                                phase: ArrPhase::AfterValue,
                            });
                            self.start_value(br, item_node, b, out, 0);
                        }
                    }
                    ArrPhase::AfterValue => {
                        if b == b']' && count >= min_items {
                            out.push(br);
                        } else if b == b',' && max_items.is_none_or(|m| count < m) {
                            br.stack.push(Frame::InArray {
                                node,
                                count,
                                phase: ArrPhase::AfterComma,
                            });
                            out.push(br);
                        }
                    }
                    ArrPhase::AfterComma => {
                        if max_items.is_none_or(|m| count < m) {
                            br.stack.push(Frame::InArray {
                                node,
                                count: count + 1,
                                phase: ArrPhase::AfterValue,
                            });
                            self.start_value(br, item_node, b, out, 0);
                        }
                    }
                }
            }
        }
    }

    fn key_prefix_possible(&self, node: usize, seen: &BTreeSet<String>, prefix: &[u8]) -> bool {
        if node == usize::MAX {
            return true;
        }
        match &self.nodes[node] {
            SchemaNode::Object {
                properties,
                additional,
                ..
            } => {
                if !matches!(additional, AdditionalProps::Disallow) {
                    return true;
                }
                properties
                    .keys()
                    .any(|k| !seen.contains(k) && k.as_bytes().starts_with(prefix))
            }
            _ => true,
        }
    }

    fn start_value(
        &self,
        mut br: Branch,
        node: usize,
        b: u8,
        out: &mut Vec<Branch>,
        depth: usize,
    ) {
        if depth > MAX_REF_DEPTH {
            return;
        }
        if node == usize::MAX {
            self.start_any(br, b, out);
            return;
        }
        match &self.nodes[node] {
            SchemaNode::Any => self.start_any(br, b, out),
            SchemaNode::Null => {
                if b == b'n' {
                    br.stack.push(Frame::Literal {
                        bytes: b"null".to_vec(),
                        pos: 1,
                    });
                    out.push(br);
                }
            }
            SchemaNode::Bool => {
                if b == b't' {
                    br.stack.push(Frame::Literal {
                        bytes: b"true".to_vec(),
                        pos: 1,
                    });
                    out.push(br);
                } else if b == b'f' {
                    br.stack.push(Frame::Literal {
                        bytes: b"false".to_vec(),
                        pos: 1,
                    });
                    out.push(br);
                }
            }
            SchemaNode::Integer => self.start_number(br, b, true, out),
            SchemaNode::Number => self.start_number(br, b, false, out),
            SchemaNode::String => {
                if b == b'"' {
                    br.stack.push(Frame::InString {
                        escaped: false,
                        hex_left: 0,
                        hex_acc: 0,
                        key_buf: None,
                    });
                    out.push(br);
                }
            }
            SchemaNode::Literal(lit) => {
                if lit.first() == Some(&b) {
                    if lit.len() > 1 {
                        br.stack.push(Frame::Literal {
                            bytes: lit.clone(),
                            pos: 1,
                        });
                    }
                    out.push(br);
                }
            }
            SchemaNode::Enum(lits) => {
                for lit in lits {
                    if lit.first() == Some(&b) {
                        let mut b2 = br.clone();
                        if lit.len() > 1 {
                            b2.stack.push(Frame::Literal {
                                bytes: lit.clone(),
                                pos: 1,
                            });
                        }
                        out.push(b2);
                    }
                }
            }
            SchemaNode::Object { .. } => {
                if b == b'{' {
                    br.stack.push(Frame::InObject {
                        node,
                        seen: BTreeSet::new(),
                        phase: ObjPhase::Start,
                    });
                    out.push(br);
                }
            }
            SchemaNode::Array { .. } => {
                if b == b'[' {
                    br.stack.push(Frame::InArray {
                        node,
                        count: 0,
                        phase: ArrPhase::Start,
                    });
                    out.push(br);
                }
            }
            SchemaNode::Union(subs) => {
                for &sub in subs {
                    self.start_value(br.clone(), sub, b, out, depth + 1);
                }
            }
        }
    }

    fn start_any(&self, mut br: Branch, b: u8, out: &mut Vec<Branch>) {
        match b {
            b'{' => {
                br.stack.push(Frame::InObject {
                    node: usize::MAX,
                    seen: BTreeSet::new(),
                    phase: ObjPhase::Start,
                });
                out.push(br);
            }
            b'[' => {
                br.stack.push(Frame::InArray {
                    node: usize::MAX,
                    count: 0,
                    phase: ArrPhase::Start,
                });
                out.push(br);
            }
            b'"' => {
                br.stack.push(Frame::InString {
                    escaped: false,
                    hex_left: 0,
                    hex_acc: 0,
                    key_buf: None,
                });
                out.push(br);
            }
            b't' => {
                br.stack.push(Frame::Literal {
                    bytes: b"true".to_vec(),
                    pos: 1,
                });
                out.push(br);
            }
            b'f' => {
                br.stack.push(Frame::Literal {
                    bytes: b"false".to_vec(),
                    pos: 1,
                });
                out.push(br);
            }
            b'n' => {
                br.stack.push(Frame::Literal {
                    bytes: b"null".to_vec(),
                    pos: 1,
                });
                out.push(br);
            }
            b'-' | b'0'..=b'9' => self.start_number(br, b, false, out),
            _ => {}
        }
    }

    fn start_number(&self, mut br: Branch, b: u8, integer_only: bool, out: &mut Vec<Branch>) {
        let phase = match b {
            b'-' => Some(NumPhase::AfterMinus),
            b'0' => Some(NumPhase::AfterZero),
            b'1'..=b'9' => Some(NumPhase::IntDigits),
            _ => None,
        };
        if let Some(p) = phase {
            br.stack.push(Frame::InNumber {
                integer_only,
                phase: p,
            });
            out.push(br);
        }
    }
}

// ---------------------------------------------------------------------------
// 어휘 바이트 인덱스 및 사고-채널 인식 로짓 마스커
// ---------------------------------------------------------------------------

/// 토크나이저 어휘를 첫 바이트 256버킷으로 1회 색인한 읽기 전용 테이블.
#[derive(Debug)]
pub struct VocabByteIndex {
    buckets: [Vec<u32>; 256],
    bytes: Vec<Vec<u8>>,
}

impl VocabByteIndex {
    /// 토크나이저에서 어휘 바이트 인덱스를 지연 생성한다.
    pub fn build(tokenizer: &Tokenizer) -> Self {
        let vocab = tokenizer.vocab_size();
        let mut buckets: [Vec<u32>; 256] = std::array::from_fn(|_| Vec::new());
        let mut bytes = Vec::with_capacity(vocab);
        for id in 0..vocab as u32 {
            let b = tokenizer
                .token_bytes(id, true)
                .ok()
                .flatten()
                .unwrap_or_default();
            if let Some(&first) = b.first() {
                buckets[first as usize].push(id);
            }
            bytes.push(b);
        }
        Self { buckets, bytes }
    }

    /// 테스트용: 토큰 바이트 목록으로 직접 인덱스를 구성한다.
    pub fn from_token_bytes(entries: Vec<Vec<u8>>) -> Self {
        let mut buckets: [Vec<u32>; 256] = std::array::from_fn(|_| Vec::new());
        for (idx, b) in entries.iter().enumerate() {
            if let Some(&first) = b.first() {
                buckets[first as usize].push(idx as u32);
            }
        }
        Self {
            buckets,
            bytes: entries,
        }
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map(Vec::as_slice).unwrap_or(&[])
    }
}

/// 모델별 사고 채널 종료 감지 후 JSON 마스킹 활성화 시점.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskActivation {
    /// 첫 토큰부터 즉시 JSON 문법 강제.
    Immediate,
    /// Muse Glimmer: `to=user<|message|>` 이후 활성화(또는 첫 비공백이 `{`/`[`면 즉시 활성화).
    PendingMuseFinal,
    /// Qwen4: `</think>` 이후 활성화(또는 첫 비공백이 `{`/`[`면 즉시 활성화).
    PendingQwen4ThinkEnd,
    /// Hy4.1: `</think:opensource>` 이후 활성화(또는 첫 비공백이 `{`/`[`면 즉시 활성화).
    PendingHy41ThinkEnd,
}

/// 사고 채널을 인식하는 증분 JSON Schema 로짓 마스커.
pub struct JsonLogitMasker {
    vocab: Arc<VocabByteIndex>,
    stop_ids: Vec<u32>,
    state: JsonGrammarState,
    activation: MaskActivation,
    active: bool,
    saw_non_ws_prefix: bool,
    pending_buf: String,
}

impl JsonLogitMasker {
    pub fn new(
        vocab: Arc<VocabByteIndex>,
        stop_ids: Vec<u32>,
        grammar: &JsonGrammar,
        activation: MaskActivation,
    ) -> Self {
        let active = activation == MaskActivation::Immediate;
        Self {
            vocab,
            stop_ids,
            state: grammar.initial_state(),
            activation,
            active,
            saw_non_ws_prefix: false,
            pending_buf: String::new(),
        }
    }

    /// 현재 바이트 단위 JSON 마스킹이 활성화되었는지 여부.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// 현재 JSON 값이 문법적으로 완성되었는지 여부.
    pub fn is_complete(&self) -> bool {
        self.active && self.state.is_complete()
    }

    /// 허용되지 않는 토큰 로짓을 `-inf`로 마스킹한다.
    ///
    /// - 사고 채널 대기 중(`!active`)이면 로짓을 건드리지 않는다.
    /// - 허용 후보가 0개인 막다른 길(dead-end)에서는 원본 로짓을 보존해 NaN/`-inf` 붕괴를 막는다.
    pub fn mask_logits(&self, logits: &mut [f32]) {
        if !self.active || logits.is_empty() {
            return;
        }
        let mut allowed = vec![false; logits.len()];
        let mut count = 0usize;

        if self.state.is_complete() {
            for &sid in &self.stop_ids {
                if let Some(slot) = allowed.get_mut(sid as usize) {
                    if !*slot && logits[sid as usize].is_finite() {
                        *slot = true;
                        count += 1;
                    }
                }
            }
        }

        if count == 0 || self.state.has_open_branch() {
            let mask = self.state.allowed_first_bytes();
            for word_idx in 0..4 {
                let mut w = mask[word_idx];
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let byte = (word_idx << 6) | tz;
                    for &tok_id in &self.vocab.buckets[byte] {
                        let idx = tok_id as usize;
                        if idx >= logits.len() || allowed[idx] || !logits[idx].is_finite() {
                            continue;
                        }
                        let tb = self.vocab.token_bytes(tok_id);
                        if self.state.advance_bytes(tb).is_some() {
                            allowed[idx] = true;
                            count += 1;
                        }
                    }
                }
            }
        }

        // Dead-end safety guard: 후보가 0개면 원본 로짓을 그대로 유지한다.
        if count == 0 {
            return;
        }
        for (idx, logit) in logits.iter_mut().enumerate() {
            if !allowed[idx] {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// 샘플링 확정 토큰을 마스커에 반영한다(`raw_piece`는 특수 구조 태그 포함 텍스트).
    pub fn accept_token(&mut self, token_id: u32, raw_piece: Option<&str>) {
        if self.active {
            if self.stop_ids.contains(&token_id) {
                return;
            }
            let bytes = self.vocab.token_bytes(token_id);
            if !bytes.is_empty() {
                let _ = self.state.feed_bytes(bytes);
            } else if let Some(p) = raw_piece {
                let _ = self.state.feed_bytes(p.as_bytes());
            }
            return;
        }

        let piece = raw_piece.unwrap_or_else(|| {
            std::str::from_utf8(self.vocab.token_bytes(token_id)).unwrap_or("")
        });
        if piece.is_empty() {
            return;
        }
        self.pending_buf.push_str(piece);

        let marker = match self.activation {
            MaskActivation::Immediate => {
                self.active = true;
                return;
            }
            MaskActivation::PendingMuseFinal => "to=user<|message|>",
            MaskActivation::PendingQwen4ThinkEnd => "</think>",
            MaskActivation::PendingHy41ThinkEnd => "</think:opensource>",
        };

        if let Some(pos) = self.pending_buf.find(marker) {
            let after = self.pending_buf[pos + marker.len()..].to_string();
            self.pending_buf.clear();
            self.active = true;
            if !after.is_empty() {
                let _ = self.state.feed_bytes(after.as_bytes());
            }
            return;
        }

        // Muse에서 사고 블록 없이 첫 비공백 문자가 바로 `{`/`[`로 시작한 경우에만 즉시 활성화한다.
        // Qwen4/Hy4.1은 프롬프트가 이미 <think>/<think:opensource>로 끝나므로 닫힘 마커만 기다린다.
        if self.activation == MaskActivation::PendingMuseFinal && !self.saw_non_ws_prefix {
            let trimmed = self.pending_buf.trim_start();
            if let Some(&first) = trimmed.as_bytes().first() {
                if matches!(first, b'{' | b'[') {
                    let payload = trimmed.to_string();
                    self.pending_buf.clear();
                    self.active = true;
                    let _ = self.state.feed_bytes(payload.as_bytes());
                    return;
                }
                self.saw_non_ws_prefix = true;
            }
        }

        // 버퍼가 무한정 커지지 않도록 마커 길이만큼만 꼬리를 유지한다.
        let keep = marker.len() + 16;
        if self.pending_buf.len() > keep * 4 {
            let mut cut = self.pending_buf.len() - keep;
            while !self.pending_buf.is_char_boundary(cut) {
                cut += 1;
            }
            self.pending_buf.drain(..cut);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_response_format_validates_types_and_refs() {
        assert!(parse_response_format(None).unwrap().is_none());
        assert_eq!(
            parse_response_format(Some(&json!({"type": "text"}))).unwrap(),
            Some(ResponseFormat::Text)
        );
        assert_eq!(
            parse_response_format(Some(&json!({"type": "json_object"}))).unwrap(),
            Some(ResponseFormat::JsonObject)
        );
        let ok_schema = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "person",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": { "name": { "type": "string" } },
                    "required": ["name"],
                    "additionalProperties": false
                }
            }
        });
        assert!(matches!(
            parse_response_format(Some(&ok_schema)).unwrap(),
            Some(ResponseFormat::JsonSchema { .. })
        ));
        assert!(parse_response_format(Some(&json!({"type": "xml"}))).is_err());
        assert!(parse_response_format(Some(&json!({"type": "json_schema"}))).is_err());
        let bad_ref = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "bad",
                "schema": { "$ref": "#/$defs/DoesNotExist" }
            }
        });
        assert!(parse_response_format(Some(&bad_ref)).is_err());
    }

    #[test]
    fn enforces_object_required_additional_properties_and_no_duplicates() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "age": { "type": "integer" }
            },
            "required": ["name", "age"],
            "additionalProperties": false
        });
        let g = JsonGrammar::from_schema(&schema).unwrap();
        let ok = g
            .initial_state()
            .advance_bytes(br#"{"name":"Alice","age":30}"#)
            .expect("유효 JSON 통과");
        assert!(ok.is_complete());

        // required 누락 시 닫기 거부
        assert!(g.initial_state().advance_bytes(br#"{"name":"Alice"}"#).is_none());
        // additionalProperties: false 위반 키 거부
        assert!(g.initial_state().advance_bytes(br#"{"extra":1}"#).is_none());
        // 중복 키 거부
        assert!(g
            .initial_state()
            .advance_bytes(br#"{"name":"A","name":"B","age":1}"#)
            .is_none());
        // integer에 소수점 거부
        assert!(g
            .initial_state()
            .advance_bytes(br#"{"name":"A","age":1.5}"#)
            .is_none());
    }

    #[test]
    fn enforces_enum_const_array_bounds_refs_and_anyof() {
        let schema = json!({
            "$defs": {
                "tag": { "type": "string" }
            },
            "type": "object",
            "properties": {
                "kind": { "const": "v1" },
                "status": { "enum": ["ok", "err"] },
                "tags": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/tag" },
                    "minItems": 1,
                    "maxItems": 2
                },
                "payload": {
                    "anyOf": [
                        { "type": "null" },
                        { "type": "boolean" },
                        { "type": "number" }
                    ]
                }
            },
            "required": ["kind", "status", "tags", "payload"],
            "additionalProperties": false
        });
        let g = JsonGrammar::from_schema(&schema).unwrap();
        assert!(g
            .initial_state()
            .advance_bytes(br#"{"kind":"v1","status":"ok","tags":["a"],"payload":-3.14e+2}"#)
            .unwrap()
            .is_complete());
        assert!(g
            .initial_state()
            .advance_bytes(br#"{"kind":"v1","status":"err","tags":["a","b"],"payload":null}"#)
            .unwrap()
            .is_complete());
        // const 불일치
        assert!(g
            .initial_state()
            .advance_bytes(br#"{"kind":"v2","status":"ok","tags":["a"],"payload":true}"#)
            .is_none());
        // minItems=1 위반
        assert!(g
            .initial_state()
            .advance_bytes(br#"{"kind":"v1","status":"ok","tags":[],"payload":true}"#)
            .is_none());
        // maxItems=2 위반
        assert!(g
            .initial_state()
            .advance_bytes(br#"{"kind":"v1","status":"ok","tags":["a","b","c"],"payload":true}"#)
            .is_none());
    }

    #[test]
    fn string_escapes_and_unicode_hex_work() {
        let g = JsonGrammar::from_schema(&json!({"type": "string"})).unwrap();
        let st = g
            .initial_state()
            .advance_bytes(br#""hello\n\t\"\\\u0041""#)
            .expect("유효 이스케이프 문자열");
        assert!(st.is_complete());
        // 잘못된 이스케이프 \q 거부
        assert!(g.initial_state().advance_bytes(br#""\q""#).is_none());
        // 잘못된 \uXXXX 거부
        assert!(g.initial_state().advance_bytes(br#""\u00GG""#).is_none());
    }

    #[test]
    fn fuzz_50_seeds_always_produce_valid_schema_conforming_json() {
        let schema = json!({
            "type": "object",
            "properties": {
                "ok": { "type": "boolean" },
                "n": { "type": "integer" },
                "mode": { "enum": ["a", "b"] },
                "items": { "type": "array", "items": { "type": "string" }, "minItems": 0, "maxItems": 2 }
            },
            "required": ["ok", "n", "mode", "items"],
            "additionalProperties": false
        });
        let grammar = JsonGrammar::from_schema(&schema).unwrap();
        let tokens: Vec<Vec<u8>> = [
            "{", "}", "[", "]", ":", ",", "\"", "ok", "n", "mode", "items", "true", "false",
            "a", "b", "0", "1", "2", "-", " ", "x", "\"ok\":", "\"n\":", "\"mode\":", "\"items\":",
        ]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
        let vocab = Arc::new(VocabByteIndex::from_token_bytes(tokens.clone()));
        let eos_id = tokens.len() as u32;

        for seed in 1u64..=50 {
            let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut masker = JsonLogitMasker::new(
                vocab.clone(),
                vec![eos_id],
                &grammar,
                MaskActivation::Immediate,
            );
            let mut out = Vec::new();
            for _ in 0..80 {
                let mut logits = vec![0.0f32; tokens.len() + 1];
                masker.mask_logits(&mut logits);
                let valid: Vec<usize> = logits
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
                    .map(|(i, _)| i)
                    .collect();
                assert!(!valid.is_empty(), "seed={seed}: 후보 0개");
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let pick = valid[(rng as usize >> 33) % valid.len()];
                if pick == eos_id as usize {
                    break;
                }
                out.extend_from_slice(&tokens[pick]);
                masker.accept_token(pick as u32, None);
            }
            if masker.is_complete() {
                let s = std::str::from_utf8(&out).unwrap();
                let v: Value = serde_json::from_str(s)
                    .unwrap_or_else(|e| panic!("seed={seed} invalid JSON {s:?}: {e}"));
                let obj = v.as_object().unwrap();
                assert!(obj["ok"].is_boolean());
                assert!(
                    obj["n"].is_i64()
                        || obj["n"].is_u64()
                        || obj["n"].as_f64().is_some_and(|x| x.is_finite() && x.fract() == 0.0),
                    "integer violation: {:?}",
                    obj["n"]
                );
                assert!(matches!(obj["mode"].as_str(), Some("a" | "b")));
                let arr = obj["items"].as_array().unwrap();
                assert!(arr.len() <= 2);
            }
        }
    }

    #[test]
    fn logit_masker_activates_after_reasoning_channel_and_guards_dead_end() {
        let vocab = Arc::new(VocabByteIndex::from_token_bytes(vec![
            b"{".to_vec(),
            b"}".to_vec(),
            b"bad".to_vec(),
        ]));
        let g = JsonGrammar::json_object();

        for (act, close_tag) in [
            (MaskActivation::PendingMuseFinal, "to=user<|message|>"),
            (MaskActivation::PendingQwen4ThinkEnd, "</think>"),
            (MaskActivation::PendingHy41ThinkEnd, "</think:opensource>"),
        ] {
            let mut masker = JsonLogitMasker::new(vocab.clone(), vec![3], &g, act);
            assert!(!masker.is_active());
            let mut logits = vec![1.0, 2.0, 3.0, 4.0];
            masker.mask_logits(&mut logits);
            assert_eq!(logits, vec![1.0, 2.0, 3.0, 4.0]);

            masker.accept_token(99, Some("thinking..."));
            assert!(!masker.is_active());
            masker.accept_token(99, Some(close_tag));
            assert!(masker.is_active());

            let mut logits2 = vec![1.0, 2.0, 3.0, 4.0];
            masker.mask_logits(&mut logits2);
            assert!(logits2[0].is_finite(), "`{{`는 허용되어야 함");
            assert!(logits2[1].is_infinite(), "`}}`는 거부되어야 함");
            assert!(logits2[2].is_infinite(), "`bad`는 거부되어야 함");
        }

        // Dead-end safety guard: 어휘에 허용 토큰이 하나도 없으면 원본 로짓을 보존해야 한다.
        let empty_vocab = Arc::new(VocabByteIndex::from_token_bytes(vec![b"xyz".to_vec()]));
        let masker = JsonLogitMasker::new(empty_vocab, vec![], &g, MaskActivation::Immediate);
        let mut logits = vec![1.5];
        masker.mask_logits(&mut logits);
        assert_eq!(logits, vec![1.5]);
    }

    #[test]
    fn supports_utf8_korean_keys_across_split_bytes_and_unicode_escapes() {
        let schema = json!({
            "type": "object",
            "properties": {
                "이름": { "type": "string" },
                "점수": { "type": "integer" },
                "a": { "type": "integer" }
            },
            "required": ["이름", "점수"],
            "additionalProperties": false
        });
        let g = JsonGrammar::from_schema(&schema).unwrap();

        // 1바이트씩 공급해 멀티바이트 UTF-8 키가 BPE 토큰 경계에서 쪼개진 상황을 재현한다.
        let mut st = g.initial_state();
        for &b in "{\"이름\":\"돌쇠\",\"점수\":100}".as_bytes() {
            assert!(st.feed_bytes(&[b]), "UTF-8 바이트 {b:#x} 거부");
        }
        assert!(st.is_complete());

        // \u0061 이스케이프 키가 스키마 속성 "a"로 디코딩되어 매칭되어야 한다.
        let esc = g
            .initial_state()
            .advance_bytes(r#"{"이름":"돌쇠","점수":1,"\u0061":2}"#.as_bytes())
            .expect("\\uXXXX 이스케이프 키 통과");
        assert!(esc.is_complete());

        // additionalProperties: false 위반 한글 키 거부
        assert!(g
            .initial_state()
            .advance_bytes("{\"다른키\":1}".as_bytes())
            .is_none());
    }

    #[test]
    fn root_integer_and_overlapping_enum_allow_continuation_with_eos() {
        // 루트 integer: "1" 이후 EOS와 추가 숫자 "2"가 모두 허용되어야 한다.
        let int_g = JsonGrammar::from_schema(&json!({"type": "integer"})).unwrap();
        let vocab = Arc::new(VocabByteIndex::from_token_bytes(vec![
            b"1".to_vec(),
            b"2".to_vec(),
            b"a".to_vec(),
        ]));
        let eos = 3u32;
        let mut masker = JsonLogitMasker::new(vocab, vec![eos], &int_g, MaskActivation::Immediate);
        masker.accept_token(0, None); // "1"
        assert!(masker.is_complete());
        let mut logits = vec![0.0f32; 4];
        masker.mask_logits(&mut logits);
        assert!(logits[1].is_finite(), "숫자 연속 토큰 `2`가 허용되어야 함");
        assert!(logits[eos as usize].is_finite(), "EOS가 허용되어야 함");
        assert!(logits[2].is_infinite(), "비숫자 토큰 `a`는 거부되어야 함");

        // 닫힌 루트 객체 `{}`는 열린 분기가 없으므로 EOS만 허용한다.
        let obj_g = JsonGrammar::json_object();
        let obj_vocab = Arc::new(VocabByteIndex::from_token_bytes(vec![
            b"{}".to_vec(),
            b" ".to_vec(),
        ]));
        let mut obj_masker = JsonLogitMasker::new(obj_vocab, vec![2], &obj_g, MaskActivation::Immediate);
        obj_masker.accept_token(0, None);
        let mut obj_logits = vec![0.0f32; 3];
        obj_masker.mask_logits(&mut obj_logits);
        assert!(obj_logits[2].is_finite(), "닫힌 객체 후 EOS 허용");
        assert!(obj_logits[1].is_infinite(), "닫힌 객체 후 후행 공백 차단");
    }

    #[test]
    fn reasoning_with_braces_and_long_thought_does_not_falsely_activate() {
        let vocab = Arc::new(VocabByteIndex::from_token_bytes(vec![b"{".to_vec()]));
        let g = JsonGrammar::json_object();
        let long_thought = format!("생각 시작 {} {{\"draft\": 1}} 계속 추론 중 ", "가".repeat(120));

        for (act, close_tag) in [
            (MaskActivation::PendingQwen4ThinkEnd, "</think>"),
            (MaskActivation::PendingHy41ThinkEnd, "</think:opensource>"),
            (MaskActivation::PendingMuseFinal, "to=user<|message|>"),
        ] {
            let mut masker = JsonLogitMasker::new(vocab.clone(), vec![1], &g, act);
            masker.accept_token(99, Some(&long_thought));
            assert!(!masker.is_active(), "{act:?}: 사고 중 JSON 초안이 마스킹을 오발동하면 안 됨");
            masker.accept_token(99, Some("{\"another\":2}"));
            assert!(!masker.is_active(), "{act:?}: 닫힘 태그 전 중괄호 오발동 금지");
            masker.accept_token(99, Some(close_tag));
            assert!(masker.is_active(), "{act:?}: 닫힘 태그 후 활성화되어야 함");
        }
    }
}
