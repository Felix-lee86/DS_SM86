//! 객체 키 순서를 보존하는 최소 JSON 트리.
//!
//! `serde_json`은 `preserve_order` 없이 객체를 `BTreeMap`(키 알파벳순)으로 읽는다. 공식 Glimmer
//! `chat_template.jinja`는 `tojson`(= Python `json.dumps(ensure_ascii=False)`)으로 도구 스키마와
//! 이전 턴 도구 호출 인자를 **클라이언트가 보낸 키 순서 그대로** 렌더링하므로, 알파벳순으로 바뀐
//! 프롬프트는 학습 분포(`"type"`이 맨 앞)와 달라진다. `preserve_order`는 새 크레이트(`foldhash`)를
//! 끌어오므로 쓰지 않고, 요청 원문에서 순서를 읽는 이 파서로 대체한다.

use serde_json::Value;

const MAX_DEPTH: usize = 128;

/// 키 순서를 보존한 JSON 값.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OJson {
    Null,
    Bool(bool),
    /// 숫자는 `serde_json`이 정규화한 문자열로 보관한다(부동소수 비교를 피하려고 문자열).
    Num(String),
    Str(String),
    Arr(Vec<OJson>),
    Obj(Vec<(String, OJson)>),
}

impl OJson {
    /// JSON 텍스트를 읽는다. 문법 오류·과도한 중첩·꼬리 문자가 있으면 `None`.
    pub fn parse(text: &str) -> Option<OJson> {
        let mut p = Parser { s: text.as_bytes(), text, i: 0 };
        p.ws();
        let v = p.value(0)?;
        p.ws();
        (p.i == p.s.len()).then_some(v)
    }

    /// `Value`(키 알파벳순)에서 변환한다. 원문 순서가 없을 때의 폴백이다.
    pub fn from_value(value: &Value) -> OJson {
        match value {
            Value::Null => OJson::Null,
            Value::Bool(b) => OJson::Bool(*b),
            Value::Number(n) => OJson::Num(n.to_string()),
            Value::String(s) => OJson::Str(s.clone()),
            Value::Array(a) => OJson::Arr(a.iter().map(OJson::from_value).collect()),
            Value::Object(m) => {
                OJson::Obj(m.iter().map(|(k, v)| (k.clone(), OJson::from_value(v))).collect())
            }
        }
    }

    /// `serde_json::Value`로 변환한다(키 순서는 사라진다).
    pub fn to_value(&self) -> Value {
        match self {
            OJson::Null => Value::Null,
            OJson::Bool(b) => Value::Bool(*b),
            OJson::Num(n) => serde_json::from_str(n).unwrap_or(Value::Null),
            OJson::Str(s) => Value::String(s.clone()),
            OJson::Arr(a) => Value::Array(a.iter().map(OJson::to_value).collect()),
            OJson::Obj(m) => {
                Value::Object(m.iter().map(|(k, v)| (k.clone(), v.to_value())).collect())
            }
        }
    }

    /// 객체의 키 값(없거나 객체가 아니면 `None`).
    pub fn get(&self, key: &str) -> Option<&OJson> {
        match self {
            OJson::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[OJson]> {
        match self {
            OJson::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, OJson)]> {
        match self {
            OJson::Obj(m) => Some(m),
            _ => None,
        }
    }

    /// Python `json.dumps(value, ensure_ascii=False)`와 같은 직렬화(구분자 `", "`, `": "`).
    pub fn py_json(&self) -> String {
        let mut out = String::new();
        self.write_py_json(&mut out);
        out
    }

    fn write_py_json(&self, out: &mut String) {
        match self {
            OJson::Null => out.push_str("null"),
            OJson::Bool(true) => out.push_str("true"),
            OJson::Bool(false) => out.push_str("false"),
            OJson::Num(n) => out.push_str(n),
            OJson::Str(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
            OJson::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_py_json(out);
                }
                out.push(']');
            }
            OJson::Obj(map) => {
                out.push('{');
                for (i, (key, item)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(key).unwrap_or_default());
                    out.push_str(": ");
                    item.write_py_json(out);
                }
                out.push('}');
            }
        }
    }
}

struct Parser<'a> {
    s: &'a [u8],
    text: &'a str,
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn eat(&mut self, lit: &str) -> bool {
        if self.text[self.i..].starts_with(lit) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Option<OJson> {
        if depth > MAX_DEPTH {
            return None;
        }
        match *self.s.get(self.i)? {
            b'{' => {
                self.i += 1;
                let mut members = Vec::new();
                self.ws();
                if self.eat("}") {
                    return Some(OJson::Obj(members));
                }
                loop {
                    self.ws();
                    let key = self.string()?;
                    self.ws();
                    if !self.eat(":") {
                        return None;
                    }
                    self.ws();
                    let v = self.value(depth + 1)?;
                    // 중복 키는 `serde_json`과 같이 마지막 값이 이긴다(위치는 첫 등장).
                    if let Some(slot) = members.iter_mut().find(|(k, _): &&mut (String, OJson)| *k == key) {
                        slot.1 = v;
                    } else {
                        members.push((key, v));
                    }
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    return self.eat("}").then_some(OJson::Obj(members));
                }
            }
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                self.ws();
                if self.eat("]") {
                    return Some(OJson::Arr(items));
                }
                loop {
                    self.ws();
                    items.push(self.value(depth + 1)?);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    return self.eat("]").then_some(OJson::Arr(items));
                }
            }
            b'"' => self.string().map(OJson::Str),
            b't' => self.eat("true").then_some(OJson::Bool(true)),
            b'f' => self.eat("false").then_some(OJson::Bool(false)),
            b'n' => self.eat("null").then_some(OJson::Null),
            _ => self.number(),
        }
    }

    /// 문자열 토큰을 `serde_json`으로 해석해(이스케이프·서로게이트 처리) 디코드한다.
    fn string(&mut self) -> Option<String> {
        if self.s.get(self.i) != Some(&b'"') {
            return None;
        }
        let start = self.i;
        self.i += 1;
        while let Some(&b) = self.s.get(self.i) {
            match b {
                b'\\' => self.i += 2,
                b'"' => {
                    self.i += 1;
                    return serde_json::from_str(&self.text[start..self.i]).ok();
                }
                _ => self.i += 1,
            }
        }
        None
    }

    fn number(&mut self) -> Option<OJson> {
        let start = self.i;
        while self.i < self.s.len()
            && matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        {
            self.i += 1;
        }
        let n: serde_json::Number = serde_json::from_str(&self.text[start..self.i]).ok()?;
        Some(OJson::Num(n.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_key_order_and_matches_python_dumps() {
        let raw = r#"{ "type":"object", "properties":{"path":{"type":"string","description":"경로 \"x\""}},
            "required":["path"], "n": [1, 2.5, -3e2, true, null] }"#;
        let v = OJson::parse(raw).expect("파싱");
        assert_eq!(
            v.py_json(),
            "{\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\", \"description\": \"경로 \\\"x\\\"\"}}, \"required\": [\"path\"], \"n\": [1, 2.5, -300.0, true, null]}"
        );
        // serde_json 기본(알파벳순)과 달리 원문 순서를 유지한다.
        assert_eq!(v.as_object().unwrap()[0].0, "type");
    }

    #[test]
    fn to_value_equals_serde_and_rejects_bad_json() {
        let raw = r#"{"b":1,"a":{"z":[1,{"y":"\u00e9\ud83d\ude00"}],"c":false}}"#;
        let v = OJson::parse(raw).unwrap();
        assert_eq!(v.to_value(), serde_json::from_str::<Value>(raw).unwrap());
        assert_eq!(OJson::from_value(&v.to_value()).py_json(), "{\"a\": {\"c\": false, \"z\": [1, {\"y\": \"é😀\"}]}, \"b\": 1}");
        for bad in ["", "{", "{\"a\":}", "[1,]", "{\"a\":1} x", "nul", "\"abc"] {
            assert!(OJson::parse(bad).is_none(), "{bad}");
        }
        assert!(OJson::parse(&"[".repeat(300)).is_none());
    }

    #[test]
    fn duplicate_keys_keep_first_position_last_value() {
        let v = OJson::parse(r#"{"a":1,"b":2,"a":3}"#).unwrap();
        assert_eq!(v.py_json(), "{\"a\": 3, \"b\": 2}");
    }
}
