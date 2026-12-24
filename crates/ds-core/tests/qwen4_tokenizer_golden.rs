//! Qwen4 토크나이저 골든(47 케이스) 검증.
//!
//! 실제 `tokenizer.json`이 필요하므로 `QWEN4_MODEL_DIR`(tokenizer.json·config.json 디렉터리)이
//! 설정된 경우에만 실행한다(미설정 시 건너뜀). 골든은 `fixtures/`에 포함되어 있다.

use ds_core::tokenizer::{PreTokenizerKind, Tokenizer};
use serde_json::Value;

const GOLDEN: &str = include_str!("fixtures/qwen4_tokenizer_golden.json");

#[test]
fn qwen4_tokenizer_golden_47_of_47() {
    let Ok(dir) = std::env::var("QWEN4_MODEL_DIR") else {
        eprintln!("QWEN4_MODEL_DIR 미설정 — 골든 검증 건너뜀");
        return;
    };
    let tok = Tokenizer::from_file(std::path::Path::new(&dir).join("tokenizer.json"))
        .expect("tokenizer.json 로드");
    assert_eq!(tok.pre_tokenizer_kind(), PreTokenizerKind::Qwen4);

    let cases: Vec<Value> = serde_json::from_str(GOLDEN).expect("golden json");
    assert_eq!(cases.len(), 47);
    let (mut id_ok, mut dec_ok) = (0, 0);
    for (n, case) in cases.iter().enumerate() {
        let mut ids = Vec::new();
        let mut text = String::new();
        for seg in case["segments"].as_array().unwrap() {
            let s = seg[0].as_str().unwrap();
            let parse_special = seg[1].as_bool().unwrap();
            ids.extend(tok.encode_with_special(s, parse_special).unwrap());
            text.push_str(s);
        }
        let want: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        if ids == want {
            id_ok += 1;
        } else {
            eprintln!("ID 불일치 #{n} {}: got={ids:?} want={want:?}", case["name"]);
        }
        if tok.decode(&want, false).unwrap() == text {
            dec_ok += 1;
        } else {
            eprintln!("디코드 불일치 #{n}");
        }
    }
    eprintln!("골든 ID 일치 {id_ok}/47, 디코드 일치 {dec_ok}/47");
    assert_eq!((id_ok, dec_ok), (47, 47));
}

/// HF `tokenizers`(정답)로 만든 퍼지 케이스와 비교한다. `QWEN4_FUZZ_JSON`이 있을 때만 실행.
#[test]
fn qwen4_tokenizer_fuzz() {
    let (Ok(dir), Ok(fuzz)) = (std::env::var("QWEN4_MODEL_DIR"), std::env::var("QWEN4_FUZZ_JSON"))
    else {
        eprintln!("QWEN4_MODEL_DIR/QWEN4_FUZZ_JSON 미설정 — 퍼지 검증 건너뜀");
        return;
    };
    let tok = Tokenizer::from_file(std::path::Path::new(&dir).join("tokenizer.json")).unwrap();
    let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(fuzz).unwrap()).unwrap();
    let mut bad = 0;
    for case in &cases {
        let text = case["text"].as_str().unwrap();
        let want: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = tok.encode_with_special(text, true).unwrap();
        if got != want {
            bad += 1;
            if bad <= 5 {
                eprintln!("불일치 {text:?}\n got={got:?}\nwant={want:?}");
            }
        }
    }
    eprintln!("퍼지 일치 {}/{}", cases.len() - bad, cases.len());
    assert_eq!(bad, 0);
}
