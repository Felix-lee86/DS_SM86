# HANDOFF (2026-12-24 · Qwen4 Phase 1A-1 토크나이저·채팅 완료, 브랜치 `feat/qwen4-p1a-tokenizer-chat`)

## 현재 상태
- base `origin/feat/qwen4-phase0`(b4816e6) 위에 `ds-core`만 변경. Muse(`glimmer_tools.rs`·`chat_template.rs`·ds-cuda·kernels·muse_glimmer) diff **0줄**.
- `tokenizer.rs`: `PreTokenizerKind::{Default,Qwen4}`(tokenizer.json Split 패턴 감지 시 Qwen4), `encode_with_special(text, parse_special)`(`encode`=true 위임), `from_file`이 config.json `text_config.vocab_size`까지 `<|reserved_token_N|>` 특수 토큰 등록, Qwen4도 `ignore_merges`(완전 일치 vocab 우선).
- `qwen4_chat.rs`: `render_qwen4_chat`, `Qwen4StreamParser`(Reasoning/Content/Tool, 토큰 ID 248058/9·248068/9), `parse_qwen4_tool_calls`.
- 서버 CPU 전용(`CUDA_VISIBLE_DEVICES=""`) 실측: 골든 **47/47(ID)·47/47(디코드)**, HF `tokenizers` 퍼지 **3000/3000**, jinja2 대조 **13/13 문자 일치**, `cargo test --workspace --offline` 전부 PASS·경고 0, `cargo build --release -p ds-server` 경고 0.

## 확정된 결정
- 사전 토큰화는 외부 크레이트 추가 없이 **기존 의존성 `regex`**(Unicode `\p{L}\p{M}\p{N}` 정확) + 전방탐색 `\s+(?!\S)|\s+`만 수동 처리(Python `regex` 정답 600+ 케이스 일치). std `is_alphabetic`은 `\p{L}`과 달라 상태머신 대신 채택.
- 공식 템플릿에 `medium` 없음 → `Medium`→`high` 매핑. `tool` 역할은 `<tool_response>` 래핑 없이 `<|im_start|>tool\n본문\n<|im_end|>\n`(템플릿 원문).
- `tojson`은 파이썬 `json.dumps(ensure_ascii=False)` 구분자(`, `·`: `)로 직렬화.

## 실패한 시도 / 한계
- serde_json 기본(BTreeMap)은 객체 키 알파벳순 → 파이썬 dict 삽입 순서와 도구 스키마 키 순서가 다를 수 있음(의미 동일). `preserve_order` 피처는 Muse 영향 우려로 미적용.
- 이미지/오디오 content part 렌더링(`<|vision_start|>…`)은 미구현(Phase 1A-1 범위 밖).

## 다음 할 일
- 팀장 검토 후 병합 결정(`main`·`feat/qwen4-phase0` 미병합). 서버 연동(Phase 1A-2)에서 `Tokenizer::from_file`(config.json 동반)·`render_qwen4_chat`·`Qwen4StreamParser`를 모델 종류 분기에 연결.
- 검증 재현: `QWEN4_MODEL_DIR=<모델 디렉터리> QWEN4_FUZZ_JSON=<scripts/qwen4/gen_hf_fuzz.py 출력> cargo test -p ds-core --test qwen4_tokenizer_golden`.
