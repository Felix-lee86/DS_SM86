# HANDOFF — DS_SM86 (Basalt v2 분리 토크나이저 섹션 지원)

## 현재 상태
- Phase 3-2 내장 토크나이저 로더 확장 완료: Muse `.basalt` v2 팩의 `tokenizer/tokenizer.json`이 완전한 HF JSON(`model.vocab` 포함)이면 기존대로 로드.
- HF JSON이 아니면 `tokenizer/vocab.json` + `tokenizer/merges.txt`(+ 설정 `tokenizer.json`) 섹션으로 `Tokenizer::from_vocab_and_merges`가 조립.
- 설정 JSON의 `model:"gpt2"`/`pre:"museglimmer"`/ByteLevel로 byte-level 판별, `special_ids`는 리터럴 매칭·skip_special_tokens 대상 등록.
- 단위 테스트 2건 추가. `cargo test --workspace --offline` 전 크레이트 PASS (226/226: ds-core 85, ds-cuda 105, ds-models 20, ds-pack 2, ds-server 14).

## 확정된 결정
- 실제 팩 스키마 확인: `tokenizer/vocab.json` 202048개(연속 ID), `merges.txt` 439802줄(각 줄 `a b`), 설정 JSON 703B(`special_ids`: bos 200000/eos 200001/pad 200018).
- 별도 `token_type.json`은 전달하지 않고 `config_json_opt`의 `special_ids`만 사용(KISS, 기존 시그니처 유지).
- `config_json_opt`가 없으면 GPT-2 byte-level 기본값으로 조립.
- 섹션 이름은 `tokenizer/vocab.json`/`tokenizer/merges.txt` 우선, 루트 `vocab.json`/`merges.txt` 폴백.

## 실패한 시도
- 테스트 헬퍼에서 클로저로 `buf` 가변 차용 후 본문 복사 시 E0499 발생 → 헤더 기록을 루프 내 인라인으로 변경해 해결.
- `cargo test --workspace --offline` 첫 빌드가 10초를 초과 → 백그라운드 실행 후 5~8초 간격 폴링으로 확인.

## 다음 할 일
- Linux 서버에서 `Muse-Glimmer-1.5-30B-NVFP4.basalt`(`/projects/models/muse-glimmer-1.5-basalt/`)로 실제 분리 섹션 토크나이저 로드 및 `--model-path` E2E 검증.
- 관련 파일: `crates/ds-core/src/tokenizer.rs`, `crates/ds-server/src/main.rs`
