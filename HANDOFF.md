# HANDOFF — Muse v2 stop_token_ids 수정

## 현재 상태
- `fix/muse-stop-token-eos` 브랜치에서 `ChatTemplate::Muse::stop_token_ids()`가 `<|end_of_text|>` 및 설정 `eos_id()`(special_ids의 `*eos_token_id`)를 수집하도록 수정 완료.
- 후보: `</s>`, `<|end_of_text|>`, `Tokenizer::eos_id()` (중복 제거), 없으면 `<|endoftext|>` 폴백. 최소 1개 이상이면 Ok, 0개일 때만 에러.
- 단위 테스트 `muse_v2_stop_ids_from_end_of_text_and_eos_id` 추가.
- `cargo test --workspace --offline` 전 크레이트 PASS (227/227: ds-core 86, ds-cuda 105, ds-models 20, ds-pack 2, ds-server 14).

## 확정된 결정
- `Tokenizer`에 `eos_id: Option<u32>` 필드와 `eos_id()` 접근자를 추가해 `special_ids`의 `eos_token_id`를 보존한다.
- 기존 `muse_template_format_and_stop_ids` 테스트가 `<|endoftext|>`를 가진 테스트 토크나이저에서도 `</s>`만 기대하므로 `<|endoftext|>`는 다른 후보가 없을 때만 폴백으로 사용한다.

## 실패한 시도
- 없음.

## 다음 할 일
- Linux 서버에서 실제 `Muse-Glimmer-1.5-30B-NVFP4.basalt`로 stop 토큰 200001 적용 E2E 검증.
- 관련 파일: `crates/ds-core/src/tokenizer.rs`
