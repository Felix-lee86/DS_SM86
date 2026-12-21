# DS_SM86 HANDOFF (2026-12-21 · feat/native-muse-reasoning-template)

## 1. 현재 상태
- 브랜치 `feat/native-muse-reasoning-template`에서 Muse Glimmer 1.5 네이티브 `chat_template.jinja` Reasoning 채널을 정식 연결.
- Linux `.basalt` 내장 `tokenizer/chat_template.jinja`(17,034 B, sha256 `ea996e9c…f5be3`)가 `/projects/runtime/basalt-sm86/muse/serve/tests/fixtures/museglimmer_chat_template.jinja`와 바이트 동일함을 확인.
- 공식 계약 반영: `reasoning_effort` low=8 / medium=32 / high=256 / 기본 xhigh=512, 응답은 ` to=self<|message|>…<|eom|><|start|>assistant to=user<|message|>…<|eot|>`.
- `ds-core`: `chat_template.rs`에 `ReasoningEffort`·`MuseGlimmerOutputParser` 추가. 템플릿에 assistant `reasoning_content`(`to=self`) 보존 및 `Reasoning strength` 렌더링 추가, stop 토큰에서 `<|eom|>` 제거.
- `ds-models`: 엔진에 요청별 Reasoning 수준 적용. Off(`None`)는 ` to=user<|message|>` 프리필로 사고 없이 바로 답변, On은 `to=self`→`to=user`를 생성. MuseGlimmer 구조 토큰을 디코더에 보존.
- `ds-server`: 가짜 `<thought>` 시스템 주입 제거. OpenAI/Anthropic 스트리밍에서 채널을 분리해 `delta.reasoning_content`와 `delta.content`로 방출, 비스트리밍 응답은 `message.reasoning_content`와 최종 `content`로 분리. 히스토리 `reasoning_content` 파싱 지원.
- `ui/index.html`: `reasoning_content`/`content` 별도 누적, 사고 아코디언과 최종 답변을 분리 렌더링. 멀티턴 이력에 `reasoning_content` 전송.
- `cargo test --workspace --offline`: 373 passed, 0 failed(99+171+67+2+34), Rust 경고 0. UI 스크립트 `node --check` PASS.

## 2. 확정된 결정
- 실제 Muse 공식 템플릿은 ChatML ` thinking`이 아니라 `to=self` 수신자 메시지 + `<|eom|>`/`<|eot|>` 프로토콜이다.
- `/projects/runtime/basalt-sm86/muse/serve/chat_template.jinja`는 다른 계열(ChatML `thinking`) 파일이므로 Muse 기준으로 사용하지 않았다.
- Off는 공식 템플릿에 별도 스위치가 없으므로 공식 런타임처럼 `low`(강도 8)로 렌더링하고 ` to=user<|message|>` 프리필로 사고 채널을 건너뛴다.
- `crates/ds-core/src/chat_template.rs`를 신설해 Reasoning 정책·출력 파서를 격리하고 기존 `tokenizer.rs`의 `ChatTemplate`/`ChatMessage`는 유지했다.

## 3. 실패한 시도
- 없음. 초기 `serve/chat_template.jinja` 경로만 보고 판단하면 ChatML `thinking` 계약으로 오인할 수 있었으나, `.basalt` 임베디드 템플릿과 fixture 해시 대조로 실제 Muse 계약을 확정했다.

## 4. 다음 할 일
- `git push -u origin feat/native-muse-reasoning-template` 완료 후 PR 생성·리뷰·main 머지 검토.
- 선택: RTX 3090 실모델에서 Off/Low/Medium/High 스트리밍 E2E로 `reasoning_content`/`content` 분리 및 아코디언 표시 확인.
