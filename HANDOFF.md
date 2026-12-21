# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- 브랜치 `feat/webui-reasoning-and-polish`에서 내장 UI·Reasoning 조절 업그레이드 완료.
- `ds-server`: `/v1/chat/completions`에서 `reasoning_effort`(`none|low|medium|high`, 기본 `none`)와 `enable_thinking`(bool) 파싱.
  - 활성화 시 `<thought>...</thought>` 태그로 추론 후 최종 답변을 쓰도록 시스템 지침을 기존 system 메시지에 병합(없으면 맨 앞 삽입).
  - 기존 `ChatTemplate::MuseGlimmer`의 `to=user<|message|>` 프리필 계약은 변경하지 않음.
  - 잘못된 타입/값은 HTTP 400으로 거부.
- `ui/index.html`: 오프라인 단일 HTML(외부 CDN/URL 0)로 대폭 업그레이드.
  - 모던 다크 테마: 상단 실시간 상태 바(모델·포맷·VRAM·TTFT·tok/s·cached_toks) + 설정 사이드바 + 메인 채팅.
  - 설정: Reasoning Off/Low/Medium/High, Temperature(0.6), Top-P(0.95), Top-K(40), Max Tokens(2048), System Prompt, 새 대화.
  - 채팅: 멀티턴 이력 전송, 중단(AbortController), `<thought>`/`<think>` 접기/펼치기 아코디언, XSS 안전 인라인 마크다운(코드 블록·복사 버튼·인라인 코드·굵게·목록·줄바꿈), Enter 전송/Shift+Enter 줄바꿈.
- `cargo test --workspace --offline`: 전 크레이트 PASS(363 passed, 0 failed). Rust 컴파일 경고 0(nvcc 미설치 mock 안내만 존재).

## 2. 확정된 결정
- Reasoning 주입은 엔진/템플릿 변경 없이 서버 계층에서 system 메시지 병합으로 처리해 KISS 및 `to=user<|message|>` 계약 유지.
- `enable_thinking: true`만 단독 지정 시 `medium` 수준으로 활성화(명시 `reasoning_effort`가 있으면 그 값 우선).
- UI는 외부 의존성 없이 자체 경량 마크다운/사고 블록 파서 사용, `renderAssistant`가 카드 DOM을 재사용해 스트리밍 중 아코디언 열림 상태 보존.

## 3. 실패한 시도
- 테스트 엔진 컨텍스트 128로 Reasoning 활성 요청 검증 시 프롬프트 토큰 초과(500) → 테스트 전용 `max_context=2048` 상태 헬퍼를 추가해 해결.

## 4. 다음 할 일
- PR 생성·리뷰 후 main 머지 검토.
- 선택: 실제 Muse 모델에서 `reasoning_effort=high` 생성 시 `<thought>` 출력 품질/E2E 확인.
