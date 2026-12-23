# 인수인계 — OpenAI 호환성 작업 진행 중

## 현재 상태
- 브랜치 `feat/openai-compat-tools`, 별도 worktree에서 작업 중이며 main 미병합.
- 서버 기본 최대 생성 토큰 4096 및 환경변수, -1/0 처리, CORS/OPTIONS, OpenAI SSE event 제거, reasoning minimal/xhigh와 기본 high 반영.
- 오프라인 전체 테스트 340개 통과, 1개 무시. 마지막 SSE 단언 추가 후 ds-server 38개 통과.
- `crates/ds-core/src/glimmer_tools.rs`는 이전 워커 작성분으로 아직 모듈에 연결되지 않음.

## 확정된 결정
- 공식 모델 템플릿은 서버 `/projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t4/chat_template.jinja`를 기준으로 사용.
- 외부 의존성 추가 금지, GPU0은 `/tmp/gpu3090.lock`, GPU1과 8096 금지.

## 실패한 시도
- xhigh 추가 직후 기존 단위 테스트가 xhigh 거부를 기대하여 실패. 기대값 수정 후 통과.
- 인계 파일의 도구 정의 렌더러는 공식 deferred 기능을 구현하지 않았으므로 완전 호환으로 간주 금지.

## 다음 할 일
- `crates/ds-core/src/glimmer_tools.rs`, `tokenizer.rs`, `chat_template.rs`에 공식 도구 정의·메시지 렌더링과 스트리밍 파서 통합.
- `crates/ds-models/src/engine.rs`, `crates/ds-server/src/main.rs`에서 도구 전달, 종료 사유, stop 및 사용량 처리 구현.
- 지정된 전체 단위 테스트, 서버 별도 worktree 및 GPU0 잠금 E2E 5종 검증 후 정리. 현재 GPU 실기 미실행.
- 지정 설계 파일 DESIGN_v2.0.MD는 해당 worktree에서 찾지 못함(`docs/DESIGN_SPEC.md` 존재).
