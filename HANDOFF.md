# DS_SM86 HANDOFF (2026-12-21 · feat/basalt-grade-webui-dashboard)

## 1. 현재 상태
- `ui/index.html`을 Basalt 콘솔(`/projects/runtime/basalt-sm86/muse/serve/web`) 디자인 언어로 전면 리디자인함. 오프라인 단일 HTML이며 외부 CDN은 0건.
  - 팔레트는 basalt-950~700과 ember/olivine/garnet/glass를 따르고, 수치는 모노스페이스 tabular-nums로 정렬. 글래스 상단 바, 반응형(1080/820/560px).
  - 채팅: 사이드바(모델·포맷·백엔드·가중치 상태, Reasoning Effort Off/Low/Medium/High 세그먼트, Temperature·Top-P·Top-K·Max Tokens 슬라이더와 숫자 입력, System Prompt, + 새 대화).
  - 채팅 메시지: 멀티턴 `chatHistory`(`reasoning_content` 포함), `delta.reasoning_content`와 `delta.content`를 분리 스트리밍하고 추론 아코디언으로 표시, 이스케이프 후 마크다운 렌더링(XSS 안전), 코드 복사, TTFT·tok/s·tokens·cached 배지, Enter 전송 / Shift+Enter 줄바꿈(isComposing 처리), AbortController 기반 Stop.
  - 대시보드: `/admin/events` SSE(1초)와 `/health`·`/metrics` 폴링(10초). KPI 4종(Decode·Prefill에 SSE 스파크라인, VRAM, 요청·캐시 히트율), 24 GiB VRAM 스택 바와 내역, 요청별 히스토리 SVG 차트·로그 표, SM86 파이프라인 5단계 카드, 엔진 카운터.
- 검증: 추출한 JS로 `node --check` 통과. `cargo test --workspace --offline` 373 passed / 0 failed, Rust 경고 0(남은 경고는 nvcc mock 빌드 안내 1건). `index_serves_offline_korean_ui` 통과.

## 2. 확정된 결정
- 서버 코드는 수정하지 않았고 기존 API 필드만 사용함(telemetry JSON, 스트림 마지막 청크의 `ds_sm86` 통계).
- HTML에 `http(s)://` 문자열을 넣지 않음(테스트 조건). 인라인 SVG에 xmlns를 쓰지 않음.
- 히스토리 차트는 시리즈별로 정규화함(단위가 서로 다르기 때문). 정확한 값은 차트 라벨과 로그 표에서 확인.

## 3. 실패한 시도
- 없음.

## 4. 다음 할 일
- 실서버(RTX 3090)에서 브라우저로 육안 확인하고, PR을 만들어 main에 머지할지 검토.
