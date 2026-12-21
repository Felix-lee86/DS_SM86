# DS_SM86 HANDOFF (2026-12-21 · feat/unified-dashboard-chat-sidebar)

## 1. 현재 상태
- `ui/index.html`을 탭이 없는 단일 페이지 통합 콘솔로 바꿈. 오프라인 단일 HTML이며 외부 CDN과 `http` 문자열은 0건.
  - 좌측 메인(`flex:1`, 스크롤): 실시간 엔진 대시보드(KPI 4종과 스파크라인, 24GiB VRAM 바, 요청 히스토리 SVG와 로그 표, SM86 파이프라인 5단계, 엔진 카운터).
  - 우측 `aside.chatbar`(기본 460px, 넓히기 720px, 340px~70vw 드래그 리사이즈, 상단 바 "채팅 접기" 토글):
    - 상단: Reasoning Off/Low/Medium/High, 접이식 드로어(모델 상태, 샘플링, System Prompt), + 새 대화.
    - 중앙: 멀티턴 메시지. 컴포저: Enter 전송, Shift+Enter 줄바꿈, Stop(AbortController).
  - 대시보드 렌더 조건이었던 `view-dash hidden`을 없애서, 채팅 스트리밍 중에도 SSE 렌더(1초)와 pushHistory가 대시보드에 바로 반영됨.
  - `<=1024px`에서는 대시보드 아래로 채팅(80vh)이 쌓이고, 접기 버튼으로 헤더만 남길 수 있음.
- 검증: 추출 JS `node --check` 통과. `cargo test --workspace --offline` 373 passed / 0 failed, Rust 경고 0(nvcc mock 빌드 안내 1건만 남음).

## 2. 확정된 결정
- 서버 코드와 API 계약은 그대로 두고 기존 DOM id를 모두 유지함(`side`는 이제 드로어 details의 id).
- `http(s)://` 문자열과 SVG xmlns를 넣지 않음(테스트 조건).

## 3. 실패한 시도
- 없음.

## 4. 다음 할 일
- 실서버(RTX 3090)에서 브라우저로 육안 확인하고, PR을 만들어 main에 머지할지 검토.
