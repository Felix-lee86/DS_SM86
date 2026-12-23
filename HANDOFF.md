# HANDOFF.md — DS_SM86 현재 상태 스냅샷 (2026-12-23)

## 1. 현재 상태
- 저장소: `DS_SM86` (`main`). 서버/GPU는 미접촉 (`:8096` 상시 기동 없음, GPU0 RTX 3090 비움, GPU1 무접촉, 전력캡 290 W 유지).
- 최종 실측 리포트 완료: `docs/BENCHMARK_REPORT_2026-12-23.md` (수치 원본), `docs/BENCHMARK_REPORT_2026-12-23.html` (시각 장표).
- HTML 시각 품질 완성: Edge headless(Playwright, 임시 user-data-dir, file://) 실렌더링으로 SVG 7개 전수 확인, 텍스트 겹침/잘림 0.
- `PNG로 저장` 버튼: file:// Edge에서 오류 없이 다운로드 성공, PNG 2112x4812 (약 957 KB), 전체 장표 선명·잘림 없음. 버튼은 캡처 시 숨김 유지.

## 2. 확정된 결정
- 화면 표기 엔진명은 전부 **돌쇠엔진** (환경변수·GitHub URL 제외).
- PNG 저장은 `foreignObject` 방식 유지: 외부 CDN 불필요, file://에서 tainted canvas 없이 동작 확인.
- 차트 수치는 `.md` 실측값 그대로, 변경 금지. 겹침 해소는 라벨 위치·문구 단축으로만 처리.

## 3. 실패한 시도
- 없음 (STEP 3/4 SVG 문구 오버플로는 문구 단축으로 해결, 재시도 불필요).

## 4. 다음 할 일
- 필요 시 Chrome에서도 PNG 저장 재확인 (Edge와 동일 엔진이라 가능성 낮음).
- 루트의 untracked 파일 `16이면`은 커밋 대상 아님. 사용자 확인 후 삭제.
- 서버 재기동·GPU 작업은 사용자 지시가 있을 때만.
