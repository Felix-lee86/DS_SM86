# HANDOFF (2026-12-24 · 통합 게이트 통과)

## 현재 상태
- OpenAI 호환·Near-VRAM 희소 디코드·선별 비전 수정과 Dense 프리필 독립 동작을 통합했다.
- 로컬 오프라인 테스트 358 통과·1 제외·경고 0. 서버 cubin 132함수 spill 0 B, 릴리스 빌드 경고 0.
- 게이트 1 응답 내용 8/8 동일(토큰 ID 미비교); 게이트 3 비전 858토큰 HTTP 200; 게이트 4 스크립트 6개 검사 묶음 전부 통과.
- 게이트 2 동일 57,176토큰: A 31.966ms, D 29.713ms, 세 값 정확 일치 및 희소 그래프 캡처·재생 확인. D API smoke HTTP 200.

## 확정된 결정
- `DS_FA2_SPARSE_TOPK=0`과 `DS_NEAR_SPARSE=1`을 독립 사용한다. Far 경로는 수정하지 않았다.
- `multirow` 제외, GPU0 290W와 `/tmp/gpu3090.lock` 준수, GPU1 무접촉, 시험 포트 18096만 사용.

## 실패한 시도 및 한계
- 이전 프리필 Top-K 64의 동일 문서 시험 B·C는 세 항목을 찾지 못했다. 이번 게이트 통과는 Dense 프리필 기준이며 Top-K 64의 장문 정확도 해결을 뜻하지 않는다.
- 이전 D는 프리필 Top-K 조건에 막혀 희소 디코드가 비활성화됐다. 결합 제거 후 그래프 캡처·재생을 확인했다.

## 다음 할 일
- 승인된 절차에 따라 main fast-forward·푸시 및 서버 `/projects/DS_SM86` 동기화·리빌드, 임시 환경 정리.
- 후속 장문 희소 프리필 정확도 분석 시 `crates/ds-cuda/src/muse_gpu_exec.rs`, `crates/ds-models/src/engine.rs`를 참조한다.
