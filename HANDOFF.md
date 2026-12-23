# HANDOFF (2026-12-23 · exp/m32-ddtree-fitq — M=32 FITQ 단일 타일 + rows>16 lossless 수정)

## 현재 상태
- 브랜치 `exp/m32-ddtree-fitq`(푸시 완료, **main 병합 금지**). 코드 커밋 `2f6baa1`, `d06fff0`.
- rows>16 `LOSSLESS 3/8 FAIL` 근본 원인 해결 → M=17/24/32 모두 **8/8 direct·cross LOSSLESS**.
- M=32 단일 타일(MT=2, gy=1) FITQ 커널 8종 구현·검증(SASS stack 0/spill 0, test_fitq_sm86 [3e] 36/36 비트 동일).
- 기존 MT=1 커널 SASS 50함수 중 49개 비트 동일(1개=부분합 상수 오프셋 변경).

## 확정된 결정
- 원인은 splitws 워크스페이스가 아니라 **어텐션 경로**: `ATTN_SPLITKV_MAX_ROWS=16` 때문에 rows>16 트리 검증은 MMA 어텐션을 못 타고
  스칼라 `tree_attention`으로 폴백 → M=1/M=16(MMA)과 수치 경로가 달라 근접 동률 토큰에서 AR과 갈림. `DS_ATTN_MMA=0`이면 M=16도 동일하게 5/8.
- 수정: `ATTN_SPLITKV_MAX_ROWS` 16→32(attn_sm86.cu·attn_ref.rs, 스크래치 4.26→8.52 MB), `fitq_sm86.cu`의 `FITQ_PART_*` 하드코드(16행)도 32행으로 동기화(놓치면 출력 깨짐).
- 프리필 16행 청킹(engine.rs)은 리터럴 16으로 고정해 동작 유지.

## 실측(RTX 3090 GPU0, 8종 best-of-3, T0 / T0.7 AVG)
- M=16: 325.5 / 352.6 tok/s, 25.4 ms/rnd, 8.25 tok/rnd. M=24: 302.7 / 340.1, 29.4 ms, 8.87. M=32: 304.1 / 325.0, 30.5 ms, 9.26.
- 결론: tok/rnd는 +7.5%(M24)/+12%(M32) 늘지만 라운드 시간이 +16%/+20% 늘어 **순속도는 M=16이 최고**. M=32 기본 채택 불가. 프리필 4K/32K 무회귀(2.89K/3.09K).

## 실패한 시도 / 함정
- 워크스페이스 크기 의심은 오진(MAX_STEP_ROWS=32 기준 할당). 재시도 불필요.

## 다음 할 일
- M=32 라운드 +5ms의 원인 프로파일(nsys): 트리 어텐션(행당 CTA 2배), 행 의존 elementwise/FHT, 드래프터 블록 비용. 파일: `crates/ds-cuda/src/muse_gpu_exec.rs`, `kernels/sm86/attn_sm86.cu`.
- 서버 `/projects/DS_SM86`은 `main`으로 복원됨.
