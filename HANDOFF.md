# HANDOFF.md — DS_SM86 현재 상태 스냅샷 (2026-12-23)

## 1. 현재 상태
- 브랜치 `feat/prefill-lossless-diet` HEAD `992899c` (원격 푸시 완료): 무손실 프리필 Phase A-2.
  - `6616e63`: Phase A-1에서 +11ms 퇴행한 `fitq_i32_swiglu_down_quant_kernel`·`fitq_epilogue_block128_i32`를 `main` 원본으로 원복(유지분: FHT4096 uint4, PostNorm ss 융합).
  - `6616e63`: `DS_FITQ_ASYNC_DECODE`(기본 1, "0" A/B 대조) 보조 스트림 `decode_stream` + Ping-Pong 슬롯 B(126.75 MiB, 실패 시 None 동기 폴백) + 이벤트 2쌍.
  - `2eca43d`: 이전 배치/동기 폴백 구간 메인 스트림 슬롯 사용 후 재사용하도록 배치 진입 시 `ev_buf_free` 기록(초기 3-Needle 오염 원인 수정).
  - `992899c`: 마지막 층 generic cuBLAS 경로도 async 소비하도록 전 층 52×8=4160 디코드 전량 보조 스트림화.
- 로컬·Linux `cargo test --workspace --offline` 291 PASS / 경고 0. Linux release `/tmp/ds-server.1m` 배치.
- RTX 3090 GPU0 실측 A/B (Best-of-3, `:18096`, GPU1·`:8096` 무접촉):
  - `ASYNC=0`: 4K 2885.6 / 16K 3076.8 / 32K 3087.3 tok/s, 32K 3-Needle OK(3069.5).
  - `ASYNC=1`: 4K 2881.5 / 16K 3055.4 / 32K 3078.3 tok/s, 32K 3-Needle OK(3076.6).
  - 차이 -0.3~-0.7%(메모리 대역 경합으로 오버랩 이득 상쇄), 무손실·정확도 동일.
- 무손실 게이트(ASYNC=1): SparkDash AVG T=0.0 331.8 tok/s(26.03ms) / T=0.7 363.5(26.35ms), U+FFFD=0, `8/8 direct · 8/8 cross LOSSLESS`.
- 32K nsys(ASYNC=1): wall 9.97s(3096.7 tok/s). GEMM 7374ms, FA2 733.7, decode 490.6(4160 inst 전량 stream14, 25.8%=126.6ms 오버랩), FA2 gather 443.1, SwiGLU 440.7, PostNorm 358.7, QGKV prep 134.1, GateFHT 106.3.
- 512K 컨텍스트 기동: ready=true, GPU0 22,604 MiB(≤24,576), GPU1 10,726 MiB. 종료 후 ds-server 0 / GPU0 1 MiB.

## 2. 확정된 결정
- async 활성 조건: `!graph && rows>=48 && fitq_enabled && toggle && slot B Some && QGKV fused && O postnorm && swiglu fused`(마지막 층은 generic 경로 async 소비).
- 슬롯 B 할당 실패 시 조용히 동기 경로 폴백. 디코드/CUDA Graph 경로 무접촉.
- A/B 측정은 동일 프롬프트 반복 캐시를 피하려 패스별 nonce를 덧붙임.

## 3. 실패한 시도 (재시도 금지)
- 배치 진입 시 `async_buf_used`를 리셋/이벤트 미기록하면 직전 배치 마지막 층(동기 슬롯 사용)과 다음 배치 디코드가 경합해 3-Needle 오염 발생 → 배치 진입 시 두 슬롯 `ev_buf_free` 기록으로 해결.
- 마지막 층을 Down postnorm 융합 적격 조건으로만 활성화하면 sync 폴백 8커널/배치가 남음 → generic cuBLAS async 소비로 통합.

## 4. 다음 할 일
- 팀장 보고 완료. 리뷰 후 Phase A-2(비동기 오버랩) 유지 여부/병합 판단(실측 이득은 사실상 중립).
- 루트 untracked `16이면` 커밋 금지 상태 유지.
