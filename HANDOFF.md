# HANDOFF — DS_SM86 (Phase 5-5 W8A8 프리필 병목 제거 + BF16 TC 어텐션)

## 현재 상태
- `fix/phase5-w8a8-prefill-bottleneck` 브랜치에 로컬 커밋/푸시 완료.
- 원인 확정: cuBLASLt ABI 상수 2개(COMPUTE_32I=72, MAX_WORKSPACE attr=1)와
  AlgoGetHeuristic 인자 순서 오류로 W8A8가 매 레이어 실패 → 레거시 NVFP4로 폴백.
- 적용:
  - cuBLASLt W8A8 ABI/FFI 교정, 4MiB N-타일 제거(투영 전체 1회 변환+GEMM 1회).
  - 프리필 배치 M=64 → 2048(단일 청크), scratch arena 2GiB.
  - BF16 Tensor Core 프리필 어텐션(QK/PV = cuBLASGemmStridedBatchedEx, 마스크드
    소프트맥스, SWA 키 구간 trim, ctx>4096 시 SIMT 폴백).
  - W8A8 dequant/SwiGLU 32x32 shared 타일 전치로 코얼레싱(80ms→16ms).
  - W8A8 실패 시 residual(`attn_norm_in`) D2D 스냅샷/복원 + 64행 서브배치 폴백,
    residual 행 오프셋 스테이징으로 이중 가산/행 어긋남 차단.

## 확정된 결과 (RTX 3090, 4중 격리)
- 중문 2677토큰 프리필: `1913.99 tok/s` (W8A8 ON) vs `396.53 tok/s` (OFF) → 4.83×
  (직전 341.81 대비 약 5.6×). 1319토큰: `1848.82 tok/s`.
- `"대한민국의 수도는 서울입니다."` 원문 일치 PASS (정상 경로/강제 폴백 모두).
- 로컬 `cargo test --workspace --offline` 전 테스트 PASS, GPU 피크 ~20,364 MiB.

## 확정된 결정
- W8A8는 투영 전체를 INT8 버퍼(≤132.9MB)로 변환 후 cuBLASLt 1회 호출.
- BF16 어텐션은 score 버퍼 128MiB 한도로 m_tile 동적 분할, ctx>4096/행>2048은
  기존 SIMT GQA 커널로 안전 폴백. workspace 2GiB로 3090 게이트 통과.
- W8A8 실패 로그는 `[w8a8-fallback]`, BF16 어텐션 실패 로그는
  `[attn-bf16-fallback]`.

## 실패한 시도 (재시도 금지)
- 4MiB L2 N-타일 방식: 레이어당 117타일(배치당 12,168런치)로 SM 기아·오버헤드 폭발
  → 프리필 174 tok/s(W8A8 ON)로 레거시보다 느려 폐기.
- W8A8 변환 단일패스(shared half rowbuf): 공유메모리 점유 증가로 1914→1885 tok/s
  소폭 역효과 → 리버트.
- residual 오프셋 없이 64행 서브배치 폴백: 잘못된 출력 → 스테이징 후 PASS.

## 다음 할 일
- 필요 시 PR 머지/배포. 리모트 서버 `/projects/DS_SM86`는 `main` 원복 예정.
