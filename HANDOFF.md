# HANDOFF — DS_SM86 (Phase 6 + FA2 `cuLaunchKernel` 코드 1 수정 완료)

## 현재 상태
- Phase 5-8 DFlash2 프리필 링·`fc` 버그·수락률 돌파 머지 완료 (`c54605b` 기준 단독 실측 Decode 87.06 tok/s).
- Phase 6-1 M=16/32 `mma.sync` + Phase 6-2 SRAM FlashAttention-2 + Phase 6-3 2-Stream W8A8 통합 완료.
- `fix/phase6-fa2-launch-code1` (`869b78d`+HANDOFF): FA2 커널은 정적 `__shared__` 39,168B만 사용하므로
  `cuLaunchKernel` 동적 `sharedMemBytes=0`으로 수정(기존 39,168 중복 전달로 static+dynamic 78,336B > 48KB →
  `CUDA_ERROR_INVALID_VALUE=1`). 로컬 `cargo test --workspace --offline` 전 크레이트 PASS.
- RTX 3090 서버 실측(FA2 기본 활성, `DS_FLASH_ATTN2` 미설정): 2.7K(2,677 tok) HTTP 200 2,098 tok/s,
  8K(8,012 tok) HTTP 200 2,151 tok/s, `attn-fa2-fallback` 0건, 전체 `fallback` 0건.

## 확정된 결정
- FA2 커널의 39,168B는 cubin 정적 smem에 이미 포함되므로 `FLASH_ATTN2_SHARED_BYTES`는 정적 회계용으로만
  유지하고, 런치 값은 `FLASH_ATTN2_DYNAMIC_SHARED_BYTES = 0`을 사용한다. `cuFuncSetAttribute` 불필요.
- 회귀 방지 테스트 2건 추가: 정적 smem 합산 일치/48KB 이하 검증, 커널의 `extern __shared__` 부재 검증.

## 실패한 시도
- 없음 (첫 진단·수정에서 해결).

## 다음 할 일
- `fix/phase6-fa2-launch-code1` PR 생성·머지 후 통합 `main` Linux RTX 3090 최종 실측.
