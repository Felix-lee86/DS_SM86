# DS_SM86 HANDOFF (FITQ SM86 커널 — `feat/fitq-sm86-kernels`)

## 1. 현재 상태
- 브랜치 `feat/fitq-sm86-kernels` (base `feat/fitq-only` `a2731ec`).
- 신규 `kernels/sm86/fitq_sm86.cu`:
  - `fitq_fht_quant_i8_kernel`, `fitq_rmsnorm_fht_quant_i8_kernel`,
    `fitq_swiglu_fht_quant_i8_kernel` (rot_in=512/4096, 행별 동적 INT8 + amax).
  - `fitq_packed_t4_mma_kernel`, `fitq_packed_t2_mma_kernel`,
    `fitq_plain8_mma_kernel` (`mma.sync.m16n8k32.s8`, M=1/16/32,
    rot_out=128 역-FHT / rot_out=1 패스스루, BN=128).
  - `fitq_i8_row_sum_kernel` (에필로그 Σa 헬퍼).
- 신규 `scripts/cuda_tests/test_fitq_sm86.cu`: FORMAT.md 19/19 벡터,
  FHT/RMSNorm/SwiGLU 양자화, GEMM 18/18 케이스 PASS.
- 검증: `fitq_sm86.cubin` spill bytes 0 (7개 함수 모두), compute-sanitizer
  memcheck 0 errors.
- RTX 3090(GPU0) M=16 실효 대역폭:
  - t4 q_proj [4096,6656] 49.9 GB/s, gate/up [19968,6656] 227.1 GB/s,
    down [6656,19968] 83.3 GB/s.
  - t2 드래프터 fc [6656,33280] 57.2 GB/s, gate/up [19968,6656] 164.9 GB/s,
    down [6656,19968] 57.1 GB/s, q_proj [4096,6656] 34.3 GB/s.

## 2. 확정된 결정
- t4는 q∈[0,57]이라 signed int8 그대로 사용(c256=7296); t2/plain8은 `^0x80`
  변환 후 c256'=-421/0.
- GEMM CTA는 M16×N128, 256스레드(8워프×2 n8타일). rot_out 역-FHT를
  CTA 내부 공유메모리에서 처리하도록 N타일 128 고정.
- 디코딩 스텝은 워프/스레드가 타일 워드를 공유해 L1 브로드캐스트로 읽음.

## 3. 실패한 시도 (재시도 금지)
- t4/t2 윈도우를 `t>>2`에서 시작하도록 계산 → L=32/kS=8은 `(t-3)&63`이 맞음(19벡터로 확인).
- GEMM 에필로그에서 s_row를 M행 기준으로 곱함 → s_row는 N열 기준으로 공유메모리 `srow[128]`에 적재해야 함.
- block reduce에서 warp 수 초과 lane의 미초기화 red[] 읽음 → nwarps 마스크 필요.

## 4. 다음 할 일
- Step 2에서 `crates/ds-core` FITQ 로더/엔진에 위 커널 배선(별도 브랜치/워커).
- 성능 개선 여지: N타일/스레드 512 또는 split-K로 4096/6656 크기 CTA 수 부족(32~52개) 완화.
- 참조 파일: `kernels/sm86/fitq_sm86.cu`, `scripts/cuda_tests/test_fitq_sm86.cu`,
  스펙 `/projects/models/fitq/spec/repo/FORMAT.md`.
