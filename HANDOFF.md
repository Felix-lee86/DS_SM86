# HANDOFF.md — DS_SM86 현재 상태 스냅샷 (2026-12-23)

## 1. 현재 상태
- 브랜치 `feat/prefill-lossless-diet` (커밋 `27b7aa7`, 원격 푸시 완료): 무손실 프리필 Phase A-1 커널 3종 다이어트.
  - `fitq_i32_swiglu_down_quant_kernel`: Block-128 풀-코얼레싱(int4/uint2 로드, uint32 저장) + 레지스터 73→54.
  - `fitq_fht4096_quant_body`: SMEM `sh` 16B 정렬 + `uint4` 16B 벡터 저장.
  - `fitq_i32_postnorm_rmsnorm_quant_kernel`: values 재읽기·배리어 1회 제거, bf16 제곱합 즉시 누적.
- 로컬·Linux `cargo test --workspace --offline` PASS, 경고 0. Linux release `/tmp/ds-server.1m` 배치 완료.
- SASS 감사(`build/sm86-cubins/fitq_sm86.cubin`): 수정 커널 전원 stack 0 B / spill 0 B.
  - swiglu REG 54, postnorm REG 40, FHT4096 계열 REG 40~60.
- RTX 3090 GPU0 실측(`:18096`, 290 W 유지): 4K 2915.8 / 16K 3080.8 / 32K 3104.3 tok/s,
  sparkDash AVG T=0.0 325.4 / T=0.7 347.5 tok/s, `8/8 · 8/8 LOSSLESS PASS`.
- 32K nsys (`30,738 tok`, 3,079.2 tok/s): GEMM 7,362 ms(71.9%), FA2 733+443 ms,
  SwiGLU 447 ms, PostNorm 340 ms, QGKV 134 ms, Gate+FHT 106 ms.

## 2. 확정된 결정
- 수정 파일은 `kernels/sm86/fitq_sm86.cu` 단일. 미사용 `fitq_epilogue_block128_i32` 제거.
- 검증 전 과정 GPU1·`:8096` 무접촉, 종료 후 ds-server 0개 / GPU0 1 MiB / GPU1 10,726 MiB 확인.

## 3. 실패한 시도
- Linux 비대화형 셸에 cargo PATH 없음 → `/projects/.rustup/rustup` + `/projects/.rustup/cargo` 환경변수로 해결.
- `/tmp/prof_32k_nsys.py`의 `cuda_gpu_mem_time_sum` stats 호출만 실패(기존 스크립트 제약, 커널 요약은 정상).

## 4. 다음 할 일
- 팀장 보고 완료. 리뷰 후 `feat/prefill-lossless-diet` → `main` 병합/배포 판단.
- 루트 untracked `16이면`은 커밋 금지 상태 유지.
