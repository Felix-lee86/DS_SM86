# DS_SM86 HANDOFF (target 52L GEMM 융합·M=1 라우팅 — `perf/target-52l-gemm-fuse`)

## 1. 현재 상태
- 브랜치 `perf/target-52l-gemm-fuse` (`f6f50b9`, `origin` 푸시 완료) — base `3d0b8dc`.
  - QGKV(`nvfp4_mma_m16_n64_qgkv_bf16_kernel`, 68×1, split_k=1) 4→1회/층 융합.
  - Gate+Up(`nvfp4_mma_m16_n64_dual_bf16_kernel`, 312×1, same_matrix=0, 개별 s_global 유지) 2→1회/층.
  - O dual N128(52×3), Down N64(104×3) 기하 최적화; split-K zero 2개/층(총104회/36스텝).
  - M=1: QGKV/O/GateUp을 Phase 8-1 N64 커널로 라우팅(Down만 gemv 유지).
  - DFlash OFF: 탭 캡처·KV 커밋·그래프 탭 경로 전부 바이패스.
- 검증: `cargo test --workspace --offline` 392 PASS 경고 0, `build_sm86_cubins.sh` 신규 커널 120/122 reg, spill 0 B.
- RTX3090 T=0 한국어 산문 256토큰:
  | 조건 | draft_ms | verify_ms | 1스텝(ms) | 수락률 | decode_tps | HTTP역산 스텝(ms) |
  |---|---:|---:|---:|---:|---:|---:|
  | base 3d0b8dc | 5.567 | 32.837 | 38.404 | 8.92% | 50.95 | 45.86 |
  | 신규 | 5.720 | 29.992 | 35.712 | 8.92% | 55.19 | 42.36 |
  - U+FFFD 0; JSON/Python T=0 256토큰 base와 `CODE_DIFF=IDENTICAL`.
- DFlash OFF M=1: `decode_tps=42.29`, `step_ms=23.64` (기존 37.93/26.52).
- nsys node(96토큰, 34 verify windows): 타깃 52L GEMM 208회/스텝(416→208), `zero_f32` 104회/스텝(312→104), 52L GEMM 21.50ms + zero 0.15ms = **21.66ms** (기준 24.58, -2.92ms). 드래프터 `m16_n32` 호출 0, `draft_ms` 5.72.
- `:8096`은 main 바이너리로 원복(`CUDA_VISIBLE_DEVICES=0 DS_SPEC_DECODE=1`, `/health 200 ready=true`).

## 2. 확정된 결정
- M<=16 투영은 동일 x 공유 이중타일(QGKV/GateUp/N128 O)과 split-K 기하(목표 156~312블록)로 융합.
- GateUp은 tensor_scale 2개를 각각 에필로그에 적용; QGKV는 단일 qgkv 스케일을 행 세그먼트별 출력 버퍼/ld로 기록.
- QGKV는 split_k=1로 zero 커널 4개/층을 제거; O/Down만 split-K zero 1개/층 유지.

## 3. 실패한 시도 (재시도 금지)
- x SMEM 제거·직접 `__ldg`(dx64): m16 Gate 630GB/s(기존 698)로 퇴행.
- Down/O를 dual N128 split 2/4: 각 577/512GB/s로 split3(156블록)보다 퇴행.
- QGKV에 split_k=2/3: 674→597GB/s 및 세그먼트 zero 4개 필요로 순손실.

## 4. 다음 할 일 (목표 19~20ms 미달, -2.9ms 추가 필요)
- Down(6.51ms/스텝)·GateUp(10.55ms) 대역폭 680→750GB/s: K=19968 스트라이드 대응(K512+3-stage 또는 N타일 확대) 필요.
- zero 104회/스텝 제거: split-K 대신 무원자 감소(pre-zero 불필요) 또는 선행 커널에 zero 융합.
- M=1 Down도 N64 K512/split 튜닝 후 gemv 비교.
