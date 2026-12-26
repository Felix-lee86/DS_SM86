# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-27 (로컬 LLM 개발팀 워커 — Muse FITQ2 검증창 M=16 split-K MMA)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine` 로컬 커밋만 함(push 안 함). 버전 3.0.0.
- **완료(타격 ①, C9):** `fitq2_mma_m16_splitk_partial_kernel`(`kernels/sm86/fitq2_sm86.cu`) — grid(N/128,S,1)·block 256, W 타일을 한 번 디코드해서 토큰 0..7·8..15 두 B 타일에 이어서 mma. 그래서 검증창의 W 읽기가 2회에서 1회로 줄었다. 합산·역회전은 `fitq2_gemv_splitk_finish_kernel`을 같이 쓴다. `launch_bounds(256,3)` 80 reg, STACK·spill·STL·LDL 모두 0.
  - Rust: `fitq2_exec.rs` `mma_m16_splitk`·`fitq2_m16_splitk_plan`(M=1과 같은 S), `muse_gpu_exec.rs` `fitq2_linear`에서 M=2..16이면 이 경로를 탄다. WS는 1에서 16 MiB로 늘림. A/B는 `DS_FITQ2_M16=0`.
- 실측(K6 + DFlash2-t2, 3090 290 W, T=0, 256 tok, 같은 바이너리에서 env로 A/B):
  - Spec round **81.4 → 52.4 ms**(재측정 56.3). 실행마다 흔들림이 있다.
  - Spec tok/s ko 24.8→37.4 · py 95.0→168.5 · json 143.2→233.5 · en 49.0→69.7.
  - AR 29.1~29.3 tok/s(round 34.3 ms, 변화 없음).
  - **AR==Spec 4/4 비트 동일**. 같은 S·같은 b 순서라 구조적으로 보장된다. 예전 MMA 출력과는 3/4가 다르다(누적 순서가 달라서).
  - 콜드 프리필 2K/16K/32K = 1,335/1,668/1,693 tok/s로 변화 없음(타격 ② 미착수). integrity PASS, 32K NIAH 3/3 PASS. 비전·nsys는 측정하지 않았다.
- 게이트: cubin 17개 spill 0, `cargo test --workspace` 508 pass / 0 fail, release 빌드 경고 0.

## 2. 확정된 결정
- 검증창이 M=1 split-K와 같은 S를 쓰면 행·토큰별 부분합이 비트 단위로 같다. 그래서 AR==Spec을 커널을 하나로 합치지 않고도 보장한다(A1).
- `launch_bounds(256,4)`로 두면 64 reg 상한 때문에 204 B spill이 난다. 그래서 (256,3)으로 정했다.
- 프리필 A8 공유는 이미 구현돼 있다(`muse_gpu_exec.rs` ~7690: K/V/AttnGate는 Q와 sign_in이 같으면 건너뛰고, Up은 Gate와 같으면 건너뜀). 이 판단은 코드만 읽고 내렸고 nsys로는 확인하지 않았다.

## 3. 실패한 시도 / 주의
- round 목표 32~40 ms는 못 미쳤다(52~56 ms). AR 스텝 34 ms를 빼고 남는 ~18 ms(드래프터·검증창·lm_head 16행 등)의 분해가 필요하다. 원인은 아직 단정할 수 없다.
- 이전 항목: `lmhead_svd512.bin`은 t4 공간이라 BF16 head에 붙일 수 없다. `DS_CUBIN_DIR`을 빠뜨리면 nvcc 전체가 다시 빌드된다.

## 4. 다음 할 일
- `nsys`로 Spec 1라운드 커널 분해: 새 m16 커널의 유효 GB/s, 드래프터(`linear_f32` 직접 호출, 9850행 — 아직 m16 경로 미연결), lm_head M=16.
- 드래프터 FITQ2 투영도 `fitq2_linear`(m16) 경로로 연결.
- 타격 ②: `fitq2_pf_dense_packed_kernel` — `fitq2_prefill_sm86.cu`의 `gemm<Grouped>` load_w/store_w(패킹을 레지스터로 디코드한 뒤 SMEM) 패턴을 Dense에 적용해서 `unpack_s8` 왕복을 없앤다. 수정할 곳은 `muse_gpu_exec.rs` `fitq2_linear` 프리필 분기.
