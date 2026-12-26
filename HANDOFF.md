# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-27 (로컬 LLM 개발팀 워커 — Muse FITQ2 프리필 패킹 직독 시도 + Spec round 재측정)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine` 로컬 커밋만 함(push 안 함). 버전 3.0.0.
- **추가(C6 시도):** `fitq2_pf_dense_packed_kernel`(`kernels/sm86/fitq2_prefill_sm86.cu`). `gemm<Grouped,MT,C,Packed>`에 `Packed` 플래그를 넣었다. W는 `cp16`(언팩 사본)을 쓰지 않고 `load_row_c<C>`로 레지스터에 디코드한 뒤 SMEM 2단 중 다음 단에 저장한다. 진입 시 `FQ2_DISPATCH`로 한 번 분기하고, SMEM은 커널에서 한 번만 선언한다. C<=FQ4P5는 2(q−c)×0.5라서 언팩 경로와 비트 동일하게 설계했다. REG 183, STACK·LOCAL·STL·LDL 모두 0.
  - Rust: `Fitq2PrefillKernels::dense_packed_f32`, `muse_gpu_exec.rs` `fitq2_linear`. **기본 OFF**이고 `DS_FITQ2_PF_PACKED=1`일 때만 켜진다(느려서, §3).
- 실측(K6 + DFlash2-t2, 3090 290 W, T=0, 같은 바이너리에서 env로 A/B):
  - 콜드 프리필(cached≈150, 템플릿분): 언팩 2K/16K/32K = **1,593 / 1,743 / 1,740**, packed = **1,215 / 1,282 / 1,284 tok/s(−24~26%)**. 32K는 32토큰 출력이 같다. 2K/16K는 프롬프트 salt가 달라 일치 여부를 판정할 수 없다(스크립트 결함).
  - Spec(DS_SPEC_DECODE=1, 256 tok): round **55.6~56.9 ms**. tok/s는 ko 51.7 · py 83.6 · json 107.2 · en 64.4.
  - AR: 29.7~29.8 tok/s, round 33.6 ms. **AR==Spec 4/4 일치**(reasoning+content 전문 비교).
- 게이트: cubin 17개 spill 0, `cargo test --workspace` 508 pass / 0 fail, release 빌드 경고 0. axis_integrity·비전 스모크는 시간 부족으로 하지 않았다.

## 2. 확정된 결정
- packed는 성능 역전이 해소될 때까지 옵트인으로 둔다. 기본 경로(unpack+pf_dense)는 무변경이다.
- 서버 실측에서 Spec을 켜려면 `--drafter-path`와 **`DS_SPEC_DECODE=1`이 둘 다** 있어야 한다. 드래프터만 주면 AR로 돈다.

## 3. 실패한 시도 / 주의
- **packed 직독(−25%):** 1블록/SM(8워프, 183 reg)인데 `load_w(b+1)`의 전역 로드 직후 디코드 ALU가 MMA 앞에 배치되는 것으로 보인다. 그러면 128-K마다 로드 지연이 노출된다. W 바이트는 1/2~1/4로 줄었지만 지연을 숨길 워프가 없다. Grouped는 512스레드라 이 문제가 가려졌던 것으로 보인다. 두 가지 모두 추정이며 SASS 스케줄로 확인하지 않았다.
- `pkill -f <패턴>`을 ssh 명령 안에 쓰면 원격 bash 자신이 매칭돼 죽는다(exit 255). 이럴 때는 PID로 kill한다.

## 4. 다음 할 일
- packed 재설계: (a) 원시 워드(`fq2_words(C)` u32)만 MMA 앞에서 레지스터로 선적재하고 디코드는 MMA 뒤 `store_w` 직전에 한다. 또는 (b) 패킹 W를 `cp.async`로 SMEM에 올린 뒤 SMEM에서 디코드한다. 측정 스크립트는 프롬프트 salt를 고정해서 출력 일치를 판정한다.
- **Spec round nsys 분해**(ko 98라운드, `--cuda-graph-trace=node`, nsys 하에서 round 57.3 ms, GPU busy 53.5 ms/rnd). 즉효 후보 순서:
  1. `fitq2_mma_m16_splitk_partial` **37.75 ms/rnd**(416회 = 52층×8투영). W 17.6 GB 기준 유효 약 466 GB/s로 3090 대역폭의 50%다. AR의 M=1 GEMV 경로(스텝 33.6 ms 전체)보다 느리다. 대역폭을 올리면 바로 줄어든다(병합 로드·`fq6` 타일 셔플 공유, launch_bounds/점유율, CTAS).
  2. `ampere_s16816gemm_bf16` 6.21 ms/rnd(2회/rnd): exact BF16 lm_head(2.5 GiB)를 검증창과 드래프터에서 각각 읽는다. SVD shortlist를 붙이려면 BF16 공간에서 Vt를 다시 만들어야 한다(C7·C8).
  3. `fitq2_gemv_splitk_finish` 2.92 ms/rnd(416회, 회당 약 7 µs). partial 마지막 CTA에서 합산하는 방식으로 융합할 후보다.
  4. 드래프터(FITQ1 t2·plain8·dflash_attn)는 약 2.7 ms/rnd라 작다.
- `DS_FITQ2_SPLITK_CTAS` env A/B(Spec round, 기본 656 = 55.6~56.9 ms): 1312는 57.6~58.0 ms(악화), 328은 54.9~55.2 ms(−1.5 ms). S가 바뀌면 누산 순서가 달라져 출력이 바뀐다. 328에서 AR==Spec은 측정하지 않았다. 효과가 작아 기본값을 유지했다. 근본 대책은 1번(m16 커널 대역폭)이다.
- 드래프터 FITQ2 투영을 `fitq2_linear`(m16) 경로로 연결(9850행 `linear_f32` 직접 호출).
