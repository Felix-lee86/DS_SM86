# Qwen4-35B-A3B Phase 2B-3A — 호스트 병렬화 · HC f16 융합 · 실값 f16 언팩 · `CUBLAS_COMPUTE_16F`/INT8 확장 · FITQ 범위 점검 (RTX 3090, 2026-12-25)

브랜치 `feat/qwen4-phase2`. 수정 5파일: `qwen4_chunk_prefill.rs`, `qwen4_cublas.rs`, `qwen4_gpu_exec.rs`, `qwen4_weights.rs`, `kernels/sm86/qwen4_prefill_sm86.cu`(+ 본 리포트·HANDOFF).
기존 Muse 파일·기존 `.cu` 9개·`cublas_bf16.rs`·`Cargo.toml`/`Cargo.lock`는 **diff 0줄**이다. 새 `Cargo` 의존성 없음(`std::thread::scope` + 표준 `FileExt` 포지셔널 I/O).

## 1. 구현 요약
1. **호스트 입력 병렬화**: `Qwen4HostTables`의 `Mutex<File>`를 제거하고 `read_at`/`seek_read` 포지셔널 읽기로 바꿔 잠금 없이 병렬 조회 가능하게 했다(`qwen4_weights.rs`). `ChunkPrefill::upload`가 `std::thread::scope`로 토큰 임베딩+PLE n-gram 행을 기본 `min(available_parallelism, 8)` 스레드로 나눠 핀드 버퍼에 직접 기록한다(`PF_HOST_THREADS`로 조정). 부분 청크(`m<self.m`) 슬라이스 범위도 처리.
2. **HC 직접 f16 융합**: `pf_hc_norm_rht_f16`을 추가해 `qwen4_hc_norm_rht_f32`의 RMSNorm+회전 결과를 `[M][8192]` f32 `xr`에 쓰고 `pf_cvt_f16`으로 되읽는 왕복을 없애고 `xh`(±`xl`)·`sumx`를 직접 기록한다(디버그 중단 시에만 `xr` f32도 기록). `PF_HC_FUSE=0` 폴백 시 기존 경로.
3. **Dense 실값 f16 언팩**: `pf_dequant_real_t2..t6`, `pf_dequant_p8_real`을 추가해 가중치를 `w = unit·s_row·(q − CENTRE)` 실값 f16으로 직접 언팩하고 `pf_epilogue`를 생략한다(`PF_FUSED_DEQUANT=1` 기본, `0` 폴백은 기존 정수 언팩+에필로그). FITQ `unit·s_row` 최소 절댓값은 3.52e-4로 f16 최소 정규값(6.10e-5) 위 → subnormal 행 0개(전수 스캔).
4. **`qwen4_cublas.rs` 확장**: `gemm_f16_nt_acc16`(`CUBLAS_COMPUTE_16F`, f16 출력) 메서드를 추가했다(기존 `gemm_i8_nt`는 이미 존재). `PF_ACC16=1`로 dense 투영에 적용 가능하나 아래 실측에서 속도·정확도 모두 후퇴해 **기본 off**로 두었다.
5. **FITQ 전 티어 코드 범위 전수 스캔**: 서버 `model.fitq` 36.2 GB의 모든 `packed`(20,582텐서)·`plain8`(171)·`int8row`(240)를 단일 패스 C 스캐너로 디코드해 `q − floor(centre)` 최소/최대를 집계(§4).

## 2. 32K 속도·단계별 Before/After (M=2048, DFlash2 적재, `PF_PROFILE` 없음/있음)
| 항목 | Before(기존 경로, host 1스레드) | Before(같은 바이너리, host 8스레드만) | **After(기본: HC융합+실값언팩+host8, ACC16 off)** |
|---|---|---|---|
| 32K 벽시계 | 8.179 s = **4,006.3 tok/s** | 7.987 s = 4,102.8 tok/s | **7.457 s = 4,394.5 tok/s** (+9.7% vs host1) |
| 32K VRAM | 16,942 MiB | 16,942 MiB | 16,942 MiB |
| 256K(262,000) 벽시계/VRAM | (기존 리포트 3,518 tok/s) | - | **72.021 s = 3,637.8 tok/s**, **22,824 MiB (≤23,000)** |
| 호스트 준비 `host_s` (32K) | 1.919 s = 58.6 µs/tok | 0.295 s = 9.0 µs/tok | **0.301 s = 9.2 µs/tok (≤12 목표 충족)** |
| `PF_PROFILE=1` `host_upload` tick | 61.7 µs/tok | 11.6 µs/tok | **10.4 µs/tok** |

`PF_PROFILE=1` 단계별(µs/tok, 32K, DFlash2):
| 단계 | Before(host8, 구 경로) | After(기본) | 비고 |
|---|---|---|---|
| hc (HC norm+RHT+dense down/up+mix) | 45.3 | **33.9** | -25%, 목표 ≤20 미달(아래 원인) |
| gdn_proj | 24.0 | **20.7** | dense 에필로그 제거 |
| attn_proj | 5.1 | **4.4** | dense 에필로그 제거 |
| gdn_out | 8.3 | **7.7** | dense 에필로그 제거 |
| attn_out | 2.8 | **2.6** | dense 에필로그 제거 |
| ple | 2.7 | 2.6 | |
| gdn_rec | 27.8 | 28.2 | 무변경 |
| attn_core | 40.5 | 41.2 | 무변경 |
| moe_gu / moe_dn | 31.8 / 24.7 | 32.5 / 25.3 | MoE 무변경 |
| 전체 GPU tick 합(호스트 제외) | 237.6 | **223.9** | -5.8% |

**hc 목표(≤20 µs) 미달 원인**: hc 비용의 대부분은 청크당 80회(2 HC/층×40층)의 dense GEMM(down `[256,8192]`+up `[8192,256]`, 671 MFLOP/token)이며 fp32 누산 피크 71 TFLOPS에 묶여 있다. `CUBLAS_COMPUTE_16F`(142 TFLOPS)를 켜면 GEMM 자체는 빨라도 출력 `[M][8192]` f16→f32 변환(왕복 ~96 MB/호출)과 작은 shape 효율 때문에 hc 33.9→35.9, gdn_proj 20.7→23.4로 **전체 4,274 tok/s(-2.7%)** 후퇴했다. 따라서 ACC16은 메서드만 추가하고 기본 off 유지.

**ACC16 정확도**: 4K(자연 NIAH ids) cos 0.99822(기본)→0.99164, Top-1 유지. 속도·정확도 모두 열위 → 기본 미적용.

## 3. 정확도 게이트 (32K NIAH · 1K/2.1K/4K cos/Top-1)
- **32K 3바늘 NIAH: 3/3 PASS** (기본 설정, M=2048, DFlash2 `--spec`, 48토큰 생성). 생성: `ALPHA: magenta-4817, BRAVO: cobalt-9253, CHARLIE: umber-6034` 정확 추출(`niah.py check`: ALPHA/BRAVO/CHARLIE 전부 OK, NIAH 3/3). 프리필 4,389.7 tok/s.
- 자연 NIAH ids(seed 7, `acc --chunk 2048 --no-ar`) 청크 vs 창(M=8 TC) 최종 로짓 cos / Top-1:

| 컨텍스트 | Before(기존 경로) cos / Top-1 | **After(기본) cos / Top-1** |
|---|---|---|
| 1K (1,024) | 0.99212 / 일치 | **0.99531 / 일치** |
| 2.1K (2,100) | 0.99789 / 일치 | **0.99563 / 일치** |
| 4K (4,096, QSA) | 0.98931 / 일치 | **0.99822 / 일치** |

- `PF_HC_FUSE=1`은 `0`과 **비트 수준 동일**(1K 0.99532971, 2.1K 0.99974789 등 동일 cos) → HC 융합은 수치 영향 없음.
- 실값 f16 언팩의 정확도 변화는 f16 가수(11비트)에서 `unit·s_row`를 가중치에 미리 곱하는 반올림 때문이며(QSA 4K 선택 불연속이 크게 개선되어 4K cos 0.9893→0.9982), Top-1은 전 구간 유지·32K NIAH 3/3.

## 4. FITQ 전 티어 정수 코드 `q − floor(centre)` 전수 실측 표
스캔 대상: `model.fitq` 36,226,173,056 B, 헤더 텐서 32,357개 중 `packed` 20,582(타일 전수 디코드)·`plain8` 171·`int8row` 240(헤더 전체 20,993개 레코드). 3분 단일 패스(C, -O3).

| 티어/종류 | 텐서 수 | 스캔 값 수(행/바이트) | `q−floor(c)` 최소 | 최대 | ±127 초과? | 비고 |
|---|---|---|---|---|---|---|
| t2 (SyAv) | 6,621 | 9,785,344행(tiles 전수) | -126 | **+129** | **YES (+127 초과 2)** | q=255 → 129 |
| t2p5 (SyAv) | 1,953 | 2,894,848행 | -126 | **+129** | **YES** | |
| t3 (SyAv) | 1,913 | 2,574,336행 | -126 | **+129** | **YES** | |
| t3p5 (split) | 3,713 | 5,536,768행 | -21 | +21 | no | |
| t4 (split) | 4,170 | 6,500,352행 | -28 | +29 | no | |
| t5 (split) | 2,155 | 4,448,256행 | -114 | +115 | no | |
| t6 (split) | 57 | 233,472행 | -112 | +113 | no | 주로 dense/GDN 투영 |
| plain8 | 171 | u8 전체 | -127 | +127 | no | `u8−128` |
| int8row | 240 | u8 전체(embed+PLE) | -127 | +127 | no | `u8−128` |

- `unit·s_row` 절댓값: 최소 **3.52e-4** / 최대 9.58e-4(t2), 4.39e-4~8.22e-4(t2p5), 4.19e-4~8.19e-4(t3), 2.80e-3~5.72e-3(t3p5), 1.54e-3~8.28e-3(t4), 4.24e-4~2.00e-3(t5), 5.09e-4~2.47e-3(t6). **subnormal(6.1e-5 미만) 행 0, 0행 0.**
- Phase 2B-3B INT8 대비: **t4/t5/t6/t3p5/plain8/int8row는 ±127 이내로 그대로 INT8 가능**, t2/t2p5/t3(SyAv)는 최대 +129로 **2 넘침** → 해당 티어는 재중심화(offset) 또는 스케일/클램프 필요.

## 5. 게이트 결과
- cubin: `scripts/build_sm86_cubins.sh` PASS — cubin 14개·함수 330개, **spill 0 B**; `qwen4_*` 198함수 **stack 0 B · spill 0 B**(신규 `pf_hc_norm_rht_f16`, `pf_dequant_real_t2..t6`, `pf_dequant_p8_real`, `pf_f16_to_f32` 포함).
- 로컬 `cargo test --workspace --offline --quiet` **PASS**(경고 0), 서버 `cargo build --release --offline -p ds-server` **PASS**(경고 0, `DS_CUBIN_DIR=build/sm86-cubins`).
- 32K 속도/프로파일 Before→After, 32K NIAH 3/3, 1K/2.1K/4K cos/Top-1, 256K VRAM 22,824 MiB(≤23,000) 모두 실측 완료.

## 6. 남은 일(Phase 2B-3B)
- INT8 MoE/Dense: t4/t5/t6(±127 이내)부터 `mma.sync.m16n8k32.s8` + per-token/per-row 스케일, t2/t2p5/t3는 재중심화 필요.
- HC dense GEMM(671 MFLOP/tok, hc 33.9 µs)을 fp16-acc/int8로 −20 µs 이하로 줄이려면 f16 출력 소비자 융합(변환 커널 제거) 또는 INT8 경로가 필요.
- 다음: Attention PV TC, GDN WY 최적화.
