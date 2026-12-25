# Qwen4-35B-A3B Phase 2B-3B — INT8 텐서코어(dense·MoE·HC 융합) + 어텐션 PV 텐서코어 (RTX 3090, 2026-12-25)

브랜치 `feat/qwen4-phase2`. 수정 3파일: `crates/ds-cuda/src/qwen4_chunk_prefill.rs`, `kernels/sm86/qwen4_prefill_sm86.cu`, `kernels/sm86/qwen4_pf_decode.cuh`(+ 본 리포트·HANDOFF).
기존 Muse 파일·기존 `.cu` 9개·`cublas_bf16.rs`·`Cargo.toml`/`Cargo.lock`는 **diff 0줄**. 새 의존성 없음.

## 0. 요약 (정직한 결과)
- 32K **4,405 → 5,407 tok/s (+22.7%)**, 128K **4,119 → 4,992 (+21.2%)**, 256K **3,638 → 4,427 (+21.7%)**, 256K 피크 VRAM **22,826 MiB(≤23,000)**.
- 32K/128K/256K 3바늘 NIAH(`--spec`) **전부 3/3**, 32K AR==Spec 48토큰 일치, `qwen4_verify_check` 전체 PASS.
- **Seppia 목표(8,746/8,131/7,287)는 미달**(32K 기준 62%). 4대 과제 중 2개(INT8, 어텐션 PV TC)만 반영, GDN WY는 미착수. 아래 §4에 병목 판별 실험 결과와 다음 단계 근거를 남긴다.

## 1. 구현
1. **INT8 텐서코어 경로(`PF_I8=1` 기본, `PF_I8=0` 폴백, `PF_I8_MASK` 1=MoE·2=dense·4=HC)**
   - 활성: 토큰별 동적 INT8 `q = rint(x·127/amax)`, `sx = amax/127`, `sq = Σq`(정수, f32 정확). 32-k 그룹 안에서 바이트를 교차 배치(바이트 8t+i = k 4t+i, 8t+4+i = k 16+4t+i)해 `mma.m16n8k32` B 프래그먼트가 LDS.64 1회.
   - `pf_quant_i8`(행당 블록) + HC 정규화·RHT 커널에 직접 융합한 `pf_hc_norm_rht_i8`(변환 패스 0회, 기존 `pf_hc_norm_rht_f16`은 같은 템플릿 본체 공유).
   - 가중치: FITQ 타일을 레지스터에서 디코드한 바이트 q를 `s8 = q − C8`로 무손실 변환. `C8 = floor(c) + OFF`, **t2/t2p5/t3(SyAv)만 OFF=2 → `q ^ 0x80`**, 나머지는 `(q + (128−C8)·0x01010101) ^ 0x80808080`(바이트 자리올림 없음, 2B-3A 전수 스캔 범위로 확인). plain8은 `u8 ^ 0x80`.
   - 에필로그 융합: `y = sx[tok]·unit·s_row[n]·(acc_s32 + (OFF − FRAC)·sq[tok])` — s32 누산은 정확하므로 fp32 절단 편향 플러시 제거.
   - 공용 워프 코어 `pf_warp_gemm_i8<KIND>`: 활성 타일 + 워프 가중치 타일(FITQ 원본 / P8 행)을 함께 cp.async 2단 smem 파이프라인(16 B 조각 XOR 스위즐로 LDS 뱅크 충돌 0). dense `pf_gemm_dense_i8_{t2..t6,p8}`, MoE `pf_gemm_moe_i8`(기존 작업 목록 규약 그대로).
   - BF16 exact(라우터·k/v·index·공유 전문가·a/b)는 기존 f16 cuBLAS 유지.
2. **어텐션 v2 `pf_attn_tc2`(`PF_ATTN_V2=1` 기본, `0` 폴백)**: QKᵀ·PV 모두 `mma.m16n8k16`.
   - QKᵀ: A 행 0-7 = q_hi(헤드 8개), **행 8-15 = q_lo**(패딩 낭비 0) → `c0+c2`로 22비트 정밀, mma 수 절반.
   - QK C 프래그먼트가 셔플 없이 PV A 프래그먼트로 직결(레인(g,t)이 키 {2t,2t+1,2t+8,2t+9}+16ks 담당), **A 행 8-15 = p_lo 잔차**로 P 정밀 보강.
   - PV: 워프 = 차원 64개(열 n=g ↔ 차원 w·64+8g+nt) → V는 키별 LDG.128 한 번 + `__byte_perm`, 출력은 레인당 연속 16차원(float4 4회). 워프마다 소유 차원이 달라 워프 간 결합 없음.
   - 키 64개 청크당 배리어 1회(점수 smem 이중 버퍼), online softmax는 모든 워프가 동일 계산(α·l 일관), 청크별 부분합 → RN 합산.

## 2. 속도·TTFT·VRAM (M=2048, DFlash2 적재, 자연어 NIAH ids)
| 길이 | 2B-1 | 2B-2 | 2B-3A(리포트) | 기준선(같은 날, 폴백 = 2B-3A 동작) | **2B-3B** | Seppia |
|---|---|---|---|---|---|---|
| 32K tok/s · TTFT | 636 | 3,988 | 4,394 | 4,405 · 7.44 s | **5,407 · 6.06 s** | 8,746 |
| 128K tok/s · TTFT | 595 | 3,842 | - | 4,119 · 31.82 s | **4,992 · 26.26 s** | 8,131 |
| 256K(262,000) tok/s · TTFT | 546 | 3,518 | 3,638 | (3,638 · 72.0 s) | **4,427 · 59.18 s** | 7,287 |
| 피크 VRAM 32K / 128K / 256K | | | 16,942 / - / 22,824 | 16,942 / 19,468 / - | **16,944 / 19,470 / 22,826 MiB** | 23,854 |

### `PF_PROFILE=1` 단계별(µs/tok, 32K, 동기화 측정)
| 단계 | 2B-3A | **2B-3B** | 비고 |
|---|---|---|---|
| attn_core | 41.2 | **24.9** | PV TC·Q_lo·배리어 1회 (−40%) |
| moe_gu + moe_dn | 32.5 + 25.3 = 57.8 | **20.5 + 17.4 = 37.9** | INT8 (−34%) |
| hc | 33.9 | 32.5 | HC GEMM은 INT8이나 정규화·mix 원소별 패스(nsys 15.5+8.3)가 지배 |
| gdn_proj / gdn_out | 20.7 / 7.7 | 18.2 / 6.5 | dense INT8 |
| attn_proj / attn_out | 4.4 / 2.6 | 3.8 / 2.1 | |
| gdn_rec | 28.2 | 28.7 | 무변경(과제 4 미착수) |
| qsa_idx / route / shared / moe_act / moe_red / ple | - | 10.4 / 2.5 / 4.1 / 4.2 / 4.1 / 2.6 | |
| GPU tick 합(host 제외) | 223.9 | **182.5** | −18.5% |

nsys 커널 합(32K): `pf_gemm_moe2` 59.9 → `pf_gemm_moe_i8` ~38–40, `pf_attn_tc` 41.2 → `pf_attn_tc2` 24.7, dense cutlass f16(≈38) → `pf_gemm_dense_i8_*` ≈33 µs/tok.

## 3. 정확도 게이트
- **3바늘 NIAH(15/50/85%, `--spec`, 48토큰)**: 32K 3/3(5,343 tok/s, avg_acc 2.89), 128K 3/3, 256K 3/3 — `ALPHA: magenta-4817, BRAVO: cobalt-9253, CHARLIE: umber-6034` 정확 추출.
- **32K AR == Spec**: 탐욕 48토큰 완전 일치.
- **`qwen4_verify_check`(M=8 창·DFlash2 회귀)**: 이거==그래프 비트 일치, 8행 cos≥0.99999 & Top-1 8/8, 롤백 k=1/3/5/7/8 16/16, 탭 최저 cos 0.9999999989 → 전체 PASS.
- 최종 로짓 청크 vs 창(M=8 TC) cos / Top-1:

| 길이 | 2B-3A | INT8 off·attn v2(`PF_I8=0`) | INT8·attn v1(`PF_ATTN_V2=0`) | **2B-3B 기본** |
|---|---|---|---|---|
| 1K | 0.99531 | 0.99234 | 0.99243 | **0.99270 / 일치** |
| 2.1K | 0.99563 | 0.99482 | 0.99124 | **0.99199 / 일치** |
| 4K(QSA) | 0.99822 | 0.99830 | 0.98915 | **0.98169 / 일치** |

  해석: 1K(dense)에선 INT8과 f16이 같은 수준이고 attn v2는 f16 단독에서 v1보다 나음(4K 0.99830). 4K 하락은 QSA top-512 선택 불연속이 작은 섭동을 증폭하는 구간(2B-3A 리포트에서도 확인된 현상)으로, Top-1·NIAH 3/3·AR==Spec은 유지. 구간별 INT8 4K cos: MoE만 0.9933, dense만 0.9944, HC만 0.9951(기여 비슷).

## 4. 병목 판별 실험(다음 단계 근거)
1. **INT8 코어는 디코드 ALU 한계가 아니다**: 디코드를 가짜(타일 워드 1개)로 바꾼 변형에서도 MoE/dense 시간 불변. 가중치 타일 cp.async smem 파이프라인(v2)도 개선 없음(NST=3: 43 KB smem → SM당 2 CTA로 오히려 −2%, NST=2 채택). 남은 원인 후보: 부분 타일(전문가당 평균 41토큰/타일 → n8 타일 활용 ~65%), SM당 워프 수 부족(레지스터 134–142), CTA당 청크 수 대비 고정비. 현재 MoE ≈ 52 TOPS(피크 284의 18%).
2. **어텐션은 DRAM 한계가 아니라 키당 연산·동기화 한계였다**: 2K 단일 dense 청크(K/V L2 상주) 17.1 µs/tok vs 32K sparse 41 µs/tok가 키 수에 정비례 → PV TC화가 유효(41.2→24.9 실측). `pf_attn_tc2`는 레지스터 208(SM당 2 CTA); `__launch_bounds__(128,3)`은 스필 148 B·31.2 µs로 역효과.
3. **인접 행 QSA 선택 중첩(32K, 16K 위치, 10개 어텐션 층)**: 합집합 블록 수 R1 512 / R2 703–767 / R4 1,015–1,175 / R8 1,533–1,849 / R16 2,169–2,632. 다행 합집합 처리로 K/V 트래픽은 최대 2–2.5배만 줄어든다(연산은 3배↑) → 행 묶음보다 키당 연산 효율화가 우선.
4. ncu는 성능 카운터 권한(ERR_NVGPUCTRPERM) 없음 → 위 실험으로 대체.

## 5. 게이트
- cubin: `scripts/build_sm86_cubins.sh` PASS — cubin 14개·함수 342개 spill 0, **`qwen4_*` 210함수 stack/spill/STL/LDL 전부 0**.
- 로컬 `cargo test --workspace --offline --quiet` PASS(경고 0), 서버 `cargo build --release --offline -p ds-server -p ds-cuda` PASS.

## 6. 다음 단계(우선순위)
1. **GDN chunkwise WY**(gdn_rec 28.7 µs; `pf_gdn_rec2` 단독 19.9 + conv/norm/gate/rht 원소별 ~9): 토큰 순차 1스텝 ≈ 1,060 clk로 지연 한계 → B=64 서브청크 WY + 텐서코어.
2. **HC 원소별 패스 융합**(hc 32.5 중 정규화 15.5 + mix_out 8.3): `xn` f32 왕복·`gate_rot` f32 왕복 제거.
3. **INT8 코어 점유율·부분 타일**: 워프당 32행(2 rowtile) 또는 MoE 128토큰 타일, 레지스터 ≤128 목표.
4. 어텐션 v2 레지스터 감축(Q 프래그먼트 smem화)으로 SM당 3–4 CTA.
