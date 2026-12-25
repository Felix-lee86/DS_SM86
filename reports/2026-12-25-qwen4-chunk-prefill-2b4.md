# Qwen4-35B-A3B Phase 2B-4: cuBLAS INT8 dense, GDN chunkwise WY, HC 에필로그 융합 (RTX 3090, 2026-12-25)

브랜치 `feat/qwen4-phase2`. 수정 파일: `kernels/sm86/qwen4_prefill_sm86.cu`, `crates/ds-cuda/src/qwen4_chunk_prefill.rs`, `crates/ds-cuda/src/qwen4_cublas.rs`, `crates/ds-cuda/src/bin/qwen4_prefill_bench.rs`(검증 명령 `wychk`), 그리고 이 리포트와 HANDOFF.
기존 Muse 파일, 기존 `.cu` 9개, `cublas_bf16.rs`, `Cargo.toml`/`Cargo.lock`은 **diff 0줄**이고 새 의존성은 없다.

## 0. 요약
- 32K **5,407 → 5,686 tok/s (+5.2%)**. 같은 날 폴백(2B-3B 동작) 기준선 5,390 대비로는 +5.5%다.
- 128K **4,992 → 5,210 (+4.4%)**, 256K **4,427 → 4,565 (+3.1%)**. 256K 피크 VRAM은 **22,826 MiB(≤23,000)**로 변화 없다.
- **목표(9,000+, Seppia 8,746/8,131/7,287)에는 못 미친다.** 32K가 Seppia의 65% 수준이다. 아래 §4에 원인을 1차 데이터로 정리했다.
- 정확도: 32K/128K/256K 3바늘 NIAH(`--spec`) **전부 3/3**, 32K AR==Spec 48토큰 일치, `qwen4_verify_check` 전체 PASS.
- 최종 로짓 cos(청크 vs 창)는 1K 0.99915 / 2.1K 0.99771 / 4K 0.99771로 2B-3B보다 높아졌다. Top-1은 세 길이 모두 일치한다.

## 1. 구현
1. **타격 1: dense INT8을 cuBLAS로 전환 (`PF_DCUBLAS=1` 기본, `0`이면 수제 `pf_gemm_dense_i8_*`)**
   - `pf_unpack_s8_{t2..t6}`, `pf_unpack_s8_p8`: FITQ/plain8 가중치를 s8 [N][K]로 언팩한다(`wbuf` 32 MiB 재사용).
     - k 순서는 활성과 같은 32-그룹 교차 배치를 따른다. 두 피연산자의 k 순열이 같으면 내적은 변하지 않으므로 활성 양자화 커널은 그대로 쓴다.
   - `cublasGemmEx`(INT8→INT32, TN)가 s32를 출력 버퍼에 쓴다. 이후 처리는 소비자에 따라 다르다.
     - qkv/z: `pf_rht_out_i8`이 에필로그와 H128 출력 회전을 한 번에 처리한다.
     - HC up: `pf_hc_mix_out_i8`이 에필로그와 sigmoid 믹스를 한 번에 처리한다.
     - 그 외: 제자리 `pf_epi_i8`로 s32→f32 변환만 한다.
   - HC down(N=256, K=8192)은 `cublasGemmStridedBatchedEx` split-K 8분할 후 `pf_epi_i8_sum`으로 합산한다.
   - 에필로그 식은 `pf_store_i8`과 같은 연산 순서다(s32 누산은 정확).
2. **타격 2: GDN chunkwise WY (`PF_WY=1` 기본, `0`이면 `pf_gdn_rec2`)**
   - `pf_gdn_wy`(헤드 32 × 서브청크 32 병렬, 서브청크 = 64토큰)가 서브청크마다 다음을 계산한다.
     - g 누적합, `A = β·e^{g_t−g_s}·KKᵀ`(엄격 하삼각), `Aqkᵀ = e^{g_t−g_s}·KQᵀ`.
     - `(I+A)` 열 방향 전진 대입으로 `Ũ = (I+A)⁻¹βV`, `W = (I+A)⁻¹βγK`.
   - `pf_gdn_chunk`(헤드 × v 32열 조각 = 128블록)는 Sᵀ[128][32]를 smem에 두고 서브청크 32개를 순차로 처리한다.
     - 매 서브청크: `U = Ũ − WS₀ᵀ`, `O = γQS₀ᵀ + Aqk·U`, `S ← γ_C S₀ + Uᵀdiag(e^{g_C−g})K`.
     - 스테이지 7개를 레지스터 선읽기 파이프라인으로 돌린다.
   - 스크래치: Ũ/W는 `qkv` 버퍼(conv·링 커밋 뒤에는 쓰지 않음), Aqkᵀ와 g는 `gated` 버퍼(게이트 전까지 비어 있음)를 빌려 써서 VRAM 증가는 0이다.
3. **HC 원소별 패스 축소**
   - HC up 에필로그를 mix_out에 융합해 f32 `gate_rot`를 한 번 덜 왕복한다.
   - `pf_hc_norm_rht_i8`은 `xn` f32(32 KB/행)를 쓰지 않고 그룹별 1/rms(`hc_inv` [M][4])만 남긴다. `pf_hc_mix_out_i8`이 `res·inv·(1+w)`를 같은 연산 순서로 재계산하므로 결과는 비트 단위로 같다.
   - 브리프가 제안한 "이전 서브블록 mix_out + 다음 서브블록 norm" 융합은 적용할 수 없다. 두 커널 사이에 그 mix_out 결과를 입력으로 쓰는 토큰믹서/MoE가 끼어 있기 때문이다.

## 2. 속도·TTFT·VRAM (M=2048, DFlash2 적재, NIAH 자연어 ids)
| 길이 | 2B-1 | 2B-2 | 2B-3B | 폴백 기준선(같은 날) | **2B-4** | Seppia |
|---|---|---|---|---|---|---|
| 32K tok/s · TTFT | 636 | 3,988 | 5,407 · 6.06 s | 5,390 · 6.08 s | **5,686 · 5.76 s** | 8,746 |
| 128K tok/s · TTFT | 595 | 3,842 | 4,992 · 26.26 s | - | **5,210 · 25.16 s** | 8,131 |
| 256K(262,000) tok/s · TTFT | 546 | 3,518 | 4,427 · 59.18 s | - | **4,565 · 57.40 s** | 7,287 |
| 피크 VRAM 32K / 128K / 256K (MiB) | | | 16,944 / 19,470 / 22,826 | 16,944 | **16,944 / 19,470 / 22,826** | 23,854 |

### `PF_PROFILE=1` 단계별 (µs/tok, 32K, 단계마다 동기화)
| 단계 | 2B-3B | **2B-4** | 비고 |
|---|---|---|---|
| gdn_proj | 18.2 | **14.5** | cuBLAS INT8, qkv/z 에필로그를 rht_out에 융합 |
| hc | 32.5 | **31.1** | HC up 에필로그·xn 융합, down split-K |
| gdn_rec | 28.7 | **27.0** | WY(아래 nsys: wy 6.4 + chunk 10.8 = 17.2 대 rec2 19.9) |
| gdn_out / attn_proj / attn_out | 6.5 / 3.8 / 2.1 | 6.6 / 3.7 / 2.2 | |
| attn_core | 24.9 | 24.8 | 변경 없음 |
| moe_gu + moe_dn | 20.5 + 17.4 | 20.5 + 17.4 | 변경 없음(미착수) |
| qsa_idx / route / shared / moe_act / moe_red / ple | 10.4 / 2.5 / 4.1 / 4.2 / 4.1 / 2.6 | 10.4 / 2.5 / 4.1 / 4.1 / 4.1 / 2.6 | |
| GPU 합 (host 제외) | 182.5 | **175.6** | |

### nsys 커널별 (8K 프롬프트, 청크 5개, µs/tok, xn 제거 직전 빌드)
| 커널 | µs/tok | 커널 | µs/tok |
|---|---|---|---|
| `pf_gemm_moe_i8` | 36.1 | `pf_gdn_chunk` | 10.8 |
| cuBLAS s8 256×128 (qkv·z·q·HC up) | 15.5 | `pf_hc_mix_out_i8` | 7.9 |
| cuBLAS s8 64×64 (out/o_proj·HC down split-K) | 7.7 | `pf_gdn_wy` | 6.4 |
| `pf_attn_tc2` | 18.3 | `pf_rht_out_i8` | 3.5 |
| `pf_hc_norm_rht_i8` | 14.3 | 별도 `pf_epi_i8` (11.7 → 융합 후) | 1.7 |

## 3. 정확도 게이트
- **WY 단독 검증(`wychk`)**: 대상 층만 WY로 바꾸고 입력은 rec2와 동일하게 둔 채, 층 0/1/2/4/20/38(M=2048, 서브청크 32개 전파)을 비교했다. o는 cos 1.0000000(maxdiff ≤ 6.2e-6), S는 cos 1.0000000(maxdiff ≤ 8.6e-5)이다.
- **3바늘 NIAH(15/50/85%, `--spec`, 48토큰)**: 3구간 모두 `ALPHA: magenta-4817, BRAVO: cobalt-9253, CHARLIE: umber-6034`를 정확히 추출했다.

  | 길이 | 결과 | tok/s | avg_acc |
  |---|---|---|---|
  | 32K | 3/3 | 5,532 | 2.89 |
  | 128K | 3/3 | 5,133 | 2.18 |
  | 256K | 3/3 | 4,547 | 3.38 |

- **32K AR == Spec**: 탐욕 48토큰이 완전히 일치한다.
- **`qwen4_verify_check`**: 전체 PASS(AR 141.3 tok/s).
- **최종 로짓 청크 vs 창(M=8 TC)**: 같은 NIAH ids로 측정했다. 2B-3B 열은 리포트 값이고 ids가 다르다.

  | 길이 | 2B-3B 리포트 | 폴백(2B-3B 동작, 같은 ids) | **2B-4** |
  |---|---|---|---|
  | 1K | 0.99270 / 일치 | - | **0.99915 / 일치** |
  | 2.1K | 0.99199 / 일치 | 0.89475 / **불일치** | **0.99771 / 일치** |
  | 4K | 0.98169 / 일치 | 0.99763 / 일치 | **0.99771 / 일치** |

  - bench 내부 판정 기준(cos ≥ 0.999)은 2.1K/4K에서 2B-3B·폴백과 마찬가지로 FAIL로 표시된다. 기준선도 넘지 못하는 문턱이므로 회귀가 아니다.
  - 16토큰 디코드 동일성: 2B-4는 1K만 동일하다. 폴백은 4K만 동일하다.

## 4. 목표 미달 원인 (1차 데이터)
1. **cuBLAS INT8 자체는 빠르지만 순이득이 작았다.**
   - 큰 형상은 188 TOPS가 나온다(수제 대비 3배 이상).
   - 그러나 s32 출력(4 B/원소)을 쓰고 다시 읽는 비용 때문에, 처음 붙인 별도 에필로그가 11.7 µs/tok였다.
   - HC down(N=256, K=8192)은 cuBLAS 64×64 타일로 45 TOPS에 그쳤다.
   - 에필로그 융합과 split-K 적용 후의 순이득은 gdn_proj −3.7, hc −1.4 µs/tok다.
2. **GDN WY는 정확하지만 아직 CUDA 코어 f32라 이득이 −2.7 µs/tok에 그쳤다.**
   - 서브청크 간 전파 커널(`pf_gdn_chunk`)은 헤드 32 × v조각 4 = 128블록뿐이라 SM 82개를 고르게 쓰지 못한다(최대 2블록/SM).
   - 4×4 레지스터 타일은 FMA당 LDS.128 비율이 높아 LDS 대역에 묶인다. 이론 FMA 시간이 약 250 µs/층인데 실측은 739 µs다.
   - Ũ/W/Aqk f32 스크래치 왕복이 층·청크당 약 300 MB라 DRAM 하한만 약 5 µs/tok다.
3. **MoE(37.9 µs/tok)는 미착수다.** 분석 결과는 다음과 같다.
   - 작업 항목마다 64토큰 활성 타일을 N/64개 CTA가 L2에서 다시 읽는다(토큰당 약 15 MB/tok).
   - 가중치 DRAM 하한은 약 9 µs/tok다.
   - 레지스터 134–142라 SM당 12워프에 그치고, NST=2 파이프라인이 지연을 숨기지 못한다.

## 5. 다음 단계 (우선순위)
1. **MoE 재설계**(−15~20 µs 잠재): 워프당 32행(2 rowtile, B 프래그먼트 재사용 2배)으로 레지스터 ≤128을 맞춰 SM당 16워프 이상을 확보한다. 큰 전문가는 128토큰 타일로 묶어 작업 항목 수와 L2 재읽기를 줄인다.
2. **GDN WY 텐서코어화**(−10 µs 잠재): `pf_gdn_chunk`의 [W;Q]·Sᵀ와 Kᵀ·U를 `mma.m16n8k8.tf32`×3(hi/lo) 또는 f16 hi/lo로 바꾼다. Ũ/W 스크래치를 bf16으로 줄이거나 K1을 K2에 융합하는 것도 검토한다.
3. **어텐션 `pf_attn_tc2` 레지스터 감축**(Q 프래그먼트를 smem으로, 208→≤128)과 `pf_hc_norm_rht_i8`(대역 약 70%)의 res 재기록 제거.
4. cuBLAS s32 출력의 대역 비용을 줄이기 위해 cublasLt 행·열 스케일 에필로그(f16/f32 직출력)를 검토한다.

## 6. 게이트
- cubin: `scripts/build_sm86_cubins.sh` PASS. cubin 14개, 함수 356개 spill 0이고, **`qwen4_*` cubin 224함수는 stack/spill/STL/LDL이 전부 0**이다. 신규 커널 레지스터는 `pf_gdn_wy` 126, `pf_gdn_chunk` 128, `pf_hc_mix_out_i8` 37, `pf_rht_out_i8` 26이다.
- 로컬 `cargo test --workspace --offline --quiet` PASS(경고 0). 서버 `cargo build --release --offline -p ds-server` PASS.
- 폴백 스위치: `PF_DCUBLAS=0`(수제 dense INT8), `PF_WY=0`(rec2).
