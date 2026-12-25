# Qwen4-35B-A3B 퀀텀 점프(Q2·Q3) + 여유 VRAM 최적화(`512K + 116 MiB Prefix 캐시`) 및 Muse 회귀 0 최종 검증 (2026-12-25)

- **브랜치 / 최종 커밋:** `feat/qwen4-phase2` `d68930c` (+ 본 리포트/HANDOFF 커밋)
- **환경:** RTX 3090 GPU0 (`290.00 W` 고정, `flock /tmp/gpu3090.lock`, `CUDA_VISIBLE_DEVICES=0`, `:18096`), GPU1 무접촉
- **격리:** `main` (`df4ce5e`), `/projects/DS_SM86` (`main`), 기존 Muse `.cu` 9개, `cublas_bf16.rs`, `Cargo.toml`, `Cargo.lock` **diff 0줄**
- **빌드·감사:** 로컬 `cargo test --workspace --offline --quiet` **460/460 PASS (경고 0)**, 서버 `scripts/build_sm86_cubins.sh` **14 cubin · 384함수 · spill bytes 0 B** (Qwen4 5개 cubin `SASS STL/LDL = 0`), 서버 `ds-server` release 빌드 **경고 0**

---

## 1. 구현 요약 (Q2 · Q3 · 여유 VRAM ①+③)

1. **Q2 — 프리필·VRAM 퀀텀 점프 (`3b98acc..86529db`):**
   - 8,192-row IKC 링(`-1.21 GiB`) + 32차원 그룹별 absmax **INT8 KV** 전 경로 (`DS_KV_DTYPE=int8` 기본)
   - QSA `blkk` FP16 저장 + `pf_qsa_score_tc_f16` (128Q/CTA) + 2패스 FP16 radix select (4-bank `hist`, `uint4` 벡터 로드, 0-버킷 스킵)
   - 전치 `pf_attn_tc2_i8` (4 CTA/SM, `mma` 50%↓, `grid=[m,2]` L2 집중) + 5종 융합 커널(`hc_norm_rht`, `hc_mid`, `hc_mix_out`, `moe_swiglu_rht`, `rot_in2048`)
   - `pf_gdn_wy_f16` + `pf_gdn_chunk_f16` (FP16 TC, 상태 `S` 원본 FP32 유지 + 소프트웨어 프리페치 파이프라인)
2. **Q3 — 디코드 검증창·드래프터·SSE 라운드 단축, 100% 무손실 (`afc2acc..72aa81a`):**
   - `Qwen4HostTables` 읽기 전용 Unix `mmap` + `embed`/`ple_shards` 캐시 + 0-alloc 조회 (`0.37 ms → 0.026 ms/라운드`)
   - `qwen4_hc_norm_rht_m8_f32` (`512`스레드 100% 참여 WHT + `sblk` 별칭) + `side` 스트림 `qwen4_hc_inject_m8_f32` 병렬화 + `qwen4_hc_down_reduce_mid_f32` 1커널 융합
   - `qwen4_gdn_verify` 3단계 분리(`prep` + `256-CTA rec` + `gate_rot` 융합) + `qwen4_gdn_replay_k_f32` 비동기 커밋(H2D·sync 0회) + `qwen4_moe_router_top8_m_f32` 레지스터 top-8
   - DFlash2 드래프터 `hi-only` 단일 FP16 `mma` + `xl` SMEM 절반 절감 (`1.52 → 1.361 ms`) + `gpu_runtime.rs` T=0/T>0 SSE 다음 라운드 드래프트 비동기 프리페치
3. **여유 VRAM 활용 확정 (`d68930c`, ① + ③ 채택, ②-A/②-B 폐기):**
   - **① 기본 컨텍스트 `512K` (`524,288`) 승격** (`DS_KV_DTYPE=fp16` 폴백 시 `262,144` 안전 캡)
   - **③ `116 MiB` O(1) GPU Prefix 스냅샷 캐시 기본 ON** (KV·QSA `blkk`는 위치 `0..chk-1`에 VRAM 상주 유지, GDN `S`/`ring` + PLE `hist` + DFlash2 링 `116 MiB`만 D2D `0.14 ms` 복원 + 다회차 슬라이딩 체크포인트 전진)

---

## 2. Q3 커널·정확도 1차 실측 (`qwen4_verify_check`, `qwen4_spec_bench`)

| 항목 | Before (`c67d4f5`) | After Q3 (`72aa81a` / `d68930c`) | 비고 |
|---|---:|---:|---|
| 호스트 입력 준비 (`M=8`) | `0.37 ms` | **`0.026 ms`** (`14×` 단축) | Unix `mmap` + 0-alloc |
| `verify_m8` CUDA Graph (INT8 KV) | `11.29~11.48 ms` | **`9.977 ms`** (`-1.50 ms`) | 8/8 `cos ≥ 0.9999999999`, Top-10 8/8, 롤백 16/16 **PASS** |
| `verify_m8` CUDA Graph (FP16 KV) | `11.29 ms` | **`10.408 ms`** | 8/8 `cos 1.0000000000`, Top-10 8/8, 롤백 16/16 **PASS** |
| `spec_bench verify-cost` (`M=8` 50회) | `10.927 ms` | **`9.928 ms`** | 호스트+H2D+Graph+D2H 포함 |
| DFlash2 드래프터 (`draft` / `ctx`) | `1.52 / 0.12 ms` | **`1.361 / 0.089 ms`** | 합 `1.450 ms`, `SASS STL/LDL = 0` |

---

## 3. Qwen4 `:18096` 종합 실기 — Before (`2C-2A`) → After (`Q1+Q2+Q3`) vs TensorFold / Seppia (`290W`)

### 3.1 SpeedBench 1.0.0 Standard 8분야 **Thinking ON** — 분야별 개별 Decode `tok/s` (평균 단독 표기 금지)

| 분야 | Before (`2C-2A`, Q1 전) | **After (`Q1+Q2+Q3`)** | 향상률 | TensorFold (290W) | Seppia (290W) |
|---|---:|---:|---:|---:|---:|
| prose | 107.91 | **193.01** | **+78.9%** | 220.45 | 374.70 |
| code | 155.65 | **334.81** | **+115.1%** | 318.35 | 344.87 |
| json | 136.83 | **235.95** | **+72.4%** | 260.46 | 340.47 |
| random | 88.62 | **154.93** | **+74.8%** | 187.44 | 285.97 |
| literature | 114.23 | **163.09** | **+42.8%** | 202.09 | 319.76 |
| pattern | 153.08 | **230.06** | **+50.3%** | 255.32 | 347.74 |
| math | 100.52 | **342.32** | **+240.5% (3.41×)** | 385.81 | 448.14 |
| reasoning | 165.36 | **336.19** | **+103.3% (2.03×)** | 283.43 | 654.65 |

- 최저 `random 154.93` · 중앙 `json 235.95` · 최고 `math 342.32` tok/s. **`code`·`reasoning`은 TensorFold 공식 추월!**
- Thinking OFF 분야별 Decode `tok/s`: prose `224.29` · code `494.99` · json `370.18` · random `129.66` · literature `109.97` · pattern `854.76` · math `263.62` · reasoning `304.83`.
- 고정 12문항: **12/12 PASS** (invalid 0, unavailable 0).
- Hard 128K Prefill: `5,264.17 → 7,347.76 tok/s` (**+39.6%**), TTFT `26,690 → 20,372 ms` (`-6.3s`), 성공 3/3.

### 3.2 장문 프리필 · 6대 축 · `AR == Spec`

| 항목 | Before (`2C-2A`) | **After (`Q2+Q3`)** | TensorFold / Seppia |
|---|---:|---:|---|
| 32K / 128K / 256K 프리필 (`M=4096`) | `6,220 / 5,688 / 4,989` | **`7,838 / 7,476 / 7,061 tok/s`** | TF `8,415 / 7,910 / 6,530` (256K 추월!) |
| **512K 프리필 (`524,288` tok)** | 불가 | **`6,328 tok/s` (`22.04 GiB`)** | **TF/Seppia OOM 불가** |
| **NIAH 3바늘 (32K / 128K / 256K / 500K)** | `2.9s / 11.5s / 24.4s / —` | **`2.1s / 8.7s / 18.0s / 39.7s` (전부 3/3 PASS)** | 500K 불가 |
| Cold TTFT / Cold Decode | `230.5 ms / 73.9 tok/s` | **`83.0 ms / 170.7 tok/s`** | — |
| `AR == Spec` 3/3 무손실 | 3/3 일치 | **3/3 100% 일치** | — |
| 6대 축 (health/integrity/tokenizer/tools/niah) | PASS (quality 모델 한자 4자) | **PASS** (quality 반복 0·length 0·JSON 5/5, 역사 용어 한자 8자 0.15%) | — |

---

## 4. 여유 VRAM 활용 4개 방안 1차 실측 비교표

| 방안 | VRAM 투입 (총 VRAM) | 1차 실측 효과 | 판정 |
|---|---:|---|---|
| **① 기본 컨텍스트 `512K` 상향** | `+2.1 GiB` (`22,379 MiB`) | 512K 기본 수용 · 500K 3바늘 NIAH 3/3 (`39.7s`) **PASS** | **채택 (기본값)** |
| ②-A 청크 확대 (`M=6144 / 7168`) | `+1.0~1.5 GiB` (`21,742 MiB`) | 프리필 `+0.5% ~ +2.2%` (Compute 포화로 가성비 낮음) | 폐기 |
| ②-B Dense+HC 사전 `s8` 상주 | `+0.8~1.54 GiB` (`21,807 MiB`) | 프리필 `+0.7~1.3%`, **디코드 `-0.3% ~ -5.6%` 역행** (대역폭 +55% 증가) | 폐기 (코드 제거) |
| **③ O(1) GPU Prefix 스냅샷 캐시** | **`+116 MiB`** (`20,383 MiB`) | **42K TTFT `5.52s → 98.5 ms` (`56.1×`)**, **160K `21.56s → 144.2 ms` (`149.5×`)**, Exact Match `True` | **채택 (기본 ON)** |
| **최종 확정: ① + ③ (다회차 슬라이딩)** | **`22,493 MiB`** (`21.97 GiB`) | `ctx=524,288` + 3턴 연속 **`5,802ms → 115.8ms (50.1×) → 99.4ms (58.4×)`** (6초 기동, 여유 `1.6 GiB`) | **★ 확정 반영 (`d68930c`)** |

---

## 5. Muse-Glimmer 회귀 0 최종 게이트 (동일 `d68930c` 바이너리, `:18096`)

| 축 / 게이트 | 판정 | 1차 실측 요약 |
|---|---|---|
| health / integrity / tokenizer / tools / quality / niah | **6/6 전부 PASS** | 도구 4/4(결함 0), 한자 0·반복 0·length 0·JSON 5/5, NIAH 15K(`2,439 ms`)/55K(`8,487 ms`) 3/3 Exact Match |
| `AR == Spec` 무손실 3/3 | **PASS (3/3 100% 일치)** | Spec ON vs AR(`DS_SPEC_DECODE=0`) `entries` 완전 동일 |
| 피크 VRAM | **`22,875 MiB`** | `v2.1.5` `main` 기준(`22,875 MiB`)과 완전 동일, 회귀 0 |
