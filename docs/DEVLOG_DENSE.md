# Dense 모델 개발 일지 (`DEVLOG_DENSE.md`) — 교훈 및 사례 정리

> **누적 기록 규칙:** Dense 아키텍처(예: `Muse-Glimmer-1.5-30B`, 차기 `Gemma 4 31B/12B Dense` 등) 개발·최적화·트러블슈팅에서 얻은 **확정 교훈, 성공 사례, 실패/재시도 금지 사례**를 본 파일에 누적 기록한다(덮어쓰기 금지).
> - SM86 공통 CUDA 커널 원리는 [`DEVLOG_KERNEL.md`](DEVLOG_KERNEL.md), MoE 전용 사례는 [`DEVLOG_MOE.md`](DEVLOG_MOE.md) 참조.

---

## 1. 핵심 설계 원칙 (Dense 전용)

1. **AR `M=1`과 Spec 검증창 `M=16`은 반드시 공용 커널·동일 합산 순서 (`AR==Spec` 100% 보장)**
   - Dense 30B(52층)에서는 FP32 누적 순서 1 ULP 차이도 50층을 지나며 근접 로짓의 Top-1을 뒤집는다. `M=1..16` 공용 MMA(`fitq2_mma_m16_fused_kernel`)로 통합해 `AR==Spec 4/4` 바이트 일치를 확보했다.
2. **대형 프리필(`rows ≥ 48`)은 `sh[16][9]` SMEM 전치 언팩 + `cuBLAS INT8` + 3대 1-Pass 융합**
   - Dense 30B는 모든 파라미터가 모든 토큰에 활성(`M=2048`)이므로, 패킹 직독 시 32개 M-타일이 디코드 ALU를 32배 중복 실행한다(`1,282 < 1,718 tok/s`).
   - `fitq2_unpack_s8_fast_kernel` (`sh[16][9]` 전치, 128B 병합 R/W)로 1회 언팩 후 `cuBLAS INT8` + `QGKV`, `Gate+Up→SwiGLU`, `O→PostNorm+FfnNorm` 1-Pass 융합이 정답 (`1,695 → 3,097 tok/s`).
3. **초장문(`1M`) KV는 실제 `INT8` (`544 B/셀`) Near VRAM + Pinned Far 2티어**
   - Global 13층 Near 512K(`3.45 GiB`) + SWA 39층 2048 링(`41 MiB`)을 INT8로 상주해 24GB 단일 카드에서 `1M` 컨텍스트 달성 (`21.57 GiB`).
   - 프리필 FlashAttention-2 연산 시에만 INT8 셀을 즉석 BF16 복원하고, 디코드/검증 어텐션은 INT8 직독.
   - **주의 (`v3.1.0` 교훈):** 실제 커널이 INT8인데 `/health` 라벨만 `"fp16"`으로 하드코딩돼 있던 오표기(`engine.rs:1810`)를 정정함 — 라벨은 항상 실제 셀 바이트/설계와 단일 출처로 연결할 것.
4. **DFlash2 드래프터 병목은 항상 `lm_head` + 폴백 경로까지 전수 점검**
   - 타깃에만 고속 `plain8_lmhead_m16` (`1.58 ms`, `854 GB/s`)을 붙이고 드래프터 폴백(`SVD=0` / `T>0`)을 구 커널(`7.33 ms`)로 방치하면 `+6.6 ms` 회귀한다.
   - `lmhead_svd512.bin` (`93 MiB`, `rot_in=128`)을 `plain8`/`t4`/`exact BF16` 모든 `lm_head` 포맷에 연결하고, `sign_in` 회전 공간을 함께 저장해야 한다.
5. **Zero-VRAM 비전 + 지연 로딩 (Lazy Vision)**
   - 기동 시 304텐서 CPU 역양자화(`+10 s`)를 생략하고 첫 이미지 요청 시 1회 로드(`VisionSource::Fitq2`)하면 텍스트 부팅이 `17s → 6.79s`, 비전 상주 VRAM **`+0 B`** (`512²` `0.88~0.998s`, FHD `2.869s`).
6. **Prefix 캐시 덤프(VRAM→RAM)는 반드시 Pinned 비동기 오버랩**
   - 새 요청 시작 시 Pageable `Vec<u8>` 동기 D2H는 `+226 ms` TTFT 패널티(`3,103 → 2,364 tok/s`). `PinnedBuf` + 별도 CUDA 스트림·CPU 스레드로 디코드 중 백그라운드 오버랩(`330d1fa`)하면 패널티 0.

---

## 2. 성공 사례 누적 로그

| 일자 / 버전 | 모델 · 대상 | 적용 기법 | 실측 성과 (RTX 3090 24GB) |
|---|---|---|---|
| `2026-12-27` `v3.0.0` | `Muse 3.8bpw` (`15.03 GiB`) | FITQ 2.0 풀품질 변환 + 전치 MMA `m16_fused` + `plain8_lmhead_m16` + `cuBLAS INT8` 3대 융합 + Zero-VRAM `fq6` 비전 | 공식 **7/7 ALL PASS**, KL `0.011664`, Spec `51.9→28.2ms`, AR `35.9→45.9 tok/s`, 128K PF `3,097 tok/s`, 32K Prefix `76.1ms (133×)` |
| `2026-12-27` `v3.0.0` | `Muse 3.8bpw` 16GB 확장 | `DS_EMBED_ON_HOST=1` + `DS_FITQ_PREFILL_ROWS=1024` + `Near 64K` | VRAM `14.96 GiB`에서 기본 `1M` · SVD+비전 ON, 16K PF `2,312`, Spec `29.4ms` |
| `2026-12-27` `v3.0.1` | `Muse 3.8bpw` | 그룹 융합(`Q+G+K+V`, `Gate+Up`) + 1-웨이브 `CTAS=136` + 1-Pass `lm_head` argmax + Lazy 비전 + `SVD=0` 폴백 직결 | 부팅 `17→6.79s`, Spec `28.6→27.15ms`, AR `46.67 tok/s`, SpeedBench 최대 `523 tok/s`, `SVD=0` `35.4→30.76ms` |
| `2026-12-29` `v3.1.0` | `Muse 3.8bpw` (`ed59fc6`) | `/health kv_dtype` 라벨 `"fp16"→"int8"` 정정 + 18개 미수정 cubin 바이트 동일 유지 | 회귀 0 (`AR==Spec 3/3`, SpeedBench `12/12`, `322.0~516.1 tok/s`) |

---

## 3. 실패 및 재시도 금지 사례 (Dense)

| # | 시도 | 실패 원인 & 실측 | 교훈 |
|---|---|---|---|
| **D-F1** | Dense 30B `M=2048` 프리필에 패킹 직독(`pf_dense_packed`) | 32개 M-타일이 `fq6` 디코드 ALU를 32배 중복 실행 (`1,282 < 1,718 tok/s`) | 대형 Dense 프리필은 `unpack_s8_fast` 1회 후 `cuBLAS INT8` 고정 |
| **D-F2** | Dense 30B `M=16` 검증창을 `grid.y=ceil(M/8)`로 2블록 분할 | `17.6 GB` 가중치를 DRAM에서 2회 읽어 `round 80.5ms` 폭발 | `M=1..16` 단일 블록에서 `W` 1회 디코드 + 2타일 연속 MMA |
| **D-F3** | `M=1` GEMV와 `M=16` 검증 커널 분리 | FP32 합산 순서 1 ULP 차이로 52층 누적 후 `AR ≠ Spec` 분기 | `M=1..16` 공용 커널 필수 |
| **D-F4** | `exact` BF16 `lm_head`에 SVD 미연결 / 드래프터 폴백 미연결 | 매 드래프트 `2.5 GiB` BF16 읽기(`+3ms/step`) 또는 `linear_f32` 폴백(`+6.6ms`) | 타깃·드래프터·샘플링·폴백 호출 지점 전수 통일 |
| **D-F5** | 합성 2층 테스트만으로 실모델 스키마 검증 생략 | 실모델 `Muse FITQ2-K6`에서 `vision_*`가 `native`로 분류돼 `+3.58 GiB` VRAM 폭탄 및 `A8` `M=256` OOB 크래시 | 신규 포맷은 반드시 실모델 1종 + 32K+ 프리필 + `compute-sanitizer` 검증 |

---

## 4. 차기 Dense 트랙(Gemma 4 31B/12B · 동시성 4명) 사전 메모
- **동시성 4명 (`Muse 3.8bpw`):** Paged-KV 대신 4슬롯 고정 파티션(`128K×4 = 21.48 GiB`) + `M=1..4` 정확 CUDA Graph 버킷(`B=1` Spec 0% 회귀, `B≥2` 배치 AR) 권장.
- **Gemma 4 Dense (`31B / 12B Unified`):** `RMSNorm` 직접 곱(`x*w`, `1+w` 아님), Global `head_dim=512` `attention_k_eq_v`는 `raw Wk·x` 1벡터만 INT8 캐시 후 어텐션 시 K/V 재구성해야 256K가 24GB에 수용됨(`5.08 / 1.06 GiB`), `p-RoPE 25%`·`scaling=1.0`, SentencePiece형 BPE 토크나이저 신규 구현 필수.

---

## 5. v3.2.0 동시성 Phase 3 — Muse 4슬롯 누적 (2026-12-30, `feat/concurrency-max4` `7b1c01e`)

- **4슬롯 고정 파티션 + 능동 Far Pinned RAM (`637eddc`):** `DS_MAX_RUNNING=4`에서 `Near 128K + Far 896K = 1M × 4슬롯` 동시 수용(24GB/128GB), 반복 요청 VRAM Δ `0 B`. Far 예산은 `MemAvailable − 16 GiB`, Global 토큰당 `7,072 B`.
- **공유 Prefix D2D (`DS_SHARED_PREFIX_MIB=512`):** 8K 공통 시스템 TTFT **`1,834 → 180.5 ms` (`10.16×` 단축)**, 반복 요청 VRAM Δ `0 B`.
- **배치 Spec (`B×K ≤ 16`, `d258bdb`):** `C=2` `2×8=M16` 기준 AR `93.45 → 474.55 tok/s` (**`5.08×`**, `acc 8.35/라운드`), `C=4` `4×4=M16` `162.1 → 380.48 tok/s` (**`2.35×`**, `K=4` 전수락). `B=1` 비회귀 Spec `398.7 → 400.3 tok/s`, `AR==Spec 3/3`.
- **무손실·샘플링:** `AR == 배치 Spec` `C1/C2/C4` **7/7 비트 동일**, 비밀키 4슬롯 **`4/4` 교차 누수 0**. `C=4 T=0.7 top_p=0.95` Coupled Gumbel-Max `100.7 tok/s`, 분포 편향 `0%`, 크래시 `0`.
- **인터리빙:** 3슬롯 디코드 중 4K 콜드 프리필 ITL **`207.2 → 101.7 ms` (`2.04×` 단축)**, 진행 토큰 `21 → 42~71` (`2~3.5×`). Muse 인터리빙 기본 청크 `64`.
- **패킹 직독 프리필 `m32` (`a332a1c`):** `M≤64`(17..64행)에서 `fitq2_mma_m32_fused` 0 spill 채택, `m64`는 레지스터 spill로 기각(아래 커널 일지 참조). `DS_MUSE_PACKED_PREFILL_MAX` 기본 64.
- **SWA 링=창 스테이징 커밋 교훈:** SWA 링 셀 수가 창(`2048`)과 같아 드래프트 KV를 링에 직접 쓰면 확정 셀을 덮는다 → 기존 `muse_qkv_prep_append_kernel`로 스테이징하고 수락분만 `kv_commit_batch_kernel` 슬롯 오프셋 커밋(롤백 복사 `0 B`).
- **L2 discard 정직한 기각:** `DS_L2_DISCARD` 8K A/B `2,873.3 vs 2,872.0 tok/s`로 이득 없음 → 기본 `"0"`(옵트인).


### v3.2.0 고도화 누적 (`[C4-P27-1/2]`, `2c04abc` · `67f8eb4`)
- **GPU Top-K + 드래프터 Coupled Gumbel-Max (`2c04abc`):** `C=4 T=0.7 p=0.95` **`100.73 → 269.55 tok/s` (`2.68×`)**, 혼합 `0/0/0.7/0.7` `193.01 tok/s` (자기 키 `4/4`, 누수 0), `C=1/2/4 T=0` `400.91 / 483.25 / 392.80 tok/s` (`AR==Spec 7/7`).
- **Unified Decode+Prefill 1-Pass (`67f8eb4`, `DS_UNIFIED_STEP_ROWS=64` 기본):** 3슬롯 디코드 중 4K 콜드 프리필 ITL 분리 `103.2ms` → **Unified `M=64` `81.5ms (-21%, 종전 207.2ms 대비 2.54×)`** (창 내 디코드 `110→142 tok/s +29%`, 4K PF `621→604 -3%`), **`M=32` `51.0ms (-51%, 종전 대비 4.06×)`** (창 내 디코드 `195 +77%`, 4K PF `359 -42%`). 동시 수정: `commit_batch_spec_kv`의 `global_bounds` 슬롯 오프셋 누락 및 GPU Top-K 17행 분할 처리.
