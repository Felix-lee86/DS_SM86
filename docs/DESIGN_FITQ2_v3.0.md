# DESIGN FITQ2 v3.0 — 돌쇠엔진 전체 FITQ 2.0 네이티브 지원 아키텍처

- **갱신:** 2026-12-26
- **범위:** 돌쇠엔진 전체(**Qwen4 + Muse + DFlash2 + Zero-VRAM 비전 + `ds-server` 자동 분기**)의 FITQ 2.0 (`version = 2`, 표준 sharded `safetensors` + `fitq_manifest.json`) 네이티브 지원 설계서.
- **설계 원칙:** KISS · 최대 모듈화 · FITQ 1.0 완전 격리(신규 모듈·신규 CUDA 파일만 추가, 기존 `fitq_pack.rs` / `fitq_weights.rs` / `qwen4_weights.rs` / `muse_gpu_exec.rs` / `kernels/sm86/*.cu` 무수정).

---

## 1. 아키텍처 개요와 포맷 자동 분기

돌쇠엔진은 기존 FITQ 1.0(`.fitq` 단일 바이너리, 24GB 기본 라인업)과 신규 FITQ 2.0(표준 HF sharded `safetensors` + `fitq_manifest.json`)을 **단일 서버·단일 바이너리**에서 무충돌 공존시킨다.

```text
모델 디렉토리
  ├─ fitq_manifest.json 존재 → FitqFormatVersion::V2
  │     ├─ ds-core::fitq2_pack  (매니페스트 검증, sharded safetensors mmap, 15코덱/A8 규범 참조)
  │     ├─ ds-cuda::fitq2_weights (공용 GPU 아레나, MoE ExpertSoA, 0-alloc 호스트 테이블)
  │     ├─ kernels/sm86/fitq2_sm86.{cuh,cu} (15코덱 + plain8 + block-128 A8 + MoE 공용 커널)
  │     └─ 모델별 런타임 분기 (manifest.model_type() / config.json 기반)
  │           ├─ Qwen4 (1.75 / 2.75 / 3.75 bpw, 12GB~24GB, NVMe PLE mmap, MTP, Zero-VRAM 비전)
  │           ├─ Muse  (표준 레이어 + DFlash2 + hot_vocab / Tail-SVD LM-Head)
  │           └─ DFlash2 독립 드래프터 (meta.drafter.target.model_type + config_sha256 페어링)
  └─ model.fitq / *.fitq 존재 → FitqFormatVersion::V1 (기존 FITQ 1.0 경로 무변경 유지)
```

---

## 2. 규범 공유 ABI 계약 (Rust 로더 ↔ SM86 CUDA 커널)

트랙 A(공용 Rust 계층 `ds-core::fitq2_pack`, `ds-cuda::fitq2_weights`)와 트랙 B(SM86 CUDA 커널 `kernels/sm86/fitq2_sm86.{cuh,cu}`)는 아래 **6개 규범 ABI 항목**을 1비트 변경 없이 공유한다.

### ABI-1. 코드 ID (`u32`, `FQ2_CODE_*`)

| `code_id` | 코드명 | 패밀리 | `V` | `L` | `kS_c` | `f_bits` | `sc` | `delta` | `W` (u32/tile) | `q` 범위 | `centre` | `xor80` | `centre_eff` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|:---:|---:|
| `0` | `fq0p5` | `V16_LIN` | 16 | 32 | 8 | 0 | 1 | 0 | 4 | `0..3` | `1.5` | `false` | `1.5` |
| `1` | `fq0p75` | `V16_TERN` | 16 | 32 | 12 | 0 | 1 | 0 | 6 | `0..2` | `1.0` | `false` | `1.0` |
| `2` | `fq1` | `U4_V8` | 8 | 32 | 8 | 0 | 1 | 0 | 8 | `0..15` | `7.5` | `false` | `7.5` |
| `3` | `fq1p25` | `Q2` | 8 | 32 | 10 | 0 | 1 | 0 | 10 | `0..30` | `15.0` | `false` | `15.0` |
| `4` | `fq1p5` | `Q2` | 8 | 32 | 12 | 0 | 1 | 0 | 12 | `0..30` | `15.0` | `false` | `15.0` |
| `5` | `fq1p75` | `Q2` | 4 | 32 | 7 | 0 | 1 | 0 | 14 | `0..30` | `15.0` | `false` | `15.0` |
| `6` | `fq2` | `Q3` | 4 | 32 | 8 | 0 | 1 | 0 | 16 | `0..45` | `22.5` | `false` | `22.5` |
| `7` | `fq2p5` | `Q3` | 4 | 32 | 10 | 0 | 1 | 0 | 20 | `0..45` | `22.5` | `false` | `22.5` |
| `8` | `fq3` | `Q2+1f` | 4 | 32 | 8 | 1 | 1 | 8 | 24 | `0..38` | `19.0` | `false` | `19.0` |
| `9` | `fq3p5` | `Q2+2f` | 4 | 24 | 6 | 2 | 1 | 4 | 28 | `0..42` | `21.0` | `false` | `21.0` |
| `10` | `fq4` | `Q3+2f` | 4 | 32 | 8 | 2 | 1 | 4 | 32 | `0..57` | `28.5` | `false` | `28.5` |
| `11` | `fq4p5` | `Q3+2f` | 4 | 32 | 10 | 2 | 1 | 4 | 36 | `0..57` | `28.5` | `false` | `28.5` |
| `12` | `fq5` | `Q3+3f` | 4 | 32 | 8 | 3 | 4 | 7 | 40 | `0..229` | `114.5` | `true` | `-13.5` |
| `13` | `fq5p5` | `Q3+4f` | 4 | 24 | 6 | 4 | 3 | 4 | 44 | `0..195` | `97.5` | `true` | `-30.5` |
| `14` | `fq6` | `Q4+4f` | 4 | 32 | 8 | 4 | 3 | 4 | 48 | `0..240` | `120.0` | `true` | `-8.0` |
| `15` | `plain8` | raw `u8` | — | — | — | — | — | — | — | `0..255` | `128.0` | `true` | `0.0` |

### ABI-2. 타일 레이아웃 (`input_major`)

- **`packed` (`code_id in 0..=14`):** `streams`는 `[K/16, N/16, W]` `u32` (input-major). 타일 `(kb, nb)`의 시작 워드 오프셋은 `((kb * Ntiles + nb) * W)`이며, 타일 내부 16×16 원소는 row-major로 `n_steps = 256 / V` 스텝을 순서대로 채운다.
- **`plain8` (`code_id == 15`):** `q`는 `[N, K]` `u8` row-major. 디코드 시 `q_s8 = (i8)(u ^ 0x80)`, `centre_eff = 0.0`, `unit = 1.0`.

### ABI-3. 행 스케일 `s_row`

- 컨테이너 `version = 2`의 모든 `packed` / `plain8` 선형 가중치 `s_row`는 무조건 IEEE-754 little-endian **`f32`** (`[N]`, `4 * N` B)이다.
- 호스트 룩업 테이블(`int8row`, `packedrow`)의 `scale`만 `f16` (`[R]`, `2 * R` B)을 사용한다.

### ABI-4. Signed-`i8` & `centre_eff` Factored Epilogue

- `code_id in 0..=11` (`fq0p5..fq4p5`): `q <= 57 <= 127` → `xor80 = false`, `q_s8 = (i8)q`, `centre_eff = centre`.
- `code_id in 12..=14` (`fq5, fq5p5, fq6`): `xor80 = true`, `q_s8 = (i8)(q ^ 0x80)`, `centre_eff = centre - 128.0`.
- `code_id == 15` (`plain8`): `xor80 = true`, `q_s8 = (i8)(u ^ 0x80)`, `centre_eff = 0.0`, `unit = 1.0`.
- 에필로그: `y[r] = (s_row[r] * unit) * (sum_b scale[b] * acc_{r,b} - centre_eff * sum_b scale[b] * sum_a[b])`.

### ABI-5. Block-128 동적 `A8` 버퍼 레이아웃

회전 활성 `x_rot` (`[M, K]`, FP32)에 대해 블록 크기 `b_a8 = 128` (규범 FP32 순서: `amax = max(max|x|, 1e-8)`, `s_inv = 127.0/amax`, ties-to-even 반올림, `[-127, 127]` 클램프, `scale = amax/127.0`)으로 생성되는 3종 버퍼:

| 버퍼 | Shape | Dtype | 의미 |
|---|---|---|---|
| `a_i8` | `[M, K]` | `i8` | 양자화 활성 (`[-127, 127]`) |
| `a_scale` | `[M, K/128]` | `f32` | `amax / 127.0` |
| `a_sum` | `[M, K/128]` | `i32` | 블록 내 128원소 합 `sum(a_i8)` |

(`rot_in == 1`인 비회전 선형 투영은 `A16` 실행하며 `a8_block_size = 0`으로 표시한다.)

### ABI-6. MoE `ExpertSoA` 테이블 (`40 * E` B, little-endian)

기존 `qwen4_weights.rs`의 SoA 구조를 일반화하여 임의의 전문가 수 `E`에 대해 정확히 `40 * E` 바이트로 직렬화한다 (`Fitq2ExpertSet::pack_soa_table`):

| 바이트 오프셋 | 크기 | 타입 | 필드 |
|---|---:|---|---|
| `[0 .. 8*E)` | `8*E` | `[u64; E]` | `streams` (`packed` 스트림 또는 `plain8` `u8` 주소) |
| `[8*E .. 16*E)` | `8*E` | `[u64; E]` | `s_row` (FP32 `[N]` 포인터) |
| `[16*E .. 24*E)` | `8*E` | `[u64; E]` | `out_signs` (`rot_out > 1`이면 부호 포인터, 아니면 `0`) |
| `[24*E .. 32*E)` | `8*E` | `[u64; E]` | `sign_in` (`rot_in > 1`이면 부호 포인터, 아니면 `0`) |
| `[32*E .. 36*E)` | `4*E` | `[u32; E]` | `code_id` (`0..=15`) |
| `[36*E .. 40*E)` | `4*E` | `[f32; E]` | `unit` (`packed` manifest FP32 `unit`, `plain8` `1.0`) |

---

## 3. 4단계 구현 로드맵 (Stage 1 → Stage 4)

### Stage 1 — 공용 Rust 포맷/로더 · C99 0-비트 검증 · 공용 GPU 아레나 (완료)

1. **`crates/ds-core/src/fitq2_pack.rs`:**
   - 컨테이너 v2 매니페스트·sharded `safetensors` 제로카피 `mmap` 로더(256B 정렬, 6종 스토리지, 레거시 `t2..t6` 및 폐기 `kind` 거부, `partial`/`trim`/미지원 `required_features` 거부, float-free `weights_sha256`).
   - `FQ2_CODE_*` ABI 상수, `FqCode::{code_id, from_code_id, needs_xor80, centre_s8}`, `Fitq2Manifest::{model_type, config_sha256}`, `Fitq2TensorMeta` 별칭.
   - `check_spec_20.py` C99 참조 디코더와 **19/19 결정적 벡터(15 full tiles + 4 short rings) + block-128 A8 256/256 원소 + 2/2 스케일 0-비트(0 ULP)** 교차 검증 테스트.
2. **`crates/ds-cuda/src/fitq2_weights.rs` (`ds-cuda/src/lib.rs` 등록):**
   - `Fitq2ProjBinding`: 공유 ABI 12필드 선형 투영 바인딩(`code_id`, `centre_s8`, `a8_block_size` 포함).
   - `Fitq2ExpertSet`: `pack_soa_table()` (`40 * E` B 정확 직렬화) + `upload_soa_table()` + 단일 전문가 바인딩 조회.
   - `Fitq2HostTable` / `Fitq2HostTables`: `exact`(`BF16`/`F16`/`F32`) 및 `int8row` 테이블(PLE 128샤드, `embed_tokens`)을 제로카피 `mmap`에서 **0-alloc**으로 `read_row_f32` 역양자화.
   - `Fitq2GpuArena<'d>` & `plan_gpu_slabs`: `predicate` 필터 기반 그룹별 **256B 정렬** GPU 슬랩 할당 + **2중 Pinned 스테이징** 비동기 H2D 배칭 업로드 + `tensor_part_ptr` / `proj_binding` / `exact_ptr` / `expert_set` 제공.

### Stage 2 — 공용 SM86 CUDA 커널 (`kernels/sm86/fitq2_sm86.{cuh,cu}`)

- 트랙 B에서 공용 헤더/커널 `kernels/sm86/fitq2_sm86.{cuh,cu}` 구현(기존 `*.cu` 무수정).
- 구현 커널군:
  - 15종 `fq0p5..fq6` LUT-free 32-bit 정수 디코더(`input_major`, `L=24/32` 원형 창, `f_bits=0..4` planar fine) + `plain8`.
  - Block-128 동적 `A8` 활성 양자화(ties-to-even, `1e-8` 하한, `a_i8` / `a_scale` / `a_sum` 동시 출력).
  - Signed-`i8` (`mma.sync` / `dp4a`) + factored-`centre_eff` GEMV(디코드 M=1..4) 및 GEMM(프리필/검증 M≥8).
  - MoE `ExpertSoA` (`40 * E` B) 간접 디스패치 커널(단일 커널로 혼합 `code_id` 전문가 배치 실행).
- **게이트:** 전 커널 `spill = 0 B`, Stage 1 CPU 참조(`decode_fq_matrix` + `quantize_a8_blocks` + `factored_epilogue`) 대비 0-비트/허용 오차 통과.

### Stage 3 — Qwen4 FITQ 2.0 풀스택 & 12GB~24GB 라인업

- `Fitq2GpuArena` + `Fitq2HostTables` + `fitq2_sm86` 커널을 소비하는 신규 Qwen4 FITQ 2.0 로더/실행기 모듈 추가(기존 `qwen4_weights.rs` / `qwen4_fitq_gpu.rs` 무수정).
- **체크포인트 라인업 (단일 엔진 자동 프로파일):**

| 라인업 | 대상 GPU | Text VRAM | Vision (`fq6`) | MTP Drafter | Total GPU 가중치 | NVMe `mmap` PLE | 컨텍스트 프로파일 |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen4-35B-A3B-FITQ2-1.75bpw` | **12 GB** | `7.83 GB` | `0.32 GB` (Zero-VRAM) | `0.61 GB` | **`8.75 GB`** | `38.15 GB` (`exact` BF16, 10 shards) | `128K` / `256K` 자동 |
| `Qwen4-35B-A3B-FITQ2-2.75bpw` | **16 GB** | ~`11.5 GB` | `0.32 GB` (Zero-VRAM) | `0.61 GB` | ~**`12.4 GB`** | `38.15 GB` NVMe `mmap` | `128K` / `256K` 자동 |
| `Qwen4-35B-A3B-FITQ2-3.75bpw` | **24 GB** | ~`15.5 GB` | `0.32 GB` (상주/오프로드 선택) | `0.61 GB` | ~**`16.4 GB`** | `38.15 GB` NVMe `mmap` | `256K`+ 풀 프로파일 |

- **PLE NVMe `mmap`:** `exact` BF16(10 샤드, 128 논리 샤드) 및 `int8row` PLE 모두 `Fitq2HostTables::read_row_f32`로 0-alloc 페이지 단위 조회.
- **Zero-VRAM 비전:** `Fitq2GpuArena` 필터에서 `role != "vision"`으로 기본 제외하고, 이미지 입력 시에만 비전 가중치를 일시 스트리밍/적재 후 즉시 반납.
- **네이티브 TP=1/2/4:** `FORMAT.md §4` 분할 조건(`rot_in` 및 `b_a8`가 `K/TP`를 나눔) 준수.

### Stage 4 — Muse FITQ 2.0 · DFlash2 `hot_vocab`/SVD · `ds-server` 자동 분기 · 전수 회귀 0

- **Muse FITQ 2.0:** 52층 SWA + Global NoPE 본체와 임베딩/LM-Head를 `Fitq2GpuArena`로 적재하고 `fitq2_sm86` 커널로 디스패치(기존 FITQ 1.0 `muse_gpu_exec.rs` 무수정).
- **DFlash2 드래프터 & `hot_vocab`/SVD:**
  - `Fitq2Manifest::model_type()` / `config_sha256()`로 타깃 체크포인트와 일반 페어링(`--pin-target-weights` 선택 검증 포함).
  - `exact U32` `"hot_vocab"` 텐서(`K % 128 == 0`) 네이티브 지원 + 기존 Tail-SVD LM-Head와 병행 지원.
- **`ds-server` 자동 분기:** `detect_fitq_format(model_dir)` → `V2`면 `Fitq2Pack::open` 후 `manifest.model_type()`으로 Qwen4/Muse/DFlash2 FITQ 2.0 백엔드 자동 선택, `V1`이면 기존 경로 그대로 유지.
- **전수 회귀 0 게이트:** 기존 FITQ 1.0 Qwen4/Muse/DFlash2/Vision/서버 테스트 및 벤치마크 100% PASS + FITQ 2.0 E2E 스모크·정확도·처리량 검증.

---

## 4. 리스크와 완화

| 리스크 | 내용 | 완화 |
|---|---|---|
| Rust ↔ C99 디코드 불일치 | 15코덱 상수·비트창·planar fine 미세 오차 | Stage 1에서 `check_spec_20.py` C99 골든 19벡터 + A8 256원소 0-비트(0 ULP) 자동 테스트 고정(감사 중 `fq3p5` `delta` 누락 버그 사전 제거 완료) |
| Stage 2 커널 레지스터 spill | 15코덱 + A8 + MoE 디스패치 압박 | ABI-1/2/4 기반 LUT-free 32비트 정수 연산, `code_id` 템플릿/분기 분리로 `spill = 0 B` 강제 |
| 12GB VRAM 여유(`3.25 GB`) | KV cache + 활성/작업공간 초과 위험 | PLE NVMe `mmap` 0 VRAM + Vision Zero-VRAM + `128K/256K` 동적 프로파일 예산 검증 |
| 수만 개 MoE 텐서 로딩 지연 | 256 전문가 × 40층 개별 H2D 병목 | `Fitq2GpuArena` 그룹별 256B 정렬 슬랩 + 64 MiB × 2 Pinned 스테이징 배칭 H2D |
| 기존 FITQ 1.0 회귀 | 24GB 3.20bpw / Muse 1.5 기존 경로 영향 | 신규 파일 완전 격리, 기존 파일 무수정, `detect_fitq_format` 최상위 분기만 연결 |

---

## 5. 파일·모듈 경계

| 단계 | 파일 | 역할 |
|---|---|---|
| Stage 1 (트랙 A) | `crates/ds-core/src/fitq2_pack.rs` | FITQ 2.0 매니페스트·sharded safetensors 로더, 15코덱·A8 규범 참조, `FQ2_CODE_*` ABI, C99 0-비트 테스트 |
| Stage 1 (트랙 A) | `crates/ds-cuda/src/fitq2_weights.rs` | 공용 `Fitq2GpuArena`, `Fitq2ProjBinding`, `Fitq2ExpertSet`(`pack_soa_table`), `Fitq2HostTables`(0-alloc `read_row_f32`) |
| Stage 2 (트랙 B) | `kernels/sm86/fitq2_sm86.{cuh,cu}` | 공용 SM86 CUDA 15코덱 + `plain8` + block-128 A8 + MoE `ExpertSoA` 커널 (`spill 0 B`) |
| Stage 3 | `crates/ds-cuda/src/qwen4_fitq2_*.rs` | Qwen4 FITQ 2.0 12GB~24GB 런타임, NVMe PLE `mmap`, Zero-VRAM 비전 |
| Stage 4 | `crates/ds-cuda/src/muse_fitq2_*.rs`, `crates/ds-server/...` | Muse FITQ 2.0, DFlash2 `hot_vocab`/SVD, `ds-server` `V1`/`V2` 자동 분기 |
