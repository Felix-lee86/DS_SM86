# DESIGN FITQ2 v3.0 — Qwen4-35B-A3B 12GB 공식 확장 및 FITQ 2.0 네이티브 지원

- **갱신:** 2026-12-26
- **대상:** 기존 24GB 기본 라인업(`Qwen4-35B-A3B` FITQ 1.0 3.20bpw)을 유지하면서,
  12GB 소비자 GPU용 공식 확장 브랜치 `Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw`를
  FITQ 2.0 네이티브 지원으로 추가한다.
- **원칙:** KISS · 최대 모듈화 · FITQ 1.0 경로 완전 격리(신규 모듈만 추가, 기존
  `fitq_pack.rs`/`qwen4_*.cu`/`muse_gpu_exec.rs` 무수정).

## 1. 목표 체크포인트와 기준 수치

| 항목 | 값 |
|---|---|
| 타깃 체크포인트 | `Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw` |
| 컨테이너 | FITQ 2.0 `version = 2`, `meta.snapshot = "2.0-dev"` 허용 |
| 샤드 | 표준 HF sharded `safetensors` 16개 + `fitq_manifest.json` |
| Text GPU 가중치 | `7.83 GB` |
| Total GPU 가중치 | `8.75 GB` (vision `0.32 GB` + MTP drafter `0.61 GB` 포함) |
| NVMe `mmap` PLE | `38.15 GB` (`exact` BF16, 10 shards) |
| 총 디스크 크기 | `46.93 GB` |
| 활성 양자화 | `block-128` 동적 `A8` (`meta.a8_block_size = 128`) |
| 네이티브 TP | TP=1/2/4 (`rot_in`/`b_a8` 분할 조건 충족) |

- 12GB GPU에서 가중치 `8.75 GB`를 상주시키고, PLE 테이블은 VRAM이 아닌 NVMe
  `mmap`에서 페이지 단위로 읽어 12GB 한도 안에 KV/workspace를 남긴다.
- 비전 타워는 `fq6`(6.00 bpw) + 필요 시 Zero-VRAM 오프로드로 GPU 점유를 최소화한다.
- 24GB 기본 경로(3.20bpw, FITQ 1.0)는 기존 `fitq_pack.rs`·기존 CUDA 커널을 그대로
  사용하며 이 설계의 변경 영향을 받지 않는다.

## 2. 단계별 설계

### Phase 0 — 설계 문서 · FITQ 2.0 CPU 로더 · 규범 참조 디코더 (완료 대상)

신규 모듈 `crates/ds-core/src/fitq2_pack.rs` (기존 FITQ 1.0과 완전 격리):

1. **매니페스트·샤드 로더 (`Fitq2Manifest`, `Fitq2Pack::open`)**
   - `format="FITQ"`, `version=2`, `tile_order="input_major"`,
     `meta.snapshot in {"2.0","2.0-dev"}`, 명시적 `meta.names`
     (`embedding`/`experts`/`head`/`layers`), `meta.partial=null`,
     `meta.trim=null`, `meta.a8_block_size` 검증(생략 시 128, `null` 허용,
     ≥16 2의 거듭제곱), 미지원 `meta.required_features` 거부.
   - 폐기 스토리지(`plain6`/`int6row`/`packed4row`/`nvfp4`/`mxfp8`)와
     레거시 `t2..t6` 코드 무조건 거부.
   - 6종 스토리지(`packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`)
     파싱 및 파트 dtype/shape 레이아웃 검증.
   - 각 샤드 `.safetensors` 헤더(`u64` 길이 + JSON 오프셋 테이블) 파싱,
     읽기 전용 `mmap`, 데이터 시작 256바이트 정렬 검증, 제로카피
     `part_bytes(tensor, part)` 제공.
   - float-free 규범 `compute_weights_sha256` (`parts`/`shard` 제거, `unit`을
     8자리 big-endian IEEE-754 hex로 치환, canonical ASCII JSON, SHA-256).
2. **15종 `fq0p5..fq6` 코드 스펙·참조 디코더 (`FqCode`, `decode_fq_tile`,
   `decode_fq_matrix`)**
   - 15종 전 코드의 `V`, `L`, `kS_c`, `f_bits`, `sc`, `delta`, `W`, `centre`,
     `q_max`, `K0`/`K1` 상수 고정.
   - `[coarse][fine]` 링 비트 추출(원형 wrap-around MSB 창 + planar fine
     `f_bits=1..4` 언팩 + 패드 비트 0 검증).
   - `input_major` `[K/16, N/16, W]` → `[N, K]` 복원 및 규범 FP32
     `w_tilde = ((q - centre) * unit) * s_row` 역양자화.
   - signed-`i8` + factored-`centre` 헬퍼(`fq0p5..fq4p5` 직접 `i8`,
     `fq5/fq5p5/fq6/plain8` `^ 0x80` 및 `centre - 128.0`)와
     `factored_epilogue`.
3. **`block-128` 동적 `A8` 참조 양자화 (`quantize_a8_blocks`)**
   - 규범 FP32 순서: `amax = max(max|x|, 1e-8)`, `s_inv = 127.0/amax`,
     ties-to-even(`round_ties_even`), `[-127,127]` 클램프,
     `scale = amax/127.0`, `sum_a` 계산.
4. **포맷 자동 판별 (`detect_fitq_format`)**
   - `fitq_manifest.json` 존재 → `V2`, `model.fitq`/`*.fitq` 존재 → `V1`.
   - Phase 2 런타임 분기 연결 전까지는 헬퍼만 제공(기존 런타임 무수정).
5. **검증:** `cargo test -p ds-core` 전수 PASS, 경고 0. 규범 `weights_sha256`
   테스트 벡터 `a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57`
   정확히 일치.

### Phase 1 — CUDA 커널 (`kernels/sm86/qwen4_fitq2_sm86.cu`)

- 신규 CUDA 파일 하나에 FITQ 2.0 디코드·양자화·GEMM 경로를 모듈화한다.
- `input_major` 타일 로딩(`streams` `[K/16,N/16,W]`), 15종 `fq0p5..fq6`
  룩업 테이블 없는 32비트 정수 디코더, FP32 `s_row` 적용.
- `block-128` 동적 `A8` 활성 양자화(ties-to-even, `1e-8` 하한)와
  signed-`i8` factored-`centre` GEMM(`fq5+/plain8`은 `q ^ 0x80` +
  `centre - 128.0` epilogue).
- 목표: `qwen4_fitq2_sm86` 커널 전수 `spill 0 B`, Phase 0 CPU 참조와 비트/오차
  허용 범위 내 일치, 기존 FITQ 1.0 `cubin`과 독립 빌드.

### Phase 2 — Qwen4 런타임 연동 및 12GB 프로파일

- `detect_fitq_format` 기반으로 FITQ 2.0 경로를 런타임에 연결(기존 24GB/3.20bpw
  경로는 무변경 분기).
- PLE 호스트 테이블: `exact` BF16 NVMe `mmap` 10 샤드(128샤드 분할 로더 지원)를
  기본으로 하고, `int8row` PLE 체크포인트는 별도 분기로 처리한다.
- 비전 타워: `fq6` + Zero-VRAM 정책으로 GPU 상주량을 최소화한다.
- 12GB 자동 프로파일: `128K`/`256K` 컨텍스트 중 VRAM 예산에 맞춰 자동 선택.
- 회귀 검증 0: 기존 FITQ 1.0/Qwen4 테스트 전수 PASS 유지, 신규 FITQ 2.0
  체크포인트 로드·디코드·생성 스모크 및 성능/품질 기록.

## 3. 12GB VRAM 예산표 (목표)

| 구분 | 예산 | 비고 |
|---|---:|---|
| Text 가중치 | `7.83 GB` | GPU 상주(FITQ 2.0 `fq` 혼합, 16 샤드) |
| Vision 타워 | `0.32 GB` | `fq6`, Zero-VRAM 정책으로 필요 시 오프로드 |
| MTP drafter | `0.61 GB` | GPU 상주 |
| **GPU 가중치 소계** | **`8.75 GB`** | 12GB 중 잔여 `3.25 GB` |
| KV cache + 활성/작업공간 | 잔여 `3.25 GB` 이내 | 12GB 자동 프로파일(`128K`/`256K`)이 실측 예산으로 분배 |
| PLE 테이블 | VRAM `0 GB` | NVMe `mmap` `38.15 GB` (`exact` BF16, 10 shards) |

> Phase 2에서 KV/workspace 실측치와 함께 12GB 자동 프로파일 상한을 확정한다.
> 24GB 기본 경로(3.20bpw)는 기존 예산·프로파일을 그대로 유지한다.

## 4. 리스크와 완화

| 리스크 | 내용 | 완화 |
|---|---|---|
| 1.75bpw 품질 | 극저비트 MoE에서 품질 저하 가능 | Phase 2에서 기준 모델 대비 평가셋/회귀 지표 기록, 필요 시 레이어별 코드 재배분은 체크포인트 측 작업으로 분리 |
| `snapshot="2.0-dev"` | 정식 `2.0` 이전 개발 스냅샷 | 로더가 `"2.0"`/`"2.0-dev"` 모두 허용하되 형식 버전은 `version=2`만 수용, 검증 결과 고정 |
| PLE 저장 형식 분기 | `exact` BF16 vs `int8row` PLE | 로더는 두 스토리지 모두 지원, 런타임은 매니페스트 `kind`로 분기(`exact` BF16 NVMe mmap 기본, `int8row` 별도 경로) |
| Phase 1 커널 spill | 15종 디코더 + A8 GEMM 레지스터 압박 | 룩업 테이블 없는 정수 디코더 유지, Phase 0 CPU 참조로 수식 고정 후 커널 단계별 검증(`spill 0 B` 게이트) |
| 12GB 컨텍스트 상한 | KV/작업공간이 잔여 3.25GB 초과 가능 | `128K/256K` 자동 프로파일과 실측 기반 동적 선택, PLE는 항상 NVMe mmap |
| 기존 경로 회귀 | FITQ 1.0/Qwen4 기존 기능 영향 | 신규 모듈·신규 커널 파일 완전 격리, 기존 파일 무수정, 회귀 0 게이트 |

## 5. 파일·모듈 경계

- `crates/ds-core/src/fitq2_pack.rs` — FITQ 2.0 로더/참조 디코더/A8 (Phase 0)
- `crates/ds-core/src/lib.rs` — `pub mod fitq2_pack;` 등록
- `kernels/sm86/qwen4_fitq2_sm86.cu` — Phase 1 신규 CUDA 커널
- Phase 2 런타임 연동은 기존 FITQ 1.0 파일을 수정하지 않고 별도 모듈에서
  `Fitq2Pack`/`FqCode` 계약을 소비하는 방식으로 추가한다.
