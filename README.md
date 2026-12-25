# 돌쇠엔진 (DS_SM86) — NVIDIA Ampere `sm_86` 전용 Rust + PTX LLM 추론 엔진

**돌쇠엔진**(리포지토리 `DS_SM86`)은 **RTX 3090 24GB(`sm_86`) 단 1장(290 W 전력 제한 환경)**에서
- **`Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw`** (MoE 35B-A3B + GDN/FullAttn 하이브리드 + QSA + DFlash2 + KO-Gate + Zero-VRAM 비전)를 **최대 512K 컨텍스트**까지,
- **`Muse-Glimmer-1.5-30B-FITQ-t4`** (Dense 30B + Zero-VRAM 비전 + DFlash2 DDTree)를 **최대 1M(1,048,576) 컨텍스트**까지

단일 바이너리(`ds-server`)로 구동하는 Rust + CUDA/PTX 추론 엔진입니다.  
모든 `sm_86` CUDA 커널을 오프라인 `.cubin`(**15개 cubin / 456함수, `qwen4_*` 321함수 전원 `stack 0 B · spill 0 B`**)으로 빌드해 바이너리에 내장하며, `model.fitq` 헤더의 `"model_type"`을 읽어 **폴더명과 무관하게 Qwen4 / Muse를 자동 분기**합니다. Python 런타임 없이 OpenAI/Anthropic 호환 HTTP·SSE API(텍스트·비전 `image_url`·도구 호출)와 내장 한국어 UI를 제공합니다.

**현재 버전:** [`v2.2.1`](https://github.com/Felix-lee86/DS_SM86/releases/tag/v2.2.1) · 변경 이력: [`CHANGELOG.md`](CHANGELOG.md) · 버전관리: `메이저 X.0.0`(아키텍처·양자화 포맷·API 세대 전환) / `마이너 X.Y.0`(하위 호환 신규 기능·성능 트랙) / `패치 X.Y.Z`(버그픽스·문제해결)

### v2.2.1 패치 요약

- **Muse FITQ-t3 + Hybrid SVD Shortlist LM-Head 지원**: `t4` 4-bit LM-Head용 `lmhead_svd512.bin`을 `FITQ-t3` 모델에서도 사용할 수 있도록 `dflash_shortlist_lmhead_t4_kernel`을 추가했습니다. 15 cubin / 456함수 전원 `spill 0 B` (`stack 0 B`), `AR == Spec` 3/3 무손실, `FITQ-t4` 회귀 0. 12GB 극한 환경은 `DS_DRAFT_SVD_HEAD=0`으로 `+0 MiB` 유지 가능합니다.
- **24GB 병렬 운용 케이스 (`--tier t3` + 128K + ComfyUI 등 타 GPU 프로세스 동시 상주)**: `DS_EMBED_ON_HOST=1`, `DS_MAX_CONTEXT=131072`, `DS_KV_RESIDENT=131072`, `DS_SPEC_DECODE=1` 기동 시 프로세스 VRAM `13,560 MiB` (GPU0 전체 `13,935 MiB`, 24GB 중 여유 `~10.6 GiB`), `spark` 8종 평균 `230.0 tok/s`, 4K/16K 프리필 `2,721.8 / 2,599.0 tok/s` 실측. 상세: [`CHANGELOG.md`](CHANGELOG.md)

### v2.2.0 마이너 업데이트 요약 — Qwen4-35B-A3B 공식 지원 (512K · Zero-VRAM 비전 · O(1) 장문 디코드)

- **Qwen4-35B-A3B 풀스택 GPU 추론 엔진 (`sm_86` 신규 6 cubin, `qwen4_*` 321함수 전원 `stack 0 B · spill 0 B`, 기존 Muse 9 `.cu` diff 0줄)**:
  - **디코드 퀀텀 점프 (`verify_m8 9.270 ms` + O(1) 장문 QSA TC)**: `M=8` Tensor Core 검증창 CUDA Graph **`9.270 ms`** (HC 80블록 3대 융합 + `lm_head+KO-Gate` 융합 + 1-pass 레지스터 Top-K + 병렬 히스토그램 + `commit ∥ ctx` 스트림 병렬화) + 디코드 QSA FP16 TC(`blkk` 1회 공유 `8×` 트래픽 절감 + 2패스 `select_f16`)로 **2K `13.25 ms/rnd (305.3 tok/s)` vs 135K `13.61 ms/rnd (317.7 tok/s)` (컨텍스트 80배 증가에도 오버헤드 단 `+0.36 ms`)** 달성! 고정 `T=0` 256토큰: 한국어 산문 **`140.4`** / 파이썬 코드 **`313.8`** / JSON **`420.7 tok/s`**, `AR == Spec` **3/3 100% 일치**.
  - **초고속 청크 프리필 & QSA(`>2,051`) + HC `up+mix` 융합**: Standard 2K **`8,539~8,771 tok/s`** (TTFT `300.6 ms`), 풀 32K 청크 **`8,364 tok/s`**, Hard 128K **`7,821.6 tok/s`** (TTFT `17.41 s`), NIAH 콜드 **`128K 8,208` / `256K 7,989` (`Dec 327~336 tok/s`) / `500K(490K tok) 6,435 tok/s` (`Dec 232.1 tok/s`)**, 32K·128K·256K·**500K 3바늘 NIAH 전부 `3/3` Exact Match**.
  - **Zero-VRAM 네이티브 비전 (`+0 MiB` 상주 VRAM, 27층 ViT + 3D 인터리브 M-RoPE)**: `model.fitq` 내장 `model.visual.*` 333개 텐서(`428.5 MiB`)를 기존 청크 스크래치 풀로 On-Demand 스트리밍 실행해 **512K INT8 KV 유지 상태 그대로 추가 상주 VRAM `+0 MiB`** 달성 (`22,869 → 22,873 MiB`). `512×512` 도형·색상 **`0.92s`**, OCR(`640×256`) **`0.27~0.30s`**, FHD `1920×1080`(`1,059 tok`) **`2.39s`**, 다중 이미지 2장 SSE **`0.42s` (`TTFT 0.36s`)** 실기 PASS.
  - **여유 VRAM 최적화 (`512K` 기본 + `116 MiB` O(1) GPU Prefix 스냅샷 캐시)**: RTX 3090 Linux 헤드리스에서 기본 `ctx=524,288` + `INT8 KV` + `chunk=4096` + Prefix 캐시 피크 **`22.49~22.96 GiB`** (`≤ 23 GiB`). 42K 2턴 TTFT **`5.52s → 98.5 ms` (`56.1×`)**, 160K **`21.56s → 144.2 ms` (`149.5×`)**, 다회차 슬라이딩 전진 및 OpenAI `usage.prompt_tokens_details.cached_tokens` 정확 보고.
  - **운영 안전성 & 자동 분기**: `model.fitq` 헤더 `"model_type"` 기반 폴더명 무관 자동 분기(Muse·Qwen4 모두 디렉토리/파일 경로 양쪽 지원), `cuMemGetInfo_v2` 가용 VRAM 실측 기반 자동 `ctx` 하향(Windows WDDM `256K` 자동 폴백), `KO-Gate alpha` (`ko_gate_rank1.bin`), `ordered_json` 도구 스키마·이전 턴 인자 키 순서 보존.
  - **Muse-Glimmer 회귀 0 검증 완료**: 동일 바이너리 6대 축 **6/6 PASS**, 비전+텍스트 스모크 PASS (`'Red circle'` `0.72s`, `'156'` `0.16s`), 15K NIAH **3/3 (`5.06 s`)**, `AR == Spec` **3/3 전체 바이트 일치**, 피크 VRAM `22,901 MiB` (회귀 0). 상세: [`CHANGELOG.md`](CHANGELOG.md)

### v2.1.5 패치 요약

- **24GB+ 자동 `DS_KV_RESIDENT` (`512K`/`256K`)**: GPU 자동 감지가 24GB+ 카드에서 CUDA `cuMemGetInfo_v2` 가용 VRAM을 실측해 `>= 23,000 MiB`면 `524288`(512K), 미만(Windows WDDM·모니터 연결)이면 `262144`(256K)를 자동 주입합니다(`DS_MAX_CONTEXT` 지정 시 상한 클램프, 사용자 `DS_KV_RESIDENT`/`DS_VRAM_BUDGET_MIB` 최우선). RTX 3090에서 `DS_KV_RESIDENT` 미지정·`DS_FA2_SPARSE_TOPK=0` 90K 3문항이 **Before v2.1.4 `0/3`(전부 180s 타임아웃) → After v2.1.5 `3/3`(37~39s, `DS_BLOCK_KV=0`)**로 개선됐습니다.
- **커뮤니티 리포트 3건 버그픽스**: (A) `T>0` 도구 호출 조기 종료 형식 가드 `DS_EOM_GUARD=1` + 도구 스키마 키 순서 보존(`ordered_json`), (B) `DS_FA2_SPARSE_TOPK=0` 장문 Far 프리필 `[far-prefill]` 경고, (C) `lmhead_svd512.bin` 누락 `[fitq-svd]` 경고 + `/health` `"draft_svd"`.
- **README 최적 기동 가이드**: `운영 OS · 상태 × GPU VRAM (24GB / 16GB / 12GB)` 표와 자동 감지 기본값 요약·정확도 우선 옵션 안내를 갱신했습니다. 상세: [`CHANGELOG.md`](CHANGELOG.md)

### v2.1.4 패치 요약

- **이슈 [#3](https://github.com/Felix-lee86/DS_SM86/issues/3) `tokenizer.json` 사전 토큰화 정규식 버그픽스**: `Tokenizer::from_json_str`이 `pre_tokenizer`의 `Split` 정규식을 읽어 기존 `muse_pretokenize`에 적용하도록 수정했습니다(`Sequence`/단일 `Split` 지원, 정규식 없는 JSON은 기존 폴백 유지). 들여쓴 코드·연속 줄바꿈·기호·`snake_case`·한국어/영어 혼합 채팅·대형 소스 파일 6종에서 공식 HF `tokenizers`와 **토큰 수 및 토큰 ID 배열 100% 일치**를 실측했습니다. 상세: [`CHANGELOG.md`](CHANGELOG.md)

### v2.1.3 패치 요약

- **Docker 환경 cuBLAS 자동 탐색·프리필 저하 근본 해결**: `libcublas.so.12` 로드 시 표준 CUDA 경로(`/usr/local/cuda/lib64`, `targets/x86_64-linux/lib`, `/usr/lib/x86_64-linux-gnu`, CUDA 13 폴백)를 순서대로 탐색하고 `DS_CUBLAS_PATH`·`CUDA_HOME`/`CUDA_PATH`를 지원합니다. 로드 성공 경로(`[cublas] 활성`), 실패 경고 가이드, `/health` `"cublas": true/false` 노출을 추가해 `LD_LIBRARY_PATH` 미설정 Docker에서 `736 tok/s`로 저하되던 프리필을 `3,000+ tok/s`로 회복했습니다.

### v2.1.2 패치 요약

- **`max_tokens` 기본 `8192` 상향 + 내장 UI 수정**: `DS_DEFAULT_MAX_TOKENS` 기본값을 `4096 → 8192`, 내장 UI `Max Tokens` 기본값을 `2048 → 8192`로 올려 `high` 추론 중 `length` 절단을 해소했습니다. 내장 UI의 `⚙ 설정` 드로어 토글·초기화·추천 칩·스크롤 점프 리스너를 복구하고 `XHigh` 버튼과 `finish_reason: "length"` 경고 배지·안내를 추가했습니다.

### v2.1.1 패치 요약

- **FA2 스파스 프리필 바늘 누락 버그픽스**: `DS_FA2_SPARSE_TOPK=64` 장문 프리필 스크리닝의 4대 결함(`rad_alpha` 분리 누산, 워프별 Top-16 단일 패스 혼합 합집합, 패딩 행 `-inf` 가드, 꼬리 정렬 샘플링)을 수정했습니다. 고난도 3바늘 36문항(`sp3`) **`13/36 (36.1%) → 25/36 (69.4%)`** (Dense `27/36`의 92.6%), `s2-100k-sp3` **`0/3 → 3/3`**, SMEM `-15 KiB`, `spill 0 B` 유지. 상세: [`docs/FA2_SPARSE_SCREEN_FIX_2026-12-24.md`](docs/FA2_SPARSE_SCREEN_FIX_2026-12-24.md)

### v2.1.0 주요 업데이트

1. **OpenAI 7종 호환성 & 공식 도구 호출**: 기본 `max_new_tokens=4096`, CORS/`OPTIONS 204`, 표준 SSE(`stream_options.include_usage`), `stop` 문자열·배열, `developer`/`tool` role, `finish_reason`, `reasoning_effort`(`high`/`xhigh`)와 함께 Muse-Glimmer 공식 `tools` / `tool_calls` / `tool_choice` / `response_format`(비스트리밍·스트리밍 `delta.tool_calls`)를 지원합니다.
2. **Near-VRAM `O(1)` Direct Sparse 디코드**: `DS_NEAR_SPARSE=1`, `DS_DECODE_SPARSE_TOPK=160`으로 `kv_gather` 복사 없이 Near VRAM을 직접 희소 디코드합니다(`DS_FA2_SPARSE_TOPK=0`과 독립 동작, 1K~12K 단문은 기존 Dense 그래프 유지로 0 회귀).
3. **24GB 대형 비전 수정**: `~690토큰` 초과 이미지의 스크래치 오류를 해결했습니다(프로젝터 FP32 출력 버퍼 포함 + 활성화 스크래치 수용 상한 자동 클램프, `1920×1080` PNG 858토큰 HTTP 200 PASS).

| 구간 (RTX 3090 290W, `DFlash2-FITQ-t2`) | 기존 Dense | Near-VRAM `O(1)` Sparse | 개선 |
|---|---:|---:|---|
| **55K** | `32.80 ms/rnd` | `29.33~29.70 ms/rnd` | `-3.1~3.5 ms` |
| **100K** | `37.78 ms/rnd` | `29.68 ms/rnd` | `-8.10 ms` (`P1 69.1 → 89.8 tok/s` `+30.0%`, `P3 40.4 → 50.7 tok/s` `+25.5%`) |
| **57,176토큰 3종 바늘 (45% 위치)** | `31.966 ms` | `29.713 ms` | `3/3` 정확 일치 + `tree_verify_sparse_graph` 캡처·재생 |
| **1K 단문 6종 (P1/P2/P3 + Spark 3종)** | — | 비트 동일 | `round_ms` 회귀 0 |

> 알려진 이슈: `DS_FA2_SPARSE_TOPK=64` 장문 스파스 프리필의 중간 바늘 누락은 `v2.1.1`에서 해결되었습니다.

---

## 빌드·기동 후 필수 확인 체크리스트 (사람 & AI 에이전트 공용)

1. **반드시 `/health`에서 `"ready": true`와 함께 `"cublas": true`를 확인**합니다:
   ```bash
   curl -s http://127.0.0.1:8096/health
   # 기대: {"ready":true,...,"cublas":true,...}
   ```
2. **`"cublas": false`면 프리필 속도가 약 4배 저하됩니다**(`~3,100 → ~736 tok/s`). 이 경우 시스템의 실제 `libcublas.so.12`(Windows: `cublas64_12.dll`, CUDA 13은 `libcublas.so.13`도 자동 탐색) 경로를 찾아 **`DS_CUBLAS_PATH`** 또는 `LD_LIBRARY_PATH`를 지정한 뒤 재기동하고, `"cublas": true` 및 프리필 스모크(15K 콜드 기준 `prefill_tps >= 2,500 tok/s`)를 반드시 확인하세요.
   ```bash
   # Linux 예시
   docker run -e DS_CUBLAS_PATH=/usr/local/cuda/lib64/libcublas.so.12 ... strata-opt:sm86
   # 또는
   docker run -e LD_LIBRARY_PATH=/usr/local/cuda/lib64 ... strata-opt:sm86
   ```
3. 기동 로그에서 Muse는 `[cublas] 활성: <경로>`, Qwen4는 `[qwen4-cublas] 활성: <경로>`를 확인합니다. 실패 시 `DS_CUBLAS_PATH` 설정 가이드 경고가 출력됩니다.
4. **투기 디코드(`DS_SPEC_DECODE=1`)를 쓴다면 `/health`에서 `"spec_decode": true`와 `"draft_svd": true`를 확인**합니다.
   - **Muse**: `draft_svd: false`면 모델 폴더에 `lmhead_svd512.bin`이 없어 드래프터가 원본 LM-Head로 폴백한 것입니다(한국어 디코드 `~125 → ~70 tok/s`, `[fitq-svd] 경고:` 출력).
   - **Qwen4**: `--drafter-path`(또는 `DS_DRAFTER_PATH`)가 미지정이면 `[qwen4-spec] 안내:` 로그와 함께 `AR M=1` 단독 모드로 기동됩니다.
5. **모델 분기·컨텍스트 확인**: `/health`의 `"model_kind"`(`"Qwen4"`/`"Muse"`), `"ctx"`, `"kv_dtype"`(`"int8"`/`"fp16"`), `"prefix_cache"`가 의도와 일치하는지 확인합니다.

---

## Qwen4-35B-A3B (`v2.2.0`) 공식 실측 벤치마크 & 기동 가이드

> 측정 환경: `NVIDIA GeForce RTX 3090 24GB` (`CUDA_VISIBLE_DEVICES=0`, `power.limit=290 W` 고정), 모델 `Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw` (`13.46 GiB`) + 드래프터 `Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw` (`499 MiB`) + `ko_gate_rank1.bin` (`alpha=1.0`).

![돌쇠엔진 v2.2.0 Qwen4-35B-A3B 공식 실측 벤치마크 표](docs/BENCHMARK_QWEN4_v2.2.0_2026-12-25.png)

### 1. SpeedBench 1.0.0 Standard — 8분야별 개별 Decode & Prefill (`tok/s`, RTX 3090 `290 W` 단독 실측)

> 종합 평균 단독 표기를 지양하고 8분야 개별 수치를 전부 병기합니다. 고정 12문항 **12/12 PASS** (invalid 0), Hard 128K (`135,707` tok) Prefill **`7,821.6 tok/s`** (`TTFT 17.41 s`) · Decode **`183.6 tok/s`** (코드 135K `317.7 tok/s`).

| 분야 | 초기 구현 (`2C-2A`) | **돌쇠 `v2.2.0` Decode (ON)** | 향상률 | **돌쇠 `v2.2.0` Prefill (Est.)** |
|---|---:|---:|---:|---:|
| `prose` | 107.91 | **221.33** | **+105.1%** | **8,770.7** |
| `code` | 155.65 | **252.18** *(시드2: 366.8)* | **+62.0%** | **8,715.4** |
| `json` | 136.83 | **241.99** *(시드2: 267.4)* | **+76.9%** | **8,673.1** |
| `random` | 88.62 | **162.85** | **+83.8%** | **8,610.6** |
| `literature` | 114.23 | **169.45** *(시드2: 206.2)* | **+48.3%** | **8,599.3** |
| `pattern` | 153.08 | **260.67** | **+70.3%** | **8,587.8** |
| `math` | 100.52 | **363.06** *(시드2: 397.0)* | **+261.2% (3.61×)** | **8,603.4** |
| `reasoning` | 165.36 | **411.90** | **+149.1% (2.49×)** | **8,539.5** |

> **고정 프롬프트 `T=0` 256토큰 (`enable_thinking=false`, `290 W`)**: 한국어 산문 **`140.4 tok/s`** · 파이썬 코드 **`313.8 tok/s`** · JSON **`420.7 tok/s`**, `AR == Spec` **3/3 100% 일치**.

### 2. 장문 프리필 · 500K NIAH 3바늘 · O(1) 장문 디코드 · Prefix 캐시 · Zero-VRAM 비전

| 구간 / 시나리오 | 초기 구현 (`2C-2A`) | **돌쇠 `v2.2.0` 실측** | 피크 VRAM / 정확성 |
|---|---:|---:|---|
| **풀 32K 청크 프리필** | `6,220 tok/s` | **`8,364.3 tok/s`** | `INT8 KV` + HC `up+mix` 융합 |
| **NIAH 32K / 128K / 256K 콜드** | `6,220 / 5,688 / 4,989` | **`8,064 / 8,208 / 7,989 tok/s`** | 3바늘 전부 **3/3 PASS**, 256K Dec **`327~336 tok/s`** |
| **Hard 128K (`135,707` tok) / 135K 코드** | `5,264` / Dec `79.1` | **`7,821.6 tok/s` (`17.41 s`) / 135K 코드 `317.7 tok/s`** | 2K(`13.25 ms`)→135K(`13.61 ms`) **`+0.36 ms` O(1) 디코드** |
| **500K 프리필 & NIAH (`490,002` tok)** | 불가 | **`6,435 tok/s` · Dec `232.1 tok/s`** | **500K 3바늘 3/3 Exact Match** (`22,921 MiB`) |
| **42K / 160K 2턴 Prefix 캐시** | `5.52 s` / `21.56 s` | **`98.5 ms` (`56.1×`) / `144.2 ms` (`149.5×`)** | `+116 MiB` VRAM, 캐시 OFF 대비 `Exact Match` |
| **3턴 연속 슬라이딩 Prefix** | `494.5 ms` (`0`) | **`285.1 ms (944/999) → 258.0 ms (996/1049)`** | OpenAI `cached_tokens` 정확 보고 |
| **Zero-VRAM 비전 (`512×512` / OCR / FHD `1920×1080` / 다중 SSE)** | 미지원 | **`0.92 s` / `0.27~0.30 s` / `2.39 s` (`1,059 tok`) / `0.42 s` (`TTFT 0.36 s`)** | **상주 VRAM `+0 MiB`** (`22,869→22,873 MiB`), 27층 ViT + 3D M-RoPE PASS |

### 3. Qwen4 운영 OS · 상태 × GPU VRAM별 권장 `ctx` 설정 가이드

`DS_QWEN4_CTX`를 생략하면 기동 시 CUDA `cuMemGetInfo_v2`로 **실제 가용 VRAM**을 실측해 아래 표대로 안전한 컨텍스트·청크 크기·Prefix 캐시를 자동 선택합니다(**사용자 환경변수 최우선**).  
Qwen4 `INT8 KV` + QSA `blkk` 메모리 증가량은 약 **`11.88 KiB/tok`** (`256K ≈ +2.90 GiB`, `512K ≈ +5.80 GiB`), `FP16 KV`는 약 **`21.88 KiB/tok`**입니다.

| GPU VRAM | 운영 OS · 상태 | 가용 VRAM (`memory.free`) | 자동 `DS_QWEN4_CTX` (`int8 KV`) | 권장 기동 설정 | 예상 피크 VRAM |
|---|---|---:|---:|---|---:|
| **32GB+ / 48GB+** (RTX 5090 · A6000 등) | Linux / Windows | `>= 30 GiB` | `524288` *(수동 `1048576` 가능)* | `DS_QWEN4_CHUNK_M=4096` (`DS_KV_DTYPE=fp16` 512K도 여유) | `~23.4 GiB` (512K) / `~29.2 GiB` (1M) |
| **24GB** (RTX 3090 / 4090 등) | **Linux 헤드리스 / Docker** | **`>= 22.5 GiB`** | **`524288` (512K)** *(자동)* | 기본값 유지 (`int8` · `chunk=4096` · `prefix=1` · `vision=Zero-VRAM`) | **`22.87 GiB`** *(실측)* |
| **24GB** (RTX 3090 / 4090 등) | **Windows 11 (WDDM) / 데스크톱 모니터 연결** | **`20.0~22.4 GiB`** | **`262144` (256K)** *(자동 안전 하향)* | 기본값 유지 (`int8` · `chunk=2048` · `prefix=1`, OOM 방지) | **`~19.6~20.4 GiB`** *(실측)* |
| **20GB** (RTX A4500 등) | Linux / Windows | `17.5~19.9 GiB` | **`65536` (64K)** *(자동 안전 하향)* | `int8` · `chunk=2048` · `prefix=1` | `~17.5 GiB` |
| **16GB** (RTX 4080 16GB / A4000) | Linux 헤드리스 | `15.0~17.4 GiB` | **`16384` (16K)** *(자동)* | `DS_SPEC_DECODE=0` · `DS_PREFIX_CACHE=0` · `DS_QWEN4_CHUNK_M=1024` 권장 | `~15.5 GiB` *(AR M=1)* |
| **12GB** (RTX 3060 12GB 등) | Linux / Windows | `< 12 GiB` | **미지원** *(타깃 단독 `13.46 GiB`)* | 12GB 카드는 **`Muse-Glimmer-1.5-30B-FITQ-t3`** 사용 권장 | — |

- **`DS_KV_DTYPE=fp16` (FP16 KV 무손실 폴백) 자동 상한**: 가용 VRAM `>= 22.5 GiB` → **`262144` (256K, `~22.95 GiB`)**, `19.5~22.4 GiB` → **`131072` (128K)**, `< 19.5 GiB` → **`32768` (32K)**.
- **Prefix 캐시 안전 가드**: 가용 VRAM `< 16,000 MiB`면 `116 MiB` GPU Prefix 캐시를 자동 비활성화합니다(`DS_PREFIX_CACHE=1`로 강제 가능).
- **장문 프롬프트 수락 상한 주의**: 서버 기본 DoS 가드 `DS_MAX_PROMPT_TOKENS`는 `32768`입니다. 32K 초과 장문(`128K`/`256K`/`512K`) 요청을 보내려면 **`DS_MAX_PROMPT_TOKENS=524288`**(및 `DS_MAX_BODY_MIB=64`)을 함께 지정하세요.

### 4. Qwen4 기동 방법 · 자동 모델 분기 · 전용 환경변수

#### 모델 자동 분기 규칙 (`--model-kind` 생략 가능)
- `--model` / `--model-path`에 **디렉토리**(`…/Qwen4-35B-A3B-…`) 또는 **`.fitq` 파일**(`…/model.fitq`) 중 어느 쪽을 넘겨도 동작합니다.
- 서버가 `model.fitq` 헤더의 `"model_type"`(`qwen4_moe` vs `muse_glimmer`)을 직접 판별하므로 **폴더명이나 심볼릭 링크 이름을 바꿔도 100% 정확하게 Qwen4 / Muse로 분기**됩니다(필요 시 `--model-kind qwen4|muse`로 명시 가능).
- Muse 전용 환경변수(`DS_KV_RESIDENT`, `DS_DDTREE`, `DS_FA2_SPARSE_TOPK`, `DS_BLOCK_KV` 등)는 Qwen4 기동 시 자동으로 격리·무시됩니다.

#### Qwen4 기동 예시

```bash
# ① 24GB Linux 헤드리스 / Docker 표준 (자동 512K INT8 KV + DFlash2 + 116 MiB Prefix 캐시, ~22.49 GiB)
CUDA_VISIBLE_DEVICES=0 \
DS_MAX_PROMPT_TOKENS=524288 DS_MAX_BODY_MIB=64 \
./target/release/ds-server \
  --require-gpu \
  --bind 0.0.0.0:8096 \
  --model /projects/models/fitq/Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw
```

```powershell
# ② Windows 11 (WDDM) 24GB 데스크톱 — 가용 VRAM 실측으로 자동 256K 안전 하향
$env:DS_MAX_PROMPT_TOKENS = "262144"
$env:DS_MAX_BODY_MIB = "64"
.\target\release\ds-server.exe `
  --require-gpu `
  --bind 127.0.0.1:8096 `
  --model C:\models\Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw `
  --drafter-path C:\models\Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw
```

```bash
# ③ 수동 커스텀 예시: FP16 KV(256K) + KO-Gate 강도 조절(0.0~2.0) + 300초 타임아웃
CUDA_VISIBLE_DEVICES=0 \
DS_KV_DTYPE=fp16 DS_QWEN4_CTX=262144 DS_KO_GATE_ALPHA=1.0 \
DS_MAX_PROMPT_TOKENS=262144 DS_REQUEST_TIMEOUT_SECS=300 \
./target/release/ds-server --require-gpu --bind 0.0.0.0:8096 \
  --model /projects/models/fitq/Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw
```

#### Qwen4 전용 환경변수 일람

| 변수 | 기본값 | 설명 |
|---|---|---|
| `DS_QWEN4_CTX` | 가용 VRAM 자동 (`524288` / `262144` / `65536` / `16384`) | Qwen4 최대 컨텍스트 토큰 수(지정 시 자동 감지보다 최우선) |
| `DS_KV_DTYPE` | `int8` | KV 캐시 정밀도 (`int8` 기본 / `fp16` 지정 시 FP16 폴백) |
| `DS_SPEC_DECODE` | `1` *(Qwen4 기본 ON)* | DFlash2 5층 투기적 디코드 활성 (`0`/`false`/`off`로 AR M=1 강제) |
| `DS_ADAPTIVE_SPEC` | `1` *(Qwen4 기본 ON)* | 저수락 구간(산문 등) 자동 AR 전환·주기 프로브 복귀 게이트 (`0`으로 해제) |
| `DS_DRAFTER_PATH` / `--drafter-path` | 없음 | Qwen4 DFlash2 드래프터 디렉토리(`drafter.fitq` 포함). 미지정 시 AR M=1 단독 모드 |
| `DS_KO_GATE_ALPHA` | `1.0` *(`ko_gate_rank1.bin` 있을 때)* | 한국어 게이트 Rank-1 강도 (`0.0`~`2.0`, 파일 없으면 자동 `0.0`) |
| `DS_PREFIX_CACHE` | `1` *(가용 `<16 GiB` 자동 OFF)* | `116 MiB` O(1) GPU Prefix 스냅샷 캐시 + 다회차 슬라이딩 전진 (`0`으로 비활성) |
| `DS_QWEN4_CHUNK_M` | 자동 (`fp16`·가용`<21.5G` → `2048`, 그 외 `4096`) | 청크 프리필 배치 크기(스크래치 별칭으로 512K INT8에서도 `4096` 기본 수용, 여유 적을 때 `1024`/`2048`) |
| `DS_QWEN4_SPEC_LOG` | `0` | `1`이면 요청 종료마다 `[qwen4-spec]` 라운드·수락률 진단 1줄 출력 |

> **참고**: `DS_MAX_PROMPT_TOKENS`(기본 `32768`), `DS_DEFAULT_MAX_TOKENS`(기본 `8192`), `DS_DEFAULT_REASONING_EFFORT`(기본 `high`, Qwen4는 `medium` 요청을 `high`로 안전 매핑), `DS_REQUEST_TIMEOUT_SECS`(기본 `180`), `DS_MAX_BODY_MIB`(기본 `32`), `DS_CUBLAS_PATH`는 Qwen4와 Muse 공통으로 적용됩니다.

---

## Muse-Glimmer-1.5-30B — RTX 3090 24GB (1장, `290 W`) 실측 하이라이트

> 측정 환경: `NVIDIA GeForce RTX 3090 24GB` (`CUDA_VISIBLE_DEVICES=0`, `power.limit=290 W`), 모델 `Muse-Glimmer-1.5-30B-FITQ-t4` + `lmhead_svd512.bin` + 드래프터 `Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2`.  

### RTX 3090 24GB vs RTX 3060 12GB (단일 바이너리, GPU 자동 감지)

| 항목 | RTX 3090 24GB (`290 W`, `FITQ-t4`) | RTX 3060 12GB (`170 W`, `FITQ-t3`) |
|---|---:|---:|
| VRAM 점유 | `22,530 MiB` (1M 기동) | `11,053 MiB` (비전 후 `11,055 MiB`) |
| 디코드 `T=0.0` / `T=0.7` | `318.2` / `345.6 tok/s` | `193.5` / `190.3 tok/s` |
| `AR M=1` | `46.66 tok/s` | `26.44 tok/s` |
| 순수 프리필 `32K` | `3,103.4 tok/s` | `808.2 tok/s` |
| 무손실 · 비전 | `8/8 LOSSLESS` · PASS | `8/8 LOSSLESS` · `3/3 PASS` (`2.49~3.43 s`) |

**GPU 자동 감지 프로파일** (환경변수 0개, 사용자 환경변수가 항상 우선): `12G` 예산 = 총 VRAM − `512 MiB` · `16G` 예산 = 총 VRAM − `1024 MiB` · `24G+` 가용 VRAM `>= 23 GiB`면 `DS_KV_RESIDENT=524288`, 미만이면 `262144`를 자동 주입합니다. 12GB 카드는 `--tier t3`로 받은 모델을 사용합니다.

### 운영 OS · 상태 × GPU VRAM (`24GB` / `16GB` / `12GB`) 최적 기동 가이드

사람과 AI 에이전트 모두 대상 장비의 OS·실행 상태(헤드리스/Docker vs 모니터 연결·WDDM), GPU 전체 VRAM(`nvidia-smi --query-gpu=memory.total --format=csv`), 가용 VRAM(`nvidia-smi --query-gpu=memory.free --format=csv`), 호스트 RAM(`free -g`)을 확인한 뒤 아래 표에서 행을 고르세요. **사용자가 명시한 환경변수가 항상 최우선**이며, 시스템 VRAM·RAM 여유에 맞춰 유동 조정할 수 있습니다.

| GPU VRAM (`--tier`) | 운영 OS · 상태 | 호스트 RAM | `DS_MAX_CONTEXT` | `DS_KV_RESIDENT` | `DS_VRAM_BUDGET_MIB` | `DS_RAM_KV_CACHE_MIB` |
|---|---|---|---:|---:|---|---:|
| **24GB** (`--tier t4`, RTX 3090/4090 등) | Linux 헤드리스 / Docker (가용 VRAM `>= 23 GiB`) | 64GB+ | `1048576` | `524288` *(자동)* | — | `16384` |
| **24GB** (`t4`) | Linux 헤드리스 / Docker (가용 VRAM `>= 23 GiB`) | 32GB | `524288` | `524288` *(자동)* | — | `4096` |
| **24GB** (`t4`) | Windows 11 (WDDM) / Linux 데스크톱 (모니터 연결, 가용 VRAM `21~22.9 GiB`) | 32~64GB | `524288` | `262144` *(자동 폴백)* | — | `4096~8192` |
| **24GB** (`--tier t3`, RTX 3090/4090 등, **ComfyUI 등 타 GPU 프로세스 동시 운용**) | Linux 헤드리스 / Docker (`FITQ-t3` + `lmhead_svd512.bin`, `DS_EMBED_ON_HOST=1`) | 64GB+ | `131072` | `131072` | — | `16384` *(기본)* |
| **16GB** (`--tier t3`, RTX 4080 16GB/A4000 등) | Linux 헤드리스 | 32GB+ | `524288~1048576` | `65536` *(자동)* | 총−`1024` *(자동)* | `8192` |
| **16GB** (`t3`) | Windows 11 / Linux 데스크톱 (모니터 연결) | 32GB+ | `262144~524288` | `32768~65536` | 총−`1536` 권장 | — |
| **12GB** (`--tier t3`, RTX 3060 12GB/A2000/3080 Ti 12GB 등) | Linux 헤드리스 | 32GB+ | `262144~524288` | `16384` *(자동)* | 총−`512` *(자동)* | — |
| **12GB** (`t3`) | Linux / Windows 11 (16GB RAM 또는 모니터 연결·비전 병행) | 16GB | `131072~262144` | `16384` *(자동)* | Windows 모니터 연결 시 총−`1024` 권장 | `2048` |

> 12GB Linux 헤드리스는 `DS_DDTREE=0`, `DS_EMBED_ON_HOST=1`이 자동 적용됩니다. 16GB·12GB는 `DS_MAX_PROMPT_TOKENS`(기본 `32768`)을 실제 프롬프트 길이에 맞춰 함께 올려야 초장문 요청이 수락됩니다. 24GB 자동 `DS_KV_RESIDENT`는 `DS_MAX_CONTEXT`가 지정되면 그 값으로 상한이 클램프됩니다.

#### 24GB 병렬 운용 케이스 (ComfyUI 등 타 GPU 프로세스 동시 상주 · 128K, `--tier t3`)
```bash
# `python3 scripts/download_models.py --dir /projects/models/fitq --tier t3`로 받은 경우
# lmhead_svd512.bin이 `Muse-Glimmer-1.5-30B-FITQ-t3` 폴더에 자동 포함되어
# DS_DRAFT_SVD_PATH 없이도 자동 활성화됩니다.
CUDA_VISIBLE_DEVICES=0 \
DS_EMBED_ON_HOST=1 DS_MAX_CONTEXT=131072 DS_KV_RESIDENT=131072 \
DS_SPEC_DECODE=1 DS_DRAFT_SVD_HEAD=1 \
./target/release/ds-server \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t3/model.fitq \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2/drafter.fitq
```
> 기존 `Muse-Glimmer-1.5-30B-FITQ-t4` 폴더의 `lmhead_svd512.bin`을 공유할 때만 `DS_DRAFT_SVD_PATH=/projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t4/lmhead_svd512.bin`을 지정하세요.

실측 조건: RTX 3090 24GB `290 W` 단독, `Muse-Glimmer-1.5-30B-FITQ-t3` + `DFlash2-FITQ-t2`, 128K, `DS_EMBED_ON_HOST=1`, `DS_SPEC_DECODE=1`.

| 항목 | `DS_DRAFT_SVD_HEAD=0` | `DS_DRAFT_SVD_HEAD=1` |
|---|---:|---:|
| 프로세스 VRAM | `13,466 MiB` | **`13,560 MiB`** (`+94 MiB`) |
| GPU0 전체 VRAM | `13,841 MiB` | **`13,935 MiB`** (여유 `~10.6 GiB`) |
| `spark` 8종 평균 | `227.8 tok/s` | **`230.0 tok/s`** |
| 4K / 16K 프리필 | `2,741.5 / 2,615.9 tok/s` | **`2,721.8 / 2,599.0 tok/s`** |

- `AR == Spec` 3/3 100% 일치, `content` 출력 8/8 일치(추론 포함 원문 7/8, `EN-json` 1건은 동일 설정 재실행에서도 재현되는 T=0 trial 변동으로 SVD 헤드 손실 아님).
- 12GB 극한 환경은 `DS_DRAFT_SVD_HEAD=0`으로 `+0 MiB` 유지.

**자동 감지 기본값 요약** (미지정 변수만 채움):

| 등급 | `DS_VRAM_BUDGET_MIB` | `DS_MAX_CONTEXT` | `DS_KV_RESIDENT` | 기타 |
|---|---|---|---|---|
| 12G | 총 VRAM − 512 | **`262144` (256K)** — 16~32GB RAM에서 Pinned KV·Host Embed·비전 합산 OOM 방지 | `16384` | `DS_DDTREE=0`, `DS_LOW_SM=1`(저-SM), `DS_EMBED_ON_HOST=1` |
| 16G | 총 VRAM − 1024 | 미주입(기본 1M) | `65536` | `DS_EMBED_ON_HOST=1` |
| 24G+ | 없음 | 미주입(기본 1M) | 가용 VRAM `>= 23000 MiB` → **`524288` (512K)**, 미만 → **`262144` (256K)** | `DS_MAX_CONTEXT` 지정 시 상한 클램프, 사용자 `DS_KV_RESIDENT`/`DS_VRAM_BUDGET_MIB` 최우선 |

12GB에서 512K/1M이 필요하면 `DS_MAX_CONTEXT=524288` 또는 `1048576`을 직접 지정하되, 1M은 Pinned Far KV ~6.8 GiB + Host Embed 2.5 GiB + 비전 3.7 GiB가 RAM에 상주하므로 32GB+ RAM에서만 권장합니다. 아래 12GB 실측은 128K 기동 기준입니다.

**정확도 우선 옵션 안내**

- `DS_FA2_SPARSE_TOPK=0`(장문 전부 읽기, 100% Dense) 사용 시 **반드시 `DS_KV_RESIDENT` ≥ 예상 프롬프트 길이**를 유지하세요. 24GB 자동 `512K`/`256K`로 별도 KV 설정 없이 90K+ 질의가 고속 처리됩니다(프롬프트 길이에 맞춰 `DS_MAX_PROMPT_TOKENS` 상향 필요; 기본 `32768`).
- 반복 동일 문서의 중간 내용을 바꿔 연속 질의할 때 엄격 무손실이 필요하면 `DS_BLOCK_KV=0`을 지정하세요(블록 KV 조립은 문맥이 달라진 블록을 재사용하는 근사 설계).
- `DS_EOM_GUARD=1`(기본 ON)은 `to=self`/`to=commentary` 직후 `<|eot|>`를 `<|eom|>`으로 바꿔 같은 요청 안에서 이어 생성합니다(`0`으로 해제).

### 📊 공식 벤치마크 보고서

| 형식 | 링크 |
|---|---|
| **시각화 장표** (HTML, PNG 저장 지원) | [`docs/BENCHMARK_REPORT_2026-12-23.html`](docs/BENCHMARK_REPORT_2026-12-23.html) |
| **상세 마크다운 보고서** (수치 원본) | [`docs/BENCHMARK_REPORT_2026-12-23.md`](docs/BENCHMARK_REPORT_2026-12-23.md) |

### 프리필 측정 방식 3종 비교

| 구분 | 캐시 | 무엇을 계산하나 | 용도 |
|---|---|---|---|
| **순수 전체 정독** (`DS_SELECTIVE_PREFILL=0`) | 없음 | 모든 토큰 전량 | 엔진 기본 성능·정확도 기준선 |
| **트랙 ① 캐시 재조립** (`DS_BLOCK_KV=1`) | 있음 | 캐시된 블록 KV 조립 + 끝 2,048토큰 보정 | 문서 순서·앞머리가 바뀌는 반복 질의 |
| **트랙 ② 콜드 1M 선별 QA** (`DS_SELECTIVE_PREFILL=1`) | 없음 | 질문 관련 ≤16,384토큰만 | 처음 보는 초장문 대상 질의응답 |

> 트랙 ②의 `170K tok/s`는 선별 계산 후 환산한 **체감 실효 속도**이며, 순수 프리필 속도(`~3K tok/s`)와 직접 비교할 수 없습니다.

### 1. 순수 콜드 프리필 (`DS_SELECTIVE_PREFILL=0`, 100% 전체 정독)

> `4K / 16K / 32K`는 `DS_PREFIX_CACHE=0` 완전 콜드 1-Shot(Best-of-3), `128K ~ 1M`은 각 구간 **신규(미계산) 토큰만 전량 계산**해 `누적 신규 토큰 ÷ 누적 프리필 시간`으로 산출한 순수 콜드 속도입니다.

| 구간 | 컨텍스트 계층 | 누적 속도 | 구간(밴드) 속도 | 소요 시간 |
|---|---|---:|---:|---:|
| **4K** (`4,106` tok) | Near VRAM | **`2,902.8 tok/s`** | `2,902.8 tok/s` | `1.41 s` |
| **16K** (`15,878` tok) | Near VRAM | **`3,076.6 tok/s`** | `3,076.6 tok/s` | `5.16 s` |
| **32K** (`30,738` tok) | Near VRAM | **`3,103.4 tok/s`** | `3,103.4 tok/s` | **`9.90 s`** |
| **128K** (`127,585` tok) | Near VRAM | **`3,040.3 tok/s`** | `3,056.5 tok/s` | `40.21 s` |
| **256K** (`255,135` tok) | Near VRAM | **`3,030.2 tok/s`** | `3,020.6 tok/s` | `82.44 s` |
| **512K** (`508,917` tok) | **512K Full-VRAM (`22.5 GiB`)** | **`3,013.0 tok/s`** | `2,996.3 tok/s` | `167.14 s` |
| **1M** (`989,249` tok) | **512K VRAM + 512K Zero-Copy Pinned** | **`2,508.7 tok/s`** | `1,966.8 tok/s` | `392.22 s` |

### 2. 비(非)-행렬곱 가속 모드 (장문·재조합 실사용 TTFT 혁신)

| 모드 | 캐시 여부 | 테스트 조건 | 프리필 / 총 응답 | **실효 속도** | 정확성 |
|---|---|---|---:|---:|---|
| **트랙 ① 블록 KV 실조립** (`DS_BLOCK_KV=1`) | 캐시 재조립 | `90K` 문서 순서 역전(`A+B+C → C+A+B`, Prefix LCP=0) | **`2.205 s`** (`87,040` tok 행렬곱 0회) | **`40,828.5 tok/s`** | 콜드 전량 재계산과 **100% 동일** |
| **트랙 ② 질문-우선 선별** (`DS_SELECTIVE_PREFILL=1`) | **완전 콜드 (`0%`)** | **생전 처음 보는 `1M`** (`989K` tok) 3-Needle 질의 (`VRAM 19.3 GiB`) | **`5.29 s`** / **`wall 5.70–5.82 s`** | **`170K–173.4K tok/s`** | **4/4 (100%) PASS** |

### 3. 디코드 & 무손실 게이트 (`AR M=1` 대비 `direct 8/8 · cross 8/8 LOSSLESS`)

| 항목 | 속도 (`tok/s`) | 라운드 시간 (`ms/rnd`) | 비고 |
|---|---:|---:|---|
| **단문 `sparkDash 8종` (`T=0.0` / `T=0.7`)** | **`318.2` / `345.6 tok/s`** *(최대 `618 tok/s`)* | `25.96` / `26.32 ms` | `U+FFFD = 0`, `AR M=1` 대비 **`8/8 LOSSLESS`** |
| **순수 AR (`M=1`, `DS_SPEC_DECODE=0`)** | `46.66 tok/s` | `21.30 ms` | 무손실 기준선 |
| **`1M` (`989K` ctx) 장문 디코드 (`128` tok)** | **`135.1 tok/s`** | **`37.9 ms`** | 64-CTA 병렬 스크리닝 + 1-Shot VRAM 스테이징 + Top-K `±1` 인접 블록 확장 |
| **`1M` 45-토큰 질문 델타 프리필 (ALL-3)** | — | **`116.0 ms`** (`wall 0.840 s`) | `ORION-10001, LYRA-50002, DRACO-95003` **3/3 정확 회수** (EARLY/MID/LATE 단일 질의 포함 `4/4 ALL PASS`) |

---

## 핵심 아키텍처

- **FITQ-only `sm_86` 커널 엔진**: 4-bit Hadamard 회전 가중치(`.fitq`) 전용. 9개 cubin / 132함수 전원 `spill 0 B`.
- **1-Pass 프리필 융합 파이프라인**:
  - `QGKV` 1-Shot GEMM → `fitq_i32_qgkv_prep_append_kernel` (H128 역회전 + Q/K RMSNorm + NeoX RoPE + INT8 KV Append 단일 패스)
  - `Gate`+`Up` `c_i32` 직결 `fitq_i32_swiglu_down_quant_kernel` (SwiGLU + FHT512 + INT8 양자화 단일 패스)
  - `O`/`Down` `c_i32` 직결 `fitq_i32_postnorm_rmsnorm_quant_kernel` (역회전 + PostNorm + Residual + 다음 RMSNorm + FHT + INT8 양자화 단일 패스)
- **2-Level Tensor-Core Exact-Bound Block-Sparse Global FA2**: 64-토큰 블록별 `(K_mid, K_rad)` 상한 색인을 VRAM(`110.5 MiB` @ 1M)에 상주시켜 `mma.sync.m16n8k32.s8`로 스크리닝 → `32K→512K` 프리필 속도 `3,000+ tok/s` 평탄 유지.
- **1M Zero-Copy Pinned + 64-CTA 스크리닝 + 1-Shot VRAM 스테이징**: `512K` Near VRAM + `512K` Zero-Copy Pinned RAM으로 RTX 3090 24GB 단 1장(`22.5 GiB`)에서 1M 컨텍스트 수용. 디코드 시 64-CTA 병렬 스크리닝 + 선별 블록 1회 VRAM 스테이징으로 `1M` 디코드 **`34.9 ms/rnd (152.5 tok/s)`** 달성.
- **DFlash2 동적 트리 투기 디코딩 (`DDTree`) + SVD Draft LM-Head**: `T=0.0↔T=0.7` 교차 스트레스 후 `AR M=1` 대비 **`8/8 LOSSLESS`**.
- **Zero-VRAM Vision (3.84 GB 50층 ViT → 상주 VRAM `+0~8 MiB`)**: `Muse-Glimmer-1.5-30B` 50층 ViT + 3층 프로젝터(`1.92 B`, `BF16 3.84 GB`, `vision.safetensors` 809텐서)를 **Host RAM에 상주**시키고, 이미지 요청 시에만 기존 LLM 프리필 스크래치를 재활용해 **On-Demand 스트리밍**. 1M 기동 시 GPU0 `22,530 ~ 22,538 MiB`(기존 `22,530 MiB` 대비 `3,840 MiB`의 **99.8% 절감**). OpenAI `image_url`(base64, PNG/JPEG/WebP/BMP) 지원, 1장 인코딩 `~0.44 s`, HF 골든 코사인 `1.000000`, 신규 10커널 `spill 0 B`, 텍스트 회귀 없음(`8/8 LOSSLESS`).
- **멀티 계층 KV 메모리**: 1-슬롯 VRAM Prefix Cache + 16 GiB Host RAM 멀티-슬롯 LRU(`ram_kv_cache`) + **NoPE 4,096-토큰 동적 블록 KV 실조립(`block_kv_store`)** + **질문-우선 선별 프리필(`selective_prefill`)**.

---

## 저장소 구성

| 경로 | 역할 |
|---|---|
| `crates/ds-core` | 공통 타입, `.fitq` 로더, 고속 Zero-Alloc BPE 토크나이저, 샘플러, Lego-KV 플래너 |
| `crates/ds-cuda` | 오프라인 `nvcc -arch=sm_86` cubin 빌드, CUDA Driver 래퍼, GPU 실행기·CUDA Graph |
| `crates/ds-models` | Muse Glimmer & Qwen4-35B-A3B 실행기, Host RAM KV 캐시, 동적 블록 KV 조립(`block_kv_store`), 질문-우선 선별(`selective_prefill`), Qwen4 O(1) GPU Prefix 캐시 |
| `crates/ds-server` | axum HTTP/SSE 서버(`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/health`, `/metrics`), `FITQ` 헤더 자동 분기, 내장 한국어 UI |
| `kernels/sm86` | `sm_86` CUDA/PTX 커널 **14종** (`Muse` 9종 + `Qwen4` 5종: `qwen4_fitq_sm86`, `qwen4_layers_sm86`, `qwen4_prefill_sm86`, `qwen4_dflash2_sm86`, `qwen4_qsa_sm86` — 384함수 전원 `spill 0 B`) |
| `scripts` | cubin 빌드(`build_sm86_cubins.sh`), 6대 축·SpeedBench 종합 평가 스위트(`scripts/eval/`), 벤치·변환 보조 스크립트 |
| `scripts/download_models.py` | 모델·드래프터·SVD 헤드·비전 원클릭 다운로더 (표준 라이브러리만 사용) |
| `docs` | 벤치마크 보고서(`.md`/`.html`), 초기 설계안(`DESIGN_SPEC.md`, 이력 문서), FITQ 설계 노트 |
| `ui` | 내장 한국어 웹 UI |
| `vision.rs` · `vision_input.rs` · `vision_sm86.cu` | Zero-VRAM 비전: Host RAM 가중치 스트리밍 실행기 · 이미지 디코드/Lanczos3 전처리 · `sm_86` 비전 10커널(`vision_sm86.cubin`) |

---

## 모델·비전·SVD 헤드 다운로드

```bash
python3 scripts/download_models.py --dir /projects/models/fitq             # 24GB (t4, 기본)
python3 scripts/download_models.py --dir /projects/models/fitq --tier t3   # 12GB (FITQ-t3, model.fitq 12.81 GB)
# 공통 옵션: --no-vision / --no-drafter / --dry-run
```

외부 패키지 없이 동작하며, 기존 파일은 크기·해시가 맞으면 건너뛰고 중단된 다운로드는 이어받는다.

| 파일 | 출처 | 검증 |
|---|---|---|
| `model.fitq` (타깃) | [HF `…-FITQ-t4`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-t4) (`--tier t3`: [`…-FITQ-t3`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-t3)) | 동봉 `model.fitq.sha256` |
| `drafter.fitq` | [HF `pora1245/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2) | 동봉 `drafter.fitq.sha256` |
| `lmhead_svd512.bin` (97,754,688 B) | [Release v2.0.0](https://github.com/Felix-lee86/DS_SM86/releases/tag/v2.0.0) | `857b96d478b79ecb1078db70834ccd06775cc06c46d247d92ea387a8c40f8298` |
| `vision.safetensors` (3.58 GiB) | HF `meta-models/Muse-Glimmer-1.5-30B` 의 `model-00012-of-00012.safetensors` 에서 비전 텐서 809개만 추출 | `f20caf48080d2466f715501cab9b5811d709002c9f9bc72d7f2ed63d97c3406d` |

---

## Quick Start

### 빌드 (Linux + CUDA Toolkit 12.x + Rust)

```bash
# 1) sm_86 커널 14종 cubin 빌드 및 SASS 감사 (build/sm86-cubins/sass_audit.tsv)
bash scripts/build_sm86_cubins.sh

# 2) 테스트 (464 PASS) 및 릴리스 빌드
cargo test --workspace --offline
cargo build --release --offline -p ds-server
```

### Windows 네이티브 빌드 (MSVC x64)

**필수 환경**: Windows 10/11 x64 · Visual Studio Build Tools(MSVC x64, `x86_64-pc-windows-msvc`) · Rust stable · NVIDIA 드라이버(`nvcuda.dll`) · RTX 30 시리즈(`sm_86`).

cubin 준비는 **둘 중 하나**:

1. **NVCC 직접 빌드** — CUDA Toolkit 12.x 설치 후 `nvcc`가 PATH에 있으면 `cargo build`가 `kernels/sm86/*.cu`를 자동 컴파일합니다.
2. **사전 컴파일 cubin(NVCC 없이)** — Linux 등에서 `bash scripts/build_sm86_cubins.sh`로 만든 `<stem>.cubin` 전체(`kernels/sm86/*.cu` 대응 9종)를 한 디렉터리에 두고 `DS_CUBIN_DIR`로 지정합니다. 하나라도 누락/빈 파일이면 **누락 목록을 출력하며 빌드가 실패**합니다. 통과한 cubin은 바이너리에 내장(`include_bytes!`)되어 실행 시 외부 경로가 필요 없습니다.

> NVCC도 `DS_CUBIN_DIR`도 없으면 mock 빌드(`cargo check`/테스트 전용, GPU 실행 불가)로 통과하며 경고에 `DS_CUBIN_DIR` 사용법이 출력됩니다.

```powershell
# (A) NVCC 사용
cargo build --release -p ds-server

# (B) 사전 컴파일 cubin 사용
$env:DS_CUBIN_DIR = "C:\ds\cubins"
cargo build --release -p ds-server
```

**런타임 DLL**: `nvcuda.dll`(NVIDIA 드라이버) + cuBLAS 12 — `cublas64_12.dll`, `cublasLt64_12.dll`(CUDA 12.x `bin` 또는 실행 파일 옆)이 PATH/실행 디렉터리에서 로드 가능해야 합니다.

**실행(GPU 필수)** — GPU 초기화/가중치 적재 실패 시 `cpu_sim`으로 조용히 폴백하지 않고 원인을 출력한 뒤 `exit 1` 합니다.

```powershell
.\target\release\ds-server.exe --require-gpu --model-path C:\models\muse.fitq --bind 127.0.0.1:8096
# 또는 환경변수: $env:DS_REQUIRE_GPU = "1"   (1/true/on)
```

**빌드·기동 후 `/health` 확인 항목**

| 필드 | 정상 값 | 의미 |
|---|---|---|
| `model_kind` | `Qwen4` / `Muse` | `model.fitq` 헤더 `"model_type"` 기반 자동 판별 결과 |
| `backend` | `cuda_sm86` | `cpu_sim`이면 GPU 미사용(폴백) |
| `weights_loaded` | `true` | FITQ 가중치 VRAM 적재 여부 |
| `ready` | `true` | 실모델 적재 실패 시 `false`(HTTP 503, `status:"degraded"`) |
| `ctx` / `kv_dtype` | 예: `524288` / `int8` (Qwen4), `1048576` / `fp16` (Muse) | 실제 할당된 컨텍스트 길이 및 KV 정밀도 |
| `spec_decode` / `prefix_cache` | `true` | 투기적 디코드(DFlash2) 및 GPU Prefix 캐시 활성 여부 |
| `cublas` / `draft_svd` | `true` | cuBLAS 프리필 가속 / 드래프터 준비 상태 |
| `gpu_name` | 예: `NVIDIA GeForce RTX 3090` | CUDA 드라이버로 조회(실패 시 `null`) |
| `gpu_error` | `null` | 초기화/적재 실패 원문 |
| `vram_total_bytes` / `vram_used_bytes` | 실측 | 장치 전체 총량/사용량(엔진 가중치는 `vram_weights_bytes`) |

### 실행 예시 (목적별 3가지 프로필)

#### ① 표준 512K~1M 풀 컨텍스트 모드 (`512K` VRAM + `512K` Zero-Copy Pinned RAM, `22.5 GiB` VRAM)
```bash
CUDA_VISIBLE_DEVICES=0 \
DS_SPEC_DECODE=1 DS_DDTREE=1 DS_ADAPTIVE_SPEC=0 DS_DRAFT_SVD_HEAD=1 \
DS_MAX_CONTEXT=1048576 DS_KV_RESIDENT=524288 DS_MAX_PROMPT_TOKENS=1048576 \
DS_RAM_KV_CACHE_MIB=16384 DS_BLOCK_KV=1 DS_MAX_BODY_MIB=64 \
./target/release/ds-server \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t4/model.fitq \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2/drafter.fitq
```

#### ② 초고속 완전 콜드 1M 질의응답 모드 (`DS_SELECTIVE_PREFILL=1`, `19.3 GiB` VRAM, 1M `< 6초`)
```bash
CUDA_VISIBLE_DEVICES=0 \
DS_SPEC_DECODE=1 DS_DDTREE=1 DS_ADAPTIVE_SPEC=0 DS_DRAFT_SVD_HEAD=1 \
DS_SELECTIVE_PREFILL=1 DS_SELECTIVE_BUDGET_TOKENS=16384 \
DS_MAX_CONTEXT=65536 DS_KV_RESIDENT=65536 DS_MAX_PROMPT_TOKENS=1048576 DS_MAX_BODY_MIB=64 \
./target/release/ds-server \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t4/model.fitq \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2/drafter.fitq
```

---

## 주요 환경변수

| 변수 | 기본값 | 설명 |
|---|---|---|
| `DS_REQUIRE_GPU` / `--require-gpu` | `0` | `1`/`true`/`on`이면 GPU 초기화·가중치 적재 실패 시 `cpu_sim` 폴백 없이 즉시 종료 |
| `DS_CUBIN_DIR` | 없음 | **빌드 시** NVCC 없이 사용할 사전 컴파일 `<stem>.cubin` 디렉터리(누락 시 빌드 실패) |
| `DS_CUBLAS_PATH` | 자동 탐색 | **런타임** cuBLAS 라이브러리 절대 경로 최우선 지정(예: `/usr/local/cuda/lib64/libcublas.so.12`); 미지정 시 표준 CUDA 경로·`CUDA_HOME`/`CUDA_PATH` 자동 탐색 |
| `DS_MAX_CONTEXT` | `1048576` | 최대 논리 컨텍스트 토큰 수 (최대 1M) |
| `DS_KV_RESIDENT` | 자동 (`24G`: `524288`/`262144`, `16G`: `65536`, `12G`: `16384`; 미탑재 시 `32768`) | VRAM 상주 Near KV 토큰 수 (RTX 3090에서 최대 `524288`). GPU 자동 감지가 미지정 시 주입하며 사용자 값이 최우선 |
| `DS_MAX_PROMPT_TOKENS` | `32768` | 서버가 수락할 최대 프롬프트 토큰 수 |
| `DS_DEFAULT_MAX_TOKENS` | `8192` | 요청에 출력 토큰 한도가 없을 때 적용 |
| `DS_DEFAULT_REASONING_EFFORT` | `high` | 요청에 추론 강도가 없을 때 적용 |
| `DS_MAX_BODY_MIB` | `32` | HTTP 요청 최대 본문 크기(MiB, 1M 입력 시 `64` 권장) |
| `DS_SPEC_DECODE` / `DS_DDTREE` | `0` / `1` | DFlash2 동적 트리 투기 디코딩 활성 (`1`) |
| `DS_DRAFT_SVD_HEAD` | `1`(파일 있으면 자동) | SVD 드래프터 LM-Head. 모델 폴더의 `lmhead_svd512.bin`(없으면 `384`)을 적재하며 `0`이면 끈다. `FITQ-t4`(`plain8`)뿐 아니라 `FITQ-t3`(`t4` LM-Head)도 지원하며 VRAM `+93.2 MiB`(12GB 극한 환경은 `0`으로 `+0 MiB` 유지 가능). **`DS_SPEC_DECODE=1`인데 파일이 없으면 기동 로그에 `[fitq-svd] 경고:`가 나오고 `/health`의 `draft_svd`가 `false`**(한국어 디코드 `~125 → ~70 tok/s`) |
| `DS_EOM_GUARD` | `1` | Glimmer 형식 가드. `to=self`/`to=commentary` 메시지 직후의 `<|eot|>`(학습 형식에 없는 턴 종료)를 `<|eom|>`으로 바꿔 같은 요청 안에서 이어 생성한다(`0`이면 끔, A/B 측정용). 한 요청당 최대 8회 |
| `DS_DEBUG_RAW_TOKENS` | `0` | `1`이면 요청마다 확정 토큰 ID 전량과 구조 토큰 포함 원문을 stderr에 `[raw-out]` 한 줄로 남긴다(진단용) |
| `DS_FA2_SPARSE_TOPK` | `64` | Global NoPE Exact-Bound Sparse 프리필 Top-K 블록 수 (`0`이면 100% Dense) — **`0`이고 프롬프트가 `DS_KV_RESIDENT`를 넘으면 Far KV를 PCIe로 전량 읽어 프리필이 급락(64K `~891 tok/s`)하고 90K는 기본 요청 타임아웃(180s)을 넘길 수 있음**(기동 시 `[far-prefill] 경고:` 출력). 장문 Dense 정독은 `DS_KV_RESIDENT`를 프롬프트 길이 이상으로 유지하세요(24GB는 자동 `262144`/`524288`) |
| `DS_FA2_RAD_ALPHA` | `0.25` | 프리필 스파스 스크리닝의 `\|q\|·K_rad` 가중치(0.0..=2.0); 헤드별 Top-K 라운드로빈 합집합 선택 |
| `DS_NEAR_SPARSE` | `1` | Near VRAM 직접 희소 디코딩 활성화; `DS_FA2_SPARSE_TOPK=0`인 완전 Dense 프리필과 독립 동작 |
| `DS_DECODE_SPARSE_TOPK` / `DS_DECODE_RAD_ALPHA` | `160` / `0.25` | 1M Far 오프로딩 디코드 Per-Head Fair Top-K 및 `K_rad` 가중치 |
| `DS_PREFIX_CACHE` | `1` | 1-슬롯 VRAM Prefix Caching (`0` 비활성) |
| `DS_RAM_KV_CACHE_MIB` | `16384` | 멀티-슬롯 Host RAM LRU KV 캐시 예산(MiB) |
| `DS_BLOCK_KV` / `DS_BLOCK_KV_RAM_MIB` | `1` / `16384` | 트랙 ① `NoPE + SWA` 동적 블록 KV 실조립 활성 및 RAM 예산(MiB) |
| `DS_SELECTIVE_PREFILL` / `DS_SELECTIVE_BUDGET_TOKENS` | `0` / `16384` | 트랙 ② 완전 콜드 질문-우선 선별 프리필 활성 및 예산 토큰 수 |
| `DS_REQUEST_TIMEOUT_SECS` | `180` | 요청 타임아웃(초, 1M 풀 프리필 시 `600`+ 권장) |
| `DS_VISION_PATH` | 자동 감지 | 비전 가중치 경로 (미지정 시 모델 폴더의 `vision.safetensors` 자동 감지) |
| `DS_VISION_MAX_TOKENS` | `1024` | 이미지 1장당 최대 비전 토큰 수 (최대 `4096`); 24GB 모드는 활성화 스크래치 수용 한도로 자동 제한 |
| `DS_VISION_NORM` | `half` | 이미지 정규화 (`half` = mean/std `0.5/0.5`) |

### 이미지 입력 예시 (OpenAI 호환)

```bash
curl http://localhost:8096/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":[
    {"type":"text","text":"이 이미지의 글자를 읽어줘."},
    {"type":"image_url","image_url":{"url":"data:image/png;base64,<BASE64>"}}]}],
  "temperature":0.0}'
```
