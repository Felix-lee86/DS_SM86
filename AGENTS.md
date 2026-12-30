# AGENTS.md — DS_SM86(돌쇠엔진 `v3.3.0`) AI 에이전트 원스톱 가이드

> 이 파일은 AI 에이전트용 **단일 진실원천**이다. 순서대로 따르면 빌드 → 모델 다운로드 → 기동 → 검증까지 끝난다. 사용자가 명시한 환경변수는 항상 자동 감지값보다 최우선이다. 상세·수치 원본은 [`README.md`](README.md), [`docs/USER_CASES.md`](docs/USER_CASES.md), [`docs/CONCURRENCY_GUIDE.md`](docs/CONCURRENCY_GUIDE.md).

## 0. 사전 확인 (대상 장비)
```bash
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv   # GPU 종류·VRAM (sm_86: RTX 30 시리즈)
free -g                                                               # 호스트 RAM (Far KV·PLE 상주에 필요)
```
- 엔진은 **`sm_86` 전용**(RTX 3060/3070/3080/3090, A-시리즈 등). GPU 실패 시 `cpu_sim`으로 조용히 폴백하지 않도록 항상 `--require-gpu`(또는 `DS_REQUIRE_GPU=1`)를 쓴다.

## 1. 빌드
| 환경 | 명령 |
|---|---|
| **Linux** (CUDA 12.x + Rust) | `bash scripts/build_sm86_cubins.sh` → `cargo build --release -p ds-server` (테스트: `cargo test --workspace`, 고유 763 PASS) |
| **Windows** (MSVC x64) | CUDA 12.x 설치(`nvcc` PATH) 후 `cargo build --release -p ds-server`, 또는 Linux에서 만든 cubin 폴더를 `DS_CUBIN_DIR`로 지정(누락 시 빌드 실패). 런타임에 `cublas64_12.dll`·`cublasLt64_12.dll` 필요 |
| **비-Linux 공통** | PR #4(`845dd21`)로 Linux 전용 `hy41_exec` 헬퍼가 게이팅됨 → macOS/Windows에서도 빌드 통과(Hy4.1 실행은 Linux 전용) |
- NVCC도 `DS_CUBIN_DIR`도 없으면 **mock 빌드**(`cargo check`/테스트용, GPU 실행 불가)가 된다. 실서빙 바이너리로 쓰지 말 것.
- **v3.3.0 통합 PR** (`@jamessmhong-droid`): #4 비-Linux 빌드 · #9 `/health` Host RAM + SM 기반 Split-K · #7 Anthropic `/v1/messages`·OpenAI `/v1/responses` · #8 JSON Schema 제약 디코딩(`json_grammar.rs`) · #5 프리필·디코드 취소/클라이언트 단절 전파.

## 2. 모델 · 드래프터 (HuggingFace 전수표)
| 모델 | VRAM · 컨텍스트 | 링크 |
|---|---|---|
| `Muse-Glimmer-1.5-30B-FITQ2-3.8bpw` | 24GB 1M / 16GB 1M | https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw |
| `Muse-Glimmer-1.5-30B-FITQ2-2.45bpw` | 12GB 256K 원클릭 | https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw |
| `Muse DFlash2 드래프터 t2` (권장, 817 MiB) | Muse 공용 | https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2 (미러, 원출처 `pora1245` HDLab Lightning) |
| `Muse DFlash2 드래프터 t4` (Exact BF16, 1.44 GiB, `v3.3.0` 직접 지원) | Muse `plain8`/`t4` 헤드 | https://huggingface.co/bobmaster/Muse-Glimmer-1.5-30B-DFlash2-FITQ |
| `Qwen4-35B-A3B-FITQ2-3.75bpw` | 24GB 384K | https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-3.75bpw |
| `Qwen4-35B-A3B-FITQ2-1.75bpw` | 12GB 256K | https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-1.75bpw |
| `Qwen4 DFlash2 드래프터 8.00bpw` (499 MiB) | Qwen4 공용 | https://huggingface.co/Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake |
| `Hy4.1-flash-FITQ2-3.05bpw` | 24GB + 128GB RAM + NVMe, 235B MoE 128K 자동 | (HF 공개 레포, 로컬 경로 `/projects/models/fitq2/Hy4.1-flash-FITQ2-3.05bpw`) |
- 다운로드 후 `fitq_manifest.json`(FITQ 2.0) 또는 `model.fitq`(FITQ 1.0) 존재와 SHA-256을 확인한다. 서버는 `model.fitq` 헤더 `model_type`으로 Muse/Qwen4를 자동 분기(`--model-kind`는 보통 불필요).

## 3. 실행 명령 템플릿 (`--model-path` · `--drafter-path` · `--require-gpu` 통일)
공통 접두: `./target/release/ds-server --require-gpu --bind 0.0.0.0:8096 --model-path <M> [--drafter-path <D>]` (Windows는 `.\target\release\ds-server.exe`). `M`=`/projects/models/fitq2/<모델명>`, `D`=`/projects/models/fitq/<드래프터명>`.

| 용도 | 환경변수 | `<M>` / `<D>` · 기대 VRAM |
|---|---|---|
| **12GB Muse 2.45bpw 원클릭** | **없음(0개)** — `--drafter-path`만으로 Spec+SVD512 자동 ON, `DS_G12_AUTO_FIT`가 1024행·Near 32K 산정 | `Muse-…-FITQ2-2.45bpw` / `…DFlash2-FITQ-t2` · **10.35 GiB**, 256K |
| **12GB Qwen4 1.75bpw** | `DS_VRAM_BUDGET_MIB=11776` (컨텍스트 자동 256K) | `Qwen4-…-FITQ2-1.75bpw` / `Qwen4-…-DFlash2-FITQ-8.00bpw` · **11.39 GiB** |
| **16GB Muse 3.8bpw** | `DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024 DS_KV_RESIDENT=65536` | `Muse-…-FITQ2-3.8bpw` / `…t2` · **14.96 GiB**, 기본 1M |
| **24GB Muse 3.8bpw** | `DS_SPEC_DECODE=1` (장문 요청 시 `DS_MAX_BODY_MIB=64`) | 위와 동일 모델 · 약 21.6 GiB, 1M |
| **24GB Qwen4 3.75bpw** | `DS_SPEC_DECODE=1` | `Qwen4-…-FITQ2-3.75bpw` / `…8.00bpw` · 20.9~22.4 GiB, 256K 자동·384K |
| **24GB Hy4.1 3.05bpw** | `DS_MAX_BODY_MIB=64` (나머지는 `hy41_hw_profile` 자동) | `Hy4.1-flash-FITQ2-3.05bpw` (드래프터 불필요) · 22.72 GiB, 128K |
| **4슬롯 동시성** | `DS_MAX_RUNNING=1..4` (기본 1) · 능동 Far Pinned RAM(`DS_KV_FAR_RAM=1` 기본, 1M×4) · `DS_SHARED_PREFIX_MIB=512` · `DS_UNIFIED_STEP_ROWS=64`(Muse) | Muse 3.8bpw / Qwen4 3.75bpw, 24GB + 128GB RAM 기준 |
| **2장 PP** | `CUDA_VISIBLE_DEVICES=0,1 DS_PP_DEVICES=0,1 DS_PP_SPLIT=auto DS_MAX_RUNNING=1` | Muse·Qwen4 **FITQ2** 한정. Muse 36/16층 `12.5+6.8 GiB`, Qwen4 28/12층 `11.5+5.3 GiB` |

예시(12GB 원클릭): `./target/release/ds-server --require-gpu --bind 0.0.0.0:8096 --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2`

## 4. 필수 환경변수 규칙
| 변수 | 규칙 |
|---|---|
| `DS_REQUIRE_GPU` | `1`/`true`/`on` = GPU 실패 시 즉시 `exit 1` (`--require-gpu`와 동일, 항상 켠다) |
| `DS_CUBLAS_PATH` | cuBLAS 절대경로 최우선 지정. 미지정 시 표준 CUDA 경로·`CUDA_HOME`/`CUDA_PATH` 자동 탐색 |
| `DS_G12_AUTO_FIT` | 12GB 자동 산정(`rows,near`). `0`이면 기존 고정값 복귀 |
| `DS_MAX_PROMPT_TOKENS` | `serving_context_cap()`이 엔진 컨텍스트 상한으로 자동 정합(상한 초과 값은 상한으로 제한). `32768`은 모델 미적재 시 폴백뿐 |
| `DS_SPEC_DECODE` | 드래프터 지정 시 자동 `1`. **PP이거나 `0`/`false`/`off` 명시 시 제외** |
| `DS_PP_DEVICES` / `DS_PP_SPLIT` | 2장 PP. `DS_PP_SPLIT`은 `auto` 또는 `1 <= n < 전체 층` 정수 |
| `DS_MAX_RUNNING` | 동시 슬롯 `1..4`. PP에서는 반드시 `1` |
| `DS_KV_FAR_RAM` | 기본 `1`(Pinned RAM Far KV). `0`이면 VRAM 전용 |
| `DS_SHARED_PREFIX_MIB` | 다중 슬롯 공유 Prefix 예산, 기본 `512`(`0`이면 끔) |

## 5. `/health` 필수 검증 (`curl -s http://127.0.0.1:8096/health`)
| 필드 | 정상 기준 |
|---|---|
| `ready` | `true` (`false`면 HTTP 503 `degraded` — `gpu_error` 원문 확인) |
| `cublas` | **`true`** (`false`면 프리필 약 4배 저하) |
| `spec_decode` | 드래프터 지정 시 `true` (PP·명시 `0`이면 `false`가 정상) |
| `draft_svd` | Spec 사용 시 `true` (`lmhead_svd512.bin` 로드 여부) |
| `near_cap` | 실제 Near VRAM 토큰 수(Muse만, Qwen4는 `null`). 12GB 원클릭은 `32768`대 |
| `ctx` | 실제 컨텍스트(예: 12GB Muse `262144`, 24GB Muse `1048576`) |
| `pp` | 단일 GPU는 `null`, PP는 분할·층 수 객체 |
| `watchdog.total` | **`0`** (치명 오류 없음) |
- 추가: `backend == "cuda_sm86"`(`cpu_sim`이면 폴백), `weights_loaded == true`, `model_kind`가 의도한 모델과 일치.
- 스모크: 짧은 `/v1/chat/completions` 1회 + 15K 콜드 프리필 `>= 2,500 tok/s`(24GB 기준).

## 6. 자주 하는 실수 방지 체크리스트
- [ ] **`cublas: false`** → 프리필 `~3,100 → ~736 tok/s`(4배 저하). `DS_CUBLAS_PATH`/`LD_LIBRARY_PATH` 지정 후 재기동.
- [ ] **PP에서 `DS_MAX_RUNNING>=2`**, 또는 FITQ1 모델로 PP → 거부된다. PP는 FITQ2 + `DS_MAX_RUNNING=1`.
- [ ] **`lmhead_svd512.bin`은 `plain8`/`t4` 헤드 전용**이다. `fq6` 헤드 모델에는 필요 없다(없다고 경고로 오인 금지).
- [ ] **Windows WDDM**은 가용 VRAM이 작아 `ctx`·Near가 자동 하향된다(OOM 방지). `/health`의 실제 `ctx`로 확인.
- [ ] **`DS_FA2_SPARSE_TOPK=0`(100% Dense)** + 장문은 `DS_KV_RESIDENT >= 프롬프트 길이`를 유지(아니면 Far 전량 PCIe 읽기로 프리필 급락·90K 타임아웃).
- [ ] 장문 입력은 `DS_MAX_BODY_MIB=64`(1M은 이상)·`DS_REQUEST_TIMEOUT_SECS` 상향.
- [ ] 12GB·16GB에서 호스트 RAM이 작으면 `DS_MAX_CONTEXT`로 축소(Far KV·Host Embed·비전이 RAM에 상주).

## 7. 문서 지도
`README.md`(전체 벤치·이력) · `docs/USER_CASES.md`(케이스별 기동) · `docs/CONCURRENCY_GUIDE.md`(1..4슬롯) · `docs/RELEASE_QA_v3.3.0.md`(릴리스 Q&A) · `CHANGELOG.md`(변경 이력).
