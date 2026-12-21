# DS_SM86 — NVIDIA Ampere `sm_86` 전용 Rust + PTX LLM 추론 엔진

RTX 3090 24GB(`sm_86`) 단독 추론을 목표로 하는 Rust + PTX 기반 LLM 추론 엔진입니다.
CUDA 커널을 오프라인 `.cubin`으로 빌드해 단일 바이너리(`ds-server`)에 내장하며,
Python 런타임이나 외부 CDN 없이 추론·HTTP/SSE 서빙·내장 UI를 제공합니다.

## 주요 기능

- **NVFP4 가중치 추론**: 256-entry Shared LUT 기반 `sm_86` NVFP4 GEMV/GEMM과
  `M=16` `mma.sync` 융합 검증 커널.
- **2-Stream W8A8 `cuBLASLt` Prefill**: NVFP4→INT8 변환과 `cuBLASLt` GEMM을
  두 스트림으로 겹치고, 2단계 잔차 보정(residual correction)으로 프리필 정합성을 유지.
- **자체 SRAM FlashAttention-2**: `sm_86` Shared Memory 기반 프리필 커널과
  M=16 Split-KV FlashDecoding(GQA KV 공유).
- **DFlash2 투기 디코딩**: GPU 상주 5층 드래프터와 `M=17` 검증 창,
  GPU Top-K/Top-P `p/q` 거절 샘플링(무손실).
- **1-슬롯 Prefix Caching**: 멀티턴 대화의 공통 프리픽스를 재사용해 TTFT를 단축.
- **실시간 SSE 스트리밍**: 토큰 도착 즉시 flush하는 `mpsc` 기반 스트리밍 응답.
- **OpenAI / Anthropic 호환 API**: `/v1/chat/completions`, `/v1/messages`,
  `/v1/models`, `/health`, `/metrics`, `/admin/events` 및 내장 한국어 UI.
- **프로덕션 안전장치**: 전역 추론 직렬화, 대기열 초과 시 즉시 `429`,
  요청 타임아웃, 워밍업, RAII 취소·정리 복구, 반복 토큰 회로차단기.

## RTX 3090 실측 벤치마크

커밋 `fc4bed8`, 샘플링 `temperature=0.6, top_p=0.95, top_k=40` 기준입니다.

| 시나리오 | 측정 결과 |
|---|---|
| 512 tok 자유 생성 | TTFT `0.163s` / Decode `47.78 tok/s` |
| 2K ~ 8K Prefill | `2,000+ tok/s` |
| 4K / 8K 요약 Decode | `97.86 / 102.73 tok/s` |
| 4K 멀티턴 Warm TTFT | `0.219s` (10.3× 단축) / Decode `114.78 tok/s` |
| 피크 VRAM | 요청 간 고정(추론 중 동적 GPU 할당 0회) |

## 저장소 구성

| 경로 | 역할 |
|---|---|
| `crates/ds-core` | 공통 타입·가중치 팩(`.ds86`/`.basalt`/`.safetensors`) 로더·토크나이저·샘플러 |
| `crates/ds-cuda` | 오프라인 `nvcc -arch=sm_86` cubin 빌드, CUDA Driver 래퍼, GPU 실행기 |
| `crates/ds-models` | 모델 레지스트리(Muse Glimmer / Mistral-5 Nano)·추론 파이프라인 |
| `crates/ds-server` | axum HTTP/SSE 서버, 내장 UI(`rust-embed`) |
| `crates/ds-pack` | `ds-pack` 가중치 팩 검사·변환 CLI |
| `kernels/sm86` | `sm_86` CUDA/PTX 커널 소스 |
| `scripts` | cubin 빌드·SASS 감사 스크립트 및 CUDA 마이크로테스트 |

## Quick Start

### 빌드 요구사항

- Rust (edition 2021)
- CUDA Toolkit 12.x (`nvcc`, `cuobjdump`, `sm_86` 타깃)
- NVIDIA RTX 3090 24GB (`sm_86`) 및 CUDA Driver

```bash
# 1) sm_86 커널 cubin 오프라인 빌드 (build/sm86-cubins/ 에 산출)
bash scripts/build_sm86_cubins.sh

# 2) 워크스페이스 릴리즈 빌드
cargo build --release --workspace

# 3) 대상 GPU 아키텍처 지정 빌드 (CUDA Toolkit 설치 환경)
cargo build --release -p ds-server
```

`nvcc`가 없는 환경에서는 `crates/ds-cuda/build.rs`가 cubin 컴파일을 건너뛰고
mock 모드로 빌드·테스트를 통과합니다.

### 서버 실행

```bash
./target/release/ds-server \
  --bind 127.0.0.1:8096 \
  --model-kind muse \
  --model-path /path/to/model.basalt
```

- 모델 종류: `--model-kind muse` (Muse Glimmer) 또는 `nano` (Mistral-5 Nano)
- 가중치 팩: `.basalt`, `.ds86`, `.safetensors` 지원
- 실행 후 내장 UI: `http://127.0.0.1:8096/`
- 헬스 체크: `curl http://127.0.0.1:8096/health`

### API 호출 예시

```bash
curl http://127.0.0.1:8096/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5",
    "messages": [{"role": "user", "content": "안녕하세요"}],
    "max_tokens": 128,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 40,
    "stream": true
  }'
```

Anthropic 호환 엔드포인트는 `POST /v1/messages`를 사용합니다.

### 주요 환경변수

| 변수 | 기본값 | 설명 |
|---|---|---|
| `DS_BIND_ADDR` | `0.0.0.0:8096` | HTTP 바인딩 주소 (`--bind`로 덮어쓰기 가능) |
| `DS_MODEL_PATH` | (없음) | 모델 가중치 팩 경로 (`--model-path`로 덮어쓰기 가능) |
| `DS_GPU_UUID` | (없음) | 사용할 GPU UUID 고정 |
| `DS_VRAM_LIMIT_MIB` | `22500` | VRAM 사용 상한(MiB, 최대 `23500`) |
| `DS_MAX_CONTEXT` | `1048576` | 최대 컨텍스트 토큰 수 |
| `DS_KV_RESIDENT` | `32768` | VRAM 상주 KV 토큰 수 |
| `DS_MAX_QUEUE_DEPTH` | `4` | 추론 대기열 상한(초과 시 `429`) |
| `DS_MAX_PROMPT_TOKENS` | `32768` | 요청 프롬프트 토큰 상한 |
| `DS_REQUEST_TIMEOUT_SECS` | `180` | 요청 타임아웃(초) |
| `DS_PREFIX_CACHE` | ON | 1-슬롯 Prefix Caching (`0`/`off`/`false` 비활성) |
| `DS_SPEC_DECODE` | OFF | DFlash2 투기 디코딩 (`1` 활성) |
| `DS_PREFILL_W8A8` | ON | W8A8 `cuBLASLt` 프리필 (`0` 비활성) |
| `DS_W8A8_2STREAM` | ON | W8A8 2-Stream 겹치기 (`0` 비활성) |
| `DS_FLASH_ATTN2` | ON | SRAM FlashAttention-2 프리필 (`0` 비활성) |
| `DS_CUDA_GRAPH` | ON | CUDA Graph 캡처·재생 (`0` 비활성) |
| `DS_SPLIT_KV` | OFF | M=16 Split-KV FlashDecoding (`1` 활성) |
| `DS_DFLASH_GRAPH` | OFF | DFlash2 드래프터 CUDA Graph (`1` 활성, `DS_CUDA_GRAPH!=0` 필요) |
| `DS_SKIP_WARMUP` | OFF | `1`이면 시작 워밍업 생략 |
| `DS_MAX_REPEAT_TOKEN` | `64` | 동일 토큰 연속 반복 회로차단 임계값 |
| `DS_DEBUG_LOGITS` / `DS_DEBUG_SPEC` | OFF | 로짓·투기 디코딩 진단 로그 |

## 가중치 팩 변환 CLI

```bash
# 팩 검사
./target/release/ds-pack inspect /path/to/model.basalt

# safetensors/.basalt → .ds86 스트리밍 변환
./target/release/ds-pack convert /path/to/model.safetensors /path/to/model.ds86 --model muse
./target/release/ds-pack convert /path/to/model.basalt /path/to/model.ds86 --model muse
```

## 테스트

```bash
cargo test --workspace --offline
```

## 설계 문서

상세 아키텍처와 단계별 설계는 [`docs/DESIGN_SPEC.md`](docs/DESIGN_SPEC.md),
커널 구성은 [`kernels/sm86/README.md`](kernels/sm86/README.md)를 참고하세요.

## 라이선스

MIT License — [`LICENSE`](LICENSE) 참조.
