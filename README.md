# DS_SM86 — RTX 3090 (sm_86) 전용 Rust+PTX 추론엔진

RTX 3090 24GB(`sm_86`) 단독 추론을 목표로 하는 Rust 워크스페이스입니다.
설계 명세서: [`docs/DESIGN_SPEC.md`](docs/DESIGN_SPEC.md)

## 구성

5개 크레이트:

| 크레이트 | 역할 |
|---|---|
| `crates/ds-core` | 공통 타입·팩 메타·가중치 로더(`.ds86`/`.basalt`/`.safetensors` 자동 감지, `.safetensors`→`.ds86` 변환) |
| `crates/ds-cuda` | `build.rs` 오프라인 `nvcc -arch=sm_86 -cubin` 빌드 + GPU 워커 |
| `crates/ds-models` | 모델 레지스트리·추론 파이프라인 오케스트레이터 |
| `crates/ds-server` | axum HTTP/SSE 서버(기본 `127.0.0.1:8096`, `DS_SM86_ADDR`로 변경) |
| `crates/ds-pack` | `ds-pack` CLI — 팩 검사·변환 |

`kernels/sm86`에는 `sm_86` 커널 7개 파일(`attn_sm86`, `e4m3_lut`, `kv_stage`,
`nvfp4_gemv`, `rmsnorm_rope`, `sdsa_gdp`, `swiglu_nvfp4`)에 총 17개
`__global__` 함수가 있습니다.

## 빌드 · 실행 · 테스트

```bash
cargo check --workspace
cargo test --workspace
cargo build --release -p ds-server
cargo run --release -p ds-server          # http://127.0.0.1:8096

cargo run --release -p ds-pack -- inspect <path>                       # .ds86/.basalt/.safetensors 검사
cargo run --release -p ds-pack -- convert <src.safetensors> <dst.ds86> --model <name>
```

`nvcc`가 없으면 `ds-cuda/build.rs`는 cubin 컴파일을 건너뛰고 경고만 출력합니다.

## 커널 cubin 빌드 (Linux 서버, GPU 실행 아님)

```bash
bash scripts/build_sm86_cubins.sh   # build/sm86-cubins/ 에 .cubin + sass_audit.tsv 생성
```

호스트에 `nvcc`가 없으면 `strata-opt:sm86` 컨테이너가 있으면 자동 재진입합니다.
`build/` 산출물은 `.gitignore`로 무시됩니다.

## 원칙

- MIT/Apache-2.0 허용 의존성만 사용, 외부 런타임(Python 등)·외부 CDN 의존 0.
- 추론 루프 내 동적 GPU 할당 0회, 고정 주소 `GenerationArena` + 전용 `gpu_worker` 스레드.
- GPU 실행·서버 접속은 로컬 빌드/테스트 단계에서 수행하지 않습니다.
