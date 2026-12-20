# DS_SM86 — RTX 3090 (sm_86) 전용 Rust+PTX 추론엔진

RTX 3090 24GB(`sm_86`) 단독 추론을 목표로 하는 단일 Rust 바이너리 + 오프라인 `sm_86` 커널 팩 + 내장 UI 프로젝트입니다.

- 최종 설계 명세서: [`docs/DESIGN_SPEC.md`](docs/DESIGN_SPEC.md)
- 현재 단계: **Phase 0-1 최소 워크스페이스 골격** (스텁만 존재)

## 워크스페이스 구성

| 크레이트 / 경로 | 역할 |
|---|---|
| `crates/ds-core` | 공통 타입·에러·팩 메타·`GenerationArena` 인터페이스 스텁 |
| `crates/ds-cuda` | `build.rs`의 `nvcc -arch=sm_86 -cubin` 오프라인 빌드 파이프라인 + `gpu_worker` 단일 OS 스레드 스텁 |
| `crates/ds-models` | `registry!` 정적 enum 디스패치 및 `ModelArch` 계약 스텁 |
| `crates/ds-server` | axum HTTP/SSE + `rust-embed` 내장 UI 서빙 스텁 |
| `kernels/sm86` | `sm_86` PTX/CUDA 커널 팩 배치 위치 |
| `ui` | 오프라인 헬스체크/상태 확인 플레이스홀더 |

## 빌드

```bash
cargo check --workspace
```

`nvcc`가 설치되어 있지 않으면 `ds-cuda/build.rs`는 cubin 컴파일을 건너뛰고 경고만 출력합니다.
`nvcc`가 있으면 `kernels/sm86/*.cu`를 `nvcc -O3 -arch=sm_86 -cubin`으로 컴파일합니다.

## 원칙

- MIT/Apache-2.0 허용 의존성만 사용, 외부 런타임(Python 등) 및 외부 CDN 의존 0.
- 추론 루프 내 동적 GPU 할당 0회, 고정 주소 `GenerationArena` + 전용 `gpu_worker` 스레드.
- GPU 실행·서버 접속은 이 저장소의 로컬 골격 단계에서 수행하지 않습니다.
