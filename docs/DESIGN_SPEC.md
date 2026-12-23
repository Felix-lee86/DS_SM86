# 자체 `sm_86` 전용 Rust+PTX 추론엔진 최종 E2E 설계 명세서

> **⚠ 이력 문서 (2026-12-20 초기 설계안):** 본 문서는 NVFP4/`.basalt`/GGUF 기반 초기 설계안으로, 현행 엔진은 **FITQ-only**(`.fitq`)입니다. 문서 내 링크된 선행 보고서는 저장소에 포함되지 않으며, 현행 구조·실측은 [README](../README.md)와 [벤치마크 보고서](BENCHMARK_REPORT_2026-12-23.md)를 따릅니다.

- **문서 번호:** `SPEC-SM86-E2E-FINAL-v1.0`
- **작성 일시:** 2026-12-20
- **작성/검수:** 로컬 LLM 개발팀 최종 설계 검수관
- **검수 대상 선행 문서:**
  1. 초안: [2026-12-20-custom-sm86-engine-research.md](2026-12-20-custom-sm86-engine-research.md)
  2. 심화 감사: [2026-12-20-custom-sm86-engine-gpt-deepdive.md](2026-12-20-custom-sm86-engine-gpt-deepdive.md)
  3. 교차 실측 근거: 로컬 서버 실측 및 SASS 감사 보고서([Muse 디코드 최적화](2026-12-20-muse-decode-opt-design.md), [Muse KV 스트리밍](2026-12-20-basalt-sm86-muse-kvstream.md), [Muse 레고 KV 2단계](2026-12-20-muse-lego-kv-stage2.md), [Muse 전수 감사](2026-12-20-muse-opt-audit.md), [Muse P0 패치](2026-12-20-muse-p0-fix-build.md), [Nano KV 스트리밍](2026-12-20-basalt-sm86-nano-kvstream.md), [Nano 전수 감사](2026-12-20-nano-opt-audit.md), [Nano P0 패치](2026-12-20-nano-p0-fix-build.md), [시스템 설계 v3.0](../DESIGN_v2.0.md))
- **타깃 하드웨어 맞춤 기준:**
  - **주 연산 GPU:** NVIDIA GeForce RTX 3090 24GB (`sm_86`, 82 SMs, 936 GB/s HBM, 전력 상한 290W, UUID 고정)
  - **격리 보조 GPU:** NVIDIA GeForce RTX 3060 12GB (`sm_86`, 현재 음성 스택 `11,020 MiB` 상시 점유 — 기본 추론 예산 **0 B 완전 격리**)
  - **호스트 CPU / RAM / 저장소:** Xeon AVX2+FMA(AVX-512 미지원, 실효 RAM 대역폭 ~51 GB/s) · 시스템 RAM 125 GiB(가용 ~101 GiB, Pinned vs Pageable 엄격 분리) · 고속 NVMe SSD

---

## 경영진 요약 (Executive Summary)

1. **최종 검수 판정:** **조건부 착수 승인 (Go for Phase 0 → 단계별 하드 게이트 통과 조건부 확장)**.
2. **왜 자체 엔진인가:** 현행 Basalt `sm_86` 포크는 Muse 30B와 Nano 95B의 1M 컨텍스트 서빙을 실증했으나, ① C++ 코어와 Python `serve/`(`.venv`) 이중 런타임 결합으로 인한 배포·복구 취약성, ② Blackwell(`sm_90`/`sm_120`) 중심 업스트림 구조 위에서 발생하는 `sm_86` 소프트웨어 FP8 변환·역양자화 메모리 폭증(청크당 ~120 GB 트래픽)·레지스터 스필 등 구조적 부채, ③ 외부 상용/제한 라이선스(Seppia BUSL-1.1 등) 비의존 내장 UI 및 운영 관제 통합 필요성 때문에 **우리 하드웨어(RTX 3090 `sm_86` + 125 GiB RAM)에 100% 맞춘 단일 바이너리(Rust 호스트 + 오프라인 `sm_86` 커널 팩 + 내장 UI)** 확보가 타당하다.
3. **핵심 설계 교정:** 초안의 과소 설정된 성능 합격선(초기 포팅치 기준), `M=17` 검증 행 누락 위험, Dense/Sparse 모델을 구분하지 않은 단일 KV 스트리밍 가정, 레고 KV 메모리 과소 산정 및 근사 복원 혼용을 전면 바로잡고, 심화 감사서에서 비어 있던 **Nano 95B 실측 기준선과 Sparse Zero-Copy 스트리밍·AVX2 CPU 오프로드 계약**까지 통합 확정하였다.

---

## 1. 선행 보고서 교차 검수 결과 및 최종 아키텍처 결정 (ADR)

### 1.1 초안 vs 심화 리서치 핵심 충돌 · 누락 · 과장 교차 검증

두 선행 문서를 서버 실측 데이터 및 SASS 정적 감사 결과와 3자 대조하여 아래 8가지 설계 결함과 모순을 최종 교정하였다.

| 검수 축 | 초안 (`research.md`)의 가정·결함 | 심화 리서치 (`gpt-deepdive.md`)의 감사·한계 | 최종 교차 검수 판정 및 확정 설계 |
|---|---|---|---|
| **1. 성능 기준선 착시** | Muse 초기 포팅치(`spec0 23.5 t/s`, 프리필 `~300 t/s`)의 ≥95%를 Phase 1 합격선으로 설정 → 현행 최적화 포크 대비 최대 -85% 퇴보해도 합격하는 오류. | 후속 최적화 포크(`80221d426`: 산문 `spec0 35.44`, `spec16 69.88`, 32K 프리필 `1,934.3 t/s`)로 바로잡음. 단, **Nano 95B 최신 1M 실측치**가 누락됨. | **현행 최신 포크 실측치를 절대 하한(≥95~100%)으로 고정.** Nano 95B 역시 당일 실측치(단문 `spec4 ~103~110 t/s`, 512K 프리필 `1,752 t/s`, 1M needle 통과)를 Phase 2 기준으로 확정. |
| **2. 투기적 검증 창(`M=17` vs `16`)** | DFlash2 `spec16`을 `kRows<=16` 단일 타일로 표기하여 루트(앵커) 토큰 1행을 누락할 위험. | 제안 16 + 루트 1 = **GEMM `M=17`** 임을 지적하고 어텐션 타일(`16+1` 또는 `8+8+1`) 분리를 요구함. | `draft_tokens(16)` · `verify_rows(17)` · `gemm_m_tile(17, k4 NT=4/CS=1)` · `attn_tile(8×2+1)` · `committed_tokens(1..17)` **5개 차원을 ABI 타입으로 엄격 분리**. |
| **3. KV 스트리밍 모델별 비대칭성** | 모든 모델의 장문 스트리밍을 `far → VRAM stage(창당 1회 H2D)` 단일 방식으로 일반화함. | Muse 1M에서 매 창 `6.69 GiB(7.18 GB)` H2D 전송 시 PCIe 12~24 GB/s 병목으로 디코드 천장이 `6.7~13.4 t/s`에 갇힘을 증명. 단, **Sparse 모델 예외**를 다루지 않음. | **모델 어텐션 구조별 이원화(`FarAccessPolicy`) 확정:** ① **Muse(Dense Global 13층)** 는 창당 1회 유효 구간 `[far_at..max_pos+1)`만 VRAM Stage H2D(`pow2` overshoot 금지 + `cp.async` 활성화), ② **Nano(Sparse SDSA 8층)** 는 인덱서 키(`1.29 GiB`)만 VRAM 상주 후 선택된 Top-2048 행만 **Mapped Host RAM Zero-Copy 직독**(H2D 스테이징 금지, 512K `76.6 t/s` 실증). |
| **4. 레지스터 스필(`Spill 0`) 게이트 함정** | Seppia 방식을 차용해 **모든 핫 커널 `Spill 0` CI 무조건 강제**를 제안함. | Muse P0(`f327e2fa1`)에서 `RG16→RG8`로 스필(312B→0)을 없앴더니 상주 워프가 `16→8 warps/SM`으로 반감됨을 지적. | **전역 레지스터 상한 및 무조건 `Spill 0` 강제 폐기.** CI는 `ptxas` `STL/LDL/STACK` 증가 시 경고를 발행하되, 커널 채택은 **`Active Warps/SM` 점유율 + 실측 커널 시간 A/B** 로 판정. |
| **5. 레고 KV 예산 과소산정 및 근사 오염** | 청크당 `~198 MiB`로 추산, 순서 변경 시 `10% 재계산`을 기본 캐시 복원과 혼용 서술함. | 드래프터 포함 **`237.8 MiB/청크`(8청크 ~2.1 GiB)** 로 정정하고, `C+A+B` 재배열은 이전 문맥이 달라지므로 수학적 **근사(Approx)** 임을 규명. | **Exact / Approx 이중 모드 격리:** 기본은 `Exact`(동일 프리픽스·동일 절대위치 0% 재계산, `34×` 가속, 드래프터 링 동시 복원). 재배열 `10% 재계산`(`8.2×` 가속)은 명시적 옵트인(`reorder-approx`)으로만 허용하며 **Exact 캐시에 재저장 금지**. 복원 연산은 CPU 루프 대신 **단일 GPU RoPE+INT8 커널**로 수행. |
| **6. Rust 수명 vs 비동기 GPU/Graph** | "Rust 타입으로 메모리 수명과 스트림 안전성을 강제"한다고 낙관적으로 서술, 초기 연속 배칭(2~4) 포함. | Rust 빌림 검사기는 비동기 스트림/캡처 그래프 내부의 `CUdeviceptr` 수명을 추적할 수 없음을 증명. 단일 슬롯·전용 스레드 권고. | **단일 GPU 전용 OS 스레드 + 세대 고정 선할당 Arena(`GenerationArena`) + 완료 `CUevent` 결합 SlotGuard** 확정. 추론 중 동적 `cuMemAlloc/Free` 0회, 초기 단일 활성 슬롯으로 결함 원천 차단. |
| **7. Pinned RAM 남용 및 CPU ISA 누락** | 가중치 부족분·캐시를 포괄적으로 Pinned Host(`mmap`+등록) 및 AVX2 오프로드로 서술. | 전체 가중치·레고 캐시 일괄 Pin 등록은 OS 물리 메모리 고갈·스왑을 유발함을 경고. | **Pinned vs Pageable 엄격 분리 + Xeon AVX2+FMA 고정:** Pinned는 `far KV` + `DMA/MoE 전송 링`에만 한정(`--ram-reserve-mib 16384` 보호). Nano `46.2 GiB` 전문가 가중치와 레고 캐시(`2.1 GiB`)는 **일반 Pageable RAM**에 두고 AVX2+FMA(AVX-512 비의존) 스레드풀로 직접 연산. |
| **8. 3060 12GB 및 NVMe 실시간 티어링** | Phase 2에 `3090+3060` 멀티GPU 분할 및 NVMe KV/프리픽스 티어를 포함. | 3060은 음성 스택(`11,020 MiB`) 점유 중이며 `24+12=36GB` 통합 풀 계산 금지, 디코드 중 NVMe 접근 차단 권고. | **RTX 3090 단독 완결 아키텍처 확정.** 3060은 기본 `0 B` 미접촉(향후 음성 스택 이전 승인 시에만 비전/독립 드래프터 위임 검토). NVMe는 디코드 루프 밖 **비동기 불변 프리픽스 콜드 캐시(L3)** 로만 제한. |

---

### 1.2 최종 확정 아키텍처 결정 기록 (ADR 총괄표)

KISS 원칙과 서버 자원 제약(RTX 3090 24GB 290W + 125GiB RAM + NVMe, 3060 격리)에 맞춘 12대 확정 ADR은 다음과 같다.

| ADR ID | 설계 영역 | 최종 확정 결정 (Decision) | 기각한 대안 및 선택 근거 (KISS & 맞춤정장) |
|---|---|---|---|
| **ADR-01** | **실행 형태 및 언어 경계** | **단일 Rust 실행 파일(`adamant-sm86`)** + 내장 `sm_86.cubin` + `rust-embed` 정적 웹 UI. Python 런타임·외부 웹서버 의존성 **0**. | Python `serve/` 분리(Basalt식 `.venv` 파손 위험 기각), C++ 전체 작성(HTTP/SSE/상태 관리 메모리 안전성·생산성 열세 기각). |
| **ADR-02** | **호스트 스레딩 & CUDA 문맥** | `axum`/Tokio 비동기 런타임(HTTP/SSE/토크나이저)과 **전용 단일 OS 스레드(`gpu_worker`)** 를 유한 채널로 분리. `gpu_worker`가 3090 UUID Primary Context를 독점 보유. | Tokio 워커 스레드 간 CUDA Context 공유/전환 기각(문맥 바인딩 오버헤드, 스트림 캡처 충돌, 비결정적 스레드 이동 방지). |
| **ADR-03** | **CUDA 바인딩 & 커널 ABI** | **`cudarc::driver::sys` 저수준 Driver FFI + 자체 얇은 안전 래퍼(`crates/gpu`)**. 커널 진입점은 `extern "C"` + `#[repr(C, align(16))]` 고정 32~64B 값/포인터 구조체(`StepParams`) 단일 규약, 컴파일 타임 offset/size 정적 단언. | 런타임 `cudart` 정적 링크 혼용 기각, 임의 포인터+문자열 `KernelId`를 조합하는 범용 동적 런처 기각(`unsafe`를 `gpu` 크레이트 내부의 검증된 커널 함수로만 격리). |
| **ADR-04** | **커널 빌드 & PTX/cuBLASLt** | **오프라인 `nvcc -O3 -arch=sm_86 -cubin` 기본 내장** + 핵심 명령(`mma.sync`, `ldmatrix`, `cp.async`)만 `.cuh` **인라인 PTX 격리**. 프리필 W8A8은 **사전 계획 캐시된 `cuBLASLt` 선택 바인딩** + 커스텀 커널 병행. | 런타임 NVRTC JIT(CubeCL식 첫 요청 지연·캐시 폭증 기각), 수기 PTX 전체 작성(유지보수 불가 기각), 매 토큰 `cuBLASLt` 휴리스틱 재탐색 기각. |
| **ADR-05** | **sm_86 수치 변환 원칙** | `sm_86`에 없는 네이티브 FP4/FP8 변환 내장함수(`__nv_cvt_fp8x2_to_halfraw2` 등 소프트웨어 분기 폭증) **핫 루프 사용 전면 금지**. 블록 시작 시 **256-entry Shared `E4M3`/`E2M1` LUT** 초기화 후 비분기 LDS + `HMUL2` → BF16 `m16n8k16`(FP32 누산) 또는 INT8 IMMA `m16n8k32` 수행. | 소프트웨어 FP8 변환(Muse 디코드 SASS 2,962줄·132 분기 병목 원인), 손실형 FP16 누산 또는 `--relax` 완화 옵션 전면 기각. |
| **ADR-06** | **메모리 아레나 & 사전 예산** | **로드 전 `plan_memory()` 정적 검증(초과 시 할당 전 즉시 거부)** + **고정 주소 `GenerationArena` 1회 선할당**(가중치 / KV 페이지 풀 / 그래프 Pinned I/O / Scratch). 추론 루프 내 `cuMemAlloc`/`cuMemFree` **0회**. | 추론 중 동적 VRAM 할당·해제 및 사후 OOM 리셋 기각. 포인터 교체 대신 고정 디바이스 테이블(`pos`, `page_table`) 데이터 갱신 사용. |
| **ADR-07** | **CUDA Graph 캡처·재생** | 디코드 및 트리 검증(고정 버킷 `M=1`, `M=4`, `M=17`)에 대해 **단일 non-blocking 스트림 캡처/재생**. H2D 입력 패치와 D2H 결과 수거는 캡처 밖(또는 고정 Pinned 주소)에서 `CUevent` 직렬화로 보호. | 동적 토폴로지마다 그래프 무한 생성 기각. `GraphEntry`가 모듈·아레나 세대·워크스페이스를 강하게 참조하며, 비동기 메모리 오류 시 즉시 문맥 `Poisoned` 격리 후 종료. |
| **ADR-08** | **장문 KV 스트리밍 이원화** | **`KvLayout` 내 `FarAccessPolicy` 분리:** ① **Dense Global(Muse 13층)** = `DenseStaged` (디코드 창당 1회 유효 `max_pos+1`까지만 VRAM Stage H2D + `cp.async`, 프리필은 증분 스테이징), ② **Sparse SDSA(Nano 8층)** = `SparseMapped` (인덱서 키 VRAM 상주 + Top-2048 선택 행만 Host Pinned Zero-Copy 직독, 프리필은 별도 Copy 스트림 비동기 중첩). SWA(Muse 39층)와 GDP(Nano 32층)는 VRAM 상주. | 모든 모델에 전체 far H2D 복사를 강제하거나(Nano 디코드 저하), Dense 어텐션에 Mapped 직독을 쓰는 방식(Muse 16행 반복 PCIe 읽기로 `5.4 t/s` 추락) 모두 기각. |
| **ADR-09** | **프리픽스 & 레고 KV 캐시** | Pageable Host RAM 기반 **Radix 프리픽스 캐시(L2)** + **레고 KV 청크 캐시(20,480토큰 단위, `237.8 MiB/청크`)**. 기본은 **`Exact` 모드**(동일 프리픽스·위치 0% 재계산, GPU 커널 복원); 재배열 `10% 재계산`은 **`Approx` 옵트인 전용**(Exact 캐시 혼입 금지). | 레고 KV의 CPU 단일 스레드 RoPE/INT8 루프, 중간 호스트 이중 복사, 비-INT8 KV 포맷에서의 무검증 덮어쓰기 기각. |
| **ADR-10** | **투기적 디코딩 상태 기계** | 모델별 단일 초안기(`Muse = DFlash2 트리 spec16(M=17)`, `Nano = MTP 체인 spec4(M=4)`). 세션 내 **`CommittedState`(확정 KV/링/GDP/드래프터)** 와 **`WindowScratch`(임시 후보 K/V·마스크)** 를 물리적으로 분리하고 `propose → verify → commit/rollback` 원자적 전이. | 다중 초안기 동시 적층 기각. SWA wrap 경계나 GDP 순환 상태를 확정 전 제자리 덮어쓰기(in-place overwrite)하는 설계 금지(거절 시 롤백 오염 방지). |
| **ADR-11** | **모델 플러그인 디스패치** | **`crates/engine/src/models/<arch>/` 1폴더 + `registry!` 매크로 기반 `enum ModelKind` 컴파일 타임 정적 단형화(Monomorphization)**. 로드 시 1회 분기. | 런타임 `.so`/`.dll` 동적 플러그인 로드(ABI/보안 취약 기각) 및 레이어별 `Box<dyn Layer>` vtable 간접 호출 기각. |
| **ADR-12** | **운영 통합 & 라이선스** | 기존 `:8085` 운영 대시보드/라인업 제어기와 **`:8096` OpenAI/Anthropic API 완벽 호환** 유지 + 내장 한국어 UI(`/`, `/admin`) + `/metrics`(Prometheus). 클린룸 자체 구현(MIT/Apache-2.0 의존성만 허용). | Seppia(BUSL-1.1) 코드·UI 복사 엄격 금지. 기존 `:8085` DB·게이트웨이 강제 개조 없이 드롭인 교체 가능하도록 설계. |

---

### 1.3 핵심 서브시스템 간 정합성 · 무모순 최종 검증

선행 문서에서 개별적으로 제안된 **① Rust 호스트/전용 스레드, ② CUDA Graph, ③ KV 스트리밍/레고 KV, ④ DFlash2/MTP 메모리 아레나** 네 축이 한 바이너리 안에서 충돌 없이 맞물리는지 4가지 불변식(Invariant)으로 최종 검증하였다.

1. **주소 불변성과 CUDA Graph 캡처 정합성 (Arena ↔ Graph ↔ KV Streaming):**
   - *잠재 모순:* 장문 스트리밍에서 토큰 길이 `T`가 `32,768`(`near_cells`)을 넘어 매 스텝 증가하거나 KV 페이지가 추가 할당될 때 버퍼 주소가 바뀌면 캡처된 CUDA Graph를 매번 폐기·재캡처해야 한다.
   - *해결 검증:* `GenerationArena`는 로드 시점에 **VRAM KV 페이지 풀 전체**, **Pinned Host Far 버퍼 전체(최대 설정 컨텍스트 기준)**, **VRAM Far Stage 버퍼(1층 최대 크기 또는 고정 타일 이중 버퍼)**, **디바이스 메타 버퍼(`d_step_meta`: `pos[17]`, `valid_rows`, `max_pos`, `page_ids[...]`, `tree_mask[17]`)** 의 베이스 주소를 영구 고정한다. 매 디코드 창마다 호스트는 고정 Pinned 입력(`h_step_meta`)에 새 위치·마스크만 기록하고 `H2D(h_step_meta → d_step_meta, < 4 KiB)` 후 **동일한 `CUgraphExec`를 주소 변경 없이 즉시 재생(`cuGraphLaunch`)** 한다. `kv_stage_far` 커널 역시 고정 `bound_cells` 그리드로 런치되되, 디바이스 `d_step_meta.max_pos`를 읽어 실제 유효 범위 `[far_at .. max_pos+1)`만 복사하고 조기 종료하므로 **그래프 재캡처 0회 + `pow2` 과잉 복사 0 B**가 동시에 달성된다.
2. **투기적 트리와 SWA 링 / GDP 상태 / Near-Far 경계 정합성 (Speculative ↔ Arena ↔ Streaming):**
   - *잠재 모순:* `spec16`(`M=17`) 트리 검증 중 후보 16개 토큰을 SWA 링(`4,128`셀)이나 Near/Far 경계(`pos = 32,760..32,777`)에 직접 기록하면, 거절된 형제 가지가 서로의 K/V를 보거나 wrap 직전 과거 유효 셀을 덮어써 롤백이 불가능해진다.
   - *해결 검증:* 검증 단계(`verify`)에서 17개 후보 노드의 신규 K/V는 본체 SWA 링이나 Far 버퍼에 직접 쓰지 않고 아레나 내 고정 **`WindowKvScratch` (`[n_layers][17][cell_bytes]`)** 에만 기록한다. 어텐션 커널은 `[확정 KV (Near Pool + Staged/Mapped Far)] ∪ [WindowKvScratch (조상 비트마스크 필터링)]`을 읽는다. 검증 완료 후 수락된 경로(`1..17`개 토큰)가 확정될 때만 `tree_compact_commit` 커널이 선택된 노드들을 순서대로 SWA 링과 Near(`pos < far_at`)/Far(`pos >= far_at`) 본체 슬롯에 기록하고 `committed_kv_len`을 전진시킨다. (Nano의 GDP 32층 역시 `GdpStateCommitted`와 `GdpStateScratch[M]`를 분리하여 수락된 마지막 깊이의 상태만 커밋한다.)
3. **레고 KV 복원과 CUDA Graph / 드래프터 상태 정합성 (Lego KV ↔ Graph ↔ DFlash2):**
   - *잠재 모순:* 레고 KV가 프리필 단계에서 수만 토큰의 KV를 일괄 주입할 때 디코드용 CUDA Graph나 DFlash2 드래프터 문맥과 어긋날 수 있다.
   - *해결 검증:* 레고 KV 복원은 **오직 프리필 시작(`committed_kv_len == 0`) 시점의 Eager 스트림**에서만 실행되며, 같은 고정 `GenerationArena`의 Near 페이지 풀과 Pinned Far 버퍼에 직접 기록하고 `arena_generation` 주소를 바꾸지 않는다. `Exact` 복원 시 DFlash2 5층 링 꼬리(2,048셀)도 함께 복원한 뒤 마지막 질문 꼬리 토큰(`>= 1`토큰)을 정상 프리필하여 타깃과 드래프터의 은닉 상태를 자연스럽게 정렬한 뒤 디코드 그래프 루프로 진입한다.
4. **취소 / 역압력 / 비동기 DMA 수명 정합성 (HTTP SSE ↔ Tokio ↔ GPU Thread):**
   - *잠재 모순:* 클라이언트가 SSE 연결을 끊었을 때(`AbortController`) Tokio 태스크가 즉시 드롭되면서 진행 중인 H2D/Graph 실행 버퍼를 해제하거나 다음 요청에 슬롯을 넘기면 데이터 혼입(cross-request leak)과 메모리 오염이 발생한다.
   - *해결 검증:* 모든 GPU 메모리는 Tokio 요청 태스크가 아니라 `gpu_worker`의 `SlotState`가 소유한다. SSE 연결 종료는 `AtomicBool` 취소 플래그만 세우며, `gpu_worker`는 **현재 제출된 창의 `done_event`가 완료될 때까지 반드시 드레인(Drain)** 한 뒤 슬롯 세대(`session_epoch`)를 증가시키고 임시 상태를 초기화한 후에만 다음 대기 요청을 수락한다.

---

## 2. 최종 E2E 아키텍처 명세

### 2.1 끝단-끝단 (End-to-End) 데이터 · 제어 흐름도

```mermaid
flowchart TD
    subgraph Client["클라이언트 & 운영 제어 평면"]
        Browser["내장 웹 UI (/, /admin)<br/>rust-embed 오프라인 SPA"]
        APIClient["외부 에이전트 / 게이트웨이 (:8085 / :8096)<br/>OpenAI & Anthropic SDK"]
        Prom["Prometheus / 관제 폴러<br/>(/metrics, /health)"]
    end

    subgraph TokioHost["Rust 비동기 호스트 계층 (axum / Tokio 멀티스레드)"]
        Router["HTTP/1.1·HTTP/2 + SSE 라우터<br/>입장 제어 (큐 상한 초과 시 즉시 429)"]
        UIEmbed["정적 자산 서빙 (rust-embed)<br/>외부 CDN 0 · 동일 출처 보호"]
        TokTpl["토크나이저 & 채팅 템플릿 엔진<br/>(Tekken v15 / JSON BPE + Jinja 서브셋)"]
        TelHub["텔레메트리 스냅샷 허브<br/>(tokio::sync::watch 1초 주기 + 요청별 메트릭)"]
    end

    subgraph GPUThread["전용 GPU 실행 OS 스레드 (gpu_worker — 3090 Primary Context 독점)"]
        Sched["단일 슬롯 스케줄러 & 세션 가드<br/>(SlotGuard + 취소 드레인 + 세대 관리)"]
        CacheMatch["프리픽스 Radix & 레고 KV 매처<br/>(Exact 0% 재계산 / Approx 10% 옵트인)"]
        Arena["고정 주소 GenerationArena (선할당·무할당 루프)<br/>VRAM 가중치 · KV 페이지 풀 · Stage · WindowScratch"]
        HostTier["호스트 메모리 계층 (125 GiB RAM)<br/>Pinned: Far KV + MoE/DMA 링 | Pageable: 오프카드 전문가 + 레고 캐시"]
        ExecPrefill["프리필 파이프라인 (Eager Stream + Copy Stream)<br/>청크 실행 · cuBLASLt W8A8 / LUT GEMM · 증분/비동기 Far"]
        ExecDecode["디코드 & 투기적 검증 파이프라인 (CUDA Graph Replay)<br/>propose(DFlash2/MTP) → verify(M=17/M=4) → compact_commit"]
    end

    subgraph KernelPack["오프라인 sm_86 커널 팩 (.cubin 내장 + 국소 인라인 PTX + AVX2 레인)"]
        KQuant["양자화 GEMM 팩<br/>NVFP4 / MXFP4 / MXFP8 / W8A8<br/>256-entry E4M3·E2M1 Shared LUT + m16n8k16"]
        KAttn["어텐션 & KV 팩<br/>SWA 무분기 링 · Global Stage(cp.async)<br/>SDSA Block-Max Top-2048 · Lego GPU 복원"]
        KState["상태 & MoE 팩<br/>GDP cp.async Scan · Fused ReLU²+Q8_1<br/>On-card MoE + 호스트 Xeon AVX2+FMA 스레드풀"]
    end

    Browser -->|HTTP POST / EventSource| Router
    Browser -->|GET /| UIEmbed
    APIClient -->|POST /v1/chat/completions, /v1/messages| Router
    Prom -->|GET /metrics, /health| TelHub

    Router --> TokTpl
    TokTpl -->|Bounded mpsc RequestCmd| Sched
    Sched --> CacheMatch
    CacheMatch <--> HostTier
    CacheMatch --> ExecPrefill
    ExecPrefill --> ExecDecode
    ExecPrefill <--> Arena
    ExecDecode <--> Arena
    Arena <--> HostTier

    ExecPrefill --> KQuant
    ExecPrefill --> KAttn
    ExecPrefill --> KState
    ExecDecode --> KQuant
    ExecDecode --> KAttn
    ExecDecode --> KState

    ExecDecode -->|확정 토큰 Bounded mpsc + 완료 CUevent 확인| Router
    Sched -->|1Hz 원자적 장부 & cuMemGetInfo| TelHub
    TelHub -->|SSE /admin/events| Browser
```

---

### 2.2 단계별 E2E 파이프라인 상세 명세

#### ① 요청 수신 및 프로토콜 계층 (`crates/engine/src/http.rs`, `ui.rs`)
- **지원 엔드포인트:**
  - **OpenAI 호환:** `GET /v1/models`, `POST /v1/chat/completions` (스트리밍 SSE `chat.completion.chunk` + 비스트리밍 JSON, `reasoning_content` 및 `tool_calls` 델타 분리 지원), `POST /v1/completions`.
  - **Anthropic 호환:** `POST /v1/messages` (`message_start`, `content_block_delta`, `thinking_delta`, `input_json_delta`, `message_delta`, `message_stop` 표준 이벤트 준수), `POST /v1/messages/count_tokens`.
  - **관제 및 내장 UI:** `GET /` (채팅 + 실시간 상단 상태 바), `GET /admin` (상세 메모리·수락률·캐시 대시보드 및 라인업 상태), `GET /admin/events` (1초 주기 SSE 텔레메트리, 15초 keep-alive), `GET /health` (빌드 SHA, 준비 상태, 활성 모델, 실패 사유), `GET /metrics` (Prometheus 텍스트 포맷).
- **내장 UI (`rust-embed`) 원칙:** 빌드 시 `ui/{index.html, app.js, style.css}` 정적 자산을 바이너리에 완전 내장한다. 외부 폰트·스크립트 CDN 요청 0건으로 폐쇄망/오프라인에서 즉시 동작하며, 기본 로컬호스트 바인딩(외부 노출 시 Nginx 게이트웨이 인증 또는 Bearer 토큰 강제) 및 XSS 방어(순수 텍스트 DOM 렌더링)를 적용한다.
- **입장 제어 (Admission Control):** 사전 계산된 슬롯/큐 용량(Phase 0~1: 활성 1 + 대기 큐 N)을 초과하는 요청은 큐에 쌓아 타임아웃을 유발하지 않고 즉시 HTTP `429 Too Many Requests`와 `Retry-After`로 명시 거부한다.

#### ② 토크나이저 · 채팅 템플릿 계층 (`crates/engine/src/tokenizer.rs`)
- **제로-Python 토크나이징:** 모델 팩(`.basalt` 내장 메타/어휘 섹션) 또는 모델 디렉터리의 `tokenizer.json` / Tekken v15 rank-BPE 포맷을 Rust에서 직접 파싱한다. 특수 토큰(`<think>`, `[TOOL_CALLS]`, `[ARGS]`, EOS 집합)은 문자열 매칭이 아닌 정수 토큰 ID 테이블로 고정한다.
- **채팅 템플릿 & 예산 사전 검사:** 모델 메타에 정의된 채팅 템플릿으로 메시지 배열을 토큰 ID 열 `prompt_ids`로 변환한 직후, `prompt_ids.len() + min_output_reserve <= max_context` 여부를 `gpu_worker` 진입 전에 검사하여 컨텍스트 초과 요청을 HTTP `400 Bad Request`(요청 토큰 수·허용 상한 명시)로 즉시 차단한다.
- **스트리밍 UTF-8 조립기:** 멀티바이트 한국어 UTF-8 시퀀스가 두 토큰에 걸쳐 쪼개질 때 깨진 문자(U+FFFD)를 SSE로 내보내지 않고, 완결된 UTF-8 코드포인트 경계까지만 버퍼링하여 즉시 방출한다.

#### ③ 스케줄러 · 프리픽스 / 레고 KV 매칭 (`crates/engine/src/worker.rs`, `kv_cache.rs`)
- **3단계 캐시 매칭 파이프라인 (신규 요청 진입 시):**
  1. **L1 활성 세션 연속 프리픽스 매칭:** 직전 대화 턴과 동일한 프리픽스 구간 `[0 .. L_hit)`이 이미 VRAM Near + Pinned Far에 살아 있으면 0 ms로 즉시 재사용한다(단, 마지막 토큰의 로짓 산출을 위해 최소 1토큰은 프리필/검증에 남긴다).
  2. **L2 Radix 프리픽스 캐시 (Host Pageable RAM):** 다중 대화 분기에서 공통 시스템 프롬프트·문서 접두부를 페이지 단위로 H2D 복원한다.
  3. **L2/L3 레고 KV 청크 매칭 (`20,480`토큰 단위, Muse 등 하이브리드 모델):**
     - 캐시 키 = `blake3(model_sha || kv_format_ver || rope_cfg || token_chunk[20480])` + `orig_start_pos` + `prev_prefix_hash`.
     - **`Exact` 모드(기본):** `orig_start_pos`와 `prev_prefix_hash`가 모두 일치하는 연속 청크만 매칭 → Global 13층 INT8 KV를 Near/Far로 직접 DMA 복사(중간 호스트 이중 복사 0) + SWA 39층 꼬리 2,048셀을 **`lego_restore_swa_rope_i8` GPU 커널**로 복원 + DFlash2 5층 링 꼬리 복원 (`0% 재계산`, 실측 ~1.0초/61K 토큰).
     - **`Approx` 모드(요청 헤더/플래그 명시 옵트인 시에만):** 위치가 바뀐 청크에 대해 앞 `10%(2,048토큰)`는 정상 프리필로 경계를 재계산하고 나머지 `90%(18,432토큰)`의 Global KV + SWA 꼬리(새 절대 위치로 GPU RoPE 회전·INT8 양자화)를 복원한다. 이 세션의 결과는 Exact 청크 스토어에 절대 저장하지 않는다.

#### ④ 프리필(Prefill) 실행 파이프라인
- **청크 분할 실행:** 미적중 프롬프트 구간 `[L_restored .. L_prompt)`를 고정 청크(`Muse kChunk=2,048`, `Nano kChunk=16,384` 또는 VRAM 여유 기반 동적 상한)로 순차 처리하며, 매 청크 경계마다 취소 플래그를 확인해 장문 프리필 중 취소 시 수백 ms 내에 즉시 중단·드레인한다.
- **모델별 프리필 가속 경로:**
  - **Muse 30B (Dense NVFP4):** 기존 포크의 매 청크 BF16 전량 역양자화(`22.7 GB` 쓰기)를 제거한다. 로드 시 1회 계산한 행별 스케일과 **256-entry E4M3 Shared LUT** 변환을 통해 `Gate/Up`은 사전 캐시된 `cuBLASLt` W8A8(INT8×INT8→INT32→2D-grid Fused SwiGLU)로 실행하고, 품질 게이트(KL ≤ 0.01, needle 100%) 통과 시 `Down/QKV/O`까지 W8A8 또는 온더플라이 NVFP4→BF16 타일 GEMM으로 확장한다. 전역 13층의 Far KV는 이전 청크분을 재복사하지 않고 **신규 청크 셀만 증분 반영**하며, 어텐션은 `cp.async` Flash Prefill 커널로 수행한다.
  - **Nano 95B (MoE MXFP4/MXFP8):** 밀집 투영(MXFP8)은 E4M3 LUT 확장 + FP16 Tensor Core GEMM(무손실 유지), 32개 GDP 층은 `cp.async` 이중 버퍼 `gdp_scan_prompt_sm86` 커널, 8개 SDSA 층은 **Copy 스트림 Far KV H2D 비동기 중첩** + **32행 정렬(`pass & ~31`) `idx_scores`(E4M3 키 LUT)** + **64키 타일 `Block-Max` 사전 탈락 `idx_topk`** 로 스캔량을 최대 87% 절감한다. 28개 MoE 층은 비상주 전문가 이중 버퍼 H2D 스테이징 + **`Fused ReLU² + Q8_1` 단일 패스 양자화**(중간 FP32 18.9 TB 왕복 제거)로 실행한다.

#### ⑤ 디코드(Decode) 및 투기적 검증 실행 파이프라인
- **원자적 3단계 루프 (`propose → verify → commit`):**
  1. **`propose` (초안 생성):**
     - `spec == 0`이면 직전 확정 토큰 1개(`M=1`)만 검증 입력으로 올린다.
     - **Muse (`DFlash2 spec16`):** 5층 NVFP4 드래프터가 후보 트리(루트 1 + 제안 16 = **`M=17`행**, 부모 인덱스 및 조상 비트마스크 포함)를 생성하여 디바이스 메타 버퍼에 기록한다(고정 형상 그래프 캡처 대상).
     - **Nano (`MTP spec4`):** 1층 MTP 블록이 체인 깊이 3(루트 1 + 제안 3 = **`M=4`행**, 온카드 전문가만 사용해 지연 최소화)을 제안한다.
  2. **`verify` (타깃 일괄 검증 — CUDA Graph 재생):**
     - 호스트가 고정 Pinned `StepMeta`에 위치 배열 `pos[M]`, 유효 길이, 조상 마스크를 패치한 뒤 단일 `cuGraphLaunch`로 전 레이어를 실행한다.
     - **Muse:** NVFP4 Window GEMM(E4M3/E2M1 256-LUT, 일반 행렬 `RS64/CH256/ST2`, SwiGLU `RS64/CH128/ST3`, `M=17` 전용 `k4 NT=4/CS=1`) + SWA 39층 무분기 링 어텐션 + Global 13층(`kv_stage_far` 2D 무나눗셈 커널로 유효 `[far_at..max_pos+1)` 1회 Stage 후 `cp.async` 어텐션). 신규 K/V는 `WindowKvScratch`에 격리 기록.
     - **Nano:** MXFP8 `mx_mmvq`(Shared LUT) + GDP 1스텝(`GdpStateScratch[M]`) + SDSA(인덱서 스캔 → Top-2048 → Near VRAM / Far Host Mapped Zero-Copy 어텐션) + **온카드 GPU 전문가 ∥ 호스트 Xeon AVX2+FMA CPU 오프로드(`moe_ring` → `rows_dot<2,NT>` → `moe_merge`) 병렬 중첩**.
  3. **`commit` (경로 수락 · 상태 압축 · 토큰 방출):**
     - 타깃 argmax(또는 검증된 샘플러) 결과와 초안 트리를 대조해 최장 일치 경로 길이 `K` (`1 <= K <= M`)와 교정/보너스 토큰을 확정한다.
     - `tree_compact_commit`이 수락된 경로의 K/V와 상태(SWA 링, Near/Far 셀, GDP 상태, 드래프터 링)만 `CommittedState`로 일괄 반영하고 `done_event`를 기록한다. (보너스 마지막 토큰은 다음 창의 루트가 되며 그 KV는 다음 창에서 생성된다.)
     - **`done_event` 동기화 확인 후** 확정된 토큰 ID들을 응답 채널로 푸시한다(미완료 버퍼 조기 노출 원천 차단).

#### ⑥ 응답 스트리밍 및 실시간 텔레메트리 계층 (`crates/engine/src/metrics.rs`)
- **단일 진실 공급원(SSOT) 스냅샷:** `gpu_worker`가 캡처 구간 밖에서 1초 주기(및 요청 완료 시)로 `TelemetrySnapshot`을 갱신해 `tokio::sync::watch`에 게시하면, `/admin/events` SSE와 `/metrics` Prometheus 엔드포인트가 **동일한 원자적 스냅샷**을 읽는다(락 경합 0, GPU 스레드 블로킹 0).
- **필수 노출 지표 정의 (측정 왜곡 금지):**
  - **VRAM:** `device_total_bytes`, `device_free_bytes`(`cuMemGetInfo`), `arena_weights_bytes`, `arena_kv_near_bytes`, `arena_drafter_bytes`, `arena_scratch_bytes`.
  - **Host RAM (이중 합산 금지):** `process_rss_bytes`(OS `/proc/self/statm`), `pinned_far_kv_bytes`, `pinned_ring_bytes`, `pageable_experts_bytes`, `lego_cache_bytes` (RSS에 포함될 수 있는 Pinned를 별도 합산해 전체 RAM으로 부풀리지 않고 분리 표기).
  - **처리량 및 지연:**
    - `ttft_ms` = HTTP 요청 바디 수신 완료 시각부터 **첫 확정 토큰이 SSE 큐에 들어간 시각**까지.
    - `prefill_tps` = `(실제 GPU가 계산한 프롬프트 토큰 수) / prefill_compute_sec` (**캐시/레고 복원 토큰 수는 분자에서 제외**하고 `cache_restored_tokens`로 별도 표기).
    - `decode_tps` = `(committed_output_tokens - 1) / (last_commit_time - first_commit_time)` (**거절된 투기적 초안 노드는 제외**하고 실제 확정 토큰만 산입).
    - `spec_accept_rate` = `accepted_draft_tokens / proposed_draft_tokens`, `mean_tokens_per_window`, `kv_cache_hit_ratio`, `graph_replays`, `graph_fallbacks`.

---

### 2.3 신규 모델 1폴더 플러그인 계약 명세 (제로-오버헤드 Trait / Enum)

새 아키텍처의 모델이 출시되었을 때 **서버·스케줄러·HTTP/SSE·내장 UI·메모리 관리자·CUDA Graph 엔진을 단 1줄도 수정하지 않고**, 정적 단형화(Monomorphization)를 통해 런타임 vtable/문자열 조회 오버헤드 **0%** 로 RTX 3090 풀스피드를 내는 플러그인 규약이다.

#### 1) 워크스페이스 및 플러그인 디렉터리 구조

```text
adamant-sm86/
├── Cargo.toml
├── kernels/                          # 공용 sm_86 오프라인 커널 팩 (.cu / .cuh → .cubin)
│   ├── include/abi.cuh               # repr(C, align(16)) 공용 파라미터 구조체 & static_assert
│   ├── quant_gemm.cu                 # NVFP4 / MXFP4 / MXFP8 / W8A8 + 256-LUT GEMM
│   ├── attention.cu                  # SWA Ring / Global Stage / Flash Prefill / Lego RoPE Restore
│   ├── sparse_sdsa.cu                # SDSA Indexer(LUT) + Block-Max Top-K + Sparse Attend
│   └── state_moe.cu                  # RMSNorm / RoPE / GDP Scan / Fused ReLU²+Q8_1 / MoE Ring·Merge
└── crates/
    ├── gpu/                          # unsafe 격리 크레이트: cudarc::driver::sys + Arena + Graph + Kernel Fn
    └── engine/
        ├── src/
        │   ├── main.rs / http.rs / ui.rs / tokenizer.rs / worker.rs / kv_cache.rs / metrics.rs
        │   └── models/
        │       ├── mod.rs            # [유일한 공용 수정점] registry! 매크로에 신규 모델 1줄 등록
        │       ├── contract.rs       # ModelArch Trait & 정적 검증 타입 정의
        │       ├── museglimmer/      # 모델 플러그인 폴더 #1 (Dense + SWA/Global + NVFP4 + DFlash2)
        │       │   ├── meta.toml
        │       │   ├── loader.rs
        │       │   ├── plan.rs
        │       │   ├── mod.rs
        │       │   └── tests.rs
        │       └── mistral5/         # 모델 플러그인 폴더 #2 (MoE + GDP/SDSA + MXFP4/8 + MTP)
        │           ├── meta.toml
        │           ├── loader.rs
        │           ├── plan.rs
        │           ├── mod.rs
        │           └── tests.rs
        └── ui/                       # rust-embed 단일 바이너리 내장 한국어 UI 자산
```

#### 2) 제로-오버헤드 `ModelArch` Trait 및 `registry!` 정적 디스패치 계약

```rust
// crates/engine/src/models/contract.rs
pub trait ModelArch: Sized + Send + 'static {
    /// 모델 고유 상주 가중치 핸들 및 레이어별 고정 오프셋 테이블
    type Weights;
    /// 세션 확정 상태 + 창 임시 상태 (KV 페이지 핸들, SWA 링, GDP/드래프터 상태 등)
    type SessionState;
    /// 로드 시 1회 확정되는 실행 계획 (레이어 스케줄, 커널 함수 핸들, cuBLASLt 플랜, Graph 버킷 키)
    type ExecutionPlan;

    const ARCH_ID: &'static str;

    /// 1. 할당 전 정적 예산 산출: VRAM / Pinned RAM / Pageable RAM 요구량 반환 (초과 시 로드 거부)
    fn plan_memory(pack: &PackHeader, cfg: &RuntimeConfig) -> Result<MemoryBudget, EngineError>;

    /// 2. 가중치 검증·적재 및 커널 핸들/그래프 버킷 초기화 (로드 시 단 1회 실행)
    fn load(
        gpu: &mut GpuContext,
        arena: &mut GenerationArena,
        pack: &VerifiedPack,
        cfg: &RuntimeConfig,
    ) -> Result<(Self::Weights, Self::ExecutionPlan, Self::SessionState), EngineError>;

    /// 3. 프리픽스/레고 KV 복원 훅 (지원 모델만 구현, 미지원 모델은 기본 Ok(0))
    fn try_restore_cache(
        _gpu: &mut GpuContext,
        _weights: &Self::Weights,
        _plan: &Self::ExecutionPlan,
        _state: &mut Self::SessionState,
        _tokens: &[u32],
        _mode: CacheRestoreMode,
    ) -> Result<usize, EngineError> {
        Ok(0)
    }

    /// 4. 프롬프트 청크 프리필 (Eager + Copy Stream)
    fn forward_prefill_chunk(
        gpu: &mut GpuContext,
        weights: &Self::Weights,
        plan: &Self::ExecutionPlan,
        state: &mut Self::SessionState,
        chunk_tokens: &[u32],
        start_pos: u32,
    ) -> Result<(), EngineError>;

    /// 5. 디코드 1창 실행: propose(spec) → verify(CUDA Graph 재생) → compact_commit
    fn step_decode_window(
        gpu: &mut GpuContext,
        weights: &Self::Weights,
        plan: &Self::ExecutionPlan,
        state: &mut Self::SessionState,
        sampler: &mut Sampler,
    ) -> Result<CommittedWindow, EngineError>;

    /// 6. 요청 종료/취소 시 드레인 후 세션 상태 초기화
    fn reset_session(gpu: &mut GpuContext, state: &mut Self::SessionState) -> Result<(), EngineError>;
}
```

`models/mod.rs`의 `registry!` 매크로는 등록된 모델들을 `enum LoadedModel`로 감싸고, `gpu_worker` 진입 시점에 `match arch`로 **단 1회 분기하여 단형화된 `run_model_loop::<M>(...)` 제네릭 루프에 진입**한다. 따라서 디코드 핫 루프 내부에는 `Box<dyn Model>`, 레이어별 가상 함수(vtable) 호출, 해시맵 문자열 검색, 힙 메모리 할당이 **0개**다(컴파일된 어셈블리 `llvm-ir`/`asm` 검사로 검증).

#### 3) 신규 모델 출시 시 정확히 추가해야 하는 파일 목록 (5개 파일 + 등록 1줄)

기존 `sm_86` 커널 팩(NVFP4/MXFP4/MXFP8/W8A8 GEMM, SWA/Global/SDSA 어텐션, GDP/RMSNorm/RoPE/SwiGLU/ReLU²/MoE, DFlash2/MTP)의 조합으로 표현되는 신규 모델(예: Qwen4, Inkling, Llama/Gemma 변종 등)은 **`models/<new_model>/` 폴더 아래 5개 파일만 작성하고 `models/mod.rs`에 1줄만 추가**하면 즉시 3090 풀스피드로 동작한다.

| 순서 | 추가/수정 파일 | 역할 및 필수 작성 내용 | 예상 분량 |
|---:|---|---|---|
| **1** | `models/<name>/meta.toml` | 아키텍처 식별자(`arch`), 레이어 패턴(SWA/Global/SDSA/GDP/MoE), 히든·헤드 차원, 어휘 크기·EOS ID, RoPE/NoPE 파라미터, 기본 채팅 템플릿 규칙 선언 *(운영 포트·경로 등 서버 설정 복제 금지)*. | ~50줄 |
| **2** | `models/<name>/loader.rs` | `.basalt`(또는 GGUF) 섹션 이름 → `Weights` 구조체 텐서 오프셋·형상·양자화 포맷 매핑. 할당 전 텐서 경계·정렬·차원 곱 오버플로 전수 검증. | ~150~250줄 |
| **3** | `models/<name>/plan.rs` | `plan_memory()` 바이트 수식(`cell_bytes`, `near_cells`, `far_access_policy`, 오프카드 전문가 슬롯 수, `WindowKvScratch`, W8A8/Graph 버킷 키) 정적 정의. | ~120~180줄 |
| **4** | `models/<name>/mod.rs` | `impl ModelArch for Arch` 구현: 공용 `crates/gpu`의 검증된 커널 함수(`gpu::nvfp4_wgemm`, `gpu::swa_attn`, `gpu::global_stage_attn` 등)를 레이어 순서대로 조합한 `forward_prefill_chunk` 및 `step_decode_window` 작성. | ~250~400줄 |
| **5** | `models/<name>/tests.rs` | ① 손상 팩/잘못된 형상 할당 전 거부 테스트, ② 소형 합성 가중치 CPU FP64 참조 대조 테스트, ③ 메모리 예산 산식 단위 테스트. | ~150줄 |
| **+1줄** | `models/mod.rs` | `registry! { Muse => museglimmer, Mistral5 => mistral5, NewModel => <name> }` **1줄 등록** 후 `cargo build --release --features cuda`. | **1줄** |

> **예외 경계 명시 (새 커널이 필요한 경우):** 만약 신규 모델이 기존 커널 팩에 전혀 없는 완전히 새로운 수학 연산(예: 신규 상태공간 스캔 수식 또는 미지원 양자화 비트 포맷)을 도입한 경우에만 ① `kernels/<new_op>.cu`에 `sm_86` 커널 추가(`cuobjdump` 리소스·스필 검사), ② `crates/gpu`에 타입 안전 래퍼 함수 1개 노출, ③ CPU FP64 패리티 테스트 통과 후 위 1폴더에서 호출한다. 이 경우에도 `http`, `ui`, `worker`, `arena`, `graph` 코어는 일절 수정하지 않는다.

---

## 3. 단계별 목표 · 핵심 주안점 · Go/No-Go 게이트 (Phase 0 ~ Phase 3)

모든 단계는 **`CPU 단위/참조 검증 → 오프라인 cubin SASS 리소스 검증 → 승인된 격리 3090 합성/실물 검증`** 순서를 엄격히 따르며, 이전 Phase의 Go/No-Go 게이트를 100% 통과하기 전에는 다음 Phase로 진입하거나 변수를 동시에 섞지 않는다.

### 3.1 Phase 0 ~ Phase 3 종합 실행 매트릭스

| 단계 (예상 기간) | ① 단계 목표 (Goal) | ② 핵심 주안점 (절대 놓치면 안 되는 설계 포인트) | ③ 핵심 산출물 (Deliverables) | ④ 정량적 Go / No-Go 합격선 (속도 · 정확도 · 메모리 · 안전성) |
|---|---|---|---|---|
| **Phase 0**<br/>코어 골격 · 수명/그래프 안전성 증명<br/>*(1~2주)* | 실제 대형 모델 이식 전, **Rust 단일 바이너리 + 전용 GPU 스레드 + 고정 Arena + CUDA Graph 재생 + 내장 한국어 UI/SSE + 텔레메트리**가 메모리 오염·누수 없이 끝단-끝단으로 동작함을 합성 모델로 완전 증명. | • `gpu_worker` 단일 스레드 Primary Context 독점 및 Tokio 완전 분리.<br/>• `StepParams` 16B 정렬·오프셋 Rust↔CUDA 양방향 `static_assert`.<br/>• 그래프 1회 캡처 후 `A → B → A` 서로 다른 위치·입력·센티넬로 재생하여 스칼라 박제·꼬리 오염 탐지.<br/>• SSE 취소 시 완료 이벤트 드레인 후 슬롯 재사용.<br/>• `enum` 정적 디스패치 어셈블리 vtable 0개 검증. | • `crates/gpu` & `crates/engine` 워크스페이스 (`Cargo.lock` 고정).<br/>• `kernels/smoke.cu` (`vecadd`, `bf16_mma_tile`, `argmax` `sm_86.cubin`).<br/>• `.basalt` 64KiB 헤더/SHA/정렬 검증 파서.<br/>• `rust-embed` 한국어 UI(`/`) + `/health`, `/metrics`, `/admin/events`.<br/>• `models/fixture` 합성 16×16 순열 모델 및 검증 리포트. | • **정확도:** 합성 순열 모델 128토큰 CPU 참조와 **100% 일치**, 혼합 부호 BF16 MMA 타일 오차 `≤ 1e-5 + 1e-4·Σ\|a·b\|`, Eager vs Graph 출력 **비트 100% 일치**.<br/>• **안전성/메모리:** 손상 팩(잘림·중복·오버플로·SHA 불일치) 할당 전 **100% 거부**; `Compute Sanitizer` (`memcheck`/`racecheck`/`synccheck`) 오류 **0건**; 10,000창 실행(100회 중간 취소 포함) 후 아레나·페이지·이벤트 장부 순증 **0 B**.<br/>• **속도/호스트:** 직접 호출 대비 제네릭 디스패치 CPU 오버헤드 **≤ 1%** (핫 루프 힙 할당 **0회**); 32커널 묶음 Graph 재생 시 CPU 제출 `p50` **≥ 10% 절감**.<br/>• **UI/관제:** 오프라인 격리 실행 시 외부 네트워크 요청 **0건**, SSE 토큰 누락·중복 **0건**, `/metrics`↔UI `t/s` 오차 **≤ 1%**. |
| **Phase 1**<br/>첫 실물 타깃:<br/>**Muse Glimmer 1.5 30B Dense NVFP4**<br/>*(6~8주)* | `Muse-Glimmer-1.5-30B-NVFP4.basalt` (52층: 39 SWA + 13 Global)를 이식하고, **`1층 → 전체 spec0 → CUDA Graph → W8A8 프리필 → DFlash2(M=17) → 1M KV 스트리밍 → 레고 KV`** 순서로 한 번에 변수 하나씩 활성화하여 현행 Basalt 최적화 포크(`80221d426` + P0 패치)와 동등 이상의 성능을 달성. | • **256-entry E4M3/E2M1 Shared LUT** 전면 적용으로 `sm_86` 소프트웨어 FP8 분기 원천 제거(Window GEMM·역양자화·임베딩 공통).<br/>• `spec16` 루트 포함 **`M=17` 검증 행**과 `WindowKvScratch` 분리로 SWA 링/Near-Far 경계 오염 차단.<br/>• `kv_stage_far` 2D 무나눗셈 커널: 디바이스 `max_pos+1` 실범위만 복사(`pow2` overshoot 제거) + staged 후 `cp.async` 경로 활성화 + `RG8/RG16` 실측 A/B 채택.<br/>• 프리필 `cuBLASLt` W8A8 플랜 사전 캐시(`Gate/Up` → `Down/QKV/O` 단계 확장) 및 증분 Far 스테이징.<br/>• 레고 KV(`237.8 MiB/청크`) GPU RoPE+INT8 복원 커널화 및 `Exact`/`Approx` 격리. | • `models/museglimmer/` 1폴더 플러그인 완전체.<br/>• Tekken/BPE 토크나이저 & Muse 채팅 템플릿(Thinking/Tool 파서).<br/>• `sm_86` NVFP4 Window GEMM, W8A8 Prefill, SWA/Global Flash & Tree Attention, Lego GPU 복원 커널 팩.<br/>• DFlash2 5층 드래프터 통합.<br/>• 기존 포크와 동일 프롬프트·전력(290W) 교차 A/B 벤치마크 리포트. | • **정확도:** 동일 알고리즘 경로(spec0/spec16 greedy) 128토큰 기준 출력 일치, 한국어·코딩·수학·번역 4문항 **4/4 정답**, needle **32K · 256K · 512K(507,195 tok) 100% 정확**; W8A8 확장 경로는 교사 강제 KL **≤ 0.01 nat**, top-1 **≥ 97%** 통과 필수.<br/>• **속도 (RTX 3090 290W, 현행 최신 포크 ≥95~100%+):**<br/>  - 산문 `spec0` 디코드(8K ctx): **≥ 34.0 t/s** (목표 **36~38+ t/s**)<br/>  - 산문 `spec16` 디코드(8K ctx): **≥ 66.5 t/s** / 단문 4문항 평균 **≥ 100 t/s**<br/>  - 32K 프리필(40K ctx): **≥ 1,850 t/s** (W8A8 전층 확장 목표 **≥ 2,400 t/s**)<br/>  - 256K 스트리밍 디코드(`near=32K`): **≥ 32 t/s**, 512K 디코드: **≥ 20 t/s**(pow2 제거 반영)<br/>  - 레고 KV `Exact` 61K 프리필 복원: **≥ 35× 가속**(`≤ 1,200 ms`, GPU 복원 커널 적용).<br/>• **메모리:** 1M(`--kv-resident 32768`) 로드·서빙 시 3090 피크 **≤ 22,500 MiB**, Pinned Host **≤ 7.0 GiB**, 3060 점유 증가 **0 MiB**, 반복 요청 후 누수 **0 B**. |
| **Phase 2**<br/>두 번째 타깃:<br/>**Mistral-5-Nano 95B A7B MoE** & 하이브리드 캐시<br/>*(5~7주)* | `Mistral-5-Nano-Preview-MXFP4.basalt` (55.15 GiB: 32 GDP + 8 SDSA + 4 MLP + 28 MoE 512전문가 + MTP)를 **1폴더 플러그인 구조**로 추가하고, VRAM 전문가 티어 + **호스트 Xeon AVX2+FMA CPU 오프로드** + **Sparse Zero-Copy KV 스트리밍**으로 3090 단독 1M 컨텍스트 서빙 달성. | • **Xeon AVX2+FMA 전용 오프로드:** `46.2 GiB` 오프카드 전문가를 Pageable RAM에 두고 `moe_ring`(Pinned) → CPU 스레드풀(`MAXT=8` 그룹핑, 동일 미스 전문가 가중치 1회 읽기, ~51 GB/s 포화) → `moe_merge`를 온카드 GPU 연산과 완전 중첩.<br/>• **SDSA 장문 병목 제거(Nano P0/P1 내재화):** 인덱서 키 E4M3 256-LUT + `pass` 32행 배수 정렬(`score_cap ≥ 32×ctx`) + **64키 타일 `Block-Max` 사전 탈락 Top-2048** + 프리필 Far KV 별도 Copy 스트림 비동기 중첩.<br/>• **Sparse Mapped 디코드:** 인덱서 키(`1,296 MiB`@1M)만 VRAM 상주, 어텐션 Far K/V는 선택된 2,048행만 Host Mapped Zero-Copy 직독.<br/>• 프롬프트 전문가 **`Fused ReLU² + Q8_1`** 단일 패스 및 `cp.async` **`gdp_scan_prompt_sm86`** 적용.<br/>• MTP `spec4` 거절 시 GDP/KV/링 원자적 롤백.<br/>• L2 RAM Radix 캐시 + L3 NVMe 비동기 불변 콜드 캐시(원자적 체크섬 검증). | • `models/mistral5/` 1폴더 플러그인.<br/>• MXFP8/MXFP4 커널, SDSA Block-Max Top-K, GDP Scan, Fused ReLU²+Q8_1 커널 팩.<br/>• Rust-C/AVX2 호스트 전문가 워커 스레드풀(코어 친화도 격리로 음성 스택 CPU 간섭 방지).<br/>• MTP `spec4` 드래프터 통합.<br/>• L2 Radix / L3 NVMe 프리픽스 캐시 모듈. | • **정확도:** CPU↔GPU 혼합 전문가 합산 상대 L2 오차 **≤ 1e-3**, 교사 강제 1,024토큰 평균 KL **≤ 0.01 nat** / top-1 **≥ 97%**, 4문항 **4/4 정답**, **256K · 512K · 1M(1,039,559 tok) needle 100% 정확**.<br/>• **속도 (RTX 3090 290W 단독, `--kv-resident 32768`, `spec4`):**<br/>  - 단문 `spec0` 디코드: **≥ 85 t/s** / 단문 `spec4` 디코드: **≥ 100 t/s** (목표 **105~115 t/s**)<br/>  - 256K 프리필: **≥ 2,250 t/s** (P0/P1 반영 목표 **≥ 2,500 t/s**), 256K 디코드: **≥ 63 t/s**<br/>  - 512K 프리필: **≥ 1,750 t/s** (목표 **≥ 2,100 t/s**), 512K 디코드: **≥ 70 t/s**<br/>  - 1M 프리필: **≥ 1,100 t/s** (Block-Max 반영 목표 **≥ 1,450 t/s**), 1M 디코드: **≥ 45 t/s**.<br/>• **메모리/격리:** 3090 피크 **≤ 23,100 MiB**(`vram-reserve ≥ 1,024 MiB`), 가용 호스트 여유 RAM **≥ 16 GiB** 유지, 스왑 I/O 발생 **0**, 3060 음성 스택 지연 변동 **0%**. |
| **Phase 3**<br/>라인업 확장 · 비전 · 핫스왑 · 운영 통합 완성<br/>*(4~6주)* | 3번째 아키텍처(Qwen4 / GGUF·FITQ 계열) 온보딩으로 **"신규 모델 = 1폴더 수일 내 추가"** 확장성을 실증하고, 비전 Auto-Tier · Suffix 2.0 하이브리드 드래프팅 · 안전한 모델 전환 · `:8085` 운영 대시보드 완전 통합으로 레거시 컨테이너/Python 의존성을 졸업. | • GGUF 표준 로더 어댑터 추가로 `.basalt` 외 생태계 모델 즉시 수용.<br/>• **Suffix 2.0(`SharedSuffixPool`, 드래프터 VRAM 0 B)** 결합으로 코드 편집/반복 출력 수락률 가속.<br/>• 비전 인코더 Auto-Tier(VRAM/Host 핑퐁 스트리밍)로 본체 KV 예산 침범 최소화.<br/>• **안전한 무중단/고속 모델 전환(`POST /admin/swap`):** 기존 슬롯 드레인 → Arena 세대 일괄 해제/재구성 → 사전 예산 검증 → 원자적 라우팅 전환(실패 시 이전 상태 또는 명시적 유휴 복귀).<br/>• `:8085` 운영 패널 `lineups.json` / `:8096` 게이트웨이 무결점 연동 및 롤백 리허설 통과. | • 3번째 모델 플러그인(`models/qwen4/` 등) 및 온보딩 공수 측정 리포트.<br/>• GGUF 로더, 비전 Auto-Tier 모듈, Suffix 2.0 드래프터.<br/>• `adamant-sm86 doctor / bench / serve` 통합 CLI.<br/>• CI 파이프라인(잠금 빌드 + SASS 리소스 감사 + 합성/패리티 + 회귀 벤치).<br/>• 운영 전환 및 즉시 롤백 런북. | • **확장성 실증:** 3번째 모델 추가 시 코어(`http`/`worker`/`arena`/`graph`/`ui`) 수정 **0줄**, 온보딩 소요 시간 **≤ 5인일**.<br/>• **기능/속도:** 코드 편집 벤치에서 Suffix 2.0 결합 시 디코드 **≥ +20% 향상**(greedy 비트 100% 일치); 비전 OFF 시 이미지 요청 HTTP `400` 즉시 차단, ON 시 본체 텍스트 디코드 회귀 **≤ 2%**.<br/>• **운영 안정성:** 모델 전환(`Muse ↔ Nano`) 50회 반복 후 VRAM/Pinned RAM 누수 **0 B**, 전환 실패 주입 시 10초 내 정상 복구, 72시간 연속 스트레스 운영 중 비정상 종료·OOM·응답 오염 **0건**. |

---

## 4. 최종 목표 (End-State 선언)

본 엔진(`adamant-sm86`)이 Phase 3까지 완성되었을 때 우리 로컬 LLM 서버가 도달하는 최종 운영 모습과 정량적 목표를 다음과 같이 선언한다.

### 4.1 서버 운영 라인업 통합 아키텍처 (End-State Topology)

```text
[외부/내부 사용자 & 에이전트]
        │
        ▼  HTTPS / Nginx 리버스 프록시 (:8080)
 ┌──────┴────────────────────────────────────────────────────────────────────┐
 │ 1) 통합 대시보드 & 라인업 제어기 (:8085, DESIGN_v2.0 기존 제어 평면 유지)   │
 │     ├─ elite_models.db / lineups.json / 검증·이력 파이프라인 연동          │
 │     └─ 라인업 전환 명령 ──▶ 단일 실행 파일 `adamant-sm86` (:8096) 직접 제어│
 │                                                                           │
 │ 2) `adamant-sm86` 단일 추론 엔진 (:8096, No-Python · No-venv · 단일 ELF)  │
 │     ├─ API: OpenAI (/v1/chat/completions) + Anthropic (/v1/messages)      │
 │     ├─ 내장 UI (/, /admin): rust-embed 오프라인 한국어 채팅 + 실시간 관제  │
 │     ├─ 관제 (/metrics, /health): Prometheus & 1Hz VRAM/RAM/t/s/TTFT 스트림│
 │     └─ 하드웨어 자원 격리 매핑:                                            │
 │         ├─ [GPU 0] RTX 3090 24GB (290W, UUID 고정): 주력 추론 100% 전담    │
 │         ├─ [RAM]   125 GiB: Pinned(Far KV/링) + Pageable(AVX2 전문가/레고) │
 │         ├─ [NVMe]  불변 모델 팩(.basalt/GGUF) mmap + L3 검증 프리픽스 캐시 │
 │         └─ [GPU 1] RTX 3060 12GB: 음성 스택(11,020 MiB) + Gemma4 완전 보호 │
 └───────────────────────────────────────────────────────────────────────────┘
```

- **런타임 파편화 종식:** 기존 Basalt 컨테이너의 Python `.venv` 유실, `__pycache__` 의존성 충돌, 무거운 CMake/Python 이중 배포 구조를 완전히 제거하고 **단 하나의 정적 내장형 Rust+`sm_86.cubin` 바이너리(`adamant-sm86`)** 로 주력 대형 라인업(Muse 30B, Nano 95B, 차기 Qwen4/Inkling 계열)을 통합 서빙한다.
- **라이선스 및 주권 완전 독립:** BUSL-1.1(Seppia)이나 LGPL 오염이 전혀 없는 100% 자체 코드베이스 및 자체 내장 한국어 UI를 확보하여, 사내 운영은 물론 향후 상용 서비스·API 확장 시에도 법적·기술적 제약이 **0**이다.

---

### 4.2 주력 모델 최종 성능 목표표 (RTX 3090 24GB 단독 · 290W · 무손실 정밀도 기준)

현행 `sm_86` 포크가 달성한 실측 기준선을 **최소 합격 하한(Floor)** 으로 삼고, 전수 감사에서 도출된 `sm_86` 전용 구조 최적화(전층 W8A8/타일 GEMM, `pow2` 과잉 복사 제거, 레고 GPU 복원 커널, SDSA Block-Max Top-K, Fused ReLU²+Q8_1, Copy 스트림 중첩, Rust 고정 그래프 재생)를 내재화한 **최종 목표치(Target)** 는 다음과 같다.

| 모델 라인업 | 평가 시나리오 (컨텍스트 · 설정) | 현행 `sm_86` 포크 실측 기준선 | 자체 엔진 최소 합격선 (Go Gate) | 자체 엔진 최종 목표치 (End-State Target) | 핵심 달성 메커니즘 |
|---|---|---:|---:|---:|---|
| **Muse Glimmer 1.5**<br/>**30B Dense**<br/>*(NVFP4 · INT8 KV)* | **단문/산문 디코드 (`spec0`, 8K)** | `35.44 t/s` *(28.22 ms)* | `≥ 34.0 t/s` | **37 ~ 40 t/s** *(유효 HBM ~580 GB/s)* | 256-LUT + 활성화 레지스터 프리페치 + 고정 CUDA Graph 재생 |
| | **산문 디코드 (`DFlash2 spec16`, 8K)** | `69.88 t/s` | `≥ 66.5 t/s` | **75 ~ 85 t/s** | 타깃+드래프터 통합 Graph 캡처 + `M=17` `k4` 무중복 디퀀트 |
| | **단문 대화/코드 디코드 (`spec16`)** | `102.4 ~ 139.3 t/s` | `≥ 100.0 t/s` | **115 ~ 145+ t/s** *(Suffix 결합 시 150+)* | DFlash2 `M=17` 트리 + Suffix 2.0 무비용 하이브리드 연장 |
| | **중문 프리필 (`32K` 토큰)** | `1,934 ~ 1,981 t/s` | `≥ 1,850 t/s` | **2,500 ~ 3,000 t/s** | 매 청크 BF16 역양자화(`87GB/chunk`) 제거 + `Down/QKV/O` W8A8 확장 |
| | **장문 프리필 (`256K` / `512K`, 스트리밍)** | `955.7` / `659.7 t/s` | `≥ 950` / `≥ 660 t/s` | **1,300+ / 950+ t/s** | 청크별 누적 Far 재복사(`1.78TB`) 제거 → 증분 스테이징 + Flash I8 `cp.async` |
| | **장문 디코드 (`256K` / `512K`, `near=32K`)** | `31.8` / `17.1 t/s` | `≥ 32.0` / `≥ 20.0 t/s` | **38+ / 24+ t/s** *(1M 물리 천장 ~13 t/s)* | `kv_stage_far` `pow2` 과잉 복사 제거 + staged `cp.async` + `RG8/16` 최적 타일 |
| | **레고 KV 프리필 (`61K` Exact / Reorder)** | `1,233 ms` *(34×)* / `5,123 ms` *(8.2×)* | `≤ 1,200 ms` / `≤ 5,000 ms` | **≤ 450 ms (90×+)** / **≤ 3,200 ms (13×+)** | CPU 단일 스레드 RoPE/INT8 루프 및 이중 호스트 복사 제거 → 단일 GPU 복원 커널 |
| **Mistral-5-Nano**<br/>**95B A7B MoE**<br/>*(MXFP4/8 · INT8 KV)* | **단문 디코드 (`spec0` / `MTP spec4`)** | `88.9 t/s` / `103 ~ 110.6 t/s` | `≥ 85.0` / `≥ 100.0 t/s` | **92+ t/s** / **110 ~ 125 t/s** | MXFP8 Shared LUT + Xeon AVX2(`MAXT=8`) CPU 전문가 중첩 + Graph 재생 |
| | **장문 프리필 (`256K` / `512K`, 스트리밍)** | `2,272` / `1,752 t/s` | `≥ 2,250` / `≥ 1,750 t/s` | **2,600+ / 2,200+ t/s** | SDSA `pass` 32행 정렬 + E4M3 키 LUT + Block-Max Top-K + `gdp_scan` `cp.async` |
| | **초장문 프리필 (`1M = 1,039K` needle)** | `1,101 t/s` *(947s)* | `≥ 1,100 t/s` | **1,500 ~ 1,700 t/s** *(~650s 이하)* | 1M Top-2048 스캔량 -87% 절감 + Far KV Copy 스트림 비동기 은폐 + Fused ReLU²+Q8_1 |
| | **장문 디코드 (`256K` / `512K` / `1M`, `spec4`)** | `65.3` / `76.6` / `45.7 t/s` | `≥ 63` / `≥ 70` / `≥ 45 t/s` | **70+ / 78+ / 50+ t/s** | 인덱서 키 VRAM 상주 + Top-2048 선택 행만 Mapped Host Zero-Copy 직독 |

---

### 4.3 장기 유지보수 · 확장성 · 신뢰성 목표

1. **신규 모델 온보딩 리드타임 ≤ 3~5일:** 새 모델 아키텍처 출시 시 `models/<name>/` 폴더 내 5개 파일(`meta.toml`, `loader.rs`, `plan.rs`, `mod.rs`, `tests.rs`, 총 ~800~1,000줄)과 `models/mod.rs` 등록 1줄만으로 기존 서버·UI·스케줄러·그래프 인프라를 100% 무수정 재사용한다.
2. **사후 런타임 OOM 0건 (Fail-Before-Alloc):** 모든 모델 로드와 컨텍스트 설정은 `plan_memory()`가 실제 `cuMemGetInfo` 및 호스트 가용/잠금 가능 RAM과 대조해 할당 전에 가부를 판정하며, 추론 루프 중 동적 GPU 할당을 **0회**로 동결한다.
3. **단일 파일 원자적 배포 및 10초 내 롤백:** 배포 산출물은 오직 `adamant-sm86` 바이너리 1개다. 버전별 SHA256 바이너리 보관만으로 `.venv`·Python 패키지·프론트엔드 빌드 버전 불일치 사고 없이 10초 이내 즉시 기동 및 이전 버전 롤백이 가능하다.
4. **무손실 품질 게이트 자동화:** 손실형 완화 옵션(`--relax` 등)은 영구히 배제하며, 모든 PR과 커널 최적화는 ① 손상 팩 할당 전 거부, ② `cuobjdump` SASS 리소스·스필 감사, ③ CPU FP64/기준 출력 비트 패리티 및 교사 강제 KL(`≤ 0.01 nat`), ④ 장문 Needle 정확도 자동 게이트를 통과해야만 병합된다.
