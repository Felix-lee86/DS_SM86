# 변경 이력 (Changelog)

이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 따르며, 이 문서는 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식을 참고합니다.

## 버전 규칙

- **메이저 (`X.0.0`)**: 아키텍처·양자화 포맷·API 호환성 세대 전환 (호환되지 않는 변경 포함)
- **마이너 (`X.Y.0`)**: 하위 호환 신규 기능·성능 트랙 추가
- **패치 (`X.Y.Z`)**: 버그픽스·문제해결

## [3.3.0] - 2026-12-30 (마이너 업데이트 — 12GB Muse 원클릭 `2.45bpw` · 2장 멀티 GPU 파이프라인 병렬(PP) · PR #4 비-Linux 빌드)

### 추가 (Added)
- **12GB Muse 원클릭 (`Muse-Glimmer-1.5-30B-FITQ2-2.45bpw`, 환경변수 0개)**:
  - `--drafter-path`만 지정하면 Spec(DFlash2) + SVD512 자동 ON (`DS_SPEC_DECODE` 드래프터 지정 시 자동 `1`, PP·명시 `0` 제외).
  - 12GB 자동 산정 `DS_G12_AUTO_FIT` (`rows,near`): 프리필 `1024행` · Near `32K`, VRAM **`10.35 / 12 GiB`**, 컨텍스트 `256K`.
  - FITQ 1.0 `t4` Exact BF16 selector 코드북 직접 지원(`Muse DFlash2 t4` 드래프터 `1.44 GiB`), `fq6` 헤드는 `lmhead_svd512.bin` 불필요 안내 추가.
- **`/health` 신규 필드**: `near_cap`(실제 Near 토큰 수), 실제 `ctx`, `pp`(PP 분할 상태). `DS_MAX_PROMPT_TOKENS`는 `serving_context_cap()`으로 엔진 컨텍스트 상한과 자동 정합(기존 고정 `32768` 폴백 제거, 모델별 상한 적용).
- **2장 멀티 GPU 파이프라인 병렬 (PP, `ds-cuda::pp`)**: `CUDA_VISIBLE_DEVICES=0,1 DS_PP_DEVICES=0,1 DS_PP_SPLIT=auto DS_MAX_RUNNING=1`.
  - Muse FITQ2 `3.8bpw` 36/16층 (`3090 12.5 + 3060 6.8 GiB`) AR `31.1 tok/s`, Qwen4 FITQ2 `3.75bpw` 28/12층 (`11.5 + 5.3 GiB`) AR `101.1~102.0 tok/s`, 7.8K Far 통과. 커널 수정 0줄.
  - 제약: PP는 `DS_MAX_RUNNING>=2`·FITQ1 거부, Spec 자동 활성화 제외.
- **PR [#4](https://github.com/Felix-lee86/DS_SM86/pull/4) (`jamessmhong-droid`, `845dd21`)**: 비-Linux 빌드에서 Linux 전용 `hy41_exec` 헬퍼 게이팅 및 `DFLY_TARGET_KV_LAYERS` 이동(원저자 유지 병합).
- **PR [#9](https://github.com/Felix-lee86/DS_SM86/pull/9)**: `/health`에 실제 OS Host RAM 텔레메트리 보고, Muse FITQ2 Split-K CTA를 GPU SM 수 기반으로 조정.
- **PR [#7](https://github.com/Felix-lee86/DS_SM86/pull/7)**: Anthropic `/v1/messages` 공식 스펙 + OpenAI `/v1/responses` API.
- **PR [#8](https://github.com/Felix-lee86/DS_SM86/pull/8)**: 외부 의존성 0 `response_format` JSON Schema 제약 디코딩(Muse·Qwen4·Hy4.1).
- **PR [#5](https://github.com/Felix-lee86/DS_SM86/pull/5)**: 프리필 청크·디코드 중단 및 클라이언트 단절/타임아웃 전파.
- 위 PR #4·#5·#7·#8·#9는 모두 기여자 `@jamessmhong-droid` 님의 원저자 커밋으로 리베이스·통합되었습니다. 감사드립니다.

### 변경 (Changed)
- `Cargo.toml` `workspace.package.version` `3.2.0 → 3.3.0`.
- 문서: 레포 루트 `AGENTS.md`(AI 에이전트 전용 원스톱 가이드), `docs/RELEASE_QA_v3.3.0.md`, `README.md`·`docs/USER_CASES.md` 갱신, 공식 성적표 `docs/BENCHMARK_MUSE_12G_PP_v3.3.0_2026-12-30.png`.

### 검증 (Verified)
- 21 cubin 전원 `spill 0 B`, `cargo test --workspace` 고유 **763 PASS / 실패 0**, 경고 0.
- 12GB Muse `2.45bpw` 공식 **8/8 PASS**, SpeedBench Thinking ON `207.2~282.9 tok/s`, 2K→128K 디코드 유지율 `98.2%`, 130K Hard `3/3`.
- 40문항 지능·도구호출 A/B: 24GB `3.8bpw` **39/40** vs 12GB `2.45bpw` **39/40** (유지율 `100.0%`, 회귀 0).

## [3.2.0] - 2026-12-30 (마이너 업데이트 — 다중 동시성 `DS_MAX_RUNNING=1..4` · 배치 Spec · 능동 Far 1M×4 · 공유 Prefix · Unified 1-Pass)

### 추가 (Added)
- **다중 동시성 Continuous Batcher (`DS_MAX_RUNNING=1..4`, 기본값 `1` 완전 비회귀 — `crates/ds-server/src/batch_scheduler*.rs`, `crates/ds-cuda/src/{muse_slots,muse_batch,qwen4_slots}.rs`)**:
  - `DS_MAX_RUNNING=1` 미지정 기본값은 기존 단독 경로를 100% 보존. `2..4` 지정 시 4슬롯 고정 파티션, FIFO 입장, 배타 이미지 격리, Bounded Prefill 인터리빙, 취소/타임아웃 즉시 회수 가동.
- **능동 Far Pinned RAM KV 자동 산정 (`plan_qwen4_slots`, `plan_muse_slots`, `DS_KV_FAR_RAM=1` 기본, `DS_KV_RESIDENT`, `DS_SLOT_CTX`)**:
  - Qwen4 `MemAvailable − 42 GiB(PLE) − 16 GiB` / Muse `MemAvailable − 16 GiB` 예산 내에서 Near VRAM 최대화 + Far Pinned RAM Zero-Copy(`*_far` 5커널 `0 spill / 0 LDL·STL`)로 자동 확장.
  - 24GB/128GB 실측: **Muse `1M × 4슬롯` (`Near 128K + Far 896K`)**, **Qwen4 단독 `1M` (`Near 384K + Far 640K`) · 4슬롯 `1M × 4슬롯` (`Near 32K + Far 992K`)**, 반복 요청 VRAM Δ `0 B`.
- **다중 슬롯 공유 Prefix D2D 복원 (`DS_SHARED_PREFIX_MIB=512`, `prefix_shared.rs`)**:
  - 선두 연속 시스템 턴 경계 체크포인트 저장 + 해시·원문 일치 검증 LRU.
  - 8K 시스템 + 다른 질문 실측: **Qwen4 TTFT `1,419.9 → 88~92 ms` (`15.4~16.1×` 단축, `cached 8,208`, 정답 `4/4`, VRAM Δ `0 B`)**, **Muse `1,834 → 180.5 ms` (`10.16×`)**.
- **다중 슬롯 배치 Spec (`B×K`) · 파이프라인 공통 `T>0` GPU Top-K + Coupled Stateless Gumbel-Max · Qwen4 다중 슬롯 배치 드래프터 (`kernels/sm86/{common_sm86,qwen4_dflash_batch_sm86,fitq2_sm86,attn_sm86}.cu`, `crates/ds-cuda/src/topk_gpu.rs`, `crates/ds-core/src/sampler.rs`)**:
  - `fitq2_mma_m32_fused(_group)_kernel` (`119/102 regs, 0 spill`), `attn_mma_i8_batch_spec_kernel` (`183 regs, 0 spill`), `ds_row_topk_f32` (`29 regs, 0 spill`, `Z_all` 직접 nucleus 절단 + 경계 행만 원본 폴백), `qwen4_dflash_batch_sm86.cu` 4커널 (`0 spill`).
  - **Muse (`3.8bpw + DFlash2`):** `C=2 T=0` **`93.45 → 483.25 tok/s (5.17×)`**, `C=4 T=0` **`162.1 → 392.80 tok/s (2.42×)`**, **`C=4 T=0.7` `100.73 → 269.55 tok/s (2.68×)`**, 혼합 `0/0/0.7/0.7` `193.01 tok/s` 자기 키 `4/4` 누수 `0`, `AR==Spec 7/7`.
  - **Qwen4 (`3.75bpw + DFlash2`):** `C=2` **`257.3 → 531.12 (2.06×)`**, `C=3` **`319.6 → 438.01 (1.37×)`**, **`C=4` `374.55(AR 384) → 487.82 tok/s` (동회 AR `401.14` 대비 `+21.6%`, `DS_QWEN4_BATCH_SPEC=4` 기본 복원)**, **`C=4 T=0.7` `75.54 → 448.47 tok/s (5.94×)`**, `AR==Spec 10/10`, 문서 키 `4/4` 누수 `0`.
- **파이프라인 공통 `SlotBackend::unified_step` + Muse Unified Decode+Prefill 1-Pass (`DS_UNIFIED_STEP_ROWS=64` 기본 / `32` 저지연 옵션, `attn_mma_i8_unified_kernel` `183 regs, 0 spill`)**:
  - 3슬롯 디코드 중 4K 콜드 프리필 실측: 이전 분리(`207.2 ms`) → 분리 64청크(`103.2 ms`) → **Unified `M=64`(기본) `ITL 81.5 ms` (`2.54×` 단축, 창 내 디코드 `+29%`, 4K PF `-3%`)**, **Unified `M=32` `ITL 51.0 ms` (`4.06×` 단축, 창 내 디코드 `+77%`)**. Qwen4는 3분할 H2D(`67.11MB→4MB`)로 `ITL 81.5→72.2 ms`, 256청크 최적 유지 실측 확정.
- **운영 안정성 & 공식 평가/문서:**
  - 12종 치명 오류 Watchdog (`crates/ds-server/src/watchdog.rs`, `/health watchdog`, sticky/패닉 시 `exit(2)`).
  - `DS_L2_DISCARD` (`discard.global.L2`, 8K A/B 이득 없음 실측 → 기본 `"0"` 옵트인).
  - 8번째 공식 평가 축 `scripts/eval/axis_concurrency.py` (`dolsoe_eval.py` 통합, 단위 테스트 18 PASS), `docs/CONCURRENCY_GUIDE.md`, `docs/RELEASE_QA_v3.2.0.md`, 순우리말 조선 성적표 `docs/BENCHMARK_CONCURRENCY_v3.2.0_2026-12-30.png` (`scripts/eval/make_concurrency_chart.py` + `scripts/eval/fonts/Shilla_Culture(B/M).ttf`).

### 수정 (Fixed)
- **Muse 배치 Spec 커밋 `global_bounds` 슬롯 오프셋 누락 수정 (`crates/ds-cuda/src/muse_batch.rs::slot_bindings`)**: 64토큰 블록 완성 시 타 슬롯의 블록 요약이 슬롯 0 바운드에 덮어써지던 잠재 오염을 공용 `slot_bindings`로 근본 수정.
- **GPU Top-K 17행 초과 분할 처리 (`crates/ds-cuda/src/muse_gpu_exec.rs`)**: Unified `B=2(D=16) + head=1` (17행) `T>0` 시 16행 단위 안전 분할 실행.
- **검증 게이트:** 21 cubin 630함수 전원 `spill 0 B`, `cargo test --workspace` **687 PASS / 경고 0**, `ds-server --release` 경고 0.

## [3.1.0] - 2026-12-29 (마이너 업데이트 — `Hy4.1-flash` 235B MoE 단일 24GB 공식 지원 · `Qwen4 FITQ2` 대규모 무손실 가속 · 공식 LongCTX 통합)

### 추가 (Added)
- **`Hy4.1-flash-FITQ2-3.05bpw` (235B MoE · 활성 12B · 128K) 풀스택 SM86 하이브리드 추론 엔진 (`kernels/sm86/hy41_{mla,moe,indexer}_sm86.cu`, `crates/ds-cuda/src/hy41_*.rs`, `crates/ds-models/src/models/hy41/`)**:
  - **GPU Hot-LRU + PCIe Bus + AVX2 CPU 3-Way 하이브리드 전문가 오프로딩**: 자동 라우팅 히트맵(`hy41_heatmap.json`) 선적재 + 프리필 PCW(`K=32`) + 순환 LRU 보호 가드 + bus 공짜 D2D 추가 승격 + `fitq2_pack.rs::populate_read` 4스레드 순차 프리폴트(`52.8 GiB` 콜드 `497.8s → 73.1s`, `6.8×`).
  - **프리필 8K 선행 H2D + 그룹 MoE m32 타일 (`119 reg, 2 block/SM`) + `hits` 선발행 + bus 표 `copy_st` 이동**: 8K 웜 무손실 **`1,180.2 tok/s`** (`6.94s`, `MAJFLT=0`), `pf_bias=0.2` **`1,305.6 tok/s`** (`6.27s`).
  - **DSA 인덱서 다중 CTA (`grid=(V/16,M)` + 4:1 트리 Top-512, 비트 동일) & 8K 프리필 제한 해제 + RoPE 풀 행 압축 (`32.25 → 8.06 MiB`)**: 128K AR `8.36 → 29.06 tok/s`, 2K 청크 어텐션 `10.36 → 2.29s (4.5×)`.
  - **Engram 4층 전역 4 KiB 페이지 병합 + Linux Native AIO(`QD≤128`) 비동기 GPU 중첩 (`O_DIRECT=true`, `MAJFLT=0`, 추가 상주 RAM `0 B`)**: 128K 신규 비반복 텍스트 프리필 `678.6s → 179.4s` (`730.6 tok/s`, PM981 NVMe), 첫 8K `186.6 → 916.6 tok/s`.
  - **`kv_b` 원본 `fq5` 직독 (`H·Hᵀ=I`, `c_kv` 512열 H128 회전 + DFly 5층 공유 KV 정합)**: `kv_b` VRAM `1,008 → 318.94 MiB (-689 MiB)`, 초기화 `3.544 → 0.093s (38×)`, 상주 전문가 슬롯 `+292~294`개 확보.
  - **하드웨어 자동 프로파일(`hy41_hw_profile.rs`) + 컨텍스트 단일 진실원천(`HY41_MAX_CTX=262144`) + 멀티턴 프리픽스 KV 재사용 (`33.75 MiB` SWA 링 스냅샷, 8K 체크포인트)**: `32K+128` TTFT `33.12 → 10.24s (3.2×)`, 로짓 `0/120,832` 비트 동일, OpenAI `cached_tokens` 및 `/health` `prefix_cache: true` 정확 보고.
  - **운영 안전성 & 레거시 정리**: Hy41 `require-gpu` 기본(`DS_HY41_ALLOW_CPU_SIM=1` 옵트인), `HY41_SKIP_CPU_MISS` `cfg(test)` 격리, 단일 cuBLAS 핸들 공유, 죽은 커널(`sdsa_gdp.cu`) 및 미사용 env 4종 제거, `ds-server` Hy4.1 고속 기본값(`HY41_CACHE_BIAS=0.02`, `HY41_PREFILL_CACHE_BIAS=0`, `HY41_CPU_FAST_FMT=off`, 결정론 우선 시 `HY41_CACHE_BIAS=0` 지정).
- **공식 평가 스위트(`scripts/eval/`) LongCTX 콜드/누적 프리필·디코드 곡선 통합 (`scripts/eval/longctx_sweep.py`, `axis_speedbench.py`, `dolsoe_eval.py`)**:
  - 비반복 다도메인 결정적 코퍼스 기반 콜드 프리필(`2,8,16`K) + 누적 프리필/캐시 적중률/디코드 곡선(`2K→128K` 또는 마일스톤, 구간별 끝부분 자유 서술 96토큰으로 복사형 편향 제거)을 공식 SpeedBench 축에 통합(`python -m unittest discover -s scripts/eval` **15/15 PASS**).
- **`Qwen4-35B-A3B-FITQ2` 대규모 무손실 최적화 (Phase 1 + 2A + 2B, 트레이드오프 0 · `AR==Spec` 비트 동일)**:
  - **PLE+임베딩 `41.54 GiB` 백그라운드 `100%` RAM 상주 워밍 (`crates/ds-core/src/fitq2_pack.rs`, `crates/ds-cuda/src/host_pool.rs`)**: `POSIX_FADV_RANDOM` + 16 KiB 순차 읽기 + 원본 `MADV_POPULATE_READ`로 커널 단편화 회수(`compact_stall/pgsteal`) `0`, 디스크 실읽기 `0 B` 달성 + `upload_inputs_m` 고정 스레드풀 병렬 조회·`HostTable` 포인터 캐시로 호스트 준비 시간 AR `1.725 → 0.035 ms (49×)` · Spec `8.194 → 0.073 ms (112×)` 단축.
  - **`3.75bpw` 24GB 자동 컨텍스트 `256K → 384K (393,216)` 승격 (`crates/ds-models/src/models/qwen4/gpu_runtime.rs`)**: 현행 `INT8 KV` 기본 유지로 품질 변화 0, 24GB 여유 `1,542 MiB`.
  - **SM86 협력형 커널 재설계 (`kernels/sm86/fitq2_sm86.cu`, `qwen4_layers_sm86.cu`, `crates/ds-cuda/src/qwen4_*.rs`)**:
    - Phase 1: GDN 게이트+양자화 융합(`-30노드`), AR GDN 제자리 커밋(`replay` 제거, `-140 µs/토큰`).
    - Phase 2A: Dense `fitq2_q4d_{stream,stream2,split}` 협력형 `cp.async` 3단 + SM 균형 CTA + 그룹 1런치(`-131노드`, Dense 커널 합 AR `-42.6%` / Verify `-43.9%`) + `KO-Gate` (`ko_gate_rank1.bin`) 타깃·드래프터 헤드 융합(`fitq2_mma_s8_b128_kg`, 오버헤드 `~0`).
    - Phase 2B: MoE(`fitq2_q4d_moe8/moe2`) + HC(`fitq2_hc_up_mix4`) 통합 (`3.75bpw` Verify `10.50 → 9.01 ms`, `1.75bpw` Verify `8.66 → 7.60 ms`, `fitq2_sm86` 96함수 `0 spill/stack`, 미수정 18 cubin 바이트 100% 동일).

### 수정 (Fixed)
- **Muse `/health` `kv_dtype` 라벨 정정 (`crates/ds-models/src/engine.rs`, `crates/ds-server/src/main.rs`)**: 실제 `INT8 (544 B/셀)` KV 저장 구조와 일치하도록 `"fp16" → "int8"` 정정.
- **Hy4.1 프리필 인덱서 트리 버퍼 8바이트 정렬 버그 (`CUDA 716 MISALIGNED_ADDRESS`) 수정 (`crates/ds-cuda/src/hy41_exec.rs`)**: `run_attn_wide`에서 홀수 `sub × count` 조합 시 `Key* out (u64)` 포인터가 4바이트 정렬에 머물러 120K 장문에서 발생하던 sticky CUDA 오류를 `next_multiple_of(8)` 정렬 + `idx_multi` 방어 검사 + 단위 테스트로 근본 해결.
- **SSE 스트리밍 에러 로깅 및 평가기 파싱 보강 (`crates/ds-server/src/main.rs`, `scripts/eval/http_client.py`)**: 스트리밍 실패 시 `[ds-server][sse-error]` stderr 출력 추가, `EvalClient.stream_chat`에서 SSE `error` 청크를 정상 감지하도록 수정.

### 성능 실측 (Benchmarks, RTX 3090 24GB `sm_86` 단독, 19 cubin 전원 `spill 0 B · stack 0 B`, `cargo test --workspace` 588/588 PASS)
- **`Hy4.1-flash-FITQ2-3.05bpw` (`84 GiB`, Xeon E5-2678 v3 + 128 GiB DDR3 + PM981 NVMe, 운영 기본값 `ctx=131072`, VRAM `22.72 GiB`)**:
  - **공식 7대 축 실기 (`dolsoe_eval.py`):** NIAH 32K `3/3 (17.91s)` · 64K `3/3 (33.21s)` PASS · Tokenizer `5/5` 0오차 PASS · Tools 툴콜링 `4/4` 결함 `0`건 · Quality JSON `5/5`·가나 `0`·깨진 UTF-8 `0` · SpeedBench 고정 12문항 **`12/12 PASS`**.
  - **SpeedBench Standard 8분야 개별 Decode `tok/s` (Thinking ON / Thinking OFF / 2K Prefill):**
    - `prose`: **38.07** / 38.22 (`988.2`) · `code`: **39.52** / **59.77** (`954.4`) · `json`: **41.55** / **54.43** (`1,015.5`) · `random`: **37.46** / 22.50 (`938.7`) · `literature`: **32.33** / 25.40 (`1,028.7`) · `pattern`: **44.04** / **65.16** (`934.6`) · `math`: **40.36** / **51.91** (`952.7`) · `reasoning`: **44.31** / 41.40 (`1,000.2`).
    - 최저/중앙/최고: ON `lit 32.33 / math 40.36 / reas 44.31` · OFF `rand 22.50 / reas 41.40 / pat 65.16 tok/s`.
  - **SpeedBench Hard 120K (`120,021` tok, `256` 출력):** TTFT **`139.38s`**, Prefill **`869.66 tok/s`**, Decode **`34.21 tok/s`** (`tpot 29.23ms`) PASS.
  - **LongCTX 공식 곡선 (자유 서술 96토큰, `axis_speedbench.py --only-longctx`):**
    - 콜드: `2K 627.1 (dec 22.1)` · `8K 865.2 (dec 20.9)` · `16K 982.6 tok/s (dec 22.1)`.
    - 누적 `2K→96K`: 프리필 `644.1~901.2 tok/s`, 멀티턴 캐시 적중률 `49.6~79.0%` (`cached_tokens` 정확 보고), 디코드 `28.5 → 64K 30.0 → 96K 19.5 tok/s` (유지율 `68.6%`).
  - **엔진 직접 계측 (`cap=132096`):** 8K 웜 무손실 **`1,180.2`** / `pf_bias=0.2` **`1,305.6 tok/s`**, 128K AR **`29.06`** / `fix:2` **`47.96 tok/s`**, 고속 `r=4 dyn` **`84.63 tok/s`**, 4bpw 회귀 골든 `0/483,328` (`cos 0.9999323580`).
- **`Qwen4-35B-A3B-FITQ2` 전후 개선 실측 (`v3.0.1` → `v3.1.0`, 동일 `seed=17`, `AR==Spec 3/3`, `Fixed 12/12 PASS`):**
  - `Qwen4 3.75bpw` (`24GB`, 자동 `256K→384K`, `22.11 GiB`): SpeedBench 8분야 **`+13.7% ~ +56.1%`** (`rand 122.5→191.3`, `lit 150.6→226.1`, `prose 175.0→264.6`, `json 219.2→328.5`, `pat 248.8→329.1`, `reas 301.7→385.7`, `math 275.3→398.8`, `code 372.5→423.7 tok/s`), **AR 128tok `122.03 → 165.77 tok/s (+35.8%)`**, **16K 콜드 PF `4,526.0 → 6,951.6 tok/s (+53.6%)`**, GPU 단독 AR `6.97→6.00 ms` / Verify `10.50→9.01 ms`.
  - `Qwen4 1.75bpw` (`12GB 11776`, 자동 `256K`, `11.39 GiB`): SpeedBench 8분야 **`+25.2% ~ +85.0%`** (`rand 123.2→228.0`, `lit 176.8→275.8`, `prose 187.2→300.1`, `reas 253.5→345.3`, `json 241.9→358.1`, `pat 306.3→383.4`, `code 278.6→394.0`, `math 284.3→484.0 tok/s`), **AR 128tok `131.95 → 186.30 tok/s (+41.2%)`**, 16K PF `3,653.8 → 3,761.8 tok/s (+3.0%)`, Verify GPU `8.66→7.60 ms (-12.2%)`.
- **기존 `Muse 3.8bpw` 실기 회귀 0 검증 (동일 `ds-server` + 미수정 18 cubin 바이트 동일):**
  - `Muse 3.8bpw` (`1M INT8`, `21.57 GiB`): `AR==Spec 3/3`, 16K PF `2,954.8`, SpeedBench `seed=17` **12/12 PASS** (`math 322.0` / 중앙 `lit 476.7` / 최고 **`code 516.1 tok/s`**).

## [3.0.1] - 2026-12-27 (패치 업데이트 — Qwen4 12GB 256K 자동 승격 · Muse 27ms 그룹 융합 · 비전 지연 로딩 · 폴백 고속화)

### 개선 및 수정 (Changed / Fixed)
- **Qwen4 12GB `256K` 자동 승격 (`kernels/sm86/qwen4_{layers,prefill,qsa}_sm86.cu`, `crates/ds-cuda/src/qwen4_*.rs`, `crates/ds-models/src/models/qwen4/gpu_runtime.rs`)**:
  - INT8 KV 스케일(`ks`/`vs`)을 `FP32 → FP16`으로 전환(`-160 MiB @ 256K`, CUDA 153함수 `stack 0 B · spill 0 B`)하고, 12GB 예산에서 `chunk_m=512` 자동 적용(`-504 MiB`) 및 `fitq2_ctx()` 하한을 **`256K (262,144)`**로 승격했습니다.
  - 실측(RTX 3090 `290 W`): `Qwen4 1.75bpw` 12GB 예산(`DS_VRAM_BUDGET_MIB=11776`, `DS_QWEN4_CTX` 미지정) 자동 **`256K`**, 요청 후 VRAM **`11.46 GiB`**(`≤ 11.5 GiB`), AR **`155.18 tok/s`**, Spec 최고 **`472.37 tok/s`**, 16K 콜드 PF `4,510 tok/s`, `AR == Spec` **4/4**, `512²` 비전 `+0 B`. `Qwen4 3.75bpw` 24GB 자동 `256K` VRAM **`20.77 GiB`**, AR `142.11`, Spec 최고 `478.47`, 16K PF `7,158 tok/s`, `AR == Spec` **4/4** (회귀 0).
- **Muse FITQ 2.0 그룹 융합 · 1-웨이브 `CTAS=136` · 1-Pass `lm_head` argmax (`kernels/sm86/fitq2_sm86.cu`, `crates/ds-cuda/src/{fitq2_exec,muse_gpu_exec}.rs`)**:
  - 혼합 비트율 그룹 융합 커널 `fitq2_mma_m16_fused_group_kernel` (`Q+G+K+V` 4→1회, `Gate+Up` 2→1회, `M=1..16` 공용 → `AR==Spec`) + SM86 2-CTA/SM(164 CTA) 1-웨이브 정렬 기본값 `DS_FITQ2_SPLITK_CTAS=136` (`Q+G+K+V` 68×2=136, `O/down` 52×3=156) + `fitq2_plain8_lmhead_m16_kernel` Greedy 1-Pass `block_argmax` 융합(`25.8 MB` DRAM 왕복 제거, 전 함수 `stack 0 B · spill 0 B`)을 적용했습니다 (`POSTMORTEM.md` C14).
  - 실측(`Muse 3.8bpw`, RTX 3090 `290 W`): Spec round **`28.6~28.9 → 27.15~27.76 ms`**, AR **`45.88 → 46.67 tok/s`** (`21.42~21.81 ms`), **`AR == Spec` 4/4 일치**, `SpeedBench seed=17 ThinkON` 8분야 **`mean 446.8 → 463.3 · med 469.2 → 490.1 tok/s`** (`prose 523 · reasoning 521 · code 519 · literature 490 · pattern 489 · json 439 · random 439 · math 287`).
- **FITQ 2.0 `fq6` 비전 지연 로딩 (`crates/ds-models/src/engine.rs`)**:
  - 기동 시 304텐서 CPU 역양자화(`+10 s`)를 생략하고 첫 이미지 요청 시 1회 로드하도록 전환해 텍스트 전용 부팅(워밍업 포함)을 **`17 s → 6.79 s`**로 단축했습니다(비전 1회차 `10.46 s`, 2회차 **`0.88 s · +0 B`**).
- **FITQ 2.0 드래프터 `plain8` 폴백 고속화 & 비전 로그 명확화 (`crates/ds-cuda/src/muse_gpu_exec.rs`, `crates/ds-models/src/engine.rs`)**:
  - `DS_DRAFT_SVD_HEAD=0`·`lmhead_svd512.bin` 미적재·`topkp=true` 폴백 경로에 `fitq2_plain8_lmhead_m16_kernel`을 직결해 `SVD=0` 라운드를 **`35.4 → 30.76 ms`**로 단축했습니다 (`POSTMORTEM.md` C13).
  - 비전 부팅 로그의 `max_tokens 1024→863`을 `vision_image_tokens 1024→863 (지연 로딩 · 텍스트 출력 max_tokens와 무관)`으로 명확화했습니다.

## [3.0.0] - 2026-12-27 (메이저 업데이트 — FITQ 2.0 16종 통합 엔진 · Muse 3.8bpw 7/7 ALL PASS · Qwen4 3.75/1.75bpw)

### 추가 (Added)
- **FITQ 2.0 16종 통합 코덱 SM86 엔진 (`kernels/sm86/fitq2_sm86.{cuh,cu}`, `fitq2_prefill_sm86.cu`, 17 cubin / 500+함수 전원 `spill 0 B`)**:
  - `fq0p5`..`fq6`, `plain8`, `int8row` 전 포맷과 `fitq_manifest.json` / `.fitq` 자동 분기(FITQ 1.0 100% 하위 호환) 및 FITQ2 본체 + FITQ1 DFlash2 크로스 페어링 지원.
  - **`Muse-Glimmer-1.5-30B-FITQ2-3.8bpw` 실기 완성 (자체 H100 표준 풀품질 변환, Held-out KL `0.011664` · Top-1 `96.83%` · ΔPPL `+0.517%`)**:
    - `fitq2_mma_m16_fused_kernel` (`M=1..16` 공용): 전치 `mma(A=Act[16×32], B=W[8×32])`(셔플 `0`회) + `KB_STRIDE=8*W+4` 32-bank 충돌 제거 + `fq3p5(C=9)`/`fq4p5(C=11)` 3워드 무분기 디코드 + `cp.async.cg` 16B 2-stage 더블버퍼 + `splitk_finish` 416회 제거(Gate/Up `S=1` 직결, `S>=2` `atom.inc` 고정순서 합산, 기본 `CTAS=246`).
    - `fitq2_plain8_lmhead_m16_kernel`: 128행×`M(1..16)` W 1회 읽기 + 2-stage `cp.async` + `block-128` A8 + `s_row` F32 + scale/softcap 1-Pass 융합(`1.58 ms`, `854 GB/s`, `M=1..16` 공용 → `AR==Spec`).
    - 드래프터 Hybrid SVD Shortlist (`lmhead_svd512.bin`, `rot_in=128`, `tail 768-cand top1=100.0%`, `lm_srow_f16` 404 KB) + `scripts/build_lmhead_svd.py` FITQ 2.0 입력 지원.
    - 대형 프리필(`rows >= 48`) cuBLAS INT8 IMMA + `sh[16][9]` SMEM 전치 `fitq2_unpack_s8_fast_kernel` + 3대 1-Pass 융합(`QGKV`, `Gate+Up→SwiGLU`, `O→PostNorm+FfnNorm`).
    - `int8row` 임베딩 4,096행 청크 스트리밍 BF16 VRAM 적재(24GB CUDA Graph 100% ON 유지) + `plain8` `lm_head` 패딩 시 아레나 중복 적재(`1.34 GiB`) 제거.
    - **FITQ 2.0 `fq6` 비전 Zero-VRAM 온디맨드 (`VisionSource::Fitq2`)**: `VISION.*` 부호 텍스트 VRAM 제외 + 최대 16스레드 병렬 역양자화/역-FWHT128로 호스트 힙 BF16 적재(상주 VRAM `+0 B`).
  - **`Qwen4-35B-A3B-FITQ2` (`3.75bpw` 24GB 메인 + `1.75bpw` 12GB 확장)**:
    - `MADV_RANDOM` 적용(PLE 38 GB readahead 폭풍 제거, 콜드 랜덤 Hard +81~86%), `ds_core::paths`(`~/`·상대경로 보강), `fitq2_q4_grouped_kernel` 0 spill (`__launch_bounds__(256, 1)`).
  - **FITQ 1.0 하위 호환 근본 수정**:
    - `Qwen4 FITQ 1.0 3.20bpw` `AR != Spec` 근본 해결(`2/4 → 4/4`, AR `139 → 143 tok/s`).
    - `Muse FITQ 1.0` Pinned 비동기 D2H 오버랩(`2K 2,452 → 3,137 tok/s`), `fa2_decode_screen_merge` 병렬화(`5.7×`), `T=0` 결정론 복구.
    - `scripts/eval/axis_speedbench.py` `_resolve_tokenizer` 디렉토리 모델 경로 지원.

### 성능 실측 (Benchmarks, RTX 3090 24GB `290 W` 단독, `v3.0.0` 최종 바이너리, 510 tests PASS)
- **`Muse-Glimmer-1.5-30B-FITQ2-3.8bpw` (24GB 메인, `1M` ctx, VRAM `15.79 / 21.58 GiB`, `draft_svd: true`, `vision: true`)**:
  - **공식 7대 축 `7/7 ALL PASS`**: Health · Integrity · Quality(한자 `0`·가나 `0`·반복 `0`·length `0`·JSON `5/5`) · NIAH 32K `3/3` (`5.39 s`) / 64K `3/3` (`10.53 s`) · Tools `4/4` · Tokenizer `0`오차 · SpeedBench `12/12`.
  - **SpeedBench Standard 8분야 개별 Decode `tok/s` (Thinking ON / OFF / 2K Prefill)**:
    - `prose`: **487.59** / 151.25 (`2,852.5`) · `code`: **413.29** / **469.16** (`2,864.5`) · `json`: **460.84** / 312.88 (`2,858.6`) · `random`: **467.89** / 142.70 (`2,854.4`) · `literature`: **466.62** / 135.46 (`2,840.1`) · `pattern`: **282.82** / **506.72** (`2,859.4`) · `math`: **405.83** / 213.16 (`2,860.1`) · `reasoning`: **498.53** / 236.32 (`2,855.2`).
    - Hard `130,816` tok (3/3): Decode **`136.15 tok/s`**.
  - 고정 4프롬프트 (`T=0`, 128tok): AR **`45.88 tok/s`** (`21.79 ms/tok`), Spec round **`28.23~28.60 ms`** (ko `101.1` / py `178.9` / math `203.4` / en `117.1 tok/s`), **`AR == Spec` 4/4 일치**.
  - 순수 콜드 프리필 (`cached=0`): 2K `2,541` · 16K `3,026` · 32K `3,048` · **128K (`127,403` tok) `3,097 tok/s`** (`wall 41.3 s`, VRAM `21.59 GiB`) · 32K 2회차 Prefix 캐시 100% 히트 **`TTFT 76.1 ms` (`133×`)**.
  - Zero-VRAM 비전 (`fq6`): `512×512` **`0.998 s` (`+0 B`)**, FHD `1920×1080` **`2.869 s` (`+0 B`)**.
- **`Muse-Glimmer-1.5-30B-FITQ2-3.8bpw` (16GB 확장, 기본 `1M`, `DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024 DS_KV_RESIDENT=65536`)**:
  - VRAM **`14.96 GiB`**, **`1M` (`1,048,576`, `Near 64K`)**, `draft_svd: true`, `vision: true`, 16K PF **`2,312 tok/s`**, Spec **`29.4 ms`** (`59~284 tok/s`), `512×512` 비전 `1.14~1.24 s` (`+0 B`).
- **`Qwen4-35B-A3B-FITQ2-3.75bpw` (24GB 메인, 동일 최종 바이너리 회귀 0) & `1.75bpw` (12GB 확장)**:
  - `3.75bpw`: VRAM `15.87 / 20.86 GiB` (`256K` 자동) · `384K` 수동(`DS_QWEN4_CTX=393216`) **`22.36 GiB`** (`free 1.20 GiB`) 안정 동작, AR **`142.3 tok/s`** (`7.03 ms`), Spec `12.0~12.6 ms` (ko `184.0` / py **`462.9`** / json `181.9` / en `151.5 tok/s`), 16K PF **`7,087~7,180 tok/s`**, `512×512` 비전 **`0.334 s` (`+0 B`)**, **`AR == Spec` 4/4 일치**.
  - `1.75bpw` (12GB, `DS_VRAM_BUDGET_MIB=11776 DS_QWEN4_CTX=131072`): VRAM **`7.84 / 10.53 GiB`** (`128K`), AR **`155.8 tok/s`** (`6.42 ms`), Spec `104~272 tok/s` (SpeedBench 최대 `517 tok/s`), 콜드 PF 2K `7,488` / 16K **`6,924 tok/s`**, `512×512` 비전 **`1.722 s` (`+0 B`)**, **`AR == Spec` 4/4 일치**.

### 문서 (Docs)
- `README.md`, `docs/USER_CASES.md`, `docs/POSTMORTEM.md`(C10~C12 누적), 세로형 단독 벤치 PNG(`docs/BENCHMARK_v3.0.0_2026-12-27.png`), 커뮤니티 Q&A 릴리스 소개문(`docs/RELEASE_QA_v3.0.0.md`) 작성.

## [2.2.1] - 2026-12-26 (패치 업데이트 — FITQ-t3 SVD LM-Head 지원 · 24GB 병렬 상주 128K 케이스)

### 추가/수정 (Added/Changed)
- **`Muse FITQ-t3` Hybrid SVD Shortlist LM-Head 지원**: `crates/ds-cuda/src/fitq_weights.rs`, `crates/ds-cuda/src/muse_gpu_exec.rs`, `kernels/sm86/dflash2.cu`에 `dflash_shortlist_lmhead_t4_kernel`을 추가해 `FITQ-t3`(`t4` 4-bit LM-Head) 모델에서도 `lmhead_svd512.bin`을 사용할 수 있게 했습니다.
  - 빌드: 15 cubin / 456함수 전원 `spill 0 B` · `stack 0 B`, `cargo test` 472 passed.
  - `AR == Spec` 3/3 무손실, `FITQ-t4` 회귀 0.

### 성능 실측 (RTX 3090 `290 W` 단독, `Muse FITQ-t3` + `DFlash2-FITQ-t2`, 128K, `DS_EMBED_ON_HOST=1`, A/B 동일 조건)
- `DS_DRAFT_SVD_HEAD=0`: 프로세스 `13,466 MiB`, `spark` 8종 평균 `227.75 tok/s`, 4K/16K 프리필 `2,741.5 / 2,615.9 tok/s`.
- `DS_DRAFT_SVD_HEAD=1`: 프로세스 `13,560 MiB` (`+94 MiB`), GPU0 전체 `13,935 MiB` (24GB 중 여유 `~10.6 GiB`), `spark` 8종 평균 `230.04 tok/s`, 4K/16K 프리필 `2,721.8 / 2,599.0 tok/s`.
- `AR == Spec` 3/3 100% 일치, `content` 출력 8/8 일치(추론 포함 원문 7/8, `EN-json` 1건은 T=0 trial 변동). 12GB 극한 환경은 `DS_DRAFT_SVD_HEAD=0`으로 `+0 MiB` 유지.

### 문서 (Docs)
- `README.md` 24GB 병렬 운용 케이스(ComfyUI 등 타 GPU 프로세스 동시 상주 128K, `--tier t3`) 및 `DS_DRAFT_SVD_HEAD` 설명 갱신.

## [2.2.0] - 2026-12-25 (마이너 업데이트 — Qwen4-35B-A3B 공식 지원 · 512K · Zero-VRAM 비전 · O(1) 장문 디코드)

### 추가 (Added)
- **Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw 풀스택 GPU 추론 엔진** (`kernels/sm86/qwen4_*.cu` 6종, `qwen4_*` 321함수 포함 전 15 cubin / 455함수 `spill 0 B`, 기존 Muse 9 `.cu` diff 0줄):
  - 40층 하이브리드 아키텍처(30층 GDN + 10층 FullAttn `16Q/2KV HD256` + 256-전문가 MoE Top-8 + Hyper-Connections + PLE + `KO-Gate` Rank-1 `alpha`) 및 7종 FITQ 코덱(`plain8`/`int8row` 포함) 구현.
  - **DFlash2 5층 투기적 디코딩 + `M=8` Tensor Core 검증창 CUDA Graph + O(1) 장문 QSA TC**: `verify_m8` **`9.270 ms`** (HC 80블록 3대 융합 + `lm_head+KO-Gate` 1커널 융합 + 1-pass 레지스터 Top-K + 병렬 히스토그램 + `commit ∥ ctx` 스트림 병렬화 + `T>0` 불필요 `argmax` 생략) + 디코드 QSA `qwen4_qsa_score_tc_f16` (`blkk` 1회 공유 `8×` 트래픽 절감) + 2패스 `qwen4_qsa_select_f16` 전환(`qwen4_qsa_check` CPU 참조 `cos ≥ 0.999994` PASS), **2K `13.25 ms/rnd` → 135K `13.61 ms/rnd` (`+0.36 ms`, O(1) 장문 디코드)** 달성! 드래프터 **`1.361 ms`**, `T>0` 무손실 Leviathan 거부 샘플링 + 적응형 Spec(`ADAPT_DOWN=0.35`), 호스트 `mmap` 0-alloc(`0.026 ms`), `AR == Spec` **3/3 100% 일치**.
  - **고속 청크 프리필 (`M=4096` 기본) + QSA (`n_kv > 2,051`, 4Q/1KV, budget 2048) + HC `up+mix` 융합**: `INT8 KV` 전 경로 + FP16 QSA `blkk` + 전치 `pf_attn_tc2_i8` + FP16 TC GDN 청크 커널 + `pf_hc_up_mix_i8` (`gate_rot` 21.5 GB/청크 왕복 완전 제거, `hc` 단독 `-13.9%`) + `pf_hc_norm_rht_i8_512` `H_2 ⊗ H_16` 512스레드 병렬화 + 4-정렬 Prefix 풀청크 1방 처리(`-10 ms`).
  - **Zero-VRAM 네이티브 비전 (`kernels/sm86/qwen4_vision_sm86.cu` 9커널 전원 `stack 0 B · spill 0 B`, `crates/ds-cuda/src/qwen4_vision.rs`)**: `model.fitq` 내장 `model.visual.*` 333개 텐서(`428.5 MiB`)를 기존 청크 프리필 스크래치(`y_dn`+`gate_rot`)에 On-Demand 스트리밍해 **상주 VRAM `+0 MiB`**로 27층 ViT(`hidden=1152, heads=16, hd=72, merge=2, out=2048`) + 3D 인터리브 M-RoPE(`q4l_mrope64`, `[11, 11, 10]`) + OpenAI `image_url`(다중 이미지·SSE 포함) 완전 지원. `/health` `"vision": true`.
  - **여유 VRAM 최적화 (`512K` 기본 컨텍스트 + `116 MiB` O(1) GPU Prefix 스냅샷 캐시)**: Linux 헤드리스 24GB 기본 `ctx=524,288` + `INT8 KV` + 다회차 슬라이딩 Prefix 캐시(`DS_PREFIX_CACHE=1`), 피크 VRAM **`22.49~22.96 GiB`** (`≤ 23 GiB`). OpenAI `usage.prompt_tokens_details.cached_tokens` 정확 보고.
  - **Qwen4 전용 채팅·도구 호출 (`crates/ds-core/src/qwen4_chat.rs`)**: 공식 `chat_template.jinja` 100% 일치, `<|vision_start|><|image_pad|><|vision_end|>` 치환, `<think>`/`<tool_call>` 증분 스트림 파싱, `ordered_json`으로 도구 스키마 및 이전 턴 도구 호출 인자 키 순서 원문 보존.
- **모델 자동 분기 & 가용 VRAM 안전 가드 (`crates/ds-server/src/main.rs`, `crates/ds-models/src/models/qwen4/gpu_runtime.rs`)**:
  - `model.fitq` 헤더 64 KiB 내 `"model_type"`(`qwen4*`/`muse*`)으로 폴더명·심볼릭 링크 무관 100% 자동 분기. Muse·Qwen4 모두 파일/디렉토리 경로 양쪽(`model.fitq`/`drafter.fitq`) 지원.
  - `cuMemGetInfo_v2` 가용 VRAM 실측 기반 Qwen4 자동 `ctx` 하향(`>=22.5 GiB → 512K`, Windows WDDM `20~22.5 GiB → 256K`, `17.5~20 GiB → 64K`, 미만 `16K`) + `chunk_m`/`prefix_cache` 가드 + `qwen4_cublas` 명시 로그 + Muse 전용 `gpu_profile`/`far_prefill_warning` 격리.
  - `/health`에서 Muse·Qwen4 공통 `spec_decode`(Muse는 `DS_SPEC_DECODE=1` 실제 활성 여부까지 엄격 반영), `vision`, `kv_dtype` (`Muse:"fp16"`, `Qwen4:"int8"/"fp16"`), `prefix_cache` 실측값 정확 노출.

### 성능 실측 (Benchmarks, RTX 3090 `290 W` 단독 실측, `Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw` + `DFlash2`)
- **SpeedBench 1.0.0 Standard 8분야 개별 Decode & Prefill `tok/s` (Thinking ON, 초기 `2C-2A` → `v2.2.0`)**:
  - `prose`: `107.91 → 221.33` (`+105.1%`) · `code`: `155.65 → 252.18` *(시드2 `366.8`)* · `json`: `136.83 → 241.99` *(시드2 `267.4`)* · `random`: `88.62 → 162.85` (`+83.8%`) · `literature`: `114.23 → 169.45` *(시드2 `206.2`)* · `pattern`: `153.08 → 260.67` (`+70.3%`) · `math`: `100.52 → 363.06` (`+261.2%`, 시드2 `397.0`) · `reasoning`: `165.36 → 411.90` (`+149.1%`).
  - Standard 2K Prefill (Estimated): **`8,539.5 ~ 8,770.7 tok/s`** (`TTFT 300.6 ms`).
  - 고정 `T=0` 256토큰 (`enable_thinking=false`): 한국어 산문 **`140.4`** · 파이썬 코드 **`313.8`** · JSON **`420.7 tok/s`**, `AR == Spec` **3/3 100% 일치**.
  - 고정 12문항: **12/12 PASS** · Hard 128K (`135,707` tok): Prefill **`7,821.6 tok/s`** (`+48.6%`, `TTFT 17.41 s`).
- **장문 콜드 프리필 · O(1) 장문 디코드 · NIAH 3바늘**: 풀 32K 청크 **`8,364.3 tok/s`** · NIAH `32K 8,064` / `128K 8,208` (`7.19 s`) / `256K 7,989` (`15.04 s`, **Dec `327~336 tok/s`**) / **`500K(490,002 tok) 6,435 tok/s` (`Dec 232.1 tok/s`, 피크 `22,921 MiB`)**, 32K·128K·256K·**500K NIAH 3바늘 전부 `3/3` Exact Match**. 동일 코드 256토큰 디코드 `2K(1,664 tok) 13.25 ms/rnd (305.3 tok/s)` vs `135K(133,454 tok) 13.61 ms/rnd (317.7 tok/s)` (컨텍스트 80배 증가에도 `+0.36 ms`).
- **O(1) GPU Prefix 캐시 (`+116 MiB`)**: 42K TTFT `5.52s → 98.5 ms` (`56.1×`), 160K `21.56s → 144.2 ms` (`149.5×`), 3턴 슬라이딩 `494.5ms (0) → 285.1ms (944/999) → 258.0ms (996/1049)`.
- **Zero-VRAM 비전 실기 (RTX 3090, 512K INT8 KV 기동 상태 `22,869 MiB`)**: `512×512` 도형·색상 **`0.921 s`**, OCR(`640×256` `"HELLO 1234"`/`"TEST 9876"`) **`0.274~0.299 s`**, FHD `1920×1080` 4사분면+`"512K"`(`1,059 tok`) **`2.391 s`**, 다중 이미지 2장 SSE **`0.422 s` (`TTFT 0.362 s`)**, 후속 텍스트 **`0.157 s`** — 피크 VRAM **`22,873~22,891 MiB`** (상주 `+0 MiB`).
- **Muse-Glimmer 회귀 0 게이트 (동일 바이너리)**: 6대 축 **6/6 PASS**, 비전+텍스트 스모크 PASS (`'Red circle'` `0.724 s`, `'156'` `0.158 s`), 15K NIAH **3/3 (`5.06 s`)**, `AR == Spec` **3/3 전체 바이트 일치** (`ko 405 / code 847 / math 375`), 피크 VRAM `22,901 MiB` (회귀 0).

### 문서 (Docs)
- `README.md`에 Qwen4 `v2.2.0` 단독 평가 벤치마크 표·PNG([`docs/BENCHMARK_QWEN4_v2.2.0_2026-12-25.png`](docs/BENCHMARK_QWEN4_v2.2.0_2026-12-25.png)), 운영 OS × GPU VRAM별 Qwen4 권장 `ctx` 가이드 표, 모델 자동 분기 규칙, Zero-VRAM 비전·기동 예시 3종 및 Qwen4 전용 환경변수 표 추가.

## [2.1.5] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **24GB+ 자동 `DS_KV_RESIDENT` (`512K`/`256K`) — 장문 기본 구성 모순 해소** (`crates/ds-cuda/src/gpu_profile.rs`)
  - 원인: `gpu_profile.rs`가 `12G`=`16384`, `16G`=`65536`은 자동 주입하면서 `24G+`는 아무것도 주입하지 않아 `config.rs` 기본값 `32,768`(32K)으로 떨어졌습니다. `DS_FA2_SPARSE_TOPK=0`(전부 읽기) 장문은 32K 초과 구간이 Far KV PCIe 전량 읽기로 급락해 90K가 180초 타임아웃(`504`)이 됐습니다.
  - 수정: `resolve_with_free(vram_mib, free_vram_mib, sm_count, get)`를 추가하고 `apply_from_env()`가 CUDA 디바이스 0의 `cuMemGetInfo_v2`로 가용 VRAM을 실측합니다. `24G` 등급에서 `DS_VRAM_BUDGET_MIB`와 `DS_KV_RESIDENT`를 모두 미지정하면 가용 VRAM `>= 23,000 MiB` → `524288`(512K), 미만(Windows WDDM·모니터 연결) → `262144`(256K)를 자동 주입합니다. `DS_MAX_CONTEXT` 지정 시 `near_def.min(max_ctx.max(1))`로 상한을 클램프하고 사용자 환경변수는 항상 최우선입니다.
  - 단위 테스트 4종 추가: 24G 고속(24,000 MiB) `524288`, 24G 저여유(21,500 MiB) `262144`, `DS_MAX_CONTEXT=131072` 클램프 `131072`, 사용자 `DS_KV_RESIDENT=65536` 유지. 기존 12G/16G 테스트 전원 통과.
  - **실측 (RTX 3090 290W, GPU0, `DS_KV_RESIDENT` 미지정, `DS_FA2_SPARSE_TOPK=0` + `DS_MAX_PROMPT_TOKENS=131072`, `scripts/needle_9q.py` 90K 3문항 20/50/80%)**:
    - 기동 로그: `[gpu-profile] vram=24124 MiB, sm=82, tier=24G, budget=none, host_embed=false, ddtree=true, m_cap=4096, near=524288, low_sm=false`
    - `/health`: `"version":"2.1.5"`, `"ready":true`, `"cublas":true`, `"draft_svd":true`, `vram_used_bytes=23631888384` (`~22,537 MiB`)
    - Before(`v2.1.4`, `near=32768`) → After(`v2.1.5`, `near=524288`, `DS_BLOCK_KV=0`): `0/3`(3문항 전부 180s `504` 타임아웃) → **`3/3` 정답** (wall `37.4s` / `38.0s` / `39.4s`; prefill `2,423.7` / `2,386.2` / `1,256.3 tok/s`; `engine_round_ms` `30.2` / `28.7` / `29.1 ms`).
- **A. `T>0`에서 도구 호출 에이전트가 "확인하겠습니다"만 말하고 멈춤** (`crates/ds-models/src/engine.rs`, `crates/ds-core/src/chat_template.rs`)
  - 1차 증거: 원시 토큰/원문(`DS_DEBUG_RAW_TOKENS=1`)과 호스트 전체 어휘 확률(`DS_DEBUG_STRUCT_PROBS=1`)에서, `to=commentary` 안내문이나 `to=self` 사고 **직후 `<|eot|>`(200008)** 가 뽑혀 턴이 끝남(예: 안내문 직후 `p_eot=0.82`, 사고 직후 `0.96`). 공식 템플릿은 이 두 수신자의 메시지를 항상 `<|eom|>`으로 닫고 다음 메시지를 잇는다(`end_turn=false`). `T=0`은 argmax가 `<|eom|>`을 고르는 경우가 많아 가려지고, `T>0`은 이 꼬리가 뽑힌다.
  - 샘플러 자체는 정상: 같은 시나리오에서 호스트 전체 어휘 기준 샘플러와 GPU Top-K/Top-P 샘플러의 조기 중단이 12회 중 5회/5회로 구분되지 않음(`top_k=0` → 상위 64 절단 차이도 영향 없음). AR/선형 체인/DDTree 모두 동일하게 발생.
  - 수정: 형식 가드. `to=self`/`to=commentary` 직후 `<|eot|>`는 확정하지 않고 `<|eom|>`으로 바꿔 **같은 요청 안에서 이어 생성**(Prefix 캐시 LCP로 KV 재사용, 요청당 최대 8회, `DS_EOM_GUARD=0`으로 끔). 도구 호출·`to=user` 최종 답변의 `<|eot|>`는 그대로 종료.
  - 별도 발견·수정: 도구 스키마 JSON 키가 `serde_json` 기본 동작으로 **알파벳순**으로 렌더링되어 공식 템플릿(`tojson`, 요청 순서 유지)과 프롬프트가 달랐음(`"type"`이 `required` 뒤로 밀림). 새 크레이트 없이 키 순서 보존 파서(`ordered_json`)로 도구 스키마·이전 턴 도구 호출 인자를 요청 원문 순서대로 렌더링해 공식 jinja 렌더와 4개 케이스 바이트 일치.
- **B. `DS_FA2_SPARSE_TOPK=0` 장문(70K~90K) 질의 실패** — 코드 결함이 아닌 구성/성능 한계로 규명, **기동 경고 추가**
  - 정확도는 Near(`DS_KV_RESIDENT`≥프롬프트)에서 9/9(Dense/Sparse 160 모두). 기본값 `DS_KV_RESIDENT=32768`이면 32K 초과 프리필이 Far KV를 PCIe로 전량 읽어 처리량이 급락(20K `3,004` → 64K `891 tok/s`)하고 90K는 기본 `DS_REQUEST_TIMEOUT_SECS=180`을 넘겨 `504`가 된다(70K/80K 6개 성공 + 90K 3개 실패 = "9개 중 6개").
  - 별도 관찰: `DS_BLOCK_KV=1`(기본) 연속 질의에서 70K 1문항이 토큰 1개 누락(`DPCF-66131`→`DPC-66131`). 같은 문항이 `DS_BLOCK_KV=0`에서는 정답. 블록 KV 조립은 문맥이 달라진 블록을 재사용하는 근사 설계라 기본값 변경은 보류(팀장 결정 필요).
  - 수정: `DS_FA2_SPARSE_TOPK=0`이고 `DS_MAX_PROMPT_TOKENS > DS_KV_RESIDENT`이면 `[far-prefill] 경고:`로 원인과 대처(`DS_KV_RESIDENT` 상향·타임아웃 상향·`DS_FA2_SPARSE_TOPK=64`)를 출력. `v2.1.5`의 24GB+ 자동 `524288`/`262144` 주입으로 24GB 카드는 별도 설정 없이 90K+ 구간을 Near로 처리합니다.
- **C. `lmhead_svd512.bin` 누락이 조용히 폴백** (`crates/ds-cuda/src/fitq_weights.rs`, `crates/ds-server/src/main.rs`)
  - `DS_SPEC_DECODE=1`인데 SVD 헤드 파일이 없으면 기동 로그에 `[fitq-svd] 경고:`(속도 영향 `~125 → ~70 tok/s`·내려받기 안내)를 출력, 읽기 실패/형식 불일치도 경고. `/health`에 `"draft_svd": true|false` 추가, README 체크리스트 4번 추가.

### 문서 (Docs)
- **README 최적 기동 가이드 개편**: 기존 「시스템 사양별 권장 기동 가이드」를 **「운영 OS · 상태 × GPU VRAM (`24GB` / `16GB` / `12GB`) 최적 기동 가이드」**로 정비해 Linux 헤드리스/Docker, Linux 데스크톱·모니터 연결, Windows 11 WDDM별 `DS_MAX_CONTEXT`·`DS_KV_RESIDENT`·`DS_VRAM_BUDGET_MIB`·`DS_RAM_KV_CACHE_MIB` 복사-붙여넣기 값을 제시했습니다. 자동 감지 기본값 요약표(`24G`: 가용 VRAM `>= 23000 MiB` → `524288`, 미만 → `262144`)과 정확도 우선 옵션(`DS_FA2_SPARSE_TOPK=0`+`DS_KV_RESIDENT`, `DS_BLOCK_KV=0`, `DS_EOM_GUARD`) 안내를 추가했습니다.

### 추가 (Added)
- 진단 환경변수 `DS_DEBUG_RAW_TOKENS=1`(요청별 확정 토큰 ID·원문), `DS_DEBUG_STRUCT_PROBS=1`(호스트 샘플링 경로의 `<|eom|>/<|eot|>/<|start|>` 확률).
- 측정 스크립트 `scripts/agentic_sampling_bench.py`(도구 호출 12시나리오 샘플링 대조), `scripts/needle_9q.py`(70K/80K/90K × 20/50/80% 바늘 9문항).

## [2.1.4] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **이슈 [#3](https://github.com/Felix-lee86/DS_SM86/issues/3): `tokenizer.json` 경로 사전 토큰화 정규식 누락 수정** (`crates/ds-core/src/tokenizer.rs`)
  - 원인: `Tokenizer::from_json_str`이 `pre_tokenizer`의 `Split` 정규식을 읽지 않고 `muse_pattern: None`으로 하드코딩해, GPT-2 방식 `pretokenize`가 사용되고 `muse_pattern` 전용 '완전 일치 토큰 우선(`ignore_merges`)' 처리도 빠졌습니다.
  - 수정: `extract_split_regex(pre_tokenizer)` 헬퍼로 `Sequence`의 `pretokenizers` 배열에서 첫 `Split`의 `pattern.Regex`(또는 단일 `Split`)를 추출하고, 마지막 공백 전방 탐색 `\s+(?!\S)|\s+`는 분리형 팩 경로와 동일하게 `muse_pretokenize`가 처리하도록 컴파일해 `muse_pattern`에 설정합니다. 정규식이 없는 일반 `tokenizer.json`은 기존 폴백을 유지합니다.
  - 부수 효과: `muse_pattern`이 켜지면서 `vocab` 완전 일치 토큰 우선(`ignore_merges`)도 함께 복원됩니다.
- **단위 테스트 추가**: `Sequence([Split(Regex), ByteLevel])` 로드·들여쓰기/연속 줄바꿈/기호/`snake_case` 사전 토큰화, 단일 `Split`, 정규식 없는 폴백 검증.

### 실측 — Before(`v2.1.3` `ef32e20`) vs After(`v2.1.4`) vs 공식 HF `tokenizers` 0.22.2
서버 CPU 전용(`CUDA_VISIBLE_DEVICES=""`), `Muse-Glimmer-1.5-30B-FITQ-t4/tokenizer.json`, `add_special_tokens=False`.

| 케이스 | 공식 HF | Before v2.1.3 | After v2.1.4 | After ID 100% 일치 |
|---|---:|---:|---:|---|
| 들여쓴 파이썬 코드 | 200 | 230 | **200** | **100% (200/200)** |
| 연속 줄바꿈 | 120 | 160 | **120** | **100% (120/120)** |
| 기호가 많은 코드 | 180 | 210 | **180** | **100% (180/180)** |
| `snake_case` 이름 | 71 | 121 | **71** | **100% (71/71)** |
| 한국어+영어+탭 혼합 다중 턴 채팅 | 630 | 690 | **630** | **100% (630/630)** |
| 실제 대형 소스 `tokenizer.rs` 전체 | 17,349 | 21,423 | **17,349** | **100% (17,349/17,349)** |

## [2.1.3] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **Docker 환경 `libcublas.so.12` 미로드 프리필 4.2배 저하 근본 해결**: `crates/ds-cuda/src/cublas_bf16.rs`가 상대 이름 `"libcublas.so.12"`만 `dlopen`하던 문제를 수정해 표준 CUDA 경로(`/usr/local/cuda/lib64`, `/usr/local/cuda/targets/x86_64-linux/lib`, `/usr/lib/x86_64-linux-gnu`, CUDA 12/13 경로)를 순서대로 자동 탐색합니다. `DS_CUBLAS_PATH` 최우선, `CUDA_HOME`/`CUDA_PATH` 환경변수 기반 경로(Windows `%CUDA_PATH%\bin\cublas64_12.dll`)도 함께 탐색합니다.
- **cuBLAS 로드 가시성·진단 강화**: 로드 성공 시 최초 1회 `[cublas] 활성: <경로>`를 출력하고, 모든 후보 실패 시 `[cublas] 경고: libcublas.so.12 로드 실패 → 프리필 저속 폴백`(마지막 오류 + `DS_CUBLAS_PATH` 설정 가이드)을 출력합니다. `/health` JSON에 `"cublas": true/false` 필드를 추가했습니다.
- **성능 회복**: `LD_LIBRARY_PATH` 미설정 Docker에서 cuBLAS INT8 프리필이 조용히 꺼져 `736 tok/s`로 저하되던 문제가 해소되어 `3,000+ tok/s` 고속 프리필을 회복합니다.

## [2.1.2] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **`DS_DEFAULT_MAX_TOKENS` 기본값 `4096 → 8192` 상향**: 내장 UI `Max Tokens` 기본값도 `2048 → 8192`로 상향해 `high` 추론 중 `finish_reason: "length"` 절단을 해소했습니다. 동일 LRU 코딩 질문에서 `2048`일 때 `finish_reason=length, content 0자`로 추론만 하다 끝나던 문제가 `8192`에서 `finish_reason=stop, 3,252 tok, 추론 7,098자 + 본문 4,351자`로 정상 완결됩니다.
- **내장 UI(`ui/index.html`) 인터랙션 복구·안내 추가**: `⚙ 설정` 드로어 토글(`#settings-toggle`), 기본값 초기화(`#reset-settings`), 추천 칩(`#chips`), 스크롤 점프(`#jump`) 리스너와 관련 CSS를 복구하고, 추론 강도에 `XHigh` 버튼을 추가했습니다. 스트리밍 완료 시 `finish_reason: "length"`이면 경고 배지(`길이 제한 도달 (max_tokens)`)를 표시하고, 본문 없이 추론만 있는 경우 `Max Tokens` 상향·추론 강도 완화 안내를 표시합니다.

## [2.1.1] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **`DS_FA2_SPARSE_TOPK=64` 장문 스파스 프리필 바늘 누락 4대 결함 수정** (`fa2_sparse_screen_blocks_kernel` 재작성):
  1. `DS_FA2_RAD_ALPHA`(기본 `0.25`, `0.0~2.0`)로 `q·mean`과 `|q|·radius`를 분리 누산(`(cm + rad_alpha·cr)·(qsc·ks)`).
  2. `sScores`/`sHist` 제거 + 워프(헤드)별 Top-16 단일 패스 혼합 합집합(전역 점수순 절반 + 헤드별 라운드로빈 절반 + 1위 인접 `±1`, 총 `k_cap` 유지).
  3. 범위 밖 패딩 행 `-inf` 가드(0 패딩이 음수 점수를 덮어쓰던 문제 수정).
  4. 마지막 64행 그룹은 마지막 질문 토큰에 정렬해 샘플링(4칸 간격 샘플링의 꼬리 토큰 누락 수정).

### 성능·정확도 실측 (RTX 3090 290W, `DFlash2-FITQ-t2`, `T=0`)
- **고난도 3바늘 분산 36문항(`sp3`, 15%/50%/85%, 55K·100K)**: Sparse64 **`13/36 (36.1%) → 25/36 (69.4%)`** (Dense 기준선 `27/36`의 92.6%).
- **`s2-100k-sp3`**: **`0/3 → 3/3`** (`3,101 tok/s`, `34.7s` vs Dense `46.9s`).
- **스위트 1**: **5/5 유지** (Dense 대비 `+15~36%` 고속 프리필 유지, `Before-Sparse64` 대비 ±1%).
- **단문 `DS_SPEC_DECODE=0/1`**: 8/8 일치.
- **자원**: SMEM `45,592 → 30,728 B` (`-15 KiB`), `spill 0 B` (cubin 9개 / 132함수).
- 상세: [`docs/FA2_SPARSE_SCREEN_FIX_2026-12-24.md`](docs/FA2_SPARSE_SCREEN_FIX_2026-12-24.md).

## [2.1.0] - 2026-12-24 (마이너 업데이트 — 기능 추가·성능 개선·버그 수정)

### 추가 (Added)
- **OpenAI API 7종 호환성 완성**: 기본 `max_new_tokens=4096`(`DS_DEFAULT_MAX_TOKENS`), `-1`/`0` 수용, CORS + `OPTIONS 204`, 표준 SSE(`event:` 제거 + `stream_options.include_usage`), `stop` 문자열·배열(본문 채널 전용), `developer`/`tool` role, `finish_reason`(`stop`/`length`/`tool_calls`), `DS_DEFAULT_REASONING_EFFORT=high` + `xhigh` + `/health` 노출.
- **공식 Muse-Glimmer 도구 호출**: `tools` / `tool_calls` / `tool_choice` / `response_format` / `<atem:function_calls>` 파싱 및 스트리밍 `delta.tool_calls` 방출(2턴 E2E 비스트리밍·스트리밍 실기 검증 완료).
- **Near-VRAM `O(1)` Direct Exact-Bound Sparse 디코드**: `DS_NEAR_SPARSE=1`, `DS_DECODE_SPARSE_TOPK=160`, `DS_FA2_SPARSE_TOPK=0`과 독립 동작, `kv_gather` 복사 제거, `verify_sparse_graph` / `tree_verify_sparse_graph` / `decode_sparse_graph` CUDA Graph 슬롯, 1K~12K 단문은 기존 Dense 그래프 유지로 0 회귀·비트 동일.

### 성능 실측 (Benchmarks, RTX 3090 290W, `DFlash2-FITQ-t2`)
- **55K**: `32.80 → 29.33~29.70 ms/rnd` (`-3.1~3.5 ms`)
- **100K**: `37.78 → 29.68 ms/rnd` (`-8.10 ms`, `P1 69.1 → 89.8 tok/s` `+30.0%`, `P3 40.4 → 50.7 tok/s` `+25.5%`)
- **57,176토큰 3종 바늘(45% 위치, Dense 프리필 기준)**: Dense `31.966 ms` vs Near-Sparse `29.713 ms` (3/3 정확 일치 + `tree_verify_sparse_graph` 캡처·재생)
- **1K 단문 6종(P1/P2/P3 + Spark 3종)**: 6/6 비트 동일, `round_ms` 회귀 0
- **기본 드래프터 `DFlash2-FITQ-t2` 유지 확정**: `t4` 대비 전 구간 `draft -0.70~0.85 ms`, Spark 3종 전승, VRAM `-610 MiB`, `lmhead_svd512.bin` 자동탐색 PASS

### 수정 (Fixed)
- 24GB 모드 비전 대형 이미지(`~690토큰` 초과) 스크래치 오류 수정(`mlp_c`에 프로젝터 FP32 출력 포함 + 기동 시 활성화 스크래치 수용 상한 자동 클램프; `1920×1080` PNG 858토큰 HTTP 200 실기 PASS).

### 알려진 이슈 (Known Issues)
- `DS_FA2_SPARSE_TOPK=64` 장문 스파스 프리필의 중간 바늘 누락 문제는 패치 `v2.1.1`에서 해결됨.

## [2.0.0] - 2026-12-23 (메이저 업데이트)

### 추가 (Added)
- **FITQ-t4/t3 아키텍처**: 4-bit Hadamard 회전 가중치(`.fitq`) 전용 `sm_86` 커널 엔진(9개 cubin / 132함수 전원 `spill 0 B`).
- **Zero-VRAM 비전**: 3.84 GB 50층 ViT를 Host RAM에 상주시키고 추론 시에만 기존 프리필 스크래치를 재활용(상주 VRAM `+0~8 MiB`), OpenAI `image_url` 지원.
- **12GB 저-VRAM 지원**: RTX 3060 12GB에서 `FITQ-t3` 기동, `193.5 tok/s` 달성, GPU VRAM 자동 감지·예산 프로파일 적용.
- **1M 컨텍스트**: `512K` Near VRAM + `512K` Zero-Copy Pinned RAM으로 RTX 3090 24GB 단 1장에서 1M(1,048,576) 컨텍스트 구동.
- Release `v2.0.0`에 `lmhead_svd512.bin` 자산 호스팅 및 원클릭 모델 다운로더 제공.

### 검증
- `AR M=1` 대비 **`8/8 LOSSLESS`**, `U+FFFD = 0`, 비전 `3/3 PASS`.
