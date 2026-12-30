# 돌쇠엔진 (DS_SM86) — 단일 GPU 가중치·컨텍스트 초고효율 직접(Direct) Rust + CUDA 추론 엔진

## 목표와 정의

- **목표:** 멀티 GPU·엔터프라이즈 카드 없이 **소비자용 단일 NVIDIA GPU 1장(`sm_86`, 12GB / 16GB / 24GB)**에서 **모델 체급(가중치) × 초장문 컨텍스트(128K~1M) × 실시간 속도**를 동시에 물리 한계까지 끌어쓰는 것.
- **지원 구성 (`v3.3.0`):** 단일 GPU **12GB / 16GB / 24GB** + **2장 멀티 GPU 파이프라인 병렬(PP, 예: 3090+3060)**.
- **AI 에이전트용 안내:** 이 레포를 처음 보는 AI 에이전트는 [`AGENTS.md`](AGENTS.md)(모델·빌드·실행·`/health` 검증 단일 진실원천)를 먼저 읽으세요.
- **정의 (Direct Engine):** Python 런타임·범용 프레임워크 계층 없이 Rust 호스트 + `sm_86` 오프라인 `.cubin`(**21 cubin / 763 테스트 PASS · 전원 `spill 0 B`**)을 직접 구동하며, **FITQ 2.0 16종 통합 코덱(`fq0p5`..`fq6`, `plain8`, `int8row`) + FITQ 1.0 하위 호환** · Zero-VRAM 비전(`+0 B`) · 장문 O(1) 희소/INT8 KV · DFlash2/DFly2.1 투기 디코딩을 단일 바이너리(`ds-server`)에 통합.
- OpenAI/Anthropic 호환 HTTP·SSE API(텍스트·비전 `image_url`·도구 호출)와 내장 한국어 UI 제공, `fitq_manifest.json` / `model.fitq` 자동 포맷·모델 분기.

### VRAM별 가중치 × 컨텍스트 라인업 (`v3.3.0` FITQ 2.0)

| 구분 | 모델 (HuggingFace 공개) | 가중치 / 총 VRAM | 컨텍스트 | 특징 |
|---|---|---|---|---|
| `24GB 하이브리드 (235B MoE · 128K)` | **`Hy4.1-flash-FITQ2-3.05bpw`** *(+128GB RAM·NVMe)* | `84 GiB / 22.72 GiB` | **`128K` 자동** (`INT8 DSA KV`) | **단일 24GB로 235B MoE 실서빙**, SpeedBench `12/12` (ON `32~44` / OFF `23~65` / `r=4 dyn 84.6 tok/s`), Hard 120K `870 PF / 34.2 Dec`, NIAH 32K·64K `3/3`, 멀티턴 재사용 `3.2×` |
| `24GB 메인 (Dense · 1M)` | [`Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw) | `15.79 / 21.57 GiB` | `1M` (`Near 512K`) | **공식 7/7 ALL PASS**, 부팅 `6.79s`(Lazy 비전), Spec `27.15ms` / `516~523 tok/s`, KL `0.0117` |
| `24GB 메인 (MoE · 풀스펙)` | [`Qwen4-35B-A3B-FITQ2-3.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-3.75bpw) | `15.87 / 22.11 GiB` | **`384K` 자동** (`INT8 KV`) | **v3.1.0 대폭 가속**: SpeedBench `191~424 tok/s` (`+14~56%`), AR **`165.8`** (`+36%`), 16K PF **`6,952`** (`+54%`), PLE 100% RAM 상주, Zero-VRAM 비전, QSA |
| `16GB 확장 (Dense · 1M)` | [`Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw) | `13.19 / 14.96 GiB` | `1M` (`Near 64K`) | `DS_EMBED_ON_HOST=1` · `DS_FITQ_PREFILL_ROWS=1024`, 기본 1M · SVD+비전 ON |
| `12GB 원클릭 (Dense · 256K)` | [`Muse-Glimmer-1.5-30B-FITQ2-2.45bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw) | `10.35 / 12 GiB` | `256K` (`Near 32K`, `DS_G12_AUTO_FIT`) | **`v3.3.0` 신규**: 환경변수 0개 · `--drafter-path`만으로 Spec+SVD512 자동 ON, 공식 `8/8 PASS`, SpeedBench `207~283 tok/s`, 40문항 `39/40` (24GB 대비 유지율 `100%`) |
| `2장 PP (3090+3060 / 12G+12G)` | `Muse 3.8bpw` · `Qwen4 3.75bpw` (FITQ2) | Muse `12.5+6.8 GiB` · Qwen4 `11.5+5.3 GiB` | 단독 기동과 동일 | **`v3.3.0` 신규**: `DS_PP_DEVICES=0,1 DS_PP_SPLIT=auto DS_MAX_RUNNING=1`, Muse 36/16층 AR `31.1`, Qwen4 28/12층 AR `101.1~102.0 tok/s`, 커널 수정 0줄 |
| `12GB 확장 (MoE · 256K)` | [`Qwen4-35B-A3B-FITQ2-1.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-1.75bpw) | `7.84 / 11.39 GiB` | **`256K` 자동** (`INT8 KV`) | **v3.1.0 대폭 가속**: SpeedBench `228~484 tok/s` (`+25~85%`), AR **`186.3`** (`+41%`), 16K PF `3,762`, 비전(`+0 B`), `AR==Spec 3/3` |
| `하위 호환 (FITQ 1.0)` | `Qwen4 3.20bpw` · `Muse t4/t3` | `13.46 / 16.0 / 11.0 GiB` | `128K~1M` | 기존 `.fitq` 체크포인트 무변경 자동 분기 지원 |

운영 OS·상태별 기동 프리셋과 케이스별 실행 예시는 [`docs/USER_CASES.md`](docs/USER_CASES.md), 커뮤니티 Q&A 형식 릴리스 소개는 [`docs/RELEASE_QA_v3.3.0.md`](docs/RELEASE_QA_v3.3.0.md)(이전: [`v3.2.0`](docs/RELEASE_QA_v3.2.0.md) · [`v3.1.0`](docs/RELEASE_QA_v3.1.0.md))를 참고하세요.
동시성(`DS_MAX_RUNNING`)·Far KV·공유 Prefix·배치 Spec 파라미터와 하드웨어별 실행 예시는 [`docs/CONCURRENCY_GUIDE.md`](docs/CONCURRENCY_GUIDE.md)를 참고하세요.

**현재 버전:** [`v3.3.0`](https://github.com/Felix-lee86/DS_SM86/releases/tag/v3.3.0) · 변경 이력: [`CHANGELOG.md`](CHANGELOG.md) · 버전관리: `메이저 X.0.0`(아키텍처·양자화 포맷·API 세대 전환) / `마이너 X.Y.0`(하위 호환 신규 기능·성능 트랙) / `패치 X.Y.Z`(버그픽스·문제해결)

---

## v3.3.0 마이너 업데이트 — 12GB Muse 원클릭(2.45bpw) · 2장 멀티 GPU 파이프라인 병렬(PP) · PR #4 비-Linux 빌드

> 측정 환경: `RTX 3090 24GB` (`Muse 3.8bpw`, `290 W`) vs `RTX 3060 12GB` (`Muse 2.45bpw`, `170 W`) 1차 실측 + 2장 PP(`3090+3060`). 단일 바이너리 `ds-server v3.3.0` (**21 cubin 전원 `spill 0 B`**, `cargo test --workspace` 고유 **763 PASS / 실패 0**, 경고 0). 커널(`.cu`) 수정 0줄.

> **v3.3.0 통합 PR (기여: `@jamessmhong-droid` 감사):** #4 비-Linux 빌드 · #9 `/health` OS Host RAM 텔레메트리 + SM 기반 Split-K CTA · #7 Anthropic `/v1/messages` + OpenAI `/v1/responses` · #8 외부 의존성 0 JSON Schema 제약 디코딩 · #5 프리필 청크·디코드 취소 및 클라이언트 단절 전파.

![돌쇠엔진 v3.3.0 24GB vs 12GB 대조 및 2장 PP 공식 성적표](docs/BENCHMARK_MUSE_12G_PP_v3.3.0_2026-12-30.png)

### 1. 12GB 원클릭 — [`Muse-Glimmer-1.5-30B-FITQ2-2.45bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw) (`10.35 / 12 GiB`, `256K`)
- 환경변수 0개, `--drafter-path`만 지정하면 Spec(DFlash2) + SVD512 자동 ON. `DS_G12_AUTO_FIT`이 프리필 `1024행` · Near `32K`를 자동 산정. 공식 **`8/8 PASS`**.
- **SpeedBench 8분야 개별 (Thinking ON, `tok/s`, 평균 단독 표기 없음):**

| 분야 | 24GB `3.8bpw` (3090) | 12GB `2.45bpw` (3060) | 12GB / 24GB |
|---|---:|---:|---:|
| `reasoning` | 498.5 | **272.4** | 54.6% |
| `prose` | 487.6 | **277.6** | 56.9% |
| `random` | 467.9 | **261.5** | 55.9% |
| `literature` | 466.6 | **243.6** | 52.2% |
| `json` | 460.8 | **253.3** | 55.0% |
| `code` | 413.3 | **282.9** | 68.4% |
| `math` | 405.8 | **244.2** | 60.2% |
| `pattern` | 282.8 | **207.2** | 73.3% |

- **LongCTX 프리필 (`tok/s`, 24GB 콜드 / 12GB 누적):** `2K` 2,864 / 1,082 · `16K` 3,026 / 1,087 · `32K` 3,048 / 1,096 · `128K` 3,097 / 790 (12GB `64K` 883 · `96K` 809). 12GB 2K→128K 디코드 유지율 **`98.2%`** (`23.7 → 23.3 tok/s`).
- **Hard 130K (`130,816` tok) 양쪽 `3/3` PASS:** 24GB 디코드 `136.2` vs 12GB `43.6 tok/s`.
- **40문항 지능·도구호출 A/B (`T=0`, `max_tokens=4096`, 절단 0):** 24GB `3.8bpw` **39/40** vs 12GB `2.45bpw` **39/40** — 유지율 **`100.0%`**, 회귀 0 (도구호출 `11/12`·코딩 `10/10`·수학논리 `10/10`·한국어 `8/8` 동일).

### 2. 2장 멀티 GPU 파이프라인 병렬 (PP) — `CUDA_VISIBLE_DEVICES=0,1 DS_PP_DEVICES=0,1 DS_PP_SPLIT=auto DS_MAX_RUNNING=1`
- **Muse `3.8bpw`:** 36/16층 분할, `3090 12.5 + 3060 6.8 GiB`, AR **`31.1 tok/s`**.
- **Qwen4 `3.75bpw`:** 28/12층 분할, `3090 11.5 + 3060 5.3 GiB`, AR **`101.1~102.0 tok/s`**, 7.8K Far KV PASS.
- 제약: PP는 `DS_MAX_RUNNING>=2`·FITQ1 모델을 거부하며 Spec 자동 활성화에서 제외됩니다. `/health`의 `pp`로 분할 상태를 확인하세요.

### 3. PR #4 — 비-Linux 빌드 수정 (`845dd21`, 원저자 [`jamessmhong-droid`](https://github.com/jamessmhong-droid))
- Linux 전용 `hy41_exec` 헬퍼를 `cfg` 게이팅하고 `DFLY_TARGET_KV_LAYERS`를 이동해 Windows 등 비-Linux 빌드 실패를 해소했습니다(3파일 +15/−8, 원저자 커밋 유지 병합).

상세: [`CHANGELOG.md`](CHANGELOG.md) · [`docs/RELEASE_QA_v3.3.0.md`](docs/RELEASE_QA_v3.3.0.md)

---

## v3.2.0 마이너 업데이트 — 다중 동시성(1..4슬롯) · 배치 Spec · 능동 Far 1M×4 · 공유 Prefix · Unified 1-Pass

![돌쇠엔진 v3.2.0 동시성 공식 성적표](docs/BENCHMARK_CONCURRENCY_v3.2.0_2026-12-30.png)

- **`DS_MAX_RUNNING=1..4`** (기본 `1` 완전 비회귀): 4슬롯 Continuous Batcher + 배치 Spec(`B×K`). Muse `C=2` AR `93.45 → 483.25 tok/s`(`5.17×`), Qwen4 `C=4 T=0` `487.82 tok/s`(AR `401.14` 대비 `+21.6%`), `AR==Spec` Muse `7/7`·Qwen4 `10/10`.
- **능동 Far Pinned RAM KV:** Muse `1M × 4슬롯`(`Near 128K + Far 896K`), Qwen4 4슬롯 `1M × 4`(`Near 32K + Far 992K`). **공유 Prefix** `DS_SHARED_PREFIX_MIB=512`: 8K 시스템 TTFT Muse `10.16×`, Qwen4 `15.4~16.1×` 단축. **Unified 1-Pass** `DS_UNIFIED_STEP_ROWS=64`: ITL `207.2 → 81.5 ms`.
- 12종 Watchdog(`/health watchdog`), 21 cubin 전원 `spill 0 B`. 상세: [`docs/CONCURRENCY_GUIDE.md`](docs/CONCURRENCY_GUIDE.md) · [`docs/RELEASE_QA_v3.2.0.md`](docs/RELEASE_QA_v3.2.0.md)

---

## v3.1.0 마이너 업데이트 — `Hy4.1-flash` 235B MoE 단일 24GB 공식 지원 · `Qwen4 FITQ2` 대규모 무손실 가속

> 측정 환경: `NVIDIA GeForce RTX 3090 24GB` (`sm_86`, `CUDA_VISIBLE_DEVICES=0` 단독) + `Xeon E5-2678 v3` (12C/24T, 125.6 GiB DDR3) + Samsung PM981 NVMe, 단일 바이너리 `ds-server v3.1.0` (**19 cubin 전원 `spill 0 B · stack 0 B`**, `cargo test --workspace` **588/588 PASS**, `scripts/eval` **15/15 PASS**).

![돌쇠엔진 v3.1.0 Hy4.1-flash-FITQ2-3.05bpw 공식 실측 벤치마크](docs/BENCHMARK_HY41_v3.1.0_2026-12-29.png)

### 1. `Hy4.1-flash-FITQ2-3.05bpw` 공식 실측 (`84 GiB`, VRAM `22.72 GiB`, `128K` 자동)
- **GPU Hot-LRU + PCIe Bus + AVX2 CPU 3-Way 하이브리드** + 자동 히트맵 + `kv_b` 원본 `fq5` 직독(`-689 MiB`, `+292` 슬롯) + Engram 4층 전역 4KiB 병합·Linux AIO 비동기 중첩(`128K` 프리필 `3.17×`) + DSA 다중 CTA 인덱서(`128K` 디코드 평탄) + 8K 선행 H2D(`+20%`) + 멀티턴 프리픽스 KV 재사용(`32K+128` TTFT `3.2×`, `0/120,832` 비트 동일).
- **공식 SpeedBench Standard 8분야 개별 (`tok/s`, 고정 12문항 `12/12 PASS`, Hard 120K `869.7 PF / 34.21 Dec` PASS, NIAH 32K/64K `3/3` PASS, Tokenizer `5/5` 0오차, Tools `4/4` 결함 0):**

| 분야 | **Thinking ON (`tok/s`)** | **Thinking OFF (`tok/s`)** | 2K Prefill (`tok/s`) | LongCTX (자유 서술 96tok) / 엔진 계측 요약 |
|---|---:|---:|---:|---|
| `prose` | **38.07** | **38.22** | 988.2 | 콜드 `2K 627.1` · `8K 865.2` · `16K 982.6 tok/s` |
| `code` | **39.52** | **59.77** | 954.4 | 누적 `2K→96K` 프리필 `644.1~901.2 tok/s` |
| `json` | **41.55** | **54.43** | 1,015.5 | 누적 캐시 적중률 `49.6~79.0%` (`cached_tokens` 보고) |
| `random` | **37.46** | **22.50** | 938.7 | 누적 96tok 자유 서술 디코드 `28.5→64K 30.0→96K 19.5` (유지율 `68.6%`) |
| `literature` | **32.33** | **25.40** | 1,028.7 | 8K 웜 무손실 **`1,180.2`** / `pf_bias=0.2` **`1,305.6 tok/s`** |
| `pattern` | **44.04** | **65.16** | 934.6 | 128K 직접 마일스톤 AR **`29.06`** / `fix:2` **`47.96 tok/s`** |
| `math` | **40.36** | **51.91** | 952.7 | 고속 `r=4 dyn` **`84.63 tok/s`** |
| `reasoning` | **44.31** | **41.40** | 1,000.2 | 기존 **Muse `3.8bpw` 실기 회귀 0 (`AR==Spec 3/3`, `12/12 PASS`)** |

### 2. `Qwen4-35B-A3B-FITQ2` 대규모 무손실 가속 (`v3.0.1` → `v3.1.0`, 트레이드오프 0 · `AR==Spec 3/3`)

![돌쇠엔진 v3.1.0 Qwen4-35B-A3B-FITQ2 전후 개선 공식 실측](docs/BENCHMARK_QWEN4_v3.1.0_2026-12-29.png)

- **Phase 1 (호스트·콜드 병목 제거 + `384K` 자동 확장):** PLE+임베딩 `41.54 GiB` 백그라운드 `100%` RAM 상주(`POSIX_FADV_RANDOM`+16KiB+`MADV_POPULATE_READ`, `compact_stall=0`, 디스크 실읽기 `0 B`), `upload_inputs_m` 스레드풀 병렬화+포인터 캐시(호스트 준비 AR `49×` · Spec **`112×`** 단축), `3.75bpw` 자동 **`256K → 384K`**(`+50%`, 여유 `1,542 MiB`), GDN 게이트+양자화 융합(`-30노드`) · AR GDN 제자리 커밋(`replay` 제거).
- **Phase 2A/2B (SM86 협력형 커널 재설계 + `KO-Gate` 융합):** Dense 협력형 `cp.async` 3단 + SM 균형 CTA + 그룹 1런치(`-131노드`, Dense 커널 합 `-42.6%/-43.9%`), MoE(`q4d_moe8/moe2`) + HC(`up_mix4`) 통합으로 `3.75bpw` AR GPU `6.97→6.00 ms (-13.9%)` · Verify GPU `10.50→9.01 ms (-14.2%)`, `1.75bpw` Verify GPU `8.66→7.60 ms (-12.2%)`, `ko_gate_rank1.bin` 타깃/드래프터 헤드 융합(오버헤드 `~0`).
- **동일 `seed=17` SpeedBench Standard 8분야 전후 실측 (`v3.0.1` → `v3.1.0`, 고정 12문항 `12/12 PASS`, `AR==Spec 3/3`):**

| 분야 | **3.75bpw Before** | **3.75bpw After** | 증감 | **1.75bpw Before (12G)** | **1.75bpw After (12G)** | 증감 |
|---|---:|---:|---:|---:|---:|---:|
| `prose` | 174.96 | **264.55** | **+51.2%** | 187.24 | **300.09** | **+60.3%** |
| `code` | 372.54 | **423.65** | **+13.7%** | 278.62 | **394.04** | **+41.4%** |
| `json` | 219.21 | **328.46** | **+49.8%** | 241.94 | **358.09** | **+48.0%** |
| `random` | 122.49 | **191.25** | **+56.1%** | 123.19 | **227.96** | **+85.0%** |
| `literature` | 150.61 | **226.10** | **+50.1%** | 176.79 | **275.81** | **+56.0%** |
| `pattern` | 248.81 | **329.14** | **+32.3%** | 306.25 | **383.41** | **+25.2%** |
| `math` | 275.29 | **398.82** | **+44.9%** | 284.29 | **483.96** | **+70.2%** |
| `reasoning` | 301.67 | **385.72** | **+27.9%** | 253.52 | **345.27** | **+36.2%** |
| **AR 128tok** | 122.03 | **165.77** | **+35.8%** | 131.95 | **186.30** | **+41.2%** |
| **16K 콜드 PF** | 4,526.0 | **6,951.6** | **+53.6%** | 3,653.8 | **3,761.8** | **+3.0%** |

---

## v3.0.0 메이저 업데이트 — FITQ 2.0 16종 통합 엔진 공식 실측

> 측정 환경: `NVIDIA GeForce RTX 3090 24GB` (1장, `CUDA_VISIBLE_DEVICES=0`, `power.limit=290 W` 고정), 단일 바이너리 `ds-server v3.0.0` (**17 cubin / 500+함수 전원 `spill 0 B`**, `cargo test --workspace` **509 PASS / 0 FAIL**). 모든 수치는 **돌쇠엔진 단독 실측**입니다.

![돌쇠엔진 v3.0.0 FITQ 2.0 통합 엔진 공식 실측 벤치마크](docs/BENCHMARK_v3.0.0_2026-12-27.png)

### v3.0.0 핵심 돌파 요약

- **FITQ 2.0 16종 통합 코덱 엔진 (`fq0p5`..`fq6`, `plain8`, `int8row`, `fitq_manifest.json` 자동 분기 + FITQ 1.0 하위 호환)**:
  - **Muse-Glimmer-1.5-30B-FITQ2-3.8bpw (`15.03 GiB`, 자체 풀품질 변환, Held-out KL `0.011664` · Top-1 `96.83%` · ΔPPL `+0.517%`)**:
    - **공식 7대 축 `7/7 ALL PASS`**: Health · Integrity(T=0 결정론·상태격리) · Quality(한자 `0` · 가나 `0` · 깨진 UTF-8 `0` · 영단어 `1.33%` · 8-gram 반복 `0` · length 절단 `0` · JSON `5/5`) · NIAH 32K `3/3` (`5.39 s`) · 64K `3/3` (`10.53 s`) · Tools `4/4`(결함 `0`) · Tokenizer HF `0`오차 · SpeedBench 12문항 `12/12`.
    - **전치 MMA (`A=Act[16×32], B=W[8×32]`, 셔플 0) + `fitq2_mma_m16_fused_kernel` (`M=1..16` 공용, `splitk_finish` 416회 제거) + `fitq2_plain8_lmhead_m16_kernel` (`1.58 ms`, `854 GB/s`) + `lmhead_svd512.bin` (`rot_in=128`, top1 `100%`)**: Spec round **`51.9 → 28.23~28.60 ms` (`-45%`)**, AR **`35.9 → 45.88 tok/s` (`21.79 ms/tok`, `+27.6%`)**, **`AR == Spec` 4/4 100% 바이트 일치**.
    - **cuBLAS INT8 대형 프리필 + 3대 1-Pass 융합(`QGKV`, `Gate+Up→SwiGLU`, `O→PostNorm+FfnNorm`) + `sh[16][9]` SMEM 전치 언팩**: 2K `2,541` · 16K `3,026` · 32K **`3,048`** · 128K(`127,403 tok`) **`3,097 tok/s`**, 32K 2회차 Prefix 캐시 100% 히트 **`TTFT 76.1 ms` (`133×`)**.
    - **`int8row` 임베딩 VRAM BF16 적재(CUDA Graph 100% ON) & `lm_head` 중복 1.34 GiB 절감** + **FITQ 2.0 `fq6` 비전 Zero-VRAM 온디맨드 (`VisionSource::Fitq2`)**: `512×512` **`0.998 s` (`+0 B`)**, `1920×1080` FHD **`2.869 s` (`+0 B`)**.
  - **Qwen4-35B-A3B-FITQ2 (`3.75bpw` 24GB 메인 + `1.75bpw` 12GB 확장)**:
    - `3.75bpw` 정식 `v3.0.0` 실측: `256K` 자동 `20.86 GiB` / `384K` 수동(`DS_QWEN4_CTX=393216`) **`22.36 GiB`** PASS, AR **`142.3 tok/s`** (`7.03 ms/tok`), Spec `round 12.0~12.6 ms` (ko `184.0` / py **`462.9`** / json `181.9` / en `151.5 tok/s`), 16K 프리필 **`7,087~7,180 tok/s`**, `512×512` 비전 **`0.334 s` (`+0 B`)**, **`AR == Spec` 4/4 일치** (회귀 0).
    - `1.75bpw` 12GB 확장 정식 `v3.0.0` 실측(`7.84 / 10.53 GiB`, `128K`): AR **`155.8 tok/s`** (`6.42 ms/tok`), 16K 콜드 프리필 **`6,924 tok/s`** (2K `7,488`), `512×512` 비전 **`1.72 s` (`+0 B`)**, **`AR == Spec` 4/4 일치**, `MADV_RANDOM` 적용(PLE 38 GB readahead 폭풍 제거).
    - FITQ 1.0 `3.20bpw` 기존 `AR != Spec` 근본 수정(`2/4 → 4/4`, AR `143 tok/s`) 및 Muse Pinned 비동기 D2H 오버랩(`2K 2,452 → 3,137 tok/s`), `fa2_decode_screen_merge` 병렬화(`5.7×`).

### v3.0.0 SpeedBench Standard 8분야 개별 실측 (`tok/s`, RTX 3090 `290 W` 단독)

> 종합 평균 단독 표기를 지양하고 8분야 개별 수치를 전부 병기합니다. 3개 티어 모두 고정 12문항 **`12/12 PASS`**.

| 분야 | **Muse `3.8bpw` ON** | **Muse `3.8bpw` OFF** | Muse 2K PF | **Qwen4 `3.75bpw` ON** | **Qwen4 `3.75bpw` OFF** | **Qwen4 `1.75bpw` ON** | **Qwen4 `1.75bpw` OFF** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prose` | **487.59** | 151.25 | 2,852.5 | **169.3** | 223.6 | **267.5** | 229.3 |
| `code` | **413.29** | **469.16** | 2,864.5 | **415.6** | **539.6** | **266.5** | 384.4 |
| `json` | **460.84** | 312.88 | 2,858.6 | **230.4** | 283.0 | **214.2** | 387.1 |
| `random` | **467.89** | 142.70 | 2,854.4 | **135.7** | 137.3 | **160.0** | 323.6 |
| `literature` | **466.62** | 135.46 | 2,840.1 | **194.7** | 114.9 | **174.9** | 149.1 |
| `pattern` | **282.82** | **506.72** | 2,859.4 | **253.1** | **965.0** | **283.9** | **1,063.9** |
| `math` | **405.83** | 213.16 | 2,860.1 | **321.9** | 277.8 | **380.9** | 334.5 |
| `reasoning` | **498.53** | 236.32 | 2,855.2 | **284.7** | 275.5 | **286.7** | 337.0 |

- **Hard 장문**: Muse `3.8bpw` (`130,816` tok, 3/3) Decode **`136.15 tok/s`** · Qwen4 `3.75bpw` (`130,816` tok) Decode **`180.7 tok/s`** / Prefill **`6,798 tok/s`** · Qwen4 `1.75bpw` (`110,000` tok) Decode **`229.8 tok/s`** / Prefill **`6,562 tok/s`**.
- **Muse `3.8bpw` 16GB 확장 티어 실측 (기본 `1M`, `DS_MAX_CONTEXT` 미지정)** (`DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024 DS_KV_RESIDENT=65536`): `ctx=1,048,576`, VRAM **`14.96 GiB`**, `draft_svd: true`, `vision: true`, 16K PF **`2,312 tok/s`**, Spec **`29.4 ms`** (`ko 58.9` / `py 283.6` / `math 144.8` / `en 114.0 tok/s`), `512×512` 비전 `1.14~1.24 s` (`+0 B`) PASS *(호스트 RAM이 부족한 특수 환경에서만 `DS_MAX_CONTEXT`로 축소)*.

### v3.0.1 패치 요약 (2026-12-27)

- **Qwen4 12GB `256K` 자동 승격 (`ks`/`vs` FP16 + 자동 `chunk_m=512`)**: `Qwen4 1.75bpw` 12GB 예산(`DS_VRAM_BUDGET_MIB=11776`, `DS_QWEN4_CTX` 미지정)에서 자동으로 **`256K (262,144)`** 컨텍스트를 확보(요청 후 VRAM **`11.46 GiB`**, AR `155.2` / Spec `472.4 tok/s`, 16K PF `4,510`, `AR==Spec 4/4`, 비전 `+0 B`)하며, 24GB `3.75bpw`도 `20.77 GiB`로 `-160 MiB` 절감(회귀 0).
- **Muse FITQ 2.0 그룹 융합 · 1-웨이브 `CTAS=136` · 1-Pass `lm_head` argmax · 비전 지연 로딩 · `SVD=0` 폴백 고속화**: 텍스트 전용 부팅(워밍업 포함) **`17 s → 6.79 s`**(첫 이미지 `10.46 s`, 2회차 **`0.88 s · +0 B`**), Spec round **`28.6 → 27.15~27.76 ms`**, AR **`46.67 tok/s`**, `SpeedBench seed=17 ThinkON` **`mean 463.3 · med 490.1 · peak 523 tok/s`** (`prose 523 · reasoning 521 · code 519 · literature 490 · pattern 489 · json 439 · random 439 · math 287`), `SVD=0` 폴백 `35.4 → 30.76 ms`, `AR == Spec 4/4`, 비전 로그 `vision_image_tokens` 명확화.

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

> AI 에이전트는 모델·빌드·실행 명령·`/health` 기준표 전체를 [`AGENTS.md`](AGENTS.md)에서 확인하세요. 추가 확인 항목: `/health`의 **`near_cap`**(실제 Near 토큰 수), **`pp`**(2장 PP 분할 상태, 단일 GPU는 비활성), **`watchdog.total == 0`**(치명 오류 0건).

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

> Qwen4 운영 OS × GPU VRAM별 권장 `ctx` 설정, 모델 자동 분기 규칙, 기동 예시 3종(`Linux 512K` / `Windows WDDM 256K` / `FP16 KV + KO-Gate`)은 [`docs/USER_CASES.md`](docs/USER_CASES.md#케이스--24gb-단독-풀스펙--qwen4-35b-a3b)로 정리했습니다.

### 4. Qwen4 전용 환경변수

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

> **참고**: `DS_MAX_PROMPT_TOKENS`(기본은 적재한 모델의 요청별 컨텍스트 상한, 미적재 시 `32768`), `DS_DEFAULT_MAX_TOKENS`(기본 `8192`), `DS_DEFAULT_REASONING_EFFORT`(기본 `high`, Qwen4는 `medium` 요청을 `high`로 안전 매핑), `DS_REQUEST_TIMEOUT_SECS`(기본 `180`), `DS_MAX_BODY_MIB`(기본 `32`), `DS_CUBLAS_PATH`는 Qwen4와 Muse 공통으로 적용됩니다.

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

> Muse 운영 OS × GPU VRAM(`24GB`/`16GB`/`12GB`) 최적 기동 가이드, 24GB 병렬 운용(`--tier t3`, 128K) 케이스, 자동 감지 기본값, 정확도 우선 옵션은 [`docs/USER_CASES.md`](docs/USER_CASES.md#내-환경에-맞는-케이스-고르기)를 참고하세요.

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
| `docs` | 벤치마크 보고서(`.md`/`.html`), 초기 설계안(`DESIGN_SPEC.md`, 이력 문서), FITQ 설계 노트, 사용자 케이스별 기동 가이드(`USER_CASES.md`) |
| `ui` | 내장 한국어 웹 UI |
| `vision.rs` · `vision_input.rs` · `vision_sm86.cu` | Zero-VRAM 비전: Host RAM 가중치 스트리밍 실행기 · 이미지 디코드/Lanczos3 전처리 · `sm_86` 비전 10커널(`vision_sm86.cubin`) |

---

## 모델·비전·SVD 헤드 다운로드

### FITQ 2.0 공식 체크포인트 (`v3.0.0` 권장 — HuggingFace 공개)

| 모델 | HuggingFace 레포 | 용도 | 비고 |
|---|---|---|---|
| **Muse-Glimmer-1.5-30B-FITQ2-3.8bpw** | [`felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw) | 24GB 1M 메인 · 16GB 1M 확장 | `15.03 GiB` · `fq6` 비전 + `lmhead_svd512.bin` 동봉 |
| **Muse-Glimmer-1.5-30B-FITQ2-2.45bpw** | [`felix86lee/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw) | 12GB 256K 원클릭 (`v3.3.0`) | `10.35 GiB`(총 VRAM) · 환경변수 0개 |
| **Muse DFlash2 드래프터 t2** (권장, `817 MiB`) | [`felix86lee/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2) | Muse 전 티어 공용 드래프터 | `--drafter-path` (HF 미러, 원출처 `pora1245` HDLab Lightning) |
| **Muse DFlash2 드래프터 t4** (Exact BF16, `1.44 GiB`) | [`bobmaster/Muse-Glimmer-1.5-30B-DFlash2-FITQ`](https://huggingface.co/bobmaster/Muse-Glimmer-1.5-30B-DFlash2-FITQ) | `v3.3.0` 직접 지원 | `plain8`/`t4` 헤드 전용 |
| **Qwen4-35B-A3B-FITQ2-3.75bpw** | [`felix86lee/Qwen4-35B-A3B-FITQ2-3.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-3.75bpw) | 24GB 256K 메인 | `15.87 GiB` · Zero-VRAM 비전 내장 |
| **Qwen4 DFlash2 드래프터 8.00bpw** (`499 MiB`) | [`Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake) | Qwen4 전 티어 공용 드래프터 | `--drafter-path` |
| **Qwen4-35B-A3B-FITQ2-1.75bpw** | [`felix86lee/Qwen4-35B-A3B-FITQ2-1.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-1.75bpw) | 12GB 128K 확장 | `8.61 GiB` · 12GB 단일 카드 35B MoE + 비전 |

### FITQ 1.0 하위 호환 원클릭 다운로더 (`t4` / `t3` / 드래프터)

```bash
python3 scripts/download_models.py --dir /projects/models/fitq             # 24GB (t4, 기본)
python3 scripts/download_models.py --dir /projects/models/fitq --tier t3   # 12GB (FITQ-t3, model.fitq 12.81 GB)
# 공통 옵션: --no-vision / --no-drafter / --dry-run
```

외부 패키지 없이 동작하며, 기존 파일은 크기·해시가 맞으면 건너뛰고 중단된 다운로드는 이어받는다.

| 파일 | 출처 | 검증 |
|---|---|---|
| `model.fitq` (타깃) | [HF `…-FITQ-t4`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-t4) (`--tier t3`: [`…-FITQ-t3`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-t3)) | 동봉 `model.fitq.sha256` |
| `drafter.fitq` | [HF `felix86lee/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2) | 동봉 `drafter.fitq.sha256` |
| `lmhead_svd512.bin` (97,754,688 B) | [Release v2.0.0](https://github.com/Felix-lee86/DS_SM86/releases/tag/v2.0.0) | `857b96d478b79ecb1078db70834ccd06775cc06c46d247d92ea387a8c40f8298` |
| `vision.safetensors` (3.58 GiB) | HF `meta-models/Muse-Glimmer-1.5-30B` 의 `model-00012-of-00012.safetensors` 에서 비전 텐서 809개만 추출 | `f20caf48080d2466f715501cab9b5811d709002c9f9bc72d7f2ed63d97c3406d` |

---

## Quick Start

> 케이스별 기동 프리셋과 OS×VRAM 권장 설정은 [`docs/USER_CASES.md`](docs/USER_CASES.md)를 참고하세요.

### 빌드 (Linux + CUDA Toolkit 12.x + Rust)

```bash
# 1) sm_86 커널 15종 cubin 빌드 및 SASS 감사 (build/sm86-cubins/sass_audit.tsv)
bash scripts/build_sm86_cubins.sh

# 2) 테스트 (763 PASS) 및 릴리스 빌드
cargo test --workspace --offline
cargo build --release --offline -p ds-server
```

### Windows 네이티브 빌드 (MSVC x64)

**필수 환경**: Windows 10/11 x64 · Visual Studio Build Tools(MSVC x64, `x86_64-pc-windows-msvc`) · Rust stable · NVIDIA 드라이버(`nvcuda.dll`) · RTX 30 시리즈(`sm_86`).

cubin 준비는 **둘 중 하나**:

1. **NVCC 직접 빌드** — CUDA Toolkit 12.x 설치 후 `nvcc`가 PATH에 있으면 `cargo build`가 `kernels/sm86/*.cu`를 자동 컴파일합니다.
2. **사전 컴파일 cubin(NVCC 없이)** — Linux 등에서 `bash scripts/build_sm86_cubins.sh`로 만든 `<stem>.cubin` 전체(`kernels/sm86/*.cu` 대응 9종)를 한 디렉터리에 두고 `DS_CUBIN_DIR`로 지정합니다. 하나라도 누락/빈 파일이면 **누락 목록을 출력하며 빌드가 실패**합니다. 통과한 cubin은 바이너리에 내장(`include_bytes!`)되어 실행 시 외부 경로가 필요 없습니다.

> `v3.3.0`부터 비-Linux 빌드는 Linux 전용 `hy41_exec` 헬퍼가 게이팅되어(PR #4 `845dd21`) 그대로 통과합니다(Hy4.1 실행은 Linux 전용). 전체 빌드·실행 절차는 [`AGENTS.md`](AGENTS.md) 참고.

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
| `ctx` / `kv_dtype` | 예: `524288` / `int8` (Qwen4), `1048576` / `int8` (Muse), `131072` / `int8` (Hy41) | 실제 할당된 컨텍스트 길이 및 KV 정밀도 |
| `spec_decode` / `prefix_cache` | `true` | 투기적 디코드(DFlash2) 및 GPU Prefix 캐시 활성 여부 |
| `cublas` / `draft_svd` | `true` | cuBLAS 프리필 가속 / 드래프터 준비 상태 |
| `gpu_name` | 예: `NVIDIA GeForce RTX 3090` | CUDA 드라이버로 조회(실패 시 `null`) |
| `gpu_error` | `null` | 초기화/적재 실패 원문 |
| `vram_total_bytes` / `vram_used_bytes` | 실측 | 장치 전체 총량/사용량(엔진 가중치는 `vram_weights_bytes`) |

## 사용자 케이스별 기동 가이드 ([docs/USER_CASES.md](docs/USER_CASES.md))

내 GPU VRAM과 OS·실행 상태에 맞는 모델·프리셋·실행 명령은 단독 문서로 정리했습니다.

| 케이스 | 대상 환경 | 추천 모델 | 핵심 프리셋 |
|---|---|---|---|
| [① 24GB+ 단독 풀스펙](docs/USER_CASES.md#케이스--24gb-단독-풀스펙--qwen4-35b-a3b) | 24GB+ Linux/Windows | `Qwen4` (`32GB+` 수동 1M) | `512K` Linux · `256K` WDDM · `FP16 KV` 커스텀 |
| [② 24GB 단독 초장문](docs/USER_CASES.md#케이스--24gb-단독-초장문--muse-glimmer-15-30b) | 24GB Linux/Docker · WDDM | `Muse t4` | 표준 `512K~1M` (`22.5 GiB`) · 콜드 1M 선별 QA (`19.3 GiB`) |
| [③ 24GB 병렬 운용](docs/USER_CASES.md#케이스--24gb-병렬-운용--comfyui-등-타-gpu-프로세스-동시-상주-muse-fitq-t3-128k) | 24GB + ComfyUI 동시 상주 | `Muse t3` | `128K`, 프로세스 `13,560 MiB` (여유 `~10.6 GiB`) |
| [④ 16GB / 12GB 저-VRAM](docs/USER_CASES.md#케이스--16gb--12gb-저-vram-muse-fitq-t3) | 16GB · 12GB Linux/Windows | `Muse t3` | 자동 감지 `12G`/`16G` · 12GB `DS_DRAFT_SVD_HEAD=0` |
| [⑤ 정확도·무손실 최우선](docs/USER_CASES.md#케이스--정확도무손실-최우선-옵션) | 전 VRAM 공통 | 공통 | `DS_FA2_SPARSE_TOPK=0` · `DS_BLOCK_KV=0` · `DS_KV_DTYPE=fp16` |
| [⑥ 두 장 묶기 (2장 PP)](docs/USER_CASES.md#케이스--두-장-묶기-2장-pp) | 3090+3060 / 12G+12G | `Muse 3.8bpw` · `Qwen4 3.75bpw` | `DS_PP_DEVICES=0,1` · `DS_PP_SPLIT=auto` · `DS_MAX_RUNNING=1` |

---
## 주요 환경변수

| 변수 | 기본값 | 설명 |
|---|---|---|
| `DS_REQUIRE_GPU` / `--require-gpu` | `0` | `1`/`true`/`on`이면 GPU 초기화·가중치 적재 실패 시 `cpu_sim` 폴백 없이 즉시 종료 |
| `DS_CUBIN_DIR` | 없음 | **빌드 시** NVCC 없이 사용할 사전 컴파일 `<stem>.cubin` 디렉터리(누락 시 빌드 실패) |
| `DS_CUBLAS_PATH` | 자동 탐색 | **런타임** cuBLAS 라이브러리 절대 경로 최우선 지정(예: `/usr/local/cuda/lib64/libcublas.so.12`); 미지정 시 표준 CUDA 경로·`CUDA_HOME`/`CUDA_PATH` 자동 탐색 |
| `DS_PP_DEVICES` / `DS_PP_SPLIT` | 없음 / `auto` | 2장 파이프라인 병렬. 예: `CUDA_VISIBLE_DEVICES=0,1 DS_PP_DEVICES=0,1 DS_PP_SPLIT=auto DS_MAX_RUNNING=1` (Muse·Qwen4 FITQ2 한정, Spec 자동 ON 제외, `DS_MAX_RUNNING>=2`·FITQ1 거부) |
| `DS_G12_AUTO_FIT` | 12GB 자동 `rows,near` | 12GB 카드 프리필 행(`1024`)·Near(`32K`) 자동 산정(`0`이면 기존 고정값 복귀) |
| `DS_MAX_RUNNING` | `1` | 동시 실행 슬롯 `1..4` (`1`은 단독 경로 100% 보존, `2..4`는 Continuous Batcher·배치 Spec) |
| `DS_KV_FAR_RAM` | `1` | Pinned Host RAM Far KV 확장 (`0`이면 VRAM 전용) |
| `DS_SHARED_PREFIX_MIB` | `512` | 다중 슬롯 공유 Prefix 스냅샷 예산(MiB, `0`이면 끔) |
| `DS_MAX_CONTEXT` | `1048576` | 최대 논리 컨텍스트 토큰 수 (최대 1M) |
| `DS_KV_RESIDENT` | 자동 (`24G`: `524288`/`262144`, `16G`: `65536`, `12G`: `16384`; 미탑재 시 `32768`) | VRAM 상주 Near KV 토큰 수 (RTX 3090에서 최대 `524288`). GPU 자동 감지가 미지정 시 주입하며 사용자 값이 최우선 |
| `DS_MAX_PROMPT_TOKENS` | 요청별 컨텍스트 상한 | 환경변수 → TOML `max_prompt_tokens` → 엔진 상한(`serving_context_cap()`) 순으로 적용한다. 엔진 상한을 넘는 값은 상한으로 자동 정합되고 상한 미확인(모델 미적재) 시에만 `32768`이다. |
| `DS_DEFAULT_MAX_TOKENS` | `8192` | 요청에 출력 토큰 한도가 없을 때 적용 |
| `DS_DEFAULT_REASONING_EFFORT` | `high` | 요청에 추론 강도가 없을 때 적용 |
| `DS_MAX_BODY_MIB` | `32` | HTTP 요청 최대 본문 크기(MiB, 1M 입력 시 `64` 권장) |
| `DS_SPEC_DECODE` / `DS_DDTREE` | 드래프터 지정 시 `1`, 그 외 `0` / `1` | Muse 서버는 `--drafter-path` 또는 `DS_DRAFTER_PATH` 지정 시 Spec을 자동으로 켠다. 다중 GPU PP는 자동 활성화에서 제외하며 `0`·`false`·`off` 명시 시 꺼진다. |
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
