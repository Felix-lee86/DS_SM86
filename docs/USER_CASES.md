# 사용자 케이스별 기동 가이드

> 이 문서는 [`README.md`](../README.md)에서 분리한 사용자 케이스 · OS×VRAM 프리셋 · 목적별 실행 예시를 한곳에 정리한 문서입니다.
> 모든 수치는 **돌쇠엔진(DS_SM86) 단독 실측 기준**입니다. 사용자가 명시한 환경변수는 항상 자동 감지값보다 최우선입니다.

## 내 환경에 맞는 케이스 고르기 (`v3.3.0` FITQ 2.0 권장)

| GPU VRAM | OS · 상태 | 추천 모델 (`FITQ 2.0` / `1.0`) | 예상 VRAM · 여유 | 케이스 |
|---|---|---|---|---|
| **32GB+** (RTX 5090 · A6000 등) | Linux / Windows | `Qwen4 3.75bpw` (`512K~1M`) · `Muse 3.8bpw` (`1M`) · `Hy4.1 3.05bpw` (`256K`) | `~21~29 GiB`, 여유 큼 | [케이스 ①](#케이스--24gb-단독-풀스펙--qwen4-35b-a3b) |
| **24GB + 128GB RAM + NVMe** | Linux 헤드리스 (`>= 23 GiB`) | **`Hy4.1-flash-FITQ2-3.05bpw`** (`235B MoE · 128K` 자동) | `22.72 GiB` (`hy41_hw_profile` 자동) | 아래 `⑤ Hy4.1` 예시 |
| **24GB 단독** | Linux 헤드리스 / Docker (`>= 22.5 GiB`) | **`Muse 3.8bpw`** (`1M`) · **`Qwen4 3.75bpw`** (`256K` 자동 / `384K` 수동) | Muse `21.57 GiB` · Qwen4 `20.67~22.36 GiB` | [케이스 ①](#케이스--24gb-단독-풀스펙--qwen4-35b-a3b) · [케이스 ②](#케이스--24gb-단독-초장문--muse-glimmer-15-30b) |
| **24GB 단독** | Windows 11 WDDM / 모니터 연결 (`20.0~22.4 GiB`) | **`Muse 3.8bpw`** (`Near 256K` 자동) · **`Qwen4 3.75bpw`** (`256K`) | 자동 안전 하향 (OOM 방지) | [케이스 ①](#케이스--24gb-단독-풀스펙--qwen4-35b-a3b) · [케이스 ②](#케이스--24gb-단독-초장문--muse-glimmer-15-30b) |
| **24GB 병렬 상주** (ComfyUI 등 동시) | Linux 헤드리스 / Docker | `Muse 3.8bpw` (`16G` 프리셋 `14.96 GiB`, 기본 `1M`) · `Muse t3` (`13.56 GiB`) | **여유 `9~10.6 GiB`** | [케이스 ③](#케이스--24gb-병렬-운용--comfyui-등-타-gpu-프로세스-동시-상주-muse-fitq-t3-128k) |
| **16GB** (RTX 4080 16GB / A4000) | Linux 헤드리스 / Windows | **`Muse 3.8bpw`** (**기본 `1M`**, `DS_FITQ_PREFILL_ROWS=1024`) | **`14.96 GiB`** (SVD+비전 ON) | [케이스 ④](#케이스--16gb--12gb-저-vram-muse-fitq-t3) |
| **12GB 원클릭** (RTX 3060 12GB 등) | Linux 헤드리스 / Windows | **`Muse 2.45bpw`** (`256K`, Near `32K`, `8/8 PASS`) | **`10.35 GiB`** (환경변수 0개, Spec+SVD512 자동) | [케이스 ④](#케이스--16gb--12gb-저-vram-muse-fitq-t3) · 아래 `⑥` 예시 |
| **2장 PP** (`RTX 3090 + 3060` / `12GB + 12GB`) | Linux 헤드리스 | **`Muse 3.8bpw`** (36/16층) · **`Qwen4 3.75bpw`** (28/12층) | Muse `12.5 + 6.8 GiB` · Qwen4 `11.5 + 5.3 GiB` | [케이스 ⑥](#케이스--두-장-묶기-2장-pp) · 아래 `⑦` 예시 |
| **12GB** (RTX 3060 12GB / A2000 / 3080 Ti 12GB) | Linux / Windows | **`Qwen4 1.75bpw`** (**`256K` 자동**, `11.37 GiB`) · `Muse t3` (`11.05 GiB`) | 12GB 단일 카드 `256K` 풀기능(비전+Spec) | [케이스 ④](#케이스--16gb--12gb-저-vram-muse-fitq-t3) |

---

## FITQ 2.0 (`v3.3.0`) 빠른 기동 예시 7종

> `ds-server`는 모델 디렉토리에 `fitq_manifest.json`이 있으면 자동으로 **FITQ 2.0**, `.fitq`이면 **FITQ 1.0**으로 분기합니다.

```bash
# ⑤ 24GB + 128GB RAM + NVMe — Hy4.1-flash-FITQ2-3.05bpw (235B MoE, 128K 자동, 고속 기본 δ=0.02, 멀티턴 재사용 ON)
#    ※ 별도 HY41_* 지정 없이 hy41_hw_profile이 스레드·split-K·ctx(128K)·청크(8192)·O_DIRECT·타임아웃(508s)을 자동 설정
#    ※ T=0 100% 결정론이 필요할 때만 HY41_CACHE_BIAS=0 명시
CUDA_VISIBLE_DEVICES=0 DS_MAX_BODY_MIB=64 \
./target/release/ds-server \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Hy4.1-flash-FITQ2-3.05bpw

# ① 24GB 메인 — Muse-Glimmer-1.5-30B-FITQ2-3.8bpw (1M ctx, VRAM 21.57 GiB, 7/7 ALL PASS, fq6 비전 + SVD)
CUDA_VISIBLE_DEVICES=0 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_MAX_PROMPT_TOKENS=131072 DS_MAX_BODY_MIB=64 \
./target/release/ds-server \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2

# ② 16GB 확장 — Muse-Glimmer-1.5-30B-FITQ2-3.8bpw (기본 1M, Near 64K, VRAM 14.96 GiB, SVD + fq6 비전 ON)
#    ※ Far KV는 호스트 Pinned RAM으로 오프로딩되므로 기본 1M 그대로 동작(시스템 RAM이 부족한 경우에만 DS_MAX_CONTEXT 축소)
CUDA_VISIBLE_DEVICES=0 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 \
DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024 \
DS_KV_RESIDENT=65536 DS_MAX_PROMPT_TOKENS=32768 \
./target/release/ds-server \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2

# ③ 24GB 메인 — Qwen4-35B-A3B-FITQ2-3.75bpw (자동 256K 20.86 GiB / 수동 384K DS_QWEN4_CTX=393216 22.36 GiB)
CUDA_VISIBLE_DEVICES=0 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_MAX_PROMPT_TOKENS=262144 DS_MAX_BODY_MIB=64 \
./target/release/ds-server \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Qwen4-35B-A3B-FITQ2-3.75bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw

# ④ 12GB 확장 — Qwen4-35B-A3B-FITQ2-1.75bpw (자동 256K INT8 KV, VRAM 11.46 GiB, AR 155.2 / Spec 472.4 / 비전 ON)
CUDA_VISIBLE_DEVICES=0 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_VRAM_BUDGET_MIB=11776 DS_MAX_PROMPT_TOKENS=262144 \
./target/release/ds-server \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Qwen4-35B-A3B-FITQ2-1.75bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw

# ⑥ 12GB Muse 2.45bpw 원클릭 (환경변수 0개, 10.35 GiB, 256K, Near 32K, 8/8 PASS)
#    ※ --drafter-path만으로 Spec+SVD512 자동 ON, DS_G12_AUTO_FIT이 1024행/Near 32K 자동 산정
./target/release/ds-server \
  --require-gpu \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2

# ⑦ 2장 PP (RTX 3090 + 3060) — Muse 3.8bpw (Qwen4 3.75bpw는 --model-path/--drafter-path만 교체)
CUDA_VISIBLE_DEVICES=0,1 DS_PP_DEVICES=0,1 DS_PP_SPLIT=auto DS_MAX_RUNNING=1 \
./target/release/ds-server \
  --require-gpu \
  --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2
```

---

## 케이스 ① 24GB+ 단독 풀스펙 — Qwen4-35B-A3B

`512K` Linux / `256K` Windows WDDM / `FP16 KV` 커스텀. Qwen4 전용 환경변수 일람은 [`README.md`](../README.md#qwen4-전용-환경변수-일람)를 참고하세요.

### Qwen4 운영 OS · 상태 × GPU VRAM별 권장 `ctx` 설정 가이드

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

### 모델 자동 분기 규칙 (`--model-kind` 생략 가능)

- `--model` / `--model-path`에 **디렉토리**(`…/Qwen4-35B-A3B-…`) 또는 **`.fitq` 파일**(`…/model.fitq`) 중 어느 쪽을 넘겨도 동작합니다.
- 서버가 `model.fitq` 헤더의 `"model_type"`(`qwen4_moe` vs `muse_glimmer`)을 직접 판별하므로 **폴더명이나 심볼릭 링크 이름을 바꿔도 100% 정확하게 Qwen4 / Muse로 분기**됩니다(필요 시 `--model-kind qwen4|muse`로 명시 가능).
- Muse 전용 환경변수(`DS_KV_RESIDENT`, `DS_DDTREE`, `DS_FA2_SPARSE_TOPK`, `DS_BLOCK_KV` 등)는 Qwen4 기동 시 자동으로 격리·무시됩니다.

### Qwen4 기동 예시 3종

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

---

## 케이스 ② 24GB 단독 초장문 — Muse-Glimmer-1.5-30B

`512K~1M` 표준 & 콜드 1M 선별 QA.

### Muse 24GB 운영 OS · 상태 × GPU VRAM 행

| GPU VRAM (`--tier`) | 운영 OS · 상태 | 호스트 RAM | `DS_MAX_CONTEXT` | `DS_KV_RESIDENT` | `DS_VRAM_BUDGET_MIB` | `DS_RAM_KV_CACHE_MIB` |
|---|---|---|---:|---:|---|---:|
| **24GB** (`--tier t4`, RTX 3090/4090 등) | Linux 헤드리스 / Docker (가용 VRAM `>= 23 GiB`) | 64GB+ | `1048576` | `524288` *(자동)* | — | `16384` |
| **24GB** (`t4`) | Linux 헤드리스 / Docker (가용 VRAM `>= 23 GiB`) | 32GB | `524288` | `524288` *(자동)* | — | `4096` |
| **24GB** (`t4`) | Windows 11 (WDDM) / Linux 데스크톱 (모니터 연결, 가용 VRAM `21~22.9 GiB`) | 32~64GB | `524288` | `262144` *(자동 폴백)* | — | `4096~8192` |

> 24GB 자동 `DS_KV_RESIDENT`는 `DS_MAX_CONTEXT`가 지정되면 그 값으로 상한이 클램프됩니다.

### 목적별 실행 프로필 2종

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

## 케이스 ③ 24GB 병렬 운용 — ComfyUI 등 타 GPU 프로세스 동시 상주 (`Muse FITQ-t3`, 128K)

| GPU VRAM (`--tier`) | 운영 OS · 상태 | 호스트 RAM | `DS_MAX_CONTEXT` | `DS_KV_RESIDENT` | `DS_VRAM_BUDGET_MIB` | `DS_RAM_KV_CACHE_MIB` |
|---|---|---|---:|---:|---|---:|
| **24GB** (`--tier t3`, RTX 3090/4090 등, **ComfyUI 등 타 GPU 프로세스 동시 운용**) | Linux 헤드리스 / Docker (`FITQ-t3` + `lmhead_svd512.bin`, `DS_EMBED_ON_HOST=1`) | 64GB+ | `131072` | `131072` | — | `16384` *(기본)* |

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

---

## 케이스 ④ 16GB / 12GB 저-VRAM (`Muse FITQ-t3`)

### Muse 16GB · 12GB 운영 OS · 상태 × GPU VRAM 행

| GPU VRAM (`--tier`) | 운영 OS · 상태 | 호스트 RAM | `DS_MAX_CONTEXT` | `DS_KV_RESIDENT` | `DS_VRAM_BUDGET_MIB` | `DS_RAM_KV_CACHE_MIB` |
|---|---|---|---:|---:|---|---:|
| **16GB** (`--tier t3`, RTX 4080 16GB/A4000 등) | Linux 헤드리스 | 32GB+ | `524288~1048576` | `65536` *(자동)* | 총−`1024` *(자동)* | `8192` |
| **16GB** (`t3`) | Windows 11 / Linux 데스크톱 (모니터 연결) | 32GB+ | `262144~524288` | `32768~65536` | 총−`1536` 권장 | — |
| **12GB** (`--tier t3`, RTX 3060 12GB/A2000/3080 Ti 12GB 등) | Linux 헤드리스 | 32GB+ | `262144~524288` | `16384` *(자동)* | 총−`512` *(자동)* | — |
| **12GB** (`t3`) | Linux / Windows 11 (16GB RAM 또는 모니터 연결·비전 병행) | 16GB | `131072~262144` | `16384` *(자동)* | Windows 모니터 연결 시 총−`1024` 권장 | `2048` |

> 12GB Linux 헤드리스는 `DS_DDTREE=0`, `DS_EMBED_ON_HOST=1`이 자동 적용됩니다.
>
> **`v3.3.0` Muse `2.45bpw` 12GB 자동 산정:** `DS_G12_AUTO_FIT`(기본 `rows,near`)이 프리필 `1024행` · Near `32K`를 자동으로 정해 총 VRAM `10.35 / 12 GiB`에 맞추고(`0`이면 기존 고정값 복귀), `--drafter-path`만으로 Spec+SVD512가 자동 ON됩니다. 실제 값은 `/health`의 `near_cap`·`ctx`로 확인하세요.
>
> **`DS_MAX_PROMPT_TOKENS` 정정:** 구버전 문서의 "기본 `32768` 고정"은 더 이상 적용되지 않습니다. `v3.3.0`은 `serving_context_cap()`이 엔진 컨텍스트 상한(예: 12GB Muse `256K`)과 자동 정합하며, 명시값이 엔진 상한을 넘으면 상한으로 제한됩니다. `32768`은 모델 미적재 시에만 쓰이는 폴백입니다.

### 자동 감지 기본값 요약 (미지정 변수만 채움)

| 등급 | `DS_VRAM_BUDGET_MIB` | `DS_MAX_CONTEXT` | `DS_KV_RESIDENT` | 기타 |
|---|---|---|---|---|
| 12G | 총 VRAM − 512 | **`262144` (256K)** — 16~32GB RAM에서 Pinned KV·Host Embed·비전 합산 OOM 방지 | `16384` | `DS_DDTREE=0`, `DS_LOW_SM=1`(저-SM), `DS_EMBED_ON_HOST=1` |
| 16G | 총 VRAM − 1024 | 미주입(기본 1M) | `65536` | `DS_EMBED_ON_HOST=1` |
| 24G+ | 없음 | 미주입(기본 1M) | 가용 VRAM `>= 23000 MiB` → **`524288` (512K)**, 미만 → **`262144` (256K)** | `DS_MAX_CONTEXT` 지정 시 상한 클램프, 사용자 `DS_KV_RESIDENT`/`DS_VRAM_BUDGET_MIB` 최우선 |

12GB에서 512K/1M이 필요하면 `DS_MAX_CONTEXT=524288` 또는 `1048576`을 직접 지정하되, 1M은 Pinned Far KV ~6.8 GiB + Host Embed 2.5 GiB + 비전 3.7 GiB가 RAM에 상주하므로 32GB+ RAM에서만 권장합니다. 아래 12GB 실측은 128K 기동 기준입니다.

> 참고: 사람과 AI 에이전트 모두 대상 장비의 OS·실행 상태(헤드리스/Docker vs 모니터 연결·WDDM), GPU 전체 VRAM(`nvidia-smi --query-gpu=memory.total --format=csv`), 가용 VRAM(`nvidia-smi --query-gpu=memory.free --format=csv`), 호스트 RAM(`free -g`)을 확인한 뒤 위 표에서 행을 고르세요. **사용자가 명시한 환경변수가 항상 최우선**이며, 시스템 VRAM·RAM 여유에 맞춰 유동 조정할 수 있습니다.

---

## 케이스 ⑤ 정확도·무손실 최우선 옵션

- `DS_FA2_SPARSE_TOPK=0`(장문 전부 읽기, 100% Dense) 사용 시 **반드시 `DS_KV_RESIDENT` ≥ 예상 프롬프트 길이**를 유지하세요. 24GB 자동 `512K`/`256K`로 별도 KV 설정 없이 90K+ 질의가 고속 처리됩니다(프롬프트 길이에 맞춰 `DS_MAX_PROMPT_TOKENS` 상향 필요; 기본 `32768`).
- 반복 동일 문서의 중간 내용을 바꿔 연속 질의할 때 엄격 무손실이 필요하면 `DS_BLOCK_KV=0`을 지정하세요(블록 KV 조립은 문맥이 달라진 블록을 재사용하는 근사 설계).
- `DS_EOM_GUARD=1`(기본 ON)은 `to=self`/`to=commentary` 직후 `<|eot|>`를 `<|eom|>`으로 바꿔 같은 요청 안에서 이어 생성합니다(`0`으로 해제).
- `DS_KV_DTYPE=fp16`은 Qwen4에서 FP16 KV 무손실 폴백을 활성화합니다(가용 VRAM별 자동 상한: `>= 22.5 GiB` → `256K`, `19.5~22.4 GiB` → `128K`, `< 19.5 GiB` → `32K`; 약 `21.88 KiB/tok`).

---

## 케이스 ⑥ 두 장 묶기 (2장 PP)

12GB+12GB(또는 `3090 24GB + 3060 12GB`) 두 장의 VRAM에 모델 층을 나눠 올리는 파이프라인 병렬(Pipeline Parallel)입니다. 커널 수정 없이 층 경계에서 활성만 전달합니다.

| 모델 (FITQ2) | 분할 | VRAM (`3090 + 3060`) | 실측 |
|---|---|---|---|
| `Muse 3.8bpw` | 36 / 16층 | `12.5 + 6.8 GiB` | AR `31.1 tok/s` |
| `Qwen4 3.75bpw` | 28 / 12층 | `11.5 + 5.3 GiB` | AR `101.1~102.0 tok/s`, 7.8K Far KV 통과 |

```bash
CUDA_VISIBLE_DEVICES=0,1 DS_PP_DEVICES=0,1 DS_PP_SPLIT=auto DS_MAX_RUNNING=1 \
./target/release/ds-server \
  --require-gpu --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Qwen4-35B-A3B-FITQ2-3.75bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw
```

- **제약:** `DS_MAX_RUNNING>=2`와 FITQ1 모델은 PP에서 거부됩니다. PP에서는 Spec 자동 활성화가 제외됩니다(`DS_SPEC_DECODE`는 명시한 경우에만 의미).
- **확인:** `/health`의 `pp`(분할 상태), `ready: true`, `cublas: true`, `watchdog.total == 0`. 두 GPU의 `nvidia-smi` 사용량이 위 표와 비슷한지 확인하세요.
- `DS_PP_SPLIT`은 `auto`(미지정과 동일) 또는 첫 스테이지에 둘 층 수(`1 <= split < 전체 층`, 양의 정수)입니다. 범위를 벗어나면 기동 시 오류로 중단됩니다. 위 실측은 모두 `auto`입니다.
- `/health`의 `pp`는 단일 GPU에서는 `null`이고, `near_cap`은 Muse에서만 값이 채워집니다(Qwen4는 `null`).

---

[← README.md로 돌아가기](../README.md)
