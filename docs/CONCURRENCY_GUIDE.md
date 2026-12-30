# 동시성(최대 4명) · Far KV · 공유 Prefix 파라미터 가이드 (`v3.2.0`)

> **가장 중요한 기본값:** `DS_MAX_RUNNING=1` (미지정 시 기본). 단독 1명 경로는 100% 그대로 보존되며, 24GB 단독 자동 컨텍스트(`Muse 1M` / `Qwen4 384K`)·SpeedBench·`AR==Spec` 동작에 아무 영향이 없습니다.
> 동시성을 켜려면 `DS_MAX_RUNNING=2..4`를 명시합니다. 이때만 Continuous Batcher·4슬롯 파티션·공유 Prefix·배치 Spec이 활성화됩니다.

모든 수치/동작은 `feat/concurrency-max4` (`67f8eb4`, `v3.2.0`) 코드 기준이며, 실측 검증 구성은 **RTX 3090 24GB + 128GB DDR4**입니다. 아래 12/16GB·32/64GB 예시는 같은 자동 산정 규칙 기반의 기동 예시이며, 실기 검증은 24GB/128GB 조합만 수행했습니다.

---

## 1. 환경변수 일람

| 환경변수 | 기본값 | 의미 | 권장 범위 / 주의 |
|---|---|---|---|
| `DS_MAX_RUNNING` | `1` | 동시 실행 슬롯 수. `1`이면 기존 단독 경로 100% 유지, `2..4`면 슬롯 스케줄러 기동 | `1..4` 정수. 4 초과·비숫자는 기동 오류 |
| `DS_SLOT_CTX` | 미지정(자동) | `DS_MAX_RUNNING>=2`일 때 **슬롯당** 컨텍스트. 미지정 시 VRAM 예산으로 자동 산정 후 Far RAM으로 확장 | Qwen4는 QSA 활성 조건상 `>2051`(자동 후보 `4K..256K`, Far로 `256K/512K/1M`). Muse는 64 배수 `4096..1M`. `DS_MAX_RUNNING=1`에서는 무시됨 |
| `DS_QWEN4_CTX` | 미지정(자동) | Qwen4 **단독(1슬롯)** 컨텍스트 지정. 다중 슬롯에서는 `DS_SLOT_CTX` 사용 | 자동: 24GB Linux `384K~512K`(INT8), 12GB `256K`. 강제 시 자동 감지보다 우선 |
| `DS_KV_RESIDENT` | 미지정(자동) | VRAM Near KV 토큰 수 직접 지정. Far로 넘기지 않고 VRAM에 둘 토큰 상한 | 양의 정수. Far 허용 시 `near <= slot_ctx` 필수. `max_running>=2`에서도 동일 |
| `DS_KV_FAR_RAM` | 활성(`1`) | Pinned Host RAM Far KV 확장 허용. `0/false/off/no`면 Far 비활성(기존 VRAM 전용과 동일) | INT8 KV + FITQ 2.0에서만 동작. Muse·Qwen4 공통(코드상 `0`만 명시 비활성) |
| `DS_SHARED_PREFIX_MIB` | `512` | 다중 슬롯 공유 Prefix 스냅샷 예산(MiB). `0`이면 비활성 | `0` 또는 `64..1024` 권장. Qwen4는 시스템 턴 경계 체크포인트, Muse는 공유 Prefix D2D 복원 사용 |
| `DS_PREFILL_INTERLEAVE_CHUNK` | Qwen4 `256` / Muse `64` | 활성 Decode가 있을 때 프리필 1스텝 상한(토큰). 작을수록 디코드 ITL이 좋아지고 프리필이 길어짐 | Muse는 기본 64(`M<=64` 패킹 직독 상한), Qwen4는 기본 256 권장. `>0` 정수 |
| `DS_MUSE_BATCH_SPEC` | 활성(`1`) | Muse `B>=2` 배치 Spec(`B×K<=16`) 사용. `0`이면 기존 배치 AR 폴백 | `0` 또는 `1`. `B=1` 단독 경로는 영향 없음. (참고: `DS_MUSE_BATCH_SPEC_GRAPH=0`은 그래프 대신 eager) |
| `DS_UNIFIED_STEP_ROWS` | `64` | Muse 디코드(B≤3)+프리필 1슬롯 통합 1-Pass 목표 행 수 `M=D+P`(디코드 Spec `D=B×K` + 프리필 `P`). `0`이면 기존 분리(디코드 라운드 + 프리필 청크) | `0` 또는 `32`/`64`(그 외 값은 16·32·64로 올림, 16은 진단용). GPU0 실측(3슬롯 디코드 중 4K 콜드): 64는 프리필 −3%·ITL −21%, 32는 ITL −50%·프리필 −44% → 기본 64. Qwen4는 미적용(MoE·GDN `M≤8`) |
| `DS_MUSE_PACKED_PREFILL_MAX` | `64` | Muse 패킹 직독 프리필 적용 상한 행 수. `17..max` 행이 `m32` 패킹 직독 경로, `0`은 기존 경로 | `0` 또는 `17..64`. 커널 상한 64(`m64`는 레지스터 스필로 기각, `m32` 2회 런치) |
| `DS_QWEN4_BATCH_SPEC` | `4` | Qwen4 배치 Spec을 적용할 최대 동시 슬롯 수 `B`. 미지정·`1`은 `4`, `0`은 끔(배치 AR) | `0` 또는 `2..4`. 다중 슬롯 배치 드래프터 통합(`2c04abc`)으로 `B=4` 실측 `487.82 tok/s`(동회 AR `401.14` 대비 `+21.6%`) 달성 → 기본값 `4` |
| `DS_L2_DISCARD` | `0`(옵트인) | dead scratch에 `discard.global.L2` (`CCTL.E.RML2`) 적용 | `0`(끔) 권장. `1/true/on` 옵트인. 8K A/B 실측 `Muse 2,873.3 vs 2,872.0`, `Qwen4 6,406.6 vs 6,424.0 tok/s`로 이득 없음 |
| `DS_PREFILL_IDLE_CHUNK` | `4096` | 활성 Decode가 없을 때 프리필 1스텝 상한(보조 설정) | 기본 유지 권장. `>= DS_PREFILL_INTERLEAVE_CHUNK` |

> `DS_SLOT_CTX`와 `DS_QWEN4_CTX`의 관계: **다중(`DS_MAX_RUNNING>=2`)은 `DS_SLOT_CTX`**, **단독은 `DS_QWEN4_CTX`**. Muse 단독 컨텍스트는 기존 자동/`DS_MAX_CONTEXT` 경로를 그대로 씁니다.

---

## 2. 능동 Far Pinned RAM 자동 산정 공식

Far RAM은 `MemAvailable`을 읽어 **하드웨어 규모에 맞게 자동 확장**합니다. 사용자가 `DS_SLOT_CTX`·`DS_KV_RESIDENT`를 명시하면 그 값이 항상 최우선이며, 한도를 넘으면 기동 시 명확한 오류로 중단합니다.

### Qwen4 (`crates/ds-models/src/models/qwen4/slots.rs::plan_qwen4_slots`)

- Far 허용 바이트: `max(0, MemAvailable − 42 GiB(PLE+임베딩 상주) − 16 GiB(OS 안전 마진))`
- Far 토큰당 바이트: **`10,880 B`** (`FullAttn 10층 × (INT8 K+V 1,024 B + 스케일/QSA 64 B)`, 코드 상수 `FAR_TOKEN_BYTES = 10,880`)
- 슬롯 고정 상태: **`116 MiB/슬롯`** (GDN S·링, PLE, QSA 원시 키)
- 슬롯당 Near 바이트: `116 MiB + near × 11,520 B` (INT8 KV) — `slot_vram_bytes(n, near, ctx) <= 가용 VRAM`
- 순서: ① `slot_ctx`에서 VRAM에 드는 최대 Near(`DS_KV_RESIDENT` 명시 시 우선) ② Far 예산 안에서 `256K/512K/1M` 확장 후보 중 최대 ③ 실패 시 VRAM 전용 결과.
- 24GB/128GB 실측 자동 결과: **단독 `Near 384K + Far 640K = 1M`**, **4슬롯 `Near 32K + Far 992K = 1M × 4`**.

### Muse (`crates/ds-cuda/src/muse_slots.rs::plan_muse_slots`)

- Far 허용 바이트: `max(0, MemAvailable − 16 GiB)`
- Global KV 토큰당 바이트: **`7,072 B`** (`13층 × 544 B`), 슬롯당 SWA 링 `41.4375 MiB` + 드래프터 링 `5.3125 MiB` + 블록 바운드 포함
- 순서: VRAM에 맞는 Near 컨텍스트 후보(`4K..256K`) 선택 → Far 예산 안에서 `1M/512K` 등 최대 `slot_ctx` 확장(`DS_SLOT_CTX` 명시 시 그 값 우선).
- 24GB/128GB 실측 결과: **`Near 128K + Far 896K = 1M × 4슬롯`**, 반복 요청 VRAM Δ `0 B`.

> `DS_KV_FAR_RAM=0`이면 Far 계산을 0으로 두어 기존 VRAM 전용 결과(단독 384K/256K, 다중 `64K×4` 등)와 100% 같습니다.

---

## 3. 하드웨어 규모별 실행 커맨드 예시

공통: `CUDA_VISIBLE_DEVICES=0`로 GPU 한 장만 사용하며 GPU1은 건드리지 않습니다. 모든 예시는 `DS_MAX_RUNNING` 미지정 시 단독 1명으로 동작합니다.

### 24GB (RTX 3090/4090) — 실측 검증 조합

```bash
# [24GB + 128GB] Muse 4슬롯 1M×4 (Near 128K + Far 896K, 실측)
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=4 DS_SLOT_CTX=1048576 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_MAX_PROMPT_TOKENS=1048576 DS_MAX_BODY_MIB=64 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2

# [24GB + 128GB] Qwen4 4슬롯 1M×4 (Near 32K + Far 992K, 자동, 실측)
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=4 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_MAX_PROMPT_TOKENS=1048576 DS_MAX_BODY_MIB=64 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Qwen4-35B-A3B-FITQ2-3.75bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw

# [24GB + 64GB] Qwen4 4슬롯 128K×4 전량 VRAM (Far 예산 64−42−16=6 GiB, Near 최대)
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=4 DS_SLOT_CTX=131072 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_MAX_PROMPT_TOKENS=131072 DS_MAX_BODY_MIB=64 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Qwen4-35B-A3B-FITQ2-3.75bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw

# [24GB + 64GB] Muse 4슬롯은 자동 Far로 Qwen4보다 넓게 확장 가능(128GB와 같은 1M×4, Far 예산 48 GiB)
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=4 DS_SLOT_CTX=1048576 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_MAX_PROMPT_TOKENS=1048576 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2

# [24GB + 32GB] Muse 2슬롯 1M×2 (Far 예산 32−16=16 GiB ≥ 2×1M×7,072 B=13.5 GiB)
# ※ Qwen4는 PLE+임베딩 42 GiB 호스트 상주가 필요해 32GB RAM 환경에서는 Muse 권장
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=2 DS_SLOT_CTX=1048576 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_MAX_PROMPT_TOKENS=1048576 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2
```

### 16GB (RTX 4080 16GB / A4000) — 자동 산정 기반 예시

```bash
# [16GB + 32GB] Muse 16G 프리셋(14.96 GiB) 2슬롯, Far 예산 16 GiB → 자동 축소
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=2 DS_KV_FAR_RAM=1 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024 \
DS_KV_RESIDENT=65536 DS_MAX_PROMPT_TOKENS=524288 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2

# [16GB + 64GB] Muse 2슬롯 1M×2 (Far 예산 48 GiB)
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=2 DS_SLOT_CTX=1048576 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024 \
DS_MAX_PROMPT_TOKENS=1048576 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2

# [16GB + 64GB] Qwen4 1.75bpw 4슬롯(자동 Near + Far 예산 6 GiB) / 128GB는 자동 확장 폭이 더 큼
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=4 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_VRAM_BUDGET_MIB=15360 DS_MAX_PROMPT_TOKENS=524288 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Qwen4-35B-A3B-FITQ2-1.75bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw

# [16GB + 128GB] Qwen4 1.75bpw 4슬롯, Far 예산 70 GiB → 자동 최대 확장
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=4 DS_KV_FAR_RAM=1 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_VRAM_BUDGET_MIB=15360 DS_MAX_PROMPT_TOKENS=1048576 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Qwen4-35B-A3B-FITQ2-1.75bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw
```

### 12GB (RTX 3060 12GB / 3080 Ti 12GB) — 자동 산정 기반 예시

```bash
# [12GB + 32GB] Muse t3 (11.05 GiB) 2슬롯 16K, Far 예산 16 GiB (VRAM 여유가 작아 단독 기본값 권장)
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=2 DS_SLOT_CTX=16384 DS_KV_FAR_RAM=1 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_EMBED_ON_HOST=1 DS_MAX_PROMPT_TOKENS=163840 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t3 \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2

# [12GB + 64GB / 128GB] Muse t3 2슬롯 자동 Far 확장 (Far 예산 48 / 112 GiB)
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=2 DS_KV_FAR_RAM=1 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 DS_EMBED_ON_HOST=1 DS_MAX_PROMPT_TOKENS=1048576 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t3 \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2

# [12GB + 64GB / 128GB] Qwen4 1.75bpw 2~4슬롯(단, PLE 42 GiB 호스트 상주 때문에 32GB RAM에서는 비권장)
CUDA_VISIBLE_DEVICES=0 DS_MAX_RUNNING=4 DS_VRAM_BUDGET_MIB=11776 DS_MAX_PROMPT_TOKENS=262144 \
DS_SPEC_DECODE=1 DS_REQUIRE_GPU=1 \
./target/release/ds-server --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Qwen4-35B-A3B-FITQ2-1.75bpw \
  --drafter-path /projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw
```

> 12GB/32GB 조합은 VRAM·RAM 여유가 작아 **동시성보다 단독 기본값(`DS_MAX_RUNNING=1`)이 안전**합니다. 상기 다중 예시는 자동 산정 규칙상 기동 가능한 출발점이며, 실기에서는 `/health`의 `max_running`·`slot_ctx`·`vram_free_bytes`를 확인하며 조정하세요.

---

## 4. 동작 확인 · 평가

```bash
# 기동 후 실제 슬롯 수·컨텍스트·Prefix 캐시 상태 확인
curl -s http://127.0.0.1:8096/health | python -m json.tool | grep -E 'max_running|slot_ctx|near_cap|prefix_cache|watchdog'

# 8대 축 종합 평가(단독 모드면 concurrency 축은 SKIP 안내로 통과, 다중이면 자동 수행)
python scripts/eval/dolsoe_eval.py --base-url http://127.0.0.1:8096 --model <model> --axes all

# 동시성 축 단독 실행
python scripts/eval/dolsoe_eval.py --base-url http://127.0.0.1:8096 --model <model> --axes concurrency
```

- `/health`: `max_running`(실제 활성 슬롯 수), `slot_ctx`, `near_cap`, `prefix_cache`, `watchdog`(치명 오류 12종 카운터 + `total`).
- `cargo test --workspace`: **687 PASS / 경고 0**. 로컬 평가 테스트: `python -m unittest discover -s scripts/eval -p "test_*.py"`.
- 공식 실측 장표: [`docs/BENCHMARK_CONCURRENCY_v3.2.0_2026-12-30.png`](BENCHMARK_CONCURRENCY_v3.2.0_2026-12-30.png) · 릴리스 Q&A: [`docs/RELEASE_QA_v3.2.0.md`](RELEASE_QA_v3.2.0.md)
