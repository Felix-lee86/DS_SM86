# 돌쇠엔진(DS_SM86) v3.0.0 릴리스 안내 (Q&A)

> **측정 환경:** NVIDIA GeForce RTX 3090 24GB 1장 (`290 W` 고정), 단일 바이너리 `ds-server v3.0.0` (17 cubin / 500+함수 `spill 0 B`, `cargo test --workspace` 510 PASS). 모든 수치는 **돌쇠엔진 단독 실측**입니다.

---

### Q1. `v3.0.0`의 주요 변경 사항은 무엇인가요?

- **FITQ 2.0 포맷 지원:** `fq0p5`~`fq6`, `plain8`, `int8row` 등 FITQ 2.0 16종 통합 코덱을 네이티브 지원합니다. 기존 FITQ 1.0(`.fitq`) 체크포인트도 폴더 내 파일 형식에 따라 자동 분기되어 그대로 사용할 수 있습니다.
- **신규 공식 체크포인트 라인업:**
  - `Muse-Glimmer-1.5-30B-FITQ2-3.8bpw` (24GB 1M 메인 / 16GB 1M 확장)
  - `Qwen4-35B-A3B-FITQ2-3.75bpw` (24GB 256K 메인)
  - `Qwen4-35B-A3B-FITQ2-1.75bpw` (12GB 128K 확장)
- **Zero-VRAM 비전 및 투기 디코딩 통합:** FITQ 2.0 비전(`fq6`) 온디맨드 스트리밍(`+0 B` 상주 VRAM)과 DFlash2 투기 디코딩(`lmhead_svd512.bin` 동봉)을 단일 바이너리에서 지원합니다.

---

### Q2. GPU VRAM별 권장 모델과 실측 요약은 어떻게 되나요?

| 환경 | 권장 모델 | VRAM (가중치 / 총) | 컨텍스트 | AR / Spec | 비전 · 무손실 |
|---|---|---:|---|---|---|
| **24GB 메인 (Dense · 1M)** | `Muse 3.8bpw` | `15.79 / 21.58 GiB` | `1M` (`Near 512K`) | AR `45.9` · Spec `28.2~28.6 ms` | `512² 1.00s` · `FHD 2.87s` (`+0 B`) · `AR==Spec 4/4` |
| **16GB 확장 (Dense · 1M)** | `Muse 3.8bpw` | `13.19 / 14.96 GiB` | `1M` (`Near 64K`) | Spec `29.4 ms` (`59~284 t/s`) | `16K PF 2,312` · `512² 1.14s` (`+0 B`) · SVD+비전 ON |
| **24GB 메인 (MoE · 256K~384K)** | `Qwen4 3.75bpw` | `15.87 / 20.86~22.36 GiB` | `256K` 자동 (`384K` 수동) | AR `142.3` · Spec `12.0~12.6 ms` | `512² 0.33s` (`+0 B`) · `AR==Spec 4/4` |
| **12GB 확장 (MoE · 128K)** | `Qwen4 1.75bpw` | `7.84 / 10.53 GiB` | `128K` (`INT8 KV`) | AR `155.8` · Spec `104~272 t/s` | `512² 1.72s` (`+0 B`) · `AR==Spec 4/4` |

- **16GB 확장 기동 옵션 (`Muse 3.8bpw`, 기본 `1M`):** `DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024 DS_KV_RESIDENT=65536` *(호스트 RAM이 부족한 경우에만 `DS_MAX_CONTEXT` 축소)*
- **24GB 384K 풀활용 (`Qwen4 3.75bpw`):** `DS_QWEN4_CTX=393216` (`22.36 GiB`, OOM 없이 정상 동작 확인)
- **12GB 하위 호환 (`Muse`):** FITQ 1.0 `Muse-Glimmer-1.5-30B-FITQ-t3` (`11,053 MiB`)도 `v3.0.0` 단일 바이너리에서 그대로 지원합니다.

---

### Q3. `Muse 3.8bpw` 품질 및 7대 축 평가 결과는 어떤가요?

- **Held-out 양자화 품질 (`eval_report.json`, 86,025 tokens / 84 docs):**
  - `KL mean`: `0.011664` · `Top-1`: `96.83%` (Code `98.80%`, 8K–16K `98.06%`) · `Top-5`: `99.96%` · `ΔPPL`: `+0.517%` (`2.37795 → 2.39024`)
- **공식 7대 축 평가 (`dolsoe_eval.py`): `7/7 PASS`**
  - Health / Integrity (`T=0` 결정론·상태 격리) / Quality (한자 `0` · 가나 `0` · 깨진 UTF-8 `0` · 8-gram 반복 `0` · length 절단 `0` · JSON `5/5`) / NIAH (32K `3/3`, 64K `3/3`) / Tools (`4/4`, 결함 `0`) / Tokenizer (HF `0`오차) / SpeedBench (고정 12문항 `12/12`)

---

### Q4. SpeedBench 8분야 개별 속도 및 프리필 실측 수치는 어떻게 되나요?

> 3개 티어 모두 고정 12문항 `12/12 PASS`, RTX 3090 24GB `290 W` 단독 실측입니다.

| 분야 | **Muse `3.8bpw` ON** | **Muse `3.8bpw` OFF** | **Qwen4 `3.75bpw` ON** | **Qwen4 `3.75bpw` OFF** | **Qwen4 `1.75bpw` ON** | **Qwen4 `1.75bpw` OFF** |
|---|---:|---:|---:|---:|---:|---:|
| `prose` | **487.59** | 151.25 | **169.3** | 223.6 | **267.5** | 229.3 |
| `code` | **413.29** | **469.16** | **415.6** | **539.6** | **266.5** | 384.4 |
| `json` | **460.84** | 312.88 | **230.4** | 283.0 | **214.2** | 387.1 |
| `random` | **467.89** | 142.70 | **135.7** | 137.3 | **160.0** | 323.6 |
| `literature` | **466.62** | 135.46 | **194.7** | 114.9 | **174.9** | 149.1 |
| `pattern` | **282.82** | **506.72** | **253.1** | **965.0** | **283.9** | **1,063.9** |
| `math` | **405.83** | 213.16 | **321.9** | 277.8 | **380.9** | 334.5 |
| `reasoning` | **498.53** | 236.32 | **284.7** | 275.5 | **286.7** | 337.0 |

- **순수 콜드 프리필 (`tok/s`, `cached=0`):**
  - `Muse 3.8bpw` (24GB): 2K `2,864` · 16K `3,026` · 32K `3,048` · **128K (`127,403 tok`) `3,097`** (32K 2회차 Prefix 캐시 100% 히트 `TTFT 76.1 ms`)
  - `Qwen4 3.75bpw` (24GB): 2K `7,201` · 16K `7,180` · 32K `6,705` · Hard 130K `6,798` (Decode `180.7 tok/s`)
  - `Qwen4 1.75bpw` (12GB): 2K `7,488` · 16K `6,924` · 32K `6,883` · Hard 110K `6,562` (Decode `229.8 tok/s`)

---

### Q5. 다운로드 및 기동 확인은 어떻게 하나요?

- **엔진 저장소:** [`https://github.com/Felix-lee86/DS_SM86`](https://github.com/Felix-lee86/DS_SM86) (`v3.0.0`)
- **HuggingFace 공개 체크포인트:**
  - [`felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw) (`lmhead_svd512.bin` 및 `fq6` 비전 포함)
  - [`felix86lee/Qwen4-35B-A3B-FITQ2-3.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-3.75bpw) (24GB)
  - [`felix86lee/Qwen4-35B-A3B-FITQ2-1.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-1.75bpw) (12GB)
- **기동 확인:** 서버 기동 후 `GET /health`에서 `"version": "3.0.0"`, `"ready": true`, `"cublas": true`, `"spec_decode": true`, `"draft_svd": true`, `"vision": true`를 확인하시면 됩니다. 상세 프리셋은 [`docs/USER_CASES.md`](USER_CASES.md)를 참고하세요.
