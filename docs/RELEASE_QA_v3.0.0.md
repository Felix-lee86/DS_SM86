# 돌쇠엔진(DS_SM86) v3.0.0 릴리스 — 커뮤니티 Q&A

> **측정 환경:** NVIDIA GeForce RTX 3090 24GB 1장 (`290 W` 고정), 단일 바이너리 `ds-server v3.0.0` (17 cubin / 500+함수 전원 `spill 0 B`, `cargo test --workspace` 509 PASS / 0 FAIL). 모든 수치는 **돌쇠엔진 단독 실측**입니다.

---

### Q1. `v3.0.0`은 기존 `v2.2.x`에서 무엇이 메이저로 바뀌었나요?

**양자화 엔진 세대가 FITQ 1.0 → FITQ 2.0 16종 통합 코덱(`fq0p5`..`fq6`, `plain8`, `int8row`)으로 올라갔습니다.**
- 기존 `.fitq` (FITQ 1.0) 체크포인트도 그대로 자동 분기·구동되지만, 이제 `fitq_manifest.json` 기반 FITQ 2.0 모델을 네이티브 `sm_86` Tensor Core 커널로 직접 실행합니다.
- 모델별·레이어별 혼합 비트 정밀도(`3.8bpw` / `3.75bpw` / `1.75bpw`)를 단일 엔진에서 지원해, **소비자용 24GB 1장은 물론 16GB·12GB 단일 카드까지 30B~35B 멀티모달 + 초장문 + 투기 디코딩**을 올릴 수 있습니다.

---

### Q2. `Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`는 기존 FITQ 1.0 대비 품질과 속도가 어떤가요?

직접 H100에서 표준 풀품질(`--bpw 3.8 --head int8 --embedding int8 --vision fq6`, `--fast-conversion` 미사용)로 변환해 HuggingFace([`felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw))에 공개했고, 엔진 커널도 전면 개편했습니다.

- **Held-out 품질 (`eval_report.json`, 86,025 tokens / 84 docs):**
  - `KL mean` **`0.011664`** · `Top-1` **`96.83%`** (Code `98.80%`, Structured `98.69%`, STEM `98.29%`, 8K–16K `98.06%`) · `Top-5` **`99.96%`** · **`ΔPPL +0.517%`** (`2.37795 → 2.39024`).
- **공식 7대 축 평가 (`dolsoe_eval.py`): `7/7 ALL PASS`**
  - Quality: 한국어 10문항 **한자 `0` · 가나 `0` · 깨진 UTF-8 `0` · 8-gram 반복 `0` · length 절단 `0` · JSON `5/5`**.
  - NIAH: **32K `3/3 Exact` (`5.39 s`) · 64K `3/3 Exact` (`10.53 s`)**.
  - Tools: **4/4 (결함 `0`)** · Tokenizer: **HF 5종 불일치 `0`** · Integrity: `T=0` 결정론·상태격리 PASS.
- **디코드 & 프리필 속도 (RTX 3090 24GB 1장, `290 W`, + `DFlash2-t2` + 동봉 `lmhead_svd512.bin`):**
  - **순수 AR (`M=1`)**: **`45.88 tok/s`** (`21.79 ms/tok`)
  - **Spec round (`M=16`)**: **`28.23~28.60 ms`** (`AR == Spec` **4/4 100% 바이트 일치**)
  - **콜드 프리필**: 2K `2,541` · 16K `3,026` · 32K **`3,048 tok/s`** (32K 2회차 Prefix 캐시 100% 히트 **`TTFT 76.1 ms`, `133×`**)
  - **가중치 / 총 VRAM**: `15.79 / 21.58 GiB` (`1M` 컨텍스트 기동, `Near 512K`)

---

### Q3. SpeedBench는 평균 말고 8분야 개별 수치를 전부 볼 수 있나요?

물론입니다. 돌쇠엔진 `v3.0.0` RTX 3090 `290 W` 단독 실측 **8분야 개별 Decode (`tok/s`)** 전문입니다(고정 12문항 3개 티어 모두 `12/12 PASS`):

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

- **Hard 장문**: Muse `3.8bpw` (`130,816` tok) Decode **`136.15 tok/s`** · Qwen4 `3.75bpw` (`130,816` tok) Decode **`180.7 tok/s`** / Prefill **`6,798 tok/s`** · Qwen4 `1.75bpw` (`110,000` tok) Decode **`229.8 tok/s`** / Prefill **`6,562 tok/s`**.

---

### Q4. `Muse 3.8bpw`가 처음에는 `51.9 ms/round`였다는데 어떻게 `28.2 ms`까지 줄였나요?

`nsys` 1차 실측으로 병목을 하나씩 깨부쉈습니다:
1. **`plain8` LM-head 2회 (`14.67 → 2.52 ms`, `-12.15 ms`)**: 타깃용 `fitq2_plain8_lmhead_m16_kernel` (`1.58 ms`, `854 GB/s`, 2-stage `cp.async` + scale/softcap 1-Pass 융합) 신설 + 드래프터용 `lmhead_svd512.bin` (`rot_in=128`, `tail top1=100%`) 연결.
2. **전치 MMA (`26.47 → 18.46 ms`, `-8.01 ms`)**: `mma(A=Act[16×32], B=W[8×32])`로 역할 전치해 `__shfl_xor_sync` 16회/블록 → **0회** 제거 + SMEM 뱅크 패딩(`KB_STRIDE=8*W+4`) + `fq3p5`/`fq4p5` 3워드 무분기 고속 디코드.
3. **단일 융합 커널 `fitq2_mma_m16_fused_kernel` (`M=1..16` 공용, `-1.9 ms` + AR `+27.6%`)**: `splitk_finish` 416회 별도 런치를 인라인 에필로그로 통합(Gate/Up `S=1` 직결, `S>=2` `atom.inc` 고정순서 합산)하고 `M=1` AR도 같은 전치 MMA 경로로 통합해 **AR `35.9 → 45.9 tok/s`와 `AR == Spec` 100% 비트 동일성**을 동시에 달성했습니다.

---

### Q5. 비전(멀티모달)도 FITQ 2.0에서 VRAM을 안 쓰나요?

네, **상주 VRAM `+0 B` (Zero-VRAM 온디맨드)** 그대로입니다.
- `Muse 3.8bpw`의 50층 비전 타워는 `fq6`로 압축돼 있는데, 기동 시 호스트 RAM에서 16스레드 병렬 역양자화·역-FWHT128로 준비해 두고 이미지 요청 때만 기존 프리필 스크래치로 스트리밍합니다.
- 실측: Muse `512×512` **`0.998 s` (`+0 B`)**, FHD `1920×1080` **`2.869 s` (`+0 B`)** / Qwen4 `3.75bpw` `512×512` **`0.334 s` (`+0 B`)** / Qwen4 `1.75bpw` 12GB FHD **`2.17 s` (`+0 MiB`)**.

---

### Q6. 16GB나 12GB 카드에서도 `v3.0.0` FITQ 2.0 모델을 쓸 수 있나요?

네, 단일 바이너리로 4개 티어를 모두 실측 검증했습니다:
- **16GB 카드 — `Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`**: `DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024 DS_MAX_CONTEXT=131072 DS_KV_RESIDENT=65536` → 총 VRAM **`14.85 GiB`**, `draft_svd: true`, `vision: true`, Spec `29.8 ms` (`64~268 tok/s`), 16K PF `2,214 tok/s`, 비전 `1.25 s` PASS.
- **12GB 카드 — `Qwen4-35B-A3B-FITQ2-1.75bpw`**: 총 VRAM **`10.94 GiB`** (`128K INT8 KV`), AR `154 tok/s`, Spec `133~517 tok/s`, FHD 비전 `2.17 s` (`+0 MiB`) PASS.

---

### Q7. 모델과 코드는 어디서 받을 수 있나요?

- **엔진 GitHub:** [`https://github.com/Felix-lee86/DS_SM86`](https://github.com/Felix-lee86/DS_SM86) (`v3.0.0`)
- **Muse-Glimmer-1.5-30B-FITQ2-3.8bpw (`lmhead_svd512.bin` 동봉):** [`felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw)
- **Qwen4-35B-A3B-FITQ2-3.75bpw (24GB):** [`felix86lee/Qwen4-35B-A3B-FITQ2-3.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-3.75bpw)
- **Qwen4-35B-A3B-FITQ2-1.75bpw (12GB):** [`felix86lee/Qwen4-35B-A3B-FITQ2-1.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-1.75bpw)
- **체크리스트:** 기동 후 `/health`에서 `"version": "3.0.0"`, `"ready": true`, `"cublas": true`, `"spec_decode": true`, `"draft_svd": true`, `"vision": true`를 확인하시면 바로 풀속도로 동작합니다.
