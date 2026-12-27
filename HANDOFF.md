# HANDOFF — Hy4.1-flash SM86 & Qwen4 최적화 (2026-12-28 01:05 KST)

## 1. 현재 상태
- **완료(로컬 `feat/hy41-flash`, 0 warn / 0 spill / 0 LDL·STL / workspace 0 failed / golden PASS):**
  - **실탄①~④**(`a6d6194`~`b07c6e4`): KV INT8(256K 1.83 GiB), 3-Way(GPU∥PCIe∥CPU), Q5 AVX2 48.5 GB/s, Tier2 O_DIRECT, Engram RAM LRU(256 MiB), 대배치 프리필(chunk≤2048), DFly2.1 동적 K.
  - **실탄⑤(이번 커밋):**
    1. GPU 바닥 단축 + `M==1` CUDA Graph (`HY41_CUDA_GRAPH=1`), `plain8_s1_fused` + `mla` 언롤: `VRAM-Only` `19.60 → 15.29~15.84 ms` (`63~65 t/s`, `AR diff=0/483328`).
    2. `preload_hot` 치명 버그 수정(`Layer 21~41=0` → `layers=41/41 min=48 max=100`).
    3. 선택 Cold(`HY41_MAX_COLD_RANK`, 기본 `16` 무손실), 디코드 승격 토글(`HY41_PROMOTE_DURING_DECODE`), 프리필 전용 바이어스(`HY41_PREFILL_CACHE_BIAS`) 추가.
- **4.0 bpw RTX 3090 + DDR3 1차 실측 결과(GPU0 `1 MiB` 클린):**
  - 100% 무손실 AR(`r=16, δ=0.02, q5`): **`17.35 tok/s`** (`57.63 ms`, `ko 18.9 / math 19.4`).
  - 선택 Cold AR(`r=4, δ=0.02, promo=1, auto`): **평균 `34.47 tok/s`** (`29.01 ms`, Hit `92.1%`, **`math 39.97 / ko 36.25`**; `δ=0` 순수도 **`33.91 tok/s`**).
  - **`DFly2.1 fix:4` (`r=4, δ=0.02`)**: 5프롬프트 평균 **`35.57 tok/s`**로 AR(`34.22`) 첫 역전 (**JSON `50.06 t/s`, Python `40.62 t/s`**).
  - 프리필(`chunk=512`): 무손실 2K `67.3`, **`r=4` 512=`137.5` / 2K=`116.8` / 8K=`104.0`**, `B1(pf_bias=100)` 512=`183.5` / 2K=`154.8` / 8K=`137.6 t/s` (`MoE=0.5s`, `attn_route=3.1s`가 85% 병목).
- **하드웨어 검증(`HW-3090`):** GPU0 VRAM 읽기 실측 `878.2 GB/s`(96.3%), 261W<290W, 스로틀 0 → 잔여 병목은 100% SW.

## 2. 확정된 결정
- 기본값은 **100% 무손실**(`HY41_MAX_COLD_RANK=16`, `HY41_CACHE_BIAS=0`, `HY41_PROMOTE_DURING_DECODE=1`, `HY41_EVICT_POLICY=lru`, `HY41_PCW=0`, `HY41_CUDA_GRAPH=1`).
- 유료 Modal `2.4 bpw` 변환은 **보류**(대표님 최종 결정 전까지 실행 금지, `4.0 bpw` $0 돌파 우선).
- 프로덕션 `/projects/DS_SM86`, GPU1(`dolsoe-gpu1`), 로컬 미추적 `16이면` 절대 무접촉.

## 3. 실패한 시도 (재시도 금지)
- SVD 저랭크 대체(full-rank `rank@90%=738~1008`), Q2/Q3/Q4 CPU 재양자화(cos 0.81~0.990 붕괴), `cuMemHostRegister` READ_ONLY(CUDA 801), LFU 퇴거(프리필 전문가 고정 → 회귀), `HY41_PROTECT_LRU=1`(회귀), `HY41_PROMOTE_DURING_DECODE=0`(정적 히트맵 도메인 불일치로 Hit `-17%p` 하락), `A2(r=2)/A0(r=0)` 디코드(품질 붕괴).

## 4. 다음 할 일
1. **Hy4.1 프리필 300~500+ t/s 돌파 (Opus 5.5 워커):** `crates/ds-cuda/src/hy41_exec.rs`의 `run_attn_block` 내부 선형 5종(`q_a/q_b/kv_a/linear_gate/o_proj`)을 `M=16` 반복 → `M=chunk` 대배치 fitq2 GEMM화 (`attn_route` 3.1s → ~0.5s 단축).
2. **Hy4.1 Spec `M=2..5` 검증 가속:** `M=3~5` 구간 CUDA Graph + `K=2~3` 탐색으로 4.0bpw `DFly2.1` `45~65+ t/s` 도달 검증.
3. **Qwen4-35B-A3B 250~350+ / 700~900+ t/s 돌파 (Opus 5.5 워커):** `nsys` 프로파일링으로 확인된 `5.8 ms` 고정 런치/비그래프 오버헤드 제거(CUDA Graph + 커널 융합, `crates/ds-cuda/src/qwen4*`).
