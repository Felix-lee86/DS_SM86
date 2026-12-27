# HANDOFF — Hy4.1-flash SM86 & Qwen4 최적화 (2026-12-28 08:52 KST)

## 1. 현재 상태
- **완료(로컬 `feat/hy41-flash`, 0 warn / 0 spill / 0 LDL·STL / workspace 565/565 PASS, GPU0 `1 MiB` 클린):**
  - **Hy4.1 `[H4-S10-LL]`(이번 커밋 — `Q5/Q6 auto` 100% 커버 + 코어 샤드 캐시 반납):**
    - `FAST_AUTO_MAX 28GiB` 상한 제거, 포맷 실제 슬롯 기준 순증 계산, 코어 샤드 0·1(8.9 GiB) 페이지캐시 반납, `MemFree` 12 GiB 실측 가드.
    - 4.0 bpw 무손실(`r=16, δ=0.02, Q5 auto 17,399/17,399, thr=4`): `17.47 → 18.52 t/s` (`54.00 ms`, 5프롬프트 `18.76 t/s`, `majflt=0`, 선변환 89s).
    - 4.0 bpw 고속(`r=4, K=2`): `40.78 → 42.88 tok/s` (**4.0 bpw로 chonk 2.7 bpw 41.8 t/s 디코드까지 추월!**).
    - 실측 판명: Q5 98% 커버인데도 `pool_ms=33.7 ms` (`183 µs/exp`, `23 GB/s` vs 단독 `100 µs / 48.5 GB/s`). 무손실 `r=16` `DFly K=2/3`은 `verify 143/184 ms`로 AR 미역전(`15.88 / 14.36 t/s`).
  - **Hy4.1 `[H4-AUDIT]` 전수 감사 완료(1차 매니페스트 실측 교정):**
    - P0 #1: 프리필 MoE `pf_pass` 16토큰 그룹 루프 → **가중치 12.6~50배 재독**(2048청크 3.75 TB/청크) — 무손실 프리필 126 vs 3060×2 632 t/s의 1순위 원인.
    - P0 #2: 8K DSA sparse `kv_b` 토큰당 14.7 MB 재독 + 인덱서 16행 GEMV → `attn_route 0.53→1.13s`.
    - P0/P1 #3: VRAM `+700~1,070 슬롯 (+23~30%)` 회수 가능(다단 정확 티어 `+400~480`, 클램프 `1.09→0.30 GiB` `+200~240`, `kv_b` packed 중복 제거 `+100~150`, DFly Q8 `+240`).
    - P1 치명 버그 3건: `PromoteFetcher` 실패 시 6회 후 영구 데드락, `DFly pos≥2048` sparse `exec.sel` stale, `gpu_runtime` 경계 `k` 미클램프.
- **진행 중:** `[H4-S11-VRAM]` (Opus 5.5 high, detached) — **무손실(`r=16`) 중심** VRAM `+700~870 슬롯` 100% 무손실 회수 + P1 버그 3건 수정 + CPU `183 µs (23 GB/s)` 병목 계측·타격.

## 2. 확정된 결정
- **무손실(`r=16`) 성능을 최우선 기준으로 삼고**, 손실 옵션(`r=4`/`B1`) 숫자로 무손실 결함을 가리지 않는다.
- 모든 수정은 1차 실측/코드 근거로 확정된 병목만 타격. `/projects/DS_SM86`, GPU1, 로컬 `16이면` 무접촉.

## 3. 실패한 시도 (재시도 금지)
- Hy4.1: SVD, Q2~Q4 CPU 재양자화, `cuMemHostRegister` READ_ONLY(801), LFU, `HY41_PROTECT_LRU=1`, `HY41_PROMOTE_DURING_DECODE=0`, `A2/A0`, MLA 3커널 분할, `plain8_gemv_partial` 8레인 셔플, `HY41_PLAIN8_MMA=1`, MLA `launch_bounds(256,2)`, **`MemAvailable` 기준 Q5 98% 가드**(커널이 s_row·부호 회수 → `majflt 628~742/tok`, 70~74 ms 악화).
- Qwen4: side-stream 직렬화, `b64→b16x`, 2CTA/SM.

## 4. 다음 할 일
1. **`[H4-S11-VRAM]` (실행 중, Opus 5.5):** VRAM 다단 티어 + 클램프 축소 + `kv_b` 중복 제거(`3,578 → ~4,400 슬롯`) + P1 버그 3건 + CPU `183 µs` 계측·타격 → **무손실(`r=16`) 디코드 3060×2대(`22.1 t/s`) 추월**.
2. **`[H4-S12-PFMOE]` (직후 연속 투입):** P0 프리필 MoE `12.6~50배` 재독 제거(전문가별 청크 전역 TC GEMM) + 8K DSA `kv_b` 공유 & 인덱서 wide TC → **무손실 프리필 `126 → 300~500+ t/s`**.
3. **실서빙(`ds-server`) 기본값 정리** + 대표님 결정(서빙 프리셋 / 290W 파워캡 / 2.4bpw Modal).
