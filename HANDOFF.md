# HANDOFF — Hy4.1-flash SM86 & Qwen4 최적화 (2026-12-28 09:47 KST)

## 1. 현재 상태
- **완료(로컬 `feat/hy41-flash`, 0 warn / 0 spill / 0 LDL·STL / workspace 566/566 PASS, GPU0 `1 MiB` 클린):**
  - **Hy4.1 `[H4-S11-VRAM]`(이번 커밋 — 무손실 VRAM +701슬롯 + P1 버그 3건 + 워커 스핀 3ms):**
    - DP 8티어(`HY41_EXACT_TIERS=8`, 패딩 낭비 `14.5%→2.0%`, `+~465슬롯`) + `kv_b` packed 사본 코어 VRAM 제외(`-481.8 MiB`, `+125슬롯`) + 청크 인지 예약(`HY41_VRAM_SAFETY_MIB=576`, `+~110슬롯`) → **슬롯 `3,578 → 4,279 (+19.6%)`**, 8K+chunk2048 최소 free `579 MiB` PASS.
    - `HY41_POOL_SPIN_US=3000`: 층 사이 워커 `park/condvar` 순차 기상 제거(`wake 0.39→0.02ms`, `barrier 2.83→1.69ms`, `pool 33.7→27.3ms`).
    - P1 치명 버그 3건 수정: `PromoteFetcher` 실패 시 반납·inflight 해제, `DFly pos≥2048` sparse `sel` 스냅샷, `gpu_runtime` 경계 `k` 클램프+AR 폴백.
    - **실측 (4.0 bpw 무손실 `r=16`, `Q5 auto`, `thr=4`, `BUS=0.2`):**
      - 4프롬프트 `δ=0.02`: `18.54 → 20.72 t/s` (`53.95 → 48.27 ms`, +11.8%); 5프롬프트 AR **`21.03 t/s`** (`47.55 ms`, 3060×2대 Basalt `22.1` 근접).
      - `δ=0` 완전 순수: `15.56 → 16.86 t/s` (**출력 MD5 100% 바이트 동일 `920cc53e`**), `golden AR diff=0/483328` PASS.
      - 보너스 `r=4 K=2`: `42.88 → 47.56 tok/s` (`r=4 AR` `37.94 t/s`).
    - 미해결 단서: `pool 27.3 ms` 중 스레드당 `busy 11.4 ms` → 잔여 `~14 ms` 꼬리 불균형/선점(상시 백그라운드 부하 ~1.5코어 확인됨) 계측 필요.
- **진행 중:** `[H4-S12-PFMOE]` (Opus 5.5 high, detached) — P0 무손실 프리필 MoE `12.6~50배` 재독 제거 + 8K DSA `kv_b` 공유 & 인덱서 wide TC.

## 2. 확정된 결정
- **무손실(`r=16`) 성능 최우선.** 문제 발생 시 줄기 시작점부터 앞뒤를 확인해 틀어진 지점만 정밀 수정(과도한 갈아엎기 금지).
- `/projects/DS_SM86`, GPU1(`dolsoe-gpu1`), 로컬 `16이면` 절대 무접촉.

## 3. 실패한 시도 (재시도 금지)
- Hy4.1: SVD, Q2~Q4 CPU 재양자화, `cuMemHostRegister` READ_ONLY(801), LFU, `HY41_PROTECT_LRU=1`, `HY41_PROMOTE_DURING_DECODE=0`, `A2/A0`, MLA 3커널 분할, `plain8_gemv_partial` 8레인 셔플, `HY41_PLAIN8_MMA=1`, MLA `launch_bounds(256,2)`, `MemAvailable` 기준 Q5 98% 가드(`majflt 742/tok`), 플랫 VRAM safety 320 MiB(종료 free `0.05 GiB` 위험).
- Qwen4: side-stream 직렬화, `b64→b16x`, 2CTA/SM.

## 4. 다음 할 일
1. **`[H4-S12-PFMOE]` (실행 중, Opus 5.5):** P0 프리필 MoE `pf_pass` 16행 그룹 루프(12.6~50배 재독) → 전문가별 청크 전역 그룹 TC GEMM + 8K DSA `kv_b` 공유 & 인덱서 wide TC (`무손실 126 → 250~400+ t/s`).
2. **무손실 디코드 `pool 27.3 ms` vs `busy 11.4 ms` (`14 ms` 꼬리) 1차 계측·해소:** 스레드별 종료시각 max-min 계측 → 백그라운드 부하/스레드 수/stage2 불균형 핀포인트 타격(`21.0 → 26~30+ t/s` 무손실 AR).
3. **실서빙(`ds-server`) 기본값 정리** + 대표님 결정(프리셋 / 290W 파워캡 / 2.4bpw Modal).
