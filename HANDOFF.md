# HANDOFF — Hy4.1-flash SM86 & Qwen4 최적화 (2026-12-28 02:23 KST)

## 1. 현재 상태
- **완료(로컬 `feat/hy41-flash`, 0 warn / 0 spill / 0 LDL·STL / workspace 0 failed / golden PASS):**
  - **실탄①~⑤**(`a6d6194`~`a406591`): KV INT8(256K 1.83 GiB), 3-Way, Q5 AVX2 48.5 GB/s, Tier2 O_DIRECT, Engram RAM LRU, `M==1` CUDA Graph(`VRAM-Only 15.8ms`), `preload_hot` 41/41 버그 수정, 선택 Cold `r=4` AR **`34.5 t/s`** / DFly `fix:4` **`35.6 t/s`** (JSON `50.1`).
  - **실탄⑥(이번 커밋 — FITQ 2.0 Tensor Core 대배치 프리필 + 공유 MLA 프리필 커널):**
    - `exec_linear_wide` (`fitq2_pf_dense_packed_kernel` TC, 타일 `HY41_PF_WIDE=256`), 대배치 iHC/norm/RoPE/kv-split(`dtod 54,914→290회`), `hy41_gated_mla_prefill_kernel`(밀집 16tok 공유) + `hy41_gated_mla_sparse_prefill_kernel`(DSA `pos≥2048` 16헤드 공유), Engram 조회 병렬 선계산.
    - **4.0 bpw 프리필 1차 실측 (`512 / 2K / 8K`, 3종 모두 `gate1=gate2=true` PASS, 8K free `863 MiB`):**
      - `B1(pf_bias=100)`: `183.5 / 154.8 / 137.6` → **`392.5 / 368.6 / 315.7 tok/s`** (`attn_route 3.1s→0.63s`, 4.9× 단축! 4.0bpw로 chonk 2.7bpw `308.5 t/s` 돌파)
      - `r=4`: `137.5 / 116.8 / 104.0` → **`170.2 / 166.4 / 151.4 tok/s`**
      - 100% 무손실(`r=16, δ=0`): 2K `67.3 → 89.4`, 8K `62.9 → 84.1 tok/s`
- **완료(읽기 전용 해부 `[Q4-NSYS]`):** Qwen4 `5.8 ms` 고정비 실체 확정 — CUDA Graph는 이미 100% 적용이나 **1토큰 1,829 노드(커널 1,189 + cross-stream event 640)** 폭발 + `M=1` GDN 2중 replay(`180 MB/tok`) + `131 KB` H2D.
- **진행 중:** `[Q4-S1]` Qwen4-35B-A3B Phase 0 `nsys` + Phase 1(640 event 제거 + M=1 GDN in-place + H2D 축소) + Phase 2(커널 융합) 착수.

## 2. 확정된 결정
- 모든 스텝·조사 완료 시 **자가 반문("왜?") 루프**(이론 바닥 vs 실측 vs 커널 정합성 의심 → 즉시 개선 착수) 강제 적용.
- 기본값은 **100% 무손실**(`HY41_MAX_COLD_RANK=16`, `HY41_CACHE_BIAS=0`, `HY41_CUDA_GRAPH=1`, `HY41_PF_WIDE=256`).
- 유료 Modal `2.4 bpw` 보류 유지. `/projects/DS_SM86`, GPU1, 로컬 `16이면` 무접촉.

## 3. 실패한 시도 (재시도 금지)
- SVD 저랭크 대체, Q2/Q3/Q4 CPU 재양자화, `cuMemHostRegister` READ_ONLY(801), LFU 퇴거, `HY41_PROTECT_LRU=1`, `HY41_PROMOTE_DURING_DECODE=0`(Hit -17%p), `A2(r=2)/A0(r=0)` 디코드.

## 4. 다음 할 일
1. **`[Q4-S1]` Qwen4-35B-A3B 5.8ms 타격 (Opus 5.5 워커):** Phase 0 `nsys` 노드 트레이스 → Phase 1(640 event 제거, `M=1` GDN in-place, H2D 축소) → Phase 2(`hc_mid`/`shared`/`kv-inv` 융합, 목표 AR `250~350+` / Spec `650~900+ t/s`).
2. **Hy4.1 프리필 2차 (`B1 600~1,000+ t/s`):** `Exact BF16` 84개(`98ms`) BF16 캐스트+cuBLAS TC GEMM화 + MLA 프리필 커널 2CTA/SM·TF32화 (`attn_route 0.63s → ~0.25s`).
3. **Hy4.1 디코드 `VRAM-Only 15.8 → 9~10 ms` & `DFly2.1 M=2..5`:** `nsys`로 남은 `8.4 ms` 범인 제거 + `M=2..5` Graph/MMA로 4.0bpw `45~65+ t/s` 도달.
