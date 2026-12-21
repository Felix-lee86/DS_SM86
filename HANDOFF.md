# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- **완료 (Phase 7: 3순위 B — DFlash2 CUDA Graph화 + M=16 Split-KV FlashDecoding 통합):**
  - **B-1 DFlash2 CUDA Graph (`458b376`):** `draft_params_dev`(32B) + greedy/topkp 2모드 `draft_graphs` 슬롯, 5층 순전파 전체 단일 `cuGraphLaunch` 재생(`DS_DFLASH_GRAPH=0` 폴백, 12커널 `spill 0 B`).
  - **B-2 M=16 Split-KV FlashDecoding (`2b4756c`):** `attn_swa_splitkv_i8_kernel` / `attn_global_splitkv_i8_kernel` / `attn_splitkv_reduce_kernel` (3커널 `spill 0 B`), 16-split 병렬 + GQA 16:1 공유 KV 로드, `ATTN_SPLITKV_SCRATCH_BYTES`(4.26MB) 고정 선할당, `verify_graph` 호환(`DS_SPLIT_KV=0` 폴백).
  - **이전 완료:** P0 안전장치 8건, 실시간 SSE(`mpsc`), W8A8 잔차 보정(에코 0), 랜덤 시드, 드래프터 $q(x)$ 반영 거절 샘플링, 1-슬롯 Prefix Caching(4K 9.1× / 8K 14.3× TTFT 단축).
- **진행 중:** `main` 통합 테스트·푸시 후 Linux RTX 3090에서 Phase 7 통합 체감 실측(`draft_ms`, `verify_ms`, 2K/4K/8K/16K Decode).

## 2. 확정된 결정
- DFlash2 그래프와 M=16 Split-KV는 모두 추론 중 동적 GPU 할당 0회(선할당 버퍼) 및 환경변수(`DS_DFLASH_GRAPH=0`, `DS_SPLIT_KV=0`) 안전 폴백을 유지한다.

## 3. 실패한 시도 (재시도 금지)
- 점질량($q=1$) 거절 샘플링(자유 생성 상한 제한), 4MiB L2 N-타일 W8A8 분할 — 모두 해결됨.

## 4. 다음 할 일
- Linux RTX 3090 4중 격리 통합 실측(`temp=0.6` 자유 생성 512tok + 2K/4K/8K/16K 요약 + 4K/8K Prefix Cache + `draft_ms`/`verify_ms` 비교).
- 실측 통과 시 실운영(`:8096`) 교체 검토.
