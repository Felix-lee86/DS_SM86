# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- **완료 (1순위 A 드래프터 $q(x)$ 거절 샘플링 + 2순위 C 1-슬롯 Prefix Caching 통합):**
  - **1순위 A (`16139ba`):** `draft_sample_topkp_f32_kernel` (40 regs/spill 0 B) + `lm_head_sample_topkp_f32_kernel` (36 regs/spill 0 B)에 드래프터 Top-K(<=64) 7,680 B 선할당 버퍼 기반 `min(1, p/q)` 수락 및 `norm(max(0, p-q))` 잔여 재샘플링 적용 (`verify_graph` 재캡처 없음, 68B Pinned D2H 유지).
  - **2순위 C (`feat/one-slot-prefix-caching`):** 직전 정상 완료 요청과 LCP(`lcp >= 16`) 매칭 시 `[0..lcp]` 프리필 스킵 및 KV·DFlash2 링 재사용(`DS_PREFIX_CACHE=0` 비활성 지원), 비정상 취소·오류·CircuitBreaker 시 `ScopeDropGuard`에서 캐시 슬롯 무조건 무효화.
- **진행 중:** `main` 통합 테스트·푸시 후 Linux RTX 3090에서 자유 생성(`temp=0.6`) 수락률·속도 상승 및 멀티턴 Prefix Cache TTFT 실측.

## 2. 확정된 결정
- `temp > 0` 투기적 검증은 드래프터 분포 $q(x)$ 기반 `min(1, p/q)` 무손실 거절 샘플링을 기본으로 하며, `q` 미유효·greedy·범위 밖 옵션은 기존 경로로 폴백한다.
- 1-슬롯 Prefix Caching은 정상 완료 시에만 보존하고, 비정상 종료 시 무조건 무효화한다.

## 3. 실패한 시도 (재시도 금지)
- 점질량($q=1$) 거절 샘플링은 자유 생성에서 타깃 Top-1 확률 상한에 묶임 — 드래프터 $q(x)$ 반영으로 해결.

## 4. 다음 할 일
- Linux RTX 3090 4중 격리 통합 실측 (`temp=0.6` 자유 생성 512tok + 요약 2K/4K + 멀티턴 4K/8K Prefix Cache Hit TTFT).
- 3순위 B (M=16 Verify 압축: Split-KV/FlashDecoding + 커널 융합 + DFlash2 CUDA Graph화) 착수.
