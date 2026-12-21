# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- **완료 (2순위 C: 1-슬롯 Prefix Caching, 브랜치 `feat/one-slot-prefix-caching`):**
  - `crates/ds-models/src/engine.rs`: 직전 정상 완료 요청의 `prefix_tokens`·`committed_len` 1-슬롯 보존, LCP(최소 16토큰) 히트 시 `[0..lcp]` 프리필 생략 및 잔여 `[lcp..prompt_len]`만 계산, `lcp==prompt_len`은 `prompt_len-1`로 클램프, `DS_PREFIX_CACHE=0` 비활성화, 응답 `cached_toks`/`cached_tokens`에 실제 재사용 `lcp` 기록.
  - `crates/ds-cuda/src/muse_gpu_exec.rs`: `DflashGpuState::rewind_to(position)`로 DFlash2 링/캡처 상태를 `lcp`로 안전 되감기.
  - `crates/ds-models/src/guards.rs`: `ScopeDropGuard::disarm()` 추가. 정상 완료+Prefix 활성 시에만 보존하고, 취소/오류/NaN/CircuitBreaker는 Drop 가드가 슬롯 무효화+KV/DFlash 초기화.
  - `crates/ds-server/src/main.rs`: 응답 메타에 `cached_tokens`와 OpenAI `prompt_tokens_details.cached_tokens` 추가.
  - 단위 테스트 5종 추가: LCP 히트/잔여 프리필, 완전 불일치, `lcp==prompt_len` 클램프, 취소·CircuitBreaker·오류 정리, `DS_PREFIX_CACHE=0` 비활성화.
  - 검증: `cargo test --workspace --offline` 전 크레이트 PASS(ds-core 90, ds-cuda 162, ds-models 66, ds-pack 2, ds-server 27; 실패 0).

## 2. 확정된 결정
- 1-슬롯 KISS: 직전 정상 완료 토큰열(프롬프트+확정 생성 토큰)만 보존하고, LCP 최소 16토큰·`near_cells`·DFlash2 링 범위를 만족할 때만 부분 프리필한다.
- 정상 완료 시 가드를 disarm해 KV/DFlash2 상태를 다음 요청으로 인계하고, 비정상 경로는 기존처럼 즉시 동기화·세션 초기화한다.

## 3. 실패한 시도 (재시도 금지)
- 없음. CUDA 샘플링 커널(`embed_lmhead.cu`, `dflash2.cu`)은 요청 범위대로 수정하지 않았다.

## 4. 다음 할 일
- Linux RTX 3090에서 실모델 멀티턴(2K~16K) TTFT 및 `cached_tokens` 실측 검증.
- 3순위(4K+ Verify/DFlash2 병목 해소) 이어서 진행.
