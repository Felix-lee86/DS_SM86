# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- **완료 (브랜치 `fix/p0-perf-regression-and-sampler-wire`):**
  - **성능 퇴행 원인 규명:** 코드 회귀 아님(측정 프롬프트 불일치). Linux 3090에서 동일 프롬프트·동일 env(`DS_SPEC_DECODE=1 DS_DEBUG_SPEC=1 DS_CUDA_GRAPH=1`)로 `d549f33`과 `aa6633a`를 각각 실측:
    - `e2e34bf_b2`(인공지능 GPU 추론…): `d549f33` 168.24 tok/s(avg_accepted 123/15창=8.200) vs `aa6633a` 168.26 tok/s(동일 수락 123/15창, 누적표시 7.750은 워밍업 1창 포함).
    - 수도 설명 프롬프트(대한민국의 수도에 대해…): `d549f33` 56.92 tok/s vs `aa6633a` 56.67 tok/s, 출력·수락률 동일(G20 정상회의 반복은 모델 품질 현상, 양 커밋 공통).
    - `avg_accepted=0.38`은 여러 요청 누적 평균이고, `cuda_graph_captures/hits=0`은 `cuda_graph_counters()`가 M1 그래프만 집계(spec M17 verify 그래프 미포함)라 양 커밋 모두 0. **P0로 인한 성능 회귀 없음 → 엔진 코드 수정 불필요.**
  - **샘플링 API 연결 (`ds-server`):** `/v1/chat/completions`·`/v1/messages`가 `temperature`/`top_p`/`top_k`를 파싱해 `SamplerConfig`로 전달. 미지정/null은 기존 greedy 기본값(`temperature=0, top_p=1, top_k=0`) 유지, 잘못된 타입/범위 초과는 400.
  - **경고 제거:** `AppState::new`를 `#[cfg(test)]`로 한정해 release `dead_code` 경고 제거.
  - **회귀 테스트:** 파서 기본값/유효/무효 케이스, chat·messages 엔드포인트의 엔진 샘플러 설정 전달 검증 추가.
  - **검증:** 로컬 `cargo test --workspace --offline` 전 크레이트 **329 PASS** (90+156+57+2+24), 코드 컴파일 경고 0(로컬 nvcc 부재 mock 안내만 환경 경고).
- **진행 중:** `main` 병합 후 Linux RTX 3090에서 (1) `e2e34bf_b2` 기준 168+ tok/s 회귀 없음 재확인, (2) `temp=0.6 top_p=0.95 top_k=40` 실요청 동작·`U+FFFD` 0 확인.

## 2. 확정된 결정
- 단일 선할당 `GenerationArena` 구조상 서버 진입점을 `Semaphore(1)`로 직렬화하고, 엔진 레벨 `ScopeDropGuard`로 비정상 중단 시 GPU 동기화 후 상태를 반드시 초기화한다.
- `temp > 0`에서는 GPU 투기적 거절 샘플링 구현 전까지 단일 토큰 경로로 무손실 폴백하여 분포 왜곡을 원천 차단한다.
- API 샘플링 기본값은 기존 동작과 동일하게 greedy. `temperature`·`top_p`는 유한 f32, `top_k`는 0 이상 u32만 허용(위반 시 400).

## 3. 실패한 시도 (재시도 금지)
- 4MiB L2 N-타일 W8A8 분할(타일 과분할), FA2 동적 smem 중복 전달(코드 1), `verify_graph` DFlash 호스트 탭 상태 미복원 — 모두 해결됨.
- 성능 퇴행을 `near_cells` 가드·`ScopeDropGuard`/워밍업 초기화 코드 회귀로 추정한 접근 — 동일 프롬프트 A/B 실측으로 반증(양 커밋 동일 성능).

## 4. 다음 할 일
- `fix/p0-perf-regression-and-sampler-wire`를 `main`에 병합 후 Linux 3090 실측: `e2e34bf_b2` 성능 168+ tok/s 유지 확인, `temp=0.6/top_p=0.95/top_k=40` 요청이 실제 샘플링 경로(spec 비활성·단일 토큰)로 동작하는지 확인.
- 추가 성능 개선 1순위(`temp > 0` GPU Top-K/Top-P + 거절 샘플링) 및 4순위(1-슬롯 Prefix Caching) 착수.
