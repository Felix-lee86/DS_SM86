# HANDOFF (2026-12-24 · 커뮤니티 리포트 3건 · 브랜치 `fix/glimmer-community-reports`, `main` 미병합)

## 현재 상태
- 기준 `origin/main` `5250de7`(v2.1.4). 코드 수정 완료·로컬 `cargo test --workspace --offline` 374 통과(경고 0), 서버 release 빌드 경고 0. 버전 범프·태그 없음(`CHANGELOG [Unreleased]`).
- **A (T>0에서 "확인하겠습니다"만 말하고 멈춤)**: 원인 = `to=commentary`/`to=self` 직후 모델이 `<|eot|>`를 뽑음(호스트 전체 어휘 확률 `p_eot` 0.82~0.96). 수정 = 엔진 형식 가드(`<|eot|>`→`<|eom|>` 이어 쓰기, `DS_EOM_GUARD=0`으로 끔). 부가 수정 = 도구 스키마·이력 인자 키 순서 보존(`ordered_json.rs`, 공식 jinja와 바이트 일치).
- **B (`DS_FA2_SPARSE_TOPK=0` 70~90K)**: 코드 결함 아님. `DS_KV_RESIDENT=32768`이면 Far 프리필 PCIe 전량 읽기로 64K `891 tok/s`, 90K는 180s 타임아웃 504. 기동 경고(`[far-prefill]`)+README만 추가. `DS_BLOCK_KV=1`은 1/9 토큰 누락(근사 조립) — 기본값 변경 보류.
- **C**: `[fitq-svd] 경고:` + `/health` `draft_svd` + README 체크리스트 4번.

## 확정된 결정
- 새 크레이트 금지 → `serde_json preserve_order`(Cargo.lock에 `foldhash` 추가됨) 폐기, 자체 `OJson` 파서 사용.
- 가드는 `to=self`/`to=commentary` 직후에만 적용, 요청당 최대 8회. 도구 호출·`to=user`의 `<|eot|>`는 정상 종료.

## 실패한 시도 (재시도 금지)
- `preserve_order` feature(새 크레이트 필요, 서버 offline 레지스트리에 `foldhash` 없음).
- Far 희소 디코드를 `DS_FA2_SPARSE_TOPK`에서 분리(`muse_gpu_exec.rs`): 병목은 프리필이라 이득 없어 되돌림.
- 키 순서만 고쳐서는 문제 A 개선 없음(T=1 4→7/36 잡음 수준). 형식 가드가 효과(7→16/36).
- AR(M=1) 반복 매트릭스: 느려서 중단(T=0 4096토큰 루프).

## 다음 할 일
- 팀장 검수 후 `v2.1.5` 릴리스(버전·태그·README 요약). `DS_BLOCK_KV` 기본값/Far 프리필 개선은 별도 결정.
- 측정 스크립트: `scripts/agentic_sampling_bench.py`, `scripts/needle_9q.py`.
