# HANDOFF (2026-12-24 · v2.1.5 패치 릴리스)

## 현재 상태
- `v2.1.5` 패치 완료·릴리스 준비: `origin/fix/glimmer-community-reports`(`63432c0`) 기반 `release/v2.1.5` → `main` fast-forward.
- `crates/ds-cuda/src/gpu_profile.rs`: `resolve_with_free(vram_mib, free_vram_mib, sm_count, get)` 추가. `apply_from_env()`가 CUDA 디바이스 0 `cuMemGetInfo_v2`로 가용 VRAM 실측.
  - 24G+에서 `DS_VRAM_BUDGET_MIB`·`DS_KV_RESIDENT` 모두 미지정 시 가용 VRAM `>= 23,000 MiB` → `DS_KV_RESIDENT=524288`(512K), 미만(Windows WDDM/모니터) → `262144`(256K) 자동 주입.
  - `DS_MAX_CONTEXT` 지정 시 상한 클램프(`near.min(max_ctx.max(1))`), 사용자 환경변수 항상 최우선. 12G/16G 기존 동작 유지.
  - 단위 테스트 4종 추가(24G 24,000→512K, 21,500→256K, MAX_CONTEXT=131072 클램프, 사용자 65536 유지). 로컬 `cargo test --workspace --offline --quiet`: **377 passed, 1 ignored, 코드 경고 0**.
- README: 「운영 OS · 상태 × GPU VRAM (`24GB`/`16GB`/`12GB`) 최적 기동 가이드」 표 + 자동 감지 요약 + 정확도 우선 옵션(`DS_FA2_SPARSE_TOPK=0`, `DS_BLOCK_KV=0`, `DS_EOM_GUARD`).
- CHANGELOG: `[2.1.5] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)`로 정리(24G+ 자동 512K/256K + 커뮤니티 리포트 A/B/C + 실측). 버전 `2.1.5`(Cargo.toml/Cargo.lock 4크레이트).
- RTX 3090 실측(GPU0, `:18096`, `flock /tmp/gpu3090.lock`, `DS_KV_RESIDENT` 미지정, `DS_FA2_SPARSE_TOPK=0`+`DS_MAX_PROMPT_TOKENS=131072`):
  - 기동: `[gpu-profile] vram=24124 MiB, sm=82, tier=24G, budget=none, host_embed=false, ddtree=true, m_cap=4096, near=524288, low_sm=false`
  - `/health`: `version=2.1.5, ready=true, cublas=true, draft_svd=true, vram_used_bytes=23631888384`
  - 90K 3문항(20/50/80%): Before `v2.1.4`(`near=32768`) 180s `504` 타임아웃(워커56 확정 0/3, 본 세션 첫 문항 `180.1s 504` 재현) → After `v2.1.5`(`near=524288`, `DS_BLOCK_KV=0`) **3/3 정답**, wall `37.4s/38.0s/39.4s`.
- 서버 테스트 후 원복: ds-server 0개, GPU0 `1 MiB`(limit `290 W`), GPU1 `10,496 MiB`(limit `170 W`) 무접촉.

## 확정된 결정
- 24G+ 자동 Near는 `DS_VRAM_BUDGET_MIB`·`DS_KV_RESIDENT` 모두 미지정일 때만 주입(사용자 예산 수동 지정 시 기존 저-VRAM 경로 유지).
- `resolve()`는 `resolve_with_free(vram, Some(vram), ...)`로 위임해 기존 테스트/호출 호환.
- `DS_BLOCK_KV=1`(기본)은 반복 문서 중간 변경 시 근사 조립 오차(90K 1/3) → 엄격 무손실 반복 질의는 `DS_BLOCK_KV=0` 권장(README 명시, 기본값 변경 보류).
- 외부 크레이트 추가 없음, CUDA `.cu` 무수정, `--offline` 유지. 원본 `16이면`·보존 브랜치 무접촉.

## 실패한 시도 (재시도 금지)
- Before 측정 시 이전 타임아웃 요청의 Prefix/Block 캐시가 남아 22.9s PASS로 오염 → `DS_PREFIX_CACHE=0 DS_BLOCK_KV=0` 재시작으로 격리(팀장 지시로 추가 2문항 대기는 중단).
- `pkill -f before90k.py`가 원격 셸 명령줄 자체를 매치해 SSH가 종료됨 → 이후 명시적 PID로만 종료.

## 다음 할 일
- `main` fast-forward 병합·푸시, annotated 태그 `v2.1.5`, GitHub Release, 서버 `/projects/DS_SM86` pull+release 빌드(경고 0), 서버/로컬 임시 worktree·브랜치·파일 정리.
