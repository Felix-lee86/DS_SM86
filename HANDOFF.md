# HANDOFF — DS_SM86 (fix/phase6-verify-graph-accept-bug)

## 현재 상태
- `fix/phase6-verify-graph-accept-bug` 브랜치에서 `DS_CUDA_GRAPH=1` 검증창 수락률 붕괴(`avg_accepted=0.164`, `23.18 tok/s`) 원인을 수정하고 로컬 커밋·푸시 완료.
- 원인: 검증창(M=17/16) CUDA Graph 캡처 시 DFlash 탭 D2D 복사는 그래프 노드로 기록되지만 호스트 `captured_rows`/`capture_mask`는 캡처 시점에만 설정됨. `commit_rows`가 1회 소비 후 0으로 초기화해, 첫 창 이후 그래프 재생에서는 `capture_tap` 호출이 없어 드래프터 링이 갱신되지 않음. M=1 디코드 그래프에도 동일 경로 존재.
- 수정: 그래프 캡처 성공 시 `tap_capture_snapshot()` 저장, 재생 성공 후 `mark_taps_captured()`로 호스트 상태 복원(검증창·M=1 그래프 둘 다). 회귀 단위 테스트 2건 추가.
- `cargo test --workspace --offline`: 전 크레이트 303/303 PASS.
- Linux RTX 3090 4중 격리(`127.0.0.1:18096`, `CUDA_VISIBLE_DEVICES=0`, `flock /tmp/gpu3090.lock`, 즉시 종료) 실측:
  - B1 `"대한민국의 수도는 어디인가요? 한 문장으로 답해주세요."` → `"대한민국의 수도는 서울입니다."` EXACT PASS.
  - B2 128토큰 벤치(`DS_SPEC_DECODE=1 DS_DEBUG_SPEC=1 DS_CUDA_GRAPH=1`): `avg_accepted=8.200`(15창), `Decode 168.84 tok/s`, fallback 0.
- 서버 `/projects/DS_SM86`는 `main`(무변경) 확인, 임시 worktree·빌드 산출물 정리, 18096/8096 리스너 없음.

## 확정된 결정
- 그래프 재생 시 호스트 상태를 추측하지 않고 캡처 시점 실제 성공 탭 스냅샷 `(rows, mask)`을 복원해 eager 경로와 동치로 맞춤.
- 서버 검증은 운영 소스/바이너리를 건드리지 않도록 `/projects/DS_SM86-vgfix` 임시 worktree + `/tmp` 전용 `CARGO_TARGET_DIR` + `--bind 127.0.0.1:18096`으로 수행.

## 실패한 시도
- 서버에서 `DS_SM86_ADDR` 환경변수로 포트 변경 시도 → 서버 CLI가 해당 env를 읽지 않아 기본 `8096` 바인딩됨(즉시 종료). 반드시 `--bind 127.0.0.1:18096` 명시할 것.
- 서버 worktree 빌드 시 PATH에 nvcc가 없으면 cubin mock 빌드로 `cpu_sim` 폴백됨 → `PATH=/usr/local/cuda/bin:...`, `NVCC=/usr/local/cuda/bin/nvcc`로 재빌드 필요.

## 다음 할 일
- `fix/phase6-verify-graph-accept-bug` → `main` 머지/PR 생성 후 CI·배포 절차 진행 (로컬 worktree는 제거 완료).
- 필요 시 운영 배포 후 `:8096`에서 동일 B1/B2 회귀 재확인.
