# HANDOFF (2026-12-23 스냅샷 · 라인업 교체)

## 현재 상태
- 대시보드 라인업 `muse-glimmer`: Basalt NVFP4 → 돌쇠엔진(DS_SM86 `main` 4fb82d6 · FITQ-t4 · DFlash2-t2 · 1M) 교체·검증 완료.
- 서버 `/projects/DS_SM86/target/release/ds-server`를 main 4fb82d6으로 재빌드(38초).
- 실기동 검증: `/health` backend=cuda_sm86 ready=true, `/v1/models` id=`muse-glimmer-1.5`, `lineups.state()` active=muse-glimmer·script_ok=True·unmanaged=False, 채팅 16토큰 정상(decode ~95 t/s 단발), GPU0 22,530 MiB.
- 검증 후 `lineup.sh stop` 완료: 컨테이너·ds-server 0, :8096 내림, GPU0 1 MiB, GPU1 10,726 MiB, 전력 290 W 무변경.

## 확정된 결정
- 컨테이너 `dolsoe-muse-glimmer` = 기존 이미지 `strata-opt:sm86`(glibc 2.39) + 바이너리 마운트(새 이미지 없음).
- **`/projects/DS_SM86/target`을 같은 경로로 ro 마운트 필수**: cubin이 빌드 OUT_DIR 절대경로로 로드됨. 없으면 조용히 cpu_sim 폴백(쓰레기 출력).
- 온라인 수집 shard 호스트 경로 `/mnt/data/dolsoe-online-collect` → 컨테이너 `/opt/dolsoe/online_collect_shards`(/opt/dolsoe는 호스트에 쓰기 불가).
- 수정 3파일: `lineup.sh`(755), `lineups.json`, `sync_pi_8096.py` — muse-glimmer만. 백업 `*.bak.20261223`.

## 실패한 시도
- 서버 cargo는 PATH에 없음. `CARGO_HOME=/projects/.rustup/cargo RUSTUP_HOME=/projects/.rustup/rustup PATH=/projects/.rustup/rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin:...` 필요(기본 CARGO_HOME이면 chrono 못 찾음).
- target 마운트 없이 기동 → backend=cpu_sim, 출력 깨짐(ready=true라 /health만으론 못 거름; backend 필드 확인).

## 다음 할 일
- 필요 시 `lineup.sh muse-glimmer`로 기동(ds-server GPU 사용은 팀장 지시 시에만). 속도 정식 측정은 별도.
- `lineup.sh` wait_up_dolsoe가 ready만 보므로 backend=cuda_sm86 검사 추가 검토.
- untracked `16이면` 파일은 add 금지. 남은 브랜치 정리는 팀장 판단.
