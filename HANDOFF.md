# DS_SM86 인계 — feat/hy41-flash · 2026-12-29 · H4-S36-TRACK3-PREDEPLOY + EVAL-LONGCTX-ADD

## 1. 현재 상태
- 기반 b504089(S35). S36 트랙 3(1·2·3번) 구현·전체 벤치·커널 회귀 완료, 로컬 커밋만(푸시·배포·프로덕션 무접촉).
- 서버 산출물 `/projects/scratch/ds_hy41_build/s36_track3/`: src.sha(139파일 LF SHA-256 일치), cubins·ptxas·sass·cubins.status, bin, build.status, ws.log, chain.status, 항목별 env/log/time, LC.csv, run1·run2(설계 판정 실패 로그).
- `hy41_hw_profile`(신규 모듈) 배너 실측: `CPU 12C/24T RAM 104.1/125.6GiB bw 12.0GB/s | GPU 3090 24GiB(23.6) 82SM | threads=12 splitk=136 budget=24.0GiB safety=576MiB ctx=131072 chunk=8192 wide=512 engram=O_DIRECT | model=Hy4.1-flash(rank128) heatmap=<dir>/hy41_heatmap.json | 11.9ms` → 기존 최고 설정과 동일.
- 멀티턴 재사용(32K+128): 재사용↔풀 로짓 0/120,832비트, 탐욕 32/32, 풀↔풀 0비트, TTFT 33.12→10.24s(3.2×), 갈라진 프롬프트 재사용 0.
- EVAL-LONGCTX-ADD 완료: `scripts/eval/longctx_sweep.py` 신규(결정적 다도메인 코퍼스·콜드 `2,8,16`K·누적 `2→128`K/마일스톤·ctx 클램프·VRAM), `axis_speedbench.py` 통합 및 `--only-longctx` 단독 CLI, `dolsoe_eval.py` CLI/표 렌더링, `http_client.py` `ds_sm86` 수집, README 갱신. `python -m unittest discover -s scripts/eval -v` 14/14 PASS. 로컬 커밋만(푸시 금지).
- 벤치(기준→S36): V M=1 16.31→15.30ms / r16 AR 36.52→37.02, fix:2 47.31→46.84 / r4 dyn 73.3~75.0→84.63(R4B: 기준선과 같은 ar·fix:2·fix:3·dyn 모드열, Engram LRU 83.7%; dyn 단독은 LRU 33%라 71.37) / 8K P0 1182.9→1180.2, pf0.2 1246.2→1305.6 / 128K 프리필 178.67→179.43s(733.6→730.5 t/s), 첫 신규 8K 924.8→916.6, 128K AR 28.78→29.06, fix:2 46.90→47.96.
- 회귀: cubin 19종 컴파일, Hy41 커널 spill/stack/LDL·STL 0, S35 대비 SASS 동일(fitq2_sm86 32/32 함수 동일, 죽은 커널 1개만 제거). 레거시 dflash2·kv_stage·rmsnorm_rope stack은 기존 그대로. workspace 581 통과/0 실패/경고 0, ds-server release 경고 0. GB 0/422,400×5, DSA sel diff=0(21), Engram 0/227,328(CPU 단위), 42층 검증창 0차이, 4bpw golden 0/483,328, QA 5/5+NIAH 2/2. GPU0 1MiB.

## 2. 확정된 결정
- 프로필: 명시 env 최우선. threads=물리코어(12 상한 제거), split-K=⌊SM×5/3⌋(3090=136; 2×SM=164는 o_proj T=24에서 168 CTA로 1웨이브 초과), 공칭 VRAM(GiB 반올림) 기준 safety=×3/128·ctx(<20G 32K, <32G 128K, 이상 256K)·chunk(≥20G 8192), Engram O_DIRECT 유지, config `dfly_logit_correction_rank==128`일 때만 히트맵 자동 매칭.
- ctx 단일 출처 `HY41_MAX_CTX=262144`(엔진 1M 클램프 제거). 서버 가드=min(명시, cap), 타임아웃=180+⌈cap/400⌉s(128K 508s), /v1/models `max_model_len`, 헬스 ctx 공통.
- 재사용: SWA 링은 512 재프리필로 복원 불가(창이 그 앞 512토큰) → 링 33.75MiB VRAM 스냅샷(RAM 0B, 슬롯 −11). 체크포인트 = 프리필 청크 경계 ⌊(N-1)/8192⌋·8192(청크 구성 동일 → 비트 동일). `HY41_PREFIX_REUSE=0`으로 끔. 요청 종료는 end_request(상태 유지), 오류·비전 요청은 무효화.
- 안전: SKIP_CPU_MISS는 cfg(test) 전용, Hy41 cpu_sim 폴백은 `DS_HY41_ALLOW_CPU_SIM=1`에서만, cuBLAS 1핸들 공유·헬스 cublas 실제값. 제거: sdsa_gdp.cu, fitq2_q4_moe_inverse_kernel, env PLAIN8_MMA·PROTECT_LRU·PROMO_BUS·PF_LEGACY_MOE.
- ds-server Hy4.1-flash 기본값(미지정 env만): CACHE_BIAS=0.02, PREFILL_CACHE_BIAS=0, CPU_FAST_FMT=off.

## 3. 실패한 시도
- 512 정렬 재사용(p-512 근사): TTFT 4.52s(16K+128)지만 cos 0.9971·탐욕 20/32. 512토큰 청크에서 CPU 전문가 +1,479(8K 청크 +34)로 MoE 분류·합산 순서가 바뀌어 라우터 Top-16이 뒤집힘(run1).
- 청크 경계 재사용 1차: 로짓 0비트였으나 탐욕 11/32 — 디코드 미스의 bus/CPU 분배 순서가 누적 빈도에 의존(CPU·GPU 산술 비트 비동일). 동결 테스트는 bus 0으로 해결(run2).
- 배너 VRAM을 cuMemGetInfo/cuDeviceTotalMem(23.6GiB)로 쓰면 safety 565·budget 23.6 → 공칭 GiB 반올림으로 정정.

## 4. 다음 할 일
- 팀장·대표 검수 후 배포 결정(프로덕션 /projects/DS_SM86 반영은 지시 전 금지). 서버 기동 시 [hy41-hw]·[hy41-defaults] 줄 확인.
- 후속 후보: 소형 꼬리 청크(128토큰도 전문가 스트리밍 ~2s) 비용, 디코드 bus/CPU 분배의 이력 의존 제거(AR==Spec 완전 일치), r4 dyn 기준선은 모드열(LRU 예열) 조건을 명시해 비교.
- EVAL-LONGCTX-ADD: 서버 GPU 벤치 실행은 미수행(로컬 전용 지시). 배포 후 `dolsoe_eval.py --axes speedbench --longctx-mode milestones` 또는 `axis_speedbench.py --only-longctx`로 실측 예정.
