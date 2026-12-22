# DS_SM86 디코드 작업 인계

## 현재 상태
- `perf/fitq-t4-gemm-fuse`에서 `main` 33763a3 기준 구현 55f5ecd 완료, main 미병합. 측정·게이트 상세는 `docs/FITQ_T4_GEMM_FUSE.md`.
- `:8096`은 a1d3bea 운영 바이너리 원복, GPU 0 단독, t4 본체 + t2 DFlash2, DS_SPEC_DECODE=1, DS_ONLINE_COLLECT=1, DS_ONLINE_COLLECT_DIR=/projects/DS_SM86/online_collect_shards.
- GPU 1 조회·변경 없음. 프리필 전용 경로·능동 드래프터·LM 헤드 정밀도 변경 없음.
- 그래프 검증 684→529, AR 683→528, 드래프트 165→120. 검증/AR t4 GEMM 16.878/16.328 ms, 드래프트 t2 GEMM 0.996 ms.
- 86함수 spill 0 B, CUDA·서버 memcheck 0, 비트·LUT racecheck 0, FORMAT 각각 19/19, Rust 273건 통과·경고 0.
- 클린 T=0 평균 t2 27.047 ms(드래프트 4.280, 검증 22.767), t4 27.909 ms, AR 21.192 ms. 총 시간 목표 미달.
- t2·t4 모두 AR과 7/7 바이트 일치, U+FFFD 0, ΔE[τ] 0. 2회 평균 최대 편차 1.165 ms, 첫 측정 t2 T=0.7 1.924 ms.
- 운영 /health 200 ready=true, 실행 SHA-256 7b073ddf…dfc3 원복 전과 동일.

## 확정된 결정
- `kernels/sm86/fitq_sm86.cu`에서 K128 INT8 MMA 레지스터 직결, A 2단 cp.async, BN128 유지. QGKV 2분할·O와 Down 3분할·Gate+Up 무분할 묶음.
- `crates/ds-cuda/src/muse_gpu_exec.rs`, `crates/ds-models/src/engine.rs`에서 그래프 층 경계를 연결하고 DFlash 탭에 FP32 잔차를 보존.
- 드래프터 부호와 행 통계는 투영별 유지. DS_ADAPTIVE_SPEC=0 유지. 수집기 ON−OFF 역순 교차 평균 T=0 −0.010 ms, T=0.7 −0.104 ms, dropped_total=0.

## 실패한 시도
- 4 KiB LUT는 M=16 QGKV 45.22→60.29 µs, Gate+Up 172.22→201.47 µs. 시험 매크로 FITQ_T4_LUT=1로만 사용.
- 전체 유휴 시간을 그래프 내부 공백으로 해석하지 말 것. 노드 추적의 cuGraphLaunch가 검증 0.739 ms, 내부는 0.020 ms.
- 기존 STAGES 3, 트리 2단계, 드래프터 4워프, 부호가 다른 입력의 양자화 결과 공유는 재시도하지 말 것.

## 다음 할 일
- 미달 항목은 `docs/FITQ_T4_GEMM_FUSE.md` 표 2·3·5 참조. O 및 QGKV의 상주 CTA와 분할 리덕션, Down의 분할 비용을 우선 검토.
- 서버 `/tmp/ds86-gf/`의 tab.py·mean.py·abtab.py로 재집계 가능. 서버 운영 트리는 a1d3bea 유지. 병합·배포는 별도 지시 대기.
