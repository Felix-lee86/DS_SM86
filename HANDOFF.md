# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2B-5B: 최종 가속 라운드)

## 1. 현재 상태
- **완료**: 호스트 입력 생산 스레드 파이프라인(`qwen4_chunk_prefill.rs` `fill_inputs`/`SendBuf`/`prefill` 루프, 핀드 링 3슬롯, VRAM +0 B).
- 최종 실측(M=2048, DFlash2, 3090 290W): 32K 6,220 / 128K 5,688 / 256K 4,989 tok/s (2B-5A: 6,178/5,658/4,973). **목표 7,500+ 미달**.
- 게이트 전부 통과: NIAH 32K/128K/256K 3/3, 32K AR==Spec 48토큰, 로짓 cos 2B-5A와 동일(1K .98887/2.1K .99107/4K .99035), wychk cos 1.0, verify_check PASS, `qwen4*` 225함수 SASS 0 B, 로컬 cargo test·서버 ds-server 빌드 PASS. 상세 `reports/2026-12-25-qwen4-chunk-prefill-2b5b.md` §4.
- 커널(`kernels/sm86/*.cu`)은 2B-5A와 **바이트 동일**(어텐션 변경 되돌림).

## 2. 확정된 결정
- `PF_PROFILE`의 `host_upload 10.4 µs/tok`은 단계 동기화 산물이다. 비프로파일 8스레드 기본에서는 이미 숨겨져 있어(≤1.5%) 파이프라인은 속도 불변, **호스트 스레드 1개일 때 +7.8%**(5,668→6,108). 서버 CPU 경합 대비 안전장치로 유지.
- copy 스트림 + 디바이스 입력 이중 버퍼는 보류(H2D 직렬 0.85%, `CBufs.inbuf/meta` 주소가 전 커널에 구워져 변경 범위 큼).

## 3. 실패한 시도 (재시도 금지)
- **`pf_attn_tc2` Q 프래그먼트 SMEM 이전**: 128레지스터·스필 0·SM당 4 CTA까지 만들었지만 32K 6,238→6,094, 256K 4,965→4,738로 **역효과**. 어텐션은 점유율이 아니라 K/V gather의 L2 대역(≈1.6 TB/s)·청크 배리어에 묶여 있다. MINB=3/2(146레지스터)도 −1.5%.
- 단순 `launch_bounds(128,4)`(Q 레지스터 상주)는 128레지스터+96 B 스필(재확인).
- 이전 라운드: MoE f16 출력, 디코드 ALU 튜닝, 가중치 cp.async 단독, 서버 `ncu`(불가).

## 4. 다음 할 일
1. **Phase 2C `ds-server` 통합**으로 진행(이 라운드 마감).
2. 성능 여지(각 ≤3~5 µs/tok): ① `pf_hc_norm_rht_i8` 512스레드·2블록/SM 재설계(현재 1024스레드 → SM당 1블록, 하한 8.5 vs 실측 15.6 µs/tok; `pf_hc_mix_out_i8`의 xn 재계산과 비트 동일 유지 필요), ② GDN K2 서브청크 직렬 사슬(`pf_gdn_chunk`) 소프트웨어 파이프라인, ③ conv/norm/gate 융합(이론 ≤2~3 µs/tok).
- 벤치: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_prefill_bench MODEL DRAFTER|- {acc|speed|gen|wychk} --chunk 2048 [--ids-file F] [--spec]`. NIAH: `scripts/qwen4/niah.py make/check`. 서버 A/B 빌드는 변형별 `DS_CUBIN_DIR` 분리.
