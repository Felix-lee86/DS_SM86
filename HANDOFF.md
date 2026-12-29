# DS_SM86 인계 — Qwen4 FITQ2 Phase 2A · 2026-12-29
## 1. 현재 상태
- 로컬 feat/qwen4-fitq2-opt(P1 109e936 위 커밋). 로컬 커밋만, push·배포 금지. 프로덕션·GPU1·Hy4.1/Muse 커널·wgp.py·16이면 무변경.
- 결과 /projects/scratch/ds_hy41_build/q4_p2a/(이하 P). P/metrics.json, P/sass_diff.log, P/cubins.sha256, P/check_p2a.py, P/dense_break.py.
- Dense: fitq2_q4d_{stream,stream2,split}_c{0..15} 추가, Qwen4 전용 b64·small 제거. M≤8 Dense가 1런치 그룹(qkv+z, q+k+v+idx, gate+up, PLE k+v).
- 수치: 행·토큰별 누산 순서를 P1(b64 4슬라이스, small·mma_s8 순차)과 같게 둬 26시나리오×M1/8 랜덤 대조 전부 비트 동일, E2E α=0 출력 M0 내용 일치.
- 3.75 AR GPU 6857.6→6254.4 µs(8.386→7.855 ms/tok), Verify GPU 10495.7→9816.7 µs(3.614→3.327 ms/tok), 노드 1076→945.
- Dense 커널 합/패스 AR 4385→2517 µs, Verify 4651→2610 µs(lm_head 포함). 16K 워밍 프리필 6619→6772 tok/s.
- KO-Gate: ko_gate_rank1.bin(SHA 6d6d0963) 두 모델 폴더에 복사(원본 무훼손). 파일 배치로 FITQ2 기본 α=1.0이 됨.
  FITQ2 타깃·드래프터 헤드가 fitq2_mma_s8_b128_kg_c{코드}_kernel(y=fma(vh,U,로짓)) 사용. 커널 비트 검증 0 불일치, lm_head 443.8→440.3 µs + vh 1.7 µs.
- AR==Spec 3/3: 3.75 α=0, 3.75 α=1.0, 1.75(12GB·chunk512) α=0. 회귀 기준(s36) α=0 일치.
- 1.75(12GB chunk512): pf16k 3664 tok/s, AR 7.311 ms/tok(GPU 5556.7 µs), Spec 3.342 ms/tok(Verify 8661.6 µs).
- 게이트: 수정 cubin 2개 0 stack/0 spill/LDL·STL 0, 19 cubin 기존 함수 SASS P1과 동일. 릴리스·테스트 경고 0, 테스트 588 통과/27 무시.
## 2. 확정된 결정
- q4d: kb마다 CTA 연속 타일을 워프가 나눠 cp.async 3단(블록당 배리어 1). rot=128 포함 묶음은 8워프 CTA, 대형 rot0은 2워프 CTA(SM 균형).
- 순차형 장-K(out/o_proj, gate+up)는 split: CTA=16행, 8워프 K분할 정수 내적 SMEM → 워프0이 P1 순서로 부동소수 누산.
- fq5p5(C=13)만 Qwen4 전용 3워드 디코드(q4d_tile_row). Hy4.1 공용 tile_row_m16·q4_mma_body(KG 기본 false) SASS 불변.
- KG 커널은 코드별 심볼(16코드 런타임 분기 1함수는 64레지스터에서 8 B 스택). α=0이면 기존 커널 그대로.
## 3. 실패한 시도(재시도 금지)
- Hy4.1 m16_fused 그대로: qkv+z 590~663 GB/s(ncu: 배리어·I-캐시 미스·점유 37%). 워프 전용 cp.async 4~8단: in-flight 과다로 DRAM 효율 저하.
- split 4단 동시 발행(내적 별칭): out_proj 13.2→18.1 µs 역행. NST 6: 역행. 원복.
- H10 소형 청크 그룹 MoE 패킹 선행판(256스레드, 174 레지스터): moe_grouped 2148→2135 ms(−0.6%) 무효 → 코드 원복.
  원인 재분석: 블록당 ~2 µs, SM당 8~16워프에서 디코드·배리어 지연 사슬. 전역 지연 노출 가설은 기각.
- KO-Gate α=1.0·2.0에서도 회귀 3문항·한자 프로브(원문 한자 요청) 출력이 α=0과 동일(KG 커널 실행은 nsys로 확인).
## 4. 다음 할 일
- 팀장 914b7928-23e5-46ed-b0d1-25cdbd0bfa31 보고 후 현 세션에서 Phase 2B 지시 대기. 아카이브 금지.
- H10 재설계: 저레지스터(≤64~96) 소형 토큰 타일로 SM당 워프 3~4배 → 전용 하네스(그룹 MoE)로 먼저 실측.
- KO-Gate 효과 검증용 '의도치 않은 한자 혼입' 평가셋 필요(명시적 한자 요청은 억제 대상 아님).
- 측정 스크립트 P/p2a.py(추가 진단 kg2_ar 1회 사용), 하네스 scripts/cuda_tests/bench_qwen4_p2a.cpp(kg 모드 포함).
