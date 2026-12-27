# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27 19:50)

## 1. 현재 상태
- `main` `v3.0.1` 배포 유지. `feat/hy41-flash` HEAD `58f716d` 위에 **[H4-실탄①] 미커밋 변경 7파일** (팀장 검수 후 커밋 대기).
- **과제1 VRAM-Only(`HY41_SKIP_CPU_MISS=1`, 4bpw, HOT_PRELOAD) 1토큰: 38.84 ms → 19.82 ms (25.8 → 50.5 tok/s, -49%)**, 토큰열 동일·M=1×4 vs M=4 비트 동일.
  - nsys 근본 원인: 코어 선형(plain8 [N,K])이 `N/128`=12~24 CTA·split-K 없음(`target_ctas=0`)으로 `fitq2_mma_s8_b128` 21.75 ms/step.
  - 조치: ① Muse 동일 split-K 체인 이식 ② plain8 병합 로드 GEMV 신규 ③ MLA 디코드 원소별 런타임 모드 분기 제거(위치당 +1.1 us 직렬 로드) + BF16 kv_b 16B 로드 + 값 합산 워프 병렬 ④ iHC 1024스레드 ⑤ 캐시 스트림 층말 동기화 → 이벤트 대기 ⑥ 라우터 D2H 핀 버퍼.
  - 잔여(nsys, 19.9 ms): 커널 17.1(plain8 5.3·MLA 2.1·fq6 2.0·소형 커널 ~3.5), Engram L1 NVMe 대기 ~1.5–2.3, 호스트 갭 ~1.
- **과제2 Cache-Aware Bias:** 라우터 선택 점수에만 δ(가중치 무왜곡, δ=0/nullptr 비트 동일), 상주 마스크 41×512 핀+장치(dirty 층만 512 B H2D). `HY41_CACHE_BIAS`(0..=0.1).
  - 실AR 4프롬프트: δ=0 130.1 ms/60.4% → δ=0.015 109.2/69.0% → δ=0.02 103.6/71.3%, 출력 정상.
- **과제3 DSA KV INT8(`kv_mode=0`) 기본:** `HY41_KV_DTYPE=int8|fp32`. 4프롬프트 INT8=FP32 출력 문자 동일. 256K: KV 6.783→1.826 GiB, 슬롯 1650→2986. DFly 스테이지도 타깃 형식 일치. `HY41_MAX_CTX` 65536→262144, ds-server 262144 기동·응답 확인.
- 게이트: nvcc 2파일 경고 0·15함수 spill 0·LDL/STL 0, ds-server 경고 0, 워크스페이스 553 PASS·0 FAIL·15 ignored, GPU 테스트 golden/Engram/캐시 3종/비전/DFly PASS, GPU0 1 MiB.

## 2. 확정된 결정
- plain8 GEMV S=(N,K)만으로 결정(`8192/N`, 청크 ≥2블록) → AR==Spec 비트 동일. `HY41_SPLITK_CTAS=0`이면 구 경로.
- KV INT8은 DSA 절대 위치 캐시만, SWA 링·스테이지는 FP32(디코드 커널 mode 공용 제약).
- `HY41_SKIP_CPU_MISS=1`은 진단 전용(미스 버림).

## 3. 실패한 시도 (재시도 금지)
- Engram pread 16스레드(QD16): L1 대기 1.6 → 층당 2.6 ms로 악화 → 4스레드 원복.
- ncu는 서버 권한 없음(`ERR_NVGPUCTRPERM`) → nsys 위치별 실측으로 판별.

## 4. 다음 할 일
1. 팀장 검수·커밋(`crates/ds-cuda/src/{hy41_exec,hy41_expert_cache,hy41_dfly,fitq2_exec}.rs`, `kernels/sm86/hy41_{mla,moe}_sm86.cu`, `crates/ds-models/src/models/hy41/gpu_runtime.rs`, HANDOFF).
2. ≤14 ms 잔여: 소형 커널 융합(rmsnorm→iHC pre/post, finish→plain8 S=1), MLA 1.0 ms 초과분, fq6 fused 66% BW.
3. 실AR 병목 = CPU 미스(~0.34 ms/전문가, DDR ~6 GB/s): 3-Way/2.4bpw에서 해결.
