# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27 실탄②-B)

## 1. 현재 상태
- `feat/hy41-flash` HEAD `e111e79` 위에 **[실탄②-B] 미커밋 7파일**(팀장 검수 후 커밋): `csrc/hy41_avx2.c`, `src/{hy41_cpu_avx2,hy41_expert_cache,hy41_exec,hy41_fast_cache(신규),lib}.rs`, `ds-core/src/fitq2_pack.rs`.
- **CPU 고속 포맷**: code 16=Q6_0 g32(6.5b), 17=Q5_0 g32(5.5b). FITQ2 디코드·centre를 회전 도메인 그룹 스케일에 흡수(정수 centre 격자는 무손실), 손실 그룹은 클리핑 4후보+최소제곱 재적합(AVX2). `hy41_gemm_rows`에서 분기 → 단일/행분할/M=1..16 전 경로 자동 지원.
- 정확성: 실모델 6전문가 worst cos Q6 0.99936 / Q5 0.99721. 커널 단독(C, 12코어 cold) Q6 121 µs(47.5 GB/s), Q5 100 µs(48.5); 풀 96배치 153/133 µs(메인 스핀+타사용자 부하 3.5코어).
- **예산 슬랩**(`hy41_fast_cache::FastSlab`): 익명 NORESERVE, 부팅 히트맵 선변환(12스레드, 28 GiB=Q6 5227개 22 s / Q5 6178개 31 s) + Lazy 1스레드. 전량 RAM 모드에선 변환 후 원본 스트림 `MADV_PAGEOUT`(1사본 원칙, 순증 0.45) → 슬랩 전문가는 PCIe 제외, 승격은 `PromoteFetcher`(O_DIRECT 비동기 재조회, 선폴트 버퍼 6개 순환).
- **Tier 2**(`Tier2Store` + `Fitq2DirectReader`): `HY41_RAM_BUDGET_GIB=auto|N`, 프리폴트 끔, Warm RAM(예산-3 GiB, 히트맵 prefill+Lazy) + Cold O_DIRECT 1 pread/전문가(주 4파트 연속) + 부호 소형 캐시, 핫 선적재도 O_DIRECT, 로드 후 page cache 반납.

## 2. 확정된 결정
- 실측 δ0.02 AR: off 66.76 → q6 28G 65.91 → q5 auto 63.46 → **q5 + BUS_SHARE=0.2 61.50 ms(16.26 t/s)**. q5 bs0.1 64.41, bs0.0 67.15.
- 병목은 DRAM 대역(풀 ≈ 바이트/40 GB/s): 버스 전문가 7 MB(스테이징 read+write), Q6 5.75, Q5 4.87, 승격 업로드 7 MB. auto bus_share(완료시간 균형)는 DRAM 경합을 모름 → 0.65로 수렴(비최적).
- 슬랩 전문가 승격 금지 시 Hit 71→53%(꼬리 승격이 핫셋 축출), 승격 전면 금지 Hit 37.6% → 승격은 필수.

## 3. 실패한 시도 (재시도 금지)
- 원본 유지+16 GiB 슬랩: 메모리 압박으로 majflt 1509/tok, 92 ms. 8 GiB는 65.84(효과 미미, 커버 20%).
- 재조회 버퍼 매번 mmap: minflt 7.6K/tok(+8 ms) → 순환 버퍼로 해결.
- 스칼라 gcd/fminf 양자화기: 변환 250~385 ms/exp → AVX2 55~65 ms.

## 4. 다음 할 일
1. 팀장 검수·커밋. 기본값 권장: `HY41_CPU_FAST_FMT=q5`, `HY41_BUS_SHARE=0.2`(또는 DRAM-바이트 기반 auto 규칙 신규 설계).
2. 승격 재조회를 pinned 업로드 버퍼로 직접 O_DIRECT(7→3.5 MB/승격 절감), 버스 스테이징 바이트 절감.
3. auto 슬랩 예산 = min(28, (MemAvailable-샤드-16 GiB)/순증) — 서버 실측 기준 재검증.
