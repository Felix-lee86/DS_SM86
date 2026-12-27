# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27 23:10)

## 1. 현재 상태
- `feat/hy41-flash` HEAD `a6d6194` 위에 **[H4-실탄②-A] 미커밋 5파일** (팀장 검수 후 커밋 대기). `hy41_avx2.c`는 변경 없음(행 분할 Stage1/2는 Phase 2-C부터 존재).
- **1차 병목 분해(δ=0.02, a6d6194 웜):** 미스 189개/tok. 풀 63.0 ms(활성 11.1스레드 → "코어 유휴" 가설 기각), 승격 memcpy 13.5 ms(메인 스레드 직렬), 해석 1.8 ms. CPU 전용 실모델 벤치: 새 프로세스 mmap(MADV_RANDOM)은 4KB마다 폴트 → 996 µs/exp, 선매핑 뒤 222 µs/exp(15.7 GB/s).
- **조치:** ① `Fitq2Pack::populate_read`(MADV_POPULATE_READ, 77.4 GiB, 웜 5~7 s, `HY41_PREFAULT=0`이면 끔) ② 승격 복사를 풀 워커 병렬 복사 태스크로(13.5→0.5 ms) + 교체 보호를 `st.synchronize` 대신 GPU 이벤트 대기로 ③ 3-Way: 미스를 PCIe Scratch(S=8 슬롯, Pinned 스테이징, 전문가별 H2D 파이프라인 → 기존 MoE 커널) ∥ CPU 행 분할로 분배, 동적 `bus_share`(cuEventQuery zero-sync, 0.40→0.54~0.57 수렴), Scratch 전문가 승격은 D2D.
- **실측(4프롬프트 64tok, HOT_PRELOAD, KV INT8, Engram ON):** 기준 δ0 130.1 / δ0.02 103.6 ms → CPU만(`HY41_PCIE_3WAY=0`) 90.4 / 76.3 → 3-Way 78.2 / **66.8 ms (14.98 tok/s)**. K=4 DFly: 8.69 t/s, 2.25 tok/rnd, Hit 49.9%, 라운드 검증 254 ms(구동작 근사 305 ms).
- 게이트: ds-cuda/ds-server 경고 0, .cu 변경 없음, CPU 풀 테스트 7/7(행분할 Miss 1/2/4/6/11 × M 1/4/8 비트 일치), 3-Way 정합 worst cos 0.9999999991, GPU 9종 PASS, GPU0 1 MiB, SHA-256 6/6.

## 2. 확정된 결정
- `cudaHostRegister` 직접 DMA 불가(이 GPU READ_ONLY 등록 미지원, 801) → memcpy(9.25 GB/s)+Pinned H2D(12.09 GB/s). 코어당 효율: PCIe 복사 0.39 core-ms/exp vs CPU 디코드 2.66.
- Scratch 1뱅크: 층마다 라우터 D2H 동기화가 직전 층 GPU 완료를 보장 → 2뱅크는 사장 메모리.
- 분배 선택은 우선순위(승격 후보→nt↓→크기↑→빈도↓), 실행·합산은 ID 순.
- `HY41_PROTECT_LRU` 기본 끔: 켜면 승격 852→283, Hit 46.8→40.9%, 라운드 269→300 ms(역효과).
- AR==Spec 비트 동일은 `HY41_PCIE_3WAY=0`에서만 보장(3-Way는 배정이 M·타이밍 의존, cos≥0.9999999991). `hybrid` 테스트는 3-Way 끔으로 실행.
- ENV: `HY41_PCIE_3WAY`(1), `HY41_BUS_SHARE`(auto|0..0.85), `HY41_PCIE_SCRATCH_SLOTS`(8), `HY41_PROTECT_LRU`(0), `HY41_PREFAULT`(1).

## 3. 실패한 시도 (재시도 금지)
- `DS_HY41_CPU_THREADS=11`(메인 스레드용 코어 비움): 풀 63.0→68.9 ms 악화.
- NT 스토어(`_mm256_stream`) 스테이징 복사: 67.4→70.9 ms 악화 → 원복.
- 3WAY=0 첫 측정 2건은 페이지캐시 워밍 중 majflt 1,290~1,476/tok로 오염 → 웜 재측정값만 유효.

## 4. 다음 할 일
1. 팀장 검수·커밋(`crates/ds-core/src/fitq2_pack.rs`, `crates/ds-cuda/src/{driver,hy41_cpu_avx2,hy41_exec,hy41_expert_cache}.rs`, HANDOFF).
2. AR(14.98 t/s)이 K=4 Spec(8.69)보다 빠름 → 서빙 기본은 AR 권장, Spec은 수락률 개선 후 재평가.
3. 잔여 66.8 ms = GPU 19.8 + 풀 39.0(결합 17.7 GB/s, DDR 트래픽 ~35 GB/s 추정) + 기타 ~8: 다음 레버는 2.4bpw(바이트 감소) 또는 Scratch 슬롯/분배 미세조정.
