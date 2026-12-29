# MoE 모델 개발 일지 (`DEVLOG_MOE.md`) — 교훈 및 사례 정리

> **누적 기록 규칙:** MoE 아키텍처(상주형 `Qwen4-35B-A3B`, 초거대 하이브리드 `Hy4.1-flash 235B`, 차기 `Gemma 4 26B-A4B` / `Mistral 대형 MoE` 등) 개발·최적화·트러블슈팅에서 얻은 **확정 교훈, 성공 사례, 실패/재시도 금지 사례**를 본 파일에 누적 기록한다(덮어쓰기 금지).
> - SM86 공통 CUDA 커널 원리는 [`DEVLOG_KERNEL.md`](DEVLOG_KERNEL.md), Dense 전용 사례는 [`DEVLOG_DENSE.md`](DEVLOG_DENSE.md) 참조.

---

## 1. 핵심 설계 원칙 (MoE 전용)

### A. 상주형 MoE (`Qwen4-35B-A3B` 계열 — VRAM 풀 상주 + 호스트 PLE)
1. **PLE(38 GiB) 등 초대형 호스트 임베딩 테이블의 3단 방어**
   - **① `MADV_RANDOM` 필수 (`H1`):** 기본 128 KB 순차 readahead는 4 KB 랜덤 조회마다 32× 읽기 증폭을 일으켜 프리필 반토막·라운드 3배 악화.
   - **② 백그라운드 RAM 100% 상주 워밍 (`109e936`):** 단일 모델 서빙 환경에서는 워밍용 별도 fd에 `POSIX_FADV_RANDOM` + 16 KiB 순차 읽기 후 원본 `MADV_RANDOM` mmap에 `MADV_POPULATE_READ` 호출 → 커널 고차 단편화 회수(`compact_stall`/`pgsteal`) **`0`**, `41.54 GiB` **`100.0%` 상주**, 추론 중 `read_bytes = 0 B`. *(주의: 1 MB 대형 연속 읽기는 `MemAvailable 104 GiB`에서도 `compact_stall +3,678 · pgsteal 35 GiB` 유발!)*
   - **③ 워밍 전·저RAM 폴백 하드닝 (`109e936`):** `upload_inputs_m` 136행을 단일 스레드 `for` 루프(`QD=1` 직렬 폴트 85회 → `8.19 ms` GPU 유휴)에서 **고정 스레드풀 병렬 조회(`QD 12`) + `HostTable` 원시 슬라이스 포인터 캐시(행당 `HashMap` 3회 제거)**로 전환 → 호스트 준비 AR `49×` · Spec `112×` 단축.
2. **상주형 MoE 디코드의 진짜 병목은 '커널 간 갭'이 아니라 '저그리드 커널 내부 대역폭'**
   - M0 `nsys` 실측: 그래프 내 커널 간 유휴는 패스당 `34~38 µs`뿐. `lm_head`는 98% BW인데 Dense `28~29%`, 사이드 `small32/shared_down` `4~6%`, HC `24~42%`, MoE `35~39%`에 묶여 있었다.
   - **해결 (`3c7ce0f`, `55247fa`):** 협력형 `cp.async` 3단 + SM 균형 CTA + 동일 입력 그룹 1런치(`qkv+z`, `q+k+v+idx`, `gate+up`, `PLE k+v`)로 Dense `-43%`, MoE/HC 개선 → `3.75bpw` AR GPU `6.97→6.00 ms`, Verify GPU `10.50→9.01 ms`, `1.75bpw` Verify `8.66→7.60 ms`.
3. **12GB 저VRAM 티어는 오프로드 대신 저비트 풀 상주 + FP16 KV 스케일**
   - 12GB Zero-Copy PCIe 오프로드(`feat/qwen4-12g-offload`)는 `22~48 tok/s`로 실패. 반면 `1.75bpw` 풀 상주 + `ks/vs` FP16(`-160 MiB`) + `chunk_m=512`는 `11.39 GiB`에서 `256K` 자동 + AR `186.3 tok/s` / SpeedBench 최대 `484.0 tok/s` 달성.
4. **`KO-Gate` (`ko_gate_rank1.bin`)는 `lm_head` 에필로그 `fma` 융합 + 베이스 모델 정합 확인**
   - 타깃·드래프터 헤드 에필로그에 융합하면 오버헤드 `~0 µs` (`440.3 vs 443.8 µs`), `AR==Spec 3/3` 유지. 단 파인튜닝(Unbound)용 `ko_gate_rank1.bin`을 공식 베이스 모델에 그대로 쓰면 잔여 한자(0.26%)가 남을 수 있으므로 모델별 전용 추출 권장.

### B. 초거대 하이브리드 MoE (`Hy4.1-flash 235B` 계열 — 24GB GPU + RAM + NVMe 3-Way)
1. **3단계 분리 개발 표준 (S25 — 초대형 MoE 필수 절차)**
   - **1단계:** CPU/RAM·포맷·캐시 단독 검증 → **2단계:** GPU VRAM-Only 단독 검증 → **3단계:** 접합부(중첩·PCIe 버스·승격) 통합. 처음부터 합쳐 디버깅하면 병목·정확성 원인이 섞여 시간 낭비 폭발.
2. **하드웨어 자동 프로파일(`hy41_hw_profile`) + 단일 진실원천 `max_ctx` 처음부터 설계**
   - 8K 레거시 상한, 하드코딩 스레드(12)·split-K(136)·타임아웃(180s) 금지. 기동 시 GPU VRAM/SM·CPU 물리코어·RAM을 탐지해 자동 산출하고 `/health`, `/v1/models`, 서버 가드, 타임아웃에 단일 값 전파.
3. **Hot-LRU + PCIe Bus + AVX2 CPU 3-Way 핵심 5대 레버**
   - ① 비중복 다도메인 히트맵(`hy41_heatmap.json`) 선적재 + 프리필 PCW(`K=32`) + 순환 LRU 보호 + bus 공짜 D2D 추가 승격 (S24).
   - ② 프리필 **8K 선행 H2D**(어텐션 유휴창에 히트맵 순 비상주 전문가 선전송, `+20%`) + `hits` 선발행 + bus 표 `copy_st` 이동으로 Copy Engine 선두 차단 제거 (S26).
   - ③ **DSA 인덱서 다중 CTA** (`grid=(V/16,M)` + 4:1 트리 Top-512, 비트 동일) + 프리필 8K 제한 해제 + RoPE 풀 행 압축 (`32.25→8.06 MiB`) → 128K AR 평탄화 (`8.36→29.06 tok/s`, S33).
   - ④ **NVMe 오프로드(Engram 30.7 GiB)**는 `O_DIRECT` + 전역 4 KiB 페이지 병합 + **Linux Native AIO (`QD≤128`)** GPU 비동기 중첩 → 128K 신규 프리필 **`3.17×`** (`678.6→179.4 s`, S34).
   - ⑤ **직교 회전 가중치 원본 압축 직독 (`kv_b fq5`, `H·Hᵀ=I`)** → `-689 MiB`, 초기화 `38×` 단축, 상주 전문가 `+292` 슬롯 확보 (S35).
4. **멀티턴 프리픽스 KV 재사용은 SWA 링 VRAM 스냅샷 + 프리필 청크 경계 체크포인트 (S36)**
   - `p-512` 재프리필 근사는 SWA 창 앞 512토큰이 이미 덮여 복원 불가 + 512청크에서 CPU 전문가 분류가 바뀌어 `cos 0.9971` 분기.
   - `33.75 MiB` SWA 링 VRAM 스냅샷 + `⌊(N-1)/8192⌋·8192` 청크 경계 체크포인트로 `32K+128` TTFT **`3.2×`** (`33.12→10.24s`), 로짓 **`0/120,832` 비트 동일** 달성.

---

## 2. 성공 사례 누적 로그

| 일자 / 버전 | 모델 · 커밋 | 적용 기법 | 실측 성과 |
|---|---|---|---|
| `2026-12-28~29` `v3.1.0` | `Hy4.1-flash 3.05bpw` (`S24~S36`, `838fa72`) | 3-Way 하이브리드 + 8K 선행 H2D + DSA 다중 CTA + Engram AIO + `kv_b fq5` 직독 + `hw_profile` + 8K 청크 프리픽스 재사용 + `Key*` 8B 정렬 | 24GB+DDR3+NVMe에서 235B MoE `128K` 실서빙, SpeedBench `12/12`, Hard 120K `869.7 PF / 34.2 Dec`, NIAH 32K/64K `3/3`, 8K 웜 `1,180~1,306 tok/s`, `r=4 dyn 84.6 tok/s` |
| `2026-12-29` `v3.1.0` | `Qwen4 3.75/1.75bpw` Phase 1 (`109e936`) | PLE+임베딩 `41.54 GiB` 100% RAM 워밍(`FADV_RANDOM`+16KiB+`PopulateRead`, `compact_stall=0`) + `upload_inputs_m` 스레드풀·포인터 캐시 + `INT8 384K` 자동 + H2/H5 | 호스트 준비 AR `49×` · Spec `112×` 단축, 콜드 16K `3,983→6,619 tok/s (+66%)`, `3.75bpw` 자동 `384K` (여유 `1,542 MiB`), AR GPU `6.97→6.86 ms` |
| `2026-12-29` `v3.1.0` | `Qwen4 3.75/1.75bpw` Phase 2A/2B (`3c7ce0f`, `55247fa`) | 협력형 `cp.async` Dense(`q4d`)+그룹 1런치(`-131노드`) + MoE(`q4d_moe8/moe2`) + HC(`up_mix4`) + `KO-Gate` 융합 | `3.75` SpeedBench **`+13.7~+56.1%`**(`191~424`), AR **`+35.8%`**(`165.8`), 16K **`+53.6%`**(`6,952`); `1.75` SpeedBench **`+25.2~+85.0%`**(`228~484`), AR **`+41.2%`**(`186.3`), `AR==Spec 3/3` |

---

## 3. 실패 및 재시도 금지 사례 (MoE)

| # | 시도 | 실패 원인 & 실측 | 교훈 |
|---|---|---|---|
| **M-F1** | `Hy4.1` S28 프리필 Dense `cuBLAS` 전환 | 실효 `145 TOPS` + 에필로그 왕복 `0.131s` + 선행 버퍼 축소(`320→295 MiB`) → 8K `-3.9%` 역행 | 프리필 VRAM 여유가 빡빡한 하이브리드 MoE에서는 스크래치 `+48 MiB`가 선행 H2D를 깎아 역효과 |
| **M-F2** | `Hy4.1` S30 디코드 메인 스트림 직렬 투기 H2D (`W_gate·h_{L-1}`) | 메인 스트림 예측 `+0.95~1.33 ms` 직렬 부가 > 정탐 절감 → `fix:2 -6.3%` 역행 | 투기 예측은 반드시 사이드 스트림 비동기화 + 2개 이상 H2D 창이 확보될 때만 성립 |
| **M-F3** | `Hy4.1` 512 정렬 멀티턴 프리픽스 재개 | SWA 링 덮임 + 512청크 MoE CPU/GPU 분류 이동 → `cos 0.9971`, 탐욕 `20/32` 불일치 | 멀티턴 체크포인트는 반드시 **프리필 청크 경계(8K)** + **SWA 링 VRAM 스냅샷** |
| **M-F4** | `Qwen4` 12GB Zero-Copy PCIe MoE 오프로드 | 캐시·CPU 연산 없이 12층 PCIe 직독 → `22~48 tok/s` | 12GB는 저비트 풀 상주(`1.75bpw`)가 정답 |
| **M-F5** | `Qwen4` 1 MB 대형 연속 읽기 PLE 워밍 | `MemAvailable 104 GiB`에서도 고차 folio 단편화 압력(`compact_stall +3,678`, `pgsteal 35.16 GiB`)으로 상주율 `68~74%` 급락 | 워밍용 fd에 `POSIX_FADV_RANDOM` + **16 KiB** 순차 읽기 후 원본 mmap `MADV_POPULATE_READ`로 `compact_stall=0` 100% 상주 |
| **M-F6** | `Qwen4` `M=1` 인플레이스 GDN (`ar_inplace`, 구버전) vs `H5` `ar_rec_commit` | 구 `ar_inplace`는 검증 경로와 산술이 달라 `AR≠Spec` 깨짐. 반면 `H5` (`109e936`)는 `verify_rec` 동일 템플릿 본문으로 `S`만 되써서 `AR==Spec 3/3` 유지 + `-140 µs/토큰` 성공 | AR 제자리 커밋은 반드시 검증 커널과 **100% 동일 템플릿 산술**로 구현 |
| **M-F7** | `Qwen4` H8(`wait_side` 이동) · H11(`unpack_s8` 제거) 가설 | M0 `nsys` 실측: 커밋(`154µs`)은 이미 `ctx` 전에 완료(`H8` 기각), `unpack_s8`은 프리필의 `0.6~2.3%`(`H11` 기각) | 코드 추정만으로 구현 착수 금지 — 반드시 `nsys` 1회 실측으로 가설 확정 후 착수 |
| **M-F8** | `LongCTX` 고정 "첫 문단 첫 문장 복사형 32토큰 요약" | 7회 연속 동일 Copy-like 출력으로 DFly 수락률·LRU 과워밍 → `69~76 tok/s`로 실사용(`20~35 tok/s`) 대비 2배 과대평가 | 장문 벤치는 매 구간 끝부분 기반 **자유 서술 96토큰**(`1a2d4fc`)으로 정직하게 측정 |
