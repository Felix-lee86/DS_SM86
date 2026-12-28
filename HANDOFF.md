# HANDOFF.md — DS_SM86 (`feat/hy41-flash`, HEAD `H4-S25-305-GPU2`)

## 1. 현재 상태 (2026-12-29 00:00 KST)
- **트랙 2 완료 (`[H4-S25-305-GPU2]`, 7파일 +361/-45, 로컬↔서버 LF SHA 7/7 일치, `ds-server` 경고 0, 5종 cubin `0 spill / 0 LDL·STL`, workspace `573/573` PASS, `4bpw golden 0/483,328`, `3.05bpw QA 5/5 + NIAH 2/2`, `REAL_PARITY 68/68 cos=1.0`, GPU0 `1 MiB` 클린):**
  - `fitq2_pack.rs::populate_read`: 48스레드 `MADV_RANDOM` 4KB 폭격 → 최대 4스레드 `Sequential→PopulateRead→Random` 복원 → **52.8 GiB 콜드 프리폴트 `497.8s → 73.1s (6.8×)`**, `rareq 4→128KB`, `load avg 43.9→5~6` (웹 I/O 마비 해소).
  - `hy41_moe_sm86.cu` + `hy41_expert_cache.rs`: 그룹 MoE `m32/m64` 타일(기본 32행·119 regs·2블록/SM, ≤16행 배치는 16행 분기, `0/422,400` 비트 일치).
  - `fitq2_prefill_sm86.cu` + `fitq2_exec.rs`: `fq4/fq5` 특화 `dense_packed_b2` (`126 regs`, 2블록/SM, 비트 동일, Qwen4/Muse 무접촉).
  - `hy41_mla_sm86.cu` + `hy41_exec.rs`: DSA `pf_tc_pre` + `m16_fused` 웨이브 인지 `S` 계획(`N=16384` 256→128 CTA 웨이브 꼬리 제거).
- **`3.05 bpw` (3090 1장 + E5-2678 v3 DDR3 53GB/s + 128GB RAM, `off` 기본, `MAJFLT=0`) 최신 클린 성적표:**
  - **무손실 `r=16 δ=0.02` (5p):** AR **`35.44 t/s`** (`+3.1%`, Hit 88.4%), **`fix:2 45.76 t/s`** (`verify 46.8ms`), `dyn 43.3~44.6 t/s` (`δ=0`: AR `29.25`, `fix:2 33.48`).
  - **고속 `r=4 δ=0.02` (5p):** AR **`45.7~47.0 t/s`**, **`fix:2 71.4~74.2 t/s`**, **`dyn 73.3~75.0 t/s`** (Hit 95.8~96.2%).
  - **VRAM-Only M=1:** `17.6 → 16.9 ms` (`59.1 t/s`).
  - **8K 프리필 (`free 471 MiB`):** 무손실 **`932 → 964.4 t/s (+3.4%)`**, 실전 `pf_bias=0.2` **`1,111 → 1,169.9 t/s (+5.3%)`**.

## 2. 확정된 결정
- **트랙 3(배포 직전 마감):** 사용자 하드웨어 자동 탐지·권장값 자동 튜닝(`hy41_hw_profile` — CPU 물리코어·RAM 용량·실측 RAM/PCIe 대역폭·GPU VRAM에 따라 스레드·`PREFAULT`/`O_DIRECT`·`BUS_SHARE` 시드·`chunk`/`wide`/`max_ctx` 자동 결정, 명시 env 최우선) + 선택적 `populate_read` 8MB 순차 `read()`(`73s→~42s`) + `ds-server` 프로덕션 기본값 + 최종 통합 클린 벤치 → CI/CD 배포.
- **대형 MoE 개발 교훈(향후 모델 표준):** CPU/RAM·포맷·캐시 단독 완성 → GPU VRAM-Only 단독 완성 → 접합부(중첩·버스·승격) 통합 3단계 분리 개발.
- **4bpw(196 GiB) 정리:** 트랙 3 최종 회귀 통과·배포 완료 직후 삭제(또는 HDD 아카이브).
- **경계:** 프로덕션 `/projects/DS_SM86`·GPU1(`dolsoe-gpu1`)·`16이면` 절대 무접촉.

## 3. 실패한 시도 (재시도 금지)
- `HY41_PF_MOE_TILE=64` 기본화(155 regs 1블록/SM → 32행 대비 느림, 8K `897 vs 964 t/s`), `64 MiB` 단일 청크 `WillNeed`(`67 MB/s`), `HY41_PROMO_BUS=1`, `MLA M>1` MT 커널(`+27%`), `project<C>` 4단 `cp.async`(`+4.7%`), `-mtune=haswell`, `plain8_partial` M≤4/8, 그래프 내 일반 `cuEventRecord`, `MADV_HUGEPAGE`, `B1=100`, `m4/m5` INT8 QK/PV, `CPU 16T`, LFU.

## 4. 다음 할 일
1. **트랙 3 (`[H4-S26-HW-AUTO]`):** `hy41_hw_profile` 하드웨어 자동 탐지·권장값 튜닝 + `ds-server` 3.05bpw 프로덕션 기본값 + 8K 비누설 벤치 정리 + 최종 통합 벤치 (중복 다회 반복 금지, 핵심 1~2회) → CI/CD 배포.
2. 배포 완료 후 `4bpw(196 GiB)` 정리 여부 사용자 확인.
