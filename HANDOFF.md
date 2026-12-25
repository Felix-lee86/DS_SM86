# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-25 23:40 KST (로컬 LLM 개발팀장 LLM돌쇠)

## 1. 현재 상태
- **완료 (`feat/qwen4-phase2`, Qwen4 Phase 0~3 전 구간 완료):**
  - Qwen4-35B-A3B 풀스택 GPU 추론 엔진 완성: 40층(30 GDN + 10 FullAttn + 256-MoE + HC + PLE + KO-Gate) + 512K INT8 KV + O(1) 장문 QSA FP16 TC(`2K 13.25ms → 135K 13.61ms`, `+0.36ms`) + HC `up+mix` 융합(`Hard 128K 7,821.6 tok/s`, `풀 32K 8,364.3`, `500K NIAH 3/3 6,435 tok/s`) + `116 MiB` O(1) GPU Prefix 캐시(`42K 98.5ms / 160K 144.2ms`).
  - **Phase 3 Zero-VRAM 네이티브 비전 (`2025acb`):** `kernels/sm86/qwen4_vision_sm86.cu` 9커널 + `qwen4_attn_prep_kv_mrope_f32` 전원 `stack 0 B · spill 0 B` (15 cubin / 455함수). `model.visual.*` 333텐서(`428.5 MiB`) On-Demand 스크래치 재활용으로 **상주 VRAM `+0 MiB`** (`22,869 → 22,873 MiB`). `512×512` 도형(`0.92s`), OCR(`0.27~0.30s`), FHD `1920×1080` 4사분면+`"512K"`(`2.39s`), 다중 이미지 SSE(`0.42s`) 전부 실기 PASS.
  - **Muse-Glimmer 회귀 0:** 동일 바이너리 6대 축 6/6, 15K NIAH 3/3, `AR==Spec` 3/3, 비전(`0.72s`)+텍스트(`0.16s`) 스모크 PASS.
  - **문서·PNG:** 대표님 지시대로 타사 비교 제거, 돌쇠엔진 단독 평가 기준으로 `README.md`, `CHANGELOG.md`, `docs/BENCHMARK_QWEN4_v2.2.0_2026-12-25.png` 갱신 완료.
- **진행 중:**
  - 워커(`71982509-13aa-411b-9c90-05ec1591350b`, Pi-DS1): ISTA-DASLab `Muse Glimmer 1.5-30B` GSQ-RCO(`IQ3_XXS` 9.94GB) 기술 조사 및 돌쇠엔진 적용 가능성 보고서 작성 중(`reports/2026-12-25-gsq-rco-muse-feasibility.md`).
  - `v2.2.0` 정식 병합·태그·릴리스·서버 배포 진행 예정.

## 2. 확정된 결정
- 공개 문서·벤치마크 보고서는 **비교 엔진 없이 돌쇠엔진 단독 실측 기준**으로 작성, SpeedBench 종합 평균 단독 표기 금지(8분야 개별 병기).
- `qwen4_*` 전 함수 `0 B stack · 0 B spill` 유지, 기존 Muse `.cu` 9개·`cublas_bf16.rs` 무수정 격리.
- Qwen4 비전은 `model.fitq` 내장 텐서를 청크 스크래치 풀(`y_dn`+`gate_rot`)에 On-Demand 스트리밍하는 Zero-VRAM(`+0 MiB`) 구조 채택.

## 3. 실패한 시도 (재시도 금지)
- Pruned Unembed 2/3-bit Cauchy-Schwarz / Step 3B Dense Packed TC / `Q4_TC_LO_MOE=0` / `HC_UP64`·`dn_w1` / `lm_head_kg hi-only` (12 B spill) / `SHORT_PREFILL_MAX=16` / `M=6144/7168` / `DS_PREUNPACK_DENSE`.
- PowerShell `ssh` 인자 내 큰따옴표/CRLF 혼입: 반드시 `tr -d '\r' | bash -s` 파이프 사용.

## 4. 다음 할 일
- `feat/qwen4-phase2` 최종 문서·경고정리 커밋·푸시 → `main` 병합, `Cargo.toml` `2.2.0` 범프, `v2.2.0` 태그·GitHub 릴리스, 서버 `/projects/DS_SM86` 정식 15-cubin + release 빌드 및 `/home/felix/.paseo/info/LLM돌쇠.md` 갱신.
- GSQ-RCO 조사 워커 완료 보고 수신 후 검토·대표님 보고 및 워커 아카이브.
