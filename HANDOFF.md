# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- **완료 (Phase 8-1: N64/K256 `cp.async` M=16 MMA + `prmt.b32` 디코딩 + Adaptive Spec + 통합 대시보드/네이티브 Reasoning):**
  - **Phase 8-1 커널 (`2240aca`):** `nvfp4_mma_m16_n64_bf16_kernel` (`N=64, K=256`, 2-Stage `cp.async.cg/ca`, `prmt.b32` 0-bank-conflict 레지스터 디코딩), M=1 GEMV `prmt.b32` + `uint4` 2× 언롤, 저수락 구간 Adaptive Speculation 게이트 (`DS_ADAPTIVE_SPEC=0` 폴백).
  - **네이티브 Reasoning (`346ac16`):** 공식 `.basalt` `chat_template.jinja` (`to=self` / `to=user`, `low/medium/high/xhigh`) 정식 연결.
  - **단일 페이지 통합 콘솔 (`b08b863`):** 좌측 실시간 대시보드(KPI·스파크라인·VRAM 스택 바·SVG 히스토리) + 우측 리사이즈/접기 채팅 사이드바.
  - **`:8096` 정식 서빙 중:** `/projects/models/muse-glimmer-1.5-ds86/Muse-Glimmer-1.5-30B-NVFP4.ds86`.
- **진행 중:** `main` 통합 테스트·푸시 후 Linux RTX 3090에서 Phase 8-1(`N64 cp.async`) cubin 빌드(`spill 0 B`) 및 `:8096` 재배포·실측(한국어 산문·M=1 TG·JSON/코드).

## 2. 확정된 결정
- `DS_SM86` GitHub 저장소(`https://github.com/Felix-lee86/DS_SM86`) Public 공개 완료, 보안 스캔 0건.
- Phase 8-2는 최대 깊이 16을 유지하는 동적 `M=32` DDTree + DFlash2 내장 Pairwise Selector로 진행(고정형 얕은 트리 금지).

## 3. 실패한 시도 (재시도 금지)
- 점질량($q=1$) 거절 샘플링, `DS_DFLASH_GRAPH`/`DS_SPLIT_KV` 미프로파일링 기본 ON — 모두 해결/opt-in 처리됨.

## 4. 다음 할 일
- Linux RTX 3090에서 통합 `main` cubin 빌드(`spill 0 B`) + `:8096` 재배포 및 한국어 산문·M=1 TG·코드/JSON 실측.
- Phase 8-2: 최대 깊이 16 동적 `M=32` DDTree + DFlash2 Pairwise Selector 착수.
