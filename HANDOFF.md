# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **`DS_SM86 v3.0.1` 공식 릴리스·배포 완료 (`main` `b3776cd`, 태그 `v3.0.1`, 서버 `/projects/DS_SM86` 511 tests PASS, 경고 0).**
- **`Hy4.1-flash (220.2B + Engram 126.7 GB + 내장 DFly2.1 5층 Spec)` (`feat/hy41-flash`) Phase 0~3-B 완료 — `ds-server` 정식 OpenAI HTTP/SSE 실기 서빙 돌파!**
  - **빌드·테스트:** 20 cubin `spill=0` (`hy41_engram_apply_kernel` 40 regs / `96 B` smem / `0 stack / 0 spill / SASS LDL·STL=0`), `release` 경고 0, `cargo test --workspace` **545 PASS / 0 FAIL / 13 ignored**.
  - **서버 모델 완비 (`/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw`):** 27/27 `.safetensors` (`195.46 GiB`, SHA-256 100% 일치, `/projects/scratch` `129 GiB` 여유).
  - **Engram 4L (`L1/11/21/31`, 126.7 GB `O_DIRECT` 4KB 정렬 `pread`):**
    - NumPy `PCG64` 4층 12개 multiplier 100% 비트 일치, 공식 PyTorch `HyV4FlashEngram` 1:1 골든 **`cos=0.9999928672`**, **`M=1×5==M=5 bit_diff=0/61,440`**, `direct_io=true`로 RAM 페이지캐시 오염 **`0 GiB`** 증명(`버퍼/캐시 103→104 GiB` 불변).
  - **`ds-server` 정식 HTTP/SSE 실기 검증 (RTX 3090 24GB + DDR3 128GB, `ctx=8192`, `spec=true`, `engram=true`):**
    - 부팅 **`6.7s`** (`BOOT_MS=10.2s` `READY=1`), `VRAM 22.42 / 23.56 GiB` (`free 1.14 GiB`), 종료 후 GPU0 `1 MiB` 클린.
    - 한국어/Python/수학 Thinking ON(`<think:opensource>` reasoning/content 완벽 분리)/SSE(`129 chunks`) 4/4 PASS, 수학 워밍 **`8.71 tok/s`** (`413.9 ms/rnd`, `3.61 tok/rnd`).

## 2. 확정된 결정
- Engram 126.7 GB 테이블은 `mmap` 대신 Linux **`O_DIRECT` 4KB 정렬 `pread`** 전용으로 읽어 78 GiB MoE 전문가 RAM 페이지캐시 오염을 `0 B`로 차단한다.
- `Hy4.1` 채팅/파서 계약: `<｜hy_start:opensource｜>`(120000)/`<｜hy_middle:opensource｜>`(120001)/`<｜hy_end:opensource｜>`(120025), thinking `<think:opensource>`/`</think:opensource>`, tool `<tool_calls:opensource>`/`<arg_key:opensource>`/`<arg_value:opensource>` (`OJson` 키 순서 보존).
- 세션 재사용: `Hy41E2eExecutor::reset_session()`으로 요청 간 KV만 초기화하고 GPU Hot-LRU 전문가 캐시는 유지한다.

## 3. 실패한 시도 (재시도 금지)
- `POSTMORTEM.md` C1~C14, A1~A5, H1~H5 전부 준수. 로컬 `DS_SM86` untracked 파일 `16이면` 절대 무접촉 (`git add -A` 금지).
- 단일 `upload` 핀 버퍼 `max_prom=4` 연속 승격은 동기 블로킹으로 `+154 ms` 역행 → 층당 1개 비동기 승격 유지.
- `shard 23~26` 대용량 다운로드 직후엔 78 GiB MoE 페이지캐시가 밀리므로 최초 1회 워밍(`shard 00~22` 순차 읽기 12초) 후 계측해야 정상 RAM 속도가 나온다.

## 4. 다음 할 일 (Phase 3-C → Phase 4)
1. **Phase 3-C (고속화 + 비전 완성):**
   - Engram 4L `L11/21/31` NVMe `O_DIRECT` 백그라운드 스레드 프리페치(층 연산과 100% 오버랩, `~20 ms/rnd` 절약).
   - Zero-VRAM SigLIP2 비전(`crates/ds-cuda/src/hy41_vision.rs`, `shard 1` `vit.*` 441 exact BF16 온디맨드 스트리밍, 상주 VRAM `+0 B`) + `PreTokenizerKind::Hy41` 정밀 정합.
   - `Hy4.1-flash` 4bpw 다분야 라우팅 히트맵 수집(41층×512전문가 실측 빈도/코덱별 민감도).
2. **Phase 4 (24GB 전용 `Hy4.1-flash` FITQ 2.0 1방 변환 — `Modal H100:2`, 잔여 크레딧 `~$21`):**
   - 4bpw 실측 라우팅 분포 기반 `fq2/fq3` 특화(`6,000+` 슬롯 + CPU `pair_gemv` `2×` 가속) → **`25~35+ tok/s` @ 220.2B** 최종 완성.
