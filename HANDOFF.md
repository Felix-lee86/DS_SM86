# HANDOFF — 2026-12-24 (`feat/qwen4-phase1` Phase 1B-2a 완료: Qwen4 GPU 커널 + VRAM 로더)

## 1. 현재 상태
- 브랜치 `feat/qwen4-phase1` = 1B-1(CPU 참조 순전파) + **1B-2a**. `main` 미병합. Muse-Glimmer 파일/기존 커널 9개/Cargo.toml·lock **0줄 변경**.
- 신규: `kernels/sm86/qwen4_fitq_sm86.cu`(54개 커널, 최대 78 reg, **stack/spill 0**), `ds-cuda/src/qwen4_fitq_gpu.rs`(런치 래퍼), `qwen4_weights.rs`(VRAM 로더), `bin/qwen4_gpu_check.rs`(적재·정확도·벤치 도구). `lib.rs`에 `pub mod` 2줄.
- RTX 3090 실측: 상주 13.459 GiB(슬랩 3개, 포인터 테이블 1.7 MiB) · 로딩 3.1~10.9 s(캐시 열/냉) · RSS 233 MB · GPU vs CPU 참조 170행 FAIL 0(최악 rel_l2 6.6e-7).
- 검증 재현: 서버 임시 worktree에서 `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 target/release/qwen4_gpu_check <MODEL_DIR> [--load|--check|--bench]`.

## 2. 확정된 결정
- 항등식 `y = S_out·H_out·(W_rot·(H_in·(S_in·x)))`: 입력 1회 회전 → 회전 기저 GEMV → 출력 1회 역회전. 가중치 역회전 0회.
- 적재 = 파일 순서 보존 슬랩(상주 파트를 4 KiB 이하 간격으로 병합 → 실모델 3슬랩), 텐서 주소 = 슬랩 기준 + 파일 오프셋 차. 핀드 2중 버퍼 128 MiB 청크.
- 전문가 `gate_up` sign_in = **층 내 256개 공유**(40층 전수), `down` sign_in = **전문가별**. 포인터 테이블(SoA: streams/s_row/out_signs/sign_in u64, tier u32, unit f32 ×256)을 층×{gate_up,down} 80세트로 VRAM 상주.
- packed GEMV: 레인=스텝 2개(t, t+32), 블록당 워프 NW가 K 타일 열을 분할(N≤1024·K≥2048→32, N≤2048→16, 그 외 8). 역양자화는 `Σ(q−c)x = Σ(q−⌊c⌋)x − frac·Σx`.
- 호스트 상주: `embed_tokens`, `ngram_embedding.shard_0..127`(int8row 19.8 GiB)은 파일 오프셋 인덱스만(시크 읽기), 비전 제외.

## 3. 실패한 시도 (재시도 금지)
- `NW=32 × M청크4` 변형: 1024스레드라 reg 64 상한 → t5에서 spill 296 B → 제거(다중 행 NW32는 NW16 대체).
- 비교 기준 주의: 기존 cubin 4개(dflash2/kv_stage/rmsnorm_rope/sdsa_gdp)는 spill 0이지만 `stack_frame_bytes`≠0(기존 상태, 수정 금지).
- 마이크로벤치 µs에는 CUDA 그래프 노드 간 하한(~1 µs)이 포함됨(외부 이벤트 타이머 API 미보유 → 벽시계+동기).

## 4. 다음 할 일
- Phase 1B-2b: GDN/Full-Attn/MoE 층 GPU 포팅(`qwen4_forward_ref`·`qwen4_ref_dump` 덤프가 정답), 전문가 포인터 테이블을 grouped GEMM이 직접 참조.
- 작은 형상 GEMV(≤1 MB)는 지연 한계(3~6 µs) → MoE는 전문가 동시 처리/IMMA로 대역폭 확보. 파일: `kernels/sm86/qwen4_fitq_sm86.cu`, `crates/ds-cuda/src/qwen4_weights.rs`.
