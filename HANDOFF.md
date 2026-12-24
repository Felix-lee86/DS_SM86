# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2B-4: cuBLAS INT8 dense, GDN WY, HC 융합)

## 1. 현재 상태
- **완료**: 32K **5,686 tok/s**(2B-3B 5,407, 같은 날 폴백 5,390), 128K **5,210**(4,992), 256K **4,565**(4,427). 256K VRAM **22,826 MiB(≤23,000)**.
- **목표 미달**: 9,000+ 및 Seppia(8,746/8,131/7,287)에 못 미친다. 32K가 Seppia의 65%다.
- dense INT8(`PF_DCUBLAS=1` 기본)
  - s8 언팩(활성과 같은 k 교차 배치) → `cublasGemmEx` INT8→s32 순서로 돈다.
  - qkv/z는 `pf_rht_out_i8`, HC up은 `pf_hc_mix_out_i8`이 에필로그를 융합한다. 그 외는 `pf_epi_i8`.
  - HC down은 split-K 8(`gemm_i8_nt_splitk` + `pf_epi_i8_sum`).
  - HC norm은 xn f32를 쓰지 않고 `hc_inv` [M][4]만 남긴다(mix_out에서 비트 동일 재계산).
- GDN WY(`PF_WY=1` 기본)
  - `pf_gdn_wy`(헤드×64토큰 서브청크) + `pf_gdn_chunk`(헤드×v32조각 128블록, 서브청크 순차).
  - 스크래치는 qkv/gated 버퍼를 빌려 쓴다(VRAM +0).
  - `wychk` 단독 검증: o/S cos 1.0000000.
- 정확도: NIAH(`--spec`) 32K/128K/256K 3/3, 32K AR==Spec 48토큰, `qwen4_verify_check` PASS. 로짓 cos 1K 0.99915 / 2.1K 0.99771 / 4K 0.99771, Top-1 전부 일치.
- 게이트: `qwen4_*` 224함수 stack/spill 0, 로컬 cargo test PASS(경고 0), 서버 ds-server 빌드 PASS. 상세는 `reports/2026-12-25-qwen4-chunk-prefill-2b4.md`.
- nsys(µs/tok):

  | 커널 | µs/tok |
  |---|---|
  | moe_i8 | 36.1 |
  | cuBLAS s8 | 23.2 |
  | attn_tc2 | 18.3(8K) / 24.8(32K) |
  | hc_norm_i8 | 14.3 |
  | gdn_chunk + gdn_wy | 10.8 + 6.4 |
  | mix_out_i8 | 7.9 |

## 2. 확정된 결정
- cuBLAS INT8은 큰 형상에서 188 TOPS를 내지만 s32 출력 왕복이 크다. 에필로그는 반드시 소비 커널(rht_out/mix_out)에 융합하고, 별도 에필로그 패스는 피한다.
- k 교차 배치 순열은 가중치 언팩에도 같이 적용한다(내적 불변). 활성 양자화 커널은 무변경.
- 좁고 긴 형상(N≤512, K≥4096)은 split-K strided-batched로 처리한다.
- "mix_out(k) + norm(k+1)" 융합은 불가능하다. 사이에 토큰믹서/MoE가 끼어 있기 때문이다.

## 3. 실패한 시도 / 함정 (재시도 금지)
- 별도 `pf_epi_i8` 패스: 11.7 µs/tok로 cuBLAS 이득을 상쇄한다. HC down을 cuBLAS 단일 GEMM으로 돌리면 64×64 타일 45 TOPS다.
- GDN WY f32 CUDA 코어 버전의 한계(이 이상 미세조정 무의미):
  - 128블록이라 SM 활용도가 낮다.
  - 4×4 타일이 LDS에 묶인다.
  - f32 스크래치 왕복이 ~300 MB/층·청크다.
  - 결과적으로 rec2 대비 −2.7 µs에 그친다. 다음 개선은 텐서코어(tf32×3 또는 f16 hi/lo)와 스크래치 축소다.
- `wychk`에서 전 층에 WY를 켜고 비교하면 MoE 라우팅·INT8 반올림 섭동이 누적된다. 반드시 대상 층만 켠다(`set_wy(on, l)`).
- dbg(M=8)의 qkv/zbuf cos≈0은 WY가 qkv 버퍼를 스크래치로 쓰기 때문이다(정상). 이전 실패: 디코드 ALU 최적화, 가중치 cp.async, attn_tc2 launch_bounds(128,3/4), 다행 합집합 어텐션, 서버 ncu 불가.

## 4. 다음 할 일
1. MoE `pf_gemm_moe_i8` 재설계(37.9 µs): 워프 32행·레지스터 ≤128·큰 전문가 128토큰 타일. 대상 파일은 `kernels/sm86/qwen4_prefill_sm86.cu`, `qwen4_chunk_prefill.rs::moe_gemm`.
2. GDN WY 텐서코어화: `pf_gdn_chunk`, `pf_gdn_wy`.
3. `pf_attn_tc2` Q→smem(레지스터 208→≤128), hc_norm의 res 재기록 축소.
- 실행:
  - 벤치: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_prefill_bench MODEL DRAFTER|- {acc|speed|gen|wychk} --chunk 2048 [--ids-file F] [--spec]`
  - NIAH: `scripts/qwen4/niah.py make/check`
