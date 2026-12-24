# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2A-3: M=8 검증창 Tensor Core 가속)

## 1. 현재 상태
- **M=8 검증창 `20.392 ms → 10.976 ms` (`-46.2%`, 목표 ≤11.5 ms 달성).** `qwen4_verify_check` CUDA Graph `10.879 ms/라운드`, M=1..8 = `7.646/8.488/9.013/9.424/9.795/10.233/10.655/10.976 ms`.
- **구현:** `qwen4_fitq_sm86.cu`에 `mma.m16n8k16`(f16×f16→f32) TC GEMV 추가 — packed tier `*_m8` 교체(hi/lo f16 + frac·Σx 보정), plain8 TC(그룹 4청크 선발행, HC down은 KS=8×TILES=2 split-K+결정적 reduce), BF16 TC(attention k/v·final mixer·router 로짓), 공유 gate/up+SwiGLU TC, MoE TC(TILES=2, 256 고유 전문가 단일 패스), router top8/union/공유게이트 분리 커널. `qwen4_verify.rs`는 TC 디스패치·`p8_part` 추가.
- **SASS:** `scripts/build_sm86_cubins.sh` → qwen4_* **146함수 stack 0 B · spill 0 B**. 기존 Muse 파일·기존 .cu 9개·Cargo 0줄.
- **정확도:** M=8 vs AR 8/8 행 `cos 1.0000000000`, Top-1 8/8, Top-10 순서 8/8; 롤백 k=1,3,5,7,8 모두 16/16; 탭 최저 cos `0.9999999999`; 이거==Graph 비트 일치.
- **5종 게이트(n_gen=256, T=0):** 전 워크로드 **AR==Spec 100%**, **Spec==verify_greedy 5/5 true**.
  After Spec tok/s(AR≈140): 산문 107.3(avg 0.45, 1.45/rnd) · 코드 389.4(4.47, 5.47) · JSON 290.3(3.11, 4.11) · 나비에 224.2(2.02, 3.02) · 다국어 α=1 159.6(1.18, 2.18).
  Before Spec tok/s: 53.5 / 214.1 / 150.0 / 105.7 / 82.9 (verify_ms 23.7~26.7 → After 11.7~12.3).
- **2048 확장:** 코드 `234.85→306.98 tok/s`(avg 4.97, 5.97/rnd, verify 23.73→17.75; AR 첫 불일치 2004, Spec==verify_greedy true) · 나비에 `240.03→361.38 tok/s`(avg 5.02, 6.02/rnd, verify 23.12→14.93, AR==Spec 100%).
- **build:** 로컬 `cargo test --workspace --offline --quiet` PASS(경고 0); 서버 `cargo build --release --offline -p ds-server` PASS. VRAM(모델+KV+드래프터) 19.68 GiB(+외부 점유).

## 2. 확정된 결정
- TC 레이아웃은 기존 dflash2 `m16n8k16` 매핑 재사용: 레인(g=lane>>2,t=lane&3), A행 g/g+8·열4t..4t+3, B토큰 g, C토큰 2t/2t+1. packed는 자연 16×16 타일(q4_decode_step lane/lane+32 그대로), plain8은 64열 청크에서 16연속 바이트-4 mma.
- packed 정밀도: 정수(q−floor c) f16 정확 + x hi/lo 분해 + frac·Σx 스칼라 보정(cos 1.0 달성). BF16은 f16 정확 변환.
- MoE TC 단일 패스(활성 토큰 0..7 열), TILES=2가 TILES=1(11.31)·4(11.16)보다 빨라 채택. HC down은 N=256의 낮은 병렬도를 KS=8 TILES=2(32행) split-K로 해소.
- packed w16의 t3/t2p5는 `__launch_bounds__(NW*32,1)`로 스필 제거(74 regs, 모델 미사용 tier).

## 3. 실패한 시도 (재시도 금지)
- MoE TILES=4: x 재사용 이득 < 병렬도/레지스터 손해(+0.1 ms vs TILES=2).
- plain8 선발행 1청크: lm_head 1.02 ms → 4청크 그룹 선발행으로 0.725 ms.
- `Q4_DEF_TIER` 상수 constexpr화만으로는 t3/t2p5 w16 spill 미해소(원인은 ptxas occupancy 64-reg 캡 → launch_bounds minBlocks=1).

## 4. 다음 할 일
- 잔여(임계 경로): MoE TC gu/dn 3.56 ms, HC norm_rht 0.90 ms(8블록 저점유)·mix_out 0.46 ms, GDN verify 0.70 ms, lm_head 0.725 ms; 필요 시 HC split-K reduce+mid 융합·attention 장문 최적화.
- 재현: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_spec_bench <MODEL> <DRAFTER> gates --manifest /tmp/q4_manifest.txt --n-gen 256 --ctx 262144 --vg`, `qwen4_verify_check ... --rounds 20`.
- 주의: 검증 중 타 docker `wgp.py`(PID 3233857, GPU0 238 MiB, 우리 프로세스 아님)가 GPU0에 상주 — 임의 종료하지 않았음. GPU1 무접촉.
