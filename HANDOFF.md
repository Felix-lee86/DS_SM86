# HANDOFF — 2026-12-24 (`feat/qwen4-phase2` Phase 2A-1: HC 융합 + 타깃 M≤8 검증창·GDN 롤백·DFlash2 탭·Graph)

## 1. 현재 상태
- 브랜치 `feat/qwen4-phase2` = `feat/qwen4-phase1`(4a9ea7d) + Phase 2A-1. `main` 미병합. Muse 파일·기존 .cu 9개·`Cargo.toml/lock` **0줄 변경**. SASS 감사 `qwen4_fitq`(96함수)·`qwen4_layers`(18함수) **spill 0 B · stack 0 B**.
- **AR M=1 (RTX 3090 290 W, 256K FP16 KV, n=128 Graph):** 기준선 **135.14 tok/s (7.400 ms)** → **~143.0 tok/s (6.99 ms, +5.8%)**. 목표 160~180 tok/s(≤6.2 ms) **미달**. HC 2.424→1.986 ms/tok(5커널→3커널 `hc_front`·`hc_up_mid`·`hc_mix_out`). CPU 참조 대비 logits cos 0.99999997(기준선과 동일 수준)·Top-10 순서 일치·채팅 32/32, Eager==Graph 비트 일치, 기존 170행 회귀 FAIL 0.
- **검증창 M=8 (`Qwen4Exec::verify_graph/verify_eager`, `bin/qwen4_verify_check`):** 8/8행 cos≥0.9999999999·Top-1 100%, Eager==Graph 비트 일치, 롤백 k=1,3,5,7,8 → 이어 16토큰 **100% 일치**, DFlash2 탭 cos 0.9999999998. **1라운드 20.5 ms**(Eager/Graph 동일, 28.9→20.5 ms로 개선). 총 VRAM(256K FP16 KV) 19.14 GiB.
- 예상 투기 속도(draft 1.5 ms): 수락 3/5/7 → 181/272/362 tok/s (AR 145 대비 1.25/1.88/2.50배, 호스트 입력 0.5 ms 별도).

## 2. 확정된 결정
- GDN 롤백 = **재계산**: 검증은 S를 읽기만 하고 토큰별 (k,v,decay,β)를 캐시(7.9 MiB), `commit_accepted(k)`가 `qwen4_gdn_replay_f32`(30층 1런치 ≈156 µs)로 S를 pos+k까지 전진. conv 링 16슬롯(&15)·PLE 히스토리 32슬롯(&31)·KV는 위치 인덱스라 롤백 0비용(스냅샷 480 MiB 불필요).
- DFlash2 탭(`target_layer_ids=[19,23,27,31,35]`) = **층 L+1의 attn HC 입력 믹스 `blk_in`**(Basalt `record_layer.cpp` 근거); `hc_mix_out`가 `[M][5·2048]` 버퍼에 추가 기록(`set_taps`). M=1·M=8 공통.
- MoE M행: 라우터가 토큰 합집합을 GPU에서 압축(`uids/umask/n_uniq`, 평균 고유 ~35/64), 전문가당 GEMV 1회(행 4개 2패스 `moe_gemv_m4_*`). plain8 M=8은 4행 레지스터 타일(`*_r4_m8`).
- M=1 `hc_front`는 64블록이 회전을 중복 계산(핑퐁 `res/res_b`), inject dot은 `up_mid` 추가 블록으로 임계 경로 밖.

## 3. 실패한 시도 (재시도 금지)
- HC 가중치 L2 선행 로드(보조 스트림 prefetch): +0.3 ms 악화. 2회 연속 실행으로 콜드 지연이 원인이 아님을 확인(12.5→12.2 µs).
- `hc_front` WHT FFMA화·명령 수 절감: 효과 0. 스위즐 smem(bank conflict 4-way 제거)만 -0.2 ms. ncu는 권한(ERR_NVGPUCTRPERM)으로 불가 → clock64/ablation 사용.
- `tier_rows` unroll 4: 20.6→22.6 ms 악화. MoE `gu_nw/dn_nw` 8 이상: 스필·악화. 레지스터 minBlocks 5~6: 스필.

## 4. 다음 할 일
- AR: 커널당 평균 간격 ~2.6 µs(main stream 594런치)가 병목 → 런치 수 축소(qkv+z·q/k/v 병합, rot_in2048을 GEMV 선행으로 융합, 라우터 14 µs 단축, MoE gu/dn 타일 로드 깊이↑)가 160 tok/s 도달 경로.
- 검증창 20.5 ms 병목: MoE gu/dn 6.6 + 믹서 packed m8 5.3 + HC 4.8 + lm_head 1.5 + 라우터 1.6 ms. 타일 디코드 GEMV의 메모리 지연(비행 중 바이트 부족) 해소가 핵심. (`kernels/sm86/qwen4_fitq_sm86.cu`, `qwen4_layers_sm86.cu`)
- 2A-2: DFlash2 드래프터 연결(탭 `[M,5·2048]` 소비), `verify_graph`+`commit_accepted` 루프, QSA/split-KV(256K 장문 디코드).
- 재현: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_verify_check <MODEL> --ids <ids> --ref-tokens <CPU 참조> [--ctx 262144 --rounds 30]`, `--dbg L:S:M`(층·단계별 M=1 대조).
