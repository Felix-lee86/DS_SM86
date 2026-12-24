# HANDOFF — 2026-12-24 (`feat/qwen4-phase1` Phase 1B-2b 완료: Qwen4 40층 GPU `AR M=1` + CUDA Graph)

## 1. 현재 상태
- 브랜치 `feat/qwen4-phase1` = 1B-1(CPU 참조) + 1B-2a(커널·로더) + **1B-2b(GPU 40층 종단)**. `main` 미병합. Muse 파일·기존 `.cu` 9개·`Cargo.toml/lock` **0줄 변경**.
- 신규: `kernels/sm86/qwen4_layers_sm86.cu`(12커널, **spill/stack 0**, 최대 149 reg), `qwen4_common.cuh`(WHT·H128 헬퍼), `qwen4_fitq_sm86.cu`에 Grouped MoE 추가(router/gu/dn/swiglu_rht/down_reduce/shared, spill/stack 0), `ds-cuda/src/qwen4_gpu_exec.rs`(실행기·이거/그래프), `bin/qwen4_e2e_check.rs`(정확도·생성·벤치·`--stage0` 진단).
- 실측(RTX 3090 290 W, 3.20bpw, 서버 `flock /tmp/gpu3090.lock`): CPU 참조 대비 logits cos **0.9999999998**(FP16 KV)·Top-10 순서 일치, 40층 최저 cos 0.99999999; 한국어 채팅 32토큰 CPU와 **32/32** 일치; 이거==그래프==층별combine **비트 일치**.
- 속도: `AR M=1` 그래프 **135 tok/s (7.40 ms/tok)**, 이거 128 tok/s (7.83 ms/tok). VRAM 가중치 13.72 GiB + 상태 0.15 GiB, 256K KV = FP16 5.38 GiB(총 19.1 GiB) / INT8 2.88 GiB(총 16.6 GiB).
- 재현: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_e2e_check <MODEL_DIR> --acc --ids 178031,148928,154735,159951,16072 --ref <ref_dump_dir>` / `--gen --n 32 [--alpha A] [--kv-int8] [--eager]` / `--bench --n 128 [--ctx 262144]`. 참조 덤프: `qwen4_ref_dump MODEL OUT --ids … --gen 32 --alphas 0,0.5,1 --cache-gib 40`.

## 2. 확정된 결정
- 모든 블록 출력은 `pend`로 미뤄 **다음 HC 커널 시작부에서 combine**(+out_proj 직후 H128 역회전 흡수) → 런치·왕복 제거. 층별 검증은 `debug_layers`(combine 즉시, 잔차 덤프).
- 호스트 입력(임베딩·PLE n-gram·pos)만 비동기 H2D, 그래프 1회 재생. 라우터는 마지막 도착 블록이 top-8을 GPU에 기록(D2H 0). 공유 전문가는 보조 스트림 분기(그래프 병렬 노드).
- GDN: V-헤드당 1블록(256스레드, 값차원당 2스레드), 상태 `[h][kc][vi][4]` 코얼레싱, conv 링버퍼 4슬롯(형제 블록 무경합). Full-Attn: prep(norm+RoPE+KV 기록)·decode(online softmax+sigmoid gate) 2커널.
- KV 기본 **FP16**(CPU 참조와 토큰 정합, 3090에서 256K 적재 가능). INT8은 토큰·헤드·**32차원 그룹** absmax(헤드 1스케일은 RoPE outlier로 cos 0.99991·Top-1 뒤집힘 → 그룹 스케일로 cos 0.99999965·Top-10 일치; 채팅 16/32 후 근접 동률에서 분기).
- MoE GEMV 워프 수 실측: gate_up NW4, down NW2(NW16 대비 8.65→7.59 ms).

## 3. 실패한 시도 (재시도 금지)
- INT8 헤드 단일 스케일: 정확도 게이트 Top-1 FAIL(0.99991). → 그룹 스케일.
- `hc_norm` 가중치 선로딩(레지스터 압박): 오히려 +0.8 µs/호출 → 되돌림. 라우터 top-8의 `float v[8]` 레지스터 배열은 스택 32 B 유발 → smem 배열로 해결.
- QSA 인덱서(n_kv > 2051)는 미구현(밀집 어텐션 = 참조와 동일, 2051 이하). 256K 실사용 전 필요.

## 4. 다음 할 일
- Phase 2 타깃(구간 합, 토큰당 ms): HC 2.43(norm 0.93·up 0.48·down 0.45·mix_out 0.45·mid 0.17) / MoE 2.39(gu 0.67·router 0.57·dn 0.41·shared 0.5, 일부 겹침) / 믹서 GEMV 1.88 / lm_head 0.58 / GDN 0.27 / Attn 0.08. HC 5커널→3커널 융합(down+mid, up+mix_out), 라우터 지연 축소가 최대 이득.
- 파일: `kernels/sm86/qwen4_layers_sm86.cu`, `crates/ds-cuda/src/qwen4_gpu_exec.rs`. 장문(256K)용 split-KV 디코드·QSA 필요.
