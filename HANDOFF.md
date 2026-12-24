# HANDOFF — 2026-12-24 (`feat/qwen4-phase1` Phase 1B-1 완료: Qwen4 40층 CPU 참조 순전파 정합)

## 1. 현재 상태
- 브랜치 `feat/qwen4-phase1` = `feat/qwen4-phase0`(b4816e6) + `p1a-tokenizer-chat`(4c29f0b) + `p1a-fitq-tiers`(5acebe1) 병합(충돌 0) + 1B-1 커밋. `main` 미병합.
- 신규: `crates/ds-cuda/src/qwen4_forward_ref.rs`(HC mix/combine·PLE·GDN·FullAttn+QSA·MoE·최종 믹서+lm_head·KO-Gate 블록 함수 + 단위 테스트 22개), `bin/qwen4_ref_dump.rs`(체크포인트/로짓/탐욕 생성 덤프).
- `FitqFileRef`에 시크 읽기(`read_part_at`, `decode_int8row_rows_seek`, `decode_plain8_rows`, `read_exact_i64`) 추가. `has_ple`을 HF 1-기반 `ple_layer_ids=[2]` → 층 인덱스 1로 수정.
- 실측: Unbound v1.2 model.fitq, 5토큰 프롬프트에서 HF 공식 모델 코드(fp32) 대비 emb/PLE/L0~L39/final cosine≥0.9999999999, rel_l2≈1e-6, 로짓 cosine 1.0, Top-20 일치.

## 2. 확정된 결정
- 모든 RMSNorm 감마 `(1+w)`(예외 `linear_attn.norm`=w). HC 초기=임베딩 4복제. PLE=`layers.1.ple`, 층 1 HC(attn) 이전 적용. GDN V헤드 grouped(h/2). gate_up=[gate|up]. 최종 믹서 후 별도 norm 없음.
- 독립 기준선=서버 `venv029`의 HF `modeling_qwen4_exp` + FITQ `reader2`(numpy) 디코드(Rust 디코더와 별개). TensorFold는 Qwen4에서 logprobs 미지원 → 탐욕 텍스트만 비교.
- QSA는 `n_kv>2051`에서만 활성: 단위 테스트만 있고 실모델 검증은 미실시(≤2048은 dense와 동일).

## 3. 실패한 시도 (재시도 금지)
- HF 기준선 GPU 실행: 층마다 experts 3D 파라미터(3.2GiB) 누수로 L10에서 OOM → CPU 실행 + 명시 해제로 해결.
- TensorFold `logprobs`=400 거부. `--glp` 세션은 I/O 경합(HDD venv)으로 중단(미검증).
- 동일 서버에서 HF 2프로세스+TF 동시 구동 시 `/mnt/data` HDD 경합으로 8분+ 지연.

## 4. 다음 할 일
- Phase 1B-2: 참조 대비 GPU 커널 포팅(HC/PLE/GDN/MoE) 시 `qwen4_ref_dump` 덤프를 정답으로 사용.
- QSA(>2051토큰) 실모델 검증용 긴 프롬프트 기준선 추가.
