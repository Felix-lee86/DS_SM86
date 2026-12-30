//! [C4-P27-2] Muse Unified Decode+Prefill 1-Pass(M = D + P ≤ 64).
//!
//! 디코드 슬롯 B(≤3) × K행(DFlash2 Spec이면 B=1·2→K8, B=3→K5, 아니면 AR K1) + 프리필 슬롯 1개의 P행을
//! 52층 1회(가중치 1회 읽기)로 실행한다. 프렙은 M행 전부 스테이징, 디코드 행은 `attn_mma_i8_unified_kernel`,
//! 프리필 행은 기존 FA2 프리필 커널(슬롯 바인딩). LM-head는 디코드 D행 + (마지막 청크면) 프리필 끝 1행만.
//! 커밋: 디코드는 수락분 `acc_b`만(롤백 복사 0 B), 프리필은 P행 전부 + DFlash2 5탭 링. 미지원이면 `plan_unified`가 `None`(분리 폴백).
use super::spec::{accept_rows, bounds_pos, is_greedy, muse_batch_spec_enabled};
use super::*;
use ds_cuda::muse_slots::{
    batch_spec_commit_plan, encode_unified_meta, unified_decode_k, unified_prefill_rows, unified_step_rows_from, SpecCommit,
    SpecSlot, UnifiedBlock, UNIFIED_TAP_ROWS,
};

/// `DS_UNIFIED_STEP_ROWS`(0 = 기존 분리 폴백, 32/64 목표 행 수).
pub fn unified_step_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| unified_step_rows_from(std::env::var("DS_UNIFIED_STEP_ROWS").ok().as_deref()))
}

/// 통합 패스에 태울 프리필 슬롯: `tokens` = 위치 `pos`부터 이번 프리필 구간 끝(`boundary` 또는 프롬프트 끝)까지.
#[derive(Clone, Copy, Debug)]
pub struct UnifiedPrefill<'a> {
    pub slot: usize,
    pub pos: usize,
    pub tokens: &'a [u32],
    /// 구간 끝 = 프롬프트 끝(이 구간을 다 채우는 패스에서 다음 토큰을 만든다).
    pub ends_prompt: bool,
}

/// 통합 패스 결과: 디코드 슬롯 창(입력 순서) + 프리필 처리 행 수.
#[derive(Debug)]
pub struct UnifiedOutput {
    pub windows: Vec<ds_core::CommittedWindow>,
    pub prefilled: usize,
}

/// 통합 패스 형상(호스트 계획만, GPU 무관).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnifiedShape {
    pub k: usize,
    pub d: usize,
    pub p: usize,
    pub head: bool,
}

impl UnifiedShape {
    pub fn m(&self) -> usize {
        self.d + self.p
    }
    /// LM-head 행 수: 디코드 D행 + 프리필 마지막 1행(head).
    pub fn head_rows(&self) -> usize {
        self.d + usize::from(self.head)
    }
    /// M ≤ 32면 전 행이 탭 버퍼, 아니면 디코드 D행만 탭 버퍼(프리필 P>32행은 concat).
    pub fn tap_rows(&self) -> usize {
        if self.m() <= UNIFIED_TAP_ROWS {
            self.m()
        } else {
            self.d
        }
    }

    pub fn plan(b: usize, spec: bool, remaining: usize, ends_prompt: bool, target: usize) -> Option<Self> {
        if target == 0 {
            return None;
        }
        let k = unified_decode_k(b, spec)?;
        let d = b * k;
        let p = unified_prefill_rows(d, remaining, target)?;
        Some(Self { k, d, p, head: ends_prompt && p == remaining })
    }
}

/// 디코드 커밋(수락분) + 프리필 커밋(P행 전부, 스테이징 행 D부터).
pub fn unified_commit_plan(
    decode: &[SpecSlot],
    k: usize,
    accs: &[usize],
    pf_slot: usize,
    pf_pos: usize,
    shape: UnifiedShape,
) -> std::result::Result<Vec<SpecCommit>, String> {
    let mut plan = batch_spec_commit_plan(decode, k, accs)?;
    plan.push(SpecCommit { slot: pf_slot, scratch_row: shape.d, start_pos: pf_pos, rows: shape.p });
    Ok(plan)
}

impl InferenceEngine {
    /// 통합 패스 가능 여부·형상(부작용 없음). 디코드 루트 토큰을 꺼내기 전에 호출해 `None`이면 분리 경로로 간다.
    /// `decode` = (슬롯, 확정 위치) 오름차순.
    pub fn plan_unified(&self, decode: &[(usize, usize)], pf: &UnifiedPrefill<'_>) -> Option<UnifiedShape> {
        let l = self.muse_slot_layout()?;
        let spec = spec_decode_enabled()
            && muse_batch_spec_enabled()
            && self.muse_gpu.as_ref().is_some_and(|g| g.dflash.is_some());
        let shape = UnifiedShape::plan(decode.len(), spec, pf.tokens.len(), pf.ends_prompt, unified_step_rows())?;
        let ok = decode.iter().all(|&(s, pos)| pos + shape.k <= l.slot_ctx && s != pf.slot && s < l.n_slots)
            && pf.slot < l.n_slots
            && pf.pos + shape.p <= l.slot_ctx;
        ok.then_some(shape)
    }

    /// 통합 패스 1회([`Self::plan_unified`]가 돌려준 `shape`). 디코드 입력 `token` = 슬롯 루트(위치 `pos`),
    /// 반환 창 = 커밋된 토큰(다음 루트는 슬롯에 보관).
    pub fn step_unified(
        &mut self,
        decode: &[MuseBatchInput],
        pf: UnifiedPrefill<'_>,
        shape: UnifiedShape,
    ) -> Result<UnifiedOutput> {
        let l = self.muse_slot_layout().ok_or_else(|| gpu_error("DS_MAX_RUNNING ≥ 2 필요"))?;
        let (k, d, p, m) = (shape.k, shape.d, shape.p, shape.m());
        if decode.len() * k != d || p > pf.tokens.len() {
            return Err(EngineError::InvalidConfig("Muse Unified 형상과 입력 불일치".into()));
        }
        // 프리필 슬롯 검증 + 샘플러(이미지 요청은 배타 입장이라 디코드와 공존하지 않는다).
        self.select_slot(pf.slot)?;
        if self.committed_kv_len() as usize != pf.pos || !self.muse_gpu.as_ref().unwrap().image_spans.is_empty() {
            return Err(EngineError::InvalidConfig(format!("Muse Unified 프리필 슬롯 {} 위치 {} 불일치", pf.slot, pf.pos)));
        }
        let pf_cfg = self.sampler.config;
        let capture = spec_decode_enabled() && self.muse_gpu.as_ref().is_some_and(|g| g.dflash.is_some());

        // ① 디코드 슬롯 드래프트(AR은 루트만) + 프리필 토큰.
        let (mut ids, cfgs) = self.draft_rows(decode, k)?;
        ids.extend(pf.tokens[..p].iter().map(|&t| t as i32));
        let mut blocks: Vec<UnifiedBlock> = decode.iter().map(|r| UnifiedBlock { slot: r.slot, base: r.pos, rows: k }).collect();
        blocks.push(UnifiedBlock { slot: pf.slot, base: pf.pos, rows: p });
        let meta = encode_unified_meta(&blocks, l.n_slots, l.slot_ctx).map_err(EngineError::InvalidConfig)?;

        // ② 슬롯 0 기준 바인딩으로 52층 통합 패스(eager).
        let ModelRuntime::Muse { state, plan } = &mut self.runtime else {
            unreachable!()
        };
        let gpu = self.muse_gpu.as_deref_mut().unwrap();
        switch(gpu, state, &mut self.sampler, &mut self.verifier, 0)?;
        gpu.batch.as_mut().unwrap().last.clear();
        let regions = gpu.executor.arena().regions().ok_or_else(|| gpu_error("Muse 아레나 누락"))?;
        let bases = MuseArenaBases {
            kv: gpu.kv_pool.as_ref().unwrap().as_raw(),
            scratch: gpu.scratch.as_ref().unwrap().as_raw(),
            pinned: gpu.pinned_host.as_ref().map_or(0, |p| p.as_ptr() as u64),
        };
        let mut layers = Vec::with_capacity(MUSE_NUM_LAYERS as usize);
        for i in 0..MUSE_NUM_LAYERS {
            layers.push(compose_muse_gpu_layer(gpu, plan, i, &regions, bases)?);
        }
        gpu.session.link_fitq_graph_layers(&mut layers);
        let first = layers[0];
        let (embed, scale, tensor, norm, head, head_scales, hs) =
            gpu.weight_params().ok_or_else(|| gpu_error("Muse 가중치 누락"))?;
        let hidden = plan.meta.hidden_size;
        let row_bytes = u64::from(hidden) * 4;
        let vocab = MUSE_VOCAB_SIZE as u32;
        let concat = dflash_prefill_concat_buf(plan, &first);
        gpu.session.upload_unified_meta(&meta, m, &first).map_err(gpu_error)?;
        engine_embed_tokens(gpu, &ids, &gpu.batch.as_ref().unwrap().input_ids, embed, scale, first.attn_norm_in, vocab, hidden, tensor)
            .map_err(gpu_error)?;
        for (i, b) in layers.iter().enumerate() {
            gpu.session
                .launch_unified_layer(MuseLayerPlan::from_index(i as u32).kind, m as u32, d as u32, pf.slot, pf.pos as u32, b, l)
                .map_err(gpu_error)?;
            let Some(tap) = dflash_tap_index_for_layer(i as u32).filter(|_| capture) else {
                continue;
            };
            let df = gpu.dflash.as_mut().unwrap();
            df.capture_tap(&gpu.session, tap, first.attn_norm_in, shape.tap_rows()).map_err(gpu_error)?;
            if m > UNIFIED_TAP_ROWS {
                df.capture_prefill_tap_into(&gpu.session, tap, first.attn_norm_in + d as u64 * row_bytes, p, concat)
                    .map_err(gpu_error)?;
            }
        }
        // LM-head: 디코드 D행 + head면 프리필 끝 행을 D행 자리로 옮겨 D+1행만.
        let n_head = shape.head_rows();
        if shape.head {
            gpu.session
                .driver()
                .memcpy_dtod_async_at(
                    first.attn_norm_in + d as u64 * row_bytes,
                    first.attn_norm_in + (m - 1) as u64 * row_bytes,
                    row_bytes as usize,
                    gpu.session.stream(),
                )
                .map_err(gpu_error)?;
        }
        let logits = gpu.logits_dev.as_ref().unwrap();
        gpu.session
            .enqueue_final_norm_and_lm_head_batch_kernels(
                first.attn_norm_in,
                norm,
                first.attn_norm_out,
                head,
                head_scales,
                logits,
                n_head as u32,
                hidden,
                vocab,
                first.eps,
                hs,
            )
            .map_err(gpu_error)?;
        gpu.session
            .enqueue_argmax_f32_batch_kernel(logits, n_head as u32, vocab, MUSE_LOGICAL_VOCAB_SIZE as u32)
            .map_err(gpu_error)?;
        // 행별 표본: 디코드 (cfg_b, pos+i+1), head (pf_cfg, 프롬프트 끝 위치).
        let mut params: Vec<(SamplerConfig, usize)> =
            decode.iter().zip(&cfgs).flat_map(|(r, &c)| (0..k).map(move |i| (c, r.pos + i + 1))).collect();
        if shape.head {
            params.push((pf_cfg, pf.pos + p));
        }
        let mut sampled = if params.iter().any(|(c, _)| is_greedy(c.temperature)) {
            gpu.session.read_argmax_tokens_and_sync(n_head as u32).map_err(gpu_error)?
        } else {
            vec![0; n_head]
        };
        if params.iter().any(|(c, _)| !is_greedy(c.temperature)) {
            gpu.session.sample_batch_topk(logits, &params, &mut sampled).map_err(gpu_error)?;
        }

        // ③ 수락 + 커밋(디코드 수락분 + 프리필 P행) + 바운드.
        let (accs, outs) = accept_rows(&ids, &sampled, decode.len(), k);
        let slots: Vec<SpecSlot> = decode.iter().map(|r| SpecSlot { slot: r.slot, base_pos: r.pos }).collect();
        let commit = unified_commit_plan(&slots, k, &accs, pf.slot, pf.pos, shape).map_err(EngineError::InvalidConfig)?;
        for (i, b) in layers.iter().enumerate() {
            gpu.session
                .commit_unified_kv(MuseLayerPlan::from_index(i as u32).kind, b, l, &commit)
                .map_err(gpu_error)?;
        }
        let bound_rows: Vec<BatchRow> =
            decode.iter().zip(&accs).map(|(r, &acc)| BatchRow { slot: r.slot, pos: bounds_pos(r.pos, acc) }).collect();
        let bmeta = encode_batch_meta(&bound_rows, l.n_slots, l.slot_ctx).map_err(EngineError::InvalidConfig)?;
        gpu.session.upload_batch_meta(&bmeta, &first).map_err(gpu_error)?;
        gpu.session.enqueue_batch_bounds(&layers[3], decode.len() as u32, l).map_err(gpu_error)?;

        // 프리필 슬롯: DFlash2 5탭 링(프리필 종료 직후 바로 Spec 진입) + 호스트 상태.
        switch(gpu, state, &mut self.sampler, &mut self.verifier, pf.slot)?;
        if capture {
            let df = gpu.dflash.as_mut().unwrap();
            if m <= UNIFIED_TAP_ROWS {
                df.mark_taps_captured(m, 0x1f);
                let path: Vec<usize> = (d..m).collect();
                df.commit_rows_path(&gpu.session, pf.pos as i64, &path).map_err(gpu_error)?;
            } else {
                df.mark_prefill_taps_captured(p, 0x1f);
                df.commit_prefill_rows_from(&gpu.session, pf.pos as i64, p, concat).map_err(gpu_error)?;
            }
        }
        gpu.drafter.record_committed(&pf.tokens[..p]);
        gpu.precomputed_token = shape.head.then(|| sampled[d]);
        state.committed_kv_len = (pf.pos + p) as u32;

        // 디코드 슬롯: 수락 행 탭만 링 커밋 + 다음 루트.
        let windows = self.finish_spec_slots(decode, &ids, k, &accs, outs, capture.then_some(shape.tap_rows()))?;
        Ok(UnifiedOutput { windows, prefilled: p })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_plan_rows_head_and_taps() {
        // 3슬롯 Spec(K5, D15) + 4K 콜드 프리필, 64 목표 → P49, M64, 탭 = 디코드 15행(프리필은 concat).
        let s = UnifiedShape::plan(3, true, 4096, true, 64).unwrap();
        assert_eq!((s.k, s.d, s.p, s.m(), s.head, s.head_rows(), s.tap_rows()), (5, 15, 49, 64, false, 15, 15));
        // 32 목표 → P17, M32, 전 행 탭.
        let s = UnifiedShape::plan(3, true, 4096, true, 32).unwrap();
        assert_eq!((s.d, s.p, s.m(), s.tap_rows()), (15, 17, 32, 32));
        // 마지막 청크(잔여 = P): head → LM-head D+1행.
        let s = UnifiedShape::plan(2, true, 40, true, 64).unwrap();
        assert_eq!((s.d, s.p, s.head, s.head_rows()), (16, 40, true, 17));
        // 경계(boundary) 구간 끝은 프롬프트 끝이 아니면 head 없음.
        assert!(!UnifiedShape::plan(2, true, 40, false, 64).unwrap().head);
        // B=1 Spec K8, AR D=B.
        assert_eq!(UnifiedShape::plan(1, true, 4096, true, 64).unwrap().d, 8);
        assert_eq!(UnifiedShape::plan(3, false, 4096, true, 64).unwrap().d, 3);
        // 0 = 분리 폴백, 잔여 1행, 4슬롯 디코드는 통합 대상 아님.
        assert!(UnifiedShape::plan(3, true, 4096, true, 0).is_none());
        assert!(UnifiedShape::plan(3, true, 1, true, 64).is_none());
        assert!(UnifiedShape::plan(4, true, 4096, true, 64).is_none());
        // LM-head·argmax 행은 MAX_STEP_ROWS(32) 안, 디코드 행은 split-KV 16행 안.
        for b in 1..=3 {
            for spec in [false, true] {
                for rem in [2, 17, 33, 4096] {
                    for t in [32, 64] {
                        if let Some(s) = UnifiedShape::plan(b, spec, rem, true, t) {
                            assert!(s.head_rows() <= ds_cuda::gpu_worker::MAX_STEP_ROWS && s.d <= 16 && s.m() <= 64);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn commit_plan_decode_accepted_plus_all_prefill_rows() {
        let slots = [SpecSlot { slot: 0, base_pos: 100 }, SpecSlot { slot: 2, base_pos: 7 }, SpecSlot { slot: 3, base_pos: 64 }];
        let shape = UnifiedShape::plan(3, true, 4096, true, 64).unwrap();
        let p = unified_commit_plan(&slots, 5, &[5, 1, 3], 1, 640, shape).unwrap();
        assert_eq!(
            p,
            vec![
                SpecCommit { slot: 0, scratch_row: 0, start_pos: 100, rows: 5 },
                SpecCommit { slot: 2, scratch_row: 5, start_pos: 7, rows: 1 },
                SpecCommit { slot: 3, scratch_row: 10, start_pos: 64, rows: 3 },
                SpecCommit { slot: 1, scratch_row: 15, start_pos: 640, rows: 49 },
            ],
            "거절 행은 커밋하지 않고(롤백 0 B), 프리필은 스테이징 15..64 전부"
        );
        assert!(p.iter().all(|c| c.scratch_row + c.rows <= ds_cuda::muse_slots::UNIFIED_MAX_ROWS));
        assert!(unified_commit_plan(&slots, 5, &[0, 1, 1], 1, 0, shape).is_err());
    }

    #[test]
    fn unified_routes_existing_kernels_and_fallback() {
        let host = include_str!("../../../../ds-cuda/src/muse_batch.rs");
        let f = host.find("pub fn launch_unified_layer").unwrap();
        let body = &host[f..];
        let body = &body[..body[1..].find("\n    pub fn ").map_or(body.len(), |e| e + 1)];
        assert!(body.contains("\"muse_qkv_prep_append_kernel\"") && body.contains("\"attn_mma_i8_unified_kernel\""));
        assert!(body.contains("try_launch_flash_attn2") && body.contains("reduce_mma_partials"));
        // 슬롯 바인딩 오프셋에 바운드 포함(다른 슬롯 블록 요약이 슬롯 0에 섞이지 않게).
        assert!(host.contains("s.global_bounds = off(b.global_bounds, kv)"));
        let src = include_str!("unified.rs");
        assert!(src.contains("pub fn plan_unified(&self"), "토큰 소비 전 부작용 없는 적격성 판정");
    }
}
