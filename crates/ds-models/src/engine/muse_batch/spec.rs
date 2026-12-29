//! [C4-P26-2A2] Muse 다중 슬롯 배치 Spec(B×K ≤ 16) 1라운드.
//!
//! ① 슬롯별 DFlash2 드래프트 K-1개(슬롯 링 전환) → ② 메타 48워드 + 52층 배치 Spec(스테이징 KV) + 5탭 + LM-head
//! → ③ 슬롯별 Coupled Gumbel-Max 수락(`acc_b ∈ [1, K]`) → 수락 행만 KV·드래프터 링 커밋(롤백 복사 0 B).
//! B=1 단독 경로는 건드리지 않는다.
use super::*;
use ds_cuda::muse_slots::{
    batch_spec_commit_plan, batch_spec_k, encode_batch_spec_meta, SpecSlot, BATCH_SPEC_MAX_ROWS,
};

/// `DS_MUSE_BATCH_SPEC=0`이면 B≥2에서 기존 배치 AR(A/B 토글, 기본 on).
pub fn muse_batch_spec_enabled_from(v: Option<&str>) -> bool {
    v.map(str::trim) != Some("0")
}

fn muse_batch_spec_enabled() -> bool {
    muse_batch_spec_enabled_from(std::env::var("DS_MUSE_BATCH_SPEC").ok().as_deref())
}

/// `DS_MUSE_BATCH_SPEC_GRAPH=0`이면 B별 그래프 대신 eager 실행.
fn spec_graph_enabled() -> bool {
    std::env::var("DS_MUSE_BATCH_SPEC_GRAPH").ok().as_deref().map(str::trim) != Some("0")
}

/// `sample_gumbel_max_top_k`의 greedy 임계와 같다(`T <= 0.01` 또는 비유한 → argmax).
fn is_greedy(t: f32) -> bool {
    !(t.is_finite() && t > 0.01)
}

/// T>0 후보 선별 상한(전체 정렬 O(V log V) 회피).
const CAND_TOP: usize = 1024;

/// T>0 행 후보와 실효 `top_p`. 분포는 전체 어휘 기준과 같게 유지한다.
/// - `top_k > 0`: 상위 `top_k`만(top-k 후 top-p 관례).
/// - nucleus가 상위 1024 안에서 끝나면 그 1024개 + `top_p' = top_p·Z_all/Z_top`(같은 컷 지점).
/// - 그 외(`top_p >= 1` 등): 전체 유한 어휘.
pub fn spec_row_candidates(logits: &[f32], temperature: f32, top_k: u32, top_p: f32) -> (Vec<(u32, f32)>, f32) {
    let mut all: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .map(|(i, &x)| (i as u32, x))
        .collect();
    let by_logit = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0));
    let keep = if top_k > 0 { top_k as usize } else { CAND_TOP };
    if all.len() <= keep {
        return (all, top_p);
    }
    all.select_nth_unstable_by(keep - 1, by_logit);
    if top_k > 0 {
        all.truncate(keep);
        return (all, top_p);
    }
    if !(top_p > 0.0 && top_p < 1.0) {
        return (all, top_p);
    }
    let inv_t = 1.0 / f64::from(temperature);
    let max_x = all[..keep].iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
    let w = |x: f32| ((f64::from(x) - f64::from(max_x)) * inv_t).exp();
    let z_top: f64 = all[..keep].iter().map(|c| w(c.1)).sum();
    let z_all: f64 = z_top + all[keep..].iter().map(|c| w(c.1)).sum::<f64>();
    let target = f64::from(top_p) * z_all;
    if target > z_top {
        return (all, top_p);
    }
    all.truncate(keep);
    (all, (target / z_top) as f32)
}

/// 블록 바운드 커널은 `(pos+1) % 64 == 0`인 행만 갱신한다. 수락 구간 `[base, base+acc)`(acc ≤ 8 < 64)의
/// 완료 위치가 있으면 그 위치, 없으면 마지막 위치(커널 no-op).
pub fn bounds_pos(base: usize, acc: usize) -> usize {
    (base..base + acc).find(|p| (p + 1) % 64 == 0).unwrap_or(base + acc - 1)
}

impl InferenceEngine {
    /// B=2..4 배치 Spec 가능 여부(`DS_SPEC_DECODE` on + DFlash2 적재 + `DS_MUSE_BATCH_SPEC != 0` + 컨텍스트 여유).
    pub fn batch_spec_ready(&self, inputs: &[MuseBatchInput]) -> bool {
        let Some(k) = batch_spec_k(inputs.len()) else {
            return false;
        };
        let Some(l) = self.muse_slot_layout() else {
            return false;
        };
        spec_decode_enabled()
            && muse_batch_spec_enabled()
            && self.muse_gpu.as_ref().is_some_and(|g| g.dflash.is_some())
            && inputs.iter().all(|r| r.pos + k <= l.slot_ctx)
    }

    /// 입력 `token` = 슬롯 루트 `x_0`(위치 `pos`). 반환 창 토큰 = 커밋된 `x_0..x_{acc-1}`, 다음 루트는 슬롯에 보관.
    pub fn step_batch_spec(&mut self, inputs: &[MuseBatchInput]) -> Result<Vec<ds_core::CommittedWindow>> {
        let n = inputs.len();
        let k = batch_spec_k(n).ok_or_else(|| gpu_error("배치 Spec은 B=2..4"))?;
        let rows = n * k;
        debug_assert!(rows <= BATCH_SPEC_MAX_ROWS);
        let l = self.muse_slot_layout().ok_or_else(|| gpu_error("DS_MAX_RUNNING ≥ 2 필요"))?;
        let slots: Vec<SpecSlot> = inputs.iter().map(|r| SpecSlot { slot: r.slot, base_pos: r.pos }).collect();
        let meta = encode_batch_spec_meta(&slots, k, l.n_slots, l.slot_ctx).map_err(EngineError::InvalidConfig)?;
        let ModelRuntime::Muse { state, plan } = &mut self.runtime else {
            unreachable!()
        };
        let gpu = self.muse_gpu.as_deref_mut().unwrap();

        // ① 슬롯별 드래프트: 슬롯 링으로 전환 후 앵커 x_0(위치 pos)에서 K-1개(greedy 초안; 방출은 항상 타깃 표본이라 무편향).
        let mut ids: Vec<i32> = Vec::with_capacity(rows);
        let mut cfgs = Vec::with_capacity(n);
        for r in inputs {
            switch(gpu, state, &mut self.sampler, &mut self.verifier, r.slot)?;
            if r.pos != state.committed_kv_len as usize || r.token as u64 >= MUSE_LOGICAL_VOCAB_SIZE {
                return Err(EngineError::InvalidConfig(format!(
                    "Muse 슬롯 {} 위치 {} (확정 {}) 또는 루트 토큰 오류",
                    r.slot, r.pos, state.committed_kv_len
                )));
            }
            cfgs.push(self.sampler.config);
            let drafts = gpu_dflash_proposals(gpu, r.token, r.pos as u32, k - 1, None)
                .map(|p| p.tokens)
                .unwrap_or_default();
            ids.push(r.token as i32);
            for j in 0..k - 1 {
                // 초안이 모자라면 마지막 초안(없으면 루트)으로 채운다 — 거절될 뿐 정확성 무관.
                let d = drafts.get(j).or(drafts.last()).copied().unwrap_or(r.token);
                ids.push(d as i32);
            }
        }

        // ② 슬롯 0 기준 바인딩으로 52층 배치 Spec.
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
        let vocab = MUSE_VOCAB_SIZE as u32;
        gpu.session.upload_batch_spec_meta(&meta, rows, &first).map_err(gpu_error)?;
        engine_embed_tokens(
            gpu,
            &ids,
            &gpu.batch.as_ref().unwrap().input_ids,
            embed,
            scale,
            first.attn_norm_in,
            vocab,
            hidden,
            tensor,
        )
        .map_err(gpu_error)?;
        {
            let logits = gpu.logits_dev.as_ref().unwrap();
            let df = &mut gpu.dflash;
            let build = |s: &MuseGpuSession<'static>, df: &mut Option<DflashGpuState<'static>>| {
                for (i, b) in layers.iter().enumerate() {
                    s.launch_batch_spec_layer(MuseLayerPlan::from_index(i as u32).kind, rows as u32, b, l)?;
                    if let Some(tap) = dflash_tap_index_for_layer(i as u32) {
                        df.as_mut().unwrap().capture_tap(s, tap, first.attn_norm_in, rows)?;
                    }
                }
                s.enqueue_final_norm_and_lm_head_batch_kernels(
                    first.attn_norm_in,
                    norm,
                    first.attn_norm_out,
                    head,
                    head_scales,
                    logits,
                    rows as u32,
                    hidden,
                    vocab,
                    first.eps,
                    hs,
                )?;
                s.enqueue_argmax_f32_batch_kernel(logits, rows as u32, vocab, MUSE_LOGICAL_VOCAB_SIZE as u32)
            };
            if spec_graph_enabled() {
                let batch = gpu.batch.as_mut().unwrap();
                if batch.spec_graphs[n - 1].is_none() {
                    gpu.session.synchronize().map_err(gpu_error)?;
                    let graph = gpu.session.capture_graph(|s| build(s, df)).map_err(gpu_error)?;
                    batch.spec_graphs[n - 1] = Some(graph);
                    eprintln!("[Muse] 배치 Spec 그래프 B={n} K={k} (M={rows}) 캡처 완료");
                }
                gpu.session
                    .launch_graph(batch.spec_graphs[n - 1].as_ref().unwrap())
                    .map_err(gpu_error)?;
            } else {
                build(&gpu.session, df).map_err(gpu_error)?;
            }
        }
        let argmax = gpu.session.read_argmax_tokens_and_sync(rows as u32).map_err(gpu_error)?;
        let vocab_us = MUSE_VOCAB_SIZE as usize;
        let batch = gpu.batch.as_mut().unwrap();
        if cfgs.iter().any(|c| !is_greedy(c.temperature)) {
            batch.spec_logits.resize(rows * vocab_us, 0.0);
            gpu.session
                .copy_logits_rows_d2h_and_sync(gpu.logits_dev.as_ref().unwrap(), &mut batch.spec_logits, rows as u32, vocab)
                .map_err(gpu_error)?;
        }

        // ③ 슬롯별 Coupled Gumbel-Max 수락. 행 i는 위치 base+i+1을 예측, 초안은 ids[b*K+i+1].
        let mut accs = Vec::with_capacity(n);
        let mut outs = Vec::with_capacity(n);
        for (b, (r, cfg)) in inputs.iter().zip(&cfgs).enumerate() {
            let row0 = b * k;
            let drafts: Vec<u32> = ids[row0 + 1..row0 + k].iter().map(|&t| t as u32).collect();
            let (acc, emitted) = ds_core::spec_accept_by(&drafts, |i| {
                if is_greedy(cfg.temperature) {
                    return argmax[row0 + i];
                }
                let off = (row0 + i) * vocab_us;
                let row = &batch.spec_logits[off..off + MUSE_LOGICAL_VOCAB_SIZE as usize];
                let (mut cands, top_p) = spec_row_candidates(row, cfg.temperature, cfg.top_k, cfg.top_p);
                ds_core::sample_gumbel_max_top_k(&mut cands, cfg.temperature, top_p, cfg.seed, r.pos + i + 1)
            });
            accs.push(acc);
            outs.push(emitted);
        }

        // 수락 행만 KV 커밋 + 완료 블록 바운드 갱신.
        let commit = batch_spec_commit_plan(&slots, k, &accs).map_err(EngineError::InvalidConfig)?;
        for (i, b) in layers.iter().enumerate() {
            gpu.session
                .commit_batch_spec_kv(MuseLayerPlan::from_index(i as u32).kind, b, l, &commit)
                .map_err(gpu_error)?;
        }
        let bound_rows: Vec<BatchRow> = inputs
            .iter()
            .zip(&accs)
            .map(|(r, &acc)| BatchRow { slot: r.slot, pos: bounds_pos(r.pos, acc) })
            .collect();
        let bmeta = encode_batch_meta(&bound_rows, l.n_slots, l.slot_ctx).map_err(EngineError::InvalidConfig)?;
        gpu.session.upload_batch_meta(&bmeta, &first).map_err(gpu_error)?;
        gpu.session.enqueue_batch_bounds(&layers[3], n as u32, l).map_err(gpu_error)?;

        // 슬롯별 드래프터 링 커밋(수락 행 탭만) + 호스트 상태 전진.
        let mut windows = Vec::with_capacity(n);
        for (b, ((r, &acc), emitted)) in inputs.iter().zip(&accs).zip(outs).enumerate() {
            switch(gpu, state, &mut self.sampler, &mut self.verifier, r.slot)?;
            let committed: Vec<u32> = ids[b * k..b * k + acc].iter().map(|&t| t as u32).collect();
            let df = gpu.dflash.as_mut().unwrap();
            df.mark_taps_captured(rows, 0x1f);
            let path: Vec<usize> = (b * k..b * k + acc).collect();
            df.commit_rows_path(&gpu.session, r.pos as i64, &path).map_err(gpu_error)?;
            gpu.drafter.record_committed(&committed);
            gpu.precomputed_token = emitted.last().copied();
            state.committed_kv_len = (r.pos + acc) as u32;
            windows.push(ds_core::CommittedWindow {
                tokens: committed,
                accepted_draft_tokens: (acc - 1) as u32,
                proposed_draft_tokens: (k - 1) as u32,
            });
        }
        Ok(windows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_spec_toggle_and_greedy_threshold() {
        assert!(muse_batch_spec_enabled_from(None));
        assert!(muse_batch_spec_enabled_from(Some("1")));
        assert!(!muse_batch_spec_enabled_from(Some(" 0 ")));
        assert!(is_greedy(0.0) && is_greedy(0.01) && is_greedy(f32::NAN) && !is_greedy(0.7));
    }

    #[test]
    fn bounds_pos_picks_block_end_once() {
        assert_eq!(bounds_pos(60, 4), 63);
        assert_eq!(bounds_pos(64, 3), 66, "완료 없음 → 마지막(커널 no-op)");
        assert_eq!(bounds_pos(63, 1), 63);
        assert_eq!(bounds_pos(0, 8), 7);
    }

    #[test]
    fn row_candidates_preserve_full_vocab_sampling() {
        // 완만한 로짓 4096개: top_p=0.95 nucleus가 1024 밖까지 퍼지면 전체 어휘로 폴백.
        let flat: Vec<f32> = (0..4096).map(|i| -(i as f32) * 1e-4).collect();
        let (c, tp) = spec_row_candidates(&flat, 1.0, 0, 0.95);
        assert_eq!((c.len(), tp), (4096, 0.95));
        // 뾰족한 분포: nucleus가 상위 1024 안 → 1024개 + 같은 컷 지점의 top_p'.
        let mut sharp: Vec<f32> = (0..4096).map(|i| -(i as f32) * 0.05).collect();
        sharp[7] = f32::NAN;
        let (mut c, tp) = spec_row_candidates(&sharp, 0.7, 0, 0.95);
        assert_eq!(c.len(), 1024);
        assert!((0.949..=1.0).contains(&tp), "top_p' = top_p·Z_all/Z_top ≥ top_p (f32 반올림 허용): {tp}");
        // 전체 어휘 표본과 동일(같은 seed·위치).
        let mut full: Vec<(u32, f32)> =
            sharp.iter().enumerate().filter(|(_, x)| x.is_finite()).map(|(i, &x)| (i as u32, x)).collect();
        for seed in 0..200u64 {
            let a = ds_core::sample_gumbel_max_top_k(&mut c, 0.7, tp, seed, 11);
            let b = ds_core::sample_gumbel_max_top_k(&mut full, 0.7, 0.95, seed, 11);
            assert_eq!(a, b, "seed {seed}");
        }
        // top_k: 상위 k개만.
        let (c, tp) = spec_row_candidates(&sharp, 0.7, 20, 0.9);
        assert_eq!((c.len(), tp), (20, 0.9));
        assert!(c.iter().all(|&(t, _)| t < 21));
    }

    #[test]
    fn scheduler_routes_batch_spec_before_ar() {
        let src = include_str!("../../../../ds-server/src/batch_scheduler/muse.rs");
        let spec = src.find("batch_spec_ready").expect("스케줄러 배선");
        assert!(spec < src.find("step_batch_ar").unwrap(), "Spec 우선, AR 폴백");
        assert!(src.contains("step_batch_spec"));
    }
}
