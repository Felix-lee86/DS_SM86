//! Muse 다중 슬롯 전용 아레나·그래프·프리필/AR 인터페이스.
use super::*;
use ds_core::MemoryBudget;
mod prefix;
mod spec;
mod unified;
pub use unified::{UnifiedOutput, UnifiedPrefill, UnifiedShape};
use prefix::PrefixCache;
use ds_cuda::muse_gpu_exec::MuseSlotGraphs;
use ds_cuda::muse_slots::{
    encode_batch_meta, mem_available_bytes, muse_slot_budget_bytes, plan_muse_slots, BatchRow, MuseSlotLayout,
    MUSE_MAX_SLOTS,
};

#[derive(Default)]
struct Parked {
    state: MuseSessionState,
    sampler: Option<(CoreSampler, SpeculativeVerifier)>,
    image_spans: Vec<ImageEmbedSpan>,
    graphs: MuseSlotGraphs<'static>,
    token_ids: Option<DeviceBuf<'static>>,
    logits_host: Vec<f32>,
    precomputed_token: Option<u32>,
    cuda_graph: Option<CudaGraphExec<'static>>,
    decode_graph_taps: Option<(usize, u8)>,
    decode_graph_sparse: Option<bool>,
    graph: GraphStateMachine,
    graph_capture_failed: bool,
    verify_graph_state: [GraphStateMachine; 2],
    verify_graph_taps: [Option<(usize, u8)>; 2],
    verify_graph_topkp: [Option<bool>; 2],
    verify_graph_capture_failed: [bool; 2],
    tree_verify_graph_state: [GraphStateMachine; 2],
    tree_verify_graph_taps: [Option<(usize, u8)>; 2],
    tree_verify_graph_topkp: [Option<bool>; 2],
    tree_verify_graph_capture_failed: [bool; 2],
    drafter: DflashDrafter,
}

pub(super) struct MuseBatch {
    pub(super) active: usize,
    pub(super) memory: MusePlan,
    pub(super) layout: MuseSlotLayout,
    input_ids: DeviceBuf<'static>,
    // 활성 슬롯의 값은 기존 GPU 필드에 있고 나머지 슬롯은 여기에 보관한다.
    parked: Vec<Option<Parked>>,
    graphs: [Option<CudaGraphExec<'static>>; MUSE_MAX_SLOTS],
    /// [C4-P26-2A2] 배치 Spec B=1..4 그래프 버킷(인덱스 B-1, B=1은 미사용).
    spec_graphs: [Option<CudaGraphExec<'static>>; MUSE_MAX_SLOTS],
    last: Vec<BatchRow>,
    prefix: PrefixCache,
}

#[derive(Clone, Copy, Debug)]
pub struct MuseBatchInput {
    pub slot: usize,
    pub pos: usize,
    pub token: u32,
}

impl MuseGpuState {
    /// 실제 BF16 드래프터 링과 공용 FITQ 버퍼 할당 뒤의 VRAM 가용량을 측정한다.
    pub(super) fn prepare_muse_batch(
        &mut self,
        driver: &'static CudaDriver,
        n: usize,
        memory: MusePlan,
        fitq: &FitqVramWeights<'static>,
        draft: Option<ds_cuda::FitqDrafterWeights<'static>>,
    ) -> std::result::Result<(ArenaConfig, MemoryBudget, Option<MuseBatch>), String> {
        self.session
            .configure_fitq_with_bf16_head(fitq.lm_head, fitq.lm_head_bf16, fitq.lm_head_bf16_rows)
            .map_err(|e| format!("Muse 다중 슬롯 FITQ 설정 실패: {e}"))?;
        self.dflash = draft
            .map(|w| DflashGpuState::load_fitq_slots(driver, self.executor.context(), w, n))
            .transpose()
            .map_err(|e| format!("Muse DFlash 슬롯 링 초기화 실패: {e}"))?;
        MuseBatch::allocate(driver, n, memory)
    }
}

impl MuseBatch {
    pub(super) fn allocate(
        driver: &'static CudaDriver,
        n: usize,
        mut memory: MusePlan,
    ) -> std::result::Result<(ArenaConfig, MemoryBudget, Option<Self>), String> {
        let mut config = muse_arena_config(0, &memory)?;
        let requested = crate::models::qwen4::slots::parse_slot_ctx(std::env::var("DS_SLOT_CTX").ok().as_deref())?;
        let far = std::env::var("DS_KV_FAR_RAM").ok().as_deref() != Some("0");
        let limit = std::env::var("DS_VRAM_BUDGET_MIB")
            .ok()
            .map(|s| s.parse::<u64>().map_err(|_| "DS_VRAM_BUDGET_MIB 숫자 오류"))
            .transpose()?;
        // 배치 Spec(B×K ≤ 16행)·Unified(D+P ≤ 64행)도 같은 입력 버퍼를 쓴다.
        let input_ids = driver
            .mem_alloc(n.max(ds_cuda::muse_slots::BATCH_SPEC_MAX_ROWS).max(ds_cuda::muse_slots::UNIFIED_MAX_ROWS) * 4)
            .map_err(|e| e.to_string())?;
        let (free, total) = driver.mem_get_info().map_err(|e| e.to_string())?;
        let used = total.saturating_sub(free);
        let budget = muse_slot_budget_bytes(total, limit);
        let shared = config.scratch_bytes
            + MAX_STEP_ROWS as u64 * MUSE_VOCAB_SIZE * 4
            + n as u64 * MUSE_PREFILL_BATCH_ROWS as u64 * 4;
        let avail = budget.saturating_sub(used).saturating_sub(shared);
        let ram = mem_available_bytes(&std::fs::read_to_string("/proc/meminfo").unwrap_or_default());
        let l = plan_muse_slots(n, avail, ram, requested, far)
            .map_err(|e| format!("{e} (VRAM 예산 {budget} B, 사용 {used} B, 공유 {shared} B)"))?;
        memory.max_context = l.slot_ctx as u32;
        memory.near_cells = l.near_cap as u32;
        memory.far_cells = l.far_cap() as u32;
        memory.near_kv_bytes = l.near_kv_bytes();
        memory.global_bounds_bytes = l.bounds_bytes();
        memory.pinned_far_kv_bytes = l.far_stride();
        memory.budget.vram_bytes = used + shared + l.alloc_bytes();
        memory.budget.pinned_bytes = l.far_bytes() + memory.pinned_ring_bytes;
        config.kv_pool_bytes = l.alloc_bytes();
        config.pinned_host_bytes = memory.budget.pinned_bytes;
        let mut batch = Self {
            input_ids,
            active: 0,
            memory,
            layout: l,
            parked: vec![None],
            graphs: Default::default(),
            spec_graphs: Default::default(),
            last: Vec::new(),
            prefix: PrefixCache::new(std::env::var("DS_SHARED_PREFIX_MIB").ok().as_deref(), budget),
        };
        for _ in 1..n {
            let ids = driver
                .mem_alloc(MUSE_PREFILL_BATCH_ROWS as usize * 4)
                .map_err(|e| e.to_string())?;
            batch.parked.push(Some(Parked {
                state: batch.initial_state(),
                token_ids: Some(ids),
                logits_host: vec![0.; MAX_STEP_ROWS * MUSE_VOCAB_SIZE as usize],
                ..Default::default()
            }));
        }
        eprintln!(
            "[Muse] {n}슬롯 Near {} Far {} 컨텍스트 {} Pinned Far 총 {} B, 슬롯 외 VRAM {} B",
            l.near_cap,
            l.far_cap(),
            l.slot_ctx,
            l.far_bytes(),
            used + shared
        );
        Ok((config, memory.budget, Some(batch)))
    }

    pub(super) fn initial_state(&self) -> MuseSessionState {
        MuseSessionState {
            committed_kv_len: 0,
            max_context: self.memory.max_context,
            kv_resident: self.memory.near_cells,
        }
    }
}

pub(super) fn partition(
    layout: MuseSlotLayout,
    mut r: ArenaRegions,
    mut bases: MuseArenaBases,
    slot: usize,
) -> Result<(ArenaRegions, MuseArenaBases)> {
    let (lo, hi) = layout.range(slot).map_err(EngineError::InvalidConfig)?;
    if hi > r.kv_pages.size || layout.far_bytes() > r.pinned_host.size {
        return Err(EngineError::Gpu("Muse 슬롯이 아레나 범위를 벗어남".into()));
    }
    bases.kv += lo;
    bases.pinned += slot as u64 * layout.far_stride();
    r.kv_pages.size = hi - lo;
    r.pinned_host.size = layout.far_stride();
    Ok((r, bases))
}

fn switch(
    gpu: &mut MuseGpuState,
    state: &mut MuseSessionState,
    sampler: &mut CoreSampler,
    verifier: &mut SpeculativeVerifier,
    slot: usize,
) -> Result<()> {
    let Some(batch) = gpu.batch.as_mut() else {
        return if slot == 0 {
            Ok(())
        } else {
            Err(EngineError::InvalidConfig("Muse 단일 슬롯 범위 초과".into()))
        };
    };
    if slot == batch.active {
        return Ok(());
    }
    let mut other = batch
        .parked
        .get_mut(slot)
        .and_then(Option::take)
        .ok_or_else(|| EngineError::InvalidConfig(format!("Muse 슬롯 {slot} 범위 초과")))?;
    let (other_sampler, other_verifier) = other.sampler.get_or_insert_with(|| {
        (
            CoreSampler::new(sampler.config),
            SpeculativeVerifier::new(sampler.config),
        )
    });
    std::mem::swap(sampler, other_sampler);
    std::mem::swap(verifier, other_verifier);
    std::mem::swap(&mut gpu.image_spans, &mut other.image_spans);
    std::mem::swap(state, &mut other.state);
    gpu.session.swap_slot_graphs(&mut other.graphs);
    if let Some(df) = gpu.dflash.as_mut() {
        df.swap_slot_ring(slot, &mut other.graphs);
    }
    std::mem::swap(&mut gpu.token_ids, &mut other.token_ids);
    std::mem::swap(&mut gpu.logits_host, &mut other.logits_host);
    std::mem::swap(&mut gpu.precomputed_token, &mut other.precomputed_token);
    std::mem::swap(&mut gpu.cuda_graph, &mut other.cuda_graph);
    std::mem::swap(&mut gpu.decode_graph_taps, &mut other.decode_graph_taps);
    std::mem::swap(&mut gpu.decode_graph_sparse, &mut other.decode_graph_sparse);
    std::mem::swap(&mut gpu.graph, &mut other.graph);
    std::mem::swap(&mut gpu.graph_capture_failed, &mut other.graph_capture_failed);
    std::mem::swap(&mut gpu.verify_graph_state, &mut other.verify_graph_state);
    std::mem::swap(&mut gpu.verify_graph_taps, &mut other.verify_graph_taps);
    std::mem::swap(&mut gpu.verify_graph_topkp, &mut other.verify_graph_topkp);
    std::mem::swap(
        &mut gpu.verify_graph_capture_failed,
        &mut other.verify_graph_capture_failed,
    );
    std::mem::swap(&mut gpu.tree_verify_graph_state, &mut other.tree_verify_graph_state);
    std::mem::swap(&mut gpu.tree_verify_graph_taps, &mut other.tree_verify_graph_taps);
    std::mem::swap(&mut gpu.tree_verify_graph_topkp, &mut other.tree_verify_graph_topkp);
    std::mem::swap(
        &mut gpu.tree_verify_graph_capture_failed,
        &mut other.tree_verify_graph_capture_failed,
    );
    std::mem::swap(&mut gpu.drafter, &mut other.drafter);
    batch.parked[batch.active] = Some(other);
    batch.active = slot;
    Ok(())
}

fn gpu_error(err: impl std::fmt::Display) -> EngineError {
    EngineError::Gpu(err.to_string())
}

impl InferenceEngine {
    pub fn muse_slot_layout(&self) -> Option<MuseSlotLayout> {
        self.muse_gpu.as_ref()?.batch.as_ref().map(|b| b.layout)
    }

    /// 배타 입장한 이미지 요청에서만 패치 토큰을 실제 이미지 길이로 확장한다.
    pub fn expand_slot_images(&mut self, slot: usize, tokens: &[u32], images: &[&ChatImage]) -> Result<Vec<u32>> {
        self.select_slot(slot)?;
        let embeds = self.encode_request_images(images)?;
        let sizes: Vec<_> = embeds.iter().map(|e| e.len() / ds_cuda::vision::VISION_OUT_DIM).collect();
        let (expanded, spans) = expand_image_tokens(tokens, &sizes)?;
        self.muse_gpu.as_mut().unwrap().image_spans = spans.into_iter().zip(embeds)
            .map(|((start_pos, _), embeds)| ImageEmbedSpan { start_pos, embeds }).collect();
        Ok(expanded)
    }

    pub fn batch_graph_count(&self) -> usize {
        self.muse_gpu
            .as_ref()
            .and_then(|g| g.batch.as_ref())
            .map_or(0, |b| b.graphs.iter().flatten().count())
    }

    /// 슬롯 전환은 한 스트림의 커밋 완료 단위에서만 수행한다. 재캡처와 KV 복사는 없다.
    pub fn select_slot(&mut self, slot: usize) -> Result<()> {
        let ModelRuntime::Muse { state, .. } = &mut self.runtime else {
            return Err(gpu_error("Muse 모델 필요"));
        };
        let gpu = self.muse_gpu.as_deref_mut().ok_or_else(|| gpu_error("Muse GPU 누락"))?;
        switch(gpu, state, &mut self.sampler, &mut self.verifier, slot)
    }

    /// 취소/재입장 시 해당 슬롯만 비운다. KV는 확정 길이 0 이후 순서대로 덮어쓴다.
    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.select_slot(slot)?;
        let ModelRuntime::Muse { state, .. } = &mut self.runtime else {
            unreachable!()
        };
        let g = self.muse_gpu.as_deref_mut().unwrap();
        reset_request(state, &mut g.drafter, &mut g.precomputed_token, &mut g.logits_host);
        g.image_spans.clear();
        if let Some(df) = g.dflash.as_mut() {
            df.reset_session();
        }
        if let Some(batch) = g.batch.as_mut() {
            if batch.last.iter().any(|r| r.slot == slot) {
                batch.last.clear();
            }
        }
        self.sampler = CoreSampler::new(self.sampler.config);
        self.verifier = SpeculativeVerifier::new(self.sampler.config);
        Ok(())
    }

    pub fn set_slot_sampler(&mut self, slot: usize, cfg: SamplerConfig) -> Result<()> {
        self.select_slot(slot)?;
        self.sampler = CoreSampler::new(cfg);
        self.verifier = SpeculativeVerifier::new(cfg);
        Ok(())
    }

    /// tokens는 아직 처리하지 않은 접미부. 실제 처리한 토큰 수를 반환한다.
    pub fn prefill_step(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        max_chunk: usize,
        run_head: bool,
    ) -> Result<usize> {
        self.select_slot(slot)?;
        let count = tokens.len().min(max_chunk);
        if count == 0 || start_pos != self.runtime.committed_kv_len() as usize {
            return Err(EngineError::InvalidConfig("Muse 청크 길이 또는 시작 위치 오류".into()));
        }
        if let Some(b) = self.muse_gpu.as_mut().and_then(|g| g.batch.as_mut()) {
            b.last.clear();
        }
        self.forward_prefill_with_meta(&tokens[..count], start_pos as u32, run_head, 0)?;
        Ok(count)
    }

    /// B=1은 기존 DFlash2/AR 판정을 유지한다. 배치 결과를 먼저 읽어 두어야 한다.
    pub fn step_single_slot(&mut self, slot: usize) -> Result<ds_core::CommittedWindow> {
        self.select_slot(slot)?;
        if let Some(b) = self.muse_gpu.as_mut().and_then(|g| g.batch.as_mut()) {
            b.last.clear();
        }
        self.step_decode_window()
    }

    /// 직전 prefill/AR 결과에서 다음 입력을 얻는다. 샘플링은 토큰마다 한 번만 한다.
    pub fn slot_next_token(&mut self, slot: usize) -> Result<u32> {
        self.select_slot(slot)?;
        let gpu = self.muse_gpu.as_deref_mut().unwrap();
        if let Some(id) = gpu.precomputed_token.take() {
            return Ok(id);
        }
        let logits = &mut gpu.logits_host[..MUSE_LOGICAL_VOCAB_SIZE as usize];
        if reject_non_finite_logits("muse_batch", logits) {
            return Err(gpu_error("Muse 비유한 로짓"));
        }
        Ok(self.sampler.sample(logits))
    }

    /// B=2..4 배치 AR, M=1은 비교 검증용. 그래프에는 슬롯 0 기준 포인터와 행 수만 들어간다.
    pub fn step_batch_ar(&mut self, inputs: &[MuseBatchInput]) -> Result<()> {
        let l = self
            .muse_slot_layout()
            .ok_or_else(|| gpu_error("DS_MAX_RUNNING ≥ 2 필요"))?;
        let rows: Vec<_> = inputs
            .iter()
            .map(|r| BatchRow {
                slot: r.slot,
                pos: r.pos,
            })
            .collect();
        let meta = encode_batch_meta(&rows, l.n_slots, l.slot_ctx).map_err(EngineError::InvalidConfig)?;
        let n = inputs.len();
        let ModelRuntime::Muse { state, plan } = &mut self.runtime else {
            unreachable!()
        };
        let gpu = self.muse_gpu.as_deref_mut().unwrap();
        let batch = gpu.batch.as_ref().unwrap();
        for r in inputs {
            let committed = batch.parked[r.slot]
                .as_ref()
                .map_or(state.committed_kv_len, |p| p.state.committed_kv_len);
            if r.pos != committed as usize || r.token as u64 >= MUSE_LOGICAL_VOCAB_SIZE {
                return Err(EngineError::InvalidConfig(format!(
                    "Muse 슬롯 {} 위치 {} (확정 {committed}) 또는 입력 토큰 오류",
                    r.slot, r.pos
                )));
            }
        }
        switch(gpu, state, &mut self.sampler, &mut self.verifier, 0)?;
        gpu.batch.as_mut().unwrap().last.clear();
        let regions = gpu
            .executor
            .arena()
            .regions()
            .ok_or_else(|| gpu_error("Muse 아레나 누락"))?;
        let bases = MuseArenaBases {
            kv: gpu.kv_pool.as_ref().unwrap().as_raw(),
            scratch: gpu.scratch.as_ref().unwrap().as_raw(),
            pinned: gpu.pinned_host.as_ref().map_or(0, |p| p.as_ptr() as u64),
        };
        let first = compose_muse_gpu_layer(gpu, plan, 0, &regions, bases)?;
        let (embed, scale, tensor, norm, head, head_scales, hs) =
            gpu.weight_params().ok_or_else(|| gpu_error("Muse 가중치 누락"))?;
        let ids: Vec<_> = inputs.iter().map(|r| r.token as i32).collect();
        let hidden = plan.meta.hidden_size;
        let vocab = MUSE_VOCAB_SIZE as u32;
        gpu.session.upload_batch_meta(&meta, &first).map_err(gpu_error)?;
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
        let capture = spec_decode_enabled() && gpu.dflash.is_some();
        if gpu.batch.as_ref().unwrap().graphs[n - 1].is_none() {
            let mut layers = Vec::with_capacity(MUSE_NUM_LAYERS as usize);
            for i in 0..MUSE_NUM_LAYERS {
                layers.push(compose_muse_gpu_layer(gpu, plan, i, &regions, bases)?);
            }
            gpu.session.link_fitq_graph_layers(&mut layers);
            let logits = gpu.logits_dev.as_ref().unwrap();
            let df = &mut gpu.dflash;
            gpu.session.synchronize().map_err(gpu_error)?;
            let graph = gpu
                .session
                .capture_graph(|s| {
                    for (i, b) in layers.iter().enumerate() {
                        s.launch_batch_layer(MuseLayerPlan::from_index(i as u32).kind, n as u32, b, l)?;
                        if capture {
                            if let Some(tap) = dflash_tap_index_for_layer(i as u32) {
                                df.as_mut().unwrap().capture_tap(s, tap, first.attn_norm_in, n)?;
                            }
                        }
                    }
                    s.enqueue_batch_bounds(&layers[3], n as u32, l)?;
                    s.enqueue_final_norm_and_lm_head_batch_kernels(
                        first.attn_norm_in,
                        norm,
                        first.attn_norm_out,
                        head,
                        head_scales,
                        logits,
                        n as u32,
                        hidden,
                        vocab,
                        first.eps,
                        hs,
                    )?;
                    s.enqueue_argmax_f32_batch_kernel(logits, n as u32, vocab, MUSE_LOGICAL_VOCAB_SIZE as u32)
                })
                .map_err(gpu_error)?;
            gpu.batch.as_mut().unwrap().graphs[n - 1] = Some(graph);
            eprintln!("[Muse] 배치 AR 그래프 B={n} 캡처 완료");
        }
        gpu.session
            .launch_graph(gpu.batch.as_ref().unwrap().graphs[n - 1].as_ref().unwrap())
            .map_err(gpu_error)?;
        // 행 인덱스로 5탭을 골라 각 드래프터 링에 커밋한다. 다음 B=1에서 문맥 재프리필이 필요 없다.
        for (idx, r) in inputs.iter().enumerate() {
            switch(gpu, state, &mut self.sampler, &mut self.verifier, r.slot)?;
            if capture {
                let df = gpu.dflash.as_mut().unwrap();
                df.mark_taps_captured(n, 0x1f);
                df.commit_rows_path(&gpu.session, r.pos as i64, &[idx])
                    .map_err(gpu_error)?;
            }
            gpu.drafter.record_committed(&[r.token]);
            gpu.precomputed_token = None;
            state.committed_kv_len = r.pos as u32 + 1;
        }
        gpu.batch.as_mut().unwrap().last = rows;
        Ok(())
    }

    /// 공유 출력은 다음 prefill/AR 전에 읽는다. 반환 순서는 입력 행 순서다.
    pub fn read_batch_tokens(&mut self, n: usize) -> Result<Vec<u32>> {
        let (gpu, rows) = self.batch_output(n)?;
        let ids = gpu.session.read_argmax_tokens_and_sync(n as u32).map_err(gpu_error)?;
        for (row, &id) in rows.iter().zip(&ids) {
            if let Some(p) = &mut gpu.batch.as_mut().unwrap().parked[row.slot] {
                p.precomputed_token = Some(id);
            } else {
                gpu.precomputed_token = Some(id);
            }
        }
        Ok(ids)
    }

    pub fn read_batch_logits(&mut self, n: usize) -> Result<Vec<f32>> {
        let (gpu, rows) = self.batch_output(n)?;
        let mut out = vec![0.; n * MUSE_VOCAB_SIZE as usize];
        gpu.session
            .copy_logits_rows_d2h_and_sync(
                gpu.logits_dev.as_ref().unwrap(),
                &mut out,
                n as u32,
                MUSE_VOCAB_SIZE as u32,
            )
            .map_err(gpu_error)?;
        for (row, src) in rows.iter().zip(out.chunks_exact(MUSE_VOCAB_SIZE as usize)) {
            let (logits, id) = if let Some(p) = &mut gpu.batch.as_mut().unwrap().parked[row.slot] {
                (&mut p.logits_host, &mut p.precomputed_token)
            } else {
                (&mut gpu.logits_host, &mut gpu.precomputed_token)
            };
            logits[..src.len()].copy_from_slice(src);
            *id = None;
        }
        Ok(out)
    }

    fn batch_output(&mut self, n: usize) -> Result<(&mut MuseGpuState, Vec<BatchRow>)> {
        let gpu = self.muse_gpu.as_deref_mut().ok_or_else(|| gpu_error("Muse GPU 누락"))?;
        let rows = gpu
            .batch
            .as_ref()
            .filter(|b| n > 0 && b.last.len() == n)
            .ok_or_else(|| gpu_error("직전 배치 행 수 불일치"))?
            .last
            .clone();
        Ok((gpu, rows))
    }
}

fn reset_request(
    state: &mut MuseSessionState,
    drafter: &mut DflashDrafter,
    token: &mut Option<u32>,
    logits: &mut [f32],
) {
    state.committed_kv_len = 0;
    drafter.reset();
    *token = None;
    logits.fill(0.);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn four_slot_bindings_cover_near_far_bounds_and_swa() {
        use crate::models::muse_glimmer::plan::plan_muse;
        let meta = MuseMeta::from_static().unwrap();
        let memory = plan_muse(
            &meta,
            &RuntimeConfig {
                max_context: 1048576,
                kv_resident: 131072,
            },
        )
        .unwrap();
        let plan = MuseExecutionPlan { meta, memory };
        let l = plan_muse_slots(4, 5 << 30, 48 << 30, None, true).unwrap();
        assert_eq!(l.near_cap, 131072);
        let mut regions = ArenaRegions::default();
        regions.kv_pages.size = l.alloc_bytes();
        regions.pinned_host.size = l.far_bytes();
        regions.scratch.size = muse_arena_config(0, &memory).unwrap().scratch_bytes;
        let bases = MuseArenaBases {
            kv: 1 << 32,
            scratch: 1 << 34,
            pinned: 1 << 36,
        };
        let mut weight = MuseLayerBindings::default();
        weight.fitq_enabled = true;
        for slot in 0..4 {
            let (r, base) = partition(l, regions, bases, slot).unwrap();
            let mut global = 0;
            let mut swa = 0;
            for layer in 0..MUSE_NUM_LAYERS {
                let b = compose_layer_bindings(layer, &weight, &r, base, &plan).unwrap();
                let start = bases.kv + l.stride() * slot as u64;
                assert_eq!(b.kv_base, start);
                assert_eq!(b.kv_end, start + l.slot_bytes());
                if layer % 4 == 3 {
                    assert_eq!(b.global_near, start + global * l.near_layer_bytes());
                    assert_eq!(
                        b.global_bounds,
                        start + l.bounds_off() + global * l.bounds_layer_bytes()
                    );
                    assert_eq!(
                        b.far_host,
                        bases.pinned + l.far_stride() * slot as u64 + global * l.far_cap() as u64 * 544
                    );
                    assert_eq!(b.far_stage, b.far_host);
                    assert!(b.far_host + l.far_cap() as u64 * 544 <= b.pinned_end);
                    global += 1;
                } else {
                    assert_eq!(b.swa_ring, start + l.ring_off() + swa * 2048 * 544);
                    swa += 1;
                }
            }
            assert_eq!((global, swa), (13, 39));
        }
        assert!(partition(l, regions, bases, 4).is_err());
    }

    #[test]
    fn reset_isolated_by_slot() {
        let mut slots: [Parked; 4] = std::array::from_fn(|i| Parked {
            state: MuseSessionState {
                committed_kv_len: i as u32 + 9,
                ..Default::default()
            },
            precomputed_token: Some(i as u32),
            logits_host: vec![i as f32; 4],
            ..Default::default()
        });
        let p = &mut slots[2];
        reset_request(
            &mut p.state,
            &mut p.drafter,
            &mut p.precomputed_token,
            &mut p.logits_host,
        );
        for (i, p) in slots.iter().enumerate() {
            assert_eq!(p.state.committed_kv_len, if i == 2 { 0 } else { i as u32 + 9 });
            assert_eq!(p.precomputed_token, (i != 2).then_some(i as u32));
            assert_eq!(p.logits_host, vec![if i == 2 { 0. } else { i as f32 }; 4]);
        }
    }
}
