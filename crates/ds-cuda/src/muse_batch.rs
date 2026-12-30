//! 다중 슬롯 전용 디스패치. 위치·슬롯은 positions[0..8]에서 매번 읽고 그래프에는 주소만 고정한다.
use super::*;
use crate::muse_slots::{
    MuseSlotLayout, SpecCommit, BATCH_SPEC_MAX_ROWS, BATCH_SPEC_META_I32, DFLASH_RING_BYTES, MUSE_MAX_SLOTS,
    UNIFIED_MAX_ROWS, UNIFIED_META_I32, UNIFIED_META_STRIDE,
};

/// 슬롯 0 기준 바인딩을 슬롯 `slot` 구간으로 옮긴다(KV·바운드는 `stride`, Far 매핑은 `far_stride`).
/// 바운드도 슬롯 오프셋해야 커밋 시 다른 슬롯의 블록 요약을 슬롯 0에 덮어쓰지 않는다.
fn slot_bindings(b: &MuseLayerBindings, l: MuseSlotLayout, slot: usize) -> MuseLayerBindings {
    let (kv, far) = (slot as u64 * l.stride(), slot as u64 * l.far_stride());
    let off = |p: u64, d: u64| if p == 0 { 0 } else { p + d };
    let mut s = *b;
    s.swa_ring = off(b.swa_ring, kv);
    s.global_near = off(b.global_near, kv);
    s.global_bounds = off(b.global_bounds, kv);
    s.far_host = off(b.far_host, far);
    s.far_stage = off(b.far_stage, far);
    s
}

/// 단독 AR/검증/드래프트 그래프는 각각 고정된 슬롯 주소를 참조한다.
#[derive(Default)]
pub struct MuseSlotGraphs<'a> {
    verify: [Option<CudaGraphExec<'a>>; 4],
    draft: Option<[DflashDraftGraphSlot<'a>; DFLASH_DRAFT_GRAPH_MODES]>,
    ring: (i64, i64),
}

impl<'a> MuseGpuSession<'a> {
    /// 기존 positions 영역의 첫 16워드를 재사용한다. RoPE는 유효 행에 대해서만 계산한다.
    pub fn upload_batch_meta(
        &self,
        meta: &[i32; crate::muse_slots::BATCH_META_I32],
        b: &MuseLayerBindings,
    ) -> Result<(), MuseExecError> {
        let rows = meta[crate::muse_slots::BM_ROWS] as usize;
        if !(1..=MUSE_MAX_SLOTS).contains(&rows) || b.positions == 0 || b.rope_table == 0 {
            return Err(MuseExecError::InvalidConfig("Muse 배치 메타 오류".into()));
        }
        let mut bytes = [0; crate::muse_slots::BATCH_META_I32 * 4];
        for (dst, v) in bytes.chunks_exact_mut(4).zip(meta) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver.memcpy_h2d_async_at(b.positions, &bytes, &self.stream)?;
        self.enqueue_rope_table(rows, b)
    }

    /// [C4-P26-2A] 배치 Spec 메타 48워드를 positions에 올리고 `rows`(=B×K)행 RoPE 테이블을 만든다.
    pub fn upload_batch_spec_meta(
        &self,
        meta: &[i32; BATCH_SPEC_META_I32],
        rows: usize,
        b: &MuseLayerBindings,
    ) -> Result<(), MuseExecError> {
        if !(2..=BATCH_SPEC_MAX_ROWS).contains(&rows) || b.positions == 0 || b.rope_table == 0 {
            return Err(MuseExecError::InvalidConfig("Muse 배치 Spec 메타 오류".into()));
        }
        let mut bytes = [0; BATCH_SPEC_META_I32 * 4];
        for (dst, v) in bytes.chunks_exact_mut(4).zip(meta) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver.memcpy_h2d_async_at(b.positions, &bytes, &self.stream)?;
        self.enqueue_rope_table(rows, b)
    }

    /// [C4-P26-2A] 배치 Spec 레이어: 프렙은 기존 검증창 스테이징(`muse_qkv_prep_append_kernel`, 행 r → 스크래치 행 r),
    /// 어텐션은 `attn_mma_i8_batch_spec_kernel`(슬롯 확정 KV + 같은 슬롯 스테이징 행). 투영은 m16 융합(M=B×K≤16, 가중치 1회).
    pub fn launch_batch_spec_layer(
        &self,
        kind: MuseLayerKind,
        rows: u32,
        b: &MuseLayerBindings,
        l: MuseSlotLayout,
    ) -> Result<(), MuseExecError> {
        if !(2..=BATCH_SPEC_MAX_ROWS as u32).contains(&rows) || b.kv_scratch == 0 {
            return Err(MuseExecError::InvalidConfig("Muse 배치 Spec 형상 또는 스테이징 누락".into()));
        }
        self.launch_batch_layer_impl(kind, rows, b, l, true)
    }

    /// [C4-P26-2A] 수락 행만 슬롯 링/Near/Far로 커밋(기존 `kv_commit_batch_kernel`을 슬롯 오프셋으로 재사용).
    pub fn commit_batch_spec_kv(
        &self,
        kind: MuseLayerKind,
        b: &MuseLayerBindings,
        l: MuseSlotLayout,
        plan: &[SpecCommit],
    ) -> Result<(), MuseExecError> {
        self.commit_slot_rows(kind, b, l, plan, BATCH_SPEC_MAX_ROWS)
    }

    /// [C4-P27-2] Unified 커밋: 디코드 수락분 + 프리필 `P`행 전부(스테이징 행 `< 64`).
    pub fn commit_unified_kv(
        &self,
        kind: MuseLayerKind,
        b: &MuseLayerBindings,
        l: MuseSlotLayout,
        plan: &[SpecCommit],
    ) -> Result<(), MuseExecError> {
        self.commit_slot_rows(kind, b, l, plan, UNIFIED_MAX_ROWS)
    }

    fn commit_slot_rows(
        &self,
        kind: MuseLayerKind,
        b: &MuseLayerBindings,
        l: MuseSlotLayout,
        plan: &[SpecCommit],
        max_rows: usize,
    ) -> Result<(), MuseExecError> {
        for c in plan {
            if c.slot >= l.n_slots || c.scratch_row + c.rows > max_rows {
                return Err(MuseExecError::InvalidConfig("Muse 배치 Spec 커밋 범위 오류".into()));
            }
            let mut s = slot_bindings(b, l, c.slot);
            s.kv_scratch = b.kv_scratch + c.scratch_row as u64 * u64::from(MUSE_KV_CELL_BYTES);
            self.commit_batch_kv_rows(kind, c.start_pos as u32, c.rows as u32, MUSE_KV_CELL_BYTES, &s)?;
        }
        Ok(())
    }

    /// [C4-P27-2] Unified 메타 192워드를 positions에 올리고 `rows`(=D+P)행 RoPE 테이블을 만든다.
    pub fn upload_unified_meta(
        &self,
        meta: &[i32; UNIFIED_META_I32],
        rows: usize,
        b: &MuseLayerBindings,
    ) -> Result<(), MuseExecError> {
        if !(3..=UNIFIED_MAX_ROWS).contains(&rows) || b.positions == 0 || b.rope_table == 0 {
            return Err(MuseExecError::InvalidConfig("Muse Unified 메타 오류".into()));
        }
        let mut bytes = [0; UNIFIED_META_I32 * 4];
        for (dst, v) in bytes.chunks_exact_mut(4).zip(meta) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        self.driver.ctx_set_current(self.context as CUcontext)?;
        self.driver.memcpy_h2d_async_at(b.positions, &bytes, &self.stream)?;
        self.enqueue_rope_table(rows, b)
    }

    /// [C4-P27-2] Unified 1레이어: 선형·노름·게이트·FFN은 `M=D+P`행 1회(가중치 1회 읽기, M≤64 m32 2타일),
    /// 프렙은 `M`행 전부 스테이징(`muse_qkv_prep_append_kernel`), 어텐션은 디코드 행 `[0,D)` =
    /// `attn_mma_i8_unified_kernel`(슬롯 확정 KV + 같은 슬롯 스테이징) + 리덕션, 프리필 행 `[D,M)` = 기존 FA2 프리필
    /// 커널(프리필 슬롯 바인딩·행 오프셋). KV 커밋은 호출자가 수락 확정 후 [`Self::commit_unified_kv`]로 한다.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_unified_layer(
        &self,
        kind: MuseLayerKind,
        rows: u32,
        d: u32,
        pf_slot: usize,
        pf_pos: u32,
        b: &MuseLayerBindings,
        l: MuseSlotLayout,
    ) -> Result<(), MuseExecError> {
        let p = rows.saturating_sub(d);
        if rows as usize > UNIFIED_MAX_ROWS
            || d == 0
            || d as usize > BATCH_SPEC_MAX_ROWS
            || p < 2
            || pf_slot >= l.n_slots
            || pf_pos as usize + p as usize > l.slot_ctx
            || b.kv_scratch == 0
            || b.far_at as usize != l.near_cap
            || b.ctx as usize != l.slot_ctx
            || !b.fitq_enabled
        {
            return Err(MuseExecError::InvalidConfig("Muse Unified 형상 또는 슬롯 불일치".into()));
        }
        let cfg = MuseExecConfig {
            near_cells: b.far_at,
            max_context: b.ctx,
            ..MuseExecConfig::default()
        };
        let trace = build_trace_fitq_prefill(kind, rows, rows - 1, &cfg)?;
        b.validate_for_layer(kind, &trace)?;
        let (hist, ring, theta) = match kind {
            MuseLayerKind::Swa { window } => (
                b.swa_ring,
                window,
                if b.rope_theta > 0.0 { b.rope_theta } else { cfg.rope_theta },
            ),
            MuseLayerKind::GlobalNoPe => (b.global_near, 0, 0.0),
        };
        let (hq, hk) = (cfg.num_q_heads, cfg.num_kv_heads);
        for step in trace.step_list() {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            match step.tag {
                MuseStepTag::PrepQ => {
                    for (i, p) in [b.q_rope_in, b.q_rope_out, b.k_rope_in, b.k_rope_out, b.v_in, b.rope_table, b.kv_scratch, b.positions]
                        .into_iter()
                        .enumerate()
                    {
                        set_ptr(&mut w, i, p);
                    }
                    set_u32(&mut w, 8, rows);
                    set_u32(&mut w, 9, hq);
                    set_u32(&mut w, 10, hk);
                    set_f32(&mut w, 11, theta);
                    set_f32(&mut w, 12, 3.87 / (cfg.head_dim as f32).sqrt());
                    set_u32(&mut w, 13, 0); // pos=0 → 스테이징 행 r
                    set_u32(&mut w, 14, rows); // capacity
                    set_u32(&mut w, 15, MUSE_KV_CELL_BYTES);
                    self.launch_symbol(&self.modules.kv, "muse_qkv_prep_append_kernel", [rows * (hq + hk), 1, 1], [32, 1, 1], 0, &mut w, 16)?;
                }
                MuseStepTag::PrepK | MuseStepTag::KvAppend | MuseStepTag::KvStageFar => {}
                MuseStepTag::SwaAttn | MuseStepTag::GlobalAttn => {
                    for (i, p) in [b.q_rope_out, hist, b.far_host, b.kv_scratch, b.positions, b.attn_splitkv_scratch]
                        .into_iter()
                        .enumerate()
                    {
                        set_ptr(&mut w, i, p);
                    }
                    for (i, v) in [d, hq, hk, ring, ring, b.far_at, l.far_cap() as u32, MUSE_KV_CELL_BYTES].into_iter().enumerate() {
                        set_u32(&mut w, 6 + i, v);
                    }
                    set_ptr(&mut w, 14, l.stride());
                    set_ptr(&mut w, 15, l.far_stride());
                    set_u32(&mut w, 16, UNIFIED_META_STRIDE as u32);
                    self.launch_symbol(&self.modules.attention, "attn_mma_i8_unified_kernel", [ATTN_SPLITKV_SPLITS as u32, hk, d], [128, 1, 1], 0, &mut w, 17)?;
                    self.reduce_mma_partials(b, d, &cfg)?;
                    let q_row = u64::from(hq * cfg.head_dim) * 4;
                    let mut pb = slot_bindings(b, l, pf_slot);
                    pb.q_rope_out = b.q_rope_out + u64::from(d) * q_row;
                    pb.attn_out = b.attn_out + u64::from(d) * q_row;
                    pb.kv_scratch = b.kv_scratch + u64::from(d) * u64::from(MUSE_KV_CELL_BYTES);
                    let pt = build_trace_fitq_prefill(kind, p, pf_pos + p - 1, &cfg)?;
                    if !self.try_launch_flash_attn2(kind, &pt, pf_pos, &pb, &cfg)? {
                        return Err(MuseExecError::InvalidConfig("Muse Unified 프리필 FA2 부적격".into()));
                    }
                }
                _ => self.launch_step(step, &trace, 0, b, &cfg, true, false)?,
            }
        }
        Ok(())
    }

    pub fn swap_slot_graphs(&mut self, cache: &mut MuseSlotGraphs<'a>) {
        for (src, dst) in [
            &mut self.verify_graph,
            &mut self.verify_sparse_graph,
            &mut self.tree_verify_graph,
            &mut self.tree_verify_sparse_graph,
        ]
        .into_iter()
        .zip(&mut cache.verify)
        {
            std::mem::swap(src, dst);
        }
    }

    /// 배치용 선형 trace는 형상만 정한다. 실제 위치는 행마다 달라서 KV 관련 단계만 교체한다.
    pub fn launch_batch_layer(
        &self,
        kind: MuseLayerKind,
        rows: u32,
        b: &MuseLayerBindings,
        l: MuseSlotLayout,
    ) -> Result<(), MuseExecError> {
        if rows == 0 || rows as usize > l.n_slots.min(MUSE_MAX_SLOTS) {
            return Err(MuseExecError::InvalidConfig("Muse 배치 형상 또는 슬롯 불일치".into()));
        }
        self.launch_batch_layer_impl(kind, rows, b, l, false)
    }

    fn launch_batch_layer_impl(
        &self,
        kind: MuseLayerKind,
        rows: u32,
        b: &MuseLayerBindings,
        l: MuseSlotLayout,
        spec: bool,
    ) -> Result<(), MuseExecError> {
        if b.far_at as usize != l.near_cap
            || b.ctx as usize != l.slot_ctx
            || !b.fitq_enabled
        {
            return Err(MuseExecError::InvalidConfig("Muse 배치 형상 또는 슬롯 불일치".into()));
        }
        let cfg = MuseExecConfig {
            near_cells: b.far_at,
            max_context: b.ctx,
            ..MuseExecConfig::default()
        };
        let trace = build_layer_dispatch_trace_with_config(kind, &StepMeta::sequential(0, rows), &cfg)?;
        b.validate_for_layer(kind, &trace)?;
        let (hist, ring, theta) = match kind {
            MuseLayerKind::Swa { window } => (
                b.swa_ring,
                window,
                if b.rope_theta > 0.0 {
                    b.rope_theta
                } else {
                    cfg.rope_theta
                },
            ),
            MuseLayerKind::GlobalNoPe => (b.global_near, 0, 0.0),
        };
        let hq = cfg.num_q_heads;
        let hk = cfg.num_kv_heads;
        for step in trace.step_list() {
            let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
            match step.tag {
                MuseStepTag::PrepQ if spec => {
                    for (i, p) in [
                        b.q_rope_in,
                        b.q_rope_out,
                        b.k_rope_in,
                        b.k_rope_out,
                        b.v_in,
                        b.rope_table,
                        b.kv_scratch,
                        b.positions,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        set_ptr(&mut w, i, p);
                    }
                    set_u32(&mut w, 8, rows);
                    set_u32(&mut w, 9, hq);
                    set_u32(&mut w, 10, hk);
                    set_f32(&mut w, 11, theta);
                    set_f32(&mut w, 12, 3.87 / (cfg.head_dim as f32).sqrt());
                    set_u32(&mut w, 13, 0); // pos=0 → 스테이징 행 r
                    set_u32(&mut w, 14, rows); // capacity
                    set_u32(&mut w, 15, MUSE_KV_CELL_BYTES);
                    self.launch_symbol(
                        &self.modules.kv,
                        "muse_qkv_prep_append_kernel",
                        [rows * (hq + hk), 1, 1],
                        [32, 1, 1],
                        0,
                        &mut w,
                        16,
                    )?;
                }
                MuseStepTag::SwaAttn | MuseStepTag::GlobalAttn if spec => {
                    for (i, p) in [b.q_rope_out, hist, b.far_host, b.kv_scratch, b.positions, b.attn_splitkv_scratch]
                        .into_iter()
                        .enumerate()
                    {
                        set_ptr(&mut w, i, p);
                    }
                    for (i, v) in [rows, hq, hk, ring, ring, b.far_at, l.far_cap() as u32, MUSE_KV_CELL_BYTES]
                        .into_iter()
                        .enumerate()
                    {
                        set_u32(&mut w, 6 + i, v);
                    }
                    set_ptr(&mut w, 14, l.stride());
                    set_ptr(&mut w, 15, l.far_stride());
                    self.launch_symbol(
                        &self.modules.attention,
                        "attn_mma_i8_batch_spec_kernel",
                        [ATTN_SPLITKV_SPLITS as u32, hk, rows],
                        [128, 1, 1],
                        0,
                        &mut w,
                        16,
                    )?;
                    if !self.fitq_gate_fusion_ok(b, rows) {
                        self.reduce_mma_partials(b, rows, &cfg)?;
                    }
                }
                MuseStepTag::PrepQ => {
                    for (i, p) in [
                        b.q_rope_in,
                        b.q_rope_out,
                        b.k_rope_in,
                        b.k_rope_out,
                        b.v_in,
                        b.rope_table,
                        hist,
                        b.positions,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        set_ptr(&mut w, i, p);
                    }
                    set_u32(&mut w, 8, rows);
                    set_u32(&mut w, 9, hq);
                    set_u32(&mut w, 10, hk);
                    set_f32(&mut w, 11, theta);
                    set_f32(&mut w, 12, 3.87 / (cfg.head_dim as f32).sqrt());
                    set_u32(&mut w, 13, ring);
                    set_u32(&mut w, 14, b.far_at);
                    set_u32(&mut w, 15, MUSE_KV_CELL_BYTES);
                    set_ptr(&mut w, 16, l.stride());
                    set_ptr(&mut w, 17, b.far_host);
                    set_ptr(&mut w, 18, l.far_stride());
                    self.launch_symbol(
                        &self.modules.kv,
                        "muse_qkv_prep_append_batch_slot_kernel",
                        [rows * (hq + hk), 1, 1],
                        [32, 1, 1],
                        0,
                        &mut w,
                        19,
                    )?;
                }
                // 프렙과 쓰기는 위에서 융합. Far stage는 호스트 매핑 직독.
                MuseStepTag::PrepK | MuseStepTag::KvAppend | MuseStepTag::KvStageFar => {}
                MuseStepTag::SwaAttn | MuseStepTag::GlobalAttn => {
                    for (i, p) in [b.q_rope_out, hist, b.far_host, b.positions, b.attn_splitkv_scratch]
                        .into_iter()
                        .enumerate()
                    {
                        set_ptr(&mut w, i, p);
                    }
                    for (i, v) in [
                        rows,
                        hq,
                        hk,
                        ring,
                        ring,
                        b.far_at,
                        l.far_cap() as u32,
                        MUSE_KV_CELL_BYTES,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        set_u32(&mut w, 5 + i, v);
                    }
                    set_ptr(&mut w, 13, l.stride());
                    set_ptr(&mut w, 14, l.far_stride());
                    self.launch_symbol(
                        &self.modules.attention,
                        "attn_mma_i8_batch_slot_kernel",
                        [ATTN_SPLITKV_SPLITS as u32, hk, rows],
                        [128, 1, 1],
                        0,
                        &mut w,
                        15,
                    )?;
                    if !self.fitq_gate_fusion_ok(b, rows) {
                        self.reduce_mma_partials(b, rows, &cfg)?;
                    }
                }
                MuseStepTag::AttnGate if self.fitq_gate_fusion_ok(b, rows) => {
                    self.fitq_launch_gate_fused(b, rows, true)?
                }
                _ => self.launch_step(step, &trace, 0, b, &cfg, true, false)?,
            }
        }
        Ok(())
    }

    /// 첫 Global 레이어(3번)의 슬롯 0 바인딩으로 전체 13층의 완료 블록만 갱신한다.
    pub fn enqueue_batch_bounds(
        &self,
        b: &MuseLayerBindings,
        rows: u32,
        l: MuseSlotLayout,
    ) -> Result<(), MuseExecError> {
        let mut w = [MuseArgWord { ptr: 0 }; MAX_KERNEL_ARGS];
        set_ptr(&mut w, 0, b.global_near);
        set_ptr(&mut w, 1, b.global_bounds);
        set_ptr(&mut w, 2, b.positions);
        set_u32(&mut w, 3, rows);
        set_u32(&mut w, 4, MUSE_NUM_KV_HEADS);
        set_u32(&mut w, 5, MUSE_KV_CELL_BYTES);
        set_ptr(&mut w, 6, l.near_layer_bytes());
        set_ptr(&mut w, 7, l.bounds_layer_bytes());
        set_ptr(&mut w, 8, l.stride());
        set_ptr(&mut w, 9, b.far_host);
        set_ptr(&mut w, 10, l.far_stride());
        set_ptr(&mut w, 11, l.far_stride() / MUSE_NUM_GLOBAL_LAYERS as u64);
        set_u32(&mut w, 12, b.far_at);
        self.launch_symbol(
            &self.modules.flash_attn2,
            "kv_build_block_bounds_batch_slot_kernel",
            [rows, MUSE_NUM_KV_HEADS, MUSE_NUM_GLOBAL_LAYERS],
            [128, 1, 1],
            0,
            &mut w,
            13,
        )
    }
}

impl<'a> DflashGpuState<'a> {
    /// 활성 슬롯의 실제 BF16 K/V 링 주소와 각 평면의 크기.
    pub fn slot_ring_planes(&self) -> [(u64, u64); 2] {
        [self.layout.ring_k, self.layout.ring_v].map(|off| {
            (self.scratch.as_raw() + off, self.layout.ring_layer_bytes * u64::from(crate::dflash_weights::DFLASH_LAYERS))
        })
    }

    pub fn restore_slot_range(&mut self, range: (i64, i64)) {
        self.reset_session();
        (self.ring_from, self.ring_end) = range;
    }

    /// 검증과 커밋 사이에는 전환하지 않는다. 미완료 탭은 슬롯 경계를 넘지 않는다.
    pub fn swap_slot_ring(&mut self, slot: usize, cache: &mut MuseSlotGraphs<'a>) {
        assert!(slot < self.ring_slots);
        let old = self.ring_slot as u64 * DFLASH_RING_BYTES;
        let next = slot as u64 * DFLASH_RING_BYTES;
        self.layout.ring_k = self.layout.ring_k - old + next;
        self.layout.ring_v = self.layout.ring_v - old + next;
        self.ring_slot = slot;
        let ring = (self.ring_from, self.ring_end);
        self.reset_session();
        (self.ring_from, self.ring_end) = std::mem::replace(&mut cache.ring, ring);
        std::mem::swap(
            &mut self.draft_graphs,
            cache
                .draft
                .get_or_insert_with(|| std::array::from_fn(|_| DflashDraftGraphSlot::new())),
        );
    }
}
