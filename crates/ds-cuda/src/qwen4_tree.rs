//! Qwen4 Phase B — M≤16 확률-최적 트리 검증창(DDTree) + 무손실 상태 커밋.
//!
//! 설계 요점:
//! * **가중치 1회 로드(Weight-Stationary)**: 모든 선형 투영(`*_m16`)은 가중치를 한 번만 읽어 16개 트리 노드를 동시 처리한다.
//! * **DFS 전위 재정렬 + 분기 스냅샷(30층 공유 16 MiB)**: Best-First 16노드 트리를 호스트에서 1 µs 만에 DFS 전위 순서로
//!   재배열해 GDN 재귀가 `parent[m] == m-1` 체인을 레지스터 `srow` 그대로 이어가고, 분기점(최대 깊이-1 ≤ 6 < 8슬롯)만
//!   스냅샷 슬롯을 저장/복원한다.
//! * **롤백 오염 0%**: 검증 중 정규 `gdn_s`, `gdn_ring`, `ple_hist`, `kq/ks/vq/vs`, `idxk/blkk`를 단 1바이트도 수정하지
//!   않는다. `commit_tree16(pos, path, drafter_cstage)`가 수락된 단일 경로 `path[0..k]`만 커밋한다.
//! * **PLE n-gram 정확성**: 각 노드 `m`의 PLE 임베딩은 `prefix[..pos] + path(0→m)` 조상 토큰 열 끝에서 계산한다.

use std::cell::{Cell, RefCell};
use std::time::Instant;

use crate::driver::{CudaEvent, CudaGraphExec, DeviceBuf, PinnedBuf, StreamCaptureMode};
use crate::qwen4_fitq_gpu::packed_nw;
use crate::qwen4_gpu_exec::{
    copy_f32_le, dev_alloc, kargs, KMod, Pend, Qwen4Exec, D, KV_SCALE_BYTES, KV_TOK_BYTES, PIN_RING, PLE_DIM, VOCAB, WIDE,
};
use crate::qwen4_qsa::{QSA_TOPK, QWEN4_QSA_STEM};
use crate::qwen4_verify::{TAP_LAYERS, TAP_STRIDE};
use crate::qwen4_weights::{
    ExpertSet, GpuExact, GpuLinear, LinearKind, Qwen4FullAttn, Qwen4Gdn, Qwen4Hc, Qwen4Layer, Qwen4Mixer,
    QWEN4_NUM_EXPERTS,
};

/// 트리 검증창 최대 노드 수(루트 1 + 드래프트 15).
pub const TM: usize = 16;
const OFF16_PLE: u64 = (TM * D * 4) as u64;
const OFF16_META: u64 = (2 * TM * D * 4) as u64;
/// tree_meta: [0]=pos, [1]=M, [2..18)=par, [18..34)=dep, [34..50)=anc, [50..66)=snap_load, [66..82)=snap_save, [82..96)=pad.
const TMETA_INTS: usize = 96;
const INBUF16_BYTES: usize = 2 * TM * D * 4 + TMETA_INTS * 4;
const GDN_CACHE_ROW: usize = 258;
const SNAP_SLOTS: usize = 8;

/// DFS 전위 정렬된 16노드 검증 트리.
#[derive(Clone, Debug)]
pub struct Tree16 {
    pub m: usize,
    pub tok: [u32; TM],
    pub parent: [i32; TM],
    pub depth: [i32; TM],
    pub anc_mask: [u32; TM],
    pub snap_load: [i32; TM],
    pub snap_save: [i32; TM],
}

impl Tree16 {
    /// GPU `qwen4_dflash2_build_tree16_f32`의 raw 출력 `[64]` i32를 DFS 전위 순서로 재정렬하고
    /// GDN 분기 스냅샷 슬롯(`snap_load`/`snap_save`)을 할당한다.
    pub fn from_raw_bfs(raw: &[i32; 64]) -> Result<Self, String> {
        let mut children: [Vec<usize>; TM] = std::array::from_fn(|_| Vec::new());
        for i in 1..TM {
            let p = raw[16 + i];
            if p < 0 || (p as usize) >= i {
                return Err(format!("잘못된 트리 부모 인덱스: node={i} parent={p}"));
            }
            children[p as usize].push(i);
        }
        // Pre-order DFS 재번호 매김 (높은 확률 자식 우선 순서 유지)
        let mut order = Vec::with_capacity(TM);
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
            order.push(u);
            for &c in children[u].iter().rev() {
                stack.push(c);
            }
        }
        if order.len() != TM {
            return Err(format!("트리 연결성 오류: 방문 노드 {} != {TM}", order.len()));
        }
        let mut old_to_new = [0usize; TM];
        for (new_i, &old_i) in order.iter().enumerate() {
            old_to_new[old_i] = new_i;
        }
        let mut tok = [0u32; TM];
        let mut parent = [-1i32; TM];
        let mut depth = [0i32; TM];
        let mut anc_mask = [0u32; TM];
        for (new_i, &old_i) in order.iter().enumerate() {
            tok[new_i] = raw[old_i] as u32;
            if new_i == 0 {
                parent[0] = -1;
                depth[0] = 0;
                anc_mask[0] = 1u32;
            } else {
                let old_p = raw[16 + old_i] as usize;
                let np = old_to_new[old_p];
                debug_assert!(np < new_i);
                parent[new_i] = np as i32;
                depth[new_i] = depth[np] + 1;
                anc_mask[new_i] = anc_mask[np] | (1u32 << new_i);
            }
        }
        Self::build_with_snaps(TM, tok, parent, depth, anc_mask)
    }

    /// 테스트·직선 체인 대조용 임의 M(1..=16) 선형 트리.
    pub fn linear(tokens: &[u32]) -> Result<Self, String> {
        let m = tokens.len();
        if m == 0 || m > TM {
            return Err(format!("선형 트리 크기 오류: {m}"));
        }
        let mut tok = [0u32; TM];
        let mut parent = [-1i32; TM];
        let mut depth = [0i32; TM];
        let mut anc_mask = [0u32; TM];
        for i in 0..m {
            tok[i] = tokens[i];
            parent[i] = if i == 0 { -1 } else { (i - 1) as i32 };
            depth[i] = i as i32;
            anc_mask[i] = (1u32 << (i + 1)) - 1;
        }
        Self::build_with_snaps(m, tok, parent, depth, anc_mask)
    }

    fn build_with_snaps(
        m: usize,
        tok: [u32; TM],
        parent: [i32; TM],
        depth: [i32; TM],
        anc_mask: [u32; TM],
    ) -> Result<Self, String> {
        let mut rem_child = [0usize; TM];
        for i in 1..m {
            let p = parent[i] as usize;
            rem_child[p] += 1;
        }
        let mut free_slots: Vec<i32> = (0..SNAP_SLOTS as i32).rev().collect();
        let mut node_slot = [-1i32; TM];
        let mut snap_load = [-1i32; TM];
        let mut snap_save = [-1i32; TM];
        for i in 0..m {
            if i == 0 {
                snap_load[0] = -2; // 원본 S에서 로드
            } else {
                let p = parent[i] as usize;
                if p == i - 1 {
                    snap_load[i] = -1; // 직전 srow 그대로 이어감
                } else {
                    let sl = node_slot[p];
                    if sl < 0 {
                        return Err(format!("GDN 스냅샷 슬롯 누락: node={i} parent={p}"));
                    }
                    snap_load[i] = sl;
                }
                rem_child[p] -= 1;
                if rem_child[p] == 0 && node_slot[p] >= 0 {
                    free_slots.push(node_slot[p]);
                    node_slot[p] = -1;
                }
            }
            if rem_child[i] >= 2 {
                let sl = free_slots
                    .pop()
                    .ok_or_else(|| format!("GDN 스냅샷 {SNAP_SLOTS}슬롯 초과(node={i})"))?;
                node_slot[i] = sl;
                snap_save[i] = sl;
            }
        }
        Ok(Self { m, tok, parent, depth, anc_mask, snap_load, snap_save })
    }

    /// 노드 `cur`의 직접 자식 중 토큰 ID가 `want`인 노드 인덱스를 찾는다.
    #[inline]
    pub fn find_child(&self, cur: usize, want: u32) -> Option<usize> {
        let c = cur as i32;
        for i in (cur + 1)..self.m {
            if self.parent[i] == c && self.tok[i] == want {
                return Some(i);
            }
        }
        None
    }

    /// 루트(0)에서 `node`까지의 경로 노드 인덱스 목록을 반환한다.
    pub fn path_to(&self, node: usize) -> Vec<usize> {
        let mut rev = Vec::with_capacity(8);
        let mut cur = node as i32;
        while cur >= 0 {
            rev.push(cur as usize);
            cur = self.parent[cur as usize];
        }
        rev.reverse();
        rev
    }
}

/// 트리 검증창(M=16) 전용 디바이스 버퍼 묶음.
pub(crate) struct Bufs16 {
    res: u64,
    xn: u64,
    xr: u64,
    inj_a: u64,
    inj_m: u64,
    lo: u64,
    lo2: u64,
    gate_rot: u64,
    blk_in: u64,
    xrot: u64,
    qkv: u64,
    zbuf: u64,
    gated: u64,
    gated_rot: u64,
    mixer_rot: u64,
    blk_attn: u64,
    kraw: u64,
    vraw: u64,
    qrot: u64,
    qbuf: u64,
    gbuf: u64,
    attn_out: u64,
    attn_rot: u64,
    router_logits: u64,
    top_ids: u64,
    top_w: u64,
    sg: u64,
    uids: u64,
    umask: u64,
    n_uniq: u64,
    y_gu: u64,
    xdn: u64,
    y_dn: u64,
    sh_h: u64,
    y_sh: u64,
    blk_moe: u64,
    emb_rot: u64,
    key_rot: u64,
    val_rot: u64,
    ple_gated: u64,
    ple_tmp: u64,
    hfin: u64,
    hrot: u64,
    pub(crate) logits: u64,
    part_val: u64,
    part_idx: u64,
    next_tok: u64,
    inbuf: u64,
    pmeta: u64,
    taps: u64,
    gdn_cache: u64,
    gdn_raw_tree: u64,
    gdn_s_snap: u64,
    p8_part: u64,
    /// FullAttn 10층 임시 16행 KV 스크래치(검증 중 정규 KV 무오염).
    tmp_kq: u64,
    tmp_ks: u64,
    tmp_vq: u64,
    tmp_vs: u64,
    /// QSA 16행 스크래치 + 10층 임시 원시 키 + k_norm 포인터 테이블.
    qsa_idx_proj: u64,
    qsa_qidx: u64,
    qsa_scores_f16: u64,
    qsa_sel: u64,
    qsa_tmp_idxk: u64,
    qsa_knorm_ptrs: u64,
    qsa_ml: u64,
    qsa_acc: u64,
    qsa_stride: usize,
}

pub(crate) struct TreeState<'d> {
    pub(crate) b: Bufs16,
    _keep: Vec<DeviceBuf<'d>>,
    /// `self.qsa`가 비활성(`max_ctx ≤ 2051`)일 때도 트리 어텐션 커널을 호출할 수 있도록 보관한다.
    qsa_k_fallback: Option<KMod<'d>>,
    graph: RefCell<Option<CudaGraphExec<'d>>>,
    pinned: RefCell<Vec<PinnedBuf<'d>>>,
    pin_events: Vec<CudaEvent<'d>>,
    pin_ring: Cell<usize>,
    pin_used: Vec<Cell<bool>>,
    pinned_out: RefCell<PinnedBuf<'d>>,
    pinned_pmeta: RefCell<PinnedBuf<'d>>,
    n_gdn: usize,
    n_attn: usize,
    pub(crate) total_bytes: usize,
}

fn s(e: impl ToString) -> String {
    e.to_string()
}

impl<'d> TreeState<'d> {
    pub(crate) fn new(ex: &Qwen4Exec<'d>) -> Result<Self, String> {
        let drv = ex.drv;
        let ng = ex.gdn_index.iter().flatten().count();
        let na = ex.attn_index.iter().flatten().count();
        let kvb = if ex.cfg.kv_fp16 { 2 } else { 1 };
        let qsa_stride = ex.qsa.as_ref().map_or(8, |q| q.stride());
        let mut keep = Vec::new();
        let mut total_bytes = 0usize;
        let mut a = |bytes: usize| -> Result<u64, String> {
            let sz = bytes.max(16);
            total_bytes += sz;
            dev_alloc(drv, &mut keep, sz)
        };
        let f = |n: usize| n * 4 * TM;
        let qsa_knorm_ptrs = a(na * 8)?;
        let mut kptrs = Vec::with_capacity(na * 8);
        for ly in &ex.w.layers {
            if let Qwen4Mixer::Full(fa) = &ly.mixer {
                kptrs.extend_from_slice(&fa.index_k_layernorm.ptr.to_le_bytes());
            }
        }
        drv.memcpy_h2d_async_at(qsa_knorm_ptrs, &kptrs, &ex.stream).map_err(s)?;
        ex.stream.synchronize().map_err(s)?;
        let qsa_k_fallback = if ex.qsa.is_none() {
            Some(KMod::load(drv, QWEN4_QSA_STEM)?)
        } else {
            None
        };
        let b = Bufs16 {
            res: a(f(WIDE))?,
            xn: a(f(WIDE))?,
            xr: a(f(WIDE))?,
            inj_a: a(f(4))?,
            inj_m: a(f(4))?,
            lo: a(f(256))?,
            lo2: a(f(256))?,
            gate_rot: a(f(WIDE))?,
            blk_in: a(f(D))?,
            xrot: a(f(D))?,
            qkv: a(f(WIDE))?,
            zbuf: a(f(4096))?,
            gated: a(f(4096))?,
            gated_rot: a(f(4096))?,
            mixer_rot: a(f(D))?,
            blk_attn: a(f(D))?,
            kraw: a(f(512))?,
            vraw: a(f(512))?,
            qrot: a(f(WIDE))?,
            qbuf: a(f(4096))?,
            gbuf: a(f(4096))?,
            attn_out: a(f(4096))?,
            attn_rot: a(f(4096))?,
            router_logits: a(f(QWEN4_NUM_EXPERTS))?,
            top_ids: a(f(8))?,
            top_w: a(f(8))?,
            sg: a(f(1))?,
            uids: a(TM * 8 * 4)?,
            umask: a(TM * 8 * 4)?,
            n_uniq: a(16)?,
            y_gu: a(f(8 * 1024))?,
            xdn: a(f(8 * 512))?,
            y_dn: a(f(8 * 2048))?,
            sh_h: a(f(512))?,
            y_sh: a(f(D))?,
            blk_moe: a(f(D))?,
            emb_rot: a(f(PLE_DIM))?,
            key_rot: a(f(WIDE))?,
            val_rot: a(f(D))?,
            ple_gated: a(f(WIDE))?,
            ple_tmp: a(f(WIDE))?,
            hfin: a(f(D))?,
            hrot: a(f(D))?,
            logits: a(f(VOCAB))?,
            part_val: a(f(256))?,
            part_idx: a(f(256))?,
            next_tok: a(f(1))?,
            inbuf: a(INBUF16_BYTES)?,
            pmeta: a(64)?,
            taps: a(f(TAP_STRIDE))?,
            gdn_cache: a(ng * TM * 32 * GDN_CACHE_ROW * 4)?,
            gdn_raw_tree: a(ng * TM * WIDE * 4)?,
            gdn_s_snap: a(SNAP_SLOTS * 32 * 16384 * 4)?,
            p8_part: a(8 * TM * 256 * 4)?,
            tmp_kq: a(na * TM * KV_TOK_BYTES * kvb)?,
            tmp_ks: a(na * TM * KV_SCALE_BYTES)?,
            tmp_vq: a(na * TM * KV_TOK_BYTES * kvb)?,
            tmp_vs: a(na * TM * KV_SCALE_BYTES)?,
            qsa_idx_proj: a(TM * 640 * 4)?,
            qsa_qidx: a(TM * 512 * 4)?,
            qsa_scores_f16: a(TM * qsa_stride * 2)?,
            qsa_sel: a(TM * QSA_TOPK * 4)?,
            qsa_tmp_idxk: a(na * TM * 128 * 4)?,
            qsa_knorm_ptrs,
            qsa_ml: a(TM * 16 * 8 * 2 * 4)?,
            qsa_acc: a(TM * 16 * 8 * 256 * 4)?,
            qsa_stride,
        };
        let mut pinned = Vec::new();
        let mut pin_events = Vec::new();
        for _ in 0..PIN_RING {
            pinned.push(drv.mem_host_alloc(INBUF16_BYTES).map_err(s)?);
            pin_events.push(drv.event_create(0).map_err(s)?);
        }
        let pinned_out = drv.mem_host_alloc(4 * TM).map_err(s)?;
        let pinned_pmeta = drv.mem_host_alloc(64).map_err(s)?;
        Ok(Self {
            b,
            _keep: keep,
            qsa_k_fallback,
            graph: RefCell::new(None),
            pinned: RefCell::new(pinned),
            pin_events,
            pin_ring: Cell::new(0),
            pin_used: (0..PIN_RING).map(|_| Cell::new(false)).collect(),
            pinned_out: RefCell::new(pinned_out),
            pinned_pmeta: RefCell::new(pinned_pmeta),
            n_gdn: ng,
            n_attn: na,
            total_bytes,
        })
    }

    pub(crate) fn clear_graphs(&self) {
        *self.graph.borrow_mut() = None;
    }

    fn tap_ptr(&self, taps_on: bool, layer: usize) -> u64 {
        if !taps_on {
            return 0;
        }
        match TAP_LAYERS.iter().position(|&t| t + 1 == layer) {
            Some(k) => self.b.taps + (k * D * 4) as u64,
            None => 0,
        }
    }
}

impl<'d> Qwen4Exec<'d> {
    fn ensure_tree16(&self) -> Result<(), String> {
        if self.fq2.is_some() { return Err("FITQ2는 M=8 검증창을 사용하세요".into()); }
        if self.far_on() { return Err("트리 검증창은 Far Pinned RAM KV 미지원(Near 전용)".into()); }
        if self.t16.borrow().is_none() {
            let st = TreeState::new(self)?;
            *self.t16.borrow_mut() = Some(st);
        }
        Ok(())
    }

    /// 트리 검증창이 할당한 추가 VRAM(바이트, 미초기화면 0).
    pub fn tree16_bytes(&self) -> usize {
        self.t16.borrow().as_ref().map_or(0, |t| t.total_bytes)
    }

    fn gemv_lin_m16_on(
        &self,
        st: &crate::driver::CudaStream<'d>,
        ts: &TreeState<'d>,
        x: u64,
        l: &GpuLinear,
        y: u64,
    ) -> Result<(), String> {
        let m = TM;
        match l.kind {
            LinearKind::Packed(tier) => {
                let nw = packed_nw(l.n, l.k);
                if nw != 8 && nw != 16 {
                    return Err(format!("M=16 packed GEMV는 NW 8/16만 지원(N={}, K={}, NW={nw})", l.n, l.k));
                }
                let name = self.nm(format!("qwen4_fitq_gemv_{}_w{nw}_m16", tier.code()));
                let (n, k, mi, unit) = (l.n as i32, l.k as i32, m as i32, l.unit);
                let (data, s_row) = (l.data, l.s_row);
                let mut p = kargs![x, data, s_row, y, n, k, mi, unit];
                unsafe { self.fit.launch(name, [(l.n / 16) as u32, 1, 1], (nw * 32) as u32, 0, st, &mut p) }
            }
            LinearKind::Plain8 => {
                let (n, k) = (l.n, l.k);
                let (ni, ki, mi) = (n as i32, k as i32, m as i32);
                let (data, s_row) = (l.data, l.s_row);
                if n == 256 && k % 8192 == 0 {
                    let part = ts.b.p8_part;
                    let mut p = kargs![x, data, s_row, part, ni, ki, mi];
                    unsafe {
                        self.fit.launch(
                            "qwen4_fitq_gemv_plain8_tc_t2k4_s128_split_m16",
                            [(n / 32) as u32, 8, 1],
                            256,
                            0,
                            st,
                            &mut p,
                        )?
                    };
                    let ks = 8i32;
                    let mut p = kargs![part, s_row, y, ni, mi, ks];
                    return unsafe {
                        self.fit.launch("qwen4_fitq_plain8_splitk_reduce_m8", [m as u32, 1, 1], 256, 0, st, &mut p)
                    };
                }
                let (name, grid) = if k <= 512 {
                    ("qwen4_fitq_gemv_plain8_tc_t4k1_s256_m16", n.div_ceil(64))
                } else if n <= 2048 {
                    ("qwen4_fitq_gemv_plain8_tc_t1k4_s128_m16", n / 16)
                } else {
                    ("qwen4_fitq_gemv_plain8_tc_t4k1_s512_m16", n.div_ceil(64))
                };
                let mut p = kargs![x, data, s_row, y, ni, ki, mi];
                unsafe { self.fit.launch(name, [grid as u32, 1, 1], 128, 0, st, &mut p) }
            }
        }
    }

    fn gemv_bf16_m16(
        &self,
        st: &crate::driver::CudaStream<'d>,
        x: u64,
        w: &GpuExact,
        y: u64,
    ) -> Result<(), String> {
        let (n, k) = (w.shape[0], w.shape[1]);
        let nw = if n <= 512 && k >= 2048 { 16usize } else { 4 };
        let name = self.nm(format!("qwen4_gemv_bf16_tc_m16_w{nw}"));
        let (ni, ki, mi, wp) = (n as i32, k as i32, TM as i32, w.ptr);
        let mut p = kargs![x, wp, y, ni, ki, mi];
        unsafe { self.fit.launch(name, [(n / 16) as u32, 1, 1], (nw * 32) as u32, 0, st, &mut p) }
    }

    fn hc_mix_t16(
        &self,
        ts: &TreeState<'d>,
        hc: &Qwen4Hc,
        pend: Option<Pend>,
        inj_out: u64,
        rot_sign: u64,
        tap: u64,
    ) -> Result<(), String> {
        let v = &ts.b;
        let (pb, pi, po) = pend.map_or((0, 0, 0), |p| (p.blk, p.inj, p.osign));
        let (res, hcn, sg, xn, xr) = (v.res, hc.hc_norm.ptr, hc.down.sign_in, v.xn, v.xr);
        let mut p = kargs![res, pb, pi, po, hcn, sg, xn, xr];
        unsafe { self.lay.launch("qwen4_hc_norm_rht_m8_f32", [1, TM as u32, 1], 512, 0, &self.stream, &mut p)? };
        self.ev_fork.record(&self.stream).map_err(s)?;
        self.side.wait_event(&self.ev_fork).map_err(s)?;
        {
            let (injw, mi) = (hc.block_inject.ptr, TM as i32);
            let mut p = kargs![xn, injw, inj_out, mi];
            unsafe { self.lay.launch("qwen4_hc_inject_m16_f32", [4, 1, 1], 512, 0, &self.side, &mut p)? };
        }
        self.ev_join.record(&self.side).map_err(s)?;
        if matches!(hc.down.kind, LinearKind::Plain8) && hc.down.n == 256 && hc.down.k % 8192 == 0 {
            let part = v.p8_part;
            let (ni, ki, mi) = (hc.down.n as i32, hc.down.k as i32, TM as i32);
            let (data, s_row) = (hc.down.data, hc.down.s_row);
            let mut p = kargs![xr, data, s_row, part, ni, ki, mi];
            unsafe {
                self.fit.launch(
                    "qwen4_fitq_gemv_plain8_tc_t2k4_s128_split_m16",
                    [(hc.down.n / 32) as u32, 8, 1],
                    256,
                    0,
                    &self.stream,
                    &mut p,
                )?
            };
            let (osg, isg, lo2, ks) = (hc.down.out_signs, hc.up.sign_in, v.lo2, 8i32);
            let mut p = kargs![part, s_row, osg, isg, lo2, mi, ks];
            unsafe { self.lay.launch("qwen4_hc_down_reduce_mid_f32", [1, TM as u32, 1], 64, 0, &self.stream, &mut p)? };
        } else {
            self.gemv_lin_m16_on(&self.stream, ts, v.xr, &hc.down, v.lo)?;
            let (lo, osg, isg, lo2) = (v.lo, hc.down.out_signs, hc.up.sign_in, v.lo2);
            let mut p = kargs![lo, osg, isg, lo2];
            unsafe { self.lay.launch("qwen4_hc_mid_f32", [1, TM as u32, 1], 64, 0, &self.stream, &mut p)? };
        }
        self.gemv_lin_m16_on(&self.stream, ts, v.lo2, &hc.up, v.gate_rot)?;
        let (gr, uo, xn2, bi, xo) = (v.gate_rot, hc.up.out_signs, v.xn, v.blk_in, v.xrot);
        let mut p = kargs![gr, uo, xn2, rot_sign, bi, xo, tap];
        unsafe { self.lay.launch("qwen4_hc_mix_out_f32", [1, TM as u32, 1], 1024, 0, &self.stream, &mut p)? };
        self.stream.wait_event(&self.ev_join).map_err(s)
    }

    fn gdn_t16(&self, ts: &TreeState<'d>, l: usize, g: &Qwen4Gdn) -> Result<u64, String> {
        let v = &ts.b;
        let gi = self.gdn_index[l].ok_or("GDN 인덱스")?;
        self.ev_fork.record(&self.stream).map_err(s)?;
        self.side.wait_event(&self.ev_fork).map_err(s)?;
        self.gemv_lin_m16_on(&self.side, ts, v.xrot, &g.in_proj_z, v.zbuf)?;
        self.ev_join.record(&self.side).map_err(s)?;
        self.gemv_lin_m16_on(&self.stream, ts, v.xrot, &g.in_proj_qkv, v.qkv)?;
        self.stream.wait_event(&self.ev_join).map_err(s)?;
        let (qkv, z, x, qo, zo) = (v.qkv, v.zbuf, v.blk_in, g.in_proj_qkv.out_signs, g.in_proj_z.out_signs);
        let (wa, wb, cw, al, dt, nw) = (
            g.in_proj_a.ptr,
            g.in_proj_b.ptr,
            g.conv1d.ptr,
            g.a_log.ptr,
            g.dt_bias.ptr,
            g.norm.ptr,
        );
        let ring = self.sp().gdn_ring + (gi * 16 * WIDE * 4) as u64;
        let raw_tree = v.gdn_raw_tree + (gi * TM * WIDE * 4) as u64;
        let sst = self.sp().gdn_s + (gi * 32 * 16384 * 4) as u64;
        let snap = v.gdn_s_snap;
        let tmeta = v.inbuf + OFF16_META;
        let cache = v.gdn_cache + (gi * TM * 32 * GDN_CACHE_ROW * 4) as u64;
        let (q_tmp, z_tmp, so_buf, grot) = (v.attn_rot, v.attn_out, v.gated, v.gated_rot);
        let mi = TM as i32;
        {
            let mut p = kargs![qkv, z, x, qo, zo, wa, wb, cw, al, dt, ring, raw_tree, tmeta, q_tmp, z_tmp, cache, mi];
            unsafe { self.lay.launch("qwen4_gdn_verify_prep_tree_f32", [32, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        {
            let mut p = kargs![sst, snap, q_tmp, cache, tmeta, so_buf, mi];
            unsafe { self.lay.launch("qwen4_gdn_verify_rec_tree_f32", [32, 8, 1], 32, 0, &self.stream, &mut p)? };
        }
        {
            let out_sign = g.out_proj.sign_in;
            let mut p = kargs![so_buf, z_tmp, nw, out_sign, grot];
            unsafe { self.lay.launch("qwen4_gdn_gate_rot_f32", [2, TM as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        self.gemv_lin_m16_on(&self.stream, ts, v.gated_rot, &g.out_proj, v.mixer_rot)?;
        Ok(g.out_proj.out_signs)
    }

    fn full_attn_t16(&self, ts: &TreeState<'d>, l: usize, a: &Qwen4FullAttn) -> Result<u64, String> {
        let v = &ts.b;
        let ai = self.attn_index[l].ok_or("Attn 인덱스")?;
        let ctx = self.cfg.max_ctx;
        let qk_mod = self
            .qsa
            .as_ref()
            .map(|q| &q.k)
            .or(ts.qsa_k_fallback.as_ref())
            .ok_or("QSA 커널 모듈 없음")?;
        // q_proj(main) ∥ k_proj + v_proj + index_qk_proj(side) 병렬 실행
        self.ev_fork.record(&self.stream).map_err(s)?;
        self.side.wait_event(&self.ev_fork).map_err(s)?;
        self.gemv_bf16_m16(&self.side, v.blk_in, &a.k_proj, v.kraw)?;
        self.gemv_bf16_m16(&self.side, v.blk_in, &a.v_proj, v.vraw)?;
        if self.qsa.is_some() {
            self.gemv_bf16_m16(&self.side, v.blk_in, &a.index_qk_proj, v.qsa_idx_proj)?;
        }
        self.ev_join.record(&self.side).map_err(s)?;
        self.gemv_lin_m16_on(&self.stream, ts, v.xrot, &a.q_proj, v.qrot)?;
        self.stream.wait_event(&self.ev_join).map_err(s)?;
        let tmeta = v.inbuf + OFF16_META;
        let kvb = if self.cfg.kv_fp16 { 2 } else { 1 };
        let kvm = if self.cfg.kv_fp16 { 1i32 } else { 0i32 };
        let tkvo = (ai * TM * KV_TOK_BYTES * kvb) as u64;
        let tso = (ai * TM * KV_SCALE_BYTES) as u64;
        let (tkq, tks, tvq, tvs) = (v.tmp_kq + tkvo, v.tmp_ks + tso, v.tmp_vq + tkvo, v.tmp_vs + tso);
        {
            let (qr, qo, kr, vr, qn, kn, qb, gb) =
                (v.qrot, a.q_proj.out_signs, v.kraw, v.vraw, a.q_norm.ptr, a.k_norm.ptr, v.qbuf, v.gbuf);
            let mut p = kargs![qr, qo, kr, vr, qn, kn, tmeta, qb, gb, tkq, tks, tvq, tvs, kvm];
            unsafe { self.lay.launch("qwen4_attn_prep_kv_tree_f32", [18, TM as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        if self.qsa.is_some() {
            let (ip, qn, qi, tik) = (
                v.qsa_idx_proj,
                a.index_q_layernorm.ptr,
                v.qsa_qidx,
                v.qsa_tmp_idxk + (ai * TM * 128 * 4) as u64,
            );
            let mut p = kargs![ip, qn, tmeta, qi, tik];
            unsafe { qk_mod.launch("qwen4_qsa_prep_tree_f32", [5, TM as u32, 1], 128, 0, &self.stream, &mut p)? };
            let bk = self.sp().blkk + (ai * v.qsa_stride * 128 * 2) as u64;
            let (sc, stride) = (v.qsa_scores_f16, v.qsa_stride as i32);
            let gx = (ctx / 4).div_ceil(64).min(128).max(1) as u32;
            let mut p = kargs![qi, bk, tmeta, sc, stride];
            unsafe { qk_mod.launch("qwen4_qsa_score_tree_f16", [gx, TM as u32, 1], 256, 0, &self.stream, &mut p)? };
            let sel = v.qsa_sel;
            let mut p = kargs![sc, tmeta, sel, stride];
            unsafe { qk_mod.launch("qwen4_qsa_select_tree_f16", [TM as u32, 1, 1], 1024, 0, &self.stream, &mut p)? };
        }
        let kvo = (ai * ctx * KV_TOK_BYTES * kvb) as u64;
        let (kq, vq) = (self.sp().kq + kvo, self.sp().vq + kvo);
        let (qi, gi_, out, sel, pml, pacc) = (v.qbuf, v.gbuf, v.attn_out, v.qsa_sel, v.qsa_ml, v.qsa_acc);
        if self.cfg.kv_fp16 {
            let mut p = kargs![qi, kq, vq, tkq, tvq, tmeta, sel, pml, pacc];
            unsafe { qk_mod.launch("qwen4_attn_qsa_gqa_f16_tc_tree_part", [2, TM as u32, 8], 128, 0, &self.stream, &mut p)? };
        } else {
            let so = (ai * ctx * KV_SCALE_BYTES) as u64;
            let (ks, vs) = (self.sp().ks + so, self.sp().vs + so);
            let mut p = kargs![qi, kq, ks, vq, vs, tkq, tks, tvq, tvs, tmeta, sel, pml, pacc];
            unsafe { qk_mod.launch("qwen4_attn_qsa_gqa_i8_tc_tree_part", [2, TM as u32, 8], 128, 0, &self.stream, &mut p)? };
        }
        {
            let mut p = kargs![pml, pacc, gi_, out];
            unsafe { qk_mod.launch("qwen4_attn_qsa_gqa_merge_f32", [16, TM as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        {
            let (x, sg, y) = (v.attn_out, a.o_proj.sign_in, v.attn_rot);
            let mut p = kargs![x, sg, y];
            unsafe { self.lay.launch("qwen4_rot_in2048_f32", [2, TM as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        self.gemv_lin_m16_on(&self.stream, ts, v.attn_rot, &a.o_proj, v.mixer_rot)?;
        Ok(a.o_proj.out_signs)
    }

    fn moe_gemv_t16(
        &self,
        ts: &TreeState<'d>,
        name_prefix: &str,
        nw: usize,
        x: u64,
        set: &ExpertSet,
        y: u64,
    ) -> Result<(), String> {
        let v = &ts.b;
        let (ts_, tr, tt, tu) = (set.streams_table(), set.s_row_table(), set.tier_table(), set.unit_table());
        let (uids, umask, nu, ids) = (v.uids, v.umask, v.n_uniq, v.top_ids);
        let (n, k) = (set.n as i32, set.k as i32);
        let mut p = kargs![x, ts_, tr, tt, tu, uids, umask, nu, ids, y, n, k];
        let nm = self.nm(format!("{name_prefix}_m16_w{nw}"));
        unsafe { self.fit.launch(nm, [(set.n / 32) as u32, (TM * 8) as u32, 1], (nw * 32) as u32, 0, &self.stream, &mut p) }
    }

    fn moe_t16(&self, ts: &TreeState<'d>, ly: &Qwen4Layer) -> Result<(), String> {
        let v = &ts.b;
        let mlp = &ly.mlp;
        let mi = TM as i32;
        self.ev_fork.record(&self.stream).map_err(s)?;
        self.side.wait_event(&self.ev_fork).map_err(s)?;
        {
            let (x, wg, wu, sh) = (v.blk_in, mlp.shared_gate_proj.ptr, mlp.shared_up_proj.ptr, v.sh_h);
            let mut p = kargs![x, wg, wu, sh, mi];
            unsafe { self.fit.launch("qwen4_shared_gu_swiglu_tc_bf16_m16", [32, 1, 1], 128, 0, &self.side, &mut p)? };
        }
        self.gemv_bf16_m16(&self.side, v.sh_h, &mlp.shared_down_proj, v.y_sh)?;
        self.ev_join.record(&self.side).map_err(s)?;
        {
            let (x, wr, wsg, lg, ids, tw, sg) =
                (v.blk_in, mlp.gate.ptr, mlp.shared_expert_gate.ptr, v.router_logits, v.top_ids, v.top_w, v.sg);
            let (uids, umask, nu) = (v.uids, v.umask, v.n_uniq);
            let (ni, ki) = (256i32, 2048i32);
            let mut p = kargs![x, wr, lg, ni, ki, mi];
            unsafe { self.fit.launch("qwen4_gemv_bf16_tc_m16_w16", [16, 1, 1], 512, 0, &self.stream, &mut p)? };
            let mut p = kargs![x, wsg, lg, ids, tw, sg, uids, umask, nu, mi];
            unsafe { self.fit.launch("qwen4_moe_router_top8_m16_f32", [1, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        let gu = &mlp.gate_up;
        let dn = &mlp.down;
        self.moe_gemv_t16(ts, "qwen4_moe_gemv_tc_gu", self.cfg.gu_nw, v.xrot, gu, v.y_gu)?;
        {
            let (ygu, ids, osg, dsin, xdn) = (v.y_gu, v.top_ids, gu.out_signs_table(), dn.sign_in_table(), v.xdn);
            let mut p = kargs![ygu, ids, osg, dsin, xdn];
            unsafe { self.fit.launch("qwen4_moe_swiglu_rht_f32", [8, TM as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        self.moe_gemv_t16(ts, "qwen4_moe_gemv_tc_dn", self.cfg.dn_nw, v.xdn, dn, v.y_dn)?;
        self.stream.wait_event(&self.ev_join).map_err(s)?;
        let (ydn, ids, tw, dos, ysh, sg, bo) = (v.y_dn, v.top_ids, v.top_w, dn.out_signs_table(), v.y_sh, v.sg, v.blk_moe);
        let mut p = kargs![ydn, ids, tw, dos, ysh, sg, bo];
        unsafe { self.fit.launch("qwen4_moe_down_reduce_f32", [16, TM as u32, 1], 256, 0, &self.stream, &mut p) }
    }

    fn ple_t16(&self, ts: &TreeState<'d>) -> Result<(), String> {
        let v = &ts.b;
        let p = self.w.ple.as_ref().ok_or("PLE 없음")?;
        {
            let (x, sg, y) = (v.inbuf + OFF16_PLE, p.key_proj.sign_in, v.emb_rot);
            let mut a = kargs![x, sg, y];
            unsafe { self.lay.launch("qwen4_rot_in2048_f32", [(PLE_DIM / 2048) as u32, TM as u32, 1], 256, 0, &self.stream, &mut a)? };
        }
        self.ev_fork.record(&self.stream).map_err(s)?;
        self.side.wait_event(&self.ev_fork).map_err(s)?;
        self.gemv_lin_m16_on(&self.side, ts, v.emb_rot, &p.value_proj, v.val_rot)?;
        self.ev_join.record(&self.side).map_err(s)?;
        self.gemv_lin_m16_on(&self.stream, ts, v.emb_rot, &p.key_proj, v.key_rot)?;
        self.stream.wait_event(&self.ev_join).map_err(s)?;
        let (res, kr, vr, ko, vo) = (v.res, v.key_rot, v.val_rot, p.key_proj.out_signs, p.value_proj.out_signs);
        let (nk, nq, nc, cw, hist, ptmp, tmeta, gs) = (
            p.norm_key.ptr,
            p.norm_query.ptr,
            p.norm_conv.ptr,
            p.conv1d.ptr,
            self.sp().ple_hist,
            v.ple_tmp,
            v.inbuf + OFF16_META,
            v.ple_gated,
        );
        for mode in [1i32, 2i32] {
            let mut a = kargs![res, kr, vr, ko, vo, nk, nq, nc, cw, hist, ptmp, tmeta, gs, mode];
            unsafe { self.lay.launch("qwen4_ple_fused_tree_f32", [1, TM as u32, 1], 1024, 0, &self.stream, &mut a)? };
        }
        Ok(())
    }

    fn head_t16(&self, ts: &TreeState<'d>, pend: Option<Pend>) -> Result<(), String> {
        let v = &ts.b;
        let fm = &self.w.final_mixer;
        let lm = &self.w.lm_head;
        let (pb, pi, po) = pend.map_or((0, 0, 0), |p| (p.blk, p.inj, p.osign));
        let (res, hcn, zero, xn, xr) = (v.res, fm.hc_norm.ptr, 0u64, v.xn, v.xr);
        let mut p = kargs![res, pb, pi, po, hcn, zero, xn, xr];
        unsafe { self.lay.launch("qwen4_hc_norm_rht_m8_f32", [1, TM as u32, 1], 512, 0, &self.stream, &mut p)? };
        self.gemv_bf16_m16(&self.stream, v.xn, &fm.down, v.lo)?;
        let (lo, lo2) = (v.lo, v.lo2);
        let mut p = kargs![lo, zero, zero, lo2];
        unsafe { self.lay.launch("qwen4_hc_mid_f32", [1, TM as u32, 1], 64, 0, &self.stream, &mut p)? };
        self.gemv_bf16_m16(&self.stream, v.lo2, &fm.up, v.gate_rot)?;
        let (gr, xn2, hf, hr, lsg) = (v.gate_rot, v.xn, v.hfin, v.hrot, lm.sign_in);
        let mut p = kargs![gr, zero, xn2, lsg, hf, hr, zero];
        unsafe { self.lay.launch("qwen4_hc_mix_out_f32", [1, TM as u32, 1], 1024, 0, &self.stream, &mut p)? };
        self.gemv_lin_m16_on(&self.stream, ts, v.hrot, lm, v.logits)?;
        let alpha = self.alpha.get();
        if alpha != 0.0 {
            let kg = self.w.ko_gate.as_ref().ok_or("ko_gate_rank1.bin 없음")?;
            let (h, vv, u, lg, hid, voc, rk) =
                (v.hfin, kg.v.as_raw(), kg.u.as_raw(), v.logits, kg.hidden as i32, kg.vocab as i32, kg.rank as i32);
            let mut p = kargs![h, vv, u, lg, hid, voc, rk, alpha];
            unsafe {
                self.fit.launch(
                    "qwen4_apply_ko_gate_f32",
                    [VOCAB.div_ceil(256) as u32, TM as u32, 1],
                    256,
                    0,
                    &self.stream,
                    &mut p,
                )?
            };
        }
        let (lg, pv, pidx, nt, n) = (v.logits, v.part_val, v.part_idx, v.next_tok, VOCAB as i32);
        let mut p = kargs![lg, n, pv, pidx];
        unsafe { self.lay.launch("qwen4_argmax_part_f32", [256, TM as u32, 1], 256, 0, &self.stream, &mut p)? };
        let mut p = kargs![pv, pidx, nt];
        unsafe { self.lay.launch("qwen4_argmax_final_f32", [TM as u32, 1, 1], 256, 0, &self.stream, &mut p) }
    }

    fn enqueue_t16(&self, ts: &TreeState<'d>) -> Result<(), String> {
        let v = &ts.b;
        let taps_on = self.v8.taps_enabled();
        {
            let (emb, res) = (v.inbuf, v.res);
            let mut p = kargs![emb, res];
            unsafe { self.lay.launch("qwen4_embed_init_m_f32", [32, TM as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        let mut pend: Option<Pend> = None;
        for (l, ly) in self.w.layers.iter().enumerate() {
            if l == 1 {
                if let Some(p) = pend.take() {
                    let (blk, inj) = if p.osign != 0 {
                        let (ni, mi, roti, scale) = (D as i32, TM as i32, 128i32, 1.0f32 / (128.0f32).sqrt());
                        let (px, psg, py) = (p.blk, p.osign, v.blk_attn);
                        let mut a = kargs![px, psg, py, ni, mi, roti, scale];
                        let warps = TM * (D / 128);
                        unsafe { self.fit.launch("qwen4_rht_out_f32", [warps.div_ceil(4) as u32, 1, 1], 128, 0, &self.stream, &mut a)? };
                        (v.blk_attn, p.inj)
                    } else {
                        (p.blk, p.inj)
                    };
                    let res = v.res;
                    let mut a = kargs![res, blk, inj];
                    unsafe { self.lay.launch("qwen4_hc_combine_f32", [32, TM as u32, 1], 256, 0, &self.stream, &mut a)? };
                }
                self.ple_t16(ts)?;
            }
            let rot_sign = match &ly.mixer {
                Qwen4Mixer::Gdn(g) => g.in_proj_qkv.sign_in,
                Qwen4Mixer::Full(a) => a.q_proj.sign_in,
            };
            self.hc_mix_t16(ts, &ly.attn_hc, pend.take(), v.inj_a, rot_sign, ts.tap_ptr(taps_on, l))?;
            let osign = match &ly.mixer {
                Qwen4Mixer::Gdn(g) => self.gdn_t16(ts, l, g)?,
                Qwen4Mixer::Full(a) => self.full_attn_t16(ts, l, a)?,
            };
            pend = Some(Pend { blk: v.mixer_rot, inj: v.inj_a, osign });
            let gu_sign = ly.mlp.gate_up.sign_in[0];
            self.hc_mix_t16(ts, &ly.mlp_hc, pend.take(), v.inj_m, gu_sign, 0)?;
            self.moe_t16(ts, ly)?;
            pend = Some(Pend { blk: v.blk_moe, inj: v.inj_m, osign: 0 });
        }
        self.head_t16(ts, pend)
    }

    /// 16노드 트리의 `(emb, ple)` (노드별 정확한 조상 경로 n-gram 포함) + `tree_meta`를 올리고
    /// 캡처된 `M=16` 트리 검증 그래프를 1회 재생한다.
    pub fn verify_tree16_graph(&self, prefix: &[u32], tree: &Tree16, pos: usize) -> Result<(), String> {
        if tree.m == 0 || tree.m > TM {
            return Err(format!("트리 크기 오류: {}", tree.m));
        }
        if prefix.len() < pos {
            return Err(format!("프리픽스 길이 {} < pos {pos}", prefix.len()));
        }
        let max_dep = tree.depth[..tree.m].iter().copied().max().unwrap_or(0) as usize;
        if pos + max_dep >= self.cfg.max_ctx {
            return Err(format!("max_ctx {} 초과: pos={pos} max_dep={max_dep}", self.cfg.max_ctx));
        }
        self.ensure_tree16()?;
        let guard = self.t16.borrow();
        let ts = guard.as_ref().unwrap();
        let ring = ts.pin_ring.get();
        ts.pin_ring.set((ring + 1) % PIN_RING);
        if ts.pin_used[ring].get() {
            ts.pin_events[ring].synchronize().map_err(s)?;
        }
        let t0 = Instant::now();
        {
            let mut ps = ts.pinned.borrow_mut();
            let buf = ps[ring].as_mut_slice();
            let mut emb = [0f32; D];
            let mut ple = [0f32; PLE_DIM];
            // PLE n-gram은 최대 직전 4토큰만 필요 → prefix 마지막 8토큰 + 현재 경로 최대 8토큰으로 충분!
            let hist_keep = pos.min(8);
            let hist_start = pos - hist_keep;
            let mut scratch_seq = Vec::with_capacity(hist_keep + 8);
            for i in 0..tree.m {
                scratch_seq.clear();
                scratch_seq.extend_from_slice(&prefix[hist_start..pos]);
                for &ni in &tree.path_to(i) {
                    scratch_seq.push(tree.tok[ni]);
                }
                let p_local = scratch_seq.len() - 1;
                self.token_inputs_into(&scratch_seq, p_local, &mut emb, &mut ple)?;
                let eo = i * D * 4;
                copy_f32_le(&emb, &mut buf[eo..eo + D * 4]);
                let po = OFF16_PLE as usize + i * PLE_DIM * 4;
                copy_f32_le(&ple, &mut buf[po..po + PLE_DIM * 4]);
            }
            if tree.m < TM {
                buf[tree.m * D * 4..TM * D * 4].fill(0);
                let po0 = OFF16_PLE as usize + tree.m * PLE_DIM * 4;
                let po1 = OFF16_PLE as usize + TM * PLE_DIM * 4;
                buf[po0..po1].fill(0);
            }
            let mo = OFF16_META as usize;
            let mut meta = [0i32; TMETA_INTS];
            meta[0] = pos as i32;
            meta[1] = tree.m as i32;
            for i in 0..TM {
                let valid = i < tree.m;
                meta[2 + i] = if valid { tree.parent[i] } else { 0 };
                meta[18 + i] = if valid { tree.depth[i] } else { 0 };
                meta[34 + i] = if valid { tree.anc_mask[i] as i32 } else { 1 };
                meta[50 + i] = if valid { tree.snap_load[i] } else { -1 };
                meta[66 + i] = if valid { tree.snap_save[i] } else { -1 };
            }
            for (k, &v) in meta.iter().enumerate() {
                buf[mo + 4 * k..mo + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        self.host_prep_s.set(self.host_prep_s.get() + t0.elapsed().as_secs_f64());
        {
            let ps = ts.pinned.borrow();
            self.drv
                .memcpy_h2d_async_at(ts.b.inbuf, &ps[ring].as_slice()[..INBUF16_BYTES], &self.stream)
                .map_err(s)?;
        }
        ts.pin_events[ring].record(&self.stream).map_err(s)?;
        ts.pin_used[ring].set(true);
        if ts.graph.borrow().is_none() {
            self.synchronize()?;
            self.stream.begin_capture(StreamCaptureMode::ThreadLocal).map_err(s)?;
            let r = self.enqueue_t16(ts);
            let g = self.stream.end_capture().map_err(s)?;
            r?;
            *ts.graph.borrow_mut() = Some(g.instantiate(0).map_err(s)?);
        }
        let res = ts.graph.borrow().as_ref().unwrap().launch(&self.stream).map_err(s);
        res
    }

    /// 트리 검증창 argmax 토큰 `m`개(≤16)를 읽는다.
    pub fn read_tree_tokens(&self, m: usize) -> Result<Vec<u32>, String> {
        let guard = self.t16.borrow();
        let ts = guard.as_ref().ok_or("Tree16 미초기화")?;
        let mut out = ts.pinned_out.borrow_mut();
        self.drv
            .memcpy_d2h_async_at(&mut out.as_mut_slice()[..4 * m], ts.b.next_tok, &self.stream)
            .map_err(s)?;
        self.synchronize()?;
        let b = out.as_slice();
        Ok((0..m)
            .map(|i| i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]) as u32)
            .collect())
    }

    /// 트리 검증창 로짓 `[rows][VOCAB]`에서 행별 상위 `k`개와 통계를 GPU로 추출한다.
    pub fn extract_tree_topk(&self, rows: usize, k: usize, inv_temp: f32) -> Result<Vec<crate::qwen4_sampling::TopkRow>, String> {
        let logits = {
            let guard = self.t16.borrow();
            guard.as_ref().ok_or("Tree16 미초기화")?.b.logits
        };
        self.extract_topk_from(logits, rows, k, inv_temp)
    }

    /// 트리 검증창 로짓 `[rows][VOCAB]`에 페널티를 in-place 적용한다.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_tree_penalties(
        &self,
        rows: usize,
        rep_ids: &[u32],
        gen_ids: &[u32],
        extra_rep: &[u32],
        extra_rep_n: &[i32],
        extra_gen: &[u32],
        extra_gen_n: &[i32],
        repeat_penalty: f32,
        presence_penalty: f32,
    ) -> Result<(), String> {
        let logits = {
            let guard = self.t16.borrow();
            guard.as_ref().ok_or("Tree16 미초기화")?.b.logits
        };
        self.apply_penalties_at(
            logits,
            rows,
            rep_ids,
            gen_ids,
            extra_rep,
            extra_rep_n,
            extra_gen,
            extra_gen_n,
            repeat_penalty,
            presence_penalty,
        )
    }

    /// 수락된 단일 경로 `path[0..k]` (`1 ≤ k ≤ 8`, `path[0] == 0`)의 PLE·GDN·FullAttn KV·QSA·드래프터 탭을
    /// 정규 상태(`pos..pos+k-1`)로 비동기 커밋한다.
    pub fn commit_tree16(&self, pos: usize, path: &[usize], drafter_cstage: Option<u64>) -> Result<(), String> {
        let k = path.len();
        if !(1..=8).contains(&k) {
            return Err(format!("트리 수락 경로 길이 오류: {k}"));
        }
        let guard = self.t16.borrow();
        let ts = guard.as_ref().ok_or("Tree16 미초기화")?;
        {
            let mut pm = ts.pinned_pmeta.borrow_mut();
            let sl = pm.as_mut_slice();
            let mut vals = [0i32; 16];
            vals[0] = pos as i32;
            vals[1] = k as i32;
            for (d, &node) in path.iter().enumerate() {
                vals[2 + d] = node as i32;
            }
            for (i, v) in vals.iter().enumerate() {
                sl[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
            self.drv.memcpy_h2d_async_at(ts.b.pmeta, &sl[..64], &self.stream).map_err(s)?;
        }
        let pm = ts.b.pmeta;
        // 1) PLE 히스토리 커밋
        {
            let (ptmp, hist) = (ts.b.ple_tmp, self.sp().ple_hist);
            let mut p = kargs![ptmp, hist, pm];
            unsafe { self.lay.launch("qwen4_ple_commit_tree_f32", [k as u32, 1, 1], 1024, 0, &self.stream, &mut p)? };
        }
        // 2) GDN S 재생 + conv 링 커밋
        {
            let (sa, ca, rg, rt, maxm, ng) =
                (self.sp().gdn_s, ts.b.gdn_cache, self.sp().gdn_ring, ts.b.gdn_raw_tree, TM as i32, ts.n_gdn as u32);
            let mut p = kargs![sa, ca, rg, rt, pm, maxm];
            unsafe { self.lay.launch("qwen4_gdn_commit_tree_f32", [32, ng, 1], 256, 0, &self.stream, &mut p)? };
        }
        // 3) FullAttn KV 커밋
        {
            let (tkq, tks, tvq, tvs) = (ts.b.tmp_kq, ts.b.tmp_ks, ts.b.tmp_vq, ts.b.tmp_vs);
            let (kq, ks, vq, vs) = (self.sp().kq, self.sp().ks, self.sp().vq, self.sp().vs);
            let (mctx, kvm, na) = (self.cfg.max_ctx as i32, if self.cfg.kv_fp16 { 1i32 } else { 0i32 }, ts.n_attn as u32);
            let mut p = kargs![tkq, tks, tvq, tvs, kq, ks, vq, vs, pm, mctx, kvm];
            unsafe { self.lay.launch("qwen4_attn_kv_commit_tree_f32", [na, k as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        // 4) QSA 원시 키 + 블록 키 커밋
        if let Some(qs) = self.qsa.as_ref() {
            let (tik, ik, kptrs, bk, mblk, na) = (
                ts.b.qsa_tmp_idxk,
                self.sp().idxk,
                ts.b.qsa_knorm_ptrs,
                self.sp().blkk,
                ts.b.qsa_stride as i32,
                ts.n_attn as u32,
            );
            let mut p = kargs![tik, ik, kptrs, bk, pm, mblk];
            unsafe { qs.k.launch("qwen4_qsa_commit_tree_f32", [na, 1, 1], 128, 0, &self.stream, &mut p)? };
        }
        // 5) DFlash2 수락 경로 탭 수집(cstage)
        if let Some(cstage) = drafter_cstage {
            let taps = ts.b.taps;
            let mut p = kargs![taps, cstage, pm];
            unsafe { self.lay.launch("qwen4_gather_taps_path_f32", [40, k as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree16_dfs_reorder_and_snap_slots_are_valid() {
        // Best-First 순서의 비대칭 16노드 트리(깊이 5, 분기 4개)
        let mut raw = [0i32; 64];
        let pars = [-1, 0, 0, 1, 0, 1, 2, 3, 2, 5, 7, 4, 6, 10, 8, 9];
        for i in 0..16 {
            raw[i] = 100 + i as i32;
            raw[16 + i] = pars[i];
        }
        let tr = Tree16::from_raw_bfs(&raw).expect("트리 생성");
        assert_eq!(tr.tok[0], 100);
        assert_eq!(tr.parent[0], -1);
        assert_eq!(tr.snap_load[0], -2);
        // 위상 순서 및 조상 마스크 불변식
        for i in 1..16 {
            let p = tr.parent[i] as usize;
            assert!(p < i);
            assert_eq!(tr.depth[i], tr.depth[p] + 1);
            assert_eq!(tr.anc_mask[i], tr.anc_mask[p] | (1u32 << i));
        }
        // 스냅샷 시뮬레이션: 모든 노드 i에서 복원된 상태가 정확히 parent[i]의 상태와 일치하는지 검증
        let mut cur_state: i32 = -1;
        let mut snap = [-999i32; SNAP_SLOTS];
        let mut node_state = [-1i32; 16];
        for i in 0..16 {
            if tr.snap_load[i] == -2 {
                cur_state = -1;
            } else if tr.snap_load[i] >= 0 {
                cur_state = snap[tr.snap_load[i] as usize];
            }
            assert_eq!(cur_state, tr.parent[i], "node {i} 상태 불일치");
            cur_state = i as i32;
            node_state[i] = cur_state;
            if tr.snap_save[i] >= 0 {
                snap[tr.snap_save[i] as usize] = cur_state;
            }
        }
        assert_eq!(node_state[15], 15);
    }

    #[test]
    fn tree16_find_child_and_path_work() {
        let tr = Tree16::linear(&[10, 20, 30, 40]).unwrap();
        assert_eq!(tr.find_child(0, 20), Some(1));
        assert_eq!(tr.find_child(0, 99), None);
        assert_eq!(tr.path_to(3), vec![0, 1, 2, 3]);
    }
}
