//! Qwen4 타깃 **다중행 검증창**(M = 1..8 연속 토큰 병렬 순전파) — DFlash2 `block_size = 8` 직결(Phase 2A-1).
//!
//! 설계 요점(전부 `AR M=1` 경로 `qwen4_gpu_exec.rs`와 상태를 공유한다):
//! * **Weight-Stationary**: 모든 선형 가중치는 한 번만 읽고 M행에 동시에 곱한다(`*_m8` 커널). MoE는 토큰 M개의 top-8 합집합을
//!   GPU에서 압축(`uids/umask`)해 전문가당 GEMV 1회로 처리한다(중복 전문가 가중치 재로드 0).
//! * **GDN 상태 롤백 = 재계산**: 검증은 상태 S를 읽기만 하고 토큰별 (k, v, decay, β)를 캐시한다. `commit_accepted(k)`가
//!   `qwen4_gdn_replay_f32` 1회로 S를 정확히 `pos + k` 시점까지 전진시킨다(스냅샷 복사 0, 비트 단위 동일).
//!   conv 링은 위치&15 슬롯이라 롤백이 필요 없고, PLE 히스토리(&31)·KV(위치 인덱스)도 마찬가지다.
//! * **DFlash2 은닉 훅**: `target_layer_ids = [19,23,27,31,35]`의 탭 = **다음 층(L+1)의 attn HC 입력 믹스 `blk_in`**
//!   (Basalt `record_layer.cpp`: "layer l-1's tap = layer l's block input = the hc read's mixed rows"). `hc_mix_out`가
//!   이미 쓰는 값을 `[M][5·2048]` 버퍼에 한 번 더 저장할 뿐이라 추가 커널·왕복이 없다.
//! * 입력(임베딩·PLE)만 호스트에서 만들고 H2D 1회 + 그래프 1회 재생(`verify_graph`).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::time::Instant;

use crate::driver::{CudaEvent, CudaGraphExec, DeviceBuf, PinnedBuf, StreamCaptureMode};
use crate::qwen4_fitq_gpu::{packed_nw, rows_wpr};
use crate::qwen4_gpu_exec::{
    dev_alloc, kargs, zero_fill, Pend, Qwen4Exec, D, GDN_RING_SLOTS, PIN_RING, PLE_DIM, VOCAB, WIDE,
};
use crate::qwen4_slots::SlotBuf;
use crate::qwen4_weights::{
    ExpertSet, GpuExact, GpuLinear, LinearKind, Qwen4Gdn, Qwen4Hc, Qwen4Layer, Qwen4Mixer, QWEN4_NUM_EXPERTS,
};

/// 검증창 최대 행 수(DFlash2 `block_size`).
pub const MM: usize = 8;
/// DFlash2 `target_layer_ids`(0-기반 층 번호). 탭 = 층 L+1의 attn HC 입력 믹스.
pub const TAP_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];
/// 탭 버퍼 행 간격(floats) = 5 × 2048.
pub const TAP_STRIDE: usize = 5 * D;
pub(crate) const OFF8_PLE: u64 = (MM * D * 4) as u64;
const OFF8_META: u64 = (2 * MM * D * 4) as u64;
const INBUF8_BYTES: usize = 2 * MM * D * 4 + 16;
/// GDN 캐시 행(헤드·토큰당): k(128) | v(128) | decay | beta.
const GDN_CACHE_ROW: usize = 258;

/// M행 스크래치(모든 버퍼 [MM][...]).
pub(crate) struct Bufs8 {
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
    counter: u64,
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
    pub(crate) hfin: u64,
    hrot: u64,
    pub(crate) logits: u64,
    part_val: u64,
    part_idx: u64,
    pub(crate) next_tok: u64,
    inbuf: u64,
    taps: u64,
    gdn_cache: u64,
    /// plain8 split-K(HC down [256,8192]) 부분합 [8][MM][256] f32.
    p8_part: u64,
    /// KO-Gate rank-1 스칼라 `vh[MM]` f32 (`lm_head + KO-Gate` 융합용).
    kg_vh: u64,
}

pub(crate) struct VerifyState<'d> {
    pub(crate) b: Bufs8,
    graphs: RefCell<HashMap<usize, CudaGraphExec<'d>>>,
    pinned: RefCell<Vec<PinnedBuf<'d>>>,
    pin_events: Vec<CudaEvent<'d>>,
    pin_ring: Cell<usize>,
    pin_used: Vec<Cell<bool>>,
    pinned_out: RefCell<PinnedBuf<'d>>,
    /// 탭(DFlash2 은닉) 기록 여부. 꺼두면 `tap` 인자가 null이라 mix_out가 쓰지 않는다.
    taps_on: Cell<bool>,
    /// true면 `enqueue_m`이 lm_head·argmax(`head_m`)를 생략한다(프리필 중간 창: 로짓 불필요).
    skip_head: Cell<bool>,
    /// true면 `head_m`이 argmax 2커널(7.95 MB 스캔)을 생략한다(T>0 샘플링 라운드 전용).
    skip_argmax: Cell<bool>,
    /// true면(AR M=1 그래프 캡처 중) GDN rec가 상태 S를 제자리 전진시킨다 → 별도 replay 패스 제거(H5, 비트 동일).
    ar_commit: Cell<bool>,
    /// true면(배치 AR 그래프 캡처 중) 상태/KV 접근 커널을 행별 `(pos, slot)` 배치 커널로 바꾼다(C4).
    pub(crate) batch_on: Cell<bool>,
    /// 비어 있지 않으면(배치 Spec 그래프 캡처 중) 상태 접근(GDN prep·rec, KV·QSA, PLE)을 슬롯 그룹별 단일 슬롯 검증 커널로
    /// 나눠 런치한다(행 `row0..row0+m` = 슬롯 `slot`의 위치 `pos..pos+m`, 슬롯 상태는 읽기 전용·커밋은 수락분만, C4-P26-2B).
    pub(crate) spec_groups: RefCell<Vec<SpecGrp>>,
    n_gdn: usize,
}

/// 배치 Spec 슬롯 그룹: 검증창 행 `row0..row0+m`이 슬롯 `slot`(상태 주소 `sp`)의 연속 위치 `meta[0]..`를 맡는다.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpecGrp {
    pub(crate) slot: usize,
    pub(crate) row0: usize,
    pub(crate) m: usize,
    /// 그룹 전용 디바이스 메타 `{pos, m, m, 0}`(단일 슬롯 검증창 메타와 같은 형식).
    pub(crate) meta: u64,
    pub(crate) sp: crate::qwen4_gpu_exec::SlotPtrs,
}

impl SpecGrp {
    /// `[MM][n]` f32 행 버퍼의 그룹 첫 행 주소.
    fn row(&self, base: u64, n: usize) -> u64 {
        base + (self.row0 * n * 4) as u64
    }
}

impl<'d> VerifyState<'d> {
    pub(crate) fn new(
        drv: &'d crate::driver::CudaDriver,
        keep: &mut Vec<DeviceBuf<'d>>,
        n_gdn: usize,
        has_input: bool,
    ) -> Result<Self, String> {
        let mut a = |bytes: usize| dev_alloc(drv, keep, bytes);
        let f = |n: usize| n * 4 * MM;
        let input_bytes = if has_input { INBUF8_BYTES } else { 16 };
        let b = Bufs8 {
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
            counter: a(16)?,
            top_ids: a(f(8))?,
            top_w: a(f(8))?,
            sg: a(f(1))?,
            uids: a(MM * 8 * 4)?,
            umask: a(MM * 8 * 4)?,
            n_uniq: a(16)?,
            y_gu: a(f(8 * 1024))?,
            xdn: a(f(8 * 512))?,
            y_dn: a(f(8 * 2048))?,
            sh_h: a(f(512))?,
            y_sh: a(f(D))?,
            blk_moe: a(f(D))?,
            emb_rot: if has_input { a(f(PLE_DIM))? } else { 0 },
            key_rot: if has_input { a(f(WIDE))? } else { 0 },
            val_rot: if has_input { a(f(D))? } else { 0 },
            ple_gated: if has_input { a(f(WIDE))? } else { 0 },
            hfin: a(f(D))?,
            hrot: a(f(D))?,
            logits: a(f(VOCAB))?,
            part_val: a(f(256))?,
            part_idx: a(f(256))?,
            next_tok: a(f(1))?,
            inbuf: a(input_bytes)?,
            taps: a(f(TAP_STRIDE))?,
            gdn_cache: if n_gdn > 0 { a(n_gdn * MM * 32 * GDN_CACHE_ROW * 4)? } else { 0 },
            p8_part: a(8 * MM * 256 * 4)?,
            kg_vh: a(MM * 4)?,
        };
        let mut pinned = Vec::new();
        let mut pin_events = Vec::new();
        for _ in 0..PIN_RING {
            pinned.push(drv.mem_host_alloc(input_bytes).map_err(|e| e.to_string())?);
            pin_events.push(drv.event_create(0).map_err(|e| e.to_string())?);
        }
        Ok(Self {
            b,
            graphs: RefCell::new(HashMap::new()),
            pinned: RefCell::new(pinned),
            pin_events,
            pin_ring: Cell::new(0),
            pin_used: (0..PIN_RING).map(|_| Cell::new(false)).collect(),
            pinned_out: RefCell::new(drv.mem_host_alloc(4 * MM).map_err(|e| e.to_string())?),
            taps_on: Cell::new(false),
            skip_head: Cell::new(false),
            skip_argmax: Cell::new(false),
            ar_commit: Cell::new(false),
            batch_on: Cell::new(false),
            spec_groups: RefCell::new(Vec::new()),
            n_gdn,
        })
    }

    /// 탭이 기록되는 `mix_out` 대상이면 탭 버퍼 슬롯 주소(층 `l`의 attn HC가 슬롯 `k`에 쓴다: L = TAP_LAYERS[k], l = L+1).
    pub(crate) fn tap_ptr(&self, layer: usize) -> u64 {
        if !self.taps_on.get() {
            return 0;
        }
        match TAP_LAYERS.iter().position(|&t| t + 1 == layer) {
            Some(k) => self.b.taps + (k * D * 4) as u64,
            None => 0,
        }
    }

    pub(crate) fn ple_gated_ptr(&self) -> u64 {
        self.b.ple_gated
    }

    /// 캡처된 검증창 그래프를 모두 폐기한다(KO-Gate α 변경 시).
    pub(crate) fn clear_graphs(&self) {
        self.graphs.borrow_mut().clear();
    }

    /// 활성 슬롯의 캡처 그래프를 꺼낸다(슬롯 전환용).
    pub(crate) fn take_graphs(&self) -> HashMap<usize, CudaGraphExec<'d>> {
        std::mem::take(&mut *self.graphs.borrow_mut())
    }

    /// 슬롯 전환 시 보관 그래프를 활성 캐시로 되돌린다.
    pub(crate) fn put_graphs(&self, g: HashMap<usize, CudaGraphExec<'d>>) {
        *self.graphs.borrow_mut() = g;
    }

    /// 입력 버퍼 `[emb MM×2048][ple MM×2048][meta]` 디바이스 주소.
    pub(crate) fn inbuf_ptr(&self) -> u64 {
        self.b.inbuf
    }

    /// 탭 기록 플래그를 그래프 폐기 없이 바꾸고 이전 값을 돌려준다(배치 캡처 동안 탭 끄기 전용).
    pub(crate) fn swap_taps_flag(&self, on: bool) -> bool {
        self.taps_on.replace(on)
    }

    pub(crate) fn set_taps(&self, on: bool) {
        self.taps_on.set(on);
        self.graphs.borrow_mut().clear();
    }

    pub(crate) fn taps_enabled(&self) -> bool {
        self.taps_on.get()
    }

}

fn s(e: impl ToString) -> String {
    e.to_string()
}

impl<'d> Qwen4Exec<'d> {
    // ───────────────────────────── 커널 런치 헬퍼(M행) ─────────────────────────────

    /// 선형 종류에 맞는 M행 GEMV(`*_m8`, 지정 스트림). M ≤ 8.
    fn gemv_lin_m_on(&self, st: &crate::driver::CudaStream<'d>, x: u64, l: &GpuLinear, y: u64, m: usize) -> Result<(), String> {
        if l.fitq2_code.is_some() { return self.batch(st, m).dense(x, l, y, l.rot_out == 128); }
        match l.kind {
            LinearKind::Packed(tier) => {
                let nw = packed_nw(l.n, l.k);
                if nw != 8 && nw != 16 {
                    return Err(format!("M행 packed GEMV는 NW 8/16만 지원(N={}, K={}, NW={nw})", l.n, l.k));
                }
                let name = self.nm(format!("qwen4_fitq_gemv_{}_w{nw}_m8", tier.code()));
                let (n, k, mi, unit) = (l.n as i32, l.k as i32, m as i32, l.unit);
                let (data, s_row) = (l.data, l.s_row);
                let mut p = kargs![x, data, s_row, y, n, k, mi, unit];
                unsafe { self.fit.launch(name, [(l.n / 16) as u32, 1, 1], (nw * 32) as u32, 0, st, &mut p) }
            }
            LinearKind::Plain8 => {
                let (n, k) = (l.n, l.k);
                if n == 256 && k % 8192 == 0 && m <= MM {
                    let part = self.v8.b.p8_part;
                    let (ni, ki, mi) = (n as i32, k as i32, m as i32);
                    let (data, s_row) = (l.data, l.s_row);
                    let mut p = kargs![x, data, s_row, part, ni, ki, mi];
                    unsafe {
                        self.fit.launch("qwen4_fitq_gemv_plain8_tc_t2k4_s256_split_m8", [(n / 32) as u32, 8, 1], 256, 0, st, &mut p)?
                    };
                    let ks = 8i32;
                    let mut p = kargs![part, s_row, y, ni, mi, ks];
                    return unsafe {
                        self.fit.launch("qwen4_fitq_plain8_splitk_reduce_m8", [m as u32, 1, 1], 256, 0, st, &mut p)
                    };
                }
                let (name, grid, block) = if n <= 512 {
                    ("qwen4_fitq_gemv_plain8_tc_t1k16_s64_m8", n / 16, 512u32)
                } else if k <= 512 {
                    ("qwen4_fitq_gemv_plain8_tc_t4k1_s256_m8", n.div_ceil(64), 128u32)
                } else if n <= 2048 {
                    ("qwen4_fitq_gemv_plain8_tc_t1k4_s256_m8", n / 16, 128u32)
                } else {
                    ("qwen4_fitq_gemv_plain8_tc_t4k1_s1024_m8", n.div_ceil(64), 128u32)
                };
                let (ni, ki, mi) = (n as i32, k as i32, m as i32);
                let (data, s_row) = (l.data, l.s_row);
                let mut p = kargs![x, data, s_row, y, ni, ki, mi];
                unsafe { self.fit.launch(name, [grid as u32, 1, 1], block, 0, st, &mut p) }
            }
        }
    }

    /// 선형 종류에 맞는 M행 GEMV(`*_m8`, 기본 스트림). M ≤ 8.
    fn gemv_lin_m(&self, x: u64, l: &GpuLinear, y: u64, m: usize) -> Result<(), String> {
        self.gemv_lin_m_on(&self.stream, x, l, y, m)
    }

    pub(crate) fn gemv_bf16_m(&self, st: &crate::driver::CudaStream<'d>, x: u64, w: &GpuExact, y: u64, m: usize) -> Result<(), String> {
        if let Some(l) = &w.quant { return self.batch(st, m).dense(x, l, y, false); }
        let (n, k) = (w.shape[0], w.shape[1]);
        if n % 16 == 0 && k % 16 == 0 && n >= 16 {
            let nw = if n <= 512 && k >= 2048 { 16usize } else { 4 };
            let name = self.nm(format!("qwen4_gemv_bf16_tc_m8_w{nw}"));
            let (ni, ki, mi) = (n as i32, k as i32, m as i32);
            let wp = w.ptr;
            let mut p = kargs![x, wp, y, ni, ki, mi];
            return unsafe { self.fit.launch(name, [(n / 16) as u32, 1, 1], (nw * 32) as u32, 0, st, &mut p) };
        }
        let wpr = rows_wpr(n);
        let name = self.nm(format!("qwen4_gemv_bf16_f32_w{wpr}_m8"));
        let (ni, ki, mi) = (n as i32, k as i32, m as i32);
        let wp = w.ptr;
        let rpb = 8 / wpr;
        let mut p = kargs![x, wp, y, ni, ki, mi];
        unsafe { self.fit.launch(name, [n.div_ceil(rpb) as u32, 1, 1], 256, 0, st, &mut p) }
    }

    fn rot_in2048_m(&self, x: u64, sign: u64, y: u64, k: usize, m: usize) -> Result<(), String> {
        let mut p = kargs![x, sign, y];
        unsafe { self.lay.launch("qwen4_rot_in2048_f32", [(k / 2048) as u32, m as u32, 1], 256, 0, &self.stream, &mut p) }
    }

    fn rht_out_m(&self, x: u64, signs: u64, y: u64, n: usize, m: usize) -> Result<(), String> {
        let (ni, mi, roti, scale) = (n as i32, m as i32, 128i32, 1.0f32 / (128.0f32).sqrt());
        let mut p = kargs![x, signs, y, ni, mi, roti, scale];
        let warps = m * (n / 128);
        unsafe { self.fit.launch("qwen4_rht_out_f32", [warps.div_ceil(4) as u32, 1, 1], 128, 0, &self.stream, &mut p) }
    }

    // ───────────────────────────── 블록 단위(M행) ─────────────────────────────

    /// HC 입력 믹스(M행, Step 3A 초고속 4커널 융합: norm_h2048(32 CTA) + side inject ∥ down_h4_split + up_mix_tc + rot_in2048).
    fn hc_mix_m(&self, hc: &Qwen4Hc, pend: Option<Pend>, inj_out: u64, rot_sign: u64, tap: u64, m: usize) -> Result<(), String> {
        let v = &self.v8.b;
        if self.fq2.is_some() {
            return self.batch(&self.stream, m).hc_with_sign(hc, pend, inj_out, tap, rot_sign,
                [v.res, v.xn, v.lo, v.lo2, v.gate_rot, v.blk_in]);
        }
        let (pb, pi, po) = pend.map_or((0, 0, 0), |p| (p.blk, p.inj, p.osign));
        let use_fused = std::env::var("Q4_HC_FUSED").map_or(true, |x| x != "0")
            && matches!(hc.down.kind, LinearKind::Plain8)
            && matches!(hc.up.kind, LinearKind::Plain8)
            && hc.down.n == 256
            && hc.down.k == 8192
            && hc.up.n == 8192
            && hc.up.k == 256
            && m <= MM;
        if use_fused {
            let (res, hcn, sg, xn, xr) = (v.res, hc.hc_norm.ptr, hc.down.sign_in, v.xn, v.xr);
            let mut p = kargs![res, pb, pi, po, hcn, sg, xn, xr];
            unsafe { self.lay.launch("qwen4_hc_norm_h2048_m8_f32", [4, m as u32, 1], 256, 0, &self.stream, &mut p)? };
            // inj_out은 다음 블록에서만 읽히므로 side 스트림에서 down/up_mix/rot과 100% 병렬 실행한다.
            self.ev_fork.record(&self.stream).map_err(s)?;
            self.side.wait_event(&self.ev_fork).map_err(s)?;
            {
                let (injw, mi) = (hc.block_inject.ptr, m as i32);
                let mut p = kargs![xn, injw, inj_out, mi];
                unsafe { self.lay.launch("qwen4_hc_inject_m8_f32", [4, 1, 1], 512, 0, &self.side, &mut p)? };
            }
            self.ev_join.record(&self.side).map_err(s)?;
            // hc.down + 즉석 H_4 버터플라이
            {
                let (part, data, ni, mi) = (v.p8_part, hc.down.data, 256i32, m as i32);
                let mut p = kargs![xr, data, part, ni, mi];
                unsafe {
                    self.fit.launch("qwen4_fitq_gemv_plain8_tc_h4_split_m8", [8, 8, 1], 256, 0, &self.stream, &mut p)?
                };
            }
            // reduce_mid + hc.up + H128_out + sigmoid*xn 4스트림 평균 1커널 융합 (gate_rot 256 KB 왕복 제거!)
            {
                let (part, sd, dos, uis, wup, sup, uos, bi, mi, ks) = (
                    v.p8_part,
                    hc.down.s_row,
                    hc.down.out_signs,
                    hc.up.sign_in,
                    hc.up.data,
                    hc.up.s_row,
                    hc.up.out_signs,
                    v.blk_in,
                    m as i32,
                    8i32,
                );
                let mut p = kargs![part, sd, dos, uis, wup, sup, uos, xn, bi, tap, mi, ks];
                unsafe { self.fit.launch("qwen4_hc_up_mix_tc_m8", [16, 1, 1], 512, 0, &self.stream, &mut p)? };
            }
            if rot_sign != 0 {
                self.rot_in2048_m(v.blk_in, rot_sign, v.xrot, D, m)?;
            }
            return self.stream.wait_event(&self.ev_join).map_err(s);
        }
        let (res, hcn, sg, xn, xr) = (v.res, hc.hc_norm.ptr, hc.down.sign_in, v.xn, v.xr);
        let mut p = kargs![res, pb, pi, po, hcn, sg, xn, xr];
        unsafe { self.lay.launch("qwen4_hc_norm_rht_m8_f32", [1, m as u32, 1], 512, 0, &self.stream, &mut p)? };
        // inj_out은 다음 블록에서만 읽히므로 side 스트림에서 down/reduce_mid/up/mix_out(21 µs)과 100% 병렬 실행한다.
        self.ev_fork.record(&self.stream).map_err(s)?;
        self.side.wait_event(&self.ev_fork).map_err(s)?;
        {
            let (injw, mi) = (hc.block_inject.ptr, m as i32);
            let mut p = kargs![xn, injw, inj_out, mi];
            unsafe { self.lay.launch("qwen4_hc_inject_m8_f32", [4, 1, 1], 512, 0, &self.side, &mut p)? };
        }
        self.ev_join.record(&self.side).map_err(s)?;
        // hc.down(plain8 [256, 8192]): split-K 부분합 직후 reduce+mid 1커널 융합(80회 런치·lo 왕복 제거)
        if matches!(hc.down.kind, LinearKind::Plain8) && hc.down.n == 256 && hc.down.k % 8192 == 0 && m <= MM {
            let part = v.p8_part;
            let (ni, ki, mi) = (hc.down.n as i32, hc.down.k as i32, m as i32);
            let (data, s_row) = (hc.down.data, hc.down.s_row);
            let mut p = kargs![xr, data, s_row, part, ni, ki, mi];
            unsafe {
                self.fit.launch("qwen4_fitq_gemv_plain8_tc_t2k4_s256_split_m8", [(hc.down.n / 32) as u32, 8, 1], 256, 0, &self.stream, &mut p)?
            };
            let (osg, isg, lo2, ks) = (hc.down.out_signs, hc.up.sign_in, v.lo2, 8i32);
            let mut p = kargs![part, s_row, osg, isg, lo2, mi, ks];
            unsafe { self.lay.launch("qwen4_hc_down_reduce_mid_f32", [1, m as u32, 1], 64, 0, &self.stream, &mut p)? };
        } else {
            self.gemv_lin_m(v.xr, &hc.down, v.lo, m)?;
            let (lo, osg, isg, lo2) = (v.lo, hc.down.out_signs, hc.up.sign_in, v.lo2);
            let mut p = kargs![lo, osg, isg, lo2];
            unsafe { self.lay.launch("qwen4_hc_mid_f32", [1, m as u32, 1], 64, 0, &self.stream, &mut p)? };
        }
        self.gemv_lin_m(v.lo2, &hc.up, v.gate_rot, m)?;
        let (gr, uo, xn2, bi, xo) = (v.gate_rot, hc.up.out_signs, v.xn, v.blk_in, v.xrot);
        let mut p = kargs![gr, uo, xn2, rot_sign, bi, xo, tap];
        unsafe { self.lay.launch("qwen4_hc_mix_out_f32", [1, m as u32, 1], 1024, 0, &self.stream, &mut p)? };
        self.stream.wait_event(&self.ev_join).map_err(s)
    }

    fn verify_meta(&self) -> u64 {
        self.v8.b.inbuf + if self.w.stage.load_embed { OFF8_META } else { 0 }
    }

    fn gdn_m(&self, l: usize, g: &Qwen4Gdn, m: usize) -> Result<u64, String> {
        let v = &self.v8.b;
        let gi = self.gdn_index[l].ok_or("GDN 인덱스")?;
        if g.in_proj_z.sign_in != g.in_proj_qkv.sign_in {
            return Err(format!("층 {l}: in_proj_z와 in_proj_qkv의 sign_in이 다르다"));
        }
        if self.fq2.is_some() {
            // in_proj_qkv + in_proj_z: 같은 입력·부호 → A8 1회 + Dense 1런치(Phase 2A).
            let (qkv, z) = (&g.in_proj_qkv, &g.in_proj_z);
            self.batch(&self.stream, m)
                .dense_group(v.blk_in, &[(qkv, v.qkv, qkv.rot_out == 128), (z, v.zbuf, z.rot_out == 128)])?;
        } else {
            // in_proj_qkv(main) ∥ in_proj_z(side) 병렬 실행
            self.ev_fork.record(&self.stream).map_err(s)?;
            self.side.wait_event(&self.ev_fork).map_err(s)?;
            self.gemv_lin_m_on(&self.side, v.xrot, &g.in_proj_z, v.zbuf, m)?;
            self.ev_join.record(&self.side).map_err(s)?;
            self.gemv_lin_m(v.xrot, &g.in_proj_qkv, v.qkv, m)?;
            self.stream.wait_event(&self.ev_join).map_err(s)?;
        }
        let (qkv, z, x, qo, zo) = (v.qkv, v.zbuf, v.blk_in, g.in_proj_qkv.out_signs, g.in_proj_z.out_signs);
        let (wa, wb, cw, al, dt, nw) = (g.in_proj_a.ptr, g.in_proj_b.ptr, g.conv1d.ptr, g.a_log.ptr, g.dt_bias.ptr, g.norm.ptr);
        let batch = self.v8.batch_on.get();
        let st_base = if batch { self.slot_base } else { self.sp() };
        let ring = st_base.gdn_ring + (gi * GDN_RING_SLOTS * WIDE * 4) as u64;
        let sst = st_base.gdn_s + (gi * 32 * 16384 * 4) as u64;
        let meta = self.verify_meta();
        let cache = v.gdn_cache + (gi * MM * 32 * GDN_CACHE_ROW * 4) as u64;
        // FullAttn 전용 스크래치(attn_rot=q_out, attn_out=z_out)를 GDN 층에서 무경합 재사용(추가 VRAM 0 B).
        let (q_tmp, z_tmp, so_buf, grot) = (v.attn_rot, v.attn_out, v.gated, v.gated_rot);
        let mi = m as i32;
        let groups = self.v8.spec_groups.borrow();
        if !groups.is_empty() {
            // C4 배치 Spec: 슬롯 그룹마다 단일 슬롯 검증창과 같은 prep(창 내 conv는 smem, 이전 위치는 슬롯 링) + rec(S 읽기 전용).
            for g in groups.iter() {
                let ring = g.sp.gdn_ring + (gi * GDN_RING_SLOTS * WIDE * 4) as u64;
                let sst = g.sp.gdn_s + (gi * 32 * 16384 * 4) as u64;
                let cache_g = cache + (g.row0 * 32 * GDN_CACHE_ROW * 4) as u64;
                let (qkv_g, z_g, x_g) = (g.row(qkv, WIDE), g.row(z, 4096), g.row(x, D));
                let (q_g, zt_g, so_g) = (g.row(q_tmp, 4096), g.row(z_tmp, 4096), g.row(so_buf, 4096));
                let (meta_g, mg) = (g.meta, g.m as i32);
                let mut p = kargs![qkv_g, z_g, x_g, qo, zo, wa, wb, cw, al, dt, ring, meta_g, q_g, zt_g, cache_g, mg];
                unsafe { self.lay.launch("qwen4_gdn_verify_prep_f32", [32, 1, 1], 256, 0, &self.stream, &mut p)? };
                let mut p = kargs![sst, q_g, cache_g, so_g, mg];
                unsafe { self.lay.launch("qwen4_gdn_verify_rec_f32", [32, 8, 1], 32, 0, &self.stream, &mut p)? };
            }
        } else if batch {
            // C4 배치 AR: 행 r = 슬롯 slot[r]의 위치 pos[r] 단일 토큰(M=1 산술 그대로, 슬롯 링·S에 독립 접근 + S 제자리 커밋).
            let (bm, rs, ss) = (self.batch_meta_ptr()?, self.slots.stride(SlotBuf::GdnRing) as u64, self.slots.stride(SlotBuf::GdnS) as u64);
            let mut p = kargs![qkv, z, x, qo, zo, wa, wb, cw, al, dt, ring, rs, bm, q_tmp, z_tmp, cache];
            unsafe { self.lay.launch("qwen4_gdn_prep_batch_slot_f32", [32, m as u32, 1], 256, 0, &self.stream, &mut p)? };
            let mut p = kargs![sst, ss, q_tmp, cache, so_buf, bm];
            unsafe { self.lay.launch("qwen4_gdn_rec_commit_batch_slot_f32", [32, 8, m as u32], 32, 0, &self.stream, &mut p)? };
        } else {
            let mut p = kargs![qkv, z, x, qo, zo, wa, wb, cw, al, dt, ring, meta, q_tmp, z_tmp, cache, mi];
            unsafe { self.lay.launch("qwen4_gdn_verify_prep_f32", [32, 1, 1], 256, 0, &self.stream, &mut p)? };
            // AR M=1(그래프 캡처 중): 같은 산술로 S를 제자리 전진 → 별도 replay 패스 제거(H5, replay(k=1)와 비트 동일).
            let rec = if self.v8.ar_commit.get() && m == 1 { "qwen4_gdn_ar_rec_commit_f32" } else { "qwen4_gdn_verify_rec_f32" };
            let mut p = kargs![sst, q_tmp, cache, so_buf, mi];
            unsafe { self.lay.launch(rec, [32, 8, 1], 32, 0, &self.stream, &mut p)? };
        }
        if self.fq2.is_some() {
            // 게이트(RMSNorm×sigmoid) + out_proj 입력 H128+A8 1커널(H2): FP32 gated 왕복·양자화 런치 제거, 비트 동일.
            self.batch(&self.stream, m).gdn_gate_dense(so_buf, z_tmp, nw, &g.out_proj, v.mixer_rot)?;
        } else {
            let out_sign = g.out_proj.sign_in;
            let mut p = kargs![so_buf, z_tmp, nw, out_sign, grot];
            unsafe { self.lay.launch("qwen4_gdn_gate_rot_f32", [2, m as u32, 1], 256, 0, &self.stream, &mut p)? };
            self.gemv_lin_m(v.gated_rot, &g.out_proj, v.mixer_rot, m)?;
        }
        Ok(g.out_proj.out_signs)
    }

    fn full_attn_m(&self, l: usize, a: &crate::qwen4_weights::Qwen4FullAttn, m: usize) -> Result<u64, String> {
        let v = &self.v8.b;
        let ai = self.attn_index[l].ok_or("Attn 인덱스")?;
        let qsa_pre = self.qsa.is_some();
        let idx = a.index_qk_proj.quant.as_deref();
        let group = match (self.fq2.is_some(), a.k_proj.quant.as_deref(), a.v_proj.quant.as_deref()) {
            (true, Some(kl), Some(vl)) if !qsa_pre || idx.is_some() => Some((kl, vl)),
            _ => None,
        };
        if let Some((kl, vl)) = group {
            // q + k + v(+QSA index_qk) : 같은 입력·부호 → A8 1회 + Dense 1런치(Phase 2A).
            let q = &a.q_proj;
            let mut items = vec![(q, v.qrot, q.rot_out == 128), (kl, v.kraw, false), (vl, v.vraw, false)];
            if let (Some(il), Some(qs)) = (idx, self.qsa.as_ref()) {
                items.push((il, qs.idx_proj, false));
            }
            self.batch(&self.stream, m).dense_group(v.blk_in, &items)?;
        } else {
            // q_proj(main) ∥ k_proj+v_proj(+QSA index_qk_proj)(side) 병렬 실행
            self.ev_fork.record(&self.stream).map_err(s)?;
            self.side.wait_event(&self.ev_fork).map_err(s)?;
            self.gemv_bf16_m(&self.side, v.blk_in, &a.k_proj, v.kraw, m)?;
            self.gemv_bf16_m(&self.side, v.blk_in, &a.v_proj, v.vraw, m)?;
            if qsa_pre {
                self.qsa_idx_proj_on(&self.side, a, v.blk_in, m)?;
            }
            self.ev_join.record(&self.side).map_err(s)?;
            self.gemv_lin_m(if self.fq2.is_some() { v.blk_in } else { v.xrot }, &a.q_proj, v.qrot, m)?;
            self.stream.wait_event(&self.ev_join).map_err(s)?;
        }
        let (qr, qo, kr, vr, qn, kn, meta) =
            (v.qrot, a.q_proj.out_signs, v.kraw, v.vraw, a.q_norm.ptr, a.k_norm.ptr, self.verify_meta());
        let (qb, gb) = (v.qbuf, v.gbuf);
        let kvm = if self.cfg.kv_fp16 { 1i32 } else { 0i32 };
        let near = self.slots.near_cap as i32;
        let (qi, gi_, out, mi) = (v.qbuf, v.gbuf, v.attn_out, m as i32);
        let groups = self.v8.spec_groups.borrow();
        if !groups.is_empty() {
            // C4 배치 Spec: 슬롯 그룹마다 단일 슬롯 검증창과 같은 prep+KV 기록(위치 인덱스, 롤백 불필요) + QSA 어텐션.
            let zero_ptr = 0u64;
            for g in groups.iter() {
                let kv = self.kv_layer(&g.sp, g.slot, ai);
                let (kq, ks, vq, vs, rd, meta_g) = (kv.kq, kv.ks, kv.vq, kv.vs, g.sp.rope_delta, g.meta);
                let (qr_g, kr_g, vr_g) = (g.row(qr, WIDE), g.row(kr, 512), g.row(vr, 512));
                let (qb_g, gb_g, out_g) = (g.row(qb, 4096), g.row(gb, 4096), g.row(out, 4096));
                if self.far_on() {
                    let (kqf, ksf, vqf, vsf) = (kv.kqf, kv.ksf, kv.vqf, kv.vsf);
                    let mut p = kargs![qr_g, qo, kr_g, vr_g, qn, kn, meta_g, qb_g, gb_g, kq, ks, vq, vs, kvm, zero_ptr, rd, kqf, ksf, vqf, vsf, near];
                    unsafe { self.lay.launch("qwen4_attn_prep_kv_mrope_far_f32", [18, g.m as u32, 1], 256, 0, &self.stream, &mut p)? };
                } else {
                    let mut p = kargs![qr_g, qo, kr_g, vr_g, qn, kn, meta_g, qb_g, gb_g, kq, ks, vq, vs, kvm, zero_ptr, rd];
                    unsafe { self.lay.launch("qwen4_attn_prep_kv_mrope_f32", [18, g.m as u32, 1], 256, 0, &self.stream, &mut p)? };
                }
                self.qsa_attn_group(ai, a, kv, g, qb_g, gb_g, out_g)?;
            }
            drop(groups);
            return self.attn_out_proj_m(a, m);
        }
        drop(groups);
        if self.v8.batch_on.get() {
            // C4 배치 AR: KV append·RoPE 델타·QSA 키/선택·GQA 어텐션 모두 행별 슬롯 파티션(QSA 필수).
            let kv = self.kv_slot0(ai);
            let (kq, ks, vq, vs, rd) = (kv.kq, kv.ks, kv.vq, kv.vs, self.slot_base.rope_delta);
            let (kvs, scs) = (self.slots.stride(SlotBuf::Kq) as u64, self.slots.stride(SlotBuf::Ks) as u64);
            let bm = self.batch_meta_ptr()?;
            if self.far_on() {
                let (kqf, ksf, vqf, vsf, fst) = (kv.kqf, kv.ksf, kv.vqf, kv.vsf, self.slots.far_stride() as u64);
                let mut p = kargs![qr, qo, kr, vr, qn, kn, bm, qb, gb, kq, ks, vq, vs, kvs, scs, kvm, rd, kqf, ksf, vqf, vsf, fst, near];
                unsafe { self.lay.launch("qwen4_attn_prep_kv_batch_slot_far_f32", [18, m as u32, 1], 256, 0, &self.stream, &mut p)? };
            } else {
                let mut p = kargs![qr, qo, kr, vr, qn, kn, bm, qb, gb, kq, ks, vq, vs, kvs, scs, kvm, rd];
                unsafe { self.lay.launch("qwen4_attn_prep_kv_batch_slot_f32", [18, m as u32, 1], 256, 0, &self.stream, &mut p)? };
            }
            self.qsa_attn_batch(ai, a, qi, gi_, out, m)?;
            return self.attn_out_proj_m(a, m);
        }
        let kv = self.kv_active(ai);
        let (kq, ks, vq, vs) = (kv.kq, kv.ks, kv.vq, kv.vs);
        let (zero_ptr, rd) = (0u64, self.sp().rope_delta);
        if self.far_on() {
            let (kqf, ksf, vqf, vsf) = (kv.kqf, kv.ksf, kv.vqf, kv.vsf);
            let mut p = kargs![qr, qo, kr, vr, qn, kn, meta, qb, gb, kq, ks, vq, vs, kvm, zero_ptr, rd, kqf, ksf, vqf, vsf, near];
            unsafe { self.lay.launch("qwen4_attn_prep_kv_mrope_far_f32", [18, m as u32, 1], 256, 0, &self.stream, &mut p)? };
        } else {
            let mut p = kargs![qr, qo, kr, vr, qn, kn, meta, qb, gb, kq, ks, vq, vs, kvm, zero_ptr, rd];
            unsafe { self.lay.launch("qwen4_attn_prep_kv_mrope_f32", [18, m as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        if self.qsa.is_some() {
            self.qsa_attn_inner(ai, a, v.blk_in, meta, qi, gi_, out, m, qsa_pre)?;
        } else if self.cfg.kv_fp16 {
            let mut p = kargs![qi, gi_, kq, vq, meta, out, mi];
            unsafe { self.lay.launch("qwen4_attn_decode_gate_m_f32", [16, 1, 1], 256, 0, &self.stream, &mut p)? };
        } else {
            let mut p = kargs![qi, gi_, kq, ks, vq, vs, meta, out, mi];
            unsafe { self.lay.launch("qwen4_attn_decode_gate_m_i8_f32", [16, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        self.attn_out_proj_m(a, m)
    }

    /// 어텐션 출력 `attn_out` → `o_proj` → `mixer_rot`(단일·배치 공통).
    fn attn_out_proj_m(&self, a: &crate::qwen4_weights::Qwen4FullAttn, m: usize) -> Result<u64, String> {
        let v = &self.v8.b;
        if self.fq2.is_some() {
            self.batch(&self.stream, m).dense(v.attn_out, &a.o_proj, v.mixer_rot, true)?;
        } else {
            self.rot_in2048_m(v.attn_out, a.o_proj.sign_in, v.attn_rot, 4096, m)?;
            self.gemv_lin_m(v.attn_rot, &a.o_proj, v.mixer_rot, m)?;
        }
        Ok(a.o_proj.out_signs)
    }

    fn moe_gemv_m(&self, name_prefix: &str, nw: usize, x: u64, set: &ExpertSet, y: u64) -> Result<(), String> {
        let v = &self.v8.b;
        let (ts, tr, tt, tu) = (set.streams_table(), set.s_row_table(), set.tier_table(), set.unit_table());
        let (uids, umask, nu, ids) = (v.uids, v.umask, v.n_uniq, v.top_ids);
        let (n, k) = (set.n as i32, set.k as i32);
        let mut p = kargs![x, ts, tr, tt, tu, uids, umask, nu, ids, y, n, k];
        let nm = self.nm(format!("{name_prefix}_w{nw}"));
        // 2행 타일 × 64 고유 전문가 슬롯: 블록이 32행을 맡아 x를 2타일 공유한다(mma는 타일별 누산).
        unsafe { self.fit.launch(nm, [(set.n / 32) as u32, (MM * 8) as u32, 1], (nw * 32) as u32, 0, &self.stream, &mut p) }
    }

    fn moe_m(&self, ly: &Qwen4Layer, m: usize) -> Result<(), String> {
        let v = &self.v8.b;
        let mlp = &ly.mlp;
        let mi = m as i32;
        // 공유 전문가(보조 스트림): gate/up+SwiGLU → down
        self.ev_fork.record(&self.stream).map_err(s)?;
        self.side.wait_event(&self.ev_fork).map_err(s)?;
        if self.fq2.is_some() {
            self.batch(&self.side, m).shared(mlp, v.blk_in, v.kraw, v.vraw, v.sh_h, v.y_sh)?;
        } else {
            {
                let (x, wg, wu, sh) = (v.blk_in, mlp.shared_gate_proj.ptr, mlp.shared_up_proj.ptr, v.sh_h);
                let mut p = kargs![x, wg, wu, sh, mi];
                unsafe { self.fit.launch("qwen4_shared_gu_swiglu_tc_bf16_m", [32, 1, 1], 128, 0, &self.side, &mut p)? };
            }
            self.gemv_bf16_m(&self.side, v.sh_h, &mlp.shared_down_proj, v.y_sh, m)?;
        }
        self.ev_join.record(&self.side).map_err(s)?;
        // 라우터(M행 BF16 TC 로짓) + top-8/합집합/공유 게이트
        {
            let (x, wr, wsg, lg, ids, tw, sg) =
                (v.blk_in, mlp.gate.ptr, mlp.shared_expert_gate.ptr, v.router_logits, v.top_ids, v.top_w, v.sg);
            let (uids, umask, nu) = (v.uids, v.umask, v.n_uniq);
            let (ni, ki) = (256i32, 2048i32);
            let mut p = kargs![x, wr, lg, ni, ki, mi];
            unsafe { self.fit.launch("qwen4_gemv_bf16_tc_m8_w16", [16, 1, 1], 512, 0, &self.stream, &mut p)? };
            let mut p = kargs![x, wsg, lg, ids, tw, sg, uids, umask, nu, mi];
            unsafe { self.fit.launch("qwen4_moe_router_top8_m_f32", [1, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        if self.fq2.is_some() {
            self.batch(&self.stream, m)
                .uniq(v.uids, v.umask, v.n_uniq)
                .routed(mlp, v.blk_in, v.top_ids, v.y_gu, v.y_dn)?;
        } else {
            let gu = &mlp.gate_up;
            self.moe_gemv_m("qwen4_moe_gemv_tc_gu", self.cfg.gu_nw, v.xrot, gu, v.y_gu)?;
            let dn = &mlp.down;
            {
                let (ygu, ids, osg, dsin, xdn) = (v.y_gu, v.top_ids, gu.out_signs_table(), dn.sign_in_table(), v.xdn);
                let mut p = kargs![ygu, ids, osg, dsin, xdn];
                unsafe { self.fit.launch("qwen4_moe_swiglu_rht_f32", [8, m as u32, 1], 256, 0, &self.stream, &mut p)? };
            }
            self.moe_gemv_m("qwen4_moe_gemv_tc_dn", self.cfg.dn_nw, v.xdn, dn, v.y_dn)?;
        }
        let dn = &mlp.down;
        self.stream.wait_event(&self.ev_join).map_err(s)?;
        let (ydn, ids, tw, dos, ysh, sg, bo) = (v.y_dn, v.top_ids, v.top_w, dn.out_signs_table(), v.y_sh, v.sg, v.blk_moe);
        let mut p = kargs![ydn, ids, tw, dos, ysh, sg, bo];
        unsafe { self.fit.launch("qwen4_moe_down_reduce_f32", [16, m as u32, 1], 256, 0, &self.stream, &mut p) }
    }

    fn ple_m(&self, m: usize) -> Result<(), String> {
        let v = &self.v8.b;
        let p = self.w.ple.as_ref().ok_or("PLE 없음")?;
        if p.key_proj.sign_in != p.value_proj.sign_in {
            return Err("PLE key/value sign_in이 다르다".into());
        }
        if self.fq2.is_some() {
            let batch = self.batch(&self.stream, m);
            batch.dense_group(v.inbuf + OFF8_PLE, &[(&p.key_proj, v.key_rot, true), (&p.value_proj, v.val_rot, true)])?;
        } else {
            self.rot_in2048_m(v.inbuf + OFF8_PLE, p.key_proj.sign_in, v.emb_rot, PLE_DIM, m)?;
            self.ev_fork.record(&self.stream).map_err(s)?;
            self.side.wait_event(&self.ev_fork).map_err(s)?;
            self.gemv_lin_m_on(&self.side, v.emb_rot, &p.value_proj, v.val_rot, m)?;
            self.ev_join.record(&self.side).map_err(s)?;
            self.gemv_lin_m(v.emb_rot, &p.key_proj, v.key_rot, m)?;
            self.stream.wait_event(&self.ev_join).map_err(s)?;
        }
        let (res, kr, vr, ko, vo) = (v.res, v.key_rot, v.val_rot, p.key_proj.out_signs, p.value_proj.out_signs);
        let groups = self.v8.spec_groups.borrow();
        if !groups.is_empty() {
            // C4 배치 Spec: 앞단(전 그룹 히스토리 기록) → 뒷단(창 내 앞선 위치 포함 conv), 슬롯 그룹별 단일 슬롯 커널.
            let (nk, nq, nc, cw, gs) = (p.norm_key.ptr, p.norm_query.ptr, p.norm_conv.ptr, p.conv1d.ptr, v.ple_gated);
            for mode in [1i32, 2i32] {
                for g in groups.iter() {
                    let (res_g, kr_g, vr_g, gs_g) = (g.row(res, WIDE), g.row(kr, WIDE), g.row(vr, D), g.row(gs, WIDE));
                    let (hist, meta_g) = (g.sp.ple_hist, g.meta);
                    let mut a = kargs![res_g, kr_g, vr_g, ko, vo, nk, nq, nc, cw, hist, meta_g, gs_g, mode];
                    unsafe { self.lay.launch("qwen4_ple_fused_f32", [1, g.m as u32, 1], 1024, 0, &self.stream, &mut a)? };
                }
            }
            return Ok(());
        }
        drop(groups);
        if self.v8.batch_on.get() {
            // C4 배치 AR: 슬롯별 PLE conv 히스토리(행 = 다른 슬롯이라 앞단·뒷단 사이 행 간 의존 없음, AR M=1과 같은 2런치).
            let (nk, nq, nc, cw, hist, gs) = (p.norm_key.ptr, p.norm_query.ptr, p.norm_conv.ptr, p.conv1d.ptr, self.slot_base.ple_hist, v.ple_gated);
            let (hs, bm) = (self.slots.stride(SlotBuf::PleHist) as u64, self.batch_meta_ptr()?);
            for mode in [1i32, 2i32] {
                let mut a = kargs![res, kr, vr, ko, vo, nk, nq, nc, cw, hist, hs, bm, gs, mode];
                unsafe { self.lay.launch("qwen4_ple_fused_batch_slot_f32", [1, m as u32, 1], 1024, 0, &self.stream, &mut a)? };
            }
            return Ok(());
        }
        let (nk, nq, nc, cw, hist, meta, gs) =
            (p.norm_key.ptr, p.norm_query.ptr, p.norm_conv.ptr, p.conv1d.ptr, self.sp().ple_hist, self.verify_meta(), v.ple_gated);
        for mode in [1i32, 2i32] {
            let mut a = kargs![res, kr, vr, ko, vo, nk, nq, nc, cw, hist, meta, gs, mode];
            unsafe { self.lay.launch("qwen4_ple_fused_f32", [1, m as u32, 1], 1024, 0, &self.stream, &mut a)? };
        }
        Ok(())
    }

    fn head_m(&self, pend: Option<Pend>, m: usize) -> Result<(), String> {
        let v = &self.v8.b;
        let (fm, lm) = self.w.output()?;
        let (pb, pi, po) = pend.map_or((0, 0, 0), |p| (p.blk, p.inj, p.osign));
        let (res, hcn, zero, xn, xr) = (v.res, fm.hc_norm.ptr, 0u64, v.xn, v.xr);
        let mut p = kargs![res, pb, pi, po, hcn, zero, xn, xr];
        unsafe { self.lay.launch("qwen4_hc_norm_rht_m8_f32", [1, m as u32, 1], 512, 0, &self.stream, &mut p)? };
        self.gemv_bf16_m(&self.stream, v.xn, &fm.down, v.lo, m)?;
        let (lo, lo2) = (v.lo, v.lo2);
        let mut p = kargs![lo, zero, zero, lo2];
        unsafe { self.lay.launch("qwen4_hc_mid_f32", [1, m as u32, 1], 64, 0, &self.stream, &mut p)? };
        self.gemv_bf16_m(&self.stream, v.lo2, &fm.up, v.gate_rot, m)?;
        let (gr, xn2, hf, hr, lsg) = (v.gate_rot, v.xn, v.hfin, v.hrot, if self.fq2.is_some() { 0 } else { lm.sign_in });
        let mut p = kargs![gr, zero, xn2, lsg, hf, hr, zero];
        unsafe { self.lay.launch("qwen4_hc_mix_out_f32", [1, m as u32, 1], 1024, 0, &self.stream, &mut p)? };
        let alpha = self.alpha.get();
        // KO-Gate rank-1 헤드 융합: FITQ2는 lm_head 에필로그(H14), FITQ1은 plain8 TC 커널.
        let fused_kg = alpha != 0.0
            && m <= MM
            && self.w.ko_gate.as_ref().is_some_and(|kg| kg.rank == 1)
            && (self.fq2.is_some() || (matches!(lm.kind, LinearKind::Plain8) && lm.n % 64 == 0 && lm.k % 1024 == 0));
        if fused_kg {
            let kg = self.w.ko_gate.as_ref().ok_or("ko_gate_rank1.bin 없음")?;
            let (h, vv, vh, hid) = (v.hfin, kg.v.as_raw(), v.kg_vh, kg.hidden as i32);
            let mut p = kargs![h, vv, vh, hid, alpha];
            unsafe { self.fit.launch("qwen4_ko_gate_vh_f32", [m as u32, 1, 1], 256, 0, &self.stream, &mut p)? };
            if self.fq2.is_some() {
                self.batch(&self.stream, m).dense_kg(v.hfin, lm, v.logits, vh, kg.u.as_raw())?;
                return self.head_argmax(m);
            }
            let (xr, data, s_row, lg, kgu, ni, ki, mi) =
                (v.hrot, lm.data, lm.s_row, v.logits, kg.u.as_raw(), lm.n as i32, lm.k as i32, m as i32);
            let mut p = kargs![xr, data, s_row, lg, vh, kgu, ni, ki, mi];
            unsafe {
                self.fit.launch(
                    "qwen4_fitq_gemv_plain8_tc_t4k1_s1024_kg_m8",
                    [(lm.n / 64) as u32, 1, 1],
                    128,
                    0,
                    &self.stream,
                    &mut p,
                )?
            };
        } else {
            self.gemv_lin_m(if self.fq2.is_some() { v.hfin } else { v.hrot }, lm, v.logits, m)?;
            if alpha != 0.0 {
                let kg = self.w.ko_gate.as_ref().ok_or("ko_gate_rank1.bin 없음")?;
                let (h, vv, u, lg, hid, voc, rk) =
                    (v.hfin, kg.v.as_raw(), kg.u.as_raw(), v.logits, kg.hidden as i32, kg.vocab as i32, kg.rank as i32);
                let mut p = kargs![h, vv, u, lg, hid, voc, rk, alpha];
                unsafe {
                    self.fit.launch("qwen4_apply_ko_gate_f32", [VOCAB.div_ceil(256) as u32, m as u32, 1], 256, 0, &self.stream, &mut p)?
                };
            }
        }
        self.head_argmax(m)
    }

    fn head_argmax(&self, m: usize) -> Result<(), String> {
        let v = &self.v8.b;
        if self.v8.skip_argmax.get() {
            return Ok(());
        }
        let (lg, pv, pidx, nt, n) = (v.logits, v.part_val, v.part_idx, v.next_tok, VOCAB as i32);
        let mut p = kargs![lg, n, pv, pidx];
        unsafe { self.lay.launch("qwen4_argmax_part_f32", [256, m as u32, 1], 256, 0, &self.stream, &mut p)? };
        let mut p = kargs![pv, pidx, nt];
        unsafe { self.lay.launch("qwen4_argmax_final_f32", [m as u32, 1, 1], 256, 0, &self.stream, &mut p) }
    }

    /// 청크 프리필 마무리: 청크 마지막 행(잔차 `res_row`, 대기 중인 MoE 출력 `blk_row`, inject `inj_row`)을 검증창 행 0으로 복사하고
    /// head(최종 믹서·lm_head·KO-Gate·argmax)를 M=1로 실행한다. 결과는 `read_verify_tokens(1)`/`read_verify_logits(1)`로 읽는다.
    pub(crate) fn head_last_row(&self, res_row: u64, blk_row: u64, inj_row: u64) -> Result<(), String> {
        let v = &self.v8.b;
        self.drv.memcpy_dtod_async_at(v.res, res_row, WIDE * 4, &self.stream).map_err(s)?;
        self.drv.memcpy_dtod_async_at(v.blk_moe, blk_row, D * 4, &self.stream).map_err(s)?;
        self.drv.memcpy_dtod_async_at(v.inj_m, inj_row, 16, &self.stream).map_err(s)?;
        self.head_m(Some(Pend { blk: v.blk_moe, inj: v.inj_m, osign: 0 }), 1)
    }

    /// 검증창 한 번(토큰 M개)의 전 과정을 스트림에 쌓는다(이거·캡처 공통).
    pub(crate) fn enqueue_m(&self, m: usize, stop: Option<(usize, u32)>) -> Result<(), String> {
        let v = &self.v8.b;
        if self.w.stage.load_embed {
            let (emb, res) = (v.inbuf, v.res);
            let mut p = kargs![emb, res];
            unsafe { self.lay.launch("qwen4_embed_init_m_f32", [32, m as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        let mut pend: Option<Pend> = None;
        for (l, ly) in self.w.layers.iter().enumerate() {
            if self.w.ple.as_ref().is_some_and(|p| p.layer == ly.index) {
                if let Some(p) = pend.take() {
                    // 대기 중인 블록 출력을 잔차에 즉시 반영(PLE가 잔차를 읽는다): 역회전 → combine
                    let (blk, inj) = if p.osign != 0 {
                        self.rht_out_m(p.blk, p.osign, v.blk_attn, D, m)?;
                        (v.blk_attn, p.inj)
                    } else {
                        (p.blk, p.inj)
                    };
                    self.combine_rows(v.res, blk, inj, m)?;
                }
                self.ple_m(m)?;
            }
            let rot_sign = match &ly.mixer {
                Qwen4Mixer::Gdn(g) => g.in_proj_qkv.sign_in,
                Qwen4Mixer::Full(a) => a.q_proj.sign_in,
            };
            self.hc_mix_m(&ly.attn_hc, pend.take(), v.inj_a, rot_sign, self.v8.tap_ptr(ly.index), m)?;
            if stop == Some((l, 1)) {
                return Ok(());
            }
            let osign = match &ly.mixer {
                Qwen4Mixer::Gdn(g) => self.gdn_m(l, g, m)?,
                Qwen4Mixer::Full(a) => self.full_attn_m(l, a, m)?,
            };
            if stop == Some((l, 2)) {
                return Ok(());
            }
            pend = Some(Pend { blk: v.mixer_rot, inj: v.inj_a, osign });
            let gu_sign = ly.mlp.gate_up.sign_in[0];
            self.hc_mix_m(&ly.mlp_hc, pend.take(), v.inj_m, gu_sign, 0, m)?;
            if stop == Some((l, 3)) {
                return Ok(());
            }
            self.moe_m(ly, m)?;
            if stop == Some((l, 4)) {
                return Ok(());
            }
            pend = Some(Pend { blk: v.blk_moe, inj: v.inj_m, osign: 0 });
        }
        // 마지막 층(39)의 탭(= 최종 믹서 입력)은 TAP_LAYERS에 없으므로(최대 35) 별도 처리 불필요.
        if self.v8.skip_head.get() {
            return Ok(()); // 마지막 층 출력은 head만 소비한다(KV·링·GDN 캐시는 층 안에서 이미 기록됨)
        }
        if let Some(fq) = &self.fq2 {
            fq.clear_blk_cache();
        }
        if !self.w.stage.load_head {
            return self.combine_rows(v.res, v.blk_moe, v.inj_m, m);
        }
        self.head_m(pend, m)
    }

    // ───────────────────────────── 호스트 입력 ─────────────────────────────

    /// 윈도 토큰 `tokens[pos..pos+m]`의 입력(임베딩·PLE)을 핀드 링에 쓰고 디바이스 `inbuf`로 비동기 복사한다.
    fn upload_inputs_m(&self, tokens: &[u32], pos: usize, m: usize) -> Result<(), String> {
        if m == 0 || m > MM || pos + m > tokens.len() {
            return Err(format!("검증창 범위 오류: pos {pos} m {m} tokens {}", tokens.len()));
        }
        if pos + m > self.cfg.max_ctx {
            return Err(format!("max_ctx {} 초과: {}", self.cfg.max_ctx, pos + m));
        }
        let vs = &self.v8;
        let ring = vs.pin_ring.get();
        vs.pin_ring.set((ring + 1) % PIN_RING);
        if vs.pin_used[ring].get() {
            vs.pin_events[ring].synchronize().map_err(s)?;
        }
        let t0 = Instant::now(); // 핀드 링 대기(GPU 큐 백로그)는 호스트 준비 시간에서 제외
        {
            let mut ps = vs.pinned.borrow_mut();
            let buf = ps[ring].as_mut_slice();
            // 임베딩 1 + PLE 16행/토큰을 고정 풀로 병렬 조회(콜드 PLE 메이저 폴트를 큐 깊이만큼 겹침, 값은 직렬과 비트 동일).
            if self.w.stage.load_embed {
                self.fill_host_rows(tokens, pos, m, buf, OFF8_PLE as usize)?;
                if m < MM {
                    buf[m * D * 4..MM * D * 4].fill(0);
                    let po0 = OFF8_PLE as usize + m * PLE_DIM * 4;
                    let po1 = OFF8_PLE as usize + MM * PLE_DIM * 4;
                    buf[po0..po1].fill(0);
                }
            }
            let mo = if self.w.stage.load_embed { OFF8_META as usize } else { 0 };
            buf[mo..mo + 4].copy_from_slice(&(pos as i32).to_le_bytes());
            buf[mo + 4..mo + 8].copy_from_slice(&(m as i32).to_le_bytes());
            buf[mo + 8..mo + 12].copy_from_slice(&(m as i32).to_le_bytes()); // 기본 수락 길이 = m
        }
        self.host_prep_s.set(self.host_prep_s.get() + t0.elapsed().as_secs_f64());
        let ps = vs.pinned.borrow();
        self.drv
            .memcpy_h2d_async_at(vs.b.inbuf, ps[ring].as_slice(), &self.stream)
            .map_err(s)?;
        vs.pin_events[ring].record(&self.stream).map_err(s)?;
        vs.pin_used[ring].set(true);
        Ok(())
    }

    // ───────────────────────────── 공개 API ─────────────────────────────

    /// 검증창을 이거로 실행한다: 토큰 `tokens[pos..pos+m]`을 위치 `pos..pos+m`에 한 번에 처리한다.
    /// GDN 상태 S는 전진하지 않는다(`commit_accepted` 필요). KV·conv 링·PLE 히스토리는 기록된다.
    pub fn verify_eager(&self, tokens: &[u32], pos: usize, m: usize) -> Result<(), String> {
        self.upload_inputs_m(tokens, pos, m)?;
        self.enqueue_m(m, None)
    }

    /// 디버그: `(layer, stage)` 직후 중단(1 = attn HC, 2 = 토큰믹서, 3 = mlp HC, 4 = MoE). 중간 버퍼는 `read_buf8`로 읽는다.
    pub fn verify_stop(&self, tokens: &[u32], pos: usize, m: usize, layer: usize, stage: u32) -> Result<(), String> {
        self.upload_inputs_m(tokens, pos, m)?;
        self.enqueue_m(m, Some((layer, stage)))
    }

    /// 디버그: 검증창 중간 버퍼 `[m][행 길이]`.
    pub fn read_buf8(&self, name: &str, m: usize) -> Result<Vec<f32>, String> {
        let b = &self.v8.b;
        let (addr, n) = match name {
            "res" => (b.res, WIDE),
            "xn" => (b.xn, WIDE),
            "blk_in" => (b.blk_in, D),
            "xrot" => (b.xrot, D),
            "inj_a" => (b.inj_a, 4),
            "inj_m" => (b.inj_m, 4),
            "qkv" => (b.qkv, WIDE),
            "zbuf" => (b.zbuf, 4096),
            "gated" => (b.gated, 4096),
            "mixer_rot" => (b.mixer_rot, D),
            "blk_moe" => (b.blk_moe, D),
            "y_sh" => (b.y_sh, D),
            "sh_h" => (b.sh_h, 512),
            "lo" => (b.lo, 256),
            "lo2" => (b.lo2, 256),
            "gate_rot" => (b.gate_rot, WIDE),
            "xr" => (b.xr, WIDE),
            "top_w" => (b.top_w, 8),
            "y_gu" => (b.y_gu, 8192),
            "xdn" => (b.xdn, 4096),
            "y_dn" => (b.y_dn, 16384),
            "attn_out" => (b.attn_out, 4096),
            "qbuf" => (b.qbuf, 4096),
            _ => return Err(format!("알 수 없는 버퍼 {name}")),
        };
        self.read_f32(addr, n * m)
    }

    /// 디버그: 검증창 라우터 결과(top ids `[m][8]`, 고유 전문가 수).
    pub fn read_router8(&self, m: usize) -> Result<(Vec<i32>, i32), String> {
        self.synchronize()?;
        let mut raw = vec![0u8; 4 * 8 * m];
        self.drv.memcpy_d2h_async_at(&mut raw, self.v8.b.top_ids, &self.stream).map_err(s)?;
        let mut nu = vec![0u8; 4];
        self.drv.memcpy_d2h_async_at(&mut nu, self.v8.b.n_uniq, &self.stream).map_err(s)?;
        self.synchronize()?;
        let ids = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok((ids, i32::from_le_bytes([nu[0], nu[1], nu[2], nu[3]])))
    }

    /// PP는 단일 GPU FITQ2 AR과 같은 in-place GDN 커밋을 캡처 없이 양쪽에서 실행한다.
    pub fn step_pp(&self, dst: &Self, bridge: &mut crate::pp::PpBridge<'d>, tokens: &[u32], pos: usize) -> Result<(), String> {
        self.check_pp_pair(dst)?;
        self.ar_v8.set(true);
        self.upload_inputs_m(tokens, pos, 1)?;
        self.enqueue_ar_commit()?;
        self.pp_transfer(dst, bridge, self.v8.b.res, dst.v8.b.res, 1)?;
        dst.ar_v8.set(true);
        dst.upload_inputs_m(tokens, pos, 1)?;
        dst.enqueue_ar_commit()
    }

    fn enqueue_ar_commit(&self) -> Result<(), String> {
        self.v8.ar_commit.set(true);
        let result = self.enqueue_m(1, None);
        self.v8.ar_commit.set(false);
        result
    }

    /// AR M=1(FITQ1·FITQ2 공통): 검증창(M=8)과 동일한 커널·누적 순서로 단일 토큰을 실행하고 GDN 상태를 전진시킨다.
    pub(crate) fn step_verify_ar_graph(&self, tokens: &[u32], pos: usize) -> Result<(), String> {
        self.upload_inputs_m(tokens, pos, 1)?;
        if self.graph.borrow().is_none() {
            self.synchronize()?;
            self.stream.begin_capture(StreamCaptureMode::ThreadLocal).map_err(s)?;
            // AR은 토큰을 항상 수락하므로 GDN rec가 S를 제자리 전진시킨다(H5: replay(k=1)와 비트 동일, 60 MiB 재읽기 제거).
            let r = if self.fq2.is_some() {
                self.enqueue_ar_commit()
            } else {
                self.enqueue_m(1, None).and_then(|()| self.commit_window_all())
            };
            let g = self.stream.end_capture().map_err(s)?;
            r?;
            let exec = g.instantiate(0).map_err(s)?;
            *self.graph.borrow_mut() = Some(exec);
        }
        let gr = self.graph.borrow();
        gr.as_ref().unwrap().launch(&self.stream).map_err(s)
    }

    /// 검증창을 CUDA Graph로 실행한다(M별 첫 호출 시 캡처).
    pub fn verify_graph(&self, tokens: &[u32], pos: usize, m: usize) -> Result<(), String> {
        self.upload_inputs_m(tokens, pos, m)?;
        if !self.v8.graphs.borrow().contains_key(&m) {
            self.synchronize()?;
            self.stream.begin_capture(StreamCaptureMode::ThreadLocal).map_err(s)?;
            let r = self.enqueue_m(m, None);
            let g = self.stream.end_capture().map_err(s)?;
            r?;
            let exec = g.instantiate(0).map_err(s)?;
            self.v8.graphs.borrow_mut().insert(m, exec);
        }
        let gr = self.v8.graphs.borrow();
        gr[&m].launch(&self.stream).map_err(s)
    }

    /// 프리필 중간 창: lm_head·argmax 없이 검증창 그래프를 재생한다(M별 별도 캐시 키 `m + 64`).
    pub fn verify_graph_nohead(&self, tokens: &[u32], pos: usize, m: usize) -> Result<(), String> {
        self.upload_inputs_m(tokens, pos, m)?;
        let key = m + 64;
        if !self.v8.graphs.borrow().contains_key(&key) {
            self.synchronize()?;
            self.v8.skip_head.set(true);
            self.stream.begin_capture(StreamCaptureMode::ThreadLocal).map_err(s)?;
            let r = self.enqueue_m(m, None);
            let g = self.stream.end_capture().map_err(s);
            self.v8.skip_head.set(false);
            let g = g?;
            r?;
            let exec = g.instantiate(0).map_err(s)?;
            self.v8.graphs.borrow_mut().insert(key, exec);
        }
        let gr = self.v8.graphs.borrow();
        gr[&key].launch(&self.stream).map_err(s)
    }

    /// T>0 샘플링 검증창: 불필요한 argmax 2커널(7.95 MB 스캔) 없이 로짓까지만 계산한다(캐시 키 `m + 128`).
    pub fn verify_graph_noargmax(&self, tokens: &[u32], pos: usize, m: usize) -> Result<(), String> {
        self.upload_inputs_m(tokens, pos, m)?;
        let key = m + 128;
        if !self.v8.graphs.borrow().contains_key(&key) {
            self.synchronize()?;
            self.v8.skip_argmax.set(true);
            self.stream.begin_capture(StreamCaptureMode::ThreadLocal).map_err(s)?;
            let r = self.enqueue_m(m, None);
            let g = self.stream.end_capture().map_err(s);
            self.v8.skip_argmax.set(false);
            let g = g?;
            r?;
            let exec = g.instantiate(0).map_err(s)?;
            self.v8.graphs.borrow_mut().insert(key, exec);
        }
        let gr = self.v8.graphs.borrow();
        gr[&key].launch(&self.stream).map_err(s)
    }

    /// 방금 실행한 창의 **전체 m행**을 수락한 것으로 GDN 상태를 전진시킨다(메타 수락 길이 = m 기본값 사용, H2D·동기화 없음).
    pub fn commit_window_all(&self) -> Result<(), String> {
        let vs = &self.v8;
        let (sa, cache, meta, ng) = (self.sp().gdn_s, vs.b.gdn_cache, self.verify_meta(), vs.n_gdn as u32);
        let mut p = kargs![sa, cache, meta];
        unsafe { self.lay.launch("qwen4_gdn_replay_f32", [32, ng, 1], 256, 0, &self.stream, &mut p) }
    }

    /// 수락 길이 `k`(1..=M)로 GDN 상태를 정확히 `pos + k` 시점으로 비동기 전진시킨다(H2D·동기화 0회).
    pub fn commit_accepted(&self, k: usize) -> Result<(), String> {
        if k > MM {
            return Err(format!("수락 길이 {k} > {MM}"));
        }
        let vs = &self.v8;
        let (sa, cache, ki, ng) = (self.sp().gdn_s, vs.b.gdn_cache, k as i32, vs.n_gdn as u32);
        let mut p = kargs![sa, cache, ki];
        unsafe { self.lay.launch("qwen4_gdn_replay_k_f32", [32, ng, 1], 256, 0, &self.stream, &mut p) }
    }

    /// 배치 Spec 커밋(C4-P26-2B): 그룹 `(slot, row0, acc)`마다 슬롯 GDN 상태 S를 그 그룹 캐시 행 `row0..row0+acc`로
    /// 정확히 `pos + acc` 시점까지 전진시킨다(단일 슬롯 `commit_accepted`와 같은 커널·산술, 롤백 복사 0 B).
    /// conv 링·PLE 히스토리·KV·QSA 키는 위치 인덱스라 거절 행은 다음 라운드가 덮어쓴다(단일 슬롯 검증과 같은 계약).
    pub fn commit_batch_spec(&self, commits: &[(usize, usize, usize)]) -> Result<(), String> {
        let vs = &self.v8;
        let ng = vs.n_gdn as u32;
        for &(slot, row0, acc) in commits {
            if acc == 0 || row0 + acc > MM {
                return Err(format!("배치 Spec 커밋 범위 오류: 행 {row0} + 수락 {acc} > {MM}"));
            }
            let sa = self.slot_base.at(&self.slots, slot)?.gdn_s;
            let cache = vs.b.gdn_cache + (row0 * 32 * GDN_CACHE_ROW * 4) as u64;
            let ki = acc as i32;
            let mut p = kargs![sa, cache, ki];
            unsafe { self.lay.launch("qwen4_gdn_replay_k_f32", [32, ng, 1], 256, 0, &self.stream, &mut p)? };
        }
        Ok(())
    }

    /// `commit_accepted(k)`를 보조 스트림(`side`)에서 비동기 실행해 `dr.ctx_run`과 병렬 겹침(-0.16 ms/rnd).
    /// 다음 타깃 검증 전에 반드시 [`Self::wait_side`]로 합류해야 한다.
    pub fn commit_accepted_on_side(&self, k: usize) -> Result<(), String> {
        if k > MM {
            return Err(format!("수락 길이 {k} > {MM}"));
        }
        self.ev_fork.record(&self.stream).map_err(s)?;
        self.side.wait_event(&self.ev_fork).map_err(s)?;
        let vs = &self.v8;
        let (sa, cache, ki, ng) = (self.sp().gdn_s, vs.b.gdn_cache, k as i32, vs.n_gdn as u32);
        let mut p = kargs![sa, cache, ki];
        unsafe { self.lay.launch("qwen4_gdn_replay_k_f32", [32, ng, 1], 256, 0, &self.side, &mut p)? };
        self.ev_join.record(&self.side).map_err(s)
    }

    /// [`Self::commit_accepted_on_side`] 작업을 메인 스트림에 합류시킨다(GPU 측 비동기 대기).
    pub fn wait_side(&self) -> Result<(), String> {
        self.stream.wait_event(&self.ev_join).map_err(s)
    }

    /// 검증창 argmax 토큰 M개를 읽는다(4·M B D2H).
    pub fn read_verify_tokens(&self, m: usize) -> Result<Vec<u32>, String> {
        let mut out = self.v8.pinned_out.borrow_mut();
        self.drv
            .memcpy_d2h_async_at(&mut out.as_mut_slice()[..4 * m], self.v8.b.next_tok, &self.stream)
            .map_err(s)?;
        self.synchronize()?;
        let b = out.as_slice();
        Ok((0..m).map(|i| i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]) as u32).collect())
    }

    /// 검증창 로짓 `[m][VOCAB]`.
    pub fn read_verify_logits(&self, m: usize) -> Result<Vec<f32>, String> {
        self.read_f32(self.v8.b.logits, m * VOCAB)
    }

    /// DFlash2 탭 버퍼 `[M][5·2048]` f32의 디바이스 주소(M=1 AR은 행 0만 기록). 드래프터가 D2H/H2D 없이 직접 소비한다(Phase 2A-2).
    pub fn taps_ptr(&self) -> u64 {
        self.v8.b.taps
    }

    /// DFlash2 탭 `[m][5·2048]` (`set_taps(true)` 이후 실행분).
    pub fn read_taps(&self, m: usize) -> Result<Vec<f32>, String> {
        self.read_f32(self.v8.b.taps, m * TAP_STRIDE)
    }

    /// 탭 기록 토글(AR M=1·검증창 공통). 토글하면 캡처된 그래프를 폐기한다(보관 중인 다른 슬롯 그래프 포함).
    pub fn set_taps(&self, on: bool) {
        self.v8.set_taps(on);
        *self.graph.borrow_mut() = None;
        self.clear_stored_graphs();
        if let Some(t) = self.t16.borrow().as_ref() {
            t.clear_graphs();
        }
    }

    /// 새 시퀀스 시작 시 호출: 검증창 라우터 카운터를 0으로 되돌린다(링·히스토리·GDN S는 `reset()`이 비운다).
    pub(crate) fn reset_verify(&self) -> Result<(), String> {
        zero_fill(self.drv, &self.stream, self.v8.b.counter, 16)?;
        zero_fill(self.drv, &self.stream, self.v8.b.n_uniq, 16)
    }

    /// 캡처된 검증 그래프 수(디버그/보고용).
    pub fn verify_graph_count(&self) -> usize {
        self.v8.graphs.borrow().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_gpu_exec::PLE_HIST_SLOTS;

    #[test]
    fn tap_layers_match_dflash2_target_layer_ids() {
        // RadixArk Qwen4-35B-A3B-Dflash2 config.json dflash_config.target_layer_ids
        assert_eq!(TAP_LAYERS, [19, 23, 27, 31, 35]);
        assert_eq!(TAP_STRIDE, 5 * 2048);
    }

    #[test]
    fn verify_input_layout_matches_kernel_meta_offsets() {
        // [emb 8×2048 f32][ple 8×2048 f32][meta: pos, M, k, pad]
        assert_eq!(OFF8_PLE, 65_536);
        assert_eq!(OFF8_META, 131_072);
        assert_eq!(INBUF8_BYTES, 131_072 + 16);
    }

    #[test]
    fn rollback_free_rings_cover_window_and_history() {
        // GDN conv 링: 창 M 슬롯 + 과거 3슬롯이 서로 겹치지 않아야 롤백이 무료다. PLE 히스토리: 창 M + 과거 9토큰.
        assert!(GDN_RING_SLOTS >= MM + 3);
        assert!(PLE_HIST_SLOTS >= MM + 9);
        assert!(GDN_RING_SLOTS.is_power_of_two() && PLE_HIST_SLOTS.is_power_of_two());
    }

    #[test]
    fn gdn_cache_row_holds_k_v_decay_beta() {
        assert_eq!(GDN_CACHE_ROW, 128 + 128 + 2);
    }
}
