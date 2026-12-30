//! Qwen4 FITQ 2.0의 AR·검증·프리필 공통 실행 경로.
//! 입력은 항상 원본 FP32 기저. 후속 커널이 H128을 융합하는 곳만 rot_out=0으로 지연한다.
use std::cell::Cell;
use std::ffi::c_void;

use crate::driver::{CudaDriver, CudaStream, DeviceBuf};
use crate::qwen4_cublas::CublasF16;
use crate::qwen4_gpu_exec::{dev_alloc, kargs, KMod, Pend, Qwen4Exec};
use crate::qwen4_weights::{GpuLinear, Qwen4Hc, Qwen4Mlp};

/// 전역 층 번호를 유지하고 PLE와 임베딩은 첫 구간만 읽는다.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Stage {
    pub(crate) layers: std::ops::Range<usize>,
    pub(crate) load_embed: bool,
    pub(crate) load_ple: bool,
    pub(crate) load_head: bool,
}

impl Qwen4Stage {
    pub const LAYERS: usize = crate::qwen4_gpu_exec::N_LAYERS;
    pub const FULL_INTERVAL: usize = 4;
    pub const PLE_LAYER: usize = 1;

    pub(crate) fn all() -> Self {
        Self { layers: 0..Self::LAYERS, load_embed: true, load_ple: true, load_head: true }
    }

    pub fn partition(plan: &crate::pp::PpPlan) -> Result<[Self; 2], String> {
        if plan.n_layers != Self::LAYERS || plan.split >= Self::LAYERS || plan.split <= Self::PLE_LAYER {
            return Err(format!("Qwen4 DS_PP_SPLIT={} 오류: PLE(층 1)는 첫 GPU에 있어야 하므로 2..=39 필요", plan.split));
        }
        Ok([0, 1].map(|i| Self {
            layers: plan.stage_range(i),
            load_embed: i == 0,
            load_ple: i == 0,
            load_head: i == 1,
        }))
    }

    pub fn full_count(&self) -> usize {
        self.layers.end / Self::FULL_INTERVAL - self.layers.start / Self::FULL_INTERVAL
    }

    /// 전역 번호를 실행기 내부 GDN 또는 FullAttn 풀의 0 기반 번호로 변환한다.
    pub(crate) fn local_index(&self, global: usize) -> (bool, usize) {
        let prior_full = global / Self::FULL_INTERVAL - self.layers.start / Self::FULL_INTERVAL;
        if (global + 1) % Self::FULL_INTERVAL == 0 {
            (true, prior_full)
        } else {
            (false, global - self.layers.start - prior_full)
        }
    }

    pub(crate) fn layout(&self, slots: usize, ctx: usize, fp16: bool, near: usize) -> Result<crate::qwen4_slots::SlotLayout, String> {
        let na = self.full_count();
        let mut layout = crate::qwen4_slots::SlotLayout::new(slots, ctx, na, self.layers.len() - na, fp16)?;
        layout.has_ple = self.load_ple;
        layout.with_near(near)
    }

    pub(crate) fn includes(&self, name: &str) -> bool {
        if name == "model.language_model.embed_tokens.weight" {
            return self.load_embed;
        }
        if let Some(rest) = name.strip_prefix("model.language_model.layers.") {
            return rest.split_once('.').is_some_and(|(index, suffix)| {
                index.parse::<usize>().is_ok_and(|i| self.layers.contains(&i))
                    && (self.load_ple || !suffix.starts_with("ple."))
            });
        }
        // 최종 HC 믹서와 lm_head. 비전·MTP·부호는 별도 역할 필터에서 처리한다.
        self.load_head
    }
}

pub(crate) struct Fitq2Exec<'d> {
    k: KMod<'d>,
    /// `fitq2_prefill_sm86`: 디코드에서도 쓰는 융합 커널(GDN 게이트+H128+A8, H2).
    pf2: KMod<'d>,
    main: u64,
    side: u64,
    /// `hc_up_mix_quant`가 사전에 RHT128+A8 양자화해 두는 `blk_in[M,2048]` 전용 버퍼(main/side 무경합 공유).
    blk: u64,
    blk_x: Cell<u64>,
    blk_sign: Cell<u64>,
    blk_rows: Cell<usize>,
    /// HC up 스트림 분할 판(`fitq2_hc_up_mix4_kernel`)의 스트림별 결과 `[16][4][8][128]` f32와 열 구간 카운터 16개.
    /// 카운터는 런치마다 0으로 돌아오고 `Qwen4Exec::reset`이 0으로 맞춘다(메인 스트림 전용).
    pub(crate) hc_ws: u64,
    pub(crate) hc_cnt: u64,
}

impl<'d> Fitq2Exec<'d> {
    pub fn new(drv: &'d CudaDriver, keep: &mut Vec<DeviceBuf<'d>>) -> Result<Self, String> {
        Ok(Self {
            k: KMod::load(drv, "fitq2_sm86")?,
            pf2: KMod::load(drv, "fitq2_prefill_sm86")?,
            main: dev_alloc(drv, keep, 8 * 16384)?,
            side: dev_alloc(drv, keep, 8 * 16384)?,
            blk: dev_alloc(drv, keep, 8 * 16384)?,
            blk_x: Cell::new(0),
            blk_sign: Cell::new(0),
            blk_rows: Cell::new(0),
            hc_ws: dev_alloc(drv, keep, 16 * 4 * 8 * 128 * 4)?,
            hc_cnt: dev_alloc(drv, keep, 64)?,
        })
    }

    pub(crate) fn clear_blk_cache(&self) {
        self.blk_x.set(0);
        self.blk_sign.set(0);
        self.blk_rows.set(0);
    }
}

pub(crate) struct Batch<'a, 'd> {
    ex: &'a Qwen4Exec<'d>,
    fq: &'a Fitq2Exec<'d>,
    st: &'a CudaStream<'d>,
    k: &'a KMod<'d>,
    scratch: u64,
    rows: usize,
    plan: Option<[u64; 3]>,
    uniq: Option<[u64; 3]>,
    chunked: bool,
    blas: Option<(&'a CublasF16, u64)>,
}

impl<'d> Qwen4Exec<'d> {
    pub(crate) fn batch<'a>(&'a self, st: &'a CudaStream<'d>, rows: usize) -> Batch<'a, 'd> {
        let fq = self.fq2.as_ref().expect("FITQ2 실행기");
        let scratch = if st.handle() == self.stream.handle() {
            fq.main
        } else {
            fq.side
        };
        Batch {
            ex: self,
            fq,
            st,
            k: &fq.k,
            scratch,
            rows,
            blas: None,
            plan: None,
            uniq: None,
            chunked: false,
        }
    }
}

pub(crate) const WBUF: usize = 16 << 20;

/// `fitq2_q4d_*` 커널 인자(`fq2::Q4dDesc`/`fq2::Q4dArgs`와 같은 배치).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q4dDesc {
    w: u64,
    rows: u64,
    osign: u64,
    y: u64,
    n: u32,
    cta_begin: u32,
    rot: u32,
    nsl: u32,
    unit: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4dArgs {
    a: u64,
    scales: u64,
    sums: u64,
    k: u32,
    m: u32,
    count: u32,
    pad: u32,
    d: [Q4dDesc; 4],
}

/// HC down(plain8 [256, 8192])은 전용 커널을 쓴다.
fn hc_down_shape(l: &GpuLinear) -> bool {
    l.fitq2_code == Some(15) && l.n == 256 && l.k == 8192
}

impl<'a, 'd> Batch<'a, 'd> {
    pub fn chunk(mut self, scratch: u64, cb: Option<&'a CublasF16>, wbuf: u64) -> Self {
        self.scratch = scratch;
        self.chunked = true;
        self.blas = cb.map(|c| (c, wbuf));
        self
    }

    // xh_big의 16 KiB/행 중 최대 8 KiB A8 + 512 B scale/sum.
    fn buffers_at(&self, base: u64) -> (u64, u64, u64) {
        let sc = base + (8192 * self.rows) as u64;
        (base, sc, sc + (256 * self.rows) as u64)
    }

    fn buffers(&self) -> (u64, u64, u64) {
        self.buffers_at(self.scratch)
    }

    fn blk_hit(&self, x: u64, sign: u64, k: u32) -> Option<(u64, u64, u64)> {
        if !self.chunked
            && k == 2048
            && self.fq.blk_rows.get() == self.rows
            && self.fq.blk_x.get() == x
            && self.fq.blk_sign.get() == sign
            && x != 0
        {
            Some(self.buffers_at(self.fq.blk))
        } else {
            None
        }
    }

    fn quant_into(&self, base: u64, x: u64, sign: u64, k: u32) -> Result<(u64, u64, u64), String> {
        if k > 8192 || k % 128 != 0 || (self.rows > 8 && !self.chunked) {
            return Err("FITQ2 A8 버퍼 범위 초과".into());
        }
        let (a, sc, sum) = self.buffers_at(base);
        let rot = 128u32;
        let mut p = kargs![x, sign, a, sc, sum, k, rot];
        unsafe {
            self.k.launch(
                "fitq2_rht_quant_a8_b128_f32_kernel",
                [k / 128, self.rows as u32, 1],
                32,
                0,
                self.st,
                &mut p,
            )?;
        }
        Ok((a, sc, sum))
    }

    fn quant(&self, x: u64, sign: u64, k: u32) -> Result<(u64, u64, u64), String> {
        if let Some(hit) = self.blk_hit(x, sign, k) {
            return Ok(hit);
        }
        self.quant_into(self.scratch, x, sign, k)
    }

    fn dense_a8(&self, (a, sc, sum): (u64, u64, u64), l: &GpuLinear, y: u64, defer: bool) -> Result<(), String> {
        let (w, s, o, id, u) = (
            l.data,
            l.s_row,
            l.out_signs,
            l.fitq2_code.ok_or("FITQ2 코드 누락")?,
            l.unit,
        );
        let (n, k, m) = (l.n as u32, l.k as u32, self.rows as u32);
        let rot = if defer { 0u32 } else { l.rot_out as u32 };
        if let Some((_, w8)) = self.blas.filter(|_| m > 16 && n % 128 == 0 && l.n * l.k <= WBUF) {
            let mut p = kargs![w, w8, n, k, id];
            unsafe {
                self.k.launch(
                    "fitq2_unpack_s8_kernel",
                    [n.div_ceil(64), k.div_ceil(32), 1],
                    128,
                    0,
                    self.st,
                    &mut p,
                )?
            };
            let mut p = kargs![w8, s, o, a, sc, sum, y, n, k, m, id, u, rot];
            return unsafe {
                self.k.launch("fitq2_q4_prefill_kernel", [n / 128, m.div_ceil(64), 1], 256, 0, self.st, &mut p)
            };
        }
        if m <= 8 && rot != 1 {
            if !hc_down_shape(l) {
                return self.q4d((a, sc, sum), &[(l, y, defer)]);
            }
            unsafe {
                let mut p = kargs![w, s, a, sc, y, u, m];
                self.k.launch("fitq2_q4_hc_down_kernel", [n, 1, 1], 256, 0, self.st, &mut p)?;
                if rot == 128 {
                    let mut p = kargs![y, o, n];
                    self.k.launch("fitq2_q4_inverse_kernel", [n / 128, m, 1], 32, 0, self.st, &mut p)?;
                }
            }
            return Ok(());
        }
        let mut p = kargs![w, s, o, a, sc, sum, y, n, k, m, id, u, rot];
        let gx = if rot == 1 { n / 16 } else { n / 128 };
        unsafe {
            self.k.launch(
                "fitq2_mma_s8_b128_kernel",
                [gx, m.div_ceil(8), 1],
                256,
                0,
                self.st,
                &mut p,
            )
        }
    }

    /// M<=8 Dense(Phase 2A): 같은 A8 입력·코드·K 투영 1~4개를 `fitq2_q4d_*` 1런치로 실행한다.
    /// 행·토큰별 누산 순서는 이전 커널과 같다(b64 = 4슬라이스, small·mma_s8 = 순차) → 출력 비트 동일.
    /// rot=128 투영이 있으면 128행 CTA(stream), 전부 순차·rot=0·K/128이 8의 배수(<=32)면 K 분할(split),
    /// 그 밖에는 32행 CTA(stream2). 코드별 커널이라 투영들의 코드가 같아야 한다.
    fn q4d(&self, (a, sc, sum): (u64, u64, u64), items: &[(&GpuLinear, u64, bool)]) -> Result<(), String> {
        let l0 = items.first().ok_or("q4d 투영 없음")?.0;
        let code = l0.fitq2_code.ok_or("FITQ2 코드 누락")?;
        let (k, m) = (l0.k as u32, self.rows as u32);
        let nb = k / 128;
        if items.len() > 4 || k % 128 != 0 || m == 0 || m > 8 {
            return Err(format!("q4d 범위 밖: 투영 {} K={k} M={m}", items.len()));
        }
        let mut d = [Q4dDesc::default(); 4];
        let (mut rot128, mut split) = (false, nb % 8 == 0 && nb <= 32);
        for (slot, &(l, y, defer)) in d.iter_mut().zip(items) {
            if l.fitq2_code != Some(code) || l.k != l0.k {
                return Err(format!("q4d 묶음 코드·K 불일치: {:?}/{} vs {code}/{k}", l.fitq2_code, l.k));
            }
            let rot = if defer { 0 } else { l.rot_out as u32 };
            if rot != 0 && rot != 128 {
                return Err(format!("q4d rot_out {rot} 미지원"));
            }
            // 이전 디스패치: rot=0·N>=4096 → b64(K 4슬라이스), 그 외 → 순차.
            let nsl = if rot == 0 && l.n >= 4096 && l.n % 64 == 0 { 4 } else { 1 };
            rot128 |= rot == 128;
            split &= rot == 0 && nsl == 1;
            *slot = Q4dDesc {
                w: l.data,
                rows: l.s_row,
                osign: l.out_signs,
                y,
                n: l.n as u32,
                cta_begin: 0,
                rot,
                nsl,
                unit: l.unit,
                pad: 0,
            };
        }
        let (kind, rows_per_cta, block) = if rot128 {
            ("stream", 128, 256)
        } else if split {
            ("split", 16, 256)
        } else {
            ("stream2", 32, 64)
        };
        let mut ctas = 0u32;
        for slot in d.iter_mut().take(items.len()) {
            if slot.n % rows_per_cta != 0 {
                return Err(format!("q4d {kind}: N={} 이 {rows_per_cta}의 배수가 아니다", slot.n));
            }
            slot.cta_begin = ctas;
            ctas += slot.n / rows_per_cta;
        }
        let mut args = Q4dArgs { a, scales: sc, sums: sum, k, m, count: items.len() as u32, pad: 0, d };
        let mut p: [*mut c_void; 1] = [(&mut args as *mut Q4dArgs).cast()];
        let name = self.ex.nm(format!("fitq2_q4d_{kind}_c{code}_kernel"));
        unsafe { self.k.launch(name, [ctas, 1, 1], block, 0, self.st, &mut p) }
    }

    pub fn dense(&self, x: u64, l: &GpuLinear, y: u64, defer: bool) -> Result<(), String> {
        let a8 = self.quant(x, l.sign_in, l.k as u32)?;
        self.dense_a8(a8, l, y, defer)
    }

    /// lm_head(rot_out=1, M<=8) + KO-Gate rank-1 융합: `y = fma(vh[m], U[r], 로짓)`(H14).
    /// `vh = alpha·(V·h)`는 호출자가 `qwen4_ko_gate_vh_f32`로 먼저 만든다. alpha=0이면 `dense`를 쓴다.
    pub fn dense_kg(&self, x: u64, l: &GpuLinear, y: u64, vh: u64, u: u64) -> Result<(), String> {
        if l.rot_out != 1 || self.rows > 8 || self.chunked {
            return Err(format!("KO-Gate 융합 헤드 범위 밖: rot_out={} rows={}", l.rot_out, self.rows));
        }
        let (a, sc, sum) = self.quant(x, l.sign_in, l.k as u32)?;
        let (w, s, o, id, unit) = (l.data, l.s_row, l.out_signs, l.fitq2_code.ok_or("FITQ2 코드 누락")?, l.unit);
        let (n, k, m) = (l.n as u32, l.k as u32, self.rows as u32);
        let mut p = kargs![w, s, o, a, sc, sum, y, n, k, m, unit, vh, u];
        let name = self.ex.nm(format!("fitq2_mma_s8_b128_kg_c{id}_kernel"));
        unsafe { self.k.launch(name, [n / 16, m.div_ceil(8), 1], 256, 0, self.st, &mut p) }
    }

    /// 같은 입력 `x`를 읽는 선형 묶음(qkv+z, q+k+v+idx, gate+up, PLE key+value).
    /// sign_in·K·코드가 같으면 양자화 1회 + q4d 1런치, 아니면 투영별로 실행한다(결과는 같다).
    pub fn dense_group(&self, x: u64, items: &[(&GpuLinear, u64, bool)]) -> Result<(), String> {
        let l0 = items.first().ok_or("Dense 묶음 비어 있음")?.0;
        let a8 = self.quant(x, l0.sign_in, l0.k as u32)?;
        let same = |l: &GpuLinear| l.sign_in == l0.sign_in && l.k == l0.k;
        let fused = self.rows <= 8
            && items.len() <= 4
            && items.iter().all(|&(l, _, defer)| {
                same(l) && l.fitq2_code == l0.fitq2_code && (defer || l.rot_out != 1) && !hc_down_shape(l)
            });
        if fused {
            return self.q4d(a8, items);
        }
        for &(l, y, defer) in items {
            if same(l) {
                self.dense_a8(a8, l, y, defer)?;
            } else {
                self.dense(x, l, y, defer)?;
            }
        }
        Ok(())
    }

    /// GDN 출력 게이트(헤드별 RMSNorm × sigmoid(z)) + out_proj 입력 H128+A8을 1커널로 만든 뒤 out_proj를 실행한다(H2).
    /// `pf_gdn_gate` → FP32 → `fitq2_rht_quant_a8_b128_f32_kernel`과 합산 순서가 같아 A8·스케일·합이 비트 동일하다.
    pub fn gdn_gate_dense(&self, o: u64, z: u64, norm: u64, l: &GpuLinear, y: u64) -> Result<(), String> {
        if l.k != 4096 || self.rows > 8 || self.chunked {
            return Err(format!("GDN 게이트 융합 범위 밖: K={} rows={}", l.k, self.rows));
        }
        let (a, sc, sum) = self.buffers();
        let sign = l.sign_in;
        let mut p = kargs![o, z, norm, sign, a, sc, sum];
        unsafe {
            self.fq.pf2.launch("fitq2_pf_gdn_gate_quant_kernel", [32, self.rows as u32, 1], 32, 0, self.st, &mut p)?;
        }
        self.dense_a8((a, sc, sum), l, y, l.rot_out == 128)
    }

    pub fn hc(
        &self,
        h: &Qwen4Hc,
        pend: Option<Pend>,
        inj: u64,
        tap: u64,
        [res, xn, lo, mid, gate, blk]: [u64; 6],
    ) -> Result<(), String> {
        self.hc_with_sign(h, pend, inj, tap, 0, [res, xn, lo, mid, gate, blk])
    }

    pub fn hc_with_sign(
        &self,
        h: &Qwen4Hc,
        pend: Option<Pend>,
        inj: u64,
        tap: u64,
        rot_sign: u64,
        [res, xn, lo, mid, gate, blk]: [u64; 6],
    ) -> Result<(), String> {
        let (pb, pi, po) = pend.map_or((0, 0, 0), |p| (p.blk, p.inj, p.osign));
        if !self.chunked
            && self.rows <= 8
            && self.st.handle() == self.ex.stream.handle()
            && h.down.fitq2_code == Some(15)
            && h.up.fitq2_code == Some(15)
            && h.down.n == 256
            && h.down.k == 8192
            && h.up.n == 8192
            && h.up.k == 256
            && h.down.rot_out == 128
            && h.up.rot_out == 128
        {
            let m = self.rows as u32;
            let (a_dn, sc_dn, sum_dn) = self.buffers();
            let (norm, dn_sign) = (h.hc_norm.ptr, h.down.sign_in);
            // 1) combine + RMSNorm + hc.down A8 양자화 (4*M CTA, SMEM 32 B)
            let mut p = kargs![res, pb, pi, po, norm, dn_sign, xn, a_dn, sc_dn, sum_dn];
            unsafe {
                self.k.launch("fitq2_hc_norm_quant_kernel", [4, m, 1], 256, 0, self.st, &mut p)?;
            }
            // 2) block_inject는 side 스트림에서 hc.down + hc.up_mix와 완전 병렬 실행
            self.ex.ev_fork.record(self.st).map_err(|e| e.to_string())?;
            self.ex.side.wait_event(&self.ex.ev_fork).map_err(|e| e.to_string())?;
            {
                let (iw, mi) = (h.block_inject.ptr, m as i32);
                let mut p = kargs![xn, iw, inj, mi];
                unsafe {
                    self.ex.lay.launch("qwen4_hc_inject_m8_f32", [4, 1, 1], 512, 0, &self.ex.side, &mut p)?;
                }
            }
            self.ex.ev_join.record(&self.ex.side).map_err(|e| e.to_string())?;
            // 3) hc.down [256, 8192] plain8 (256스레드 2×uint4)
            {
                let (w, s, u) = (h.down.data, h.down.s_row, h.down.unit);
                let mut p = kargs![w, s, a_dn, sc_dn, lo, u, m];
                unsafe {
                    self.k.launch("fitq2_q4_hc_down_kernel", [256, 1, 1], 256, 0, self.st, &mut p)?;
                }
            }
            // 4) [lo 역-FHT128 + SiLU(/4) + hc.up A8 양자화(CTA 내 SMEM)] + hc.up + 역-FHT128
            //    + sigmoid*xn 4스트림 평균 + tap + 후속 blk_in A8 양자화 1커널 융합.
            //    (열 구간 16 × 스트림 4) CTA로 나누고 W·xn을 선행 로드, 마지막 CTA가 4스트림 평균(같은 순서, 비트 동일).
            let (dos, usg) = (h.down.out_signs, h.up.sign_in);
            let (a_out, sc_out, sum_out) = if rot_sign != 0 {
                self.buffers_at(self.fq.blk)
            } else {
                (0, 0, 0)
            };
            {
                let (wup, sup, uos, u) = (h.up.data, h.up.s_row, h.up.out_signs, h.up.unit);
                let (ws, cnt) = (self.fq.hc_ws, self.fq.hc_cnt);
                let mut p = kargs![wup, sup, uos, lo, dos, usg, xn, blk, tap, rot_sign, a_out, sc_out, sum_out, u, m, ws, cnt];
                unsafe {
                    self.k.launch("fitq2_hc_up_mix4_kernel", [16, 4, 1], 256, 0, self.st, &mut p)?;
                }
            }
            if rot_sign != 0 {
                self.fq.blk_x.set(blk);
                self.fq.blk_sign.set(rot_sign);
                self.fq.blk_rows.set(self.rows);
            } else {
                self.fq.clear_blk_cache();
            }
            return self.st.wait_event(&self.ex.ev_join).map_err(|e| e.to_string());
        }

        self.fq.clear_blk_cache();
        let (norm, iw, z) = (h.hc_norm.ptr, h.block_inject.ptr, 0u64);
        let grid = [1, self.rows as u32, 1];
        let mut p = kargs![res, pb, pi, po, norm, iw, z, xn, z, inj];
        unsafe {
            self.ex
                .lay
                .launch("qwen4_hc_norm_rht_f32", grid, 1024, 0, self.st, &mut p)?
        };
        self.dense(xn, &h.down, lo, false)?;
        let mut p = kargs![lo, z, z, mid];
        unsafe { self.ex.lay.launch("qwen4_hc_mid_f32", grid, 64, 0, self.st, &mut p)? };
        self.dense(mid, &h.up, gate, false)?;
        let mut p = kargs![gate, z, xn, z, blk, z, tap];
        unsafe {
            self.ex
                .lay
                .launch("qwen4_hc_mix_out_f32", grid, 1024, 0, self.st, &mut p)
        }
    }

    pub fn shared(&self, mlp: &Qwen4Mlp, x: u64, g: u64, u: u64, h: u64, y: u64) -> Result<(), String> {
        let gp = mlp.shared_gate_proj.quant.as_deref().ok_or("공유 gate 누락")?;
        let up = mlp.shared_up_proj.quant.as_deref().ok_or("공유 up 누락")?;
        let dp = mlp.shared_down_proj.quant.as_deref().ok_or("공유 down 누락")?;
        if !self.chunked && self.rows <= 8 && gp.rot_out == 128 && up.rot_out == 128 && dp.k == 512 {
            // gate/up은 defer=true(역회전 지연), swiglu 커널에서 역회전 + SwiGLU + down용 A8 양자화를 1방 융합!
            self.dense_group(x, &[(gp, g, true), (up, u, true)])?;
            let (a, sc, sum) = self.buffers();
            let (gos, uos, dis) = (gp.out_signs, up.out_signs, dp.sign_in);
            let mut p = kargs![g, u, gos, uos, dis, a, sc, sum];
            unsafe {
                self.k.launch(
                    "fitq2_q4_shared_swiglu_quant_kernel",
                    [4, self.rows as u32, 1],
                    32,
                    0,
                    self.st,
                    &mut p,
                )?;
            }
            return self.dense_a8((a, sc, sum), dp, y, false);
        }
        self.dense(x, gp, g, false)?;
        self.dense(x, up, u, false)?;
        let z = 0u64;
        let mut p = kargs![g, u, z, z, h, z, z, z];
        unsafe {
            self.k.launch(
                "fitq2_q4_swiglu_kernel",
                [4, self.rows as u32, 1],
                32,
                0,
                self.st,
                &mut p,
            )?
        };
        self.dense(h, dp, y, false)
    }

    pub fn grouped(mut self, wl: u64, count: u64, sorted: u64) -> Self {
        self.plan = Some([wl, count, sorted]);
        self
    }

    pub fn uniq(mut self, uids: u64, umask: u64, n_uniq: u64) -> Self {
        self.uniq = Some([uids, umask, n_uniq]);
        self
    }

    pub fn routed(&self, mlp: &Qwen4Mlp, x: u64, ids: u64, gu: u64, dn: u64) -> Result<(), String> {
        let (m, e, top) = (self.rows as u32, 256u32, 8u32);
        let gu_a8 = self.quant(x, mlp.gate_up.sign_in[0], 2048)?;
        let dn_a8 = self.buffers();
        for (set, y, route, rot) in [(&mlp.gate_up, gu, 0u32, 128u32), (&mlp.down, dn, 1, 0)] {
            let (table, n, k) = (set.table, set.n as u32, set.k as u32);
            let (a, sc, sum) = if route == 0 { gu_a8 } else { dn_a8 };
            if route == 1 {
                let z = 0u64;
                let signs = set.sign_in_table();
                let mut p = kargs![gu, z, ids, signs, z, a, sc, sum];
                unsafe {
                    self.k
                        .launch("fitq2_q4_swiglu_kernel", [4, m * top, 1], 32, 0, self.st, &mut p)?
                };
            }
            if let Some([wl, count, sorted]) = self.plan.filter(|_| m > 16) {
                let mut p = kargs![table, wl, count, sorted, a, sc, sum, y, n, k, route];
                unsafe {
                    self.k.launch(
                        "fitq2_q4_grouped_kernel",
                        [n / 128, (8 * m).div_ceil(64) + 256, 1],
                        256,
                        0,
                        self.st,
                        &mut p,
                    )?
                };
                continue;
            }
            if let Some([uids, umask, n_uniq]) = self.uniq.filter(|_| m >= 1 && m <= 8) {
                let max_e = (top * m).min(64);
                let mut p = kargs![table, ids, uids, umask, n_uniq, a, sc, sum, y, n, k, e, rot, route];
                // Phase 2B: kb행 협력 cp.async 판(같은 누산 순서 → 비트 동일). plain8 전문가가 있으면 기존 커널.
                let (name, gx, block) = if set.codes.len() != 256 || set.codes.contains(&15) {
                    ("fitq2_q4_moe_b128_kernel", n / 128, 512)
                } else if rot == 128 {
                    ("fitq2_q4d_moe8_kernel", n / 128, 256)
                } else {
                    ("fitq2_q4d_moe2_kernel", n / 32, 64)
                };
                unsafe { self.k.launch(name, [gx, max_e, 1], block, 0, self.st, &mut p)? };
                continue;
            }
            let mut p = kargs![table, ids, a, sc, sum, y, n, k, m, e, top, rot, route];
            unsafe {
                self.k
                    .launch("fitq2_moe_gemv_f32_kernel", [n / 128, top, m], 1024, 0, self.st, &mut p)?
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `fitq2_q4d_*` 커널 인자(`fq2::Q4dDesc`/`fq2::Q4dArgs`)와 같은 크기·배치여야 한다.
    #[test]
    fn q4d_args_match_kernel_abi() {
        assert_eq!(std::mem::size_of::<Q4dDesc>(), 56);
        assert_eq!(std::mem::size_of::<Q4dArgs>(), 264);
        assert_eq!(std::mem::offset_of!(Q4dArgs, d), 40);
        assert_eq!(std::mem::offset_of!(Q4dDesc, unit), 48);
    }
}

#[cfg(test)]
mod pp_tests {
    use super::Qwen4Stage;
    use crate::pp::{PpPlan, auto_split};
    use crate::qwen4_slots::{SlotBuf, SlotLayout};

    fn plan(split: usize) -> PpPlan {
        PpPlan { devices: [0, 1], split, n_layers: 40 }
    }

    #[test]
    fn pp_auto_split_and_ple_boundary() {
        for (v1, expected) in [(12, 28), (24, 20)] {
            assert_eq!(auto_split(40, 24 << 30, v1 << 30, Qwen4Stage::FULL_INTERVAL), Ok(expected));
        }
        for split in [0, 1, 40] {
            assert!(Qwen4Stage::partition(&plan(split)).unwrap_err().contains("PLE"));
        }
        let [a, b] = Qwen4Stage::partition(&plan(2)).unwrap();
        assert!(a.layers.contains(&1) && a.load_ple && !b.load_ple);
    }

    #[test]
    fn pp_slot_state_and_far_partition_exactly_even_off_alignment() {
        for split in 2..40 {
            let [a, b] = Qwen4Stage::partition(&plan(split)).unwrap();
            for (ctx, near, fp16) in [(1024, 1024, false), (131072, 65536, false), (32768, 32768, true)] {
                let full = Qwen4Stage::all().layout(1, ctx, fp16, near).unwrap();
                let left = a.layout(1, ctx, fp16, near).unwrap();
                let right = b.layout(1, ctx, fp16, near).unwrap();
                assert_eq!((left.ng + right.ng, left.na + right.na), (30, 10));
                assert_eq!(left.far_alloc_bytes() + right.far_alloc_bytes(), full.far_alloc_bytes());
                assert_eq!(right.bytes(SlotBuf::PleHist), 0);
                for buf in SlotBuf::ALL {
                    // 위치 델타는 GPU마다 한 개씩 필요하다.
                    if buf == SlotBuf::RopeDelta { continue; }
                    assert_eq!(left.alloc_bytes(buf) + right.alloc_bytes(buf), full.alloc_bytes(buf));
                }
            }
        }
    }

    #[test]
    fn pp_indices_are_dense_from_zero_and_match_legacy_layer_order() {
        let check = |stage: Qwen4Stage| {
            let (mut gdn, mut attn) = (0, 0);
            for l in stage.layers.clone() {
                let (full, idx) = stage.local_index(l);
                assert_eq!(full, l % 4 == 3);
                let counter = if full { &mut attn } else { &mut gdn };
                assert_eq!(idx, *counter);
                *counter += 1;
            }
            assert_eq!(attn, stage.full_count());
            assert_eq!(gdn + attn, stage.layers.len());
        };
        check(Qwen4Stage::all());
        for split in 2..40 {
            for stage in Qwen4Stage::partition(&plan(split)).unwrap() {
                check(stage);
            }
        }
    }

    #[test]
    fn layer_start_zero_keeps_legacy_single_gpu_layout() {
        for slots in 1..=4 {
            let legacy = SlotLayout::new(slots, 131072, 10, 30, false).unwrap().with_near(65536).unwrap();
            let current = Qwen4Stage::all().layout(slots, 131072, false, 65536).unwrap();
            assert_eq!(current, legacy);
            for buf in SlotBuf::ALL {
                for i in 0..slots {
                    assert_eq!(current.range(buf, i), legacy.range(buf, i));
                }
            }
        }
    }
}
