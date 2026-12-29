//! Qwen4 FITQ 2.0의 AR·검증·프리필 공통 실행 경로.
//! 입력은 항상 원본 FP32 기저. 후속 커널이 H128을 융합하는 곳만 rot_out=0으로 지연한다.
use std::cell::Cell;

use crate::driver::{CudaDriver, CudaStream, DeviceBuf};
use crate::qwen4_cublas::CublasF16;
use crate::qwen4_gpu_exec::{dev_alloc, kargs, KMod, Pend, Qwen4Exec};
use crate::qwen4_weights::{GpuLinear, Qwen4Hc, Qwen4Mlp};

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
            unsafe {
                if id == 15 && n == 256 && k == 8192 {
                    let mut p = kargs![w, s, a, sc, y, u, m];
                    self.k.launch("fitq2_q4_hc_down_kernel", [n, 1, 1], 256, 0, self.st, &mut p)?;
                    if rot == 128 {
                        let mut p = kargs![y, o, n];
                        self.k.launch("fitq2_q4_inverse_kernel", [n / 128, m, 1], 32, 0, self.st, &mut p)?;
                    }
                    return Ok(());
                }
                if rot == 0 && n >= 4096 && n % 64 == 0 {
                    let mut p = kargs![w, s, a, sc, sum, y, n, k, m, id, u];
                    return self.k.launch("fitq2_q4_b64_kernel", [n / 64, 1, 1], 512, 0, self.st, &mut p);
                }
                if rot == 128 && n >= 2048 && n % 128 == 0 && k <= 512 {
                    let mut p = kargs![w, s, o, a, sc, sum, y, n, k, m, id, u, rot];
                    return self.k.launch("fitq2_mma_s8_b128_kernel", [n / 128, 1, 1], 256, 0, self.st, &mut p);
                }
                let mut p = kargs![w, s, a, sc, sum, y, n, k, m, id, u];
                self.k.launch(
                    "fitq2_q4_small_kernel",
                    [n / 16, 1, 1],
                    (k / 128).min(8) * 32,
                    (k / 128) * 512,
                    self.st,
                    &mut p,
                )?;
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

    pub fn dense(&self, x: u64, l: &GpuLinear, y: u64, defer: bool) -> Result<(), String> {
        let a8 = self.quant(x, l.sign_in, l.k as u32)?;
        self.dense_a8(a8, l, y, defer)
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

    /// 같은 입력 `x`·`sign_in`을 공유하는 두 선형을 양자화 1회로 연속 실행한다(예: PLE key/value).
    pub fn dense_pair(
        &self,
        x: u64,
        l0: &GpuLinear,
        y0: u64,
        defer0: bool,
        l1: &GpuLinear,
        y1: u64,
        defer1: bool,
    ) -> Result<(), String> {
        let a8 = self.quant(x, l0.sign_in, l0.k as u32)?;
        self.dense_a8(a8, l0, y0, defer0)?;
        if l1.sign_in == l0.sign_in && l1.k == l0.k {
            self.dense_a8(a8, l1, y1, defer1)
        } else {
            self.dense(x, l1, y1, defer1)
        }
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
            //    + sigmoid*xn 4스트림 평균 + tap + 후속 blk_in A8 양자화 1커널 융합
            let (dos, usg) = (h.down.out_signs, h.up.sign_in);
            let (a_out, sc_out, sum_out) = if rot_sign != 0 {
                self.buffers_at(self.fq.blk)
            } else {
                (0, 0, 0)
            };
            {
                let (wup, sup, uos, u) = (h.up.data, h.up.s_row, h.up.out_signs, h.up.unit);
                let mut p = kargs![wup, sup, uos, lo, dos, usg, xn, blk, tap, rot_sign, a_out, sc_out, sum_out, u, m];
                unsafe {
                    self.k.launch("fitq2_hc_up_mix_quant_kernel", [16, 1, 1], 512, 0, self.st, &mut p)?;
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
            self.dense_pair(x, gp, g, true, up, u, true)?;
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
                unsafe {
                    self.k.launch(
                        "fitq2_q4_moe_b128_kernel",
                        [n / 128, max_e, 1],
                        512,
                        0,
                        self.st,
                        &mut p,
                    )?;
                }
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
