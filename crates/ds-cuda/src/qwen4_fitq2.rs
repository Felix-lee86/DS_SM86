//! Qwen4 FITQ 2.0의 AR·검증·프리필 공통 실행 경로.
//! 입력은 항상 원본 FP32 기저. 후속 커널이 H128을 융합하는 곳만 rot_out=0으로 지연한다.
use crate::driver::{CudaDriver, CudaStream, DeviceBuf};
use crate::qwen4_cublas::CublasF16;
use crate::qwen4_gpu_exec::{dev_alloc, kargs, KMod, Pend, Qwen4Exec};
use crate::qwen4_weights::{GpuLinear, Qwen4Hc, Qwen4Mlp};

pub(crate) struct Fitq2Exec<'d> {
    k: KMod<'d>,
    pub pf: KMod<'d>,
    main: u64,
    side: u64,
}

impl<'d> Fitq2Exec<'d> {
    pub fn new(drv: &'d CudaDriver, keep: &mut Vec<DeviceBuf<'d>>) -> Result<Self, String> {
        Ok(Self {
            k: KMod::load(drv, "fitq2_sm86")?,
            pf: KMod::load(drv, crate::qwen4_chunk_prefill::QWEN4_PREFILL_STEM)?,
            main: dev_alloc(drv, keep, 8 * 16384)?,
            side: dev_alloc(drv, keep, 8 * 16384)?,
        })
    }
}

pub(crate) struct Batch<'a, 'd> {
    ex: &'a Qwen4Exec<'d>,
    st: &'a CudaStream<'d>,
    k: &'a KMod<'d>,
    scratch: u64,
    rows: usize,
    plan: Option<[u64; 3]>,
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
            st,
            k: &fq.k,
            scratch,
            rows,
            blas: None,
            plan: None,
            chunked: false,
        }
    }
}

pub(crate) const WBUF: usize = 64 << 20;
impl<'a, 'd> Batch<'a, 'd> {
    pub fn chunk(mut self, scratch: u64, cb: Option<&'a CublasF16>, wbuf: u64) -> Self {
        self.scratch = scratch;
        self.chunked = true;
        self.blas = cb.map(|c| (c, wbuf));
        self
    }

    // xh_big의 16 KiB/행 중 최대 8 KiB A8 + 512 B scale/sum.
    fn buffers(&self) -> (u64, u64, u64) {
        let sc = self.scratch + (8192 * self.rows) as u64;
        (self.scratch, sc, sc + (256 * self.rows) as u64)
    }
    fn quant(&self, x: u64, sign: u64, k: u32) -> Result<(), String> {
        if k > 8192 || k % 128 != 0 || (self.rows > 8 && !self.chunked) {
            return Err("FITQ2 A8 버퍼 범위 초과".into());
        }
        let (a, sc, sum) = self.buffers();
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
            )
        }
    }

    pub fn dense(&self, x: u64, l: &GpuLinear, y: u64, defer: bool) -> Result<(), String> {
        let (w, s, o, id, u) = (
            l.data,
            l.s_row,
            l.out_signs,
            l.fitq2_code.ok_or("FITQ2 코드 누락")?,
            l.unit,
        );
        let (n, k, m) = (l.n as u32, l.k as u32, self.rows as u32);
        let rot = if defer { 0u32 } else { l.rot_out as u32 };
        self.quant(x, l.sign_in, k)?;
        let (a, sc, sum) = self.buffers();
        if let Some((cb, w8)) = self.blas.filter(|_| m > 16 && l.n * l.k <= 16 << 20) {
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
            let bytes = l.n * l.k;
            let partial = w8 + bytes as u64;
            let splits = l.k / 128;
            let tile = (WBUF - bytes) / (splits * l.n * 4);
            for i in (0..self.rows).step_by(tile) {
                let count = tile.min(self.rows - i);
                let ax = a + (i * l.k) as u64;
                unsafe { cb.gemm_i8_nt_splitk(count, l.n, l.k, splits, ax, w8, partial, self.st.handle())? };
                let (scale, sums, out, rows) = (
                    sc + (i * splits * 4) as u64,
                    sum + (i * splits * 4) as u64,
                    y + (i * l.n * 4) as u64,
                    count as u32,
                );
                let mut p = kargs![partial, s, o, scale, sums, out, n, k, rows, id, u, rot];
                unsafe {
                    self.k.launch(
                        "fitq2_b128_epilogue_f32_kernel",
                        [n.div_ceil(128), rows, 1],
                        128,
                        0,
                        self.st,
                        &mut p,
                    )?
                };
            }
            return Ok(());
        }
        let mut p = kargs![w, s, o, a, sc, sum, y, n, k, m, id, u, rot];
        let gx = if rot == 1 { n / 16 } else { n / 128 };
        unsafe {
            if m == 1 {
                self.k.launch(
                    "fitq2_gemv_f32_kernel",
                    [gx, 1, 1],
                    if rot == 1 { 128 } else { 1024 },
                    0,
                    self.st,
                    &mut p,
                )
            } else {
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
    }

    pub fn hc(
        &self,
        h: &Qwen4Hc,
        pend: Option<Pend>,
        inj: u64,
        tap: u64,
        [res, xn, lo, mid, gate, blk]: [u64; 6],
    ) -> Result<(), String> {
        let (pb, pi, po) = pend.map_or((0, 0, 0), |p| (p.blk, p.inj, p.osign));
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
        self.dense(
            x,
            mlp.shared_gate_proj.quant.as_deref().ok_or("공유 gate 누락")?,
            g,
            false,
        )?;
        self.dense(x, mlp.shared_up_proj.quant.as_deref().ok_or("공유 up 누락")?, u, false)?;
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
        self.dense(
            h,
            mlp.shared_down_proj.quant.as_deref().ok_or("공유 down 누락")?,
            y,
            false,
        )
    }

    pub fn grouped(mut self, wl: u64, count: u64, sorted: u64) -> Self {
        self.plan = Some([wl, count, sorted]);
        self
    }

    pub fn routed(&self, mlp: &Qwen4Mlp, x: u64, ids: u64, gu: u64, dn: u64) -> Result<(), String> {
        let (a, sc, sum) = self.buffers();
        let (m, e, top) = (self.rows as u32, 256u32, 8u32);
        self.quant(x, mlp.gate_up.sign_in[0], 2048)?;
        for (set, y, route, rot) in [(&mlp.gate_up, gu, 0u32, 128u32), (&mlp.down, dn, 1, 0)] {
            let (table, n, k) = (set.table, set.n as u32, set.k as u32);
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
                        [n / 128, (8 * m).div_ceil(64) + 256, 8],
                        256,
                        0,
                        self.st,
                        &mut p,
                    )?
                };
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
