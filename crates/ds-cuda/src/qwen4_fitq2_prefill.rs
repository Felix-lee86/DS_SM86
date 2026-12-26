//! FITQ 2.0 청크 프리필 전용 실행 경로(트랙 G).
//! `qwen4_fitq2::Batch`와 수치가 비트 단위로 같고, 바뀐 것은 두 가지뿐이다.
//! 1) 같은 입력·같은 `sign_in`을 쓰는 투영(GDN qkv+z, Attn q/k/v, 공유 gate/up, PLE k/v)은 A8 양자화를 한 번만 한다.
//! 2) GEMM은 cp.async 2단 파이프라인 커널(`fitq2_prefill_sm86`)로 실행한다.
//! 트랙 G-2에서 cuBLAS FP16×FP16→FP32 Dense를 실측했으나 3090 FP16(FP32 누산) TC 천장 ~71 TFLOPS가
//! INT8 TC 284 TOPS를 이길 수 없어(16K: GEMM 677 ms ≈ INT8 659 ms + 에필로그 213 ms) 트랙 G-3에서 제거했다.
use crate::driver::{CudaDriver, CudaStream};
use crate::qwen4_gpu_exec::{kargs, KMod};
use crate::qwen4_weights::{GpuLinear, Qwen4Hc, Qwen4Mlp};

use crate::qwen4_fitq2::WBUF;

pub(crate) struct Fq2Prefill<'d> {
    k: KMod<'d>,
    pf: KMod<'d>,
}

impl<'d> Fq2Prefill<'d> {
    pub fn load(drv: &'d CudaDriver) -> Result<Self, String> {
        Ok(Self { k: KMod::load(drv, "fitq2_sm86")?, pf: KMod::load(drv, "fitq2_prefill_sm86")? })
    }

    /// 이 경로가 처리하는 형상인가(아니면 호출자가 기존 `Batch`로 폴백).
    pub fn ok(l: &GpuLinear, m: usize) -> bool {
        m > 16 && l.n % 128 == 0 && l.k % 128 == 0 && l.k <= 8192 && l.n * l.k <= WBUF && l.fitq2_code.is_some()
    }
}

/// 한 청크(행 수 `rows`)에 묶인 실행 문맥. `scratch`는 xh_big(16 KiB/행).
pub(crate) struct Pf<'a, 'd> {
    pub x: &'a Fq2Prefill<'d>,
    pub st: &'a CudaStream<'d>,
    pub scratch: u64,
    pub wbuf: u64,
    pub rows: usize,
}

impl<'a, 'd> Pf<'a, 'd> {
    fn buffers(&self) -> (u64, u64, u64) {
        let sc = self.scratch + (8192 * self.rows) as u64;
        (self.scratch, sc, sc + (256 * self.rows) as u64)
    }

    /// FP32 입력 → H128(sign_in) → A8(b128). `Batch::quant`와 같은 커널.
    pub fn quant(&self, x: u64, sign: u64, k: u32) -> Result<(), String> {
        if k > 8192 || k % 128 != 0 {
            return Err("FITQ2 A8 버퍼 범위 초과".into());
        }
        let (a, sc, sum) = self.buffers();
        let rot = 128u32;
        let mut p = kargs![x, sign, a, sc, sum, k, rot];
        unsafe { self.x.k.launch("fitq2_rht_quant_a8_b128_f32_kernel", [k / 128, self.rows as u32, 1], 32, 0, self.st, &mut p) }
    }

    /// 이미 양자화된 A8(`quant` 직후)로 GEMM만 실행한다.
    pub fn gemm(&self, l: &GpuLinear, y: u64, defer: bool) -> Result<(), String> {
        let (w, s, o, id, u) = (l.data, l.s_row, l.out_signs, l.fitq2_code.ok_or("FITQ2 코드 누락")?, l.unit);
        let (n, k, m) = (l.n as u32, l.k as u32, self.rows as u32);
        let rot = if defer { 0u32 } else { l.rot_out as u32 };
        let (a, sc, sum) = self.buffers();
        let w8 = self.wbuf;
        let mut p = kargs![w, w8, n, k, id];
        unsafe { self.x.k.launch("fitq2_unpack_s8_kernel", [n.div_ceil(64), k.div_ceil(32), 1], 128, 0, self.st, &mut p)? };
        let mut p = kargs![w8, s, o, a, sc, sum, y, n, k, m, id, u, rot];
        unsafe { self.x.pf.launch("fitq2_pf_dense_kernel", [n / 128, m.div_ceil(64), 1], 256, 0, self.st, &mut p) }
    }

    /// 같은 입력 `x`를 쓰는 투영 묶음. `sign_in`이 모두 같을 때만 양자화를 공유한다.
    pub fn dense_group(&self, x: u64, items: &[(&GpuLinear, u64, bool)]) -> Result<(), String> {
        self.dense_group_pre(x, 0, items)
    }

    /// `pre != 0`: 직전 `hc`가 `x`(K=2048)를 `sign_in == pre`로 이미 스크래치에 양자화해 두었다.
    pub fn dense_group_pre(&self, x: u64, pre: u64, items: &[(&GpuLinear, u64, bool)]) -> Result<(), String> {
        let mut last: Option<(u64, usize)> = if pre != 0 { Some((pre, 2048)) } else { None };
        for &(l, y, defer) in items {
            if last != Some((l.sign_in, l.k)) {
                self.quant(x, l.sign_in, l.k as u32)?;
                last = Some((l.sign_in, l.k));
            }
            self.gemm(l, y, defer)?;
        }
        Ok(())
    }

    /// HC 청크 융합(트랙 G-5): norm+inject+A8 → hc.down → mid+A8 → hc.up → mix(+다음 투영 A8).
    /// 기존 6단계(`qwen4_hc_norm_rht_f32`·quant·mid·quant·mix_out·다음 quant)와 비트 단위로 같다.
    /// `rot_sign != 0`이면 blk_in을 그 부호로 양자화해 스크래치에 남긴다(소비자는 `dense_group_pre`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc(&self, h: &Qwen4Hc, [pb, pi, po]: [u64; 3], [res, inv, lo, gate, blk, inj, tap]: [u64; 7], rot_sign: u64) -> Result<(), String> {
        let (a, sc, sum) = self.buffers();
        let m = self.rows as u32;
        let (norm, iw, dn) = (h.hc_norm.ptr, h.block_inject.ptr, h.down.sign_in);
        let mut p = kargs![res, pb, pi, po, norm, iw, dn, inj, inv, a, sc, sum];
        unsafe { self.x.pf.launch("fitq2_pf_hc_norm_quant_kernel", [1, m, 1], 1024, 0, self.st, &mut p)? };
        self.gemm(&h.down, lo, false)?;
        let usg = h.up.sign_in;
        let mut p = kargs![lo, usg, a, sc, sum, m];
        unsafe { self.x.pf.launch("fitq2_pf_hc_mid_quant_kernel", [m.div_ceil(4), 1, 1], 256, 0, self.st, &mut p)? };
        self.gemm(&h.up, gate, false)?;
        let mut p = kargs![gate, res, inv, norm, blk, tap, rot_sign, a, sc, sum];
        unsafe { self.x.pf.launch("fitq2_pf_hc_mix_quant_kernel", [m, 1, 1], 512, 0, self.st, &mut p) }
    }

    /// 공유 전문가: gate/up 양자화 공유 → SwiGLU → down. `Batch::shared`와 같은 수치.
    pub fn shared(&self, mlp: &Qwen4Mlp, x: u64, g: u64, u: u64, h: u64, y: u64) -> Result<(), String> {
        let gl = mlp.shared_gate_proj.quant.as_deref().ok_or("공유 gate 누락")?;
        let ul = mlp.shared_up_proj.quant.as_deref().ok_or("공유 up 누락")?;
        let dl = mlp.shared_down_proj.quant.as_deref().ok_or("공유 down 누락")?;
        self.dense_group(x, &[(gl, g, false), (ul, u, false)])?;
        let z = 0u64;
        let mut p = kargs![g, u, z, z, h, z, z, z];
        unsafe { self.x.k.launch("fitq2_q4_swiglu_kernel", [4, self.rows as u32, 1], 32, 0, self.st, &mut p)? };
        self.dense_group(h, &[(dl, y, false)])
    }

    /// 라우티드 256-MoE(gate_up → SwiGLU+H128+A8 → down). `Batch::routed`의 grouped 경로와 같은 수치.
    pub fn routed(&self, mlp: &Qwen4Mlp, x: u64, ids: u64, [wl, count, sorted]: [u64; 3], gu: u64, dn: u64) -> Result<(), String> {
        let (a, sc, sum) = self.buffers();
        let (m, top) = (self.rows as u32, 8u32);
        self.quant(x, mlp.gate_up.sign_in[0], 2048)?;
        for (set, y, route) in [(&mlp.gate_up, gu, 0u32), (&mlp.down, dn, 1)] {
            let (table, n, k) = (set.table, set.n as u32, set.k as u32);
            if route == 1 {
                let z = 0u64;
                let signs = set.sign_in_table();
                let mut p = kargs![gu, z, ids, signs, z, a, sc, sum];
                unsafe { self.x.k.launch("fitq2_q4_swiglu_kernel", [4, m * top, 1], 32, 0, self.st, &mut p)? };
            }
            let mut p = kargs![table, wl, count, sorted, a, sc, sum, y, n, k, route];
            unsafe {
                self.x.pf.launch("fitq2_pf_grouped_kernel", [n / 128, (8 * m).div_ceil(64) + 256, 1], 256, 0, self.st, &mut p)?
            };
        }
        Ok(())
    }
}
