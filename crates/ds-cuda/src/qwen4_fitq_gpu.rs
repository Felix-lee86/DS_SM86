//! Qwen4 FITQ GPU 커널 호스트 래퍼(`kernels/sm86/qwen4_fitq_sm86.cu`).
//!
//! Muse-Glimmer 경로(`muse_gpu_exec`, `KernelId`/`KERNEL_SPECS`)와 완전히 분리되어
//! `embedded_cubin("qwen4_fitq_sm86")`로 독립 로드한다.
//!
//! 회전 기저 GEMV 항등식(가중치 역회전 0회):
//! `y = diag(s_out)·H_out·( W_rot · ( H_in · (diag(s_in)·x) ) )` →
//! [`Qwen4Kernels::rht_in`] → `gemv_*` → [`Qwen4Kernels::rht_out`].

use std::ffi::c_void;

use crate::cubin_registry::embedded_cubin;
use crate::driver::{CudaDriver, CudaModule, CudaStream};
use crate::qwen4_fitq_ref::FitqTier;

/// `kernels/sm86/qwen4_fitq_sm86.cu` 내장 cubin 이름.
pub const QWEN4_CUBIN_STEM: &str = "qwen4_fitq_sm86";
/// 커널의 다중 행(M) 청크 크기(`_m4` 변형).
pub const QWEN4_M_CHUNK: usize = 4;

macro_rules! kargs {
    ($($a:ident),* $(,)?) => { [$( &$a as *const _ as *mut c_void ),*] };
}

/// 커널 모듈 + 런치 래퍼. 모든 포인터 인자는 디바이스 주소(`u64`)다.
pub struct Qwen4Kernels<'d> {
    module: CudaModule<'d>,
}

fn f32_scale(block: usize) -> f32 {
    // CPU 참조(`fwht_block_in_place`)와 동일한 fp32 식: 1.0 / (n as f32).sqrt()
    1.0f32 / (block as f32).sqrt()
}

/// 행당 워프 수 선택(블록 = 8워프). 출력 행이 적을수록 K를 더 많은 워프로 쪼갠다.
pub fn rows_wpr(n: usize) -> usize {
    if n <= 512 {
        8
    } else if n <= 1024 {
        4
    } else if n <= 2048 {
        2
    } else {
        1
    }
}

/// packed GEMV 블록당 워프 수 선택(NW). 행 블록(N/16)이 적을수록 K 분할을 늘려 SM을 채운다.
pub fn packed_nw(n: usize, k: usize) -> usize {
    // RTX 3090 sweep(M=1): N≤1024·K≥2048 → NW32 최속, N≤2048 → NW16, 그 이상 → NW8
    if n <= 1024 && k >= 2048 {
        32
    } else if n <= 2048 {
        16
    } else {
        8
    }
}

impl<'d> Qwen4Kernels<'d> {
    /// 내장 cubin(빌드 시 `nvcc`로 컴파일·임베드)을 로드한다. mock 빌드(nvcc 없음)면 오류.
    pub fn load(driver: &'d CudaDriver) -> Result<Self, String> {
        let image = embedded_cubin(QWEN4_CUBIN_STEM).ok_or_else(|| {
            format!("내장 cubin `{QWEN4_CUBIN_STEM}`이 없다(mock 빌드: nvcc 필요 또는 DS_CUBIN_DIR 지정)")
        })?;
        let module = driver
            .module_load_data(image)
            .map_err(|e| format!("cubin 모듈 로드 실패: {e}"))?;
        Ok(Self { module })
    }

    unsafe fn launch(
        &self,
        name: &str,
        grid: [u32; 3],
        block: u32,
        smem: u32,
        stream: &CudaStream<'_>,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let f = self
            .module
            .function(name)
            .map_err(|e| format!("{name} 조회 실패: {e}"))?;
        f.launch_raw(grid, [block, 1, 1], smem, stream, params.as_mut_ptr(), std::ptr::null_mut())
            .map_err(|e| format!("{name} launch 실패: {e}"))
    }

    /// 입력 회전: `y[r, b·rot+i] = H_rot(sign_in ⊙ x)[i]` (`x`,`y`: `[m, k]` fp32, `sign_bits`: `ceil(k/32)` u32).
    ///
    /// `rot == 1`은 복사. `k % rot == 0`, `rot`는 2의 거듭제곱 ≤ 8192.
    pub fn rht_in(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        sign_bits: u64,
        y: u64,
        m: usize,
        k: usize,
        rot: usize,
    ) -> Result<(), String> {
        if rot == 0 || !rot.is_power_of_two() || rot > 8192 || k % rot != 0 {
            return Err(format!("rht_in: rot {rot}/K {k} 부적합"));
        }
        let (ki, roti, scale) = (k as i32, rot as i32, f32_scale(rot));
        let block = (rot / 2).clamp(32, 1024) as u32;
        let smem = if rot == 1 { 0 } else { (rot * 4) as u32 };
        let mut p = kargs![x, sign_bits, y, ki, roti, scale];
        unsafe { self.launch("qwen4_rht_in_f32", [(k / rot) as u32, m as u32, 1], block, smem, stream, &mut p) }
    }

    /// 출력 역회전: `y[r, :] = sign_out ⊙ H_128(x[r, :])` (`rot ∈ {1,128}`; `rot == 1`은 복사).
    pub fn rht_out(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        sign_bits: u64,
        y: u64,
        m: usize,
        n: usize,
        rot: usize,
    ) -> Result<(), String> {
        if rot != 1 && (rot != 128 || n % 128 != 0) {
            return Err(format!("rht_out: rot {rot}/N {n} 부적합(rot ∈ {{1,128}}, N%128==0)"));
        }
        let (ni, mi, roti, scale) = (n as i32, m as i32, rot as i32, f32_scale(rot));
        let warps = if rot == 1 { (m * n).div_ceil(128) } else { m * (n / 128) };
        let grid = warps.div_ceil(4).clamp(1, 1 << 20) as u32;
        let mut p = kargs![x, sign_bits, y, ni, mi, roti, scale];
        unsafe { self.launch("qwen4_rht_out_f32", [grid, 1, 1], 128, 0, stream, &mut p) }
    }

    /// packed 회전 기저 GEMV: `y[m, n] = unit·s_row[n]·Σ_k (q − centre)·x_rot[m, k]` (`N%16==0`, `K%16==0`).
    ///
    /// 블록당 워프 수는 [`packed_nw`]로 고른다(행 블록이 적은 작은 N일수록 K를 더 많은 워프로 분할).
    pub fn gemv_packed(
        &self,
        stream: &CudaStream<'_>,
        tier: FitqTier,
        x_rot: u64,
        streams: u64,
        s_row: u64,
        y_rot: u64,
        m: usize,
        n: usize,
        k: usize,
        unit: f32,
    ) -> Result<(), String> {
        self.gemv_packed_nw(stream, tier, x_rot, streams, s_row, y_rot, m, n, k, unit, packed_nw(n, k))
    }

    /// [`Self::gemv_packed`]에 블록당 워프 수 `nw ∈ {8,16,32}`를 직접 지정한다(튜닝/벤치용).
    pub fn gemv_packed_nw(
        &self,
        stream: &CudaStream<'_>,
        tier: FitqTier,
        x_rot: u64,
        streams: u64,
        s_row: u64,
        y_rot: u64,
        m: usize,
        n: usize,
        k: usize,
        unit: f32,
        nw: usize,
    ) -> Result<(), String> {
        if n % 16 != 0 || k % 16 != 0 {
            return Err(format!("gemv_packed: N {n}/K {k}는 16의 배수여야 한다"));
        }
        if !matches!(nw, 8 | 16 | 32) {
            return Err(format!("gemv_packed: nw {nw}는 8/16/32만 지원"));
        }
        let (ni, ki, mi) = (n as i32, k as i32, m as i32);
        let (mt_tag, mt) = if m <= 1 { (1, 1) } else { (4, QWEN4_M_CHUNK) };
        // w32(1024스레드)는 m1 변형만 존재 -> 다중 행은 w16으로 대체
        let nw = if nw == 32 && mt_tag == 4 { 16 } else { nw };
        let name = format!("qwen4_fitq_gemv_{}_w{nw}_m{mt_tag}", tier.code());
        let mut p = kargs![x_rot, streams, s_row, y_rot, ni, ki, mi, unit];
        unsafe {
            self.launch(&name, [(n / 16) as u32, m.div_ceil(mt) as u32, 1], (nw * 32) as u32, 0, stream, &mut p)
        }
    }

    /// plain8 회전 기저 GEMV: `y[m, n] = s_row[n]·Σ_k (u − 128)·x_rot[m, k]` (`K%16==0`).
    pub fn gemv_plain8(
        &self,
        stream: &CudaStream<'_>,
        x_rot: u64,
        u8w: u64,
        s_row: u64,
        y_rot: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        if k % 16 != 0 {
            return Err(format!("gemv_plain8: K {k}는 16의 배수여야 한다"));
        }
        let wpr = rows_wpr(n);
        let (ni, ki, mi) = (n as i32, k as i32, m as i32);
        let (suffix, mt) = if m <= 1 { ("m1", 1) } else { ("m4", QWEN4_M_CHUNK) };
        let name = format!("qwen4_fitq_gemv_plain8_w{wpr}_{suffix}");
        let rpb = 8 / wpr;
        let mut p = kargs![x_rot, u8w, s_row, y_rot, ni, ki, mi];
        unsafe {
            self.launch(&name, [n.div_ceil(rpb) as u32, m.div_ceil(mt) as u32, 1], 256, 0, stream, &mut p)
        }
    }

    /// exact BF16 GEMV: `y[m, n] = Σ_k w_bf16[n, k]·x[m, k]` (`K%8==0`).
    pub fn gemv_bf16(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w_bf16: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        if k % 8 != 0 {
            return Err(format!("gemv_bf16: K {k}는 8의 배수여야 한다"));
        }
        let wpr = rows_wpr(n);
        let (ni, ki, mi) = (n as i32, k as i32, m as i32);
        let (suffix, mt) = if m <= 1 { ("m1", 1) } else { ("m4", QWEN4_M_CHUNK) };
        let name = format!("qwen4_gemv_bf16_f32_w{wpr}_{suffix}");
        let rpb = 8 / wpr;
        let mut p = kargs![x, w_bf16, y, ni, ki, mi];
        unsafe {
            self.launch(&name, [n.div_ceil(rpb) as u32, m.div_ceil(mt) as u32, 1], 256, 0, stream, &mut p)
        }
    }

    /// KO-Gate 적용: `logits[m, i] += alpha·Σ_r U[r, i]·⟨V[r, :], h[m, :]⟩`.
    pub fn apply_ko_gate(
        &self,
        stream: &CudaStream<'_>,
        h: u64,
        v: u64,
        u: u64,
        logits: u64,
        m: usize,
        hidden: usize,
        vocab: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<(), String> {
        let (hi, vi, ri) = (hidden as i32, vocab as i32, rank as i32);
        let mut p = kargs![h, v, u, logits, hi, vi, ri, alpha];
        unsafe {
            self.launch(
                "qwen4_apply_ko_gate_f32",
                [vocab.div_ceil(256) as u32, m as u32, 1],
                256,
                0,
                stream,
                &mut p,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_wpr_covers_all_n() {
        assert_eq!(rows_wpr(1), 8);
        assert_eq!(rows_wpr(256), 8);
        assert_eq!(rows_wpr(1024), 4);
        assert_eq!(rows_wpr(2048), 2);
        assert_eq!(rows_wpr(248_320), 1);
    }

    #[test]
    fn packed_nw_rule() {
        assert_eq!(packed_nw(1024, 2048), 32);
        assert_eq!(packed_nw(2048, 512), 16);
        assert_eq!(packed_nw(8192, 2048), 8);
    }

    #[test]
    fn scale_matches_cpu_reference_expression() {
        for &b in &[2usize, 128, 256, 2048, 8192] {
            assert_eq!(f32_scale(b), 1.0f32 / (b as f32).sqrt());
        }
    }
}
