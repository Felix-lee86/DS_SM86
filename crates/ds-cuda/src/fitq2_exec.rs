//! 엔진 공용 FITQ 2.0 SM86 CUDA 커널 안전 실행 래퍼.
//!
//! `kernels/sm86/fitq2_sm86.cu`를 컴파일한 임베디드 cubin `"fitq2_sm86"`의 7개 심볼을 로드해
//! Muse · Qwen4 · DFlash2 · Vision이 공통으로 호출한다.
//! 모든 런치 그리드·블록·공유메모리 계산은 순수 함수로 분리해 GPU 없는 환경에서도
//! 100% 단위 검증할 수 있다.

use std::ffi::c_void;
use std::ptr;

use crate::cubin_registry::{load_stem_module, stem_images, validate_cubin};
use crate::driver::{CudaDriver, CudaModule, CudaStream};
use crate::fitq2_weights::{Fitq2ProjBinding, FITQ2_GPU_ALIGN};

/// 임베디드 cubin stem 이름.
pub const FITQ2_CUBIN_STEM: &str = "fitq2_sm86";

/// `fitq2_sm86.cu` 심볼 7종 상수.
pub const SYM_RHT_QUANT_F32: &str = "fitq2_rht_quant_a8_b128_f32_kernel";
pub const SYM_RHT_QUANT_BF16: &str = "fitq2_rht_quant_a8_b128_bf16_kernel";
pub const SYM_RHT_QUANT_ROW_BF16: &str = "fitq2_rht_quant_a8_row_bf16_kernel";
pub const SYM_I32_EPILOGUE_F32: &str = "fitq2_i32_epilogue_f32_kernel";
pub const SYM_I32_SWIGLU_QUANT_ROW: &str = "fitq2_i32_swiglu_quant_row_kernel";
pub const SYM_I32_QGKV_EPILOGUE_F32: &str = "fitq2_i32_qgkv_epilogue_f32_kernel";
pub const SYM_I32_POSTNORM_RMSNORM_QUANT_ROW: &str = "fitq2_i32_postnorm_rmsnorm_quant_row_kernel";
pub const SYM_UNPACK_S8_FAST: &str = "fitq2_unpack_s8_fast_kernel";
pub const SYM_GEMV_F32: &str = "fitq2_gemv_f32_kernel";
pub const SYM_GEMV_SPLITK_PARTIAL: &str = "fitq2_gemv_splitk_partial_kernel";
pub const SYM_GEMV_SPLITK_FINISH: &str = "fitq2_gemv_splitk_finish_kernel";
pub const SYM_MMA_M16_SPLITK_PARTIAL: &str = "fitq2_mma_m16_splitk_partial_kernel";
pub const SYM_MMA_M16_FUSED: &str = "fitq2_mma_m16_fused_kernel";
pub const SYM_MMA_M16_FUSED_GROUP: &str = "fitq2_mma_m16_fused_group_kernel";
pub const SYM_MMA_M32_FUSED: &str = "fitq2_mma_m32_fused_kernel";
pub const SYM_MMA_M32_FUSED_GROUP: &str = "fitq2_mma_m32_fused_group_kernel";
/// 패킹 직독 융합 MMA 행 상한(`M=33..64`는 m32 커널 32행씩 2회).
pub const FITQ2_FUSED_MAX_M: u32 = 64;

/// [C4-P26-2A] 융합 MMA 커널 선택(`(단일, 그룹, 1회 런치 행 수)`): `M<=16` m16, `17..=64` m32(2타일 공유, 32행 단위).
/// m64(4타일)는 ptxas 실측 spill(128 레지스터 상한)로 기각. 같은 본문·kb 순서·S라 행별 결과는 m16과 비트 동일.
pub fn fitq2_fused_symbols(m: u32) -> Option<(&'static str, &'static str, u32)> {
    match m {
        1..=16 => Some((SYM_MMA_M16_FUSED, SYM_MMA_M16_FUSED_GROUP, 16)),
        17..=FITQ2_FUSED_MAX_M => Some((SYM_MMA_M32_FUSED, SYM_MMA_M32_FUSED_GROUP, 32)),
        _ => None,
    }
}
pub const SYM_PLAIN8_LMHEAD_M16: &str = "fitq2_plain8_lmhead_m16_kernel";
pub const SYM_MMA_S8_B128: &str = "fitq2_mma_s8_b128_kernel";
pub const SYM_UNPACK_S8: &str = "fitq2_unpack_s8_kernel";
pub const SYM_B128_EPILOGUE_F32: &str = "fitq2_b128_epilogue_f32_kernel";
pub const SYM_MOE_GEMV_F32: &str = "fitq2_moe_gemv_f32_kernel";

/// 로드 시 존재 여부를 선검증하는 전체 심볼 목록(7종).
pub const FITQ2_KERNEL_SYMBOLS: [&str; 7] = [
    SYM_RHT_QUANT_F32,
    SYM_RHT_QUANT_BF16,
    SYM_GEMV_F32,
    SYM_MMA_S8_B128,
    SYM_UNPACK_S8,
    SYM_B128_EPILOGUE_F32,
    SYM_MOE_GEMV_F32,
];

/// FITQ 2.0 커널 런치 파라미터(순수 계산 결과).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitq2LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
}

/// `linear_f32` 자동 경로 선택 결과.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fitq2LinearPath {
    /// 소배치(`M <= 2`): `fitq2_gemv_f32_kernel` (`dp4a` + K 4분할/warp FHT).
    Gemv,
    /// 중·대배치(`M > 2`): `fitq2_mma_s8_b128_kernel` (`mma.sync.m16n8k32.s8`).
    Mma,
}

/// 배치 크기 `m`에 따른 `linear_f32` 커널 경로 선택(순수 함수).
#[inline]
pub const fn fitq2_select_linear_path(m: u32) -> Fitq2LinearPath {
    if m <= 2 {
        Fitq2LinearPath::Gemv
    } else {
        Fitq2LinearPath::Mma
    }
}

/// block-128 A8 동적 양자화 스크래치 버퍼 오프셋 `(a_i8_off, a_scale_off, a_sum_off, total_bytes)`.
///
/// 모든 파트는 [`FITQ2_GPU_ALIGN`](256B) 정렬을 보장한다.
pub fn fitq2_a8_scratch_layout(max_rows: usize, max_k: usize) -> Result<(u64, u64, u64, usize), String> {
    if max_rows == 0 || max_k == 0 || max_k % 128 != 0 {
        return Err(format!(
            "FITQ2 A8 스크래치 크기 오류: max_rows={max_rows}, max_k={max_k} (K는 128의 배수)"
        ));
    }
    let align = FITQ2_GPU_ALIGN;
    let align_up = |v: u64| -> Result<u64, String> {
        Ok(v.checked_add(align - 1)
            .ok_or_else(|| "FITQ2 A8 스크래치 정렬 오버플로".to_string())?
            & !(align - 1))
    };
    let a_bytes = (max_rows as u64)
        .checked_mul(max_k as u64)
        .ok_or_else(|| "FITQ2 a_i8 바이트 오버플로".to_string())?;
    let blocks = (max_k / 128) as u64;
    let meta_bytes = (max_rows as u64)
        .checked_mul(blocks)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "FITQ2 a_scale/a_sum 바이트 오버플로".to_string())?;

    let a_off = 0u64;
    let scale_off = align_up(a_bytes)?;
    let sum_off = align_up(
        scale_off
            .checked_add(meta_bytes)
            .ok_or_else(|| "FITQ2 a_sum 오프셋 오버플로".to_string())?,
    )?;
    let total = align_up(
        sum_off
            .checked_add(meta_bytes)
            .ok_or_else(|| "FITQ2 스크래치 총량 오버플로".to_string())?,
    )?;
    let total_usize = usize::try_from(total).map_err(|_| "FITQ2 스크래치 usize 초과".to_string())?;
    Ok((a_off, scale_off, sum_off, total_usize))
}

fn check_code_id(code_id: u32) -> Result<(), String> {
    if code_id > 15 {
        return Err(format!("FITQ2 code_id 범위 오류: {code_id} (허용 0..=15)"));
    }
    Ok(())
}

fn check_rot_out_and_n(n: u32, rot_out: u32) -> Result<(), String> {
    if n == 0 {
        return Err("FITQ2 N은 0보다 커야 함".into());
    }
    match rot_out {
        1 => {
            if n % 16 != 0 {
                return Err(format!("FITQ2 rot_out=1은 N이 16의 배수여야 함(N={n})"));
            }
            Ok(())
        }
        128 => {
            if n % 128 != 0 {
                return Err(format!("FITQ2 rot_out=128은 N이 128의 배수여야 함(N={n})"));
            }
            Ok(())
        }
        other => Err(format!(
            "FITQ2 rot_out 미지원 값: {other} (허용 1 또는 128)"
        )),
    }
}

/// 1·2) `fitq2_rht_quant_a8_b128_{f32,bf16}_kernel` 런치 설정 계산.
///
/// - `rot_in <= 128` (`1` 또는 `128`): `grid(K/128, M, 1)`, `block(32, 1, 1)`, `smem=0`
/// - `rot_in > 128` (`256`/`512`/`4096`): `grid(K/rot_in, M, 1)`, `block(256, 1, 1)`, `smem=4*rot_in`
pub fn fitq2_rht_quant_launch(m: u32, k: u32, rot_in: u32) -> Result<Fitq2LaunchConfig, String> {
    if m == 0 || k == 0 || k % 128 != 0 {
        return Err(format!(
            "FITQ2 RHT+A8 차원 오류: M={m}, K={k} (M>0, K%128==0)"
        ));
    }
    if !matches!(rot_in, 1 | 128 | 256 | 512 | 4096) {
        return Err(format!(
            "FITQ2 rot_in 미지원 값: {rot_in} (허용 1/128/256/512/4096)"
        ));
    }
    if rot_in <= 128 {
        Ok(Fitq2LaunchConfig {
            grid: [k / 128, m, 1],
            block: [32, 1, 1],
            shared_mem_bytes: 0,
        })
    } else {
        if k % rot_in != 0 {
            return Err(format!(
                "FITQ2 rot_in={rot_in}이 K={k}를 나누지 못함"
            ));
        }
        Ok(Fitq2LaunchConfig {
            grid: [k / rot_in, m, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 4 * rot_in,
        })
    }
}

/// 3) `fitq2_gemv_f32_kernel` 런치 설정 계산.
///
/// - `rot_out == 1`: `grid(N/16, M, 1)`, `block(512, 1, 1)`, `smem=0`
/// - `rot_out == 128`: `grid(N/128, M, 1)`, `block(1024, 1, 1)`, `smem=0`
pub fn fitq2_gemv_launch(n: u32, k: u32, m: u32, rot_out: u32) -> Result<Fitq2LaunchConfig, String> {
    if m == 0 || k == 0 || k % 128 != 0 {
        return Err(format!(
            "FITQ2 GEMV 차원 오류: M={m}, K={k} (M>0, K%128==0)"
        ));
    }
    check_rot_out_and_n(n, rot_out)?;
    if rot_out == 1 {
        Ok(Fitq2LaunchConfig {
            grid: [n / 16, m, 1],
            block: [512, 1, 1],
            shared_mem_bytes: 0,
        })
    } else {
        Ok(Fitq2LaunchConfig {
            grid: [n / 128, m, 1],
            block: [1024, 1, 1],
            shared_mem_bytes: 0,
        })
    }
}

/// split-K GEMV 분할 수 `S`(적용 불가·불필요면 `None`).
///
/// 기존 GEMV는 128행당 1 CTA(1024스레드)가 K 전체를 직렬 순회하므로 `N/128`이 SM 수보다 작으면
/// GPU가 비어 있다. CTA 수가 약 `target_ctas`가 되도록 K를 나누되 청크당 최소 2 블록(256)을 유지한다.
pub fn fitq2_gemv_splitk_plan(n: u32, k: u32, m: u32, target_ctas: u32) -> Option<u32> {
    if m == 0 || m > 2 || n == 0 || n % 128 != 0 || k % 128 != 0 {
        return None;
    }
    let tiles = n / 128;
    let nb = k / 128;
    if tiles >= target_ctas || nb < 4 {
        return None;
    }
    let s = target_ctas.div_ceil(tiles).min(nb / 2).max(1);
    // 실제 청크 수(마지막 청크가 비지 않게)로 정규화.
    let per = nb.div_ceil(s);
    let s = nb.div_ceil(per);
    (s >= 2).then_some(s)
}

/// 검증창(`2 <= M <= 16`) split-K MMA 분할 수. M=1 split-K와 **같은 S**를 써야
/// 행·토큰별 부분합이 비트 동일(AR==Spec, POSTMORTEM A1)하므로 `m=1` 계획을 그대로 쓴다.
pub fn fitq2_m16_splitk_plan(n: u32, k: u32, m: u32, target_ctas: u32) -> Option<u32> {
    if !(2..=16).contains(&m) {
        return None;
    }
    fitq2_gemv_splitk_plan(n, k, 1, target_ctas)
}

/// 융합 `fitq2_mma_m16_fused_kernel` (`M = 1..=16` 공용) 분할 수 `S` (`S >= 1`).
/// `N/128 >= 156` (예: Gate/Up 19968)는 `S=1` 직결 에필로그(part 0 B)로 실행하고,
/// 그 외는 `target_ctas` 기준 `S`를 반환한다. `M=1`과 `M=2..16`이 동일 `S`를 써 `AR==Spec` 100% 보장.
pub fn fitq2_m16_fused_plan(
    n: u32,
    k: u32,
    m: u32,
    code_id: u32,
    rot_out: u32,
    target_ctas: u32,
    gate_s1: bool,
) -> Option<u32> {
    if !(1..=16).contains(&m) || n == 0 || n % 128 != 0 || k == 0 || k % 128 != 0 {
        return None;
    }
    if rot_out != 1 && rot_out != 128 {
        return None;
    }
    let code = ds_core::fitq2_pack::FqCode::from_code_id(code_id)?;
    if code.words_per_tile() % 4 != 0 {
        return None;
    }
    let tiles = n / 128;
    let nb = k / 128;
    if gate_s1 && tiles >= 156 {
        return Some(1);
    }
    if tiles >= target_ctas || nb < 4 {
        return Some(1);
    }
    let s = target_ctas.div_ceil(tiles).min(nb / 2).max(1);
    let per = nb.div_ceil(s);
    Some(nb.div_ceil(per).max(1))
}

/// 4) `fitq2_mma_s8_b128_kernel` 런치 설정 계산.
///
/// - `grid(N/(rot_out==1 ? 16 : 128), ceil(M/8), 1)`, `block(256, 1, 1)`, `smem=0`
pub fn fitq2_mma_launch(n: u32, k: u32, m: u32, rot_out: u32) -> Result<Fitq2LaunchConfig, String> {
    if m == 0 || k == 0 || k % 128 != 0 {
        return Err(format!(
            "FITQ2 MMA 차원 오류: M={m}, K={k} (M>0, K%128==0)"
        ));
    }
    check_rot_out_and_n(n, rot_out)?;
    let gx = if rot_out == 1 { n / 16 } else { n / 128 };
    Ok(Fitq2LaunchConfig {
        grid: [gx, m.div_ceil(8), 1],
        block: [256, 1, 1],
        shared_mem_bytes: 0,
    })
}

/// 5) `fitq2_unpack_s8_kernel` 런치 설정 계산.
///
/// - `grid(ceil(N/64), ceil(K/32), 1)`, `block(128, 1, 1)`, `smem=0`
pub fn fitq2_unpack_s8_launch(n: u32, k: u32) -> Result<Fitq2LaunchConfig, String> {
    if n == 0 || k == 0 || n % 16 != 0 || k % 16 != 0 {
        return Err(format!(
            "FITQ2 unpack_s8 차원 오류: N={n}, K={k} (N>0, K>0, 16의 배수)"
        ));
    }
    Ok(Fitq2LaunchConfig {
        grid: [n.div_ceil(64), k.div_ceil(32), 1],
        block: [128, 1, 1],
        shared_mem_bytes: 0,
    })
}

/// 6) `fitq2_b128_epilogue_f32_kernel` 런치 설정 계산.
///
/// - `grid(ceil(N/128), M, 1)`, `block(128, 1, 1)`, `smem=0`
pub fn fitq2_b128_epilogue_launch(
    n: u32,
    k: u32,
    m: u32,
    rot_out: u32,
) -> Result<Fitq2LaunchConfig, String> {
    if m == 0 || k == 0 || k % 128 != 0 {
        return Err(format!(
            "FITQ2 b128_epilogue 차원 오류: M={m}, K={k} (M>0, K%128==0)"
        ));
    }
    check_rot_out_and_n(n, rot_out)?;
    Ok(Fitq2LaunchConfig {
        grid: [n.div_ceil(128), m, 1],
        block: [128, 1, 1],
        shared_mem_bytes: 0,
    })
}

/// 7) `fitq2_moe_gemv_f32_kernel` 런치 설정 계산.
///
/// - `rot_out == 1`: `grid(N/16, topk, M)`, `block(512, 1, 1)`, `smem=0`
/// - `rot_out == 128`: `grid(N/128, topk, M)`, `block(1024, 1, 1)`, `smem=0`
pub fn fitq2_moe_gemv_launch(
    n: u32,
    k: u32,
    m: u32,
    topk: u32,
    rot_out: u32,
) -> Result<Fitq2LaunchConfig, String> {
    if m == 0 || topk == 0 || k == 0 || k % 128 != 0 {
        return Err(format!(
            "FITQ2 MoE GEMV 차원 오류: M={m}, topk={topk}, K={k}"
        ));
    }
    check_rot_out_and_n(n, rot_out)?;
    if rot_out == 1 {
        Ok(Fitq2LaunchConfig {
            grid: [n / 16, topk, m],
            block: [512, 1, 1],
            shared_mem_bytes: 0,
        })
    } else {
        Ok(Fitq2LaunchConfig {
            grid: [n / 128, topk, m],
            block: [1024, 1, 1],
            shared_mem_bytes: 0,
        })
    }
}

/// 임베디드 `fitq2_sm86.cubin` 모듈과 7개 커널 안전 디스패치를 제공하는 공용 실행기.
/// `fitq2_prefill_sm86` 청크 프리필 Dense GEMM(`M > 16`): 언팩된 INT8 가중치 × A8(b128) → FP32(+역 FHT).
/// Qwen4 트랙 G에서 검증된 `fitq2_pf_dense_kernel`을 그대로 쓴다(64행 타일, cp.async 2단).
pub struct Fitq2PrefillKernels<'d> {
    module: CudaModule<'d>,
}

impl<'d> Fitq2PrefillKernels<'d> {
    pub const DENSE: &'static str = "fitq2_pf_dense_kernel";
    /// 패킹 스트림 직독 Dense(언팩 DRAM 사본 없음, C6). 인자 순서는 `DENSE`와 같고 `w`만 패킹 스트림이다.
    pub const DENSE_PACKED: &'static str = "fitq2_pf_dense_packed_kernel";
    /// `DENSE_PACKED`와 같은 본문·비트의 SM당 2블록 판(fq4=10·fq5=12 전용, [`Self::b2_ok`]).
    pub const DENSE_PACKED_B2: &'static str = "fitq2_pf_dense_packed_b2_kernel";

    /// [`Self::DENSE_PACKED_B2`]가 처리하는 코드인가(그 외 코드는 `DENSE_PACKED`로 실행).
    pub fn b2_ok(proj: &Fitq2ProjBinding) -> bool {
        matches!(proj.code_id, 10 | 12)
    }

    /// [`Self::dense_packed_f32`]의 SM당 2블록 판. 호출자는 [`Self::b2_ok`]를 먼저 확인한다.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_packed_b2_f32(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        self.launch(Self::DENSE_PACKED_B2, stream, proj, proj.streams, a_i8, a_scale, a_sum, y, m)
    }

    pub fn load(driver: &'d CudaDriver) -> Result<Self, String> {
        let module = load_stem_module(driver, "fitq2_prefill_sm86")?;
        for sym in [Self::DENSE, Self::DENSE_PACKED] {
            module
                .function(sym)
                .map_err(|e| format!("fitq2_prefill_sm86 심볼 `{sym}` 조회 실패: {e}"))?;
        }
        Ok(Self { module })
    }

    /// 이 경로가 처리하는 형상인가(아니면 호출자가 기존 MMA 경로로 폴백).
    pub fn ok(proj: &Fitq2ProjBinding, m: u32, wbuf_bytes: usize) -> bool {
        m > 16
            && proj.n % 128 == 0
            && proj.k % 128 == 0
            && (proj.n as usize) * (proj.k as usize) <= wbuf_bytes
            && (proj.rot_out == 1 || proj.rot_out == 128)
    }

    /// `w8`(`[N, K]` signed INT8, `Fitq2Kernels::unpack_s8` 결과)로 Dense GEMM을 실행한다.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_f32(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        w8: u64,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        self.launch(Self::DENSE, stream, proj, w8, a_i8, a_scale, a_sum, y, m)
    }

    /// 패킹 스트림(`proj.streams`)을 직접 디코드하는 Dense GEMM. `dense_f32`(언팩 후)와 비트 동일.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_packed_f32(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        self.launch(Self::DENSE_PACKED, stream, proj, proj.streams, a_i8, a_scale, a_sum, y, m)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        sym: &str,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        w8: u64,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        self.launch_cfg(
            sym,
            [proj.n / 128, m.div_ceil(64), 1],
            [256, 1, 1],
            0,
            stream,
            proj,
            w8,
            a_i8,
            a_scale,
            a_sum,
            y,
            m,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_cfg(
        &self,
        sym: &str,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        w8: u64,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        let func = self
            .module
            .function(sym)
            .map_err(|e| format!("{sym} 조회 실패: {e}"))?;
        let (mut w8, mut s_row, mut out_signs) = (w8, proj.s_row, proj.out_signs);
        let (mut a_i8, mut a_scale, mut a_sum, mut y) = (a_i8, a_scale, a_sum, y);
        let (mut n, mut k, mut mm, mut code, mut unit, mut rot) =
            (proj.n, proj.k, m, proj.code_id, proj.unit, proj.rot_out);
        let mut params: [*mut c_void; 13] = [
            (&mut w8 as *mut u64).cast(),
            (&mut s_row as *mut u64).cast(),
            (&mut out_signs as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut y as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut mm as *mut u32).cast(),
            (&mut code as *mut u32).cast(),
            (&mut unit as *mut f32).cast(),
            (&mut rot as *mut u32).cast(),
        ];
        // SAFETY: params는 `fitq2_pf_dense*` 커널 C ABI 인자 순서·타입과 일치하며 launch 반환까지 유효하다.
        unsafe {
            func.launch_raw(
                grid,
                block,
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        }
        .map_err(|e| format!("{sym} 실행 실패: {e}"))
    }
}

pub struct Fitq2Kernels<'d> {
    module: CudaModule<'d>,
}

impl<'d> Fitq2Kernels<'d> {
    /// 임베디드(또는 매니페스트·`DS_RUNTIME_CUBIN_DIR`) `"fitq2_sm86"` 분할 그룹 cubin 전체를 로드하고
    /// 7개 심볼을 선검증한다. 커널 이름은 소속 모듈로 자동 라우팅된다.
    pub fn load(driver: &'d CudaDriver) -> Result<Self, String> {
        let images = stem_images(FITQ2_CUBIN_STEM)?;
        for image in &images {
            validate_cubin(image).map_err(|e| format!("fitq2_sm86 cubin ELF 검증 실패: {e}"))?;
        }
        let refs: Vec<&[u8]> = images.iter().map(|b| &**b).collect();
        let module = driver
            .module_load_group(&refs)
            .map_err(|e| format!("fitq2_sm86 모듈 로드 실패: {e}"))?;
        Self::from_module(module)
    }

    /// 명시 cubin 바이트(분할 전 단일 이미지 또는 모든 심볼을 담은 단일 cubin)로 로드하고 7개 심볼 존재를 선검증한다.
    pub fn load_from_bytes(driver: &'d CudaDriver, cubin: &[u8]) -> Result<Self, String> {
        validate_cubin(cubin).map_err(|e| format!("fitq2_sm86 cubin ELF 검증 실패: {e}"))?;
        let module = driver
            .module_load_data(cubin)
            .map_err(|e| format!("fitq2_sm86 모듈 로드 실패: {e}"))?;
        Self::from_module(module)
    }

    fn from_module(module: CudaModule<'d>) -> Result<Self, String> {
        for sym in FITQ2_KERNEL_SYMBOLS {
            module
                .function(sym)
                .map_err(|e| format!("fitq2_sm86 심볼 조회 실패({sym}): {e}"))?;
        }
        Ok(Self { module })
    }

    /// 내부 CUDA 모듈 참조.
    pub fn module(&self) -> &CudaModule<'d> {
        &self.module
    }

    fn launch(
        &self,
        symbol: &str,
        cfg: Fitq2LaunchConfig,
        stream: &CudaStream<'_>,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let func = self
            .module
            .function(symbol)
            .map_err(|e| format!("fitq2_sm86 함수 조회 실패({symbol}): {e}"))?;
        // SAFETY: 호출자가 전달한 params 배열은 각 커널 C ABI 인자 순서·타입과 일치하며
        // cuLaunchKernel 반환까지 스택에 살아 있다.
        unsafe {
            func.launch_raw(
                cfg.grid,
                cfg.block,
                cfg.shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        }
        .map_err(|e| format!("fitq2_sm86 커널 실행 실패({symbol}): {e}"))
    }

    /// 1) FP32 입력 `[M, K]` → RHT(`sign_in`, `rot_in`) + block-128 동적 A8 양자화.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_a8_b128_f32(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        sign_in: u64,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        m: u32,
        k: u32,
        rot_in: u32,
    ) -> Result<(), String> {
        if x == 0 || a_i8 == 0 || a_scale == 0 || a_sum == 0 {
            return Err("FITQ2 quant_a8_b128_f32: 디바이스 포인터 0".into());
        }
        let cfg = fitq2_rht_quant_launch(m, k, rot_in)?;
        let (mut x, mut sign_in, mut a_i8, mut a_scale, mut a_sum, mut k, mut rot_in) =
            (x, sign_in, a_i8, a_scale, a_sum, k, rot_in);
        let mut params: [*mut c_void; 7] = [
            (&mut x as *mut u64).cast(),
            (&mut sign_in as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut k as *mut u32).cast(),
            (&mut rot_in as *mut u32).cast(),
        ];
        self.launch(SYM_RHT_QUANT_F32, cfg, stream, &mut params)
    }

    /// 2) BF16 입력 `[M, K]` → RHT(`sign_in`, `rot_in`) + block-128 동적 A8 양자화.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_a8_b128_bf16(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        sign_in: u64,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        m: u32,
        k: u32,
        rot_in: u32,
    ) -> Result<(), String> {
        if x == 0 || a_i8 == 0 || a_scale == 0 || a_sum == 0 {
            return Err("FITQ2 quant_a8_b128_bf16: 디바이스 포인터 0".into());
        }
        let cfg = fitq2_rht_quant_launch(m, k, rot_in)?;
        let (mut x, mut sign_in, mut a_i8, mut a_scale, mut a_sum, mut k, mut rot_in) =
            (x, sign_in, a_i8, a_scale, a_sum, k, rot_in);
        let mut params: [*mut c_void; 7] = [
            (&mut x as *mut u64).cast(),
            (&mut sign_in as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut k as *mut u32).cast(),
            (&mut rot_in as *mut u32).cast(),
        ];
        self.launch(SYM_RHT_QUANT_BF16, cfg, stream, &mut params)
    }

    /// 2b) 대형 프리필 cuBLAS INT8 전용: BF16 입력 `[M, K]` → RHT(`rot_in` 1/128) + Per-Row A8 양자화.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_a8_row_bf16(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        sign_in: u64,
        a_i8: u64,
        amax_out: u64,
        sum_out: u64,
        m: u32,
        k: u32,
        rot_in: u32,
    ) -> Result<(), String> {
        if x == 0 || a_i8 == 0 || amax_out == 0 || sum_out == 0 {
            return Err("FITQ2 quant_a8_row_bf16: 디바이스 포인터 0".into());
        }
        if m == 0 || k == 0 || k % 128 != 0 || !matches!(rot_in, 1 | 128) {
            return Err(format!(
                "FITQ2 quant_a8_row_bf16 차원 오류: M={m}, K={k}, rot_in={rot_in}"
            ));
        }
        let cfg = Fitq2LaunchConfig {
            grid: [m, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let (mut x, mut sign_in, mut a_i8, mut amax_out, mut sum_out, mut k, mut rot_in) =
            (x, sign_in, a_i8, amax_out, sum_out, k, rot_in);
        let mut params: [*mut c_void; 7] = [
            (&mut x as *mut u64).cast(),
            (&mut sign_in as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut amax_out as *mut u64).cast(),
            (&mut sum_out as *mut u64).cast(),
            (&mut k as *mut u32).cast(),
            (&mut rot_in as *mut u32).cast(),
        ];
        self.launch(SYM_RHT_QUANT_ROW_BF16, cfg, stream, &mut params)
    }

    /// 2c) 대형 프리필 cuBLAS INT8 결과 `c_i32 [M, N]` → FP32 `y [M, N]` (+`rot_out=128` 역-FHT).
    /// `c_i32 == y` 인플레이스 실행 안전.
    #[allow(clippy::too_many_arguments)]
    pub fn i32_epilogue_f32(
        &self,
        stream: &CudaStream<'_>,
        c_i32: u64,
        amax: u64,
        sum_a: u64,
        proj: &Fitq2ProjBinding,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        if c_i32 == 0 || amax == 0 || sum_a == 0 || proj.s_row == 0 || y == 0 {
            return Err("FITQ2 i32_epilogue_f32: 디바이스 포인터 0".into());
        }
        check_code_id(proj.code_id)?;
        check_rot_out_and_n(proj.n, proj.rot_out)?;
        if proj.n % 128 != 0 || m == 0 {
            return Err(format!("FITQ2 i32_epilogue_f32 차원 오류: M={m}, N={}", proj.n));
        }
        let cfg = Fitq2LaunchConfig {
            grid: [proj.n / 128, m.div_ceil(16), 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let (mut c_i32, mut amax, mut sum_a, mut s_row, mut out_signs, mut y) =
            (c_i32, amax, sum_a, proj.s_row, proj.out_signs, y);
        let (mut mm, mut n, mut code_id, mut unit, mut rot_out) =
            (m, proj.n, proj.code_id, proj.unit, proj.rot_out);
        let mut params: [*mut c_void; 11] = [
            (&mut c_i32 as *mut u64).cast(),
            (&mut amax as *mut u64).cast(),
            (&mut sum_a as *mut u64).cast(),
            (&mut s_row as *mut u64).cast(),
            (&mut out_signs as *mut u64).cast(),
            (&mut y as *mut u64).cast(),
            (&mut mm as *mut u32).cast(),
            (&mut n as *mut u32).cast(),
            (&mut code_id as *mut u32).cast(),
            (&mut unit as *mut f32).cast(),
            (&mut rot_out as *mut u32).cast(),
        ];
        self.launch(SYM_I32_EPILOGUE_F32, cfg, stream, &mut params)
    }

    /// 2d) 대형 프리필 Gate+Up `c_i32` 직결 1-Pass 융합: H128 → SwiGLU → Down RHT-128 + Per-Row INT8.
    #[allow(clippy::too_many_arguments)]
    pub fn i32_swiglu_quant_row(
        &self,
        stream: &CudaStream<'_>,
        gate_i32: u64,
        up_i32: u64,
        in_amax: u64,
        in_sum: u64,
        gate: &Fitq2ProjBinding,
        up: &Fitq2ProjBinding,
        down: &Fitq2ProjBinding,
        a_out: u64,
        amax_out: u64,
        sum_out: u64,
        m: u32,
    ) -> Result<(), String> {
        if gate_i32 == 0 || up_i32 == 0 || in_amax == 0 || in_sum == 0 || a_out == 0 {
            return Err("FITQ2 i32_swiglu_quant_row: 디바이스 포인터 0".into());
        }
        if gate.n != 19_968 || up.n != 19_968 || down.k != 19_968 || m == 0 {
            return Err(format!("FITQ2 i32_swiglu_quant_row 차원 오류: M={m}, N={}", gate.n));
        }
        let cfg = Fitq2LaunchConfig {
            grid: [m, 1, 1],
            block: [512, 1, 1],
            shared_mem_bytes: 0,
        };
        let (mut gate_i32, mut up_i32, mut in_amax, mut in_sum) = (gate_i32, up_i32, in_amax, in_sum);
        let (mut g_rows, mut g_osigns, mut g_code, mut g_unit) =
            (gate.s_row, gate.out_signs, gate.code_id, gate.unit);
        let (mut u_rows, mut u_osigns, mut u_code, mut u_unit) =
            (up.s_row, up.out_signs, up.code_id, up.unit);
        let (mut d_isigns, mut a_out, mut amax_out, mut sum_out) =
            (down.sign_in, a_out, amax_out, sum_out);
        let (mut k, mut d_rot_in) = (down.k, down.rot_in);
        let mut params: [*mut c_void; 18] = [
            (&mut gate_i32 as *mut u64).cast(),
            (&mut up_i32 as *mut u64).cast(),
            (&mut in_amax as *mut u64).cast(),
            (&mut in_sum as *mut u64).cast(),
            (&mut g_rows as *mut u64).cast(),
            (&mut g_osigns as *mut u64).cast(),
            (&mut g_code as *mut u32).cast(),
            (&mut g_unit as *mut f32).cast(),
            (&mut u_rows as *mut u64).cast(),
            (&mut u_osigns as *mut u64).cast(),
            (&mut u_code as *mut u32).cast(),
            (&mut u_unit as *mut f32).cast(),
            (&mut d_isigns as *mut u64).cast(),
            (&mut a_out as *mut u64).cast(),
            (&mut amax_out as *mut u64).cast(),
            (&mut sum_out as *mut u64).cast(),
            (&mut k as *mut u32).cast(),
            (&mut d_rot_in as *mut u32).cast(),
        ];
        self.launch(SYM_I32_SWIGLU_QUANT_ROW, cfg, stream, &mut params)
    }

    /// 2e) 대형 프리필 Q+AttnGate+K+V `[8704 × 6656]` 1방 cuBLAS INT8 에필로그.
    #[allow(clippy::too_many_arguments)]
    pub fn i32_qgkv_epilogue_f32(
        &self,
        stream: &CudaStream<'_>,
        c_i32: u64,
        amax: u64,
        sum_a: u64,
        q: (&Fitq2ProjBinding, u64),
        g: (&Fitq2ProjBinding, u64),
        k: (&Fitq2ProjBinding, u64),
        v: (&Fitq2ProjBinding, u64),
        m: u32,
    ) -> Result<(), String> {
        if c_i32 == 0 || amax == 0 || sum_a == 0 || m == 0 {
            return Err("FITQ2 i32_qgkv_epilogue_f32: 포인터/M 오류".into());
        }
        let cfg = Fitq2LaunchConfig {
            grid: [68, m.div_ceil(16), 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let (mut c_i32, mut amax, mut sum_a) = (c_i32, amax, sum_a);
        let (mut qr, mut qo, mut qc, mut qu, mut qd) = (q.0.s_row, q.0.out_signs, q.0.code_id, q.0.unit, q.1);
        let (mut gr, mut go, mut gc, mut gu, mut gd) = (g.0.s_row, g.0.out_signs, g.0.code_id, g.0.unit, g.1);
        let (mut kr, mut ko, mut kc, mut ku, mut kd) = (k.0.s_row, k.0.out_signs, k.0.code_id, k.0.unit, k.1);
        let (mut vr, mut vo, mut vc, mut vu, mut vd) = (v.0.s_row, v.0.out_signs, v.0.code_id, v.0.unit, v.1);
        let mut mm = m;
        let mut params: [*mut c_void; 24] = [
            (&mut c_i32 as *mut u64).cast(),
            (&mut amax as *mut u64).cast(),
            (&mut sum_a as *mut u64).cast(),
            (&mut qr as *mut u64).cast(),
            (&mut qo as *mut u64).cast(),
            (&mut qc as *mut u32).cast(),
            (&mut qu as *mut f32).cast(),
            (&mut qd as *mut u64).cast(),
            (&mut gr as *mut u64).cast(),
            (&mut go as *mut u64).cast(),
            (&mut gc as *mut u32).cast(),
            (&mut gu as *mut f32).cast(),
            (&mut gd as *mut u64).cast(),
            (&mut kr as *mut u64).cast(),
            (&mut ko as *mut u64).cast(),
            (&mut kc as *mut u32).cast(),
            (&mut ku as *mut f32).cast(),
            (&mut kd as *mut u64).cast(),
            (&mut vr as *mut u64).cast(),
            (&mut vo as *mut u64).cast(),
            (&mut vc as *mut u32).cast(),
            (&mut vu as *mut f32).cast(),
            (&mut vd as *mut u64).cast(),
            (&mut mm as *mut u32).cast(),
        ];
        self.launch(SYM_I32_QGKV_EPILOGUE_F32, cfg, stream, &mut params)
    }

    /// 2f) 대형 프리필 OProj `c_i32` 직결 1-Pass: H128 → Centered PostNorm → Residual Add → Centered FfnNorm → Gate Per-Row INT8.
    #[allow(clippy::too_many_arguments)]
    pub fn i32_postnorm_rmsnorm_quant_row(
        &self,
        stream: &CudaStream<'_>,
        residual: u64,
        c_i32: u64,
        in_amax: u64,
        in_sum: u64,
        o_proj: &Fitq2ProjBinding,
        post_w: u64,
        post_eps: f32,
        norm_w: u64,
        norm_eps: f32,
        next_isigns: u64,
        a_out: u64,
        amax_out: u64,
        sum_out: u64,
        next_rot_in: u32,
        m: u32,
    ) -> Result<(), String> {
        if residual == 0 || c_i32 == 0 || in_amax == 0 || in_sum == 0 || post_w == 0 || norm_w == 0 || a_out == 0 {
            return Err("FITQ2 i32_postnorm_rmsnorm_quant_row: 디바이스 포인터 0".into());
        }
        if o_proj.n != 6656 || m == 0 || !matches!(next_rot_in, 1 | 128) {
            return Err(format!("FITQ2 i32_postnorm_rmsnorm_quant_row 차원 오류: M={m}, N={}", o_proj.n));
        }
        let cfg = Fitq2LaunchConfig {
            grid: [m, 1, 1],
            block: [512, 1, 1],
            shared_mem_bytes: 0,
        };
        let (mut residual, mut c_i32, mut in_amax, mut in_sum) = (residual, c_i32, in_amax, in_sum);
        let (mut o_rows, mut o_osigns, mut o_code, mut o_unit) =
            (o_proj.s_row, o_proj.out_signs, o_proj.code_id, o_proj.unit);
        let (mut post_w, mut post_eps, mut norm_w, mut norm_eps) = (post_w, post_eps, norm_w, norm_eps);
        let (mut next_isigns, mut a_out, mut amax_out, mut sum_out, mut next_rot_in) =
            (next_isigns, a_out, amax_out, sum_out, next_rot_in);
        let mut params: [*mut c_void; 17] = [
            (&mut residual as *mut u64).cast(),
            (&mut c_i32 as *mut u64).cast(),
            (&mut in_amax as *mut u64).cast(),
            (&mut in_sum as *mut u64).cast(),
            (&mut o_rows as *mut u64).cast(),
            (&mut o_osigns as *mut u64).cast(),
            (&mut o_code as *mut u32).cast(),
            (&mut o_unit as *mut f32).cast(),
            (&mut post_w as *mut u64).cast(),
            (&mut post_eps as *mut f32).cast(),
            (&mut norm_w as *mut u64).cast(),
            (&mut norm_eps as *mut f32).cast(),
            (&mut next_isigns as *mut u64).cast(),
            (&mut a_out as *mut u64).cast(),
            (&mut amax_out as *mut u64).cast(),
            (&mut sum_out as *mut u64).cast(),
            (&mut next_rot_in as *mut u32).cast(),
        ];
        self.launch(SYM_I32_POSTNORM_RMSNORM_QUANT_ROW, cfg, stream, &mut params)
    }

    /// 5b) 고속 SMEM 전치 언팩(`N%16==0, K%128==0`): 읽기+쓰기 100% 병합 128B 풀-버스트.
    pub fn unpack_s8_fast(
        &self,
        stream: &CudaStream<'_>,
        streams: u64,
        q_s8: u64,
        n: u32,
        k: u32,
        code_id: u32,
    ) -> Result<(), String> {
        if streams == 0 || q_s8 == 0 {
            return Err("FITQ2 unpack_s8_fast: 디바이스 포인터 0".into());
        }
        if n == 0 || k == 0 || n % 16 != 0 || k % 128 != 0 {
            return self.unpack_s8(stream, streams, q_s8, n, k, code_id);
        }
        check_code_id(code_id)?;
        let cfg = Fitq2LaunchConfig {
            grid: [k / 128, n / 16, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let (mut streams, mut q_s8, mut n, mut k, mut code_id) = (streams, q_s8, n, k, code_id);
        let mut params: [*mut c_void; 5] = [
            (&mut streams as *mut u64).cast(),
            (&mut q_s8 as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut code_id as *mut u32).cast(),
        ];
        self.launch(SYM_UNPACK_S8_FAST, cfg, stream, &mut params)
    }

    /// 3) `fitq2_gemv_f32_kernel` 직접 실행.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f32(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        if proj.streams == 0 || proj.s_row == 0 || a_i8 == 0 || a_scale == 0 || a_sum == 0 || y == 0
        {
            return Err("FITQ2 gemv_f32: 디바이스 포인터 0".into());
        }
        check_code_id(proj.code_id)?;
        let cfg = fitq2_gemv_launch(proj.n, proj.k, m, proj.rot_out)?;
        let mut streams = proj.streams;
        let mut s_row = proj.s_row;
        let mut out_signs = proj.out_signs;
        let (mut a_i8, mut a_scale, mut a_sum, mut y) = (a_i8, a_scale, a_sum, y);
        let (mut n, mut k, mut m) = (proj.n, proj.k, m);
        let mut code_id = proj.code_id;
        let mut unit = proj.unit;
        let mut rot_out = proj.rot_out;
        let mut params: [*mut c_void; 13] = [
            (&mut streams as *mut u64).cast(),
            (&mut s_row as *mut u64).cast(),
            (&mut out_signs as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut y as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut m as *mut u32).cast(),
            (&mut code_id as *mut u32).cast(),
            (&mut unit as *mut f32).cast(),
            (&mut rot_out as *mut u32).cast(),
        ];
        self.launch(SYM_GEMV_F32, cfg, stream, &mut params)
    }

    /// split-K GEMV(`M <= 2`): 부분합 커널 + 합산·역회전 커널. `ws`는 `S*M*N*4` 바이트 이상.
    /// 분할이 불필요/불가하면 `Ok(false)`를 돌려주고 아무것도 실행하지 않는다(호출자가 기존 경로 사용).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f32_splitk(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
        ws: u64,
        ws_bytes: usize,
        target_ctas: u32,
    ) -> Result<bool, String> {
        let Some(s) = fitq2_gemv_splitk_plan(proj.n, proj.k, m, target_ctas) else {
            return Ok(false);
        };
        let need = s as usize * m as usize * proj.n as usize * 4;
        if ws == 0 || need > ws_bytes {
            return Ok(false);
        }
        if proj.streams == 0 || proj.s_row == 0 || a_i8 == 0 || a_scale == 0 || a_sum == 0 || y == 0
        {
            return Err("FITQ2 gemv_f32_splitk: 디바이스 포인터 0".into());
        }
        check_code_id(proj.code_id)?;
        let (mut streams, mut a_i8, mut a_scale, mut a_sum, mut part) =
            (proj.streams, a_i8, a_scale, a_sum, ws);
        let (mut n, mut k, mut mm, mut code_id, mut ss) = (proj.n, proj.k, m, proj.code_id, s);
        let mut p1: [*mut c_void; 10] = [
            (&mut streams as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut part as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut mm as *mut u32).cast(),
            (&mut code_id as *mut u32).cast(),
            (&mut ss as *mut u32).cast(),
        ];
        let cfg1 = Fitq2LaunchConfig {
            grid: [proj.n / 128, s, m],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.launch(SYM_GEMV_SPLITK_PARTIAL, cfg1, stream, &mut p1)?;
        self.splitk_finish(stream, proj, ws, y, m, s)?;
        Ok(true)
    }

    /// 검증창 split-K MMA(`2 <= M <= 16`): W 1회 디코드 + 두 토큰 타일 mma 부분합 →
    /// `fitq2_gemv_splitk_finish_kernel`. 불가하면 `Ok(false)`(호출자가 기존 경로 사용).
    #[allow(clippy::too_many_arguments)]
    pub fn mma_m16_splitk(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
        ws: u64,
        ws_bytes: usize,
        target_ctas: u32,
    ) -> Result<bool, String> {
        let Some(s) = fitq2_m16_splitk_plan(proj.n, proj.k, m, target_ctas) else {
            return Ok(false);
        };
        let need = s as usize * m as usize * proj.n as usize * 4;
        if ws == 0 || need > ws_bytes {
            return Ok(false);
        }
        if proj.streams == 0 || proj.s_row == 0 || a_i8 == 0 || a_scale == 0 || a_sum == 0 || y == 0
        {
            return Err("FITQ2 mma_m16_splitk: 디바이스 포인터 0".into());
        }
        check_code_id(proj.code_id)?;
        let (mut streams, mut a_i8, mut a_scale, mut a_sum, mut part) =
            (proj.streams, a_i8, a_scale, a_sum, ws);
        let (mut n, mut k, mut mm, mut code_id, mut ss) = (proj.n, proj.k, m, proj.code_id, s);
        let mut p1: [*mut c_void; 10] = [
            (&mut streams as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut part as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut mm as *mut u32).cast(),
            (&mut code_id as *mut u32).cast(),
            (&mut ss as *mut u32).cast(),
        ];
        let cfg1 = Fitq2LaunchConfig {
            grid: [proj.n / 128, s, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.launch(SYM_MMA_M16_SPLITK_PARTIAL, cfg1, stream, &mut p1)?;
        self.splitk_finish(stream, proj, ws, y, m, s)?;
        Ok(true)
    }

    /// 융합 `fitq2_mma_m16_fused_kernel` (`M = 1..=16` 공용):
    /// `splitk_finish` 별도 런치 416회 제거 + `S=1` 직결 에필로그 + `S>=2` `counters` 고정순서 합산.
    #[allow(clippy::too_many_arguments)]
    pub fn mma_m16_fused(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
        ws: u64,
        ws_bytes: usize,
        counters: u64,
        counters_tiles: u32,
        target_ctas: u32,
        gate_s1: bool,
    ) -> Result<bool, String> {
        let Some((sym, _, step)) = fitq2_fused_symbols(m) else {
            return Ok(false);
        };
        // S는 M과 무관(M=1 계획)하므로 M=17..64도 m16과 같은 S → 행별 비트 동일.
        let Some(mut s) = fitq2_m16_fused_plan(
            proj.n,
            proj.k,
            m.min(16),
            proj.code_id,
            proj.rot_out,
            target_ctas,
            gate_s1,
        ) else {
            return Ok(false);
        };
        let tiles = proj.n / 128;
        if s >= 2 {
            let need = s as usize * m.min(step) as usize * proj.n as usize * 4;
            if ws == 0 || need > ws_bytes || counters == 0 || tiles > counters_tiles {
                if m <= 16 {
                    return Ok(false);
                }
                // 프리필 소청크(M>16)는 작업공간이 모자라면 S=1 직결(작업공간 0 B)로 실행한다.
                s = 1;
            }
        }
        if proj.streams == 0 || proj.s_row == 0 || a_i8 == 0 || a_scale == 0 || a_sum == 0 || y == 0
        {
            return Err("FITQ2 mma_m16_fused: 디바이스 포인터 0".into());
        }
        check_code_id(proj.code_id)?;
        // 행 단위(16/32) 런치: 행 r0의 A(K B)·scale/sum(K/128 × 4 B)·y(N × 4 B) 오프셋. 런치는 같은 스트림 직렬이라
        // part·counters(atom.inc 자동 래핑) 재사용이 안전하다.
        let nb4 = u64::from(proj.k / 128) * 4;
        for r0 in (0..m).step_by(step as usize) {
            let r = u64::from(r0);
            self.launch_fused_rows(
                sym,
                stream,
                proj,
                [a_i8 + r * u64::from(proj.k), a_scale + r * nb4, a_sum + r * nb4, y + r * u64::from(proj.n) * 4],
                (ws, counters),
                (m - r0).min(step),
                s,
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fused_rows(
        &self,
        sym: &str,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        [a_i8, a_scale, a_sum, y]: [u64; 4],
        (ws, counters): (u64, u64),
        m: u32,
        s: u32,
    ) -> Result<(), String> {
        let tiles = proj.n / 128;
        let (mut streams, mut s_row, mut out_signs) = (proj.streams, proj.s_row, proj.out_signs);
        let (mut a_i8, mut a_scale, mut a_sum, mut yy) = (a_i8, a_scale, a_sum, y);
        let (mut part, mut cnt) = (ws, counters);
        let (mut n, mut k, mut mm, mut code_id, mut unit, mut rot_out, mut ss) =
            (proj.n, proj.k, m, proj.code_id, proj.unit, proj.rot_out, s);
        let mut params: [*mut c_void; 16] = [
            (&mut streams as *mut u64).cast(),
            (&mut s_row as *mut u64).cast(),
            (&mut out_signs as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut yy as *mut u64).cast(),
            (&mut part as *mut u64).cast(),
            (&mut cnt as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut mm as *mut u32).cast(),
            (&mut code_id as *mut u32).cast(),
            (&mut unit as *mut f32).cast(),
            (&mut rot_out as *mut u32).cast(),
            (&mut ss as *mut u32).cast(),
        ];
        let cfg = Fitq2LaunchConfig {
            grid: [tiles, s, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.launch(sym, cfg, stream, &mut params)
    }

    pub(crate) fn splitk_finish(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        ws: u64,
        y: u64,
        m: u32,
        s: u32,
    ) -> Result<(), String> {
        let (mut part2, mut s_row, mut out_signs, mut yy) = (ws, proj.s_row, proj.out_signs, y);
        let (mut n2, mut m2, mut s2, mut unit, mut rot_out) = (proj.n, m, s, proj.unit, proj.rot_out);
        let mut p2: [*mut c_void; 9] = [
            (&mut part2 as *mut u64).cast(),
            (&mut s_row as *mut u64).cast(),
            (&mut out_signs as *mut u64).cast(),
            (&mut yy as *mut u64).cast(),
            (&mut n2 as *mut u32).cast(),
            (&mut m2 as *mut u32).cast(),
            (&mut s2 as *mut u32).cast(),
            (&mut unit as *mut f32).cast(),
            (&mut rot_out as *mut u32).cast(),
        ];
        let cfg2 = Fitq2LaunchConfig {
            grid: [proj.n / 128, m, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.launch(SYM_GEMV_SPLITK_FINISH, cfg2, stream, &mut p2)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Fitq2GroupDescC {
    streams: u64,
    rows: u64,
    out_signs: u64,
    y: u64,
    n: u32,
    tile_begin: u32,
    code_id: u32,
    unit: f32,
    rot_out: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fitq2GroupArgsC {
    a: u64,
    scales: u64,
    sums: u64,
    part: u64,
    counters: u64,
    k: u32,
    m: u32,
    count: u32,
    s: u32,
    d: [Fitq2GroupDescC; 4],
}

impl Fitq2Kernels<'_> {
    /// 3b-2) 혼합 비트율 FITQ 2.0 그룹 융합 m16 (`Q+G+K+V` 4개→1런치, `Gate+Up` 2개→1런치, `M=1..16` 공용 → `AR==Spec`).
    #[allow(clippy::too_many_arguments)]
    pub fn mma_m16_fused_group(
        &self,
        stream: &CudaStream<'_>,
        projs: &[(Fitq2ProjBinding, u64)],
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        m: u32,
        ws: u64,
        ws_bytes: usize,
        counters: u64,
        counters_tiles: u32,
        target_ctas: u32,
        gate_s1: bool,
    ) -> Result<bool, String> {
        let Some((_, sym, step)) = fitq2_fused_symbols(m) else {
            return Ok(false);
        };
        if projs.is_empty() || projs.len() > 4 {
            return Ok(false);
        }
        let k = projs[0].0.k;
        if k == 0 || k % 128 != 0 {
            return Ok(false);
        }
        let mut total_tiles = 0u32;
        let mut d = [Fitq2GroupDescC::default(); 4];
        for (slot, (p, out)) in d.iter_mut().zip(projs.iter()) {
            if p.k != k
                || p.n == 0
                || p.n % 128 != 0
                || !matches!(p.rot_out, 1 | 128)
                || p.code_id == ds_core::fitq2_pack::FQ2_CODE_PLAIN8
                || ds_core::fitq2_pack::FqCode::from_code_id(p.code_id)
                    .map_or(true, |c| c.words_per_tile() % 4 != 0)
                || p.streams == 0
                || p.s_row == 0
                || *out == 0
            {
                return Ok(false);
            }
            *slot = Fitq2GroupDescC {
                streams: p.streams,
                rows: p.s_row,
                out_signs: p.out_signs,
                y: *out,
                n: p.n,
                tile_begin: total_tiles,
                code_id: p.code_id,
                unit: p.unit,
                rot_out: p.rot_out,
                pad: 0,
            };
            total_tiles += p.n / 128;
        }
        let nb = k / 128;
        let mut s = if gate_s1 && total_tiles >= 128 {
            1
        } else {
            let max_s = (nb / 2).max(1);
            let want = target_ctas.div_ceil(total_tiles).max(1);
            want.min(max_s).min(16)
        };
        if s >= 2 {
            let need = s as usize * m.min(step) as usize * (total_tiles as usize * 128) * 4;
            if ws == 0 || need > ws_bytes || counters == 0 || total_tiles > counters_tiles {
                if m <= 16 {
                    return Ok(false);
                }
                s = 1;
            }
        }
        if a_i8 == 0 || a_scale == 0 || a_sum == 0 {
            return Err("FITQ2 mma_m16_fused_group: 입력 포인터 0".into());
        }
        // 행 단위(16/32) 런치. 인자 구조체는 런치 시 값 복사되므로 행 오프셋만 바꿔 재사용한다.
        let nb4 = u64::from(nb) * 4;
        for r0 in (0..m).step_by(step as usize) {
            let r = u64::from(r0);
            let mut dd = d;
            for desc in dd.iter_mut().take(projs.len()) {
                desc.y += r * u64::from(desc.n) * 4;
            }
            let mut args = Fitq2GroupArgsC {
                a: a_i8 + r * u64::from(k),
                scales: a_scale + r * nb4,
                sums: a_sum + r * nb4,
                part: ws,
                counters,
                k,
                m: (m - r0).min(step),
                count: projs.len() as u32,
                s,
                d: dd,
            };
            let mut params: [*mut c_void; 1] = [(&mut args as *mut Fitq2GroupArgsC).cast()];
            let cfg = Fitq2LaunchConfig {
                grid: [total_tiles, s, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            };
            self.launch(sym, cfg, stream, &mut params)?;
        }
        Ok(true)
    }
}

impl Fitq2Kernels<'_> {
    /// 3c) `fitq2_plain8_lmhead_m16_kernel`: FITQ 2.0 `plain8` LM-head 전용 고속 MMA (`M=1..16` 공용 → `AR==Spec`).
    /// `out_logits == 0 && bmax_v != 0`이면 12.9MB 로짓 쓰기 생략 + 블록 최댓값만 기록(1-Pass argmax).
    #[allow(clippy::too_many_arguments)]
    pub fn plain8_lmhead_m16_ext(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        out_logits: u64,
        bmax_v: u64,
        bmax_i: u64,
        scan_vocab: u32,
        m: u32,
        logit_scale: f32,
        logit_cap: f32,
    ) -> Result<(), String> {
        if proj.streams == 0
            || proj.s_row == 0
            || a_i8 == 0
            || a_scale == 0
            || (out_logits == 0 && (bmax_v == 0 || bmax_i == 0))
        {
            return Err("FITQ2 plain8_lmhead_m16: 디바이스 포인터 0".into());
        }
        if proj.code_id != ds_core::fitq2_pack::FQ2_CODE_PLAIN8
            || proj.rot_out != 1
            || m == 0
            || m > 16
            || proj.n == 0
            || proj.n % 128 != 0
            || proj.k == 0
            || proj.k % 128 != 0
        {
            return Err(format!(
                "FITQ2 plain8_lmhead_m16 인자 오류: code={}, rot_out={}, M={m}, N={}, K={}",
                proj.code_id, proj.rot_out, proj.n, proj.k
            ));
        }
        let cfg = Fitq2LaunchConfig {
            grid: [proj.n / 128, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let (mut u8p, mut sr, mut ai, mut sc, mut out, mut bv, mut bi) =
            (proj.streams, proj.s_row, a_i8, a_scale, out_logits, bmax_v, bmax_i);
        let (mut mm, mut n, mut k, mut sv, mut lscale, mut lcap) =
            (m, proj.n, proj.k, scan_vocab, logit_scale, logit_cap);
        let mut params: [*mut c_void; 13] = [
            (&mut u8p as *mut u64).cast(),
            (&mut sr as *mut u64).cast(),
            (&mut ai as *mut u64).cast(),
            (&mut sc as *mut u64).cast(),
            (&mut out as *mut u64).cast(),
            (&mut bv as *mut u64).cast(),
            (&mut bi as *mut u64).cast(),
            (&mut mm as *mut u32).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut sv as *mut u32).cast(),
            (&mut lscale as *mut f32).cast(),
            (&mut lcap as *mut f32).cast(),
        ];
        self.launch(SYM_PLAIN8_LMHEAD_M16, cfg, stream, &mut params)
    }

    /// 기존 호환 래퍼(로짓 전체 기록).
    #[allow(clippy::too_many_arguments)]
    pub fn plain8_lmhead_m16(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        out_logits: u64,
        m: u32,
        logit_scale: f32,
        logit_cap: f32,
    ) -> Result<(), String> {
        self.plain8_lmhead_m16_ext(
            stream,
            proj,
            a_i8,
            a_scale,
            out_logits,
            0,
            0,
            proj.n,
            m,
            logit_scale,
            logit_cap,
        )
    }

    /// 4) `fitq2_mma_s8_b128_kernel` 직접 실행.
    #[allow(clippy::too_many_arguments)]
    pub fn mma_s8_b128_f32(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        if proj.streams == 0 || proj.s_row == 0 || a_i8 == 0 || a_scale == 0 || a_sum == 0 || y == 0
        {
            return Err("FITQ2 mma_s8_b128_f32: 디바이스 포인터 0".into());
        }
        check_code_id(proj.code_id)?;
        let cfg = fitq2_mma_launch(proj.n, proj.k, m, proj.rot_out)?;
        let mut streams = proj.streams;
        let mut s_row = proj.s_row;
        let mut out_signs = proj.out_signs;
        let (mut a_i8, mut a_scale, mut a_sum, mut y) = (a_i8, a_scale, a_sum, y);
        let (mut n, mut k, mut m) = (proj.n, proj.k, m);
        let mut code_id = proj.code_id;
        let mut unit = proj.unit;
        let mut rot_out = proj.rot_out;
        let mut params: [*mut c_void; 13] = [
            (&mut streams as *mut u64).cast(),
            (&mut s_row as *mut u64).cast(),
            (&mut out_signs as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut y as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut m as *mut u32).cast(),
            (&mut code_id as *mut u32).cast(),
            (&mut unit as *mut f32).cast(),
            (&mut rot_out as *mut u32).cast(),
        ];
        self.launch(SYM_MMA_S8_B128, cfg, stream, &mut params)
    }

    /// 고수준 선형 투영 디스패치: `M <= 2`이면 GEMV, `M > 2`이면 MMA.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32(
        &self,
        stream: &CudaStream<'_>,
        proj: &Fitq2ProjBinding,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        match fitq2_select_linear_path(m) {
            Fitq2LinearPath::Gemv => self.gemv_f32(stream, proj, a_i8, a_scale, a_sum, y, m),
            Fitq2LinearPath::Mma => self.mma_s8_b128_f32(stream, proj, a_i8, a_scale, a_sum, y, m),
        }
    }

    /// 5) `fitq2_unpack_s8_kernel`: 압축 가중치(`0..=15`)를 signed INT8 `[N, K]`로 언팩.
    pub fn unpack_s8(
        &self,
        stream: &CudaStream<'_>,
        streams: u64,
        q_s8: u64,
        n: u32,
        k: u32,
        code_id: u32,
    ) -> Result<(), String> {
        if streams == 0 || q_s8 == 0 {
            return Err("FITQ2 unpack_s8: 디바이스 포인터 0".into());
        }
        check_code_id(code_id)?;
        let cfg = fitq2_unpack_s8_launch(n, k)?;
        let (mut streams, mut q_s8, mut n, mut k, mut code_id) = (streams, q_s8, n, k, code_id);
        let mut params: [*mut c_void; 5] = [
            (&mut streams as *mut u64).cast(),
            (&mut q_s8 as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut code_id as *mut u32).cast(),
        ];
        self.launch(SYM_UNPACK_S8, cfg, stream, &mut params)
    }

    /// 6) `fitq2_b128_epilogue_f32_kernel`: `[K/128, M, N]` INT32 부분합 → FP32 최종 출력.
    #[allow(clippy::too_many_arguments)]
    pub fn b128_epilogue_f32(
        &self,
        stream: &CudaStream<'_>,
        partial: u64,
        proj: &Fitq2ProjBinding,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        m: u32,
    ) -> Result<(), String> {
        if partial == 0 || proj.s_row == 0 || a_scale == 0 || a_sum == 0 || y == 0 {
            return Err("FITQ2 b128_epilogue_f32: 디바이스 포인터 0".into());
        }
        check_code_id(proj.code_id)?;
        let cfg = fitq2_b128_epilogue_launch(proj.n, proj.k, m, proj.rot_out)?;
        let mut partial = partial;
        let mut s_row = proj.s_row;
        let mut out_signs = proj.out_signs;
        let (mut a_scale, mut a_sum, mut y) = (a_scale, a_sum, y);
        let (mut n, mut k, mut m) = (proj.n, proj.k, m);
        let mut code_id = proj.code_id;
        let mut unit = proj.unit;
        let mut rot_out = proj.rot_out;
        let mut params: [*mut c_void; 12] = [
            (&mut partial as *mut u64).cast(),
            (&mut s_row as *mut u64).cast(),
            (&mut out_signs as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut y as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut m as *mut u32).cast(),
            (&mut code_id as *mut u32).cast(),
            (&mut unit as *mut f32).cast(),
            (&mut rot_out as *mut u32).cast(),
        ];
        self.launch(SYM_B128_EPILOGUE_F32, cfg, stream, &mut params)
    }

    /// 7) `fitq2_moe_gemv_f32_kernel`: `ExpertSoA` 테이블 기반 MoE 라우팅 GEMV.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gemv_f32(
        &self,
        stream: &CudaStream<'_>,
        table: u64,
        ids: u64,
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        y: u64,
        n: u32,
        k: u32,
        m: u32,
        e: u32,
        topk: u32,
        rot_out: u32,
        a_per_route: bool,
    ) -> Result<(), String> {
        if table == 0 || ids == 0 || a_i8 == 0 || a_scale == 0 || a_sum == 0 || y == 0 {
            return Err("FITQ2 moe_gemv_f32: 디바이스 포인터 0".into());
        }
        if e == 0 {
            return Err("FITQ2 moe_gemv_f32: 전문가 수 E는 1 이상이어야 함".into());
        }
        let cfg = fitq2_moe_gemv_launch(n, k, m, topk, rot_out)?;
        let (mut table, mut ids, mut a_i8, mut a_scale, mut a_sum, mut y) =
            (table, ids, a_i8, a_scale, a_sum, y);
        let (mut n, mut k, mut m, mut e, mut topk, mut rot_out) = (n, k, m, e, topk, rot_out);
        let mut a_per_route: u32 = u32::from(a_per_route);
        let mut params: [*mut c_void; 13] = [
            (&mut table as *mut u64).cast(),
            (&mut ids as *mut u64).cast(),
            (&mut a_i8 as *mut u64).cast(),
            (&mut a_scale as *mut u64).cast(),
            (&mut a_sum as *mut u64).cast(),
            (&mut y as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut m as *mut u32).cast(),
            (&mut e as *mut u32).cast(),
            (&mut topk as *mut u32).cast(),
            (&mut rot_out as *mut u32).cast(),
            (&mut a_per_route as *mut u32).cast(),
        ];
        self.launch(SYM_MOE_GEMV_F32, cfg, stream, &mut params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_symbol_tiers_m16_m32_m64() {
        let m16 = Some((SYM_MMA_M16_FUSED, SYM_MMA_M16_FUSED_GROUP, 16));
        let m32 = Some((SYM_MMA_M32_FUSED, SYM_MMA_M32_FUSED_GROUP, 32));
        assert_eq!(fitq2_fused_symbols(0), None);
        assert_eq!(fitq2_fused_symbols(1), m16);
        assert_eq!(fitq2_fused_symbols(16), m16);
        assert_eq!(fitq2_fused_symbols(17), m32);
        assert_eq!(fitq2_fused_symbols(32), m32);
        assert_eq!(fitq2_fused_symbols(33), m32, "33..64 = m32 2회");
        assert_eq!(fitq2_fused_symbols(64), m32);
        assert_eq!(fitq2_fused_symbols(65), None, "M>64는 기존 unpack_s8+cuBLAS");
        // 행 분할: 64 → [32, 32], 48 → [32, 16], 20 → [20].
        let split = |m: u32| -> Vec<u32> { (0..m).step_by(32).map(|r0| (m - r0).min(32)).collect() };
        assert_eq!((split(64), split(48), split(20)), (vec![32, 32], vec![32, 16], vec![20]));
        // 커널 소스: m32만 생성, spill 나는 m64(MT=4)는 없음.
        let cu = [
            include_str!("../../../kernels/sm86/fitq2_common.cuh"),
            include_str!("../../../kernels/sm86/fitq2_mma16_sm86.cu"),
            include_str!("../../../kernels/sm86/fitq2_mma32_sm86.cu"),
            include_str!("../../../kernels/sm86/fitq2_q4d_sm86.cu"),
            include_str!("../../../kernels/sm86/fitq2_moe_sm86.cu"),
            include_str!("../../../kernels/sm86/fitq2_misc_sm86.cu"),
        ]
        .join("\n");
        assert!(cu.contains("FQ2_MX_FUSED_KERNELS(m32, 2)") && !cu.contains("FQ2_MX_FUSED_KERNELS(m64"));
        assert!(cu.contains("fitq2_mma_##NAME##_fused_kernel") && cu.contains("fitq2_mma_##NAME##_fused_group_kernel"));
    }

    #[test]
    fn mx_fused_split_plan_is_m_independent() {
        // M=17..64도 M=1 계획과 같은 S → 행별 부분합·합산 순서가 m16과 동일.
        for (n, k) in [(4096u32, 6656u32), (6656, 19968), (19968, 6656), (256, 6656)] {
            let s1 = fitq2_m16_fused_plan(n, k, 1, 9, 128, 136, true);
            assert_eq!(fitq2_m16_fused_plan(n, k, 16, 9, 128, 136, true), s1);
        }
    }

    #[test]
    fn rht_quant_launch_matches_cu_contract() {
        // rot_in <= 128: grid(K/128, M), block(32), smem=0
        let c1 = fitq2_rht_quant_launch(4, 6656, 1).unwrap();
        assert_eq!(c1.grid, [52, 4, 1]);
        assert_eq!(c1.block, [32, 1, 1]);
        assert_eq!(c1.shared_mem_bytes, 0);

        let c128 = fitq2_rht_quant_launch(1, 512, 128).unwrap();
        assert_eq!(c128.grid, [4, 1, 1]);
        assert_eq!(c128.block, [32, 1, 1]);
        assert_eq!(c128.shared_mem_bytes, 0);

        // rot_in > 128: grid(K/rot_in, M), block(256), smem=4*rot_in
        let c256 = fitq2_rht_quant_launch(2, 1024, 256).unwrap();
        assert_eq!(c256.grid, [4, 2, 1]);
        assert_eq!(c256.block, [256, 1, 1]);
        assert_eq!(c256.shared_mem_bytes, 1024);

        let c512 = fitq2_rht_quant_launch(16, 6656, 512).unwrap();
        assert_eq!(c512.grid, [13, 16, 1]);
        assert_eq!(c512.block, [256, 1, 1]);
        assert_eq!(c512.shared_mem_bytes, 2048);

        let c4096 = fitq2_rht_quant_launch(3, 4096, 4096).unwrap();
        assert_eq!(c4096.grid, [1, 3, 1]);
        assert_eq!(c4096.block, [256, 1, 1]);
        assert_eq!(c4096.shared_mem_bytes, 16384);

        // 오류 계약 거부
        assert!(fitq2_rht_quant_launch(0, 128, 128).is_err());
        assert!(fitq2_rht_quant_launch(1, 100, 1).is_err());
        assert!(fitq2_rht_quant_launch(1, 1024, 1024).is_err());
        assert!(fitq2_rht_quant_launch(1, 384, 256).is_err());
    }

    #[test]
    fn gemv_and_mma_launch_match_cu_contract() {
        let g1 = fitq2_gemv_launch(202_048, 6656, 1, 1).unwrap();
        assert_eq!(g1.grid, [12_628, 1, 1]);
        assert_eq!(g1.block, [512, 1, 1]);
        assert_eq!(g1.shared_mem_bytes, 0);

        let g128 = fitq2_gemv_launch(4096, 6656, 2, 128).unwrap();
        assert_eq!(g128.grid, [32, 2, 1]);
        assert_eq!(g128.block, [1024, 1, 1]);
        assert_eq!(g128.shared_mem_bytes, 0);

        let m1 = fitq2_mma_launch(4096, 6656, 9, 1).unwrap();
        assert_eq!(m1.grid, [256, 2, 1]);
        assert_eq!(m1.block, [256, 1, 1]);
        assert_eq!(m1.shared_mem_bytes, 0);

        let m128 = fitq2_mma_launch(19_968, 6656, 16, 128).unwrap();
        assert_eq!(m128.grid, [156, 2, 1]);
        assert_eq!(m128.block, [256, 1, 1]);
        assert_eq!(m128.shared_mem_bytes, 0);

        assert!(fitq2_gemv_launch(24, 128, 1, 1).is_err());
        // Muse FITQ2-K6 디코드 투영 split-K 계획(목표 CTA 164).
        assert_eq!(fitq2_gemv_splitk_plan(256, 6656, 1, 164), Some(26)); // k/v
        assert_eq!(fitq2_gemv_splitk_plan(4096, 6656, 1, 164), Some(6)); // q/attn-gate
        assert_eq!(fitq2_gemv_splitk_plan(6656, 19968, 1, 164), Some(4)); // down
        assert_eq!(fitq2_gemv_splitk_plan(19968, 6656, 1, 164), Some(2)); // gate/up
        assert_eq!(fitq2_gemv_splitk_plan(4096, 6656, 3, 164), None); // M>2
        assert_eq!(fitq2_gemv_splitk_plan(202_112, 6656, 1, 164), None); // 충분한 CTA
        // 검증창 split-K MMA는 M=1과 같은 S(AR==Spec 비트 동일).
        assert_eq!(fitq2_m16_splitk_plan(256, 6656, 16, 656), fitq2_gemv_splitk_plan(256, 6656, 1, 656));
        assert_eq!(fitq2_m16_splitk_plan(6656, 19968, 2, 656), fitq2_gemv_splitk_plan(6656, 19968, 1, 656));
        assert_eq!(fitq2_m16_splitk_plan(4096, 6656, 1, 656), None);
        assert_eq!(fitq2_m16_splitk_plan(4096, 6656, 17, 656), None);
        assert!(fitq2_gemv_launch(64, 128, 1, 128).is_err());
        assert!(fitq2_mma_launch(128, 128, 0, 128).is_err());
        assert!(fitq2_mma_launch(128, 128, 4, 64).is_err());
    }

    #[test]
    fn unpack_epilogue_and_moe_launch_match_cu_contract() {
        let u = fitq2_unpack_s8_launch(256, 128).unwrap();
        assert_eq!(u.grid, [4, 4, 1]);
        assert_eq!(u.block, [128, 1, 1]);

        let u_ceil = fitq2_unpack_s8_launch(80, 48).unwrap();
        assert_eq!(u_ceil.grid, [2, 2, 1]);
        assert!(fitq2_unpack_s8_launch(20, 32).is_err());

        let ep = fitq2_b128_epilogue_launch(202_048, 6656, 4, 1).unwrap();
        assert_eq!(ep.grid, [1579, 4, 1]);
        assert_eq!(ep.block, [128, 1, 1]);

        let moe1 = fitq2_moe_gemv_launch(512, 2048, 2, 8, 1).unwrap();
        assert_eq!(moe1.grid, [32, 8, 2]);
        assert_eq!(moe1.block, [512, 1, 1]);

        let moe128 = fitq2_moe_gemv_launch(2048, 512, 1, 8, 128).unwrap();
        assert_eq!(moe128.grid, [16, 8, 1]);
        assert_eq!(moe128.block, [1024, 1, 1]);

        assert!(fitq2_moe_gemv_launch(512, 2048, 1, 0, 1).is_err());
    }

    #[test]
    fn linear_path_selector_and_scratch_layout() {
        assert_eq!(fitq2_select_linear_path(1), Fitq2LinearPath::Gemv);
        assert_eq!(fitq2_select_linear_path(2), Fitq2LinearPath::Gemv);
        assert_eq!(fitq2_select_linear_path(3), Fitq2LinearPath::Mma);
        assert_eq!(fitq2_select_linear_path(16), Fitq2LinearPath::Mma);
        assert_eq!(fitq2_select_linear_path(64), Fitq2LinearPath::Mma);

        let (a_off, scale_off, sum_off, total) = fitq2_a8_scratch_layout(16, 6656).unwrap();
        assert_eq!(a_off, 0);
        assert_eq!(scale_off % FITQ2_GPU_ALIGN, 0);
        assert_eq!(sum_off % FITQ2_GPU_ALIGN, 0);
        assert_eq!(total as u64 % FITQ2_GPU_ALIGN, 0);
        assert!(scale_off >= 16 * 6656);
        assert!(sum_off >= scale_off + 16 * 52 * 4);
        assert!(total as u64 >= sum_off + 16 * 52 * 4);
        assert_eq!(FITQ2_KERNEL_SYMBOLS.len(), 7);
    }
}
