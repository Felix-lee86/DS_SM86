//! Hy4.1-flash 단일 시퀀스 실행기. 모든 연산을 한 스트림에서 M=1..16 공용 순서로 실행한다.
//! 위치는 층별로 연속이어야 한다. 새 시퀀스는 각 층의 pos=0부터 시작한다.
//! Phase 1에서는 Engram과 라우팅된 전문가 합산을 호출자에게 남긴다.

use crate::cubin_registry::{embedded_cubin, KernelId, KernelId::*};
use crate::driver::{CudaDriver, CudaGraphExec, CudaModule, CudaStream, DeviceBuf, StreamCaptureMode};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::driver::PinnedBuf;
use crate::fitq2_exec::{fitq2_a8_scratch_layout, Fitq2Kernels, Fitq2PrefillKernels};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::hy41_cpu_avx2::{HY41_A8_BLOCKS, HY41_INTER};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::hy41_fast_cache::{fast_config, FastSlab, RamPolicy, Tier2Store};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::hy41_expert_cache::{
    slot_bytes as hy41_expert_slot_bytes, Expert, Hy41ExpertCache,
    Projection, RoutedBatch,
};
use crate::hy41_weights::*;
use crate::ops_ref::f32_to_bf16_rne;
use ds_core::fitq2_pack::{
    decode_fq_matrix, dequant_fq_matrix, Fitq2Pack, Fitq2Storage, FqCode, FQ2_CODE_PLAIN8,
};
use std::cell::RefCell;
use std::ffi::c_void;
use std::time::Instant;

const D: usize = HY41_HIDDEN_SIZE as usize;
const ROWS: usize = 16;
/// `hy41_pf_tc_win_kernel` 동적 smem = sizeof(PfWinSmem): kv 2×32×584 BF16 + score 2×16×34 f32
/// + prob 16×40 BF16 + alpha/inv 32 f32.
const PF_WIN_SMEM: u32 = 2 * 32 * 584 * 2 + 2 * 16 * 34 * 4 + 16 * 40 * 2 + 32 * 4;
const VOCAB: usize = 120832;
const MAX_K: usize = 64 * 256;
/// 시험·벤치용 VRAM 예산 기본값(GiB). 서버 런타임은 [`crate::hy41_hw_profile`]이 VRAM 총량으로 정하고,
/// 실제 예산은 어느 쪽이든 `free_before - reserve`로 클램프된다(지연 할당 여유는 VRAM × 3/128).
pub const HY41_DEFAULT_VRAM_BUDGET_GIB: f64 = 24.0;
pub use crate::hy41_hw_profile::{HY41_HEATMAP_FILE, HY41_MAX_CTX, HY41_MIN_CTX};
type Result<T> = std::result::Result<T, String>;

/// Hot 선적재 히트맵 경로: `HY41_HOT_PRELOAD`가 지정되면 그 값(빈 값 = 끔), 미지정이면
/// `config.json`으로 Hy4.1-flash(`dfly_logit_correction_rank == 128`)를 식별했을 때만
/// `<model_dir>/hy41_heatmap.json`을 쓴다([`crate::hy41_hw_profile::resolve_heatmap`]).
pub fn hy41_hot_preload_path(model_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    crate::hy41_hw_profile::resolve_heatmap(model_dir)
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn bytes(x: &[f32]) -> &[u8] {
    // SAFETY: f32에는 패딩이 없고 반환 슬라이스는 원본과 수명이 같다.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}
fn fp32(x: &[u8]) -> Vec<f32> {
    x.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// 단계별 누적 추론 프로파일. `delta()`로 호출 구간 차이를 구한다.
#[derive(Clone, Debug, Default)]
pub struct Hy41Profile {
    pub embed_ms: f64,
    pub mla_attn_ms: f64,
    pub shared_mlp_ms: f64,
    pub router_down_up_ms: f64,
    pub routed_hybrid_moe_ms: f64,
    pub ihc_norm_ms: f64,
    pub lm_head_ms: f64,
    pub forward_wall_ms: f64,
    pub gpu_hits: u64,
    pub cpu_misses: u64,
    pub fallback_experts: u64,
    pub promotions: u64,
}
impl Hy41Profile {
    pub fn delta(&self, prev: &Self) -> Self {
        Self {
            embed_ms: self.embed_ms - prev.embed_ms,
            mla_attn_ms: self.mla_attn_ms - prev.mla_attn_ms,
            shared_mlp_ms: self.shared_mlp_ms - prev.shared_mlp_ms,
            router_down_up_ms: self.router_down_up_ms - prev.router_down_up_ms,
            routed_hybrid_moe_ms: self.routed_hybrid_moe_ms - prev.routed_hybrid_moe_ms,
            ihc_norm_ms: self.ihc_norm_ms - prev.ihc_norm_ms,
            lm_head_ms: self.lm_head_ms - prev.lm_head_ms,
            forward_wall_ms: self.forward_wall_ms - prev.forward_wall_ms,
            gpu_hits: self.gpu_hits - prev.gpu_hits,
            cpu_misses: self.cpu_misses - prev.cpu_misses,
            fallback_experts: self.fallback_experts - prev.fallback_experts,
            promotions: self.promotions - prev.promotions,
        }
    }
    pub fn hit_rate(&self) -> f64 {
        let total = self.gpu_hits + self.cpu_misses;
        if total == 0 {
            0.0
        } else {
            self.gpu_hits as f64 * 100.0 / total as f64
        }
    }
}

fn check_rows(m: usize) -> Result<()> {
    if !(1..=ROWS).contains(&m) {
        return Err(format!("Hy41 행 수 범위 오류: {m}"));
    }
    Ok(())
}
fn check_shape(name: &str, actual: &[u64], expected: &[usize]) -> Result<()> {
    if !actual
        .iter()
        .copied()
        .eq(expected.iter().map(|&x| x as u64))
    {
        return Err(format!("{name}: {actual:?} != {expected:?}"));
    }
    Ok(())
}
fn f32_param(p: &Hy41ExactParam, n: usize) -> Result<u64> {
    if p.dtype != Hy41ExactDtype::F32 || p.numel() != n as u64 {
        return Err(format!("{}: FP32 원소 {n}개 필요", p.name));
    }
    Ok(p.ptr)
}

// Vᵀ W_rot U. 두 128축을 모두 역회전한 뒤에만 FP32로 반올림한다.
// 공식 fwht_fp64_cpu와 동일하게 각 축의 나비 연산 직후 1/√128을 곱한다.
fn butterfly(x: &mut [f64], stride: usize) {
    for i in 0..7 {
        let half = stride << i;
        for pair in x.chunks_exact_mut(half * 2) {
            let (lo, hi) = pair.split_at_mut(half);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
    }
}
fn unrotate(w: &mut [f32], k: usize, input: &[u8], output: &[u8]) -> Result<()> {
    if k == 0
        || k % 128 != 0
        || w.len() % (128 * k) != 0
        || input.len() * 8 < k
        || (!output.is_empty() && output.len() * 8 < w.len() / k)
    {
        return Err("Hy41 역회전 차원 또는 부호 길이 오류".into());
    }
    let bit = |s: &[u8], i: usize| (s[i / 8] >> (i % 8)) & 1;
    let mut tmp = vec![0.; 128 * k];
    for (b, rows) in w.chunks_exact_mut(128 * k).enumerate() {
        for (t, &r) in tmp.iter_mut().zip(rows.iter()) {
            *t = r as f64
        }
        butterfly(&mut tmp, 1);
        let scale = 1. / 128f64.sqrt();
        for t in &mut tmp {
            *t *= scale;
        }
        if output.is_empty() {
            for (i, (r, &v)) in rows.iter_mut().zip(&tmp).enumerate() {
                *r = if bit(input, i % k) == 0 { v as f32 } else { -v as f32 };
            }
            continue;
        }
        butterfly(&mut tmp, k);
        for (i, (r, &v)) in rows.iter_mut().zip(&tmp).enumerate() {
            let neg = bit(input, i % k) ^ bit(output, b * 128 + i / k);
            *r = (v * scale) as f32 * if neg == 0 { 1. } else { -1. };
        }
    }
    Ok(())
}
// DFly의 5개 층은 타깃 KV를 그대로 읽는다. 같은 입력 회전을 유지할 수 있는
// 쌍만 허용한다. 모델에 다른 형식이 섞여도 해당 타깃 층만 기존 경로로 돌아간다.
pub(crate) fn kvb_fq(pack: &Fitq2Pack, name: &str) -> bool {
    if std::env::var("HY41_KVB_FQ").is_ok_and(|v| v.trim() == "0") {
        return false;
    }
    let Some(meta) = pack.tensor(name) else { return false };
    let Fitq2Storage::Packed {
        code: FqCode::Fq5, rot_in: 128, rot_out: 1, sign_in: Some(sign), ..
    } = &meta.storage else { return false };
    if meta.parts.contains_key("out_signs") { return false; }
    let Some(d) = DFLY_TARGET_KV_LAYERS.iter().position(|&i| i as i64 == meta.layer)
    else { return true };
    let draft = format!("model.dfly_layers.{d}.self_attn.kv_b_proj.weight");
    pack.tensor(&draft).is_some_and(|m| !m.parts.contains_key("out_signs") && matches!(
        &m.storage, Fitq2Storage::Packed { rot_in: 128, rot_out: 1, sign_in: Some(s), .. } if s == sign
    ))
}

// [행쌍, 32레인×uint4 + 32레인×u32] 뒤에 s_row, unit, sign_in 512비트.
fn kvb_fq_bytes(rows: usize) -> usize {
    rows * (320 + 4) + 4 + 64
}

enum HostKvb {
    Dense(Vec<f32>),
    Fq5(Vec<u8>),
}

fn prepare_kvb(pack: &Fitq2Pack, w: &Hy41Linear, heads: usize, bf16: bool) -> Result<HostKvb> {
    let name = w.tensor_name();
    if !bf16 || !kvb_fq(pack, name) {
        return unpack_kv(pack, w, heads, false).map(HostKvb::Dense);
    }
    let meta = pack.tensor(name).unwrap();
    let Fitq2Storage::Packed { unit, sign_in: Some(sign), .. } = &meta.storage else { unreachable!() };
    let rows = heads * 448;
    check_shape(name, &meta.shape, &[rows, 512])?;
    let src = pack.part_bytes(name, "streams").map_err(err)?;
    let sc = pack.part_bytes(name, "s_row").map_err(err)?;
    let bits = pack.part_bytes(sign, "bits").map_err(err)?;
    if src.len() != rows*320 || sc.len() != rows*4 || bits.len() != 64 {
        return Err(format!("{name}: fq5 스트림·행 스케일·부호 길이 오류"));
    }
    // input_major [32, rows/16, 40]. 워드 위치만 바꾸며 링 경계와 모든 비트를 보존한다.
    let mut dst = Vec::with_capacity(kvb_fq_bytes(rows));
    dst.resize(src.len(), 0);
    for (i, block) in dst.chunks_exact_mut(8 * 640).enumerate() {
        for lane in 0..32 {
            let off = (lane * (rows/16) + i) * 160;
            let tile = &src[off..off+160];
            for (j, pair) in block.chunks_exact_mut(640).enumerate() {
                let u = 64 + j*12;
                let v = lane*16;
                pair[v..v+8].copy_from_slice(&tile[j*8..j*8+8]);
                pair[v+8..v+16].copy_from_slice(&tile[u..u+8]);
                pair[512+lane*4..516+lane*4].copy_from_slice(&tile[u+8..u+12]);
            }
        }
    }
    dst.extend_from_slice(sc);
    dst.extend_from_slice(&unit.to_le_bytes());
    dst.extend_from_slice(bits);
    Ok(HostKvb::Fq5(dst))
}

pub(crate) fn unpack_kv(pack: &Fitq2Pack, w: &Hy41Linear, heads: usize, rotated: bool) -> Result<Vec<f32>> {
    let name = w.tensor_name();
    let (n, k) = (heads * 448, 512);
    let meta = pack.tensor(name).ok_or_else(|| format!("{name} 누락"))?;
    check_shape(name, &meta.shape, &[n, k])?;
    let part = |key: &str| pack.part_bytes(name, key).map_err(err);
    let (sign, mut values) = match &meta.storage {
        Fitq2Storage::Exact { dtype } if dtype == "F32" => return Ok(fp32(part("data")?)),
        Fitq2Storage::Exact { dtype } if dtype == "BF16" => {
            return Ok(part("data")?
                .chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect())
        }
        Fitq2Storage::Plain8 {
            rot_in: 128,
            rot_out: 1 | 128,
            sign_in: Some(s),
        } => {
            let scales = fp32(part("s_row")?);
            let v = part("u8")?
                .iter()
                .enumerate()
                .map(|(i, &q)| (q as f32 - 128.) * scales[i / k])
                .collect();
            (s, v)
        }
        Fitq2Storage::Packed {
            code,
            unit,
            rot_in: 128,
            rot_out: 1 | 128,
            sign_in: Some(s),
            ..
        } => {
            let words: Vec<_> = part("streams")?
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let q = decode_fq_matrix(*code, &words, n, k).map_err(err)?;
            (
                s,
                dequant_fq_matrix(*code, &q, n, k, *unit, &fp32(part("s_row")?)).map_err(err)?,
            )
        }
        _ => return Err(format!("{name}: 지원하지 않는 KV 형식")),
    };
    if rotated { return Ok(values); }
    unrotate(
        &mut values,
        k,
        pack.part_bytes(sign, "bits").map_err(err)?,
        if meta.parts.contains_key("out_signs") { part("out_signs")? } else { &[] },
    )?;
    Ok(values)
}

// 기존 BF16/INT8 래퍼가 받지 않는 FP32 인덱서 투영은 cuBLAS SGEMV를 사용한다.
type Handle = *mut c_void;
type Sgemv = unsafe extern "C" fn(
    Handle,
    i32,
    i32,
    i32,
    *const f32,
    *const f32,
    i32,
    *const f32,
    i32,
    *const f32,
    *mut f32,
    i32,
) -> i32;
type Sgemm = unsafe extern "C" fn(
    Handle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    *const f32,
    i32,
    *const f32,
    i32,
    *const f32,
    *mut f32,
    i32,
) -> i32;
/// FP32 GEMV/GEMM: Kernels의 단일 cuBLAS 핸들([`crate::cublas_bf16::CublasBf16`])을 공유한다(핸들·작업공간 1개).
/// 핸들·라이브러리 수명은 소유자인 `Kernels::blas`가 보장하며 이 구조체는 파괴하지 않는다.
struct Fp32Gemv {
    handle: Handle,
    stream: Handle,
    set_stream: unsafe extern "C" fn(Handle, Handle) -> i32,
    gemv: Sgemv,
    gemm: Sgemm,
}
impl Fp32Gemv {
    fn shared(blas: &crate::cublas_bf16::CublasBf16, st: &CudaStream<'_>) -> Result<Self> {
        // SAFETY: cuBLAS v2 ABI 심볼 타입과 일치하며, 포인터는 `blas`(Kernels 소유)보다 오래 쓰지 않는다.
        unsafe {
            Ok(Self {
                handle: blas.raw_handle(),
                stream: st.handle(),
                set_stream: blas.shared_symbol("cublasSetStream_v2").map_err(err)?,
                gemv: blas.shared_symbol("cublasSgemv_v2").map_err(err)?,
                gemm: blas.shared_symbol("cublasSgemm_v2").map_err(err)?,
            })
        }
    }
    fn apply(&self, w: u64, x: u64, y: u64, m: usize, n: usize, k: usize) -> Result<()> {
        // 공유 핸들은 BF16 GEMM 호출이 스트림을 바꿀 수 있어 호출마다 실행기 스트림으로 맞춘다(호스트 전용 호출).
        // SAFETY: 살아 있는 공유 핸들과 실행기 스트림.
        let ss = unsafe { (self.set_stream)(self.handle, self.stream) };
        if ss != 0 {
            return Err(format!("cuBLAS 스트림 오류 {ss}"));
        }
        if m == 1 {
            // SAFETY: [N,K] 행렬을 열 우선 [K,N]의 전치로 읽는다. 각 행의 길이는 호출부에서 검증한다.
            let s = unsafe {
                (self.gemv)(
                    self.handle,
                    1,
                    k as i32,
                    n as i32,
                    &1.,
                    w as _,
                    k as i32,
                    x as _,
                    1,
                    &0.,
                    y as _,
                    1,
                )
            };
            return if s == 0 {
                Ok(())
            } else {
                Err(format!("cuBLAS SGEMV 오류 {s}"))
            };
        }
        // SAFETY: W[N,K]·X[M,K] 행 우선을 열 우선 W^T(N,K)·X(K,M)로 읽어 Y^T(N,M)을 Y[M,N]에 쓴다.
        let s = unsafe {
            (self.gemm)(
                self.handle,
                1,
                0,
                n as i32,
                m as i32,
                k as i32,
                &1.,
                w as _,
                k as i32,
                x as _,
                k as i32,
                &0.,
                y as _,
                n as i32,
            )
        };
        if s == 0 {
            Ok(())
        } else {
            Err(format!("cuBLAS SGEMM 오류 {s}"))
        }
    }
}

fn module<'d>(driver: &'d CudaDriver, stem: &str) -> Result<CudaModule<'d>> {
    let image = embedded_cubin(stem).ok_or_else(|| format!("{stem} 내장 cubin 누락"))?;
    driver.module_load_data(image).map_err(err)
}
// cuLaunchKernel은 호출 중 인자 값을 복사한다. 참조한 임시 값은 호출문 끝까지 생존한다.
macro_rules! args{
    ($($x:expr),* $(,)?)=>{&mut [$( &$x as *const _ as *mut c_void ),*]}
}
struct Kernels<'d> {
    mla: CudaModule<'d>,
    idx: CudaModule<'d>,
    /// `hy41_moe_sm86`: plain8 디코드 GEMV 부분합 커널.
    moe: CudaModule<'d>,
    bf: CudaModule<'d>,
    /// `dflash2`: `dflash_f32_to_bf16_kernel`(프리필 exact BF16 cuBLAS 입력 캐스트).
    cast: CudaModule<'d>,
    /// 단일 cuBLAS 핸들(필수): 프리필(`M > 16`) exact BF16×BF16→FP32 TC GEMM과 FP32 GEMV/GEMM이 공유한다.
    blas: crate::cublas_bf16::CublasBf16,
    /// 프리필 BF16 TC GEMM 사용(`HY41_PF_CUBLAS`, 기본 켬, `0`이면 행 독립 GEMV).
    cb_on: bool,
    fp: Fp32Gemv,
    fit: Fitq2Kernels<'d>,
    /// `fitq2_prefill_sm86` Tensor Core 대배치 GEMM(`M > 16` 프리필 전용).
    pf: Fitq2PrefillKernels<'d>,
    st: CudaStream<'d>,
    a: DeviceBuf<'d>,
    scale: u64,
    sum: u64,
    /// split-K 부분합 작업 공간과 융합 m16 `S>=2` 원자 카운터(기동 시 1회 0 초기화, atom.inc 자동 래핑).
    splitk_ws: DeviceBuf<'d>,
    splitk_counters: DeviceBuf<'d>,
    /// 융합 m16 상주 슬롯(SM 수 × 3, `__launch_bounds__(256, 3)`). 0이면 웨이브 규칙 끔.
    m16_slots: u32,
    /// split-K 목표 CTA(`HY41_SPLITK_CTAS` 우선, 없으면 ⌊SM×5/3⌋, `0`이면 split-K 끔).
    splitk_ctas: u32,
}
/// 융합 m16 분할 S가 상주 슬롯을 넘겨 꼬리 웨이브를 만들면 타일 수를 목표로 넘겨 S=1로 낮춘다.
/// 예: N=16384(128타일)은 S=2 → 256 CTA > 246 슬롯 → 10 CTA가 2번째 웨이브에서 혼자 돈다.
/// S는 (N, K, 목표)만으로 정해져 M=1과 M=2..16이 같은 S를 쓴다(AR==Spec 유지). `HY41_M16_WAVE=0`이면 끔.
fn m16_wave_ctas(n: u32, ctas: u32, slots: u32) -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| !std::env::var("HY41_M16_WAVE").is_ok_and(|v| v.trim() == "0"));
    let tiles = n / 128;
    if !on || tiles == 0 || slots == 0 || ctas == 0 {
        return ctas;
    }
    let s = ctas.div_ceil(tiles);
    if s >= 2 && tiles * s > slots { tiles } else { ctas }
}
/// 대배치 프리필 MLA(DSA 희소·밀집) TC 커널 심볼: 기본은 int8 KV gather 선행 로드 판(비트 동일),
/// `HY41_PF_TC_PRE=0`이면 기존 판.
fn pf_tc_sym() -> &'static str {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *V.get_or_init(|| !std::env::var("HY41_PF_TC_PRE").is_ok_and(|v| v.trim() == "0")) {
        "hy41_pf_tc_pre_kernel"
    } else {
        "hy41_pf_tc_kernel"
    }
}
/// 대배치 프리필 Dense를 SM당 2블록 판으로 실행(`HY41_PF_DENSE_B2=0`이면 기본 1블록 판).
fn pf_dense_b2() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HY41_PF_DENSE_B2").is_ok_and(|v| v.trim() == "0"))
}
/// split-K 부분합 작업 공간(`S·M·N·4` ≤ 16 MiB).
const SPLITK_WS_BYTES: usize = 16 << 20;
/// 융합 m16 `S>=2` 카운터 타일 수(`N/128` 상한, 1 KiB).
const SPLITK_COUNTER_TILES: usize = 256;
fn hy41_cuda_graph_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        !std::env::var("HY41_CUDA_GRAPH").is_ok_and(|v| v.trim() == "0")
    })
}
/// CUDA Graph 캐시 M 상한(디코드 M=1 + 검증창 K≤7). 초과 M(프리필 청크)은 즉시 실행한다.
const GRAPH_MAX_M: usize = 8;
/// `(층, M, defer)` 그래프 캐시 색인. SWA 검증창(defer)은 스테이지·링 커밋이 달라 별도 키다.
const fn graph_idx(layer: usize, m: usize, defer: bool) -> usize {
    (layer * GRAPH_MAX_M + m - 1) * 2 + defer as usize
}
/// plain8 GEMV K 분할 수: 워프(4행) 수 ≥ 2048이 되도록 하되 청크당 128-K 블록 2개 이상.
fn plain8_splits(n: usize, k: usize) -> usize {
    8192usize.div_ceil(n).clamp(1, (k / 256).max(1))
}
impl<'d> Kernels<'d> {
    fn new(d: &'d CudaDriver) -> Result<Self> {
        let st = d.stream_create(1).map_err(err)?;
        let (_, sc, su, len) = fitq2_a8_scratch_layout(ROWS, MAX_K)?;
        let a = d.mem_alloc(len).map_err(err)?;
        let splitk_ws = d.mem_alloc(SPLITK_WS_BYTES).map_err(err)?;
        let splitk_counters = upload(d, &st, &[0u8; SPLITK_COUNTER_TILES * 4])?;
        let sm = d.device(0).and_then(|dev| d.device_sm_count(dev)).unwrap_or(0);
        let blas = crate::cublas_bf16::CublasBf16::load().map_err(|e| format!("Hy41 cuBLAS 누락: {e}"))?;
        let fp = Fp32Gemv::shared(&blas, &st)?;
        Ok(Self {
            mla: module(d, Hy41IhcPre.artifact_stem())?,
            idx: module(d, Hy41IdxPoolKey.artifact_stem())?,
            moe: module(d, Hy41MoeFinish.artifact_stem())?,
            bf: module(d, crate::qwen4_fitq_gpu::QWEN4_CUBIN_STEM)?,
            cast: module(d, "dflash2")?,
            blas,
            cb_on: hy41_pf_cublas(),
            fp,
            fit: Fitq2Kernels::load(d)?,
            pf: Fitq2PrefillKernels::load(d)?,
            st,
            scale: a.as_raw() + sc,
            sum: a.as_raw() + su,
            a,
            splitk_ws,
            splitk_counters,
            m16_slots: sm * 3,
            splitk_ctas: if sm > 0 { crate::hy41_hw_profile::resolve_splitk(sm) } else { 136 },
        })
    }
    /// 프리필 BF16 TC GEMM용 공유 cuBLAS(비활성이면 None).
    fn cb(&self) -> Option<&crate::cublas_bf16::CublasBf16> {
        self.cb_on.then_some(&self.blas)
    }
    fn launch(
        &self,
        id: KernelId,
        gx: usize,
        gy: usize,
        block: u32,
        p: &mut [*mut c_void],
    ) -> Result<()> {
        let module = if matches!(id, Hy41IdxPoolKey | Hy41IdxScoreSelect) {
            &self.idx
        } else {
            &self.mla
        };
        self.raw(module, id.symbol(), gx, gy, block, p)
    }
    fn rotate_kv(&self, x: u64, sign: u64, m: usize) -> Result<()> {
        if sign == 0 { return Ok(()); }
        self.raw(&self.mla, "hy41_kvb_rotate_kernel", m, 1, 128, args![x, sign])
    }
    fn raw(
        &self,
        module: &CudaModule<'_>,
        name: &str,
        gx: usize,
        gy: usize,
        block: u32,
        p: &mut [*mut c_void],
    ) -> Result<()> {
        let f = module.function(name).map_err(err)?;
        // SAFETY: 아래 각 호출은 해당 .cu의 포인터(u64)와 스칼라(i32/f32) 순서를 따른다.
        unsafe {
            f.launch_raw(
                [gx as u32, gy as u32, 1],
                [block, 1, 1],
                0,
                &self.st,
                p.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
        .map_err(|e| format!("{name}: {e}"))
    }
    /// DSA 인덱서 다중 CTA: 점수 `a[rows,n]` → 2048풀 청크별 Top-512 → 4:1 트리 병합 → `sel[rows,512]`.
    /// `a`는 2단 이후 키 출력에 재사용하고 `b`는 `rows ×` [`idx_tree_bytes`]`(n)` 이상이어야 한다.
    /// 단마다 출력이 입력의 1/4 이하라 두 영역을 번갈아 써도 넘치지 않는다.
    #[allow(clippy::too_many_arguments)]
    fn idx_multi(&self, q: u64, keys: u64, w: u64, pos: u64, a: u64, b: u64, sel: u64, rows: usize, n: usize) -> Result<()> {
        if n > IDX_CHUNK && (a % 8 != 0 || b % 8 != 0) {
            return Err(format!("Hy41 인덱서 트리 버퍼 8바이트 비정렬: a=0x{a:x}, b=0x{b:x}, n={n}"));
        }
        let s = "hy41_idx_pf_select_kernel";
        self.raw(&self.idx, "hy41_idx_pf_score_kernel", n.div_ceil(16), rows, 128, args![q, keys, w, pos, a, n as i32])?;
        let (mut scores, mut src, mut dst, mut len) = (a, 0u64, b, n);
        loop {
            let chunks = len.div_ceil(IDX_CHUNK);
            let out = if chunks > 1 { dst } else { 0 };
            self.raw(&self.idx, s, chunks, rows, 512, args![scores, src, pos, sel, out, len as i32])?;
            if chunks == 1 {
                return Ok(());
            }
            (scores, src, dst, len) = (0, dst, if dst == b { a } else { b }, chunks * 512);
        }
    }
    // q와 out을 교대로 사용한다. out의 BF16 q는 B_k 직후 수명이 끝나고,
    // q의 FP32 RoPE는 해당 CTA가 모두 읽은 뒤 같은 행의 BF16 latent로 바뀐다.
    #[allow(clippy::too_many_arguments)]
    fn pf_attention_tc(
        &self, cb: &crate::cublas_bf16::CublasBf16, q: u64, gate: u64, b: u64,
        sink: u64, kv: u64, sc: u64, staged: u64, pos: u64, sel: u64, out: u64,
        m: usize, h: usize, ring: i32, mode: i32, win: Option<(u64, usize, usize)>,
    ) -> Result<()> {
        let n = m * h * 256;
        self.raw(&self.cast, "dflash_f32_to_bf16_kernel", n.div_ceil(256), 1, 256, args![q, out, n as i32])?;
        // SWA 밀집(win=(버퍼, wbase, start)): 창 [wbase, start+m)을 BF16 연속 버퍼로 한 번 변환해
        // cp.async 2단 커널에 넘긴다(값은 기존 타일 로드의 RN 변환과 비트 동일).
        if let Some((wb, wbase, start)) = win {
            self.raw(
                &self.mla, "hy41_pf_win_bf16_kernel", start + m - wbase, 1, 72,
                args![staged, kv, wb, wbase as i32, start as i32, ring],
            )?;
        }
        let aq = self.splitk_ws.as_raw();
        let heads = self.splitk_ws.len() / (m * 512 * 4 * ROWS) * ROWS;
        let stream = self.st.handle() as _;
        // 열 우선 cuBLAS에서 B_k[512,192] × Q[192,M], B_vᵀ[256,512] × latent[512,M].
        // 헤드당 B 간격은 448×512. 타일 전체가 각 헤드의 같은 가중치를 사용한다.
        for first in (0..h).step_by(heads) {
            let nh = heads.min(h - first);
            let qb = out + (first * 256 * 2) as u64;
            let bk = b + (first * 448 * 512 * 2) as u64;
            // SAFETY: M<=512, heads>=16이며 FP32 출력은 split-K 버퍼 이내다.
            unsafe {
                cb.gemm_strided_batched(
                    0, 0, 512, m, 192, 1., bk as _, 512, 448 * 512,
                    qb as _, h * 256, 256, 0., aq as _, nh * 512, 512, nh, stream,
                )
            }.map_err(err)?;
            let q0 = q + (first * 256 * 4) as u64;
            let sink0 = sink + (first * 4) as u64;
            let (gx, gy) = if sel == 0 { (m.div_ceil(16), nh) } else { (nh / 16, m) };
            if let Some((wb, wbase, _)) = win {
                let f = self.mla.function("hy41_pf_tc_win_kernel").map_err(err)?;
                f.set_max_dynamic_smem(PF_WIN_SMEM as i32).map_err(err)?;
                // SAFETY: 인자 순서는 hy41_pf_tc_win_kernel 시그니처와 같고 창 버퍼는 rows×576 BF16 이상이다.
                // 인자 임시값은 이 문장 끝까지 살아 있다.
                unsafe {
                    f.launch_raw(
                        [gx as u32, gy as u32, 1], [256, 1, 1], PF_WIN_SMEM, &self.st,
                        args![aq, q0, sink0, wb, pos, m as i32, h as i32, nh as i32, ring, wbase as i32].as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                }
                .map_err(|e| format!("hy41_pf_tc_win_kernel: {e}"))?;
                continue;
            }
            self.raw(
                &self.mla, pf_tc_sym(), gx, gy, 256,
                args![aq, q0, sink0, kv, sc, staged, pos, sel, m as i32, h as i32, nh as i32, ring, mode],
            )?;
        }
        // SAFETY: latent와 out은 행당 각각 BF16 512개, FP32 256개로 크기가 같다.
        unsafe {
            cb.gemm_strided_batched(
                1, 0, 256, m, 512, 1., (b + 192 * 512 * 2) as _, 512, 448 * 512,
                q as _, h * 512, 512, 0., out as _, h * 256, 256, h, stream,
            )
        }.map_err(err)?;
        self.raw(&self.mla, "hy41_pf_apply_gate_kernel", n.div_ceil(256), 1, 256, args![out, gate, n as i32])
    }
    fn exact(
        &self,
        w: u64,
        dtype: Hy41ExactDtype,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        match dtype {
            Hy41ExactDtype::F32 => self.fp.apply(w, x, y, m, n, k),
            Hy41ExactDtype::Bf16 if k % 8 == 0 => {
                let wpr = crate::qwen4_fitq_gpu::rows_wpr(n);
                self.raw(
                    &self.bf,
                    &format!("qwen4_gemv_bf16_f32_w{wpr}_m4"),
                    n.div_ceil(8 / wpr),
                    m.div_ceil(4),
                    256,
                    args![x, w, y, n as i32, k as i32, m as i32],
                )
            }
            _ => Err(format!("Hy41 선형 형식 오류 {dtype:?}, K={k}")),
        }
    }
    /// 프리필 대배치(`M > 16`) exact 투영: BF16 가중치는 입력을 BF16으로 1회 캐스트(`scratch`, `M×K×2` B)한 뒤
    /// cuBLAS BF16×BF16→FP32(`CUBLAS_COMPUTE_32F`) Tensor Core GEMM. 그 외(M≤16·F32·cuBLAS 없음)는 [`Self::exact`].
    /// `scratch`는 A8 대배치 스크래치(`rows × MAX_K` B)를 빌려 쓰므로 `2K ≤ MAX_K`일 때만 사용한다.
    #[allow(clippy::too_many_arguments)]
    fn exact_wide(
        &self,
        w: u64,
        dtype: Hy41ExactDtype,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        scratch: u64,
    ) -> Result<()> {
        let Some(cb) = self.cb().filter(|_| {
            m > ROWS && 2 * k <= MAX_K && k % 8 == 0 && matches!(dtype, Hy41ExactDtype::Bf16)
        }) else {
            return self.exact(w, dtype, x, y, m, n, k);
        };
        let total = (m * k) as i32;
        self.raw(&self.cast, "dflash_f32_to_bf16_kernel", (m * k).div_ceil(256), 1, 256, args![x, scratch, total])?;
        // SAFETY: x·scratch·w·y는 각각 [m,k] f32, [m,k] bf16, [n,k] bf16, [m,n] f32 디바이스 버퍼이며 같은 스트림에서 순서 실행된다.
        unsafe {
            cb.gemm_bf16_row_nt(m, n, k, scratch as *const u8, w as *const u8, y as *mut u8, true, self.st.handle() as _)
        }
        .map_err(err)
    }
    /// [`Self::project`]의 프리필 대배치 버전([`Self::exact_wide`]).
    #[allow(clippy::too_many_arguments)]
    fn project_wide(&self, w: &Hy41ExactParam, x: u64, y: u64, m: usize, n: usize, k: usize, scratch: u64) -> Result<()> {
        check_shape(&w.name, &w.shape, &[n, k])?;
        self.exact_wide(w.ptr, w.dtype, x, y, m, n, k, scratch)
    }
    fn project(
        &self,
        w: &Hy41ExactParam,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        check_shape(&w.name, &w.shape, &[n, k])?;
        self.exact(w.ptr, w.dtype, x, y, m, n, k)
    }
    fn exec_linear(
        &self,
        w: &Hy41Linear,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if w.n_k() != (n as u32, k as u32) || k > MAX_K {
            return Err(format!("{}: 투영 차원 오류", w.tensor_name()));
        }
        match w {
            Hy41Linear::Exact {
                ptr, dtype, shape, ..
            } => {
                check_shape(w.tensor_name(), shape, &[n, k])?;
                self.exact(*ptr, *dtype, x, y, m, n, k)
            }
            Hy41Linear::Plain8 { binding: b, .. } | Hy41Linear::Packed { binding: b, .. } => {
                let (a, s, u, m) = (self.a.as_raw(), self.scale, self.sum, m as u32);
                self.fit
                    .quant_a8_b128_f32(&self.st, x, b.sign_in, a, s, u, m, b.k, b.rot_in)?;
                if b.rot_out == 1 && matches!(w, Hy41Linear::Plain8 { .. }) {
                    return self.fit.plain8_lmhead_m16(&self.st, b, a, s, y, m, 1., 0.);
                }
                if b.code_id == FQ2_CODE_PLAIN8 && self.splitk_ctas > 0 {
                    return self.plain8_gemv(b, None, a, s, u, y, m);
                }
                // 디코드 저-N 투영(N/128 = 12~24 CTA)의 SM 미점유를 split-K로 제거한다.
                // 융합 m16(W%4==0)과 m16_splitk/gemv_splitk는 M=1과 M=2..16이 같은 S를 써 AR==Spec 비트 동일.
                let (ws, wl) = (self.splitk_ws.as_raw(), self.splitk_ws.len());
                let ctas = m16_wave_ctas(b.n, self.splitk_ctas, self.m16_slots);
                if ctas > 0 {
                    let cnt = self.splitk_counters.as_raw();
                    let tiles = SPLITK_COUNTER_TILES as u32;
                    if self
                        .fit
                        .mma_m16_fused(&self.st, b, a, s, u, y, m, ws, wl, cnt, tiles, ctas, true)?
                        || self.fit.mma_m16_splitk(&self.st, b, a, s, u, y, m, ws, wl, ctas)?
                        || self.fit.gemv_f32_splitk(&self.st, b, a, s, u, y, m, ws, wl, ctas)?
                    {
                        return Ok(());
                    }
                } else if self
                    .fit
                    .mma_m16_fused(&self.st, b, a, s, u, y, m, 0, 0, 0, 0, 1, false)?
                {
                    return Ok(());
                }
                self.fit.mma_s8_b128_f32(&self.st, b, a, s, u, y, m)
            }
        }
    }
    /// 프리필 대배치 선형(`M > 16`): FITQ2 `plain8`/`packed`는 A8 1회 양자화 + Tensor Core
    /// `fitq2_pf_dense_packed_kernel`(패킹 스트림 직독, 128×64 타일), `exact` BF16은 캐스트 + cuBLAS TC GEMM.
    /// `a8 = [a_i8, scale, sum]`은 `M×K` 대배치 스크래치. 지원 형상이 아니면 16행 서브배치로 폴백.
    #[allow(clippy::too_many_arguments)]
    fn exec_linear_wide(
        &self,
        w: &Hy41Linear,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        a8: [u64; 3],
    ) -> Result<()> {
        if m <= ROWS {
            return self.exec_linear(w, x, y, m, n, k);
        }
        if w.n_k() != (n as u32, k as u32) || k > MAX_K {
            return Err(format!("{}: 투영 차원 오류", w.tensor_name()));
        }
        match w {
            Hy41Linear::Exact { ptr, dtype, shape, .. } => {
                check_shape(w.tensor_name(), shape, &[n, k])?;
                self.exact_wide(*ptr, *dtype, x, y, m, n, k, a8[0])
            }
            Hy41Linear::Plain8 { binding: b, .. } | Hy41Linear::Packed { binding: b, .. }
                if n % 128 == 0 && k % 128 == 0 && matches!(b.rot_out, 1 | 128) =>
            {
                let [a, s, u] = a8;
                let m32 = m as u32;
                self.fit.quant_a8_b128_f32(&self.st, x, b.sign_in, a, s, u, m32, b.k, b.rot_in)?;
                if pf_dense_b2() && Fitq2PrefillKernels::b2_ok(b) {
                    return self.pf.dense_packed_b2_f32(&self.st, b, a, s, u, y, m32);
                }
                self.pf.dense_packed_f32(&self.st, b, a, s, u, y, m32)
            }
            _ => {
                for r in (0..m).step_by(ROWS) {
                    let mr = ROWS.min(m - r);
                    self.exec_linear(w, x + (r * k * 4) as u64, y + (r * n * 4) as u64, mr, n, k)?;
                }
                Ok(())
            }
        }
    }
    /// plain8 `[N,K]` 디코드 GEMV: 병합 로드 부분합 + 공용 split-K finish(rows·unit·역회전).
    /// 분할 수 S는 (N,K)만으로 정해 M=1과 M=2..16이 같은 합산 순서를 쓴다(AR==Spec 비트 동일).
    fn plain8_gemv(
        &self,
        b: &crate::fitq2_weights::Fitq2ProjBinding,
        up: Option<&crate::fitq2_weights::Fitq2ProjBinding>,
        a: u64,
        scale: u64,
        sum: u64,
        y: u64,
        m: u32,
    ) -> Result<()> {
        let (n, k) = (b.n as usize, b.k as usize);
        if n % 128 != 0 || k % 128 != 0 || m == 0 || m > 16 {
            return Err(format!("plain8 GEMV 차원 오류 N={n} K={k} M={m}"));
        }
        let s = plain8_splits(n, k);
        let projections = if up.is_some() { 2 } else { 1 };
        if projections * s * m as usize * n * 4 > self.splitk_ws.len() {
            return Err("plain8 GEMV 작업 공간 부족".into());
        }
        let ws = self.splitk_ws.as_raw();
        let (n32, k32, m32, s32) = (n as i32, k as i32, m as i32, s as i32);
        if m == 1 && b.rot_out == 128 && b.unit == 1.0 && n % 128 == 0 {
            if s == 1 && up.is_none() {
                return self.raw(
                    &self.moe,
                    "hy41_plain8_s1_fused_kernel",
                    n / 128,
                    1,
                    256,
                    args![b.streams, a, scale, b.s_row, b.out_signs, y, k32],
                );
            }
            let (u, rows, signs) = up.map_or((0u64, 0u64, 0u64), |p| (p.streams, p.s_row, p.out_signs));
            // K를 나누지 않는 큰 출력은 작은 CTA로 마지막 웨이브의 유휴 SM을 줄인다.
            let block = if s == 1 { 64 } else { 256 };
            self.raw(
                &self.moe,
                "hy41_plain8_single_kernel",
                n * 8 / block,
                projections * s,
                block as u32,
                args![b.streams, u, a, scale, ws, n32, k32, s32],
            )?;
            return self.raw(
                &self.moe,
                "hy41_plain8_finish_kernel",
                n / 128,
                1,
                32,
                args![ws, b.s_row, b.out_signs, rows, signs, y, s32],
            );
        }
        self.raw(
            &self.moe,
            "hy41_plain8_gemv_partial_kernel",
            n / 32,
            s,
            256,
            args![b.streams, a, scale, sum, ws, n32, k32, m32, s32],
        )?;
        self.fit.splitk_finish(&self.st, b, ws, y, m, s as u32)
    }
    fn norm_dtype(w: &Hy41ExactParam, n: usize) -> Result<i32> {
        check_shape(&w.name, &w.shape, &[n])?;
        let bf = match w.dtype {
            Hy41ExactDtype::Bf16 => 1i32,
            Hy41ExactDtype::F32 => 0,
            _ => return Err(format!("{} 정규화 형식 오류", w.name)),
        };
        Ok(bf)
    }
    fn norm(&self, w: &Hy41ExactParam, x: u64, m: usize, n: usize) -> Result<()> {
        let bf = Self::norm_dtype(w, n)?;
        self.launch(
            Hy41RmsnormF32,
            m,
            1,
            256,
            args![x, w.ptr, x, n as i32, bf, 1e-5f32],
        )
    }
    fn rope(
        &self,
        q: u64,
        k: u64,
        pos: u64,
        m: usize,
        h: usize,
        width: i32,
        base: f32,
    ) -> Result<()> {
        self.launch(
            Hy41GptjRopeF32,
            h + usize::from(k != 0),
            m,
            32,
            args![q, k, pos, h as i32, width, base, 0i32, 0u64],
        )
    }
}

// 풀 경계를 넘지 못한 0..3개 토큰만 다음 호출에 넘긴다.
struct Pools<'d> {
    value: DeviceBuf<'d>,
    gate: DeviceBuf<'d>,
    keys: DeviceBuf<'d>,
}
struct Cache<'d> {
    kv_b: DeviceBuf<'d>,
    kv_sign: u64,
    kv_b_bf16: bool,
    kv: DeviceBuf<'d>,
    /// DSA INT8 KV(`kv_mode=0`)의 FP16 블록 스케일 `[행,18]`. FP32(`kv_mode=3`)면 None.
    kv_scales: Option<DeviceBuf<'d>>,
    pools: Option<Pools<'d>>,
    /// 검증창(`M>1`)에서 SWA 링을 바로 덮어쓰지 않기 위한 층별 16행 스테이지(FP32 576열).
    swa_stage: Option<DeviceBuf<'d>>,
    end: usize,
}
fn upload<'d>(d: &'d CudaDriver, st: &CudaStream<'_>, data: &[u8]) -> Result<DeviceBuf<'d>> {
    let buf = d.mem_alloc(data.len()).map_err(err)?;
    buf.copy_from_host(data, st).map_err(err)?;
    st.synchronize().map_err(err)?;
    Ok(buf)
}
impl<'d> Cache<'d> {
    fn from_kv_b(
        d: &'d CudaDriver,
        st: &CudaStream<'_>,
        l: &Hy41LayerCore,
        cap: usize,
        b: &HostKvb,
        bf16: bool,
        kv_int8: bool,
    ) -> Result<Self> {
        let kv_b = match b {
            HostKvb::Fq5(raw) => upload(d, st, raw)?,
            HostKvb::Dense(v) if bf16 => {
                let u16s: Vec<u16> = v.iter().map(|&x| f32_to_bf16_rne(x)).collect();
                // SAFETY: u16에는 패딩이 없으며 슬라이스 수명은 upload 호출 동안 유효하다.
                let raw = unsafe { std::slice::from_raw_parts(u16s.as_ptr().cast(), u16s.len() * 2) };
                upload(d, st, raw)?
            }
            HostKvb::Dense(v) => upload(d, st, bytes(v))?,
        };
        let kv_sign = if matches!(b, HostKvb::Fq5(_)) { kv_b.as_raw() + kv_b.len() as u64 - 64 } else { 0 };
        // DSA 절대 위치 캐시만 INT8+FP16 스케일(576 B + 36 B/행). SWA 링(512행)·스테이지는 FP32 유지.
        let int8 = kv_int8 && l.is_dsa;
        let kv = d
            .mem_alloc(if int8 { 576 * cap } else { 4 * 576 * if l.is_dsa { cap } else { 512 } })
            .map_err(err)?;
        let kv_scales = if int8 {
            Some(d.mem_alloc(cap * 18 * 2).map_err(err)?)
        } else {
            None
        };
        let pools = if l.is_dsa {
            Some(Pools {
                value: d.mem_alloc((ROWS + 3) * 128 * 4).map_err(err)?,
                gate: d.mem_alloc((ROWS + 3) * 128 * 4).map_err(err)?,
                keys: d.mem_alloc(cap.div_ceil(4) * 128 * 4).map_err(err)?,
            })
        } else {
            None
        };
        Ok(Self {
            kv_b,
            kv_b_bf16: bf16,
            kv_sign,
            kv,
            kv_scales,
            pools,
            swa_stage: None,
            end: 0,
        })
    }
    fn new(
        d: &'d CudaDriver,
        st: &CudaStream<'_>,
        pack: &Fitq2Pack,
        l: &Hy41LayerCore,
        cap: usize,
        bf16: bool,
        kv_int8: bool,
    ) -> Result<Self> {
        let b = prepare_kvb(pack, &l.attn.kv_b_proj, if l.is_dsa { 32 } else { 64 }, bf16)?;
        Self::from_kv_b(d, st, l, cap, &b, bf16, kv_int8)
    }
    fn decode_mode(&self, mode: i32) -> i32 {
        mode | if self.kv_sign != 0 { 32 } else if self.kv_b_bf16 { 8 } else { 0 }
    }
    /// 이 층 KV 캐시의 저장 모드(0=INT8, 3=FP32)와 스케일 주소(없으면 0).
    fn kv_mode_scales(&self) -> (i32, u64) {
        self.kv_scales
            .as_ref()
            .map_or((3, 0), |s| (0, s.as_raw()))
    }
}
/// 같은 CUDA 스트림에서 다음 연산 전까지 유효한 전문가 입력과 공유 출력의 디바이스 주소.
#[derive(Debug, Copy, Clone)]
pub struct Hy41Routing {
    /// FP32 [M,1536]
    pub routed_in: u64,
    /// INT32 [M,16]
    pub top_ids: u64,
    /// FP32 [M,16]
    pub top_w: u64,
    /// FP32 [M,3072]
    pub shared: u64,
    /// 결합 출력의 iHC 잔차 계수 [M,4]
    pub post_w: u64,
}

/// 대배치 프리필(`M > 16`) 전용 행 버퍼. M=1 CUDA Graph가 캡처한 기본 버퍼 주소와 분리해 최초 사용 시 1회 할당한다.
struct Wide<'d> {
    rows: usize,
    x: DeviceBuf<'d>,
    post: DeviceBuf<'d>,
    qr: DeviceBuf<'d>,
    q: DeviceBuf<'d>,
    gate: DeviceBuf<'d>,
    out: DeviceBuf<'d>,
    kv_a: DeviceBuf<'d>,
    latent: DeviceBuf<'d>,
    pe: DeviceBuf<'d>,
    /// SWA 타일 KV 임시 행 `[rows,576]` FP32(링 덮어쓰기 전 타일 전체 어텐션용).
    stage: DeviceBuf<'d>,
    /// DSA 희소 타일 인덱서 선택 풀 `[rows,512]` i32.
    sel: DeviceBuf<'d>,
    routed: DeviceBuf<'d>,
    router: DeviceBuf<'d>,
    /// Engram 대배치 임베딩 `[rows,1536]` FP32.
    eng_emb: DeviceBuf<'d>,
    /// Engram 대배치 4헤드 키 투영 `[4*rows,D]` FP32.
    eng_keys: DeviceBuf<'d>,
    /// Engram 대배치 밸류 투영 `[rows,D]` FP32.
    eng_val: DeviceBuf<'d>,
    /// Engram 대배치 keep 마스크 `[rows]` u8.
    eng_keep: DeviceBuf<'d>,
    /// `[a_i8, scale, sum]` (`rows × MAX_K` A8 스크래치)
    a8s: [u64; 3],
    _a8: DeviceBuf<'d>,
}
/// Engram 입력 임베딩 폭(`16 heads × 96`).
const ENGRAM_PLE_DIM: usize = 1536;
impl Wide<'_> {
    fn bytes(&self) -> usize {
        [&self.x, &self.post, &self.qr, &self.q, &self.gate, &self.out, &self.kv_a, &self.latent, &self.pe]
            .iter()
            .chain([
                &self.stage, &self.sel, &self.routed, &self.router, &self.eng_emb, &self.eng_keys,
                &self.eng_val, &self.eng_keep, &self._a8,
            ]
            .iter())
            .map(|b| b.len())
            .sum()
    }
}

/// 프리필 선형 대배치 타일 행 수(`HY41_PF_WIDE`, 기본 512, `0`이면 기존 16행 그룹 경로).
pub fn hy41_pf_wide() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = std::env::var("HY41_PF_WIDE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512);
        // 타일 SWA 링 일괄 기록(슬롯 = pos % 512) 충돌을 막기 위해 512행 이하.
        if v == 0 { 0 } else { v.clamp(2 * ROWS, 512) / ROWS * ROWS }
    })
}

/// 프리필 exact BF16 cuBLAS TC GEMM(`HY41_PF_CUBLAS`, 기본 켬, `0`이면 행 독립 GEMV).
fn hy41_pf_cublas() -> bool {
    !std::env::var("HY41_PF_CUBLAS").is_ok_and(|v| v.trim() == "0")
}

/// 프리필 밀집 어텐션 16토큰 공유 커널(`HY41_PF_ATTN`, 기본 켬, `0`이면 디코드 커널 그룹 반복).
fn hy41_pf_attn() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HY41_PF_ATTN").is_ok_and(|v| v.trim() == "0"))
}

/// 대배치 전용 텐서 코어 및 FP32 인덱서 분할. 디코드와 검증창에는 적용하지 않는다.
fn hy41_pf_attn_tc() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HY41_PF_ATTN_TC").is_ok_and(|v| v.trim() == "0"))
}
/// DSA 인덱서 다중 CTA(`HY41_DSA_IDX_MULTI`, 기본 켬): 점수는 풀 16개당 CTA, Top-512는 2048풀 청크별
/// 선택 후 4:1 트리 병합(단일 CTA 전체 선택과 비트 동일). `0`이면 디코드·검증은 행당 1 CTA,
/// 프리필은 8K(풀 2048) 초과 시 16행 그룹 폴백인 기존 경로.
fn hy41_idx_multi() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HY41_DSA_IDX_MULTI").is_ok_and(|v| v.trim() == "0"))
}
/// 인덱서 Top-512 선택 1단 청크(풀 수). CTA 1개가 레지스터에 보유하는 원소 수와 같다.
const IDX_CHUNK: usize = 2048;
/// 풀 `n`개 행의 선택 트리 1단 출력(청크별 Top-512 u64 키) 바이트. 청크가 1개면 트리가 없다.
const fn idx_tree_bytes(n: usize) -> usize {
    if n > IDX_CHUNK { n.div_ceil(IDX_CHUNK) * 512 * 8 } else { 0 }
}
/// 대배치 프리필 인덱서 타일(`wd.out` 잔여 공간)에서 `(sub행 수, 8바이트 정렬된 점수 영역 바이트)`를 계산한다.
/// `hy41_idx_pf_select_kernel`의 `Key* out`은 8바이트(`u64`) 정렬이 필수이므로 `sub*count*4`를 8바이트 올림한다.
const fn idx_wide_sub_and_score_bytes(out_len: usize, head: usize, m: usize, count: usize) -> (usize, usize) {
    if count == 0 || m == 0 || out_len <= head {
        return (0, 0);
    }
    let unit = count * 4 + idx_tree_bytes(count);
    let mut sub = (out_len - head) / unit;
    if sub > m {
        sub = m;
    }
    while sub > 0 {
        let score_bytes = (sub * count * 4).next_multiple_of(8);
        if head + score_bytes + sub * idx_tree_bytes(count) <= out_len {
            return (sub, score_bytes);
        }
        sub -= 1;
    }
    (0, 0)
}
/// SWA 밀집 프리필의 BF16 창 + cp.async 2단 커널. `HY41_PF_WIN=0`이면 기존 타일 로드(A/B용).
fn hy41_pf_win() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HY41_PF_WIN").is_ok_and(|v| v.trim() == "0"))
}

/// 인덱서 풀 키 RoPE 표 `[풀, 32]` 복소수(cos, sin): 풀 번호 행에 풀 첫 토큰 위치(4·풀)의 각을 둔다.
fn idx_rope_table(cap: usize) -> Vec<f32> {
    let mut table = vec![0f32; cap.div_ceil(4) * 64];
    for (r, row) in table.chunks_exact_mut(64).enumerate() {
        let p = r * 4;
        for i in 0..32 {
            let angle = p as f32 * (1. / 1e7f32.powf(i as f32 / 32.));
            let (s, c) = angle.sin_cos();
            row[2 * i] = c;
            row[2 * i + 1] = s;
        }
    }
    table
}

/// FP32 KV로 기준 정합을 측정하는 Phase 1 실행기. 층별 가중치 역회전과 캐시 할당은 최초 사용 시 한 번만 한다.
pub struct Hy41Exec<'w, 'd> {
    driver: &'d CudaDriver,
    w: &'w Hy41CoreWeights<'d>,
    k: Kernels<'d>,
    cap: usize,
    m: usize,
    cache: Vec<Option<Cache<'d>>>,
    pos: DeviceBuf<'d>,
    freqs: DeviceBuf<'d>,
    streams: DeviceBuf<'d>,
    x: DeviceBuf<'d>,
    post: DeviceBuf<'d>,
    qr: DeviceBuf<'d>,
    q: DeviceBuf<'d>,
    gate: DeviceBuf<'d>,
    out: DeviceBuf<'d>,
    kv_a: DeviceBuf<'d>,
    latent: DeviceBuf<'d>,
    pe: DeviceBuf<'d>,
    stage: DeviceBuf<'d>,
    iq: DeviceBuf<'d>,
    ik: DeviceBuf<'d>,
    iw: DeviceBuf<'d>,
    scores: DeviceBuf<'d>,
    sel: DeviceBuf<'d>,
    /// DFly 타깃 DSA층(`DFLY_TARGET_KV_LAYERS`)별 마지막 인덱서 그룹 전 행 선택 스냅샷 `[5][ROWS][512]`
    /// + 드래프트 행 브로드캐스트 영역 `[ROWS][512]`. 드래프트는 앵커 직전 행(a-1)의 선택을 쓴다(공식 Index Share).
    dfly_sel: DeviceBuf<'d>,
    /// 층별 스냅샷 `(그룹 행0 절대 위치, 행 수)`.
    dfly_sel_span: std::cell::Cell<[(usize, usize); DFLY_TARGET_KV_LAYERS.len()]>,
    shared: DeviceBuf<'d>,
    routed: DeviceBuf<'d>,
    router: DeviceBuf<'d>,
    ids: DeviceBuf<'d>,
    weights: DeviceBuf<'d>,
    logits: DeviceBuf<'d>,
    profile: RefCell<Hy41Profile>,
    profile_sync: bool,
    kv_b_bf16: bool,
    /// DSA 12층 KV를 INT8+FP16 스케일(`kv_mode=0`)로 저장(E2E 기본). Phase 1 golden은 FP32(`kv_mode=3`).
    kv_int8: bool,
    /// CUDA Graph용 고정 위치 버퍼(`M<=16`행, 4 B/행) 및 마지막 갱신 `(start, M)`.
    pos_cur: DeviceBuf<'d>,
    last_pos_cur: Option<(usize, usize)>,
    use_graph: bool,
    /// [`graph_idx`] 색인(`층 × GRAPH_MAX_M × defer`). L0 MLP·헤드는 `M-1` 색인.
    g_attn_full: Vec<Option<CudaGraphExec<'d>>>,
    g_attn_pre: Vec<Option<CudaGraphExec<'d>>>,
    g_attn_post: Vec<Option<CudaGraphExec<'d>>>,
    g_l0_mlp: Vec<Option<CudaGraphExec<'d>>>,
    g_head: Vec<Option<CudaGraphExec<'d>>>,
    wide: Option<Wide<'d>>,
    /// 멀티턴 프리픽스 재사용용 SWA 링 VRAM 스냅샷 `[SWA층][512][576]` FP32(층 순서 = [`Self::swa_slot`]).
    ring_snap: Option<DeviceBuf<'d>>,
    /// 진행 중 프리필에서 링을 스냅샷할 위치(512 배수). 층마다 그 위치 타일·그룹 직전에 복사한다.
    snap_at: Option<usize>,
    /// 이번 프리필에서 스냅샷을 마친 SWA 층 수(전 층 완료일 때만 체크포인트로 확정).
    snap_done: usize,
}
/// SWA 링 1층 바이트(512행 × 576열 FP32).
const RING_BYTES: usize = 512 * 576 * 4;
impl<'w, 'd> Hy41Exec<'w, 'd> {
    pub fn new(driver: &'d CudaDriver, w: &'w Hy41CoreWeights<'d>, cap: usize) -> Result<Self> {
        if !(1..=HY41_MAX_CTX).contains(&cap) {
            return Err(format!("Hy41 컨텍스트 범위 오류 {cap} (상한 {HY41_MAX_CTX})"));
        }
        let k = Kernels::new(driver)?;
        let buf = |width| driver.mem_alloc(ROWS * width * 4).map_err(err);
        let positions: Vec<_> = (0..cap as i32).flat_map(i32::to_le_bytes).collect();
        let pos = upload(driver, &k.st, &positions)?;
        let freqs = upload(driver, &k.st, bytes(&idx_rope_table(cap)))?;
        Ok(Self {
            driver,
            w,
            k,
            cap,
            m: 0,
            cache: (0..w.layers.len()).map(|_| None).collect(),
            pos,
            freqs,
            streams: buf(4 * D)?,
            x: buf(D)?,
            post: buf(4)?,
            qr: buf(1024)?,
            q: buf(MAX_K)?,
            gate: buf(MAX_K)?,
            out: buf(MAX_K)?,
            kv_a: buf(576)?,
            latent: buf(512)?,
            pe: buf(64)?,
            stage: buf(576)?,
            iq: buf(2048)?,
            ik: buf(128)?,
            iw: buf(16)?,
            // [ROWS, 풀] FP32 점수 + 다중 CTA 선택 트리 1단 키 영역([`Hy41Exec::idx_tree`]).
            scores: driver
                .mem_alloc(ROWS * (cap.div_ceil(4) * 4 + idx_tree_bytes(cap.div_ceil(4))))
                .map_err(err)?,
            sel: buf(512)?,
            dfly_sel: buf(512 * (DFLY_TARGET_KV_LAYERS.len() + 1))?,
            dfly_sel_span: std::cell::Cell::new([(0, 0); DFLY_TARGET_KV_LAYERS.len()]),
            shared: buf(D)?,
            routed: buf(1536)?,
            router: buf(512)?,
            ids: buf(16)?,
            weights: buf(16)?,
            logits: buf(VOCAB)?,
            profile: RefCell::new(Hy41Profile::default()),
            profile_sync: std::env::var("HY41_PROFILE_SYNC").is_ok_and(|v| v == "1"),
            kv_b_bf16: false,
            kv_int8: false,
            pos_cur: driver.mem_alloc(ROWS * 4).map_err(err)?,
            last_pos_cur: None,
            use_graph: hy41_cuda_graph_enabled(),
            g_attn_full: (0..graph_idx(w.layers.len(), 1, false)).map(|_| None).collect(),
            g_attn_pre: (0..graph_idx(w.layers.len(), 1, false)).map(|_| None).collect(),
            g_attn_post: (0..graph_idx(w.layers.len(), 1, false)).map(|_| None).collect(),
            g_l0_mlp: (0..GRAPH_MAX_M).map(|_| None).collect(),
            g_head: (0..GRAPH_MAX_M).map(|_| None).collect(),
            wide: None,
            ring_snap: None,
            snap_at: None,
            snap_done: 0,
        })
    }
    /// SWA 층의 스냅샷 슬롯(DSA 층은 None).
    fn swa_slot(&self, layer: usize) -> Option<usize> {
        let l = self.w.layers.get(layer)?;
        (!l.is_dsa).then(|| self.w.layers[..layer].iter().filter(|l| !l.is_dsa).count())
    }
    /// SWA 층 수(스냅샷 슬롯 수).
    pub(crate) fn swa_layer_count(&self) -> usize {
        self.w.layers.iter().filter(|l| !l.is_dsa).count()
    }
    /// 링 스냅샷 VRAM 바이트(SWA 층 × 1.18 MB).
    pub(crate) fn ring_snapshot_bytes(&self) -> usize {
        self.swa_layer_count() * RING_BYTES
    }
    /// 링 스냅샷 버퍼를 할당한다(실행기 생성 시 예약분 안에서 1회).
    pub(crate) fn alloc_ring_snapshot(&mut self) -> Result<()> {
        if self.ring_snap.is_none() {
            self.ring_snap = Some(self.driver.mem_alloc(self.ring_snapshot_bytes()).map_err(err)?);
        }
        Ok(())
    }
    /// `start == snap_at`인 SWA 층의 링(위치 `start-512..start`)을 스냅샷 슬롯에 복사한다.
    /// 링 기록 전(어텐션 블록 진입 직후)에만 호출한다. 검증창(defer)은 대상이 아니다.
    fn snap_ring_at(&mut self, layer: usize, start: usize) -> Result<()> {
        if self.snap_at != Some(start) {
            return Ok(());
        }
        let (Some(slot), Some(snap), Some(c)) =
            (self.swa_slot(layer), self.ring_snap.as_ref(), self.cache[layer].as_ref())
        else {
            return Ok(());
        };
        self.driver
            .memcpy_dtod_async_at(snap.as_raw() + (slot * RING_BYTES) as u64, c.kv.as_raw(), RING_BYTES, &self.k.st)
            .map_err(err)?;
        self.snap_done += 1;
        Ok(())
    }
    /// 스냅샷을 모든 SWA 층 링에 되돌린다(같은 스트림 순서로 다음 프리필보다 먼저 완료).
    fn restore_rings(&self) -> Result<()> {
        let snap = self.ring_snap.as_ref().ok_or("Hy41 링 스냅샷 미할당")?;
        for layer in 0..self.cache.len() {
            if let (Some(slot), Some(c)) = (self.swa_slot(layer), self.cache[layer].as_ref()) {
                self.driver
                    .memcpy_dtod_async_at(c.kv.as_raw(), snap.as_raw() + (slot * RING_BYTES) as u64, RING_BYTES, &self.k.st)
                    .map_err(err)?;
            }
        }
        Ok(())
    }
    /// 모든 층 KV 끝을 `pos`로 되돌린다. DSA KV·인덱서 풀 키는 절대 위치라 `pos` 이전이 그대로 유효하고,
    /// `pos % 4 == 0`이면 풀 꼬리(value/gate 이월 행)도 필요 없다. DFly sel 스냅샷은 다음 프리필이 갱신한다.
    fn rewind(&mut self, pos: usize) {
        for c in self.cache.iter_mut().flatten() {
            c.end = pos;
        }
        self.m = 0;
        self.dfly_sel_span.set(Default::default());
    }
    fn sync_pos_cur(&mut self, start: usize, m: usize) -> Result<u64> {
        if self.last_pos_cur != Some((start, m)) {
            self.driver
                .memcpy_dtod_async_at(
                    self.pos_cur.as_raw(),
                    self.pos.as_raw() + start as u64 * 4,
                    m * 4,
                    &self.k.st,
                )
                .map_err(err)?;
            self.last_pos_cur = Some((start, m));
        }
        Ok(self.pos_cur.as_raw())
    }
    /// E2E는 호환되는 fq5 원본을 유지하고 나머지는 BF16으로 적재한다.
    /// Phase 1 golden(FP32 `kv_b`)에는 호출하지 않는다.
    pub fn set_kv_b_bf16(&mut self, enabled: bool) {
        self.kv_b_bf16 = enabled;
    }
    /// DSA KV를 INT8(`kv_mode=0`)로 할당하도록 설정한다. 캐시 할당(prewarm) 전에 호출해야 한다.
    pub fn set_kv_int8(&mut self, enabled: bool) {
        self.kv_int8 = enabled;
    }
    /// 42층 kv_b 재배열 또는 역회전을 `threads`개 호스트 스레드로 병렬 수행한 뒤 순서대로 GPU에 업로드한다.
    pub fn prewarm_kv_caches(&mut self, threads: usize) -> Result<()> {
        let pack = self.w.pack().as_ref();
        let layers = &self.w.layers;
        let bf16 = self.kv_b_bf16;
        let chunk = threads.max(1);
        let mut next = 0usize;
        while next < layers.len() {
            let end = (next + chunk).min(layers.len());
            let batch: Vec<_> = (next..end).collect();
            let unpacked: Vec<Result<HostKvb>> = std::thread::scope(|s| {
                let handles: Vec<_> = batch
                    .iter()
                    .map(|&i| {
                        let l = &layers[i];
                        s.spawn(move || {
                            prepare_kvb(
                                pack,
                                &l.attn.kv_b_proj,
                                if l.is_dsa { 32 } else { 64 },
                                bf16,
                            )
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| Err("Hy41 kv_b 병렬 언팩 패닉".into())))
                    .collect()
            });
            for (offset, b) in unpacked.into_iter().enumerate() {
                let i = next + offset;
                let b = b?;
                let cache = Cache::from_kv_b(
                    self.driver,
                    &self.k.st,
                    &layers[i],
                    self.cap,
                    &b,
                    self.kv_b_bf16,
                    self.kv_int8,
                )?;
                self.cache[i] = Some(cache);
            }
            next = end;
        }
        Ok(())
    }
    fn profile_sync(&self) -> Result<()> {
        if self.profile_sync {
            self.k.st.synchronize().map_err(err)?;
        }
        Ok(())
    }
    pub fn stream(&self) -> &CudaStream<'d> {
        &self.k.st
    }
    /// 요청 간 세션 초기화: 모든 층 KV 끝 위치를 0으로 되돌린다(`kv_b`·버퍼 재사용).
    pub fn reset_session(&mut self) {
        for c in self.cache.iter_mut().flatten() {
            c.end = 0;
        }
        self.m = 0;
        self.dfly_sel_span.set(Default::default());
    }
    pub(crate) fn exec_linear(
        &self,
        l: &Hy41Linear,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.k.exec_linear(l, x, y, m, n, k)
    }
    /// 대배치 선형(`M > 16`). 대배치 스크래치가 할당되어 있어야 한다.
    pub(crate) fn linear_wide(
        &self,
        l: &Hy41Linear,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let wd = self.wide.as_ref().ok_or("Hy41 대배치 버퍼 미할당")?;
        self.k.exec_linear_wide(l, x, y, m, n, k, wd.a8s)
    }
    /// Engram 대배치 버퍼 `(emb, keys, val, keep)` 주소.
    pub(crate) fn wide_engram_bufs(&self) -> Result<(u64, u64, u64, u64)> {
        let wd = self.wide.as_ref().ok_or("Hy41 대배치 버퍼 미할당")?;
        Ok((
            wd.eng_emb.as_raw(),
            wd.eng_keys.as_raw(),
            wd.eng_val.as_raw(),
            wd.eng_keep.as_raw(),
        ))
    }
    pub(crate) fn launch_mla(
        &self,
        id: KernelId,
        grid: [u32; 3],
        threads: u32,
        p: &mut [*mut c_void],
    ) -> Result<()> {
        self.k.launch(id, grid[0] as usize, grid[1] as usize, threads, p)
    }
    /// 누적 프로파일 스냅샷과 초기화.
    pub fn profile_snapshot(&self) -> Hy41Profile {
        self.profile.borrow().clone()
    }
    pub fn reset_profile(&self) {
        *self.profile.borrow_mut() = Hy41Profile::default();
    }
    /// [M,4,3072] FP32 잔차 스트림의 디바이스 주소.
    pub fn streams(&self) -> u64 {
        self.streams.as_raw()
    }
    pub fn embed_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        self.embed_tokens_with_overrides(tokens, &[])
    }
    /// 토큰 임베딩을 `[M,4,3072]`에 채우되, `overrides`의 `(row_idx, emb_3072)` 행은
    /// `embed_tokens.weight` 대신 주어진 3072차원 벡터를 4개 iHC 스트림에 복사한다.
    pub fn embed_tokens_with_overrides(
        &mut self,
        tokens: &[u32],
        overrides: &[(usize, &[f32])],
    ) -> Result<()> {
        let t0 = Instant::now();
        let m = tokens.len();
        check_rows(m)?;
        for &(row_idx, emb) in overrides {
            if row_idx >= m || emb.len() != D {
                return Err(format!(
                    "Hy41 임베딩 오버라이드 오류: row={row_idx}, M={m}, len={}",
                    emb.len()
                ));
            }
        }
        let mut h = vec![0.; m * 4 * D];
        for (r, (&token, row)) in tokens.iter().zip(h.chunks_exact_mut(4 * D)).enumerate() {
            if let Some(&(_, emb)) = overrides.iter().find(|&&(idx, _)| idx == r) {
                row[..D].copy_from_slice(emb);
            } else {
                self.w.host_tables().read_row_f32(
                    "model.embed_tokens.weight",
                    token as usize,
                    &mut row[..D],
                )?;
            }
            for i in 1..4 {
                row.copy_within(0..D, i * D)
            }
        }
        self.streams
            .copy_from_host(bytes(&h), self.stream())
            .map_err(err)?;
        self.stream().synchronize().map_err(err)?;
        self.m = m;
        self.profile.borrow_mut().embed_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
    fn check(&self, m: usize) -> Result<()> {
        check_rows(m)?;
        if self.m != m {
            return Err(format!("Hy41 입력 행 수 {} != {m}", self.m));
        }
        Ok(())
    }
    fn pre(&self, h: &Hy41HcPreWeights, norm: &Hy41ExactParam, m: usize) -> Result<()> {
        self.pre_at(self.streams(), self.x.as_raw(), self.post.as_raw(), h, norm, m)
    }
    /// iHC pre(행 독립, M 무관): `streams[M,4,D]` → `x[M,D]`, `post[M,4]`.
    fn pre_at(
        &self,
        streams: u64,
        x: u64,
        post: u64,
        h: &Hy41HcPreWeights,
        norm: &Hy41ExactParam,
        m: usize,
    ) -> Result<()> {
        let t0 = Instant::now();
        let f = f32_param(&h.hc_fn, 8 * 4 * D)?;
        let b = f32_param(&h.hc_base, 8)?;
        let s = f32_param(&h.hc_scale, 2)?;
        let bf = Kernels::norm_dtype(norm, D)?;
        let dots = self.k.splitk_ws.as_raw();
        self.k.raw(
            &self.k.mla,
            "hy41_ihc_dot_kernel",
            9,
            m,
            1024,
            args![streams, f, dots],
        )?;
        self.k.launch(
            Hy41IhcPre,
            m,
            1,
            1024,
            args![streams, dots, b, s, x, post, norm.ptr, bf],
        )?;
        self.profile_sync()?;
        self.profile.borrow_mut().ihc_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
    fn post(&self, y: u64, shared: u64, norm: &Hy41ExactParam, m: usize) -> Result<()> {
        self.post_at(self.streams(), self.post.as_raw(), y, shared, norm, m)
    }
    /// iHC post(행 독립, M 무관): `streams[M,4,D]`를 `y`(+`shared`)와 `post[M,4]`로 갱신.
    fn post_at(
        &self,
        streams: u64,
        post: u64,
        y: u64,
        shared: u64,
        norm: &Hy41ExactParam,
        m: usize,
    ) -> Result<()> {
        let t0 = Instant::now();
        let bf = Kernels::norm_dtype(norm, D)?;
        self.k.launch(
            Hy41IhcPost,
            m,
            1,
            1024,
            args![streams, y, post, norm.ptr, bf, shared],
        )?;
        self.profile_sync()?;
        self.profile.borrow_mut().ihc_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
    fn copy(&self, to: u64, from: u64, count: usize) -> Result<()> {
        self.driver
            .memcpy_dtod_async_at(to, from, count * 4, self.stream())
            .map_err(err)
    }
    fn index(
        &self,
        w: &Hy41IndexerWeights,
        pool: &Pools<'_>,
        start: usize,
        m: usize,
        pos: u64,
    ) -> Result<()> {
        self.index_at(w, pool, start, m, pos, self.x.as_raw(), self.qr.as_raw(), self.sel.as_raw(), None)
    }
    /// `x`(iHC 출력)·`qr`(q_a 정규화 출력)의 `m<=16`행 그룹 주소를 받아 인덱서를 실행한다(선택 풀 → `sel[m,512]`).
    #[allow(clippy::too_many_arguments)]
    fn index_at(
        &self,
        w: &Hy41IndexerWeights,
        pool: &Pools<'_>,
        start: usize,
        m: usize,
        pos: u64,
        x: u64,
        qr: u64,
        sel: u64,
        defer: Option<(u64, u64)>,
    ) -> Result<()> {
        let (q, h) = defer.unwrap_or((self.iq.as_raw(), self.iw.as_raw()));
        let t = self.ik.as_raw();
        let (v, g) = (pool.value.as_raw(), pool.gate.as_raw());
        let offset = (start % 4 * 128 * 4) as u64;
        // 2048 이전은 밀집 MLA다. 향후 풀 키는 만들되 읽지 않는 점수만 생략한다.
        // DFly가 다음 검증창에서 sel을 재사용할 수 있어 경계 한 창은 유지한다.
        let sparse = start + m + ROWS > 2048;
        if sparse {
            self.k
                .project(&w.query_projection, qr, q, m, 2048, 1024)?;
            self.k.rope(q, 0, pos, m, 16, 128, 1e7)?;
            self.k.project(&w.head_weight_projection, x, h, m, 16, D)?;
        }
        self.k.project(&w.token_key_projection, x, t, m, 128, D)?;
        self.k.norm(&w.token_key_norm, t, m, 128)?;
        self.k
            .project(&w.key_value_projection, t, v + offset, m, 128, 128)?;
        self.k
            .project(&w.key_gate_projection, t, g + offset, m, 128, 128)?;
        let first = start / 4;
        let count = (start + m) / 4;
        let keys = pool.keys.as_raw();
        if count > first {
            let ape = f32_param(&w.intra_group_ape, 512)?;
            let norm = f32_param(&w.key_norm, 128)?;
            self.k.launch(
                Hy41IdxPoolKey,
                count - first,
                1,
                128,
                args![
                    v,
                    g,
                    ape,
                    norm,
                    self.freqs.as_raw(),
                    0u64,
                    keys,
                    first as i32,
                    0i32
                ],
            )?;
            let tail = (start + m) % 4;
            if tail > 0 {
                for p in [v, g] {
                    self.copy(p, p + ((count - first) * 512 * 4) as u64, tail * 128)?;
                }
            }
        }
        if !sparse {
            return Ok(());
        }
        if defer.is_some() {
            return Ok(());
        }
        if hy41_idx_multi() {
            self.k.idx_multi(q, keys, h, pos, self.scores.as_raw(), self.idx_tree(), sel, m, count)?;
        } else {
            self.k.launch(
                Hy41IdxScoreSelect, m, 1, 512,
                args![q, keys, h, pos, self.scores.as_raw(), sel, count as i32, 0i32],
            )?;
        }
        self.save_index_group(w, start, m, sel)
    }
    /// 디코드·검증(`M<=16`) 다중 CTA 선택 트리 1단 키 영역(`scores`의 점수 영역 뒤).
    fn idx_tree(&self) -> u64 {
        self.scores.as_raw() + (ROWS * self.cap.div_ceil(4) * 4) as u64
    }
    fn save_index_group(&self, w: &Hy41IndexerWeights, start: usize, m: usize, sel: u64) -> Result<()> {
        // 그룹 전 행을 보관하고 드래프트 시 앵커 직전 행(검증창이면 마지막 수락 행)을 고른다.
        if let Some(d) = self.dfly_sel_slot(w) {
            self.copy(self.dfly_sel.as_raw() + (d * ROWS * 512 * 4) as u64, sel, m * 512)?;
            let mut span = self.dfly_sel_span.get();
            span[d] = (start, m);
            self.dfly_sel_span.set(span);
        }
        Ok(())
    }
    /// 연속 위치의 M개 토큰을 처리한 뒤 KV를 확정한다. SWA는 읽기가 끝난 뒤 링에 기록한다.
    pub fn run_attn_block(&mut self, layer_idx: usize, start: usize, m: usize) -> Result<()> {
        self.run_attn_block_impl(layer_idx, start, m, false)
    }
    /// 검증창(`M>1`) 전파: SWA는 층별 임시 스테이지에만 쓰고 링 커밋은 수락 후 지연한다.
    pub(crate) fn run_attn_block_defer(
        &mut self,
        layer_idx: usize,
        start: usize,
        m: usize,
    ) -> Result<()> {
        self.run_attn_block_impl(layer_idx, start, m, true)
    }
    fn run_attn_block_impl(
        &mut self,
        layer_idx: usize,
        start: usize,
        m: usize,
        defer: bool,
    ) -> Result<()> {
        self.check(m)?;
        let l = self.w.layers.get(layer_idx).ok_or("Hy41 층 범위 오류")?;
        let end = self.cache[layer_idx].as_ref().map_or(0, |c| c.end);
        if start > self.cap.saturating_sub(m) || m > self.cap || (start != 0 && start != end) {
            return Err(format!(
                "L{layer_idx}: KV 위치 오류 pos={start}, M={m}, end={end}"
            ));
        }
        if self.cache[layer_idx].is_none() {
            let (bf16, int8) = (self.kv_b_bf16, self.kv_int8);
            self.cache[layer_idx] = Some(Cache::new(
                self.driver,
                self.stream(),
                self.w.pack(),
                l,
                self.cap,
                bf16,
                int8,
            )?);
        }
        if !defer {
            self.snap_ring_at(layer_idx, start)?;
        }
        if defer && !l.is_dsa {
            let need_stage = self.cache[layer_idx]
                .as_ref()
                .is_some_and(|c| c.swa_stage.is_none());
            if need_stage {
                let buf = self.driver.mem_alloc(ROWS * 576 * 4).map_err(err)?;
                self.cache[layer_idx].as_mut().unwrap().swa_stage = Some(buf);
            }
        }
        if self.use_graph && m == 1 && !defer && !self.profile_sync {
            let pos = self.sync_pos_cur(start, 1)?;
            let gi = graph_idx(layer_idx, 1, false);
            let w = &l.attn;
            let h = if l.is_dsa { 32 } else { 64 };
            let (x, qr, q, gate, out) = (
                self.x.as_raw(),
                self.qr.as_raw(),
                self.q.as_raw(),
                self.gate.as_raw(),
                self.out.as_raw(),
            );
            let a = self.kv_a.as_raw();
            let (latent, pe) = (a, a + 512 * 4);
            if !l.is_dsa {
                if self.g_attn_full[gi].is_none() {
                    let c = self.cache[layer_idx].as_ref().unwrap();
                    let (mode, kv_sc) = c.kv_mode_scales();
                    let kv_mode = c.decode_mode(mode);
                    let kv = c.kv.as_raw();
                    let kv_b = c.kv_b.as_raw();
                    let sink = f32_param(&w.learnable_sink_param, h)?;
                    self.k.st.begin_capture(StreamCaptureMode::Relaxed).map_err(err)?;
                    let r = (|| -> Result<()> {
                        self.pre(&l.hc_attn, &l.input_layernorm, 1)?;
                        self.k.exec_linear(&w.q_a_proj, x, qr, 1, 1024, D)?;
                        self.k.norm(&w.q_a_layernorm, qr, 1, 1024)?;
                        self.k.exec_linear(&w.q_b_proj, qr, q, 1, h * 256, 1024)?;
                        self.k.exec_linear(&w.kv_a_proj_with_mqa, x, a, 1, 576, D)?;
                        self.k.norm(&w.kv_a_layernorm, latent, 1, 512)?;
                        self.k.rope(q, pe, pos, 1, h, 256, 1e4)?;
                        self.k.exec_linear(&w.linear_gate, x, gate, 1, h * 256, D)?;
                        self.k.rotate_kv(latent, c.kv_sign, 1)?;
                        self.k.launch(Hy41MlaKvAppendI8, 18, 1, 32, args![latent, pe, pos, kv, kv_sc, mode, 512i32])?;
                        self.k.launch(Hy41GatedMlaDecode, h, 1, 256, args![q, gate, kv_b, sink, kv, kv_sc, 0u64, 0u64, pos, self.sel.as_raw(), out, kv_mode, 512i32])?;
                        self.k.exec_linear(&w.o_proj, out, x, 1, D, h * 256)?;
                        self.post(x, 0, &w.post_proj_norm, 1)?;
                        Ok(())
                    })();
                    let g = self.k.st.end_capture().map_err(err)?;
                    r?;
                    self.g_attn_full[gi] = Some(g.instantiate(0).map_err(err)?);
                }
                self.g_attn_full[gi].as_ref().unwrap().launch(&self.k.st).map_err(err)?;
                self.cache[layer_idx].as_mut().unwrap().end = start + 1;
                return Ok(());
            } else {
                if self.g_attn_pre[gi].is_none() {
                    self.k.st.begin_capture(StreamCaptureMode::Relaxed).map_err(err)?;
                    let r = (|| -> Result<()> {
                        self.pre(&l.hc_attn, &l.input_layernorm, 1)?;
                        self.k.exec_linear(&w.q_a_proj, x, qr, 1, 1024, D)?;
                        self.k.norm(&w.q_a_layernorm, qr, 1, 1024)?;
                        self.k.exec_linear(&w.q_b_proj, qr, q, 1, h * 256, 1024)?;
                        self.k.exec_linear(&w.kv_a_proj_with_mqa, x, a, 1, 576, D)?;
                        self.k.norm(&w.kv_a_layernorm, latent, 1, 512)?;
                        self.k.rope(q, pe, pos, 1, h, 256, 1e7)?;
                        self.k.exec_linear(&w.linear_gate, x, gate, 1, h * 256, D)?;
                        Ok(())
                    })();
                    let g = self.k.st.end_capture().map_err(err)?;
                    r?;
                    self.g_attn_pre[gi] = Some(g.instantiate(0).map_err(err)?);
                }
                self.g_attn_pre[gi].as_ref().unwrap().launch(&self.k.st).map_err(err)?;
                let c = self.cache[layer_idx].as_ref().unwrap();
                self.index(w.indexer.as_ref().ok_or("DSA 인덱서 누락")?, c.pools.as_ref().unwrap(), start, 1, pos)?;
                let (mode, kv_sc) = c.kv_mode_scales();
                let kv_mode = c.decode_mode(mode);
                let kv = c.kv.as_raw();
                let sink = f32_param(&w.learnable_sink_param, h)?;
                self.k.rotate_kv(latent, c.kv_sign, 1)?;
                self.k.launch(Hy41MlaKvAppendI8, 18, 1, 32, args![latent, pe, pos, kv, kv_sc, mode, 0i32])?;
                self.k.launch(Hy41GatedMlaDecode, h, 1, 256, args![q, gate, c.kv_b.as_raw(), sink, kv, kv_sc, 0u64, 0u64, pos, self.sel.as_raw(), out, kv_mode, 0i32])?;
                if self.g_attn_post[gi].is_none() {
                    self.k.st.begin_capture(StreamCaptureMode::Relaxed).map_err(err)?;
                    let r = (|| -> Result<()> {
                        self.k.exec_linear(&w.o_proj, out, x, 1, D, h * 256)?;
                        self.post(x, 0, &w.post_proj_norm, 1)?;
                        Ok(())
                    })();
                    let g = self.k.st.end_capture().map_err(err)?;
                    r?;
                    self.g_attn_post[gi] = Some(g.instantiate(0).map_err(err)?);
                }
                self.g_attn_post[gi].as_ref().unwrap().launch(&self.k.st).map_err(err)?;
                self.cache[layer_idx].as_mut().unwrap().end = start + 1;
                return Ok(());
            }
        }
        if self.use_graph && (2..=GRAPH_MAX_M).contains(&m) && !self.profile_sync {
            return self.attn_graph_multi(layer_idx, start, m, defer);
        }
        let c = self.cache[layer_idx].as_ref().unwrap();
        let w = &l.attn;
        let k = &self.k;
        let h = if l.is_dsa { 32 } else { 64 };
        let pos = self.pos.as_raw() + start as u64 * 4;
        let (x, qr, q, gate, out) = (
            self.x.as_raw(),
            self.qr.as_raw(),
            self.q.as_raw(),
            self.gate.as_raw(),
            self.out.as_raw(),
        );
        let (a, latent, pe) = (self.kv_a.as_raw(), self.latent.as_raw(), self.pe.as_raw());
        self.pre(&l.hc_attn, &l.input_layernorm, m)?;
        let t_attn = Instant::now();
        k.exec_linear(&w.q_a_proj, x, qr, m, 1024, D)?;
        k.norm(&w.q_a_layernorm, qr, m, 1024)?;
        k.exec_linear(&w.q_b_proj, qr, q, m, h * 256, 1024)?;
        k.exec_linear(&w.kv_a_proj_with_mqa, x, a, m, 576, D)?;
        let (latent, pe) = if m == 1 {
            (a, a + 512 * 4)
        } else {
            for r in 0..m as u64 {
                self.copy(latent + r * 512 * 4, a + r * 576 * 4, 512)?;
                self.copy(pe + r * 64 * 4, a + (r * 576 + 512) * 4, 64)?;
            }
            (latent, pe)
        };
        k.norm(&w.kv_a_layernorm, latent, m, 512)?;
        k.rope(q, pe, pos, m, h, 256, if l.is_dsa { 1e7 } else { 1e4 })?;
        if l.is_dsa {
            self.index(
                w.indexer.as_ref().ok_or("DSA 인덱서 누락")?,
                c.pools.as_ref().unwrap(),
                start,
                m,
                pos,
            )?;
        }
        k.exec_linear(&w.linear_gate, x, gate, m, h * 256, D)?;
        let ring = if l.is_dsa { 0i32 } else { 512 };
        let kv = c.kv.as_raw();
        let stage = if ring == 0 || (m == 1 && !defer) {
            0u64
        } else if defer {
            c.swa_stage.as_ref().unwrap().as_raw()
        } else {
            self.stage.as_raw()
        };
        // DSA(ring=0)는 INT8 가능, SWA 링·스테이지는 항상 FP32. 디코드 커널의 mode는 cache·staged 공용이며
        // DSA는 staged=0이라 충돌이 없다.
        let (mode, kv_sc) = c.kv_mode_scales();
        let kv_mode = c.decode_mode(mode);
        k.rotate_kv(latent, c.kv_sign, m)?;
        let append = |dst: u64, sc: u64, md: i32, r: i32| {
            k.launch(
                Hy41MlaKvAppendI8,
                18,
                m,
                32,
                args![latent, pe, pos, dst, sc, md, r],
            )
        };
        if stage == 0 {
            append(kv, kv_sc, mode, ring)?
        } else {
            append(stage, 0, 3, -1)?
        }
        let sink = f32_param(&w.learnable_sink_param, h)?;
        k.launch(
            Hy41GatedMlaDecode,
            h,
            m,
            256,
            args![
                q,
                gate,
                c.kv_b.as_raw(),
                sink,
                kv,
                kv_sc,
                stage,
                0u64,
                pos,
                self.sel.as_raw(),
                out,
                kv_mode,
                ring
            ],
        )?;
        if stage != 0 && !defer {
            append(kv, 0, 3, ring)?
        }
        k.exec_linear(&w.o_proj, out, x, m, D, h * 256)?;
        self.profile_sync()?;
        self.profile.borrow_mut().mla_attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
        self.post(x, 0, &w.post_proj_norm, m)?;
        self.cache[layer_idx].as_mut().unwrap().end = start + m;
        Ok(())
    }
    /// `M=2..=GRAPH_MAX_M` 어텐션 그래프: 즉시 경로와 동일 커널·인자를 `[pre..gate]`·`[append..post]` 두 그래프로
    /// 캡처하고, 위치만 `pos_cur`(M×4 B) D2D로 갱신해 재실행한다. DSA 인덱서(호스트 `start` 의존)만 즉시 실행한다.
    fn attn_graph_multi(&mut self, layer_idx: usize, start: usize, m: usize, defer: bool) -> Result<()> {
        let core = self.w;
        let l = &core.layers[layer_idx];
        let pos = self.sync_pos_cur(start, m)?;
        let gi = graph_idx(layer_idx, m, defer);
        let w = &l.attn;
        let h = if l.is_dsa { 32 } else { 64 };
        let (x, qr, q, gate, out) = (
            self.x.as_raw(),
            self.qr.as_raw(),
            self.q.as_raw(),
            self.gate.as_raw(),
            self.out.as_raw(),
        );
        let (a, latent, pe) = (self.kv_a.as_raw(), self.latent.as_raw(), self.pe.as_raw());
        if self.g_attn_pre[gi].is_none() {
            self.k.st.begin_capture(StreamCaptureMode::Relaxed).map_err(err)?;
            let r = (|| -> Result<()> {
                let k = &self.k;
                self.pre(&l.hc_attn, &l.input_layernorm, m)?;
                k.exec_linear(&w.q_a_proj, x, qr, m, 1024, D)?;
                k.norm(&w.q_a_layernorm, qr, m, 1024)?;
                k.exec_linear(&w.q_b_proj, qr, q, m, h * 256, 1024)?;
                k.exec_linear(&w.kv_a_proj_with_mqa, x, a, m, 576, D)?;
                for r in 0..m as u64 {
                    self.copy(latent + r * 512 * 4, a + r * 576 * 4, 512)?;
                    self.copy(pe + r * 64 * 4, a + (r * 576 + 512) * 4, 64)?;
                }
                k.norm(&w.kv_a_layernorm, latent, m, 512)?;
                k.rope(q, pe, pos, m, h, 256, if l.is_dsa { 1e7 } else { 1e4 })?;
                // linear_gate(x→gate)는 인덱서(x·qr→sel)와 버퍼가 겹치지 않아 순서 무관하다.
                k.exec_linear(&w.linear_gate, x, gate, m, h * 256, D)
            })();
            let g = self.k.st.end_capture().map_err(err)?;
            r?;
            self.g_attn_pre[gi] = Some(g.instantiate(0).map_err(err)?);
        }
        self.g_attn_pre[gi].as_ref().unwrap().launch(&self.k.st).map_err(err)?;
        let c = self.cache[layer_idx].as_ref().unwrap();
        if l.is_dsa {
            self.index(w.indexer.as_ref().ok_or("DSA 인덱서 누락")?, c.pools.as_ref().unwrap(), start, m, pos)?;
        }
        if self.g_attn_post[gi].is_none() {
            let ring = if l.is_dsa { 0i32 } else { 512 };
            let kv = c.kv.as_raw();
            let stage = if ring == 0 {
                0u64
            } else if defer {
                c.swa_stage.as_ref().unwrap().as_raw()
            } else {
                self.stage.as_raw()
            };
            let (mode, kv_sc) = c.kv_mode_scales();
            let kv_mode = c.decode_mode(mode);
            let kv_b = c.kv_b.as_raw();
            let sink = f32_param(&w.learnable_sink_param, h)?;
            let sel = self.sel.as_raw();
            self.k.st.begin_capture(StreamCaptureMode::Relaxed).map_err(err)?;
            let r = (|| -> Result<()> {
                let k = &self.k;
                k.rotate_kv(latent, c.kv_sign, m)?;
                let append = |dst: u64, sc: u64, md: i32, r: i32| {
                    k.launch(Hy41MlaKvAppendI8, 18, m, 32, args![latent, pe, pos, dst, sc, md, r])
                };
                if stage == 0 {
                    append(kv, kv_sc, mode, ring)?
                } else {
                    append(stage, 0, 3, -1)?
                }
                k.launch(
                    Hy41GatedMlaDecode,
                    h,
                    m,
                    256,
                    args![q, gate, kv_b, sink, kv, kv_sc, stage, 0u64, pos, sel, out, kv_mode, ring],
                )?;
                if stage != 0 && !defer {
                    append(kv, 0, 3, ring)?
                }
                k.exec_linear(&w.o_proj, out, x, m, D, h * 256)?;
                self.post(x, 0, &w.post_proj_norm, m)
            })();
            let g = self.k.st.end_capture().map_err(err)?;
            r?;
            self.g_attn_post[gi] = Some(g.instantiate(0).map_err(err)?);
        }
        self.g_attn_post[gi].as_ref().unwrap().launch(&self.k.st).map_err(err)?;
        self.cache[layer_idx].as_mut().unwrap().end = start + m;
        Ok(())
    }
    fn wide_kvb_bytes(&self) -> usize {
        if !self.kv_b_bf16 || !hy41_pf_attn() { return 0; }
        self.w.layers.iter().filter(|l| kvb_fq(self.w.pack(), l.attn.kv_b_proj.tensor_name()))
            .map(|l| (if l.is_dsa { 32 } else { 64 }) * 448 * 512 * 2).max().unwrap_or(0)
    }
    /// 대배치 버퍼를 `rows`행 이상으로 보장한다.
    pub(crate) fn ensure_wide(&mut self, rows: usize) -> Result<()> {
        if self.wide.as_ref().is_some_and(|w| w.rows >= rows) {
            return Ok(());
        }
        self.wide = None;
        let d = self.driver;
        let buf = |width: usize| d.mem_alloc(rows * width * 4).map_err(err);
        let (_, sc, su, len) = fitq2_a8_scratch_layout(rows, MAX_K)?;
        let a8 = d.mem_alloc(len.max(self.wide_kvb_bytes())).map_err(err)?;
        let base = a8.as_raw();
        self.wide = Some(Wide {
            rows,
            x: buf(D)?,
            post: buf(4)?,
            qr: buf(1024)?,
            q: buf(MAX_K)?,
            gate: buf(MAX_K)?,
            out: buf(MAX_K)?,
            kv_a: buf(576)?,
            latent: buf(512)?,
            pe: buf(64)?,
            stage: buf(576)?,
            sel: buf(512)?,
            routed: buf(1536)?,
            router: buf(512)?,
            eng_emb: buf(ENGRAM_PLE_DIM)?,
            eng_keys: buf(4 * D)?,
            eng_val: buf(D)?,
            eng_keep: d.mem_alloc(rows).map_err(err)?,
            a8s: [base, base + sc, base + su],
            _a8: a8,
        });
        Ok(())
    }
    pub(crate) fn wide_bytes(&self) -> usize {
        self.wide.as_ref().map_or(0, Wide::bytes)
    }
    /// `ensure_wide(rows)`가 할당할 바이트(VRAM 예산 산정용, 할당 없이 계산).
    fn wide_bytes_for(&self, rows: usize) -> Result<usize> {
        let widths = D
            + 4
            + 1024
            + 3 * MAX_K
            + 576
            + 512
            + 64
            + 576
            + 512
            + 1536
            + 512
            + ENGRAM_PLE_DIM
            + 5 * D;
        let (_, _, _, a8) = fitq2_a8_scratch_layout(rows, MAX_K)?;
        Ok(rows * widths * 4 + a8.max(self.wide_kvb_bytes()) + rows)
    }
    /// 대배치 어텐션 블록(`m <= wide.rows`, 위치 연속). `streams`는 `[m,4,D]` 잔차 스트림(프리필 상태 직접).
    /// 선형 5종(q_a·q_b·kv_a·linear_gate·o_proj)·iHC·정규화·RoPE는 M=m 일괄, 인덱서·KV 기록·어텐션 본체만
    /// 기존 16행 그룹 순서로 실행한다(SWA 스테이지·DSA 풀 꼬리 처리 동일).
    pub(crate) fn run_attn_wide(
        &mut self,
        layer_idx: usize,
        start: usize,
        m: usize,
        streams: u64,
    ) -> Result<()> {
        let l = self.w.layers.get(layer_idx).ok_or("Hy41 층 범위 오류")?;
        let end = self.cache[layer_idx].as_ref().map_or(0, |c| c.end);
        if m == 0 || start + m > self.cap || (start != 0 && start != end) {
            return Err(format!("L{layer_idx}: KV 위치 오류 pos={start}, M={m}, end={end}"));
        }
        if self.cache[layer_idx].is_none() {
            let (bf16, int8) = (self.kv_b_bf16, self.kv_int8);
            self.cache[layer_idx] = Some(Cache::new(
                self.driver,
                self.stream(),
                self.w.pack(),
                l,
                self.cap,
                bf16,
                int8,
            )?);
        }
        self.snap_ring_at(layer_idx, start)?;
        let wd = self.wide.as_ref().ok_or("Hy41 대배치 버퍼 미할당")?;
        if m > wd.rows {
            return Err(format!("Hy41 대배치 행 초과 {m} > {}", wd.rows));
        }
        let c = self.cache[layer_idx].as_ref().unwrap();
        let w = &l.attn;
        let k = &self.k;
        let h = if l.is_dsa { 32 } else { 64 };
        let hw = h * 256;
        let (x, post, qr, q, gate, out) =
            (wd.x.as_raw(), wd.post.as_raw(), wd.qr.as_raw(), wd.q.as_raw(), wd.gate.as_raw(), wd.out.as_raw());
        let (a, latent, pe, a8) = (wd.kv_a.as_raw(), wd.latent.as_raw(), wd.pe.as_raw(), wd.a8s);
        self.pre_at(streams, x, post, &l.hc_attn, &l.input_layernorm, m)?;
        let t_attn = Instant::now();
        k.exec_linear_wide(&w.q_a_proj, x, qr, m, 1024, D, a8)?;
        k.norm(&w.q_a_layernorm, qr, m, 1024)?;
        k.exec_linear_wide(&w.q_b_proj, qr, q, m, hw, 1024, a8)?;
        k.exec_linear_wide(&w.kv_a_proj_with_mqa, x, a, m, 576, D, a8)?;
        let bf = Kernels::norm_dtype(&w.kv_a_layernorm, 512)?;
        let ln = w.kv_a_layernorm.ptr;
        k.raw(&k.mla, "hy41_kv_split_norm_kernel", m, 1, 256, args![a, ln, latent, pe, bf, 1e-5f32])?;
        let pos0 = self.pos.as_raw() + start as u64 * 4;
        k.rope(q, pe, pos0, m, h, 256, if l.is_dsa { 1e7 } else { 1e4 })?;
        k.exec_linear_wide(&w.linear_gate, x, gate, m, hw, D, a8)?;
        let ring = if l.is_dsa { 0i32 } else { 512 };
        let kv = c.kv.as_raw();
        let (mode, kv_sc) = c.kv_mode_scales();
        k.rotate_kv(latent, c.kv_sign, m)?;
        let sink = f32_param(&w.learnable_sink_param, h)?;
        // 밀집 타일(SWA, 또는 DSA 전 위치 < 2048): 타일 KV를 한 번에 기록하고 16토큰 공유 어텐션 1회 실행.
        let dense = hy41_pf_attn() && m <= 512 && (ring != 0 || start + m <= 2048);
        // DSA 희소 타일(전 위치 >= 2048): 그룹별 인덱서 선택을 대배치 sel에 모은 뒤 16헤드 공유 커널 1회.
        let sparse = hy41_pf_attn() && m <= 512 && ring == 0 && start >= 2048;
        if (dense && l.is_dsa) || sparse {
            let ix = w.indexer.as_ref().ok_or("DSA 인덱서 누락")?;
            let pool = c.pools.as_ref().unwrap();
            let count = (start + m) / 4;
            // 아직 비어 있는 out에 타일 투영(Q·H·T·V·G)을 두고, 남은 자리에 점수[sub,count]와 선택 트리를
            // 배치한다. 행은 남은 자리에 맞춰 sub행씩 나눈다(VRAM 추가 할당 없음, 128K에서 sub=128).
            let head = m * (2048 + 16 + 3 * 128) * 4;
            if head > wd.out.len() {
                return Err(format!("Hy41 인덱서 타일 버퍼 부족 {head} > {}", wd.out.len()));
            }
            let (sub, score_bytes) = if sparse && hy41_pf_attn_tc() && (count <= IDX_CHUNK || hy41_idx_multi()) {
                idx_wide_sub_and_score_bytes(wd.out.len(), head, m, count)
            } else {
                (0, 0)
            };
            let batch = sub > 0;
            let qbase = out;
            let hbase = out + (m * 2048 * 4) as u64;
            let tbase = hbase + (m * 16 * 4) as u64;
            let vbase = tbase + (m * 128 * 4) as u64;
            let gbase = vbase + (m * 128 * 4) as u64;
            let sbase = gbase + (m * 128 * 4) as u64;
            let need_qh = start + m + ROWS > 2048;
            let a8 = wd.a8s;
            if need_qh {
                k.project_wide(&ix.query_projection, qr, qbase, m, 2048, 1024, a8[0])?;
                k.project_wide(&ix.head_weight_projection, x, hbase, m, 16, D, a8[0])?;
                k.rope(qbase, 0, pos0, m, 16, 128, 1e7)?;
            }
            k.project_wide(&ix.token_key_projection, x, tbase, m, 128, D, a8[0])?;
            k.norm(&ix.token_key_norm, tbase, m, 128)?;
            k.project_wide(&ix.key_value_projection, tbase, vbase, m, 128, 128, a8[0])?;
            k.project_wide(&ix.key_gate_projection, tbase, gbase, m, 128, 128, a8[0])?;
            let keys = pool.keys.as_raw();
            let ape = f32_param(&ix.intra_group_ape, 512)?;
            let norm = f32_param(&ix.key_norm, 128)?;
            for r0 in (0..m).step_by(ROWS) {
                let mg = ROWS.min(m - r0);
                let sg = start + r0;
                let off = r0 as u64 * 4;
                let sel = wd.sel.as_raw() + (r0 * 512 * 4) as u64;
                let g_sparse = sg + mg + ROWS > 2048;
                let (first, count_g) = (sg / 4, (sg + mg) / 4);
                let vptr = vbase + (r0 * 128 * 4) as u64;
                let gptr = gbase + (r0 * 128 * 4) as u64;
                if count_g > first {
                    k.raw(
                        &k.idx, "hy41_idx_pool_key_kernel", count_g - first, 1, 128,
                        args![vptr, gptr, ape, norm, self.freqs.as_raw(), 0u64, keys, first as i32, 0i32],
                    )?;
                }
                let tail = (sg + mg) % 4;
                if tail > 0 {
                    let src_row = r0 + (mg / 4) * 4;
                    for (dst, src) in [(pool.value.as_raw(), vbase), (pool.gate.as_raw(), gbase)] {
                        self.driver
                            .memcpy_dtod_async_at(
                                dst,
                                src + (src_row * 128 * 4) as u64,
                                tail * 128 * 4,
                                self.stream(),
                            )
                            .map_err(err)?;
                    }
                }
                if g_sparse && !batch {
                    k.launch(
                        Hy41IdxScoreSelect,
                        mg,
                        1,
                        512,
                        args![
                            qbase + (r0 * 2048 * 4) as u64,
                            keys,
                            hbase + (r0 * 16 * 4) as u64,
                            pos0 + off,
                            self.scores.as_raw(),
                            sel,
                            count_g as i32,
                            0i32
                        ],
                    )?;
                    self.save_index_group(ix, sg, mg, sel)?;
                }
            }
            if batch {
                let weights = hbase;
                let sel = wd.sel.as_raw();
                let tree = sbase + score_bytes as u64;
                for r0 in (0..m).step_by(sub) {
                    let o = r0 as u64;
                    k.idx_multi(
                        qbase + o * 2048 * 4, keys, weights + o * 16 * 4, pos0 + o * 4,
                        sbase, tree, sel + o * 512 * 4, sub.min(m - r0), count,
                    )?;
                }
                #[cfg(test)]
                if std::env::var_os("HY41_PF_ATTN_COMPARE").is_some() && matches!(start, 2048 | 7936) {
                    let got = tests::read(self, sel, m * 512);
                    let mut diff = 0;
                    for o in (0..m).step_by(ROWS) {
                        let len = ROWS.min(m - o);
                        let off = o as u64 * 4;
                        let n = ((start + o + len) / 4) as i32;
                        k.launch(Hy41IdxScoreSelect, len, 1, 512, args![
                            qbase + off * 2048, keys, weights + off * 16, pos0 + off,
                            self.scores.as_raw(), self.sel.as_raw(), n, 0i32,
                        ])?;
                        let old = tests::read(self, self.sel.as_raw(), len * 512);
                        diff += old.iter().zip(&got[o*512..]).filter(|(a,b)| a.to_bits() != b.to_bits()).count();
                    }
                    eprintln!("HY41_PF_IDX_AB layer={layer_idx} start={start} diff={diff}/{}", got.len());
                    assert_eq!(diff, 0);
                }
                let last = (m - 1) / ROWS * ROWS;
                self.save_index_group(ix, start + last, m - last, sel + (last * 512 * 4) as u64)?;
            }
        }
        if sparse || dense {
            // gate와 인덱서 투영이 끝나 A8 공간을 o_proj 직전까지 빌릴 수 있다.
            let kv_b = if c.kv_sign != 0 {
                let rows = h * 448;
                let dst = wd._a8.as_raw();
                if wd._a8.len() < rows * 512 * 2 { return Err("kv_b 복원 공간 부족".into()); }
                k.raw(&k.mla, "hy41_kvb_unpack_kernel", rows / 8, 1, 128,
                    args![c.kv_b.as_raw(), dst, rows as i32])?;
                dst
            } else { c.kv_b.as_raw() };
            let kv_mode = mode | if c.kv_b_bf16 { 8 } else { 0 };
            let append = |dst: u64, sc: u64, md: i32, r: i32| {
                k.launch(Hy41MlaKvAppendI8, 18, m, 32, args![latent, pe, pos0, dst, sc, md, r])
            };
            let staged = if ring == 0 { 0u64 } else { wd.stage.as_raw() };
            if ring == 0 {
                append(kv, kv_sc, mode, 0)?;
            } else {
                append(staged, 0, 3, -1)?;
            }
            let sel = if sparse { wd.sel.as_raw() } else { 0 };
            let original = || {
                if sparse {
                    k.raw(
                        &k.mla, "hy41_gated_mla_sparse_prefill_kernel", h / ROWS, m, 256,
                        args![q, gate, kv_b, sink, kv, kv_sc, pos0, sel, out, m as i32, kv_mode],
                    )
                } else {
                    k.raw(
                        &k.mla, "hy41_gated_mla_prefill_kernel", m.div_ceil(ROWS), h, 256,
                        args![q, gate, kv_b, sink, kv, kv_sc, staged, pos0, out, m as i32, kv_mode, ring],
                    )
                }
            };
            if let Some(cb) = k.cb().filter(|_| hy41_pf_attn_tc() && c.kv_b_bf16 && matches!(mode, 0 | 3)) {
                #[cfg(test)]
                let reference = if std::env::var_os("HY41_PF_ATTN_COMPARE").is_some() && matches!(start, 0 | 1792 | 2048 | 7936) {
                    original()?;
                    Some(tests::read(self, out, m * hw))
                } else { None };
                // SWA(FP32 링): 창 [wbase, start+m)을 수명이 끝난 kv_a 자리에 BF16로 둔다(자리 부족 시 기존 경로).
                let wbase = start.saturating_sub((ring.max(1) - 1) as usize);
                let win = (ring != 0 && mode == 3 && !sparse && hy41_pf_win()
                    && (start + m - wbase) * 576 * 2 <= wd.kv_a.len())
                    .then_some((a, wbase, start));
                k.pf_attention_tc(cb, q, gate, kv_b, sink, kv, kv_sc, staged, pos0, sel, out, m, h, ring, mode, win)?;
                #[cfg(test)]
                if let Some(old) = reference {
                    let (cos, max) = tests::metrics(&old, &tests::read(self, out, m * hw));
                    eprintln!("HY41_PF_MLA_AB layer={layer_idx} start={start} ring={ring} sparse={sparse} cos={cos:.9} max={max:.7}");
                }
            } else {
                original()?;
            }
            if ring != 0 {
                append(kv, 0, 3, ring)?;
            }
        }
        let kv_mode = c.decode_mode(mode);
        for r0 in (0..m).step_by(ROWS).filter(|_| !dense && !sparse) {
            let mg = ROWS.min(m - r0);
            let sg = start + r0;
            let pos = self.pos.as_raw() + sg as u64 * 4;
            let off = |width: usize| (r0 * width * 4) as u64;
            if l.is_dsa {
                let ix = w.indexer.as_ref().ok_or("DSA 인덱서 누락")?;
                self.index_at(ix, c.pools.as_ref().unwrap(), sg, mg, pos, x + off(D), qr + off(1024), self.sel.as_raw(), None)?;
            }
            let (lg, pg, qg, gg, og) = (latent + off(512), pe + off(64), q + off(hw), gate + off(hw), out + off(hw));
            let stage = if ring == 0 || mg == 1 { 0u64 } else { self.stage.as_raw() };
            let append = |dst: u64, sc: u64, md: i32, r: i32| {
                k.launch(Hy41MlaKvAppendI8, 18, mg, 32, args![lg, pg, pos, dst, sc, md, r])
            };
            if stage == 0 {
                append(kv, kv_sc, mode, ring)?
            } else {
                append(stage, 0, 3, -1)?
            }
            k.launch(
                Hy41GatedMlaDecode,
                h,
                mg,
                256,
                args![qg, gg, c.kv_b.as_raw(), sink, kv, kv_sc, stage, 0u64, pos, self.sel.as_raw(), og, kv_mode, ring],
            )?;
            if stage != 0 {
                append(kv, 0, 3, ring)?
            }
        }
        k.exec_linear_wide(&w.o_proj, out, x, m, D, hw, a8)?;
        self.profile_sync()?;
        self.profile.borrow_mut().mla_attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
        self.post_at(streams, post, x, 0, &w.post_proj_norm, m)?;
        self.cache[layer_idx].as_mut().unwrap().end = start + m;
        Ok(())
    }
    /// 대배치 SwiGLU(`x[m,D]` → gate/up `[m,n]` → down → `y[m,D]`). 기존 M>1 경로와 같은 커널 순서.
    #[allow(clippy::too_many_arguments)]
    fn swiglu_wide(&self, g: &Hy41Linear, u: &Hy41Linear, d: &Hy41Linear, x: u64, y: u64, m: usize, n: usize) -> Result<()> {
        let wd = self.wide.as_ref().ok_or("Hy41 대배치 버퍼 미할당")?;
        let (gate, up, a8) = (wd.gate.as_raw(), wd.out.as_raw(), wd.a8s);
        if m * n > wd.rows * MAX_K {
            return Err("Hy41 대배치 SwiGLU 버퍼 부족".into());
        }
        let t = Instant::now();
        self.k.exec_linear_wide(g, x, gate, m, n, D, a8)?;
        self.k.exec_linear_wide(u, x, up, m, n, D, a8)?;
        self.k.launch(
            Hy41SwigluClamped,
            (n * m).div_ceil(256),
            1,
            256,
            args![gate, up, gate, (m * n) as i32, 0f32],
        )?;
        self.k.exec_linear_wide(d, gate, y, m, D, n, a8)?;
        self.profile_sync()?;
        self.profile.borrow_mut().shared_mlp_ms += t.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
    /// L0 Dense MLP 대배치(`streams[m,4,D]` 직접 갱신).
    pub(crate) fn run_l0_dense_wide(&mut self, m: usize, streams: u64) -> Result<()> {
        let l = &self.w.layers[0];
        let Hy41LayerMlp::Dense(w) = &l.mlp else {
            return Err("L0 Dense 누락".into());
        };
        let wd = self.wide.as_ref().ok_or("Hy41 대배치 버퍼 미할당")?;
        let (x, post) = (wd.x.as_raw(), wd.post.as_raw());
        self.pre_at(streams, x, post, &l.hc_mlp, &l.post_attention_layernorm, m)?;
        self.swiglu_wide(&w.gate_proj, &w.up_proj, &w.down_proj, x, x, m, 13824)?;
        self.post_at(streams, post, x, 0, &w.post_fc2_norm, m)
    }
    /// 검증 수락 후 DSA는 `end`만 전진시키고, SWA는 채택된 `1+acc`행만 스테이지에서 링으로 복사한다.
    pub fn commit_verify_accept(&mut self, start: usize, accepted_len: usize) -> Result<()> {
        if accepted_len == 0 || accepted_len > ROWS {
            return Err(format!("Hy41 검증 수락 길이 오류 {accepted_len}"));
        }
        let st = &self.k.st;
        for i in 0..self.cache.len() {
            let is_dsa = self.w.layers[i].is_dsa;
            let Some(c) = self.cache[i].as_mut() else {
                continue;
            };
            if !is_dsa {
                if let Some(stage) = &c.swa_stage {
                    for r in 0..accepted_len {
                        let src = stage.as_raw() + (r * 576 * 4) as u64;
                        let dst = c.kv.as_raw()
                            + ((((start + r) % 512) * 576 * 4) as u64);
                        self.driver
                            .memcpy_dtod_async_at(dst, src, 576 * 4, st)
                            .map_err(err)?;
                    }
                }
            }
            c.end = start + accepted_len;
        }
        Ok(())
    }
    pub(crate) fn norm_out(
        &self,
        w: &Hy41ExactParam,
        x: u64,
        out: u64,
        m: usize,
        n: usize,
    ) -> Result<()> {
        let bf = Kernels::norm_dtype(w, n)?;
        self.k.launch(
            Hy41RmsnormF32,
            m,
            1,
            256,
            args![x, w.ptr, out, n as i32, bf, 1e-5f32],
        )
    }
    pub(crate) fn exact_proj(
        &self,
        w: &Hy41ExactParam,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.k.project(w, x, y, m, n, k)
    }
    pub(crate) fn any_linear(
        &self,
        w: &Hy41Linear,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.k.exec_linear(w, x, y, m, n, k)
    }
    pub(crate) fn rope_at(
        &self,
        q: u64,
        k_pe: u64,
        start: usize,
        m: usize,
        h: usize,
        width: i32,
        base: f32,
    ) -> Result<()> {
        let pos = self.pos.as_raw() + start as u64 * 4;
        self.k.launch(
            Hy41GptjRopeF32,
            h + usize::from(k_pe != 0),
            m,
            32,
            args![q, k_pe, pos, h as i32, width, base, 0i32, 0u64],
        )
    }
    pub(crate) fn cap(&self) -> usize {
        self.cap
    }
    pub(crate) fn pos_ptr_at(&self, start: usize) -> u64 {
        self.pos.as_raw() + start as u64 * 4
    }
    pub(crate) fn rotate_draft_kv(&self, layer: usize, x: u64, m: usize) -> Result<()> {
        let c = self.cache[layer].as_ref().ok_or("DFly 공유 KV 누락")?;
        self.k.rotate_kv(x, c.kv_sign, m)
    }
    /// 층 KV 캐시 `(주소, FP16 스케일 주소 또는 0, 저장 모드 0=INT8/3=FP32)`.
    pub(crate) fn layer_kv(&self, layer: usize) -> Option<(u64, u64, i32)> {
        self.cache.get(layer).and_then(|c| c.as_ref()).map(|c| {
            let (mode, sc) = c.kv_mode_scales();
            (c.kv.as_raw(), sc, mode)
        })
    }
    fn dfly_sel_slot(&self, w: &Hy41IndexerWeights) -> Option<usize> {
        DFLY_TARGET_KV_LAYERS.iter().position(|&l| {
            self.w
                .layers
                .get(l)
                .and_then(|x| x.attn.indexer.as_ref())
                .is_some_and(|x| std::ptr::eq(x, w))
        })
    }
    /// DFly 드래프트 `k`행 sparse 선택: 타깃층 `d`의 앵커 직전 행(`anchor_pos-1`) 선택을 `k`행에 브로드캐스트한 주소.
    pub(crate) fn dfly_sel_rows(&self, d: usize, k: usize, anchor_pos: usize) -> Result<u64> {
        let n = DFLY_TARGET_KV_LAYERS.len();
        if d >= n || k > ROWS {
            return Err(format!("DFly sel 범위 오류: d={d} k={k}"));
        }
        let (s0, m) = self.dfly_sel_span.get()[d];
        let row = anchor_pos
            .checked_sub(1 + s0)
            .filter(|&r| r < m)
            .ok_or_else(|| format!("DFly sel 스냅샷 불일치: L{d} a={anchor_pos} span={s0}+{m}"))?;
        let src = self.dfly_sel.as_raw() + ((d * ROWS + row) * 512 * 4) as u64;
        let rows = self.dfly_sel.as_raw() + (n * ROWS * 512 * 4) as u64;
        for r in 0..k {
            self.copy(rows + (r * 512 * 4) as u64, src, 512)?;
        }
        Ok(rows)
    }
    /// MLA 모듈의 이름 지정 커널(DFly 보조 원소 커널).
    pub(crate) fn launch_mla_named(
        &self,
        name: &str,
        gx: usize,
        gy: usize,
        block: u32,
        p: &mut [*mut c_void],
    ) -> Result<()> {
        self.k.raw(&self.k.mla, name, gx, gy, block, p)
    }
    pub(crate) fn launch_id(
        &self,
        id: KernelId,
        gx: usize,
        gy: usize,
        block: u32,
        p: &mut [*mut c_void],
    ) -> Result<()> {
        self.k.launch(id, gx, gy, block, p)
    }
    fn swiglu(
        &self,
        g: &Hy41Linear,
        u: &Hy41Linear,
        d: &Hy41Linear,
        m: usize,
        n: usize,
    ) -> Result<()> {
        let (x, gate, up) = (self.x.as_raw(), self.gate.as_raw(), self.out.as_raw());
        if m == 1 && n % 128 == 0 && self.k.splitk_ctas > 0 {
            if let (Hy41Linear::Plain8 { binding: a, .. }, Hy41Linear::Plain8 { binding: b, .. }) = (g, u) {
                if a.sign_in == b.sign_in && a.rot_in == b.rot_in
                    && [a, b].iter().all(|p| {
                        p.n as usize == n && p.k as usize == D && p.unit == 1.0 && p.rot_out == 128
                    })
                {
                    let k = &self.k;
                    k.fit.quant_a8_b128_f32(
                        &k.st, x, a.sign_in, k.a.as_raw(), k.scale, k.sum, 1, a.k, a.rot_in,
                    )?;
                    k.plain8_gemv(a, Some(b), k.a.as_raw(), k.scale, k.sum, gate, 1)?;
                    return k.exec_linear(d, gate, self.shared.as_raw(), m, D, n);
                }
            }
        }
        self.k.exec_linear(g, x, gate, m, n, D)?;
        self.k.exec_linear(u, x, up, m, n, D)?;
        self.k.launch(
            Hy41SwigluClamped,
            (n * m).div_ceil(256),
            1,
            256,
            args![gate, up, gate, (m * n) as i32, 0f32],
        )?;
        self.k.exec_linear(d, gate, self.shared.as_raw(), m, D, n)
    }
    pub fn run_l0_dense_mlp(&mut self, m: usize) -> Result<()> {
        self.check(m)?;
        let l = &self.w.layers[0];
        let Hy41LayerMlp::Dense(w) = &l.mlp else {
            return Err("L0 Dense 누락".into());
        };
        if self.use_graph && m <= GRAPH_MAX_M && !self.profile_sync {
            if self.g_l0_mlp[m - 1].is_none() {
                self.k.st.begin_capture(StreamCaptureMode::Relaxed).map_err(err)?;
                let r = (|| -> Result<()> {
                    self.pre(&l.hc_mlp, &l.post_attention_layernorm, m)?;
                    self.swiglu(&w.gate_proj, &w.up_proj, &w.down_proj, m, 13824)?;
                    self.post(self.shared.as_raw(), 0, &w.post_fc2_norm, m)
                })();
                let g = self.k.st.end_capture().map_err(err)?;
                r?;
                self.g_l0_mlp[m - 1] = Some(g.instantiate(0).map_err(err)?);
            }
            return self.g_l0_mlp[m - 1].as_ref().unwrap().launch(&self.k.st).map_err(err);
        }
        self.pre(&l.hc_mlp, &l.post_attention_layernorm, m)?;
        let t_mlp = Instant::now();
        self.swiglu(&w.gate_proj, &w.up_proj, &w.down_proj, m, 13824)?;
        self.profile_sync()?;
        self.profile.borrow_mut().shared_mlp_ms += t_mlp.elapsed().as_secs_f64() * 1e3;
        self.post(self.shared.as_raw(), 0, &w.post_fc2_norm, m)
    }
    /// 라우터는 전체 D차원을 읽는다. 전문가에게만 1536차원 입력을 전달한다.
    pub fn run_shared_and_router(&mut self, layer_idx: usize, m: usize) -> Result<Hy41Routing> {
        self.check(m)?;
        let l = self.w.layers.get(layer_idx).ok_or("Hy41 층 범위 오류")?;
        let Hy41LayerMlp::Moe(w) = &l.mlp else {
            return Err("MoE 층만 지원".into());
        };
        self.pre(&l.hc_mlp, &l.post_attention_layernorm, m)?;
        let (x, logits, ids, weights) = (
            self.x.as_raw(),
            self.router.as_raw(),
            self.ids.as_raw(),
            self.weights.as_raw(),
        );
        let t_router = Instant::now();
        self.k.exec_linear(
            &w.routed_expert_down_proj,
            x,
            self.routed.as_raw(),
            m,
            1536,
            D,
        )?;
        self.k
            .project(&w.router.gate_weight, x, logits, m, 512, D)?;
        let bias = f32_param(&w.router.e_score_correction_bias, 512)?;
        self.k.launch(
            Hy41RouterTopk16,
            m,
            1,
            512,
            args![logits, bias, ids, weights, 0u64, 0f32],
        )?;
        self.profile_sync()?;
        self.profile.borrow_mut().router_down_up_ms += t_router.elapsed().as_secs_f64() * 1e3;
        let s = &w.shared_experts;
        let t_shared = Instant::now();
        self.swiglu(&s.gate_proj, &s.up_proj, &s.down_proj, m, 1536)?;
        self.profile_sync()?;
        self.profile.borrow_mut().shared_mlp_ms += t_shared.elapsed().as_secs_f64() * 1e3;
        Ok(Hy41Routing {
            routed_in: self.routed.as_raw(),
            top_ids: ids,
            top_w: weights,
            shared: self.shared.as_raw(),
            post_w: self.post.as_raw(),
        })
    }
    /// FP32 [M,120832] 로짓 디바이스 주소를 반환한다. 잔차 스트림은 보존한다.
    pub fn run_head(&mut self, m: usize) -> Result<u64> {
        self.check(m)?;
        let h = &self.w.hc_head;
        let f = f32_param(&h.hc_head_fn, 4 * 4 * D)?;
        let b = f32_param(&h.hc_head_base, 4)?;
        let s = f32_param(&h.hc_head_scale, 1)?;
        let x = self.x.as_raw();
        let t_norm = Instant::now();
        let norm = &self.w.final_norm;
        let bf = Kernels::norm_dtype(norm, D)?;
        let dots = self.k.splitk_ws.as_raw();
        if self.use_graph && m <= GRAPH_MAX_M && !self.profile_sync {
            if self.g_head[m - 1].is_none() {
                self.k.st.begin_capture(StreamCaptureMode::Relaxed).map_err(err)?;
                let r = (|| -> Result<()> {
                    self.k.raw(&self.k.mla, "hy41_ihc_dot_kernel", 5, m, 1024, args![self.streams(), f, dots])?;
                    self.k.launch(Hy41IhcHeadCollapse, m, 1, 1024, args![self.streams(), dots, b, s, x, norm.ptr, bf])?;
                    self.k.exec_linear(&self.w.lm_head, x, self.logits.as_raw(), m, VOCAB, D)?;
                    Ok(())
                })();
                let g = self.k.st.end_capture().map_err(err)?;
                r?;
                self.g_head[m - 1] = Some(g.instantiate(0).map_err(err)?);
            }
            self.g_head[m - 1].as_ref().unwrap().launch(&self.k.st).map_err(err)?;
            return Ok(self.logits.as_raw());
        }
        self.k.raw(
            &self.k.mla,
            "hy41_ihc_dot_kernel",
            5,
            m,
            1024,
            args![self.streams(), f, dots],
        )?;
        self.k.launch(
            Hy41IhcHeadCollapse,
            m,
            1,
            1024,
            args![self.streams(), dots, b, s, x, norm.ptr, bf],
        )?;
        self.profile_sync()?;
        self.profile.borrow_mut().ihc_norm_ms += t_norm.elapsed().as_secs_f64() * 1e3;
        let t_head = Instant::now();
        self.k
            .exec_linear(&self.w.lm_head, x, self.logits.as_raw(), m, VOCAB, D)?;
        self.profile_sync()?;
        self.profile.borrow_mut().lm_head_ms += t_head.elapsed().as_secs_f64() * 1e3;
        Ok(self.logits.as_raw())
    }
}

/// MoE 층 전반부 결과(호스트): Top-16 ID·가중치와 A8 입력.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct MoeRoute {
    ids: Vec<u32>,
    weights: Vec<f32>,
    x: Vec<i8>,
    scales: Vec<f32>,
    sums: Vec<i32>,
}

/// 대배치 프리필 그룹별 층간 상태(iHC 스트림·post 계수·공유 출력·A8 사본).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct PrefillState<'d> {
    groups: usize,
    /// 16행 그룹 기준으로 패딩한 청크 행 수(`groups * ROWS`).
    rows: usize,
    streams: DeviceBuf<'d>,
    post: DeviceBuf<'d>,
    shared: DeviceBuf<'d>,
    a8: DeviceBuf<'d>,
    /// 그룹별 라우팅 D2H 착지 핀 버퍼(층당 1회 동기화).
    pin: PinnedBuf<'d>,
}

/// `m`행 라우팅 D2H 바이트(ids·weights `[m,16]` + A8 `[m,1536]` + scale·sum `[m,12]`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const fn route_bytes(m: usize) -> usize {
    m * (16 * 4 * 2 + HY41_INTER + HY41_A8_BLOCKS * 8)
}

/// GPU도 decode_route와 동일하게 [ID, 가중치, A8, 스케일, 합] 순으로 기록한다.
/// 행당 헤더가 128바이트이므로 A8 벡터는 모든 M에서 16바이트 정렬이다.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn route_a8(base: u64, m: usize) -> [u64; 3] {
    let x = base + (m * 2 * 16 * 4) as u64;
    let sc = x + (m * HY41_INTER) as u64;
    [x, sc, sc + (m * HY41_A8_BLOCKS * 4) as u64]
}

/// 청크 연속 라우팅 레이아웃 `[ids, weights, x, scales, sums]`의 5개 베이스 주소.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn route_chunk_bases(base: u64, rows: usize) -> [u64; 5] {
    let ids = base;
    let weights = ids + (rows * 16 * 4) as u64;
    let x = weights + (rows * 16 * 4) as u64;
    let sc = x + (rows * HY41_INTER) as u64;
    let su = sc + (rows * HY41_A8_BLOCKS * 4) as u64;
    [ids, weights, x, sc, su]
}

/// 청크 연속 레이아웃의 `row0..row0+m` 행을 [`MoeRoute`]로 해석한다.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn decode_route_chunk(raw: &[u8], row0: usize, m: usize, rows: usize, layer: usize) -> Result<MoeRoute> {
    let nblk = m * HY41_A8_BLOCKS;
    let ids_off = row0 * 16 * 4;
    let w_off = rows * 16 * 4 + row0 * 16 * 4;
    let a_off = rows * 16 * 4 * 2 + row0 * HY41_INTER;
    let sc_off = rows * 16 * 4 * 2 + rows * HY41_INTER + row0 * HY41_A8_BLOCKS * 4;
    let su_off = sc_off + rows * HY41_A8_BLOCKS * 4;
    let ids: Vec<u32> = raw[ids_off..ids_off + m * 16 * 4]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if ids.iter().any(|&id| id as usize >= HY41_NUM_EXPERTS) {
        return Err(format!("Hy41 L{layer} 라우터 ID 범위 오류"));
    }
    Ok(MoeRoute {
        ids,
        weights: fp32(&raw[w_off..w_off + m * 16 * 4]),
        x: raw[a_off..a_off + m * HY41_INTER].iter().map(|&b| b as i8).collect(),
        scales: fp32(&raw[sc_off..sc_off + nblk * 4]),
        sums: raw[su_off..su_off + nblk * 4]
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    })
}

/// 핀 버퍼에 착지한 라우팅 바이트(`route_bytes(m)`)를 [`MoeRoute`]로 해석한다.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn decode_route(raw: &[u8], m: usize, layer: usize) -> Result<MoeRoute> {
    let nblk = m * HY41_A8_BLOCKS;
    let (ids_raw, rest) = raw.split_at(m * 16 * 4);
    let (w_raw, rest) = rest.split_at(m * 16 * 4);
    let (a_raw, rest) = rest.split_at(m * HY41_INTER);
    let (sc_raw, su_raw) = rest.split_at(nblk * 4);
    let ids: Vec<u32> = ids_raw
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if ids.iter().any(|&id| id as usize >= HY41_NUM_EXPERTS) {
        return Err(format!("Hy41 L{layer} 라우터 ID 범위 오류"));
    }
    Ok(MoeRoute {
        ids,
        weights: fp32(w_raw),
        x: a_raw.iter().map(|&b| b as i8).collect(),
        scales: fp32(sc_raw),
        sums: su_raw[..nblk * 4]
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    })
}

/// `HY41_PREFILL_CHUNK`(16..=8192, 16 배수 내림): 대배치 프리필 청크. 16이면 기존 경로.
/// 미지정 기본값은 [`crate::hy41_hw_profile`] 권장값(20 GiB 이상 8192, 미만 4096, 프로필 없으면 512).
pub fn hy41_prefill_chunk() -> usize {
    hy41_prefill_chunk_with(crate::hy41_hw_profile::default_prefill_chunk())
}

/// 프롬프트 `n`토큰 프리필의 재사용 체크포인트: 프리필 청크 경계(`g` 배수) 중 `n`보다 작은 마지막 위치
/// `⌊(n-1)/g⌋·g`(0이면 없음). 경계에서만 재개해야 재개 구간의 청크 구성(MoE 전문가 묶음·CPU/GPU 분류·
/// 합산 순서)이 초기화 후 전량 프리필과 같아 출력이 비트 동일하다(S36 실측: 512 정렬은 cos 0.9971).
/// `n`보다 항상 작아 같은 프롬프트를 다시 보내도 최소 1토큰을 프리필해 로짓을 얻는다.
pub fn reuse_checkpoint_for(n: usize, g: usize) -> Option<usize> {
    let g = g.max(1);
    Some(n.saturating_sub(1) / g * g).filter(|&c| c > 0)
}

/// 재개 위치 판정: 체크포인트 `c`가 있고 `c < 새 프롬프트 길이`이며 히스토리와 새 프롬프트가 `c`까지
/// 같으면 `c`, 아니면 None(초기화 후 전량 프리필).
pub fn reuse_resume_point(ckpt: Option<usize>, history: &[u32], prompt: &[u32]) -> Option<usize> {
    let c = ckpt?;
    (c > 0 && c < prompt.len() && c <= history.len() && history[..c] == prompt[..c]).then_some(c)
}

/// [`hy41_prefill_chunk`]의 env 우선 규칙을 `default`에 적용한다.
pub fn hy41_prefill_chunk_with(default: usize) -> usize {
    std::env::var("HY41_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
        .clamp(ROWS, 8192)
        / ROWS
        * ROWS
}

/// 42층 실모델 하이브리드 추론 실행기.
/// 코어는 GPU 아레나에, 라우티드 전문가는 GPU Hot-LRU + CPU AVX2 오버랩으로 실행한다.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub struct Hy41E2eExecutor<'w, 'd> {
    driver: &'d CudaDriver,
    pack: Fitq2Pack,
    index: Hy41HostExpertIndex,
    exec: Hy41Exec<'w, 'd>,
    cache: Hy41ExpertCache<'d>,
    route_ready: crate::driver::CudaEvent<'d>,
    a8_scratch: DeviceBuf<'d>,
    /// 층별 라우터·A8 D2H 핀 버퍼(ids|weights|a8|scales|sums). 페이지드 Vec D2H 5회의 동기 스테이징 제거.
    route_pin: PinnedBuf<'d>,
    sign_in_dev: Vec<DeviceBuf<'d>>,
    kv_init_s: f64,
    pos: usize,
    cap: usize,
    budget_bytes: usize,
    budget_requested: usize,
    slot_bytes: usize,
    slot_capacity: usize,
    max_supported_code: u32,
    dfly: crate::hy41_dfly::Hy41Dfly<'d>,
    dfly_load_s: f64,
    engram: Option<crate::hy41_engram::Hy41EngramRuntime<'d>>,
    token_history: Vec<u32>,
    pending_verify_tokens: Vec<u32>,
    heatmap_path: Option<String>,
    /// Hot 선적재 히트맵 경로([`hy41_hot_preload_path`]).
    hot_preload: Option<std::path::PathBuf>,
    routing_counts: Vec<[u64; HY41_NUM_EXPERTS]>,
    routing_tokens: u64,
    /// Cache-Aware Routing 선택 편향 δ(`HY41_CACHE_BIAS`, 0.0..=0.1, 기본 0 = 기존과 비트 동일).
    cache_bias: f32,
    prefill_cache_bias: Option<f32>,
    max_cold_rank: usize,
    /// 프리폴트로 RAM에 고정한 샤드 바이트(고속 슬랩 실여유 계산용, 저-RAM 모드 0).
    prefault_bytes: u64,
    /// 호스트 RAM 계층(고속 슬랩·Tier 2) 초기화 요약.
    host_report: String,
    /// 대배치 프리필 그룹 상태(지연 할당).
    pf: Option<PrefillState<'d>>,
    /// 생성 시 스크래치(`pf_reserve`)를 예약한 프리필 청크 행 수. 실행 중 청크는 이 값을 넘지 않는다(OOM 방지).
    pf_chunk: usize,
    /// 대배치 프리필 누적 단계 시간 `[attn_route, moe, combine]` 초(구간 차분으로 벤치가 읽는다).
    pf_phase_s: [f64; 3],
    /// 프리필 선행 H2D 후보 순서: 층별 히트맵 빈도 내림차순, 이어서 나머지 ID 오름차순.
    pf_order: Vec<Vec<u16>>,
    /// `(층, 전문가)`별 미스 해석 결과 메모(`층 × 512 + id`). `part_bytes` 문자열 해시 조회 8회/전문가를
    /// 풀 시작 전 임계경로에서 제거한다. 슬라이스는 실행기 수명 동안 해제되지 않는 pack mmap을 가리킨다.
    expert_memo: Vec<Option<Expert<'static>>>,
    /// `M<=GRAPH_MAX_M` MoE 고정 구간 CUDA Graph 캐시(route / shared는 [`graph_idx`] 색인, combine은 층별 `(M, 출력 주소)`).
    g_moe_route: Vec<Option<(u32, u64, CudaGraphExec<'d>)>>,
    g_combine: Vec<Vec<(usize, u64, CudaGraphExec<'d>)>>,
    /// 멀티턴 프리픽스 재사용(`HY41_PREFIX_REUSE`, 기본 켬, `0`이면 매 요청 초기화).
    prefix_reuse: bool,
    /// 직전 프리필이 확정한 재사용 체크포인트(512 배수 위치, SWA 링 VRAM 스냅샷과 짝).
    reuse_ckpt: Option<usize>,
}

/// `HY41_KV_DTYPE` 파싱: 기본 `int8`(DSA `kv_mode=0`), `fp32`(`kv_mode=3`) 폴백. 그 외 값은 오류.
pub fn hy41_kv_int8_from_env() -> Result<bool> {
    match std::env::var("HY41_KV_DTYPE")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "int8" => Ok(true),
        "fp32" => Ok(false),
        other => Err(format!("HY41_KV_DTYPE 지원값 int8|fp32, 입력={other}")),
    }
}

/// `HY41_CACHE_BIAS` 파싱: 비었거나 오류면 0, 범위 밖은 0.0..=0.1로 고정한다.
pub fn hy41_cache_bias_from_env() -> f32 {
    std::env::var("HY41_CACHE_BIAS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map_or(0.0, |v| v.clamp(0.0, 0.1))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl<'w, 'd> Hy41E2eExecutor<'w, 'd> {
    /// 전체 샤드 `00..=22`, 코어 가중치, 호스트 전문가 인덱스, GPU Hot-LRU 캐시를 초기화한다.
    /// `vram_budget_bytes`는 전문가 슬롯 전용 VRAM 예산, `threshold`는 승격 최소 관측 횟수다.
    pub fn new(
        driver: &'d CudaDriver,
        w: &'w Hy41CoreWeights<'d>,
        model_dir: &std::path::Path,
        cap: usize,
        vram_budget_bytes: usize,
        threshold: u32,
    ) -> Result<Self> {
        // 하드웨어 프로필(1회 탐지·배너): 스레드·split-K·여유·프리필 청크 기본값의 단일 출처.
        let hw = crate::hy41_hw_profile::init(driver, model_dir);
        let pack = Fitq2Pack::open_matching(model_dir, |m| hy41_shards(m, true)).map_err(err)?;
        eprintln!("[hy41] 코어 {:?}, 전문가·DFly 포함 {:?}, 코어 VRAM {} B",
            w.pack().opened_shards(), pack.opened_shards(), w.total_vram_bytes());
        // RAM 정책(`HY41_RAM_BUDGET_GIB=auto|<GiB>`): 샤드 전량 + 16 GiB가 들어가면 기존 전량 상주,
        // 아니면 저-RAM Tier 2(프리폴트 끔, Warm RAM + Cold Tail O_DIRECT).
        let shard_bytes = pack.opened_bytes();
        let ram = RamPolicy::from_env(shard_bytes);
        let mut prefault_bytes = 0u64;
        // 전문가 mmap(MADV_RANDOM)은 첫 접근이 4KB마다 폴트 → 로드 시 페이지 테이블을 선채움(`HY41_PREFAULT=0`이면 끔).
        if ram == RamPolicy::Full && std::env::var("HY41_PREFAULT").ok().as_deref() != Some("0") {
            let t = Instant::now();
            prefault_bytes = pack.populate_read();
            eprintln!(
                "[hy41] prefault: {:.1} GiB {:.2}s",
                prefault_bytes as f64 / 1073741824.0,
                t.elapsed().as_secs_f64()
            );
        }
        if let RamPolicy::Budget(b) = ram {
            eprintln!(
                "[hy41] ram-budget: {:.1} GiB < 샤드 {:.1} GiB → Tier 2 O_DIRECT(프리폴트 끔)",
                b as f64 / 1073741824.0,
                shard_bytes as f64 / 1073741824.0
            );
        }
        let index = Hy41HostExpertIndex::from_manifest(pack.manifest())?;
        if index.layers().len() != HY41_NUM_LAYERS - 1 {
            return Err(format!(
                "Hy41 E2E 전문가 층 수 오류: {}",
                index.layers().len()
            ));
        }
        for layer in 1..HY41_NUM_LAYERS {
            let table = index
                .layer(layer)
                .ok_or_else(|| format!("Hy41 전문가 테이블 누락: L{layer}"))?;
            for e in 0..table.num_experts {
                let d = &table.down[e];
                let g = &table.gate_up[e];
                if d.n != HY41_INTER as u32
                    || d.k != HY41_INTER as u32
                    || g.n != D as u32
                    || g.k != HY41_INTER as u32
                {
                    return Err(format!(
                        "Hy41 전문가 형상 오류 L{layer}E{e}: down[{},{}] gate_up[{},{}]",
                        d.n, d.k, g.n, g.k
                    ));
                }
                if !(5..=13).contains(&d.code_id) || !(5..=13).contains(&g.code_id) {
                    return Err(format!(
                        "Hy41 전문가 코덱 오류 L{layer}E{e}: down={} gate_up={} (지원 5..=13)",
                        d.code_id, g.code_id
                    ));
                }
            }
        }
        const MAX_CODE: u32 = 13;
        // 실측 전문가 바이트 히스토그램(정확 다단 티어 + 실측 최대 슬롯 크기).
        let mut size_hist = std::collections::BTreeMap::<usize, usize>::new();
        for layer in 1..HY41_NUM_LAYERS {
            let table = index.layer(layer).ok_or("Hy41 전문가 테이블 누락")?;
            for e in 0..table.num_experts {
                let b = [&table.gate_up[e], &table.down[e]].iter().map(|p| {
                    (p.streams_range.len + p.s_row_range.len + p.out_signs_range.len + p.sign_in_range.len) as usize
                }).sum();
                *size_hist.entry(b).or_insert(0) += 1;
            }
        }
        let size_hist: Vec<(usize, usize)> = size_hist.into_iter().collect();
        let kv_int8 = hy41_kv_int8_from_env()?;
        let mut exec = Hy41Exec::new(driver, w, cap)?;
        exec.set_kv_int8(kv_int8);
        exec.set_kv_b_bf16(true);
        let budget_requested = vram_budget_bytes;
        // 전문가 슬롯 외의 42층 kv_b(fq5 또는 BF16)/cache + 내장 DFly2.1 아레나 + 1 GiB 안전 여유를
        // 먼저 예약해 24 GB 카드에서도 OOM을 막는다.
        let kv_bytes: usize = w
            .layers
            .iter()
            .map(|l| {
                let heads = if l.is_dsa { 32 } else { 64 };
                let kv_b = if kvb_fq(&pack, l.attn.kv_b_proj.tensor_name()) {
                    kvb_fq_bytes(heads * 448)
                } else { heads * 448 * 512 * 2 };
                let kv = if l.is_dsa && kv_int8 {
                    (576 + 18 * 2) * cap
                } else {
                    4 * 576 * if l.is_dsa { cap } else { 512 }
                };
                let pools = if l.is_dsa {
                    (ROWS + 3) * 128 * 4 * 2 + cap.div_ceil(4) * 128 * 4
                } else {
                    0
                };
                kv_b + kv + pools
            })
            .sum();
        let dfly_arena_bytes = crate::hy41_dfly::dfly_arena_bytes_for_env(&pack)?;
        let dfly_reserve = dfly_arena_bytes.saturating_add(64 * 1024 * 1024);
        let (free_before, _) = driver.mem_get_info().map_err(err)?;
        // 로드 후 지연 할당(프리필 버퍼·cuBLAS 작업공간·CUDA Graph·wide) 여유: `HY41_VRAM_SAFETY_MIB`
        // 우선, 없으면 VRAM × 3/128(24 GiB → 576 MiB, 프로필과 같은 규칙).
        let safety_mib = crate::hy41_hw_profile::resolve_safety_mib(hw.hw.vram_total);
        // `HY41_EXACT_TIERS`(기본 8, 0=구 3단 코덱 티어): 실측 크기 분포 DP 티어로 패딩 낭비 회수.
        let exact_tiers = std::env::var("HY41_EXACT_TIERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(8);
        let slot_bytes = if exact_tiers > 0 {
            size_hist.last().map_or(0, |h| h.0)
        } else {
            hy41_expert_slot_bytes(MAX_CODE)?
        };
        // 지연 할당 여유에는 이미 프리필 링·메타데이터가 포함된다. 이중 차감해
        // 디코드 상주 슬롯이 줄지 않도록, 실제 필요량을 여유의 하한으로 적용한다.
        let rows = hy41_prefill_chunk();
        // wide 스크래치는 어텐션 타일(`HY41_PF_WIDE`, 최대 512행) 고정이며 MoE 청크와 분리한다.
        let wide_rows = hy41_pf_wide().min(rows.div_ceil(ROWS) * ROWS);
        let wide_reserve = if wide_rows > ROWS { exec.wide_bytes_for(wide_rows)? } else { 0 };
        let pf_reserve = if rows > ROWS {
            let state = rows * (4 * D * 4 + 4 * 4 + D * 4) + rows / ROWS * route_bytes(ROWS);
            state + crate::hy41_expert_cache::pf_device_bytes(rows, slot_bytes)
        } else {
            0
        };
        // 지연 할당(wide·프리필 상태·PCIe 링)은 실제 필요량을 전부 예약하고, 그 위에 안전
        // 여유를 더해 프리필 후에도 free ≥ safety_mib를 유지한다(청크 8K에서도 OOM 방지).
        // 멀티턴 프리픽스 재사용의 SWA 링 스냅샷(30층 × 1.18 MB = 33.75 MiB, 호스트 RAM 0 B)도 먼저 예약한다.
        let prefix_reuse = !std::env::var("HY41_PREFIX_REUSE").is_ok_and(|v| v.trim() == "0");
        let snap_reserve = if prefix_reuse { exec.ring_snapshot_bytes() } else { 0 };
        let reserve = kv_bytes
            .saturating_add(dfly_reserve)
            .saturating_add(wide_reserve)
            .saturating_add(pf_reserve)
            .saturating_add(snap_reserve)
            .saturating_add(safety_mib << 20);
        let safe_budget = (free_before as usize).saturating_sub(reserve);
        let vram_budget_bytes = vram_budget_bytes.min(safe_budget);
        let mut cache = if exact_tiers > 0 {
            Hy41ExpertCache::new_exact(driver, vram_budget_bytes, &size_hist, exact_tiers, threshold)?
        } else {
            Hy41ExpertCache::new(driver, vram_budget_bytes, MAX_CODE, threshold)?
        };
        if let RamPolicy::Budget(b) = ram {
            // 예산 중 고정 오버헤드(핀 스테이징·아레나·부호 캐시·런타임 힙) 3 GiB를 뺀 나머지가 Warm RAM.
            let warm = b.saturating_sub(3 << 30);
            let reader = pack.direct_reader().map_err(err)?;
            cache.enable_tier2(Tier2Store::new(reader, b, warm, slot_bytes)?);
        }
        let slot_capacity = cache.total_capacity();
        let a8_scratch = driver.mem_alloc(route_bytes(ROWS)).map_err(err)?;
        let sign_len = ((HY41_INTER + 31) / 32) * 4;
        let mut sign_in_dev = Vec::with_capacity(HY41_NUM_LAYERS - 1);
        for layer in 1..HY41_NUM_LAYERS {
            let table = index
                .layer(layer)
                .ok_or_else(|| format!("Hy41 전문가 테이블 누락: L{layer}"))?;
            let bits = pack
                .part_bytes(&table.gate_up_sign_in.name, "bits")
                .map_err(err)?;
            if bits.len() != sign_len || bits.len() as u64 != table.gate_up_sign_in.range.len {
                return Err(format!(
                    "Hy41 L{layer} gate_up 공용 sign_in 길이 오류: {} != {}",
                    bits.len(),
                    sign_len
                ));
            }
            let buf = driver.mem_alloc(bits.len()).map_err(err)?;
            buf.copy_from_host(bits, exec.stream()).map_err(err)?;
            sign_in_dev.push(buf);
        }
        exec.stream().synchronize().map_err(err)?;
        let t_dfly = Instant::now();
        let dfly = crate::hy41_dfly::Hy41Dfly::new(driver, &pack, exec.stream())?;
        let dfly_load_s = t_dfly.elapsed().as_secs_f64();
        let t_kv = Instant::now();
        exec.prewarm_kv_caches(crate::hy41_cpu_avx2::default_thread_count())?;
        if prefix_reuse {
            exec.alloc_ring_snapshot()?;
        }
        let kv_init_s = t_kv.elapsed().as_secs_f64();
        let engram = crate::hy41_engram::Hy41EngramRuntime::try_new(
            driver,
            exec.stream(),
            w,
            pack.manifest(),
            model_dir,
        )?;
        let heatmap_path = std::env::var("HY41_DUMP_HEATMAP")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let routing_counts = if heatmap_path.is_some() {
            vec![[0u64; HY41_NUM_EXPERTS]; HY41_NUM_LAYERS - 1]
        } else {
            Vec::new()
        };
        let mut executor = Self {
            driver,
            pack,
            index,
            exec,
            cache,
            route_ready: driver.event_create(0x2).map_err(err)?,
            a8_scratch,
            route_pin: driver
                .mem_host_alloc(route_bytes(ROWS))
                .map_err(err)?,
            sign_in_dev,
            kv_init_s,
            pos: 0,
            cap,
            budget_bytes: vram_budget_bytes,
            budget_requested,
            slot_bytes,
            slot_capacity,
            max_supported_code: MAX_CODE,
            dfly,
            dfly_load_s,
            engram,
            token_history: Vec::with_capacity(cap.min(4096)),
            pending_verify_tokens: Vec::with_capacity(ROWS),
            heatmap_path,
            hot_preload: hy41_hot_preload_path(model_dir),
            routing_counts,
            routing_tokens: 0,
            cache_bias: hy41_cache_bias_from_env(),
            prefill_cache_bias: std::env::var("HY41_PREFILL_CACHE_BIAS")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(0.0, 100.0)),
            max_cold_rank: std::env::var("HY41_MAX_COLD_RANK")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map_or(16, |v| v.min(16)),
            prefault_bytes,
            host_report: String::new(),
            pf: None,
            pf_chunk: rows,
            pf_phase_s: [0.0; 3],
            pf_order: Vec::new(),
            expert_memo: vec![None; HY41_NUM_LAYERS * HY41_NUM_EXPERTS],
            g_moe_route: (0..graph_idx(HY41_NUM_LAYERS, 1, false)).map(|_| None).collect(),
            g_combine: (0..HY41_NUM_LAYERS).map(|_| Vec::new()).collect(),
            prefix_reuse,
            reuse_ckpt: None,
        };
        executor.preload_hot();
        // 선행 H2D 후보 순서: 층별 히트맵 빈도 내림차순, 이어서 나머지 ID 오름차순(층마다 512개 전부).
        let mut order = vec![Vec::with_capacity(HY41_NUM_EXPERTS); HY41_NUM_LAYERS];
        for (l, i) in executor.heatmap_ranked().unwrap_or_default() {
            if l < HY41_NUM_LAYERS && i < HY41_NUM_EXPERTS {
                order[l].push(i as u16);
            }
        }
        for ids in &mut order {
            let mut seen = [false; HY41_NUM_EXPERTS];
            ids.retain(|&i| !std::mem::replace(&mut seen[i as usize], true));
            ids.extend((0..HY41_NUM_EXPERTS as u16).filter(|&i| !seen[i as usize]));
        }
        executor.pf_order = order;
        executor.setup_host_tiers()?;
        Ok(executor)
    }

    /// `HY41_HOT_PRELOAD` 히트맵 JSON의 상위 빈도 전문가를 빈 GPU Hot-LRU 슬롯에
    /// 동기 선적재한다(교체 유발 없음, 전체 슬롯 용량의 90% 까지).
    /// 히트맵([`hy41_hot_preload_path`]) → (층, 전문가) 빈도 내림차순(동률: 층·ID 오름차순).
    fn heatmap_ranked(&self) -> Option<Vec<(usize, usize)>> {
        let path = self.hot_preload.as_deref()?;
        if !path.is_file() {
            eprintln!("[hy41] hot-preload: 파일 없음 {}", path.display());
            return None;
        }
        let doc: serde_json::Value = match std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[hy41] hot-preload: JSON 오류 {e}");
                return None;
            }
        };
        let mut cand: Vec<(usize, usize, u64)> = Vec::new();
        if let Some(layers) = doc.get("layers").and_then(|v| v.as_array()) {
            for layer_obj in layers {
                let layer = layer_obj
                    .get("layer")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let Some(counts) = layer_obj.get("counts").and_then(|v| v.as_array()) else {
                    continue;
                };
                for (id, c) in counts.iter().enumerate() {
                    let count = c.as_u64().unwrap_or(0);
                    if count > 0 {
                        cand.push((layer, id, count));
                    }
                }
            }
        }
        cand.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        let mut seen = std::collections::HashSet::new();
        Some(
            cand.into_iter()
                .map(|(l, i, _)| (l, i))
                .filter(|k| seen.insert(*k))
                .collect(),
        )
    }

    fn preload_hot(&mut self) {
        let Some(cand) = self.heatmap_ranked() else {
            return;
        };
        let t0 = Instant::now();
        let pct = std::env::var("HY41_HOT_PRELOAD_PCT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(90)
            .clamp(1, 100);
        let cap_limit = (self.cache.total_capacity() * pct / 100).max(1);
        // 1단계: 빈도 내림차순으로 티어별 실제 용량에 맞는 상위 cap_limit개를 먼저 확정한다.
        // (resolve는 매니페스트 슬라이스 참조만 하므로 mmap 페이지폴트 0, 전 41층 고르게 분포)
        let mut tier_free = self.cache.tier_free_counts();
        let mut selected: Vec<(usize, usize)> = Vec::with_capacity(cap_limit.min(cand.len()));
        for (layer, id) in cand {
            if selected.len() >= cap_limit {
                break;
            }
            let Some(table) = self.index.layer(layer) else {
                continue;
            };
            if id >= table.num_experts {
                continue;
            }
            let Ok(r) = table.resolve(&self.pack, id) else {
                continue;
            };
            let (Ok(gate_up), Ok(down)) =
                (Projection::try_from(r.gate_up), Projection::try_from(r.down))
            else {
                continue;
            };
            let ex = Expert { gate_up, down };
            let Some(ti) = self.cache.tier_index_for(ex) else {
                continue;
            };
            if tier_free.get(ti).copied().unwrap_or(0) == 0 {
                continue;
            }
            tier_free[ti] -= 1;
            selected.push((layer, id));
        }
        // 2단계: 확정된 집합만 (layer, id) 순으로 정렬해 순차 H2D로 적재한다.
        selected.sort_unstable();
        let mut loaded = 0usize;
        let mut per_layer = [0usize; HY41_NUM_LAYERS];
        for (layer, id) in selected {
            let Some(table) = self.index.layer(layer) else {
                continue;
            };
            let Ok(r) = table.resolve(&self.pack, id) else {
                continue;
            };
            let (Ok(gate_up), Ok(down)) =
                (Projection::try_from(r.gate_up), Projection::try_from(r.down))
            else {
                continue;
            };
            let ex = Expert { gate_up, down };
            if !self.cache.has_free_slot_for(ex) {
                continue;
            }
            // 저-RAM 모드: mmap을 건드리지 않고 O_DIRECT 복사본에서 업로드(페이지캐시 0 B).
            let ex = match self.cache.tier2_mut() {
                Some(t2) => match t2.read_one(ex) {
                    Ok(e) => e,
                    Err(_) => continue,
                },
                None => ex,
            };
            if self.cache.admit(layer as u16, id as u16, ex).is_ok() {
                loaded += 1;
                if layer < HY41_NUM_LAYERS {
                    per_layer[layer] += 1;
                }
            }
        }
        let active_layers = per_layer[1..].iter().filter(|&&c| c > 0).count();
        let min_l = per_layer[1..].iter().copied().min().unwrap_or(0);
        let max_l = per_layer[1..].iter().copied().max().unwrap_or(0);
        eprintln!(
            "[hy41] hot-preload: src={} loaded={} slots (pct={}%, layers={}/41 min={} max={}) in {:.2}s",
            self.hot_preload.as_deref().map_or_else(String::new, |p| p.display().to_string()),
            loaded,
            pct,
            active_layers,
            min_l,
            max_l,
            t0.elapsed().as_secs_f64()
        );
    }

    /// 호스트 RAM 계층 초기화: 저-RAM Tier 2 Warm 채우기(히트맵 GPU 다음 순위) + CPU 고속 포맷
    /// 슬랩(`HY41_CPU_FAST_FMT`) 생성 및 Warm 선변환(`HY41_CPU_FAST_PREWARM`, 기본 슬랩 용량).
    fn setup_host_tiers(&mut self) -> Result<()> {
        let gib = 1073741824.0;
        let ranked = self.heatmap_ranked().unwrap_or_default();
        let mut report = Vec::new();
        let mut t2_warm = 0usize;
        if self.cache.tier2().is_some() {
            let t = Instant::now();
            let mut items: Vec<((u16, u16), Expert<'_>)> = Vec::new();
            for &(layer, id) in &ranked {
                if self.cache.contains(layer as u16, id as u16) {
                    continue;
                }
                let Some(table) = self.index.layer(layer) else {
                    continue;
                };
                let Ok(r) = table.resolve(&self.pack, id) else {
                    continue;
                };
                if let (Ok(g), Ok(d)) = (Projection::try_from(r.gate_up), Projection::try_from(r.down)) {
                    items.push(((layer as u16, id as u16), Expert { gate_up: g, down: d }));
                }
            }
            let t2 = self.cache.tier2_mut().ok_or("Tier 2 누락")?;
            let n = t2.prefill(&items)?;
            t2_warm = n;
            let released = self.pack.release_page_cache();
            let t2 = self.cache.tier2().ok_or("Tier 2 누락")?;
            report.push(format!(
                "tier2 budget_gib={:.1} warm={} warm_gib={:.2}/{:.2} prefill_s={:.2} released_shards={released}",
                t2.budget as f64 / gib,
                n,
                t2.warm_bytes_used() as f64 / gib,
                t2.warm_capacity_bytes() as f64 / gib,
                t.elapsed().as_secs_f64()
            ));
        }
        // 슬랩 예산(1차 원리): MemAvailable은 프리폴트한 샤드 페이지를 회수 가능 캐시로 포함하므로
        // 반드시 남길 페이지만 정확히 한 번 뺀다. 남길 페이지 = 전문가 구간(비전문가 샤드 0·1은 GPU
        // 업로드 후 호스트 재접근이 없어 제외). 순증 = 선택 포맷 슬롯 - 후보 평균 원본 스트림(정확값).
        let release = self.cache.tier2().is_none()
            && std::env::var("HY41_CPU_FAST_RELEASE").ok().as_deref() != Some("0");
        // 층별 배포본은 코어와 전문가가 샤드를 공유한다. 전문가 페이지를 함께 버리지 않는다.
        let mut core_released = 0usize;
        if release {
            let expert_shards: std::collections::BTreeSet<_> = self.index.layers().iter()
                .flat_map(|l| l.gate_up.iter().chain(&l.down))
                .flat_map(|p| [Some(p.shard_idx), p.sign_in_shard]).flatten().collect();
            for i in self.exec.w.pack().opened_shards() {
                if !expert_shards.contains(&i) {
                    self.pack.release_shard_cache(i);
                    core_released += self.exec.w.pack().release_shard_cache(i) as usize;
                }
            }
        }
        let mut keep = 0u64;
        type Tensor = crate::hy41_cpu_avx2::Hy41Avx2Tensor;
        let mut cand: Vec<((u16, u16), Tensor, Tensor, u64)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let all = (1..HY41_NUM_LAYERS).flat_map(|l| (0..HY41_NUM_EXPERTS).map(move |e| (l, e)));
        for (rank, (layer, id)) in ranked.iter().copied().chain(all).enumerate() {
            if !seen.insert((layer, id)) {
                continue;
            }
            let Some(table) = self.index.layer(layer) else {
                continue;
            };
            let Ok(r) = table.resolve(&self.pack, id) else {
                continue;
            };
            let (Ok(g), Ok(d)) = (Projection::try_from(r.gate_up), Projection::try_from(r.down)) else {
                continue;
            };
            let s = (g.streams.len() + d.streams.len()) as u64;
            keep += s + (g.rows.len() + d.rows.len()) as u64;
            // 슬랩 후보: GPU 미상주 + 히트맵 순위(히트맵 밖은 후보 제외, Lazy가 담당).
            if rank < ranked.len() && !self.cache.contains(layer as u16, id as u16) {
                cand.push(((layer as u16, id as u16), g.cpu(2 * HY41_INTER), d.cpu(HY41_INTER), s));
            }
        }
        let keep = if self.prefault_bytes > 0 { keep.min(self.prefault_bytes) } else { 0 };
        let stream = if release && !cand.is_empty() {
            cand.iter().map(|c| c.3).sum::<u64>() as f64 / cand.len() as f64
        } else {
            0.0
        };
        // 슬롯 상한: 전량 RAM은 전 전문가(Lazy가 강등 전문가도 변환), 저-RAM은 Lazy 대상인 Warm 수.
        let max_slots = if self.cache.tier2().is_some() { t2_warm } else { (HY41_NUM_LAYERS - 1) * HY41_NUM_EXPERTS };
        let (fmt, bytes) = fast_config(keep, stream, max_slots.max(1));
        let explicit = std::env::var("HY41_CPU_FAST_GIB").ok().is_some_and(|v| !v.trim().is_empty());
        match FastSlab::new(fmt, bytes)? {
            Some(mut slab) => {
                let want = std::env::var("HY41_CPU_FAST_PREWARM")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(slab.capacity());
                // 저-RAM 모드의 Cold 전문가는 mmap을 건드리면 안 되므로 선변환은 전량 RAM 모드에서만.
                let items: Vec<_> = if self.cache.tier2().is_none() {
                    cand.iter().take(want.min(slab.capacity())).map(|c| (c.0, c.1, c.2)).collect()
                } else {
                    Vec::new()
                };
                // 명시 예산의 기존 2 GiB 여유를 실제 빈 RAM으로 확보할 때만 원본도 유지한다.
                // 강제 회수 설정과 저메모리 모드는 그대로 둔다. 디코드 승격 경로는 변경하지 않는다.
                let q5 = fmt == crate::hy41_fast_cache::FastFmt::Q5;
                let keep_pf = q5 && explicit && keep > 0 && hy41_prefill_chunk() > ROWS
                    && std::env::var_os("HY41_CPU_FAST_RELEASE").is_none()
                    && meminfo_bytes("MemFree").unwrap_or(0) >= bytes.saturating_add(2 << 30);
                let release_streams = release && !keep_pf;
                slab.set_release(release_streams);
                self.cache.pf_keep_streams = q5 && !release_streams;
                let threads = crate::hy41_cpu_avx2::default_thread_count();
                // 실측 RAM 가드(auto 예산만): 청크마다 `MemFree`(커널 회수 없이 쓸 수 있는 실여유)를 재고,
                // 직전 청크 실측 순증으로 다음 청크가 FAST_RESERVE를 침범하지 않게 자른다. MemAvailable은
                // 필요한 모델 페이지(s_row·부호·GPU 전문가 스트림)까지 회수 가능으로 세어, 그 기준으로 채우면
                // 커널이 그 페이지를 내쫓아 디코드 중 major fault가 난다(실측 majflt 628~742/tok).
                use ds_core::fitq2_pack::meminfo_bytes;
                let real_free = || meminfo_bytes("MemFree").unwrap_or(0) as i64;
                let reserve = crate::hy41_fast_cache::FAST_RESERVE as i64;
                let (mut n, mut per) = (0usize, slab.slot_len() as f64);
                while n < items.len() {
                    let f0 = real_free();
                    let room = ((f0 - reserve) as f64 / per.max(1.0)).floor().max(0.0) as usize;
                    let step = if explicit { items.len() - n } else { room.min(1024).min(items.len() - n) };
                    if step == 0 {
                        break;
                    }
                    let done = unsafe { slab.prewarm(&items[n..n + step], threads) };
                    n += step;
                    if done == 0 {
                        break;
                    }
                    per = ((f0 - real_free()) as f64 / done as f64).max(slab.slot_len() as f64 * 0.1);
                }
                if !explicit {
                    let room = ((real_free() - reserve) as f64 / slab.slot_len() as f64).max(0.0) as usize;
                    slab.limit(slab.assigned() + room);
                }
                let (avail_end, free_end) = (meminfo_bytes("MemAvailable").unwrap_or(0), real_free());
                let st = slab.stats;
                report.push(format!(
                    "cpu_fast fmt={} core_released={core_released} budget_gib={:.2} keep_gib={:.2} stream_mib={:.3} net_mib={:.3} release={release_streams} cand={} cap={} prewarm={} prewarm_s={:.2} lossy_pct={:.3} mem_avail_gib={:.2} real_free_gib={:.2}",
                    fmt.name(),
                    bytes as f64 / gib,
                    keep as f64 / gib,
                    stream / 1048576.0,
                    per / 1048576.0,
                    cand.len(),
                    slab.capacity(),
                    slab.len(),
                    st.prewarm_ns as f64 / 1e9,
                    st.lossy_groups as f64 * 100.0 / st.total_groups.max(1) as f64,
                    avail_end as f64 / gib,
                    free_end as f64 / gib
                ));
                let fetch = if release {
                    Some(crate::hy41_fast_cache::PromoteFetcher::new(
                        self.pack.direct_reader().map_err(err)?,
                        self.slot_bytes,
                    )?)
                } else {
                    None
                };
                self.cache.enable_fast(slab, fetch);
            }
            None => report.push(format!("cpu_fast fmt=off budget_gib={:.2}", bytes as f64 / gib)),
        }
        self.host_report = report.join(" | ");
        eprintln!("[hy41] host-tiers: {}", self.host_report);
        Ok(())
    }

    /// 호스트 RAM 계층 요약 + 현재 슬랩/Warm 점유 + 프로세스 RSS(Anon/File)·MemAvailable.
    pub fn host_tier_status(&self) -> String {
        let gib = 1073741824.0;
        let g = |v: Option<u64>| v.unwrap_or(0) as f64 / gib;
        let fast = self.cache.fast_slab().map_or(String::from("fast=off"), |f| {
            format!(
                "fast={} ready={}/{} lazy_done={} dropped={} lossy_pct={:.3}",
                f.fmt.name(),
                f.len(),
                f.capacity(),
                f.stats.lazy_done,
                f.stats.dropped,
                f.stats.lossy_groups as f64 * 100.0 / f.stats.total_groups.max(1) as f64
            )
        });
        let t2 = self.cache.tier2().map_or(String::from("tier2=off"), |t| {
            format!(
                "tier2 warm={} warm_gib={:.2} cold_reads={} small_reads={}",
                t.warm_len(),
                t.warm_bytes_used() as f64 / gib,
                t.stats.cold_reads,
                t.stats.small_reads
            )
        });
        let (fr, fu, fd) = self.cache.fetch_stats();
        format!(
            "{fast} promo_fetch=req:{fr}/used:{fu}/drop:{fd} {t2} rss_anon_gib={:.2} rss_file_gib={:.2} hwm_gib={:.2} mem_avail_gib={:.2} cached_gib={:.2}",
            g(ds_core::fitq2_pack::proc_status_bytes("RssAnon")),
            g(ds_core::fitq2_pack::proc_status_bytes("RssFile")),
            g(ds_core::fitq2_pack::proc_status_bytes("VmHWM")),
            g(ds_core::fitq2_pack::meminfo_bytes("MemAvailable")),
            g(ds_core::fitq2_pack::meminfo_bytes("Cached"))
        )
    }

    /// DSA KV 저장 형식 이름(`int8` 또는 `fp32`).
    /// cuBLAS 단일 핸들의 프리필 BF16 TC GEMM 활성 여부(핸들 자체는 기동 필수).
    pub fn cublas_available(&self) -> bool {
        self.exec.k.cb_on
    }
    pub fn kv_dtype_name(&self) -> &'static str {
        if self.exec.kv_int8 {
            "int8"
        } else {
            "fp32"
        }
    }
    /// 멀티턴 프리픽스 KV 재사용 활성 여부(`/health`용).
    pub fn prefix_reuse_enabled(&self) -> bool {
        self.prefix_reuse && self.exec.ring_snap.is_some()
    }
    /// 전 층 KV 캐시 바이트(DSA 절대 위치 + SWA 링, 스케일 포함).
    pub fn kv_cache_bytes(&self) -> usize {
        self.exec
            .cache
            .iter()
            .flatten()
            .map(|c| c.kv.len() + c.kv_scales.as_ref().map_or(0, |s| s.len()))
            .sum()
    }
    /// 적용 중인 Cache-Aware Routing δ.
    pub fn cache_bias(&self) -> f32 {
        self.cache_bias
    }
    /// 현재 동적 PCIe 분배율.
    pub fn bus_share(&self) -> f32 {
        self.cache.bus_share()
    }
    /// 3-Way(PCIe Scratch) 활성 여부.
    pub fn three_way(&self) -> bool {
        self.cache.three_way()
    }
    /// 전문가 캐시 누적 통계(미스 경로 계측 포함).
    pub fn cache_stats(&self) -> &crate::hy41_expert_cache::CacheStats {
        &self.cache.stats
    }
    /// GPU 상주(공개) 전문가 수.
    pub fn resident_experts(&self) -> usize {
        self.cache.resident_count()
    }
    pub fn engram_enabled(&self) -> bool {
        self.engram.is_some()
    }
    pub fn engram_direct_io(&self) -> bool {
        self.engram.as_ref().is_some_and(|e| e.is_direct_io())
    }
    pub fn engram_lookup_ms(&self) -> f64 {
        self.engram.as_ref().map_or(0.0, |e| e.lookup_ms)
    }
    pub fn engram_apply_ms(&self) -> f64 {
        self.engram.as_ref().map_or(0.0, |e| e.apply_ms)
    }
    /// Engram RAM LRU `(hits, misses)` 누적(비활성 시 0).
    pub fn engram_lru_stats(&self) -> (u64, u64) {
        self.engram.as_ref().map_or((0, 0), |e| e.lru_stats())
    }

    pub fn dfly_load_seconds(&self) -> f64 {
        self.dfly_load_s
    }
    pub fn dfly_arena_bytes(&self) -> usize {
        self.dfly.arena_bytes()
    }
    pub fn dfly_scratch_bytes(&self) -> usize {
        self.dfly.scratch_bytes()
    }
    pub fn kv_b_bytes(&self) -> usize {
        self.exec.cache.iter().flatten().map(|c| c.kv_b.len()).sum()
    }

    pub fn kv_init_seconds(&self) -> f64 {
        self.kv_init_s
    }

    /// 비전 인코더 등 동일 스트림을 쓰는 외부 연산용 스트림 핸들.
    pub fn stream(&self) -> &CudaStream<'d> {
        self.exec.stream()
    }

    pub fn position(&self) -> usize {
        self.pos
    }
    pub fn capacity(&self) -> usize {
        self.cap
    }
    /// 새 요청 시작 시 KV·토큰 히스토리만 초기화한다(GPU Hot-LRU 전문가 캐시는 유지).
    /// 멀티턴 재사용 체크포인트도 함께 버린다.
    pub fn reset_session(&mut self) {
        self.dump_routing_heatmap();
        self.exec.reset_session();
        self.pos = 0;
        self.token_history.clear();
        self.pending_verify_tokens.clear();
        self.reuse_ckpt = None;
    }
    /// 재사용 체크포인트를 버린다(오류·비전 요청 등 상태를 신뢰할 수 없을 때).
    pub fn invalidate_reuse(&mut self) {
        self.reuse_ckpt = None;
    }
    /// 확정된 재사용 체크포인트 위치(없으면 None).
    pub fn reuse_checkpoint(&self) -> Option<usize> {
        self.reuse_ckpt
    }

    /// 재사용 체크포인트 간격: 대배치 프리필이면 실제 프리필 청크(`big`), 16행 경로(Tier 2 등)면 512.
    fn reuse_granularity(&self) -> usize {
        let big = hy41_prefill_chunk().min(self.pf_chunk);
        if big > ROWS && self.cache.tier2().is_none() { big } else { 512 }
    }
    /// 멀티턴 프리픽스 재사용 프리필(추가 RAM 0 B, VRAM 내 KV 유지).
    ///
    /// SWA 링(512)은 직전 512토큰 KV만 들고 있어, 링이 덮인 뒤 임의 위치 `p-512`부터 다시 프리필해도 그
    /// 512토큰의 창(그 앞 512토큰)이 없어 복원되지 않는다. 그래서 프롬프트 프리필 중 마지막 청크 경계
    /// `c = ⌊(N-1)/g⌋·g`(`g` = 프리필 청크)의 링을 VRAM에 스냅샷해 두고, 다음 요청이 히스토리와 `c`까지 같으면
    /// 링을 되돌리고 DSA KV·인덱서 풀(절대 위치, `c/4` 풀)·`end`·`pos`·히스토리를 `c`로 자른 뒤 `c`부터만
    /// 프리필한다. `c`가 청크 경계라 재개 구간의 청크·타일·16행 그룹 구성이 초기화 후 전량 프리필과 같고,
    /// 직전 생성 토큰(디코드 경로 KV)은 모두 다시 프리필된다. Engram·DFly sel은 히스토리와 재개 프리필이
    /// 그대로 복원한다. 반환: `(logits, hidden, 재사용 토큰 수)`.
    pub fn prefill_reuse(&mut self, prompt: &[u32]) -> Result<(Vec<f32>, Vec<f32>, usize)> {
        self.prefill_reuse_cancellable(prompt, None)
    }
    /// 취소 플래그(`cancel`)를 청크 경계마다 검사하며 재사용 프리필을 수행한다.
    pub fn prefill_reuse_cancellable(
        &mut self,
        prompt: &[u32],
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(Vec<f32>, Vec<f32>, usize)> {
        if prompt.is_empty() {
            return Err("Hy41 빈 프롬프트는 프리필 불가".into());
        }
        if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(crate::CANCELLED_ERR.into());
        }
        let keep = reuse_resume_point(self.reuse_ckpt, &self.token_history, prompt);
        match keep {
            Some(c) => {
                self.exec.restore_rings()?;
                self.exec.rewind(c);
                self.pos = c;
                self.token_history.truncate(c);
                self.pending_verify_tokens.clear();
            }
            None => self.reset_session(),
        }
        self.reuse_ckpt = None;
        let c_new = reuse_checkpoint_for(prompt.len(), self.reuse_granularity())
            .filter(|_| self.prefix_reuse && self.exec.ring_snap.is_some());
        if let Some(c) = c_new {
            self.exec.snap_at = Some(c);
            self.exec.snap_done = 0;
        }
        let start = self.pos;
        let r = self.forward_prefill_chunked_cancellable(&prompt[start..], cancel);
        self.exec.snap_at = None;
        let (logits, hidden) = r?;
        if c_new.is_some() && self.exec.snap_done == self.exec.swa_layer_count() {
            self.reuse_ckpt = c_new;
        }
        Ok((logits, hidden, keep.unwrap_or(0)))
    }
    /// 임의 길이 프롬프트를 16토큰 청크로 프리필하고 마지막 토큰의 `(logits[VOCAB], hidden[D])`를 반환한다.
    pub fn forward_prefill_chunked(&mut self, token_ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_prefill_with_vision_cancellable(token_ids, &[], None)
    }
    /// 취소 플래그(`cancel`)를 청크 경계마다 검사하며 프리필한다.
    pub fn forward_prefill_chunked_cancellable(
        &mut self,
        token_ids: &[u32],
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_prefill_with_vision_cancellable(token_ids, &[], cancel)
    }
    /// 임의 길이 프롬프트를 16토큰 청크로 프리필하되, `vision_spans`의 `(시작 토큰 인덱스,
    /// [n_vis*3072] f32)` 구간은 토큰 임베딩 대신 비전 임베딩으로 주입한다.
    pub fn forward_prefill_with_vision(
        &mut self,
        token_ids: &[u32],
        vision_spans: &[(usize, &[f32])],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_prefill_with_vision_cancellable(token_ids, vision_spans, None)
    }
    /// 취소 플래그(`cancel`)를 청크/슈퍼청크 경계마다 검사하며 비전 포함 프리필을 수행한다.
    pub fn forward_prefill_with_vision_cancellable(
        &mut self,
        token_ids: &[u32],
        vision_spans: &[(usize, &[f32])],
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if token_ids.is_empty() {
            return Err("Hy41 빈 프롬프트는 프리필 불가".into());
        }
        if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(crate::CANCELLED_ERR.into());
        }
        if self.pos + token_ids.len() > self.cap {
            return Err(format!(
                "Hy41 프리필 컨텍스트 초과: pos={} + len={} > cap={}",
                self.pos,
                token_ids.len(),
                self.cap
            ));
        }
        for &(start, emb) in vision_spans {
            if emb.len() % D != 0 || emb.is_empty() {
                return Err(format!("Hy41 비전 임베딩 길이 오류: {}", emb.len()));
            }
            let end = start
                .checked_add(emb.len() / D)
                .ok_or("Hy41 비전 스팬 범위 오버플로")?;
            if end > token_ids.len() {
                return Err(format!(
                    "Hy41 비전 스팬 범위 오류: {start}..{end} > {}",
                    token_ids.len()
                ));
            }
        }
        // 예약(pf_reserve)보다 큰 청크는 지연 할당이 안전 여유를 잠식하므로 생성 시 청크로 상한한다.
        // 경로 선택은 전체 길이(pos + len) 기준: 재개 프리필도 새 프리필과 같은 경로를 탄다.
        let big = hy41_prefill_chunk().min(self.pf_chunk);
        if big > ROWS && self.pos + token_ids.len() > ROWS && self.cache.tier2().is_none() {
            let r = self.prefill_superchunks(token_ids, vision_spans, big, cancel);
            // 선행 장치 버퍼는 프리필 동안만 보유한다(디코드 VRAM 여유 원복, 오류 경로 포함).
            let rel = self.cache.release_prefetch();
            let out = r?;
            rel?;
            return Ok(out);
        }
        let n_chunks = token_ids.len().div_ceil(ROWS);
        let mut last_logits = Vec::new();
        let mut last_hidden = Vec::new();
        for (ci, chunk) in token_ids.chunks(ROWS).enumerate() {
            if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                let _ = self.exec.stream().synchronize();
                return Err(crate::CANCELLED_ERR.into());
            }
            let is_last = ci + 1 == n_chunks;
            let chunk_start = ci * ROWS;
            let chunk_end = chunk_start + chunk.len();
            let mut overrides: Vec<(usize, &[f32])> = Vec::new();
            for &(span_start, emb) in vision_spans {
                let span_end = span_start + emb.len() / D;
                let lo = span_start.max(chunk_start);
                let hi = span_end.min(chunk_end);
                for g in lo..hi {
                    let off = (g - span_start) * D;
                    overrides.push((g - chunk_start, &emb[off..off + D]));
                }
            }
            let (logits, hidden) =
                self.forward_tokens_impl(chunk, false, is_last, &overrides)?;
            if is_last {
                let row = chunk.len() - 1;
                last_logits = logits[row * VOCAB..(row + 1) * VOCAB].to_vec();
                last_hidden = hidden[row * D..(row + 1) * D].to_vec();
            }
        }
        Ok((last_logits, last_hidden))
    }
    /// 대배치 프리필: `big` 토큰 청크마다 [`Self::forward_superchunk`]. 반환은 마지막 청크 결과.
    /// 재개 프리필은 `big` 배수 위치에서만 시작하므로([`Hy41E2eExecutor::prefill_reuse`]) 청크 경계가 새 프리필과 같다.
    fn prefill_superchunks(
        &mut self,
        token_ids: &[u32],
        vision_spans: &[(usize, &[f32])],
        big: usize,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        std::thread::scope(|scope| {
            let pipe = match &self.engram {
                Some(eng) if hy41_pf_wide() > ROWS => crate::hy41_engram::prefill::Pipe::start(
                    scope, eng, &self.token_history, self.pos, token_ids, big,
                )?,
                _ => None,
            };
            let n_big = token_ids.len().div_ceil(big);
            let mut last = (Vec::new(), Vec::new());
            for (ci, chunk) in token_ids.chunks(big).enumerate() {
                if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                    let _ = self.exec.stream().synchronize();
                    return Err(crate::CANCELLED_ERR.into());
                }
                let c0 = ci * big;
                let mut overrides: Vec<(usize, &[f32])> = Vec::new();
                for &(span_start, emb) in vision_spans {
                    let span_end = span_start + emb.len() / D;
                    for g in span_start.max(c0)..span_end.min(c0 + chunk.len()) {
                        let off = (g - span_start) * D;
                        overrides.push((g - c0, &emb[off..off + D]));
                    }
                }
                let r = self.forward_superchunk(chunk, &overrides, ci + 1 == n_big, pipe.as_ref())?;
                if ci + 1 == n_big {
                    last = r;
                }
            }
            Ok(last)
        })
    }

    /// 그룹 상태 버퍼를 `groups`개 이상으로 보장한다.
    fn ensure_prefill_state(&mut self, groups: usize) -> Result<()> {
        if self.pf.as_ref().is_some_and(|p| p.groups >= groups) {
            return Ok(());
        }
        self.pf = None;
        let mem = |n| self.driver.mem_alloc(n).map_err(err);
        self.pf = Some(PrefillState {
            groups,
            rows: groups * ROWS,
            streams: mem(groups * ROWS * 4 * D * 4)?,
            post: mem(groups * ROWS * 4 * 4)?,
            shared: mem(groups * ROWS * D * 4)?,
            a8: mem(groups * self.a8_scratch.len())?,
            pin: self.driver.mem_host_alloc(groups * route_bytes(ROWS)).map_err(err)?,
        });
        Ok(())
    }

    /// 그룹 상태 저장(`save=true`: exec → pf) 또는 복원. `what`: 0=streams, 1=post, 2=shared.
    fn pf_move(&self, g: usize, m: usize, what: &[usize], save: bool) -> Result<()> {
        let pf = self.pf.as_ref().ok_or("프리필 상태 미할당")?;
        for &w in what {
            let (dev, buf, width) = match w {
                0 => (self.exec.streams.as_raw(), pf.streams.as_raw(), 4 * D),
                1 => (self.exec.post.as_raw(), pf.post.as_raw(), 4),
                _ => (self.exec.shared.as_raw(), pf.shared.as_raw(), D),
            };
            let slot = buf + (g * ROWS * width * 4) as u64;
            let (to, from) = if save { (slot, dev) } else { (dev, slot) };
            self.exec.copy(to, from, m * width)?;
        }
        Ok(())
    }

    /// 대배치 프리필(층 우선): 청크를 16행 그룹으로 나눠 층마다 모든 그룹의 어텐션·라우터를
    /// 기존 검증 경로(M<=16)로 실행하고, MoE는 청크 전체를 전문가별로 묶어 1회 실행한다.
    /// 반환: 마지막 토큰의 `(logits[VOCAB], hidden[D])`(`want_last=false`면 빈 벡터).
    fn forward_superchunk(
        &mut self,
        tokens: &[u32],
        overrides: &[(usize, &[f32])],
        want_last: bool,
        pipe: Option<&crate::hy41_engram::prefill::Pipe>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = tokens.len();
        if self.pos + n > self.cap {
            return Err(format!("Hy41 프리필 컨텍스트 초과: pos={} n={n} cap={}", self.pos, self.cap));
        }
        if tokens.iter().any(|&t| t as usize >= VOCAB) {
            return Err("Hy41 프리필 토큰 ID 범위 오류".into());
        }
        let t_all = Instant::now();
        let ng = n.div_ceil(ROWS);
        self.ensure_prefill_state(ng)?;
        let spans: Vec<(usize, usize)> = (0..ng).map(|g| (g * ROWS, ROWS.min(n - g * ROWS))).collect();
        let start = self.pos;
        self.token_history.truncate(start);
        self.token_history.extend_from_slice(tokens);
        if let Some(eng) = self.engram.as_mut() {
            // 디코드용 단일 배치 프리페치와 프리필 파이프는 별개다.
            eng.begin_prefetch(&[], &[], 0);
        }
        let a8_len = self.a8_scratch.len();
        let wide = hy41_pf_wide().min(n.div_ceil(ROWS) * ROWS);
        let tiles: Vec<(usize, usize)> = if wide > ROWS {
            self.exec.ensure_wide(wide)?;
            (0..n).step_by(wide).map(|o| (o, wide.min(n - o))).collect()
        } else {
            Vec::new()
        };
        let mut eng_pre = match self.engram.as_mut() {
            Some(eng) if !tiles.is_empty() && pipe.is_none() => eng.prefill_lookups(&self.token_history, start, &spans),
            _ => Vec::new(),
        };
        let (mut t_a, mut t_moe, mut t_c) = (0f64, 0f64, 0f64);
        for (g, &(o, m)) in spans.iter().enumerate() {
            let ov: Vec<(usize, &[f32])> = overrides
                .iter()
                .filter(|(r, _)| (o..o + m).contains(r))
                .map(|&(r, e)| (r - o, e))
                .collect();
            self.exec.embed_tokens_with_overrides(&tokens[o..o + m], &ov)?;
            self.pf_move(g, m, &[0], true)?;
        }
        for layer in 0..HY41_NUM_LAYERS {
            let moe = layer != 0;
            let slot = crate::hy41_engram::layer_slot_idx(layer);
            // 조회 대기 시간은 어텐션 측정에서 제외한다. 해당 층을 소비한 즉시 호스트 버퍼를 놓는다.
            let mut items = Vec::new();
            if let (Some(slot), Some(eng)) = (slot, self.engram.as_mut()) {
                if let Some(pipe) = pipe {
                    let wait = Instant::now();
                    let (ready, _pages) = pipe.take_slot(slot)?;
                    let ms = wait.elapsed().as_secs_f64() * 1e3;
                    eng.lookup_ms += ms;
                    items = ready;
                    #[cfg(test)]
                    eprintln!("[hy41-engram-pf] pos={start} slot={slot} wait_ms={ms:.3} pages={_pages}");
                } else if !eng_pre.is_empty() {
                    items = std::mem::take(&mut eng_pre[slot]);
                }
            }
            let t0 = Instant::now();
            let mut routes = Vec::with_capacity(if moe { ng } else { 0 });
            if !tiles.is_empty() {
                // Engram은 타일 일괄 5투영, MoE는 청크 전체를 한 번에 처리한다.
                for &(o, mt) in &tiles {
                    let streams = self.pf.as_ref().ok_or("프리필 상태 미할당")?.streams.as_raw() + (o * 4 * D * 4) as u64;
                    if let (Some(ew), Some(_), Some(eng)) =
                        (self.exec.w.layers[layer].engram.as_ref(), slot, self.engram.as_mut())
                    {
                        let tile = items.drain(..mt.div_ceil(ROWS)).collect();
                        eng.apply_lookup_wide(layer, &mut self.exec, ew, tile, mt, streams)?;
                    }
                    self.exec.run_attn_wide(layer, start + o, mt, streams)?;
                    if moe {
                        self.moe_route_wide(layer, o, mt)?;
                    } else {
                        self.exec.run_l0_dense_wide(mt, streams)?;
                    }
                }
                if moe {
                    let pf = self.pf.as_mut().ok_or("프리필 상태 미할당")?;
                    let rows = pf.rows;
                    let buf = &mut pf.pin.as_mut_slice()[..route_bytes(rows)];
                    self.driver
                        .memcpy_d2h_async_at(buf, pf.a8.as_raw(), self.exec.stream())
                        .map_err(err)?;
                }
            }
            for (g, &(o, m)) in spans.iter().enumerate() {
                if !tiles.is_empty() {
                    break;
                }
                self.pf_move(g, m, &[0], false)?;
                self.exec.m = m;
                if let Some(eng) = self.engram.as_mut() {
                    if let Some(ew) = self.exec.w.layers[layer].engram.as_ref() {
                        eng.apply_layer(
                            layer,
                            &mut self.exec,
                            ew,
                            &self.token_history,
                            &tokens[o..o + m],
                            start + o,
                        )?;
                    }
                }
                self.exec.run_attn_block(layer, start + o, m)?;
                if moe {
                    self.moe_route_issue(layer, m, Some(g * route_bytes(ROWS)))?;
                    self.pf_move(g, m, &[0, 1, 2], true)?;
                    let pf = self.pf.as_ref().ok_or("프리필 상태 미할당")?;
                    self.driver
                        .memcpy_dtod_async_at(
                            pf.a8.as_raw() + (g * a8_len) as u64,
                            self.a8_scratch.as_raw(),
                            a8_len,
                            self.exec.stream(),
                        )
                        .map_err(err)?;
                } else {
                    self.exec.run_l0_dense_mlp(m)?;
                    self.pf_move(g, m, &[0], true)?;
                }
            }
            if moe {
                // 어텐션·라우터가 GPU에서 도는 동안(호스트 대기·PCIe 유휴) 이 층 비상주 전문가를 선행 H2D한다.
                let pack = &self.pack;
                let table = self.index.layer(layer).ok_or("Hy41 전문가 테이블 누락")?;
                let resolve = |id: usize| -> Result<Expert<'_>> {
                    let r = table.resolve(pack, id)?;
                    Ok(Expert { gate_up: Projection::try_from(r.gate_up)?, down: Projection::try_from(r.down)? })
                };
                let order = self.pf_order.get(layer).map_or(&[][..], |v| &v[..]);
                self.cache.prefetch_layer(layer as u16, ng, order, resolve)?;
            }
            self.exec.stream().synchronize().map_err(err)?;
            if moe {
                for &(o, m) in &spans {
                    let pf = self.pf.as_ref().ok_or("프리필 상태 미할당")?;
                    let mut r = if tiles.is_empty() {
                        let off = (o / ROWS) * route_bytes(ROWS);
                        decode_route(&pf.pin.as_slice()[off..off + route_bytes(m)], m, layer)?
                    } else {
                        decode_route_chunk(&pf.pin.as_slice()[..route_bytes(pf.rows)], o, m, pf.rows, layer)?
                    };
                    self.count_route(layer, &r.ids, m);
                    self.apply_cold_rank_filter(layer, &mut r, m);
                    routes.push(r);
                }
            }
            t_a += t0.elapsed().as_secs_f64();
            if !moe {
                continue;
            }
            let t1 = Instant::now();
            let y = {
                let pf = self.pf.as_ref().ok_or("프리필 상태 미할당")?;
                let base = pf.a8.as_raw();
                let cbase = route_chunk_bases(base, pf.rows);
                let groups: Vec<_> = routes
                    .iter()
                    .enumerate()
                    .map(|(g, r)| {
                        let rows = r.ids.len() / 16;
                        let a8 = if tiles.is_empty() {
                            route_a8(base + (g * a8_len) as u64, rows)
                        } else {
                            let o = spans[g].0;
                            [
                                cbase[2] + (o * HY41_INTER) as u64,
                                cbase[3] + (o * HY41_A8_BLOCKS * 4) as u64,
                                cbase[4] + (o * HY41_A8_BLOCKS * 4) as u64,
                            ]
                        };
                        crate::hy41_expert_cache::PrefillGroup {
                            ids: &r.ids,
                            weights: &r.weights,
                            x: &r.x,
                            scales: &r.scales,
                            sums: &r.sums,
                            a8,
                        }
                    })
                    .collect();
                let pack = &self.pack;
                let table = self.index.layer(layer).ok_or("Hy41 전문가 테이블 누락")?;
                let resolve = |id: usize| -> Result<Expert<'_>> {
                    let r = table.resolve(pack, id)?;
                    let gate_up = Projection::try_from(r.gate_up)?;
                    let down = Projection::try_from(r.down)?;
                    Ok(Expert { gate_up, down })
                };
                self.cache
                    .run_prefill_layer(layer as u16, &groups, resolve, self.exec.stream())?
            };
            t_moe += t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            for &(o, mt) in &tiles {
                self.moe_combine_wide(layer, o, mt, y + (o * HY41_INTER * 4) as u64)?;
            }
            for (g, &(_, m)) in spans.iter().enumerate() {
                if !tiles.is_empty() {
                    break;
                }
                self.pf_move(g, m, &[0, 1, 2], false)?;
                self.exec.m = m;
                self.moe_combine(layer, m, y + (g * ROWS * HY41_INTER * 4) as u64)?;
                self.pf_move(g, m, &[0], true)?;
            }
            t_c += t2.elapsed().as_secs_f64();
        }
        self.pos = start + n;
        if !want_last {
            self.exec.stream().synchronize().map_err(err)?;
            self.exec.profile.borrow_mut().forward_wall_ms += t_all.elapsed().as_secs_f64() * 1e3;
            self.log_superchunk(n, t_all, t_a, t_moe, t_c);
            return Ok((Vec::new(), Vec::new()));
        }
        let (_, m) = spans[ng - 1];
        self.pf_move(ng - 1, m, &[0], false)?;
        self.exec.m = m;
        let logits_addr = self.exec.run_head(m)?;
        let row = m - 1;
        let mut lraw = vec![0u8; VOCAB * 4];
        let mut hraw = vec![0u8; D * 4];
        self.driver
            .memcpy_d2h_async_at(&mut lraw, logits_addr + (row * VOCAB * 4) as u64, self.exec.stream())
            .map_err(err)?;
        self.driver
            .memcpy_d2h_async_at(&mut hraw, self.exec.x.as_raw() + (row * D * 4) as u64, self.exec.stream())
            .map_err(err)?;
        self.exec.stream().synchronize().map_err(err)?;
        self.exec.profile.borrow_mut().forward_wall_ms += t_all.elapsed().as_secs_f64() * 1e3;
        self.log_superchunk(n, t_all, t_a, t_moe, t_c);
        Ok((fp32(&lraw), fp32(&hraw)))
    }

    fn log_superchunk(&mut self, n: usize, t_all: Instant, t_a: f64, t_moe: f64, t_c: f64) {
        let wall = t_all.elapsed().as_secs_f64();
        for (acc, v) in self.pf_phase_s.iter_mut().zip([t_a, t_moe, t_c]) {
            *acc += v;
        }
        let s = &self.cache.pf_stats;
        eprintln!(
            "[hy41-prefill] n={n} wall={wall:.3}s tps={:.1} attn_route={t_a:.3}s moe={t_moe:.3}s combine={t_c:.3}s | 누적 hit={} bus={} ({:.2} GiB) cpu={} plan={:.3}s bus_host={:.3}s cpu={:.3}s drain={:.3}s pre={}MiB(free {}MiB) pre_n={} ({:.2} GiB) pre_used={} pre_host={:.3}s scratch={:.1} MiB",
            n as f64 / wall,
            s.hit_experts,
            s.bus_experts,
            s.bus_bytes as f64 / 1073741824.0,
            s.cpu_experts,
            s.plan_ns as f64 * 1e-9,
            s.bus_ns as f64 * 1e-9,
            s.cpu_ns as f64 * 1e-9,
            s.drain_ns as f64 * 1e-9,
            s.pre_mib,
            s.pre_free_mib,
            s.pre_experts,
            s.pre_bytes as f64 / 1073741824.0,
            s.pre_used,
            s.pre_ns as f64 * 1e-9,
            (self.cache.prefill_bytes()
                + self.exec.wide_bytes()
                + self.pf.as_ref().map_or(0, |p| {
                    p.streams.len() + p.post.len() + p.shared.len() + p.a8.len()
                })) as f64
                / 1048576.0
        );
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }
    pub fn budget_requested_bytes(&self) -> usize {
        self.budget_requested
    }
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }
    pub fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }
    pub fn max_supported_code(&self) -> u32 {
        self.max_supported_code
    }
    pub fn profile_snapshot(&self) -> Hy41Profile {
        self.exec.profile_snapshot()
    }

    /// MoE 층 전반부: iHC pre → 라우터 down/게이트 → Top-16 → A8·D2H → 공유 전문가와 호스트 디코드 중첩.
    /// 선택 Cold 필터(`HY41_MAX_COLD_RANK`, 기본 16=비활성):
    /// GPU 상주(Hit) 전문가는 항상 유지하고, 비상주(Cold) 중 상위 `max_cold_rank` 랭크 밖은
    /// 가중치를 0으로 치워 실행을 생략한 뒤 남은 가중치 합을 원래 합으로 재정규화한다.
    fn apply_cold_rank_filter(&self, layer: usize, r: &mut MoeRoute, m: usize) {
        let cap = self.max_cold_rank;
        if cap >= 16 {
            return;
        }
        for t in 0..m {
            let base = t * 16;
            let mut sum_orig = 0.0f32;
            let mut sum_kept = 0.0f32;
            for k in 0..16 {
                let w = r.weights[base + k];
                sum_orig += w;
                let id = r.ids[base + k] as u16;
                if k < cap || self.cache.contains(layer as u16, id) {
                    sum_kept += w;
                } else {
                    r.weights[base + k] = 0.0;
                }
            }
            if sum_kept > 0.0 && sum_kept < sum_orig {
                let scale = sum_orig / sum_kept;
                for k in 0..16 {
                    if r.weights[base + k] > 0.0 {
                        r.weights[base + k] *= scale;
                    }
                }
            }
        }
    }

    fn moe_route(&mut self, layer: usize, m: usize) -> Result<MoeRoute> {
        self.moe_route_issue(layer, m, None)?;
        self.route_ready.synchronize().map_err(err)?;
        let t = Instant::now();
        let mut r = decode_route(&self.route_pin.as_slice()[..route_bytes(m)], m, layer)?;
        self.count_route(layer, &r.ids, m);
        self.apply_cold_rank_filter(layer, &mut r, m);
        self.exec.profile.borrow_mut().routed_hybrid_moe_ms += t.elapsed().as_secs_f64() * 1e3;
        Ok(r)
    }

    /// 라우팅 결과 D2H를 비동기 발행만 한다(동기화 없음). `pf_off=None`: 디코드용 `route_pin`,
    /// `Some(o)`: 프리필 핀 버퍼 오프셋 `o`(층 끝 1회 동기화 후 [`decode_route`]).
    fn moe_route_issue(&mut self, layer: usize, m: usize, pf_off: Option<usize>) -> Result<()> {
        let core = self.exec.w;
        let l = core.layers.get(layer).ok_or("Hy41 층 범위 오류")?;
        let Hy41LayerMlp::Moe(w) = &l.mlp else {
            return Err("MoE 층만 지원".into());
        };
        if self.exec.use_graph && m <= GRAPH_MAX_M && pf_off.is_none() && !self.exec.profile_sync {
            let cache_bias = self.cache_bias;
            let ids = self.a8_scratch.as_raw();
            let mask = if cache_bias != 0.0 {
                self.cache.resident_mask_for(layer, self.exec.stream())?
            } else {
                0u64
            };
            let key = (cache_bias.to_bits(), mask);
            let gi = graph_idx(layer, m, false);
            let need_route = self.g_moe_route[gi]
                .as_ref()
                .map_or(true, |&(kb, km, _)| kb != key.0 || km != key.1);
            if need_route {
                let e = &self.exec;
                let x = e.x.as_raw();
                let bias = f32_param(&w.router.e_score_correction_bias, 512)?;
                let weights = ids + (m * 16 * 4) as u64;
                let [a8, scale, sum] = route_a8(ids, m);
                let sign_ptr = self.sign_in_dev[layer - 1].as_raw();
                let pin_ptr = self.route_pin.as_mut_ptr().cast::<u8>();
                let rlen = route_bytes(m);
                let route_ready = &self.route_ready;
                let driver = self.driver;
                let s = &w.shared_experts;
                e.k.st.begin_capture(StreamCaptureMode::Relaxed).map_err(err)?;
                let r = (|| -> Result<()> {
                    e.pre(&l.hc_mlp, &l.post_attention_layernorm, m)?;
                    e.k.exec_linear(&w.routed_expert_down_proj, x, e.routed.as_raw(), m, HY41_INTER, D)?;
                    e.k.project(&w.router.gate_weight, x, e.router.as_raw(), m, 512, D)?;
                    e.k.launch(Hy41RouterTopk16, m, 1, 512, args![e.router.as_raw(), bias, ids, weights, mask, cache_bias])?;
                    e.k.fit.quant_a8_b128_f32(&e.k.st, e.routed.as_raw(), sign_ptr, a8, scale, sum, m as u32, HY41_INTER as u32, 128)?;
                    // route D2H + route_ready 이벤트 + 공유 MLP를 한 그래프 세그먼트로 융합:
                    // 호스트는 route_ready(그래프 내 event record 노드)만 기다리고 CPU Cold를 시작,
                    // GPU는 같은 그래프 안에서 곧바로 공유 MLP를 이어 실행한다(그래프 launch 41회·API 123회/토큰 절감).
                    // route_ready는 반드시 외부 이벤트 노드(CU_EVENT_RECORD_EXTERNAL)로 캡처해야 그래프 실행 후
                    // 호스트 cuEventSynchronize가 유효하다(일반 record는 캡처 내부 의존성 → code 1).
                    let buf = unsafe { std::slice::from_raw_parts_mut(pin_ptr, rlen) };
                    driver.memcpy_d2h_async_at(buf, ids, e.stream()).map_err(err)?;
                    route_ready.record_external(e.stream()).map_err(err)?;
                    e.swiglu(&s.gate_proj, &s.up_proj, &s.down_proj, m, HY41_INTER)?;
                    Ok(())
                })();
                let g = e.k.st.end_capture().map_err(err)?;
                r?;
                self.g_moe_route[gi] = Some((key.0, key.1, g.instantiate(0).map_err(err)?));
            }
            self.g_moe_route[gi].as_ref().unwrap().2.launch(self.exec.stream()).map_err(err)?;
            return Ok(());
        }
        let e = &mut self.exec;
        e.pre(&l.hc_mlp, &l.post_attention_layernorm, m)?;

        let t_router = Instant::now();
        let x = e.x.as_raw();
        e.k.exec_linear(
            &w.routed_expert_down_proj,
            x,
            e.routed.as_raw(),
            m,
            HY41_INTER,
            D,
        )?;
        e.k.project(
            &w.router.gate_weight,
            x,
            e.router.as_raw(),
            m,
            512,
            D,
        )?;
        let bias = f32_param(&w.router.e_score_correction_bias, 512)?;
        let cache_bias = if pf_off.is_some() {
            self.prefill_cache_bias.unwrap_or(self.cache_bias)
        } else {
            self.cache_bias
        };
        let mask = if cache_bias != 0.0 {
            self.cache.resident_mask_for(layer, e.stream())?
        } else {
            0u64
        };
        let ids = self.a8_scratch.as_raw();
        let weights = ids + (m * 16 * 4) as u64;
        let [a8, scale, sum] = route_a8(ids, m);
        e.k.launch(
            Hy41RouterTopk16,
            m,
            1,
            512,
            args![
                e.router.as_raw(),
                bias,
                ids,
                weights,
                mask,
                cache_bias
            ],
        )?;
        e.profile_sync()?;
        e.profile.borrow_mut().router_down_up_ms += t_router.elapsed().as_secs_f64() * 1e3;

        // 1) 층 공용 sign_in + FWHT128 A8 양자화(GPU)와 라우터 결과 D2H를 한 번만 동기화한다.
        let t_moe = Instant::now();
        let sign_ptr = self.sign_in_dev[layer - 1].as_raw();
        e.k.fit.quant_a8_b128_f32(
            &e.k.st,
            e.routed.as_raw(),
            sign_ptr,
            a8,
            scale,
            sum,
            m as u32,
            HY41_INTER as u32,
            128,
        )?;
        let buf: &mut [u8] = match pf_off {
            None => &mut self.route_pin.as_mut_slice()[..route_bytes(m)],
            Some(o) => &mut self.pf.as_mut().ok_or("프리필 상태 미할당")?.pin.as_mut_slice()[o..o + route_bytes(m)],
        };
        self.driver
            .memcpy_d2h_async_at(buf, ids, e.stream())
            .map_err(err)?;
        // D2H가 끝나면 호스트는 라우팅을 읽고, 같은 스트림의 공유 MLP는 독립 실행한다.
        if pf_off.is_none() {
            self.route_ready.record(e.stream()).map_err(err)?;
        }
        e.profile.borrow_mut().routed_hybrid_moe_ms += t_moe.elapsed().as_secs_f64() * 1e3;

        let t_shared = Instant::now();
        let s = &w.shared_experts;
        e.swiglu(&s.gate_proj, &s.up_proj, &s.down_proj, m, HY41_INTER)?;
        e.profile_sync()?;
        e.profile.borrow_mut().shared_mlp_ms += t_shared.elapsed().as_secs_f64() * 1e3;

        Ok(())
    }

    /// 대배치 MoE 라우팅(프리필 행 `o..o+m`, 16행 정렬): iHC pre·routed_down·라우터 게이트·공유 전문가는
    /// M=m 일괄, top-16·A8 양자화·D2H만 16행 그룹별로 프리필 상태(`pf.a8`/`pf.pin`)에 직접 기록한다.
    fn moe_route_wide(&mut self, layer: usize, o: usize, m: usize) -> Result<()> {
        let core = self.exec.w;
        let l = core.layers.get(layer).ok_or("Hy41 층 범위 오류")?;
        let Hy41LayerMlp::Moe(w) = &l.mlp else {
            return Err("MoE 층만 지원".into());
        };
        let (streams, post, shared, route_bases) = {
            let pf = self.pf.as_ref().ok_or("프리필 상태 미할당")?;
            (
                pf.streams.as_raw() + (o * 4 * D * 4) as u64,
                pf.post.as_raw() + (o * 4 * 4) as u64,
                pf.shared.as_raw() + (o * D * 4) as u64,
                route_chunk_bases(pf.a8.as_raw(), pf.rows),
            )
        };
        let cache_bias = self.prefill_cache_bias.unwrap_or(self.cache_bias);
        let mask = if cache_bias != 0.0 {
            self.cache.resident_mask_for(layer, self.exec.stream())?
        } else {
            0u64
        };
        let e = &self.exec;
        let wd = e.wide.as_ref().ok_or("Hy41 대배치 버퍼 미할당")?;
        let (x, routed, router, a8s) = (wd.x.as_raw(), wd.routed.as_raw(), wd.router.as_raw(), wd.a8s);
        e.pre_at(streams, x, post, &l.hc_mlp, &l.post_attention_layernorm, m)?;
        let t_router = Instant::now();
        e.k.exec_linear_wide(&w.routed_expert_down_proj, x, routed, m, HY41_INTER, D, a8s)?;
        e.k.project_wide(&w.router.gate_weight, x, router, m, 512, D, a8s[0])?;
        let bias = f32_param(&w.router.e_score_correction_bias, 512)?;
        let sign_ptr = self.sign_in_dev[layer - 1].as_raw();
        let ids = route_bases[0] + (o * 16 * 4) as u64;
        let weights = route_bases[1] + (o * 16 * 4) as u64;
        let a = route_bases[2] + (o * HY41_INTER) as u64;
        let sc = route_bases[3] + (o * HY41_A8_BLOCKS * 4) as u64;
        let su = route_bases[4] + (o * HY41_A8_BLOCKS * 4) as u64;
        e.k.launch(Hy41RouterTopk16, m, 1, 512, args![router, bias, ids, weights, mask, cache_bias])?;
        e.k.fit.quant_a8_b128_f32(
            &e.k.st, routed, sign_ptr, a, sc, su, m as u32, HY41_INTER as u32, 128,
        )?;
        e.profile_sync()?;
        e.profile.borrow_mut().router_down_up_ms += t_router.elapsed().as_secs_f64() * 1e3;
        let s = &w.shared_experts;
        e.swiglu_wide(&s.gate_proj, &s.up_proj, &s.down_proj, x, shared, m, HY41_INTER)
    }

    /// 대배치 combine: routed_up `[m,1536]→[m,D]` + iHC post(공유 전문가 합산), 프리필 상태 직접 갱신.
    fn moe_combine_wide(&mut self, layer: usize, o: usize, m: usize, routed: u64) -> Result<()> {
        let core = self.exec.w;
        let l = core.layers.get(layer).ok_or("Hy41 층 범위 오류")?;
        let Hy41LayerMlp::Moe(w) = &l.mlp else {
            return Err("MoE 층만 지원".into());
        };
        let pf = self.pf.as_ref().ok_or("프리필 상태 미할당")?;
        let streams = pf.streams.as_raw() + (o * 4 * D * 4) as u64;
        let post = pf.post.as_raw() + (o * 4 * 4) as u64;
        let shared = pf.shared.as_raw() + (o * D * 4) as u64;
        let e = &self.exec;
        let wd = e.wide.as_ref().ok_or("Hy41 대배치 버퍼 미할당")?;
        let (out, a8s) = (wd.out.as_raw(), wd.a8s);
        e.k.exec_linear_wide(&w.routed_expert_up_proj, routed, out, m, D, HY41_INTER, a8s)?;
        e.post_at(streams, post, out, shared, &w.combine_output_norm, m)
    }

    /// 라우팅 빈도 집계(진단).
    fn count_route(&mut self, layer: usize, ids: &[u32], m: usize) {
        if let Some(layer_cnts) = self.routing_counts.get_mut(layer - 1) {
            for &id in ids {
                layer_cnts[id as usize] += 1;
            }
            if layer == 1 {
                self.routing_tokens += m as u64;
            }
        }
    }

    fn run_moe_layer(&mut self, layer: usize, m: usize) -> Result<()> {
        let r = self.moe_route(layer, m)?;
        let t_moe = Instant::now();
        let e = &mut self.exec;

        // 2) 전량 Top-16을 GPU Hot-LRU 캐시 단일 경로로 실행한다(코덱 5..=13 3단 티어).
        let hits0 = self.cache.stats.hits;
        let miss0 = self.cache.stats.misses;
        let prom0 = self.cache.stats.promotions;
        let batch = RoutedBatch {
            layer: layer as u16,
            ids: &r.ids,
            weights: &r.weights,
            x: &r.x,
            scales: &r.scales,
            sums: &r.sums,
            residual: None,
        };
        let pack = &self.pack;
        let table = self
            .index
            .layer(layer)
            .ok_or("Hy41 전문가 테이블 누락")?;
        let cache = &mut self.cache;
        let memo = &mut self.expert_memo[layer * HY41_NUM_EXPERTS..(layer + 1) * HY41_NUM_EXPERTS];
        let resolve = |id: usize| -> Result<Expert<'_>> {
            if let Some(ex) = memo.get(id).copied().flatten() {
                // SAFETY: 메모는 같은 pack mmap 슬라이스(실행기 수명 동안 매핑 유지)를 그대로 재사용한다.
                return Ok(unsafe { std::mem::transmute::<Expert<'static>, Expert<'_>>(ex) });
            }
            let r = table.resolve(pack, id)?;
            let gate_up = Projection::try_from(r.gate_up)?;
            let down = Projection::try_from(r.down)?;
            let ex = Expert { gate_up, down };
            if let Some(slot) = memo.get_mut(id) {
                // SAFETY: 위와 같음(수명만 지우고 포인터·길이는 불변).
                *slot = Some(unsafe { std::mem::transmute::<Expert<'_>, Expert<'static>>(ex) });
            }
            Ok(ex)
        };
        let routed_addr = {
            let out = cache.run_device_a8(
                &batch,
                resolve,
                route_a8(self.a8_scratch.as_raw(), m),
                e.stream(),
            )?;
            out.as_raw()
        };
        {
            let mut p = e.profile.borrow_mut();
            p.gpu_hits += self.cache.stats.hits - hits0;
            p.cpu_misses += self.cache.stats.misses - miss0;
            p.promotions += self.cache.stats.promotions - prom0;
        }
        e.profile.borrow_mut().routed_hybrid_moe_ms += t_moe.elapsed().as_secs_f64() * 1e3;

        self.moe_combine(layer, m, routed_addr)
    }

    /// MoE 층 후반부: 라우팅 출력 up-proj → 공유 합산 → combine norm + iHC post.
    fn moe_combine(&mut self, layer: usize, m: usize, routed_addr: u64) -> Result<()> {
        let core = self.exec.w;
        let l = core.layers.get(layer).ok_or("Hy41 층 범위 오류")?;
        let Hy41LayerMlp::Moe(w) = &l.mlp else {
            return Err("MoE 층만 지원".into());
        };
        if self.exec.use_graph && m <= GRAPH_MAX_M && !self.exec.profile_sync {
            if let Some((_, _, g)) = self.g_combine[layer].iter().find(|(gm, a, _)| *gm == m && *a == routed_addr) {
                return g.launch(self.exec.stream()).map_err(err);
            }
            let e = &self.exec;
            e.k.st.begin_capture(StreamCaptureMode::Relaxed).map_err(err)?;
            let r = (|| -> Result<()> {
                e.k.exec_linear(&w.routed_expert_up_proj, routed_addr, e.out.as_raw(), m, D, HY41_INTER)?;
                e.post(e.out.as_raw(), e.shared.as_raw(), &w.combine_output_norm, m)?;
                Ok(())
            })();
            let g = e.k.st.end_capture().map_err(err)?;
            r?;
            let ex = g.instantiate(0).map_err(err)?;
            ex.launch(e.stream()).map_err(err)?;
            if self.g_combine[layer].iter().filter(|(gm, _, _)| *gm == m).count() < 4 {
                self.g_combine[layer].push((m, routed_addr, ex));
            }
            return Ok(());
        }
        let e = &mut self.exec;
        let t_up = Instant::now();
        e.k.exec_linear(
            &w.routed_expert_up_proj,
            routed_addr,
            e.out.as_raw(),
            m,
            D,
            HY41_INTER,
        )?;
        e.profile_sync()?;
        e.profile.borrow_mut().router_down_up_ms += t_up.elapsed().as_secs_f64() * 1e3;

        e.post(e.out.as_raw(), e.shared.as_raw(), &w.combine_output_norm, m)?;
        Ok(())
    }

    /// 연속 위치의 `M=1..16` 토큰을 42층 전체로 전파하고 `[M,120832]` 로짓을 반환한다.
    /// Engram 4층(L1/11/21/31)은 Phase 3 대상이라 이 단계에서는 주입을 생략한다.
    pub fn forward_tokens(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let (logits, _) = self.forward_tokens_impl(token_ids, false, false, &[])?;
        Ok(logits)
    }
    /// 일반 전파 후 최종 은닉(`hc_head → model.norm`, `[M,3072]`)도 반환한다.
    pub fn forward_tokens_hidden(&mut self, token_ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_tokens_impl(token_ids, false, true, &[])
    }
    /// 검증창(`M>1`) 전파: KV 커밋을 지연하고 로짓·최종 은닉을 반환한다(`pos`는 유지).
    pub fn forward_tokens_verify(
        &mut self,
        token_ids: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_tokens_impl(token_ids, true, true, &[])
    }
    /// 검증 수락 결과를 KV 캐시에 커밋하고 다음 앵커 위치로 `pos`를 전진시킨다.
    pub fn commit_verify(&mut self, start: usize, accepted_len: usize) -> Result<()> {
        self.exec.commit_verify_accept(start, accepted_len)?;
        self.token_history.truncate(start);
        if accepted_len <= self.pending_verify_tokens.len() {
            self.token_history
                .extend_from_slice(&self.pending_verify_tokens[..accepted_len]);
        }
        self.pos = start + accepted_len;
        Ok(())
    }
    /// 현재 `pos`에서 내장 DFly2.1로 `k`개 토큰을 투기 드래프트한다.
    pub fn draft_dfly(
        &self,
        anchor: u32,
        target_hidden: &[f32],
        k: usize,
    ) -> Result<crate::hy41_dfly::DflyDraft> {
        let start = self.pos;
        self.dfly
            .draft(&self.exec, self.exec.w, anchor, target_hidden, start, k)
    }
    /// 동적 K 드래프트(`confidence < floor`에서 절단, 반환 길이 `0..=max_k`).
    pub fn draft_dfly_dynamic(
        &self,
        anchor: u32,
        target_hidden: &[f32],
        max_k: usize,
        floor: f32,
    ) -> Result<crate::hy41_dfly::DflyDraft> {
        let start = self.pos;
        self.dfly.draft_dynamic(
            &self.exec,
            self.exec.w,
            anchor,
            target_hidden,
            start,
            max_k,
            floor,
        )
    }
    fn forward_tokens_impl(
        &mut self,
        token_ids: &[u32],
        defer: bool,
        want_hidden: bool,
        overrides: &[(usize, &[f32])],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let m = token_ids.len();
        check_rows(m)?;
        if self.pos + m > self.cap {
            return Err(format!(
                "Hy41 E2E 컨텍스트 초과: pos={} M={m} cap={}",
                self.pos, self.cap
            ));
        }
        if token_ids.iter().any(|&t| t as usize >= VOCAB) {
            return Err("Hy41 E2E 토큰 ID 범위 오류".into());
        }
        let t_all = Instant::now();
        let start = self.pos;
        if let Some(eng) = self.engram.as_mut() {
            eng.begin_prefetch(&self.token_history, token_ids, start);
        }
        if overrides.is_empty() {
            self.exec.embed_tokens(token_ids)?;
        } else {
            self.exec.embed_tokens_with_overrides(token_ids, overrides)?;
        }
        for layer in 0..HY41_NUM_LAYERS {
            if let Some(eng) = self.engram.as_mut() {
                if let Some(ew) = self.exec.w.layers[layer].engram.as_ref() {
                    eng.apply_layer(
                        layer,
                        &mut self.exec,
                        ew,
                        &self.token_history,
                        token_ids,
                        start,
                    )?;
                }
            }
            if defer {
                self.exec.run_attn_block_defer(layer, start, m)?;
            } else {
                self.exec.run_attn_block(layer, start, m)?;
            }
            if layer == 0 {
                self.exec.run_l0_dense_mlp(m)?;
            } else {
                self.run_moe_layer(layer, m)?;
            }
        }
        let logits_addr = self.exec.run_head(m)?;
        let mut hidden_raw = if want_hidden {
            let mut raw = vec![0u8; m * D * 4];
            self.driver
                .memcpy_d2h_async_at(&mut raw, self.exec.x.as_raw(), self.exec.stream())
                .map_err(err)?;
            Some(raw)
        } else {
            None
        };
        let mut raw = vec![0u8; m * VOCAB * 4];
        self.driver
            .memcpy_d2h_async_at(&mut raw, logits_addr, self.exec.stream())
            .map_err(err)?;
        self.exec.stream().synchronize().map_err(err)?;
        self.cache.flush_promotions()?;
        if !defer {
            self.token_history.truncate(start);
            self.token_history.extend_from_slice(token_ids);
            self.pos += m;
        } else {
            self.pending_verify_tokens.clear();
            self.pending_verify_tokens.extend_from_slice(token_ids);
        }
        self.exec.profile.borrow_mut().forward_wall_ms +=
            t_all.elapsed().as_secs_f64() * 1e3;
        let hidden = hidden_raw
            .as_mut()
            .map(|b| fp32(b))
            .unwrap_or_default();
        Ok((fp32(&raw), hidden))
    }

    /// `HY41_DUMP_HEATMAP` 활성 시 41층×512전문가 라우팅 히트맵 JSON을 기록한다.
    pub fn dump_routing_heatmap(&self) {
        let Some(path) = self.heatmap_path.as_deref() else {
            return;
        };
        if self.routing_counts.is_empty() || self.routing_tokens == 0 {
            return;
        }
        let mut layers_json = Vec::with_capacity(self.routing_counts.len());
        for (li, cnts) in self.routing_counts.iter().enumerate() {
            let layer = li + 1;
            let mut gate_codes = [0u32; HY41_NUM_EXPERTS];
            let mut down_codes = [0u32; HY41_NUM_EXPERTS];
            if let Some(table) = self.index.layer(layer) {
                for e in 0..HY41_NUM_EXPERTS {
                    gate_codes[e] = table.gate_up[e].code_id;
                    down_codes[e] = table.down[e].code_id;
                }
            }
            layers_json.push(serde_json::json!({
                "layer": layer,
                "counts": cnts.as_slice(),
                "gate_codes": gate_codes.as_slice(),
                "down_codes": down_codes.as_slice(),
            }));
        }
        let doc = serde_json::json!({
            "total_routed_tokens": self.routing_tokens,
            "num_layers": self.routing_counts.len(),
            "num_experts": HY41_NUM_EXPERTS,
            "layers": layers_json,
        });
        if let Ok(s) = serde_json::to_string(&doc) {
            let _ = std::fs::write(path, s);
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for Hy41E2eExecutor<'_, '_> {
    fn drop(&mut self) {
        // 필드 해제 순서상 팩(mmap)이 캐시보다 먼저 풀리므로 백그라운드 변환을 먼저 멈춘다.
        self.cache.shutdown_background();
        self.dump_routing_heatmap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::Path;

    #[test]
    fn prefix_reuse_checkpoint_and_resume_rules() {
        assert_eq!(reuse_checkpoint_for(0, 8192), None);
        assert_eq!(reuse_checkpoint_for(8192, 8192), None, "8192토큰은 체크포인트 0 → 재사용 없음");
        assert_eq!(reuse_checkpoint_for(8193, 8192), Some(8192));
        assert_eq!(reuse_checkpoint_for(32768, 8192), Some(24576), "같은 프롬프트 재전송도 1토큰 이상 프리필");
        assert_eq!(reuse_checkpoint_for(32769, 8192), Some(32768));
        assert_eq!(reuse_checkpoint_for(16384, 512), Some(15872), "16행 경로 간격 512");
        assert_eq!(reuse_checkpoint_for(100, 0), Some(99), "간격 0 방어");
        let hist: Vec<u32> = (0..2000).collect();
        let mut p2: Vec<u32> = (0..1500).collect();
        p2.extend([7, 7, 7]);
        assert_eq!(reuse_resume_point(Some(1024), &hist, &p2), Some(1024));
        assert_eq!(reuse_resume_point(None, &hist, &p2), None);
        assert_eq!(reuse_resume_point(Some(1024), &hist, &p2[..1024]), None, "c == 프롬프트 길이");
        let mut div = p2.clone();
        div[1023] = 9;
        assert_eq!(reuse_resume_point(Some(1024), &hist, &div), None, "c 이전 불일치");
        div[1023] = 1023;
        div[1024] = 9;
        assert_eq!(reuse_resume_point(Some(1024), &hist, &div), Some(1024), "c 이후 불일치는 재프리필 구간");
        assert_eq!(reuse_resume_point(Some(1024), &hist[..1000], &p2), None, "히스토리 부족");
    }

    #[test]
    fn idx_wide_tree_pointer_is_8byte_aligned_for_odd_counts() {
        let out_len = 512 * 64 * 256 * 4; // 32 MiB (wd.out)
        for &m in &[1usize, 15, 16, 17, 181, 255, 511, 512] {
            let head = m * (2048 + 16 + 3 * 128) * 4;
            assert_eq!(head % 8, 0);
            for &count in &[2049usize, 2051, 8191, 28717, 29999, 30001, 32767, 32768] {
                let (sub, score_bytes) = idx_wide_sub_and_score_bytes(out_len, head, m, count);
                assert!(sub > 0, "m={m} count={count}");
                assert!(sub <= m);
                assert_eq!(score_bytes % 8, 0, "8바이트 정렬 필수: m={m} count={count} sub={sub}");
                assert!(score_bytes >= sub * count * 4);
                assert!(head + score_bytes + sub * idx_tree_bytes(count) <= out_len);
            }
        }
    }

    #[test]
    fn rows_and_shapes() {
        assert!(check_rows(0).is_err());
        for m in 1..=16 {
            check_rows(m).unwrap()
        }
        assert!(check_rows(17).is_err());
        assert!(check_shape("kv", &[512, 14336], &[14336, 512]).is_err());
    }
    #[test]
    fn kv_rotation_signs_and_blocks() {
        let mut w = vec![0f32; 256 * 256];
        w[128 * 256 + 129] = 128.;
        let mut input = [0; 32];
        input[16] = 1;
        let mut output = [0; 32];
        output[16] = 2;
        unrotate(&mut w, 256, &input, &output).unwrap();
        for i in 0..256 {
            for j in 0..256 {
                let expected = if i < 128 || j < 128 {
                    0.
                } else if (i == 129) ^ (j == 128) ^ (j % 2 == 1) {
                    -1.
                } else {
                    1.
                };
                assert_eq!(w[i * 256 + j], expected);
            }
        }
    }
    pub(super) fn read(e: &Hy41Exec<'_, '_>, addr: u64, n: usize) -> Vec<f32> {
        let mut b = vec![0; n * 4];
        e.driver
            .memcpy_d2h_async_at(&mut b, addr, e.stream())
            .unwrap();
        e.stream().synchronize().unwrap();
        fp32(&b)
    }
    type Values = BTreeMap<&'static str, Vec<f32>>;
    fn run(e: &mut Hy41Exec<'_, '_>, tokens: &[u32], width: usize) -> Result<Values> {
        let mut out = Values::new();
        for (chunk, t) in tokens.chunks(width).enumerate() {
            let (m, pos) = (t.len(), width * chunk);
            e.embed_tokens(t)?;
            e.run_attn_block(0, pos, m)?;
            e.run_l0_dense_mlp(m)?;
            out.entry("l0")
                .or_default()
                .extend(read(e, e.streams(), m * 4 * D));
            let logits = e.run_head(m)?;
            out.entry("logits")
                .or_default()
                .extend(read(e, logits, m * VOCAB));
            e.run_attn_block(1, pos, m)?;
            out.entry("l1")
                .or_default()
                .extend(read(e, e.streams(), m * 4 * D));
            let r = e.run_shared_and_router(1, m)?;
            out.entry("shared")
                .or_default()
                .extend(read(e, r.shared, m * D));
            out.entry("routed")
                .or_default()
                .extend(read(e, r.routed_in, m * 1536));
            out.entry("weights")
                .or_default()
                .extend(read(e, r.top_w, m * 16));
            out.entry("ids").or_default().extend(
                read(e, r.top_ids, m * 16)
                    .iter()
                    .map(|x| x.to_bits() as f32),
            );
            // L1의 라우팅 전문가와 Engram은 코어 샤드 범위 밖이다. L1 어텐션 출력을 L2에 직접 전달한다.
            e.run_attn_block(2, pos, m)?;
            out.entry("l2")
                .or_default()
                .extend(read(e, e.streams(), m * 4 * D));
        }
        Ok(out)
    }
    /// 전문가·Engram 없이 실제 42개 어텐션의 그래프, SWA 수락, DSA INT8, DFly 공유를 분리한다.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "GPU0 및 3.05bpw 코어·DFly 필요"]
    fn hy41_kvb_verify_window() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR").map_err(err)?;
        let dir = Path::new(&root);
        let d = CudaDriver::load().map_err(err)?;
        d.init().map_err(err)?;
        let ctx = d.primary_ctx_retain(0).map_err(err)?;
        d.ctx_set_current(ctx).map_err(err)?;
        {
            let w = Hy41CoreWeights::load_core_only(dir, &d, ctx)?;
            let pack = Fitq2Pack::open_matching(dir, |m| hy41_shards(m, true)).map_err(err)?;
            let mut ar = Hy41Exec::new(&d, &w, 16)?;
            let mut verify = Hy41Exec::new(&d, &w, 16)?;
            let ids = [100, 200, 300];
            let mut seq = vec![Vec::new(); w.layers.len()];
            let mut win = vec![Vec::new(); w.layers.len()];
            for (e, outputs, width) in [(&mut ar, &mut seq, 1), (&mut verify, &mut win, 3)] {
                e.set_kv_b_bf16(true);
                e.set_kv_int8(true);
                e.prewarm_kv_caches(12)?;
                assert!(e.use_graph && e.cache.iter().flatten().all(|c| c.kv_sign != 0));
                // 앞선 한 행을 둬 검증창 내부와 과거 캐시를 함께 읽는다.
                e.embed_tokens(&[120000])?;
                for l in 0..w.layers.len() { e.run_attn_block(l, 0, 1)?; }
                for (r, chunk) in ids.chunks(width).enumerate() {
                    e.embed_tokens(chunk)?;
                    for (l, out) in outputs.iter_mut().enumerate() {
                        if width == 1 {
                            e.run_attn_block(l, 1+r, 1)?;
                        } else {
                            e.run_attn_block_defer(l, 1, 3)?;
                        }
                        out.extend(read(e, e.streams(), width*4*D));
                    }
                }
                if width == 3 { e.commit_verify_accept(1, 3)?; }
            }
            let mut bad = 0;
            for dsa in [false, true] {
                let (mut n, mut count, mut diff, mut kv_diff, mut kv_bytes) = (0, 0, 0, 0, 0);
                let mut worst = 1.0f64;
                for (l, _) in w.layers.iter().enumerate().filter(|(_, l)| l.is_dsa == dsa) {
                    n += 1;
                    let (x, y) = (&seq[l], &win[l]);
                    assert!(x.iter().chain(y).all(|v| v.is_finite()));
                    worst = worst.min(metrics(x,y).0);
                    count += x.len();
                    diff += x.iter().zip(y).filter(|(a,b)| a.to_bits() != b.to_bits()).count();
                    let snapshot = |e: &Hy41Exec<'_, '_>| {
                        let c = e.cache[l].as_ref().unwrap();
                        assert_eq!(c.end, 4);
                        let mut v = read(e, c.kv.as_raw(), if dsa { 576 } else { 4*576 });
                        if dsa {
                            v.extend(read(e, c.kv_scales.as_ref().unwrap().as_raw(), 36));
                        }
                        v
                    };
                    let (a, b) = (snapshot(&ar), snapshot(&verify));
                    if !dsa {
                        let stage = verify.cache[l].as_ref().unwrap().swa_stage.as_ref().unwrap();
                        assert_eq!(bytes(&b[576..]), bytes(&read(&verify, stage.as_raw(), 3*576)));
                    }
                    kv_bytes += bytes(&a).len();
                    kv_diff += bytes(&a).iter().zip(bytes(&b)).filter(|(a,b)| a != b).count();
                }
                eprintln!("HY41_KVB_WINDOW dsa={dsa} layers={n} min_cos={worst:.12} diff={diff}/{count} kv_byte_diff={kv_diff}/{kv_bytes}");
                assert_eq!(n, if dsa { 12 } else { 30 });
                bad += diff + kv_diff;
            }
            // 두 캐시에서 각각 같은 앵커로 실제 5층 DFly를 호출하고 제안·신뢰도를 대조한다.
            let dfly = crate::hy41_dfly::Hy41Dfly::new(&d, &pack, ar.stream())?;
            // AR 장치 버퍼에는 마지막 1행만 유효하므로 누적한 3행에서 같은 위치를 뽑는다.
            let a = dfly.draft(&ar, &w, 400, &seq.last().unwrap()[8*D..9*D], 4, 2)?;
            let b = dfly.draft(&verify, &w, 400, &win.last().unwrap()[8*D..9*D], 4, 2)?;
            eprintln!("HY41_KVB_DFLY ar={:?}/{:?} verify={:?}/{:?}", a.drafts, a.confidences, b.drafts, b.confidences);
            assert_eq!(a.drafts, b.drafts);
            assert_eq!(bytes(&a.confidences), bytes(&b.confidences));
            assert_eq!(bad, 0);
        }
        d.primary_ctx_release(0).map_err(err)?;
        Ok(())
    }
    /// 실물 L0 전체 32헤드. 가중치 복원과 회전 항등은 KV 양자화 오차를 섞지 않고 검증한다.
    #[test]
    #[ignore = "GPU0 및 3.05bpw 코어 샤드 필요"]
    fn hy41_kvb_fq_identity() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR").map_err(err)?;
        let pack = Fitq2Pack::open_selected(Path::new(&root), &[0, 1]).map_err(err)?;
        let w = host_linear(&pack, "model.layers.0.self_attn.kv_b_proj.weight")?;
        const H: usize = 32;
        const N: usize = H * 448;
        const W: usize = H * 256;
        let HostKvb::Fq5(raw) = prepare_kvb(&pack, &w, H, true)? else {
            return Err("fq5 경로 비활성".into());
        };
        let bf = |a: &[f32]| -> Vec<u8> {
            a.iter().flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes()).collect()
        };
        let orig = unpack_kv(&pack, &w, H, false)?;
        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let ctx = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(ctx).map_err(err)?;
        {
            let k = Kernels::new(&driver)?;
            let put = |v: &[u8]| upload(&driver, &k.st, v);
            let get = |b: &DeviceBuf<'_>| -> Result<Vec<u8>> {
                let mut v = vec![0; b.len()];
                b.copy_to_host(&mut v, &k.st).map_err(err)?;
                k.st.synchronize().map_err(err)?;
                Ok(v)
            };
            let fq = put(&raw)?;
            let tmp = driver.mem_alloc(N * 512 * 2).map_err(err)?;
            k.raw(&k.mla, "hy41_kvb_unpack_kernel", N/8, 1, 128,
                args![fq.as_raw(), tmp.as_raw(), N as i32])?;
            let ref_b = bf(&unpack_kv(&pack, &w, H, true)?);
            let diff = get(&tmp)?.chunks_exact(2).zip(ref_b.chunks_exact(2)).filter(|(a,b)| a != b).count();
            eprintln!("HY41_KVB_PREFILL bf16_diff={diff}/{}", N * 512);
            assert_eq!(diff, 0);
            let mut seed = 1777u32;
            let mut rnd = |n| -> Vec<f32> {
                (0..n).map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as i32 as f32 / 2147483648.
                }).collect()
            };
            let q = put(bytes(&rnd(3*W)))?;
            let gate = put(bytes(&rnd(3*W)))?;
            let sink = put(bytes(&rnd(H)))?;
            let latent = put(bytes(&rnd(3*512)))?;
            let pe = put(bytes(&rnd(3*64)))?;
            let pos = put(&[0,0,0,0, 1,0,0,0, 2,0,0,0])?;
            let cache = driver.mem_alloc(3 * 576 * 4).map_err(err)?;
            let append = || k.launch(Hy41MlaKvAppendI8, 18, 3, 32, args![
                latent.as_raw(), pe.as_raw(), pos.as_raw(), cache.as_raw(), 0u64, 3i32, 0i32]);
            let decode = |b: u64, mode: i32, m: usize| -> Result<Vec<u8>> {
                let out = driver.mem_alloc(m*W*4).map_err(err)?;
                let off = ((3-m)*4) as u64;
                k.launch(Hy41GatedMlaDecode, H, m, 256, args![
                    q.as_raw()+off*W as u64, gate.as_raw()+off*W as u64, b, sink.as_raw(),
                    cache.as_raw(), 0u64, 0u64, 0u64, pos.as_raw()+off, 0u64, out.as_raw(), mode, 0i32])?;
                get(&out)
            };
            append()?;
            let fp = decode(put(bytes(&orig))?.as_raw(), 3, 3)?;
            let old = decode(put(&bf(&orig))?.as_raw(), 11, 3)?;
            k.rotate_kv(latent.as_raw(), fq.as_raw()+fq.len() as u64-64, 3)?;
            append()?;
            let got = decode(fq.as_raw(), 35, 3)?;
            let last = decode(fq.as_raw(), 35, 1)?;
            let a = metrics(&fp32(&got), &fp32(&fp)).0;
            let b = metrics(&fp32(&got), &fp32(&old)).0;
            let same = got[8*W..] == last;
            eprintln!("HY41_KVB_IDENTITY fp32_cos={a:.10} bf16_cos={b:.10} m1_eq_m3={same}");
            assert!(a >= 0.99999 && b >= 0.99999 && same);
        }
        driver.primary_ctx_release(0).map_err(err)?;
        Ok(())
    }
    /// 프리필 exact BF16: 행 독립 GEMV(기준) vs BF16 캐스트 + cuBLAS TC GEMM 정합(cos ≥ 0.99999).
    /// 실행 예: CUDA_VISIBLE_DEVICES=0 cargo test -p ds-cuda --release --lib hy41_pf_exact_cublas_parity -- --ignored --nocapture
    #[test]
    #[ignore = "GPU0 필요"]
    fn hy41_pf_exact_cublas_parity() -> Result<()> {
        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let ctx = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(ctx).map_err(err)?;
        {
            let k = Kernels::new(&driver)?;
            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            let mut rnd = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            };
            for &(m, n) in &[(256usize, 1024usize), (256, 576), (512, 512), (48, 1024)] {
                let kd = D;
                let w: Vec<u16> = (0..n * kd).map(|_| f32_to_bf16_rne((rnd() * 0.05) as f32)).collect();
                let x: Vec<f32> = (0..m * kd).map(|_| (rnd() * 3.0) as f32).collect();
                // SAFETY: u16 슬라이스를 바이트로 재해석한다(패딩 없음).
                let wb = unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), w.len() * 2) };
                let (dw, dx) = (upload(&driver, &k.st, wb)?, upload(&driver, &k.st, bytes(&x))?);
                let (y0, y1) = (driver.mem_alloc(m * n * 4).map_err(err)?, driver.mem_alloc(m * n * 4).map_err(err)?);
                let scratch = driver.mem_alloc(m * MAX_K).map_err(err)?;
                let bf = Hy41ExactDtype::Bf16;
                k.exact(dw.as_raw(), bf, dx.as_raw(), y0.as_raw(), m, n, kd)?;
                k.exact_wide(dw.as_raw(), bf, dx.as_raw(), y1.as_raw(), m, n, kd, scratch.as_raw())?;
                let (mut h0, mut h1) = (vec![0u8; m * n * 4], vec![0u8; m * n * 4]);
                y0.copy_to_host(&mut h0, &k.st).map_err(err)?;
                y1.copy_to_host(&mut h1, &k.st).map_err(err)?;
                driver.stream_synchronize(&k.st).map_err(err)?;
                let (a, b) = (fp32(&h0), fp32(&h1));
                let worst = (0..m)
                    .map(|r| metrics(&a[r * n..(r + 1) * n], &b[r * n..(r + 1) * n]).0)
                    .fold(1f64, f64::min);
                let (cos, maxd) = metrics(&a, &b);
                eprintln!("HY41_PF_CUBLAS m={m} n={n} k={kd} cos={cos:.8} row_min={worst:.8} max_abs={maxd:.5} cublas={}", k.cb().is_some());
                assert!(k.cb().is_some(), "cuBLAS 미로드");
                assert!(worst >= 0.99999, "cos {worst} < 0.99999");
            }
        }
        driver.primary_ctx_release(0).map_err(err)?;
        Ok(())
    }
    /// DSA 인덱서 다중 CTA(풀 16개당 점수 CTA + 2048풀 청크 Top-512 → 4:1 트리) vs 기존 행당 1 CTA의
    /// `sel` 비트 동일(V=512..32768 × M=1/3/16/64, 동점: 0 점수 행·0 키·중복 키·음수 헤드 가중·가시 풀 차등),
    /// 128K(V=33024) 커널 시간, 풀 키 RoPE 풀 행 표 = 기존 절대 위치 표(pos3=4·풀) 비트 동일.
    /// 실행 예: CUDA_VISIBLE_DEVICES=0 cargo test -p ds-cuda --release --lib hy41_idx_multi_cta_parity -- --ignored --nocapture
    #[test]
    #[ignore = "GPU0 필요"]
    fn hy41_idx_multi_cta_parity() -> Result<()> {
        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let ctx = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(ctx).map_err(err)?;
        let mut bad = 0usize;
        {
            let d = &driver;
            let k = Kernels::new(d)?;
            let mut seed = 0x2545_F491_4F6C_DD1Du64;
            let mut rnd = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
            };
            let ints = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let get = |b: &DeviceBuf<'_>, n: usize| -> Result<Vec<u8>> {
                let mut h = vec![0u8; n * 4];
                b.copy_to_host(&mut h, &k.st).map_err(err)?;
                d.stream_synchronize(&k.st).map_err(err)?;
                Ok(h)
            };
            let alloc = |n: usize| d.mem_alloc(n.max(8)).map_err(err);
            // 풀 키: 11번째마다 0 키(점수 0 동점), 7번째마다 7칸 앞 키 복제(같은 점수 쌍).
            let make_keys = |v: usize, rnd: &mut dyn FnMut() -> f32| {
                let mut keys = vec![0f32; v * 128];
                for p in 0..v {
                    for i in 0..128 {
                        keys[p * 128 + i] = match p {
                            _ if p % 11 == 5 => 0.0,
                            _ if p % 7 == 3 && p >= 7 => keys[(p - 7) * 128 + i],
                            _ => rnd(),
                        };
                    }
                }
                keys
            };
            for &v in &[512usize, 2048, 4096, 16384, 32768] {
                let dkeys = upload(d, &k.st, bytes(&make_keys(v, &mut rnd)))?;
                for &m in &[1usize, 3, 16, 64] {
                    // 행 r%5==4는 q=0(전 풀 점수 0 → 풀 번호 타이브레이크만으로 선택), r%3==2는 가시 풀 v/3.
                    let q: Vec<f32> = (0..m * 2048).map(|i| if i / 2048 % 5 == 4 { 0.0 } else { rnd() }).collect();
                    let w: Vec<f32> = (0..m * 16).map(|_| rnd()).collect();
                    let pos: Vec<i32> = (0..m)
                        .map(|r| (4 * if r % 3 == 2 { v / 3 } else { v.saturating_sub(r) } + 3) as i32)
                        .collect();
                    let (dq, dw, dp) = (upload(d, &k.st, bytes(&q))?, upload(d, &k.st, bytes(&w))?, upload(d, &k.st, &ints(&pos))?);
                    let (s0, sel0) = (alloc(m * v * 4)?, alloc(m * 512 * 4)?);
                    let (a, b, sel1) = (alloc(m * v * 4)?, alloc(m * idx_tree_bytes(v))?, alloc(m * 512 * 4)?);
                    k.launch(Hy41IdxScoreSelect, m, 1, 512, args![
                        dq.as_raw(), dkeys.as_raw(), dw.as_raw(), dp.as_raw(), s0.as_raw(), sel0.as_raw(), v as i32, 0i32
                    ])?;
                    k.idx_multi(dq.as_raw(), dkeys.as_raw(), dw.as_raw(), dp.as_raw(), a.as_raw(), b.as_raw(), sel1.as_raw(), m, v)?;
                    let (h0, h1) = (get(&sel0, m * 512)?, get(&sel1, m * 512)?);
                    let diff = h0.chunks_exact(4).zip(h1.chunks_exact(4)).filter(|(x, y)| x != y).count();
                    let pad = h1.chunks_exact(4).filter(|x| i32::from_le_bytes((*x).try_into().unwrap()) < 0).count();
                    eprintln!("HY41_IDX_MULTI v={v} m={m} levels={} diff={diff}/{} pad={pad}", {
                        let (mut n, mut l) = (v, 1);
                        while n > IDX_CHUNK { n = n.div_ceil(IDX_CHUNK) * 512; l += 1; }
                        l
                    }, m * 512);
                    bad += diff;
                }
            }
            // 128K 커널 시간(cap 132096 → 풀 33024, 호스트 발행 포함 10회 평균): 디코드 M=1, 검증 M=3,
            // 프리필 sub=128행 vs 기존 16행 그룹 8회.
            let v = 33024usize;
            let dkeys = upload(d, &k.st, bytes(&make_keys(v, &mut rnd)))?;
            for &m in &[1usize, 3, 128] {
                let q: Vec<f32> = (0..m * 2048).map(|_| rnd()).collect();
                let w: Vec<f32> = (0..m * 16).map(|_| rnd()).collect();
                let pos: Vec<i32> = (0..m).map(|r| (4 * v - m + r) as i32).collect();
                let (dq, dw, dp) = (upload(d, &k.st, bytes(&q))?, upload(d, &k.st, bytes(&w))?, upload(d, &k.st, &ints(&pos))?);
                let (s0, sel0) = (alloc(m.min(ROWS) * v * 4)?, alloc(m * 512 * 4)?);
                let (a, b, sel1) = (alloc(m * v * 4)?, alloc(m * idx_tree_bytes(v))?, alloc(m * 512 * 4)?);
                let old = || -> Result<()> {
                    for r0 in (0..m).step_by(ROWS) {
                        let (g, o) = (ROWS.min(m - r0), r0 as u64);
                        k.launch(Hy41IdxScoreSelect, g, 1, 512, args![
                            dq.as_raw() + o * 2048 * 4, dkeys.as_raw(), dw.as_raw() + o * 16 * 4, dp.as_raw() + o * 4,
                            s0.as_raw(), sel0.as_raw() + o * 512 * 4, v as i32, 0i32
                        ])?;
                    }
                    Ok(())
                };
                let new = || k.idx_multi(dq.as_raw(), dkeys.as_raw(), dw.as_raw(), dp.as_raw(), a.as_raw(), b.as_raw(), sel1.as_raw(), m, v);
                let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
                    f()?;
                    d.stream_synchronize(&k.st).map_err(err)?;
                    let t = Instant::now();
                    for _ in 0..10 {
                        f()?;
                    }
                    d.stream_synchronize(&k.st).map_err(err)?;
                    Ok(t.elapsed().as_secs_f64() * 1e3 / 10.0)
                };
                let (t0, t1) = (time(&old)?, time(&new)?);
                let diff = get(&sel0, m * 512)?.chunks_exact(4).zip(get(&sel1, m * 512)?.chunks_exact(4)).filter(|(x, y)| x != y).count();
                eprintln!("HY41_IDX_TIME v={v} m={m} old_ms={t0:.3} multi_ms={t1:.3} speedup={:.1}x diff={diff}", t0 / t1);
                bad += diff;
            }
            // RoPE: 풀 행 표(1D, pos3 없음) vs 기존 절대 위치 표(4의 배수 행만 채움) + pos3=4·풀.
            let (np, first) = (96usize, 777usize);
            let cap = (first + np) * 4;
            let mut full = vec![0f32; cap * 64];
            for (p, row) in full.chunks_exact_mut(64).enumerate().step_by(4) {
                for i in 0..32 {
                    let (s, c) = (p as f32 * (1. / 1e7f32.powf(i as f32 / 32.))).sin_cos();
                    (row[2 * i], row[2 * i + 1]) = (c, s);
                }
            }
            let val: Vec<f32> = (0..np * 512).map(|_| rnd() * 2.0).collect();
            let gate: Vec<f32> = (0..np * 512).map(|_| rnd() * 3.0).collect();
            let ape: Vec<f32> = (0..512).map(|_| rnd()).collect();
            let norm: Vec<f32> = (0..128).map(|_| 1.0 + rnd() * 0.5).collect();
            let p3: Vec<i32> = (0..np).flat_map(|r| [4 * (first + r) as i32; 3]).collect();
            let (dv, dg) = (upload(d, &k.st, bytes(&val))?, upload(d, &k.st, bytes(&gate))?);
            let (da, dn) = (upload(d, &k.st, bytes(&ape))?, upload(d, &k.st, bytes(&norm))?);
            let (tc, tf) = (upload(d, &k.st, bytes(&idx_rope_table(cap)))?, upload(d, &k.st, bytes(&full))?);
            let dp3 = upload(d, &k.st, &ints(&p3))?;
            let (k0, k1) = (alloc(cap / 4 * 128 * 4)?, alloc(cap / 4 * 128 * 4)?);
            for (t, p, out) in [(tf.as_raw(), dp3.as_raw(), &k0), (tc.as_raw(), 0u64, &k1)] {
                k.launch(Hy41IdxPoolKey, np, 1, 128, args![
                    dv.as_raw(), dg.as_raw(), da.as_raw(), dn.as_raw(), t, p, out.as_raw(), first as i32, 0i32
                ])?;
            }
            let span = first * 128 * 4..cap / 4 * 128 * 4;
            let (h0, h1) = (get(&k0, cap / 4 * 128)?, get(&k1, cap / 4 * 128)?);
            let diff = h0[span.clone()].chunks_exact(4).zip(h1[span].chunks_exact(4)).filter(|(x, y)| x != y).count();
            eprintln!("HY41_IDX_ROPE pools={np} first={first} table_mib(128K) {:.1}->{:.1} diff={diff}/{}",
                (132096 * 64 * 4) as f64 / 1048576.0, (33024 * 64 * 4) as f64 / 1048576.0, np * 128);
            bad += diff;
        }
        driver.primary_ctx_release(0).map_err(err)?;
        assert_eq!(bad, 0, "다중 CTA·RoPE 표 비트 불일치");
        Ok(())
    }
    pub(super) fn metrics(a: &[f32], b: &[f32]) -> (f64, f64) {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut x2, mut y2, mut max) = (0., 0., 0., 0f64);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (x as f64, y as f64);
            dot += x * y;
            x2 += x * x;
            y2 += y * y;
            max = max.max((x - y).abs());
        }
        (dot / (x2 * y2).sqrt(), max)
    }
    fn top(a: &[f32]) -> Vec<usize> {
        a.chunks_exact(VOCAB)
            .map(|r| {
                r.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            })
            .collect()
    }
    // 실행 예: flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 cargo test -p ds-cuda
    // --release --lib hy41_phase1_golden -- --ignored --nocapture
    // HxFile 기본 생성자는 27개 파일을 모두 열므로 00·01의 오프셋만 구성하고
    // 공식 weight(), table_rows(), fwht_fp64_cpu와 원본 HyV4Flash 모듈을 그대로 호출한다.
    const REFERENCE: &str = r#"
import sys,json,mmap,torch
from pathlib import Path
from types import SimpleNamespace
from fitq.format.reader import HxFile
from fitq.format.codes import snapshot_of
from fitq.convert.families import hy_v4_flash as H
root,dest=map(Path,sys.argv[1:])
torch.set_grad_enabled(False)
torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32=False
meta=json.loads((root/'fitq_manifest.json').read_text())
tc=SimpleNamespace(**json.loads((root/'config.json').read_text())['text_config'])
# 부분 샤드 전용 파일 매핑. 행 해석과 역회전은 원본 FITQ 리더에서 실행한다.
hx=HxFile.__new__(HxFile)
hx.version=2
hx.snapshot=snapshot_of(meta['meta'])
hx.device=torch.device('cpu')
hx.tensors={k:v for k,v in meta['tensors'].items() if v['shard']<2}
hx.skipped={}
hx._shard_mms=[]
hx._v2_part_offsets={}
for i in range(2):
    with (root/f'model-{i+1:05d}-of-00027.safetensors').open('rb') as f:
        mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
    hx._shard_mms.append(mm)
    start=8+int.from_bytes(mm[:8],'little')
    header=json.loads(mm[8:start])
    for name,e in hx.tensors.items():
        if e['shard']==i:
            loc=hx._v2_part_offsets[name]={}
            for p,key in e['parts'].items():
                a,b=header[key]['data_offsets']
                loc[p]=(a+start,b-a)
def dump(name,t):
    t.float().cpu().contiguous().numpy().tofile(dest/name)
from fitq.format.hadamard import fwht_fp64_cpu
from fitq.format.header import unpack_signs
for i in range(3):
    name=f'model.layers.{i}.self_attn.kv_b_proj.weight'
    e=hx.entry(name)
    r=hx.rotated(name)
    ni=hx.signs(e['sign_in'])
    no=unpack_signs(hx._raw(name,'out_signs'),r.shape[0],name)
    u=fwht_fp64_cpu(r[None],1.-2.*ni.float(),128,True)[0]
    v=fwht_fp64_cpu(u.T[None],1.-2.*no.float(),128,True)[0].T.float()
    dump('fwht'+str(i),v)
def load(m,prefix):
    for k,v in m.named_parameters():
        w=hx.weight(prefix+'.'+k)
        if k=='kv_b_proj.weight': dump('kv'+prefix.split('.')[2],w)
        v.copy_(w)
    return m.cuda()
def sub(h,i,attn):
    p=f'model.layers.{i}.'
    hc=load(H.HyV4FlashHCLayer(3072,4,tc.rms_norm_eps,tc.hc_eps,tc.hc_magnitude),p+('hc_attn_layer' if attn else 'hc_mlp_layer'))
    x,post=hc.pre(h)
    x=load(H.HyV4FlashRMSNorm(3072),p+('input_layernorm' if attn else 'post_attention_layernorm'))(x)
    if attn:
        f=H._precompute_freqs_cis(64,h.size(1),1e4 if i==2 else 1e7,'cuda')
        y=load(H.HyV4FlashAttention(tc,i,i==2),p+'self_attn')(x,f)
    elif i==0:
        y=load(H.HyV4FlashDenseMLP(tc),p+'mlp')(x)
    else:
        dump('shared',load(H.HyV4FlashSharedExperts(tc),p+'mlp.shared_experts')(x))
        dump('routed',torch.nn.functional.linear(x,hx.weight(p+'mlp.routed_expert_down_proj.weight').cuda()))
        _,w,ids=load(H.HyV4FlashTopKRouter(tc),p+'mlp.gate')(x)
        dump('ids',ids)
        dump('weights',w)
        return
    return hc.post(y,h,post)
h=hx.table_rows('model.embed_tokens.weight',[120000,100,200,300]).cuda()[None,:,None,:].repeat(1,1,4,1)
h=sub(sub(h,0,True),0,False)
dump('l0',h)
x=load(H.HyV4FlashHCHead(3072,4,tc.rms_norm_eps,tc.hc_eps),'model.hc_head')(h)
x=load(H.HyV4FlashRMSNorm(3072),'model.norm')(x)
logits=torch.nn.functional.linear(x,hx.weight('lm_head.weight').cuda())
dump('logits',logits)
h=sub(h,1,True)
dump('l1',h)
sub(h,1,False)
dump('l2',sub(h,2,True))

"#;

    struct Dumps(std::path::PathBuf);
    impl Drop for Dumps {
        fn drop(&mut self) {
            if let Err(e) = std::fs::remove_dir_all(&self.0) {
                eprintln!("참조 덤프 정리 실패 {:?}: {e}", self.0);
            }
        }
    }
    fn generate(root: &str) -> Result<Dumps> {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("hy41-ref-{}", std::process::id()));
        std::fs::create_dir(&folder).map_err(err)?;
        let dumps = Dumps(folder);
        let fitq =
            std::env::var("HY41_FITQ_DIR").unwrap_or_else(|_| "/projects/tools/fitq2".into());
        let status = std::process::Command::new(Path::new(&fitq).join(".venv/bin/python"))
            .env("PYTHONPATH", &fitq)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .args(["-c", REFERENCE, root])
            .arg(&dumps.0)
            .status()
            .map_err(err)?;
        if !status.success() {
            return Err(format!("Hy41 참조 생성 실패 {status}"));
        }
        Ok(dumps)
    }

    #[test]
    #[ignore = "실제 Hy41 샤드 00·01, GPU0 잠금 및 PyTorch 참조 필요"]
    fn hy41_phase1_golden() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let refs = generate(&root)?;
        let reference = |name: &str| fp32(&std::fs::read(refs.0.join(name)).unwrap());
        let d = CudaDriver::load().map_err(err)?;
        d.init().map_err(err)?;
        let ctx = d.primary_ctx_retain(0).map_err(err)?;
        d.ctx_set_current(ctx).map_err(err)?;
        let mut ok = true;
        {
            let w = Hy41CoreWeights::load_core_only(Path::new(&root), &d, ctx)?;
            let mut e = Hy41Exec::new(&d, &w, 16)?;
            let tokens = [120000, 100, 200, 300];
            let batch = run(&mut e, &tokens, 4)?;
            let ar = run(&mut e, &tokens, 1)?;
            for (name, a) in &batch {
                let y = reference(name);
                let (cos, max) = metrics(a, &y);
                assert_eq!(a.len(), ar[name].len());
                let ar_diff = a
                    .iter()
                    .zip(&ar[name])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let min_cos = a
                    .chunks_exact(a.len() / 4)
                    .zip(y.chunks_exact(y.len() / 4))
                    .map(|(x, y)| metrics(x, y).0)
                    .fold(1f64, f64::min);
                eprintln!(
                    "{name}: cos={cos:.10} min={min_cos:.10} max_abs={max:.9} AR 차이={ar_diff}/{}",
                    a.len()
                );
                ok &= ar_diff == 0 && cos >= 0.9995 && min_cos >= 0.9995;
                if *name == "logits" {
                    eprintln!("Top1 {:?} 참조 {:?}", top(a), top(&y));
                    ok &= top(a) == top(&y)
                }
                if *name == "ids" {
                    eprintln!(
                        "라우터 일치 {}/{}",
                        a.iter().zip(&y).filter(|(x, y)| x == y).count(),
                        a.len()
                    );
                    ok &= a == &y;
                }
            }
            // 4행을 넘는 BF16 타일과 4개 단위 풀의 불완전한 꼬리까지 검사한다.
            let seq = tokens.repeat(4);
            let full = run(&mut e, &seq, 16)?;
            let split = run(&mut e, &seq, 3)?;
            for (name, a) in &full {
                assert!(
                    bytes(a) == bytes(&split[name]),
                    "{name}: M=16과 3+3+3+3+3+1 분할 결과 불일치"
                );
            }
            eprintln!("M=16과 3+3+3+3+3+1 분할 출력 일치");
            for i in 0..3 {
                let kv = &e.cache[i].as_ref().unwrap().kv_b;
                let a = read(&e, kv.as_raw(), kv.len() / 4);
                let dense = reference(&format!("kv{i}"));
                let (cos, max) = metrics(&a, &dense);
                eprintln!("kv{i} 원본 행렬곱 참조 cos={cos:.10} max_abs={max:.10}");
                ok &= cos >= 0.9995;
                let b = reference(&format!("fwht{i}"));
                let mismatch = a
                    .iter()
                    .zip(&b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                eprintln!(
                    "kv{i} FP64 FWHT: {:?}, 비트 차이 {mismatch}/{}",
                    metrics(&a, &b),
                    a.len()
                );
                ok &= mismatch == 0;
            }
        }
        d.primary_ctx_release(0).map_err(err)?;
        assert!(ok);
        Ok(())
    }

    pub(super) fn argmax_row(logits: &[f32], row: usize) -> u32 {
        let off = row * VOCAB;
        logits[off..off + VOCAB]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32
    }

    /// 실모델 42층 E2E: 프리필 후 Greedy 16토큰 생성, 컴포넌트·캐시 통계 및 M=4 정합 검증.
    /// 실행 예: flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 cargo test -p ds-cuda
    /// --release --lib hy41_e2e_real_42layer_16tok -- --ignored --nocapture
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 42층·전 샤드(00..22)·GPU0/CPU 필요"]
    fn hy41_e2e_real_42layer_16tok() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = Path::new(&root);
        let tok = ds_core::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("Hy41 토크나이저 로드 실패: {e}"))?;
        let prompt = "The capital of France is";
        let expected_prompt_ids = [802u32, 8778, 299, 12749, 341];
        let prompt_ids = match tok.encode(prompt) {
            Ok(ids) if ids == expected_prompt_ids => ids,
            other => {
                eprintln!(
                    "HY41_E2E_TOKENIZER_FALLBACK: ds encode={:?} vs server tokenizer.json={:?}",
                    other, expected_prompt_ids
                );
                expected_prompt_ids.to_vec()
            }
        };
        eprintln!(
            "HY41_E2E_PROMPT: text={:?} ids={:?} decoded={:?}",
            prompt,
            prompt_ids,
            tok.decode(&prompt_ids, false).unwrap_or_default()
        );
        let budget_gib: f64 = std::env::var("HY41_VRAM_BUDGET_GIB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(HY41_DEFAULT_VRAM_BUDGET_GIB);
        let gen_tokens: usize = std::env::var("HY41_GEN_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16)
            .clamp(2, 4096);
        let budget = (budget_gib * 1024.0 * 1024.0 * 1024.0) as usize;

        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let ctx = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(ctx).map_err(err)?;

        let t_core = Instant::now();
        let w = Hy41CoreWeights::load_core_only(dir, &driver, ctx)?;
        let core_secs = t_core.elapsed().as_secs_f64();
        let t_e2e = Instant::now();
        let mut e2e = Hy41E2eExecutor::new(&driver, &w, dir, 128, budget, 2)?;
        let e2e_secs = t_e2e.elapsed().as_secs_f64();
        let (free, total) = driver.mem_get_info().map_err(err)?;
        let gib = 1024.0 * 1024.0 * 1024.0;
        eprintln!(
            "HY41_E2E_LOAD core_s={core_secs:.3} kv_init_s={:.3} e2e_s={e2e_secs:.3} total_s={:.3}",
            e2e.kv_init_seconds(),
            core_secs + e2e_secs
        );
        eprintln!(
            "HY41_E2E_VRAM total_gib={:.2} used_gib={:.2} free_gib={:.2} core_arena_gib={:.2} budget_gib={:.2} budget_requested_gib={:.2} slot_bytes={} total_capacity={} max_code={}",
            total as f64 / gib,
            (total - free) as f64 / gib,
            free as f64 / gib,
            w.total_vram_bytes() as f64 / gib,
            e2e.budget_bytes() as f64 / gib,
            e2e.budget_requested_bytes() as f64 / gib,
            e2e.slot_bytes(),
            e2e.slot_capacity(),
            e2e.max_supported_code()
        );

        let t_pf = Instant::now();
        let logits = e2e.forward_tokens(&prompt_ids)?;
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        assert!(logits.iter().all(|v| v.is_finite()), "프리필 로짓 비유한 값");
        let prof_pf = e2e.profile_snapshot();
        let dpf = prof_pf.delta(&Hy41Profile::default());
        eprintln!(
            "HY41_E2E_PREFILL tokens={} ms={:.2} tok_s={:.2} mla={:.2} shared={:.2} router_du={:.2} routed={:.2} ihc={:.2} lm={:.2} hits={} misses={} hit_pct={:.2} fb={} prom={}",
            prompt_ids.len(),
            prefill_ms,
            prompt_ids.len() as f64 * 1000.0 / prefill_ms,
            dpf.mla_attn_ms,
            dpf.shared_mlp_ms,
            dpf.router_down_up_ms,
            dpf.routed_hybrid_moe_ms,
            dpf.ihc_norm_ms,
            dpf.lm_head_ms,
            dpf.gpu_hits,
            dpf.cpu_misses,
            dpf.hit_rate(),
            dpf.fallback_experts,
            dpf.promotions
        );

        let mut next = argmax_row(&logits, prompt_ids.len() - 1);
        let mut generated = Vec::with_capacity(gen_tokens);
        generated.push(next);
        let mut prev = prof_pf.clone();
        let mut decode_ms = Vec::with_capacity(gen_tokens - 1);
        // (토큰 번호, ms, hits, misses, fb)
        let mut steps: Vec<(usize, f64, u64, u64, u64)> = Vec::with_capacity(gen_tokens - 1);
        for step in 1..gen_tokens {
            let t = Instant::now();
            let l = e2e.forward_tokens(&[next])?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            assert!(l.iter().all(|v| v.is_finite()), "M=1 로짓 비유한 값");
            let prof = e2e.profile_snapshot();
            let d = prof.delta(&prev);
            prev = prof;
            next = argmax_row(&l, 0);
            generated.push(next);
            decode_ms.push(ms);
            let token_idx = step + 1;
            steps.push((token_idx, ms, d.gpu_hits, d.cpu_misses, d.fallback_experts));
            eprintln!(
                "HY41_E2E_STEP idx={} token={} ms={:.2} tok_s={:.2} mla={:.2} shared={:.2} router_du={:.2} routed={:.2} ihc={:.2} lm={:.2} hits={} misses={} hit_pct={:.2} fb={} prom={}",
                token_idx,
                next,
                ms,
                1000.0 / ms,
                d.mla_attn_ms,
                d.shared_mlp_ms,
                d.router_down_up_ms,
                d.routed_hybrid_moe_ms,
                d.ihc_norm_ms,
                d.lm_head_ms,
                d.gpu_hits,
                d.cpu_misses,
                d.hit_rate(),
                d.fallback_experts,
                d.promotions
            );
        }
        let text = tok
            .decode(&generated, false)
            .map_err(|e| format!("Hy41 생성 토큰 디코드 실패: {e}"))?;
        eprintln!("HY41_E2E_TOKENS ids={:?} text={:?}", generated, text);
        let d_decode_agg = prev.delta(&prof_pf);
        let decode_sum: f64 = decode_ms.iter().sum();
        let decode_n = decode_ms.len() as f64;
        let best_step = steps
            .iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or("Hy41 디코드 스텝 없음")?;
        eprintln!(
            "HY41_E2E_SUMMARY decode_n={} decode_ms={:.2} avg_ms={:.2} tok_s={:.2} best_tok={} best_ms={:.2} best_tok_s={:.2} decode_hits={} decode_misses={} decode_hit_pct={:.2} decode_fb={} decode_prom={} total_hits={} total_misses={} total_hit_pct={:.2} total_prom={}",
            decode_n as usize,
            decode_sum,
            decode_sum / decode_n,
            decode_n * 1000.0 / decode_sum,
            best_step.0,
            best_step.1,
            1000.0 / best_step.1,
            d_decode_agg.gpu_hits,
            d_decode_agg.cpu_misses,
            d_decode_agg.hit_rate(),
            d_decode_agg.fallback_experts,
            d_decode_agg.promotions,
            prev.gpu_hits,
            prev.cpu_misses,
            prev.hit_rate(),
            prev.promotions
        );
        for (lo, hi) in [(2usize, 16usize), (17, 32), (33, 48), (49, 64)] {
            let win: Vec<_> = steps.iter().filter(|s| s.0 >= lo && s.0 <= hi).collect();
            if win.is_empty() {
                continue;
            }
            let sum: f64 = win.iter().map(|s| s.1).sum();
            let hits: u64 = win.iter().map(|s| s.2).sum();
            let misses: u64 = win.iter().map(|s| s.3).sum();
            let fb: u64 = win.iter().map(|s| s.4).sum();
            let total = hits + misses;
            let hit_pct = if total == 0 {
                0.0
            } else {
                hits as f64 * 100.0 / total as f64
            };
            eprintln!(
                "HY41_E2E_WINDOW tok={lo}..{hi} n={} avg_ms={:.2} tok_s={:.2} hits={hits} misses={misses} hit_pct={hit_pct:.2} fb={fb}",
                win.len(),
                sum / win.len() as f64,
                win.len() as f64 * 1000.0 / sum
            );
        }
        let max_code = e2e.max_supported_code();
        drop(e2e);

        // M=1×4와 M=4 로짓 정합(승격 없는 CPU 고정 경로로 순서 차이 제거).
        let slot = crate::hy41_expert_cache::slot_bytes(max_code)?;
        let small_budget = slot * 2;
        let tokens4 = [prompt_ids[0], prompt_ids[1], prompt_ids[2], prompt_ids[3]];
        let mut e_m4 = Hy41E2eExecutor::new(&driver, &w, dir, 16, small_budget, u32::MAX)?;
        let logits_m4 = e_m4.forward_tokens(&tokens4)?;
        drop(e_m4);
        let mut e_m1 = Hy41E2eExecutor::new(&driver, &w, dir, 16, small_budget, u32::MAX)?;
        let mut logits_m1 = Vec::with_capacity(4 * VOCAB);
        for &tk in &tokens4 {
            let l = e_m1.forward_tokens(&[tk])?;
            logits_m1.extend_from_slice(&l);
        }
        let prof_parity = e_m1.profile_snapshot();
        drop(e_m1);
        let (cos, max_abs) = metrics(&logits_m1, &logits_m4);
        let bit_diff = logits_m1
            .iter()
            .zip(&logits_m4)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "HY41_E2E_PARITY cos={cos:.10} max_abs={max_abs:.9} bit_diff={}/{} top1_m1={:?} top1_m4={:?} parity_hits={} parity_misses={} parity_fb={}",
            bit_diff,
            logits_m1.len(),
            top(&logits_m1),
            top(&logits_m4),
            prof_parity.gpu_hits,
            prof_parity.cpu_misses,
            prof_parity.fallback_experts
        );
        assert!(cos >= 0.9999, "M=1×4 vs M=4 코사인 유사도 저하: {cos}");

        drop(w);
        driver.primary_ctx_release(0).map_err(err)?;
        eprintln!("HY41_E2E_DONE");
        Ok(())
    }

    /// 실탄 게이트: 4프롬프트(ko/py/math/en) 채팅 템플릿·Greedy 64토큰 AR 실측.
    /// `HY41_CTX`(기본 4096), `HY41_KV_DTYPE`, `HY41_CACHE_BIAS`, `HY41_HOT_PRELOAD`,
    /// `HY41_SKIP_CPU_MISS`를 그대로 따른다. 프롬프트별 출력·ms/tok·Hit%와 VRAM/KV/슬롯을 기록한다.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 42층·전 샤드(00..22)·GPU0/CPU 필요"]
    fn hy41_gate_prompts_64tok() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = Path::new(&root);
        let tok = ds_core::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("Hy41 토크나이저 로드 실패: {e}"))?;
        let env_f = |k: &str, d: f64| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(d)
        };
        let ctx = env_f("HY41_CTX", 4096.0) as usize;
        let gen = env_f("HY41_GEN_TOKENS", 64.0) as usize;
        let budget = (env_f("HY41_VRAM_BUDGET_GIB", HY41_DEFAULT_VRAM_BUDGET_GIB) * 1073741824.0) as usize;
        const EOS: u32 = 120025;
        let mut prompts = vec![
            ("ko", "대한민국의 수도는 어디이며, 그 도시의 특징을 세 가지로 설명해 주세요."),
            ("py", "Write a Python function that returns the n-th Fibonacci number iteratively."),
            ("math", "12 × 17 + 35는 얼마인가요? 풀이 과정을 단계별로 보여 주세요."),
            ("en", "Explain in two sentences why the sky is blue."),
        ];
        let suite = std::env::var("HY41_GATE_SUITE").unwrap_or_default();
        match suite.as_str() {
            "five" => prompts.push(("json", "Output a JSON array of 6 user objects with fields id, name, email, age, city, active. Only JSON, no explanation.")),
            "quality" => prompts = vec![
                ("math1", "17*23을 계산하세요. 정답 숫자만 출력하세요."),
                ("math2", "사과 84개를 7명이 똑같이 나눈 뒤 각자 3개씩 먹었습니다. 한 명당 몇 개가 남습니까? 숫자만 출력하세요."),
                ("python", "파이썬으로 두 수의 합을 반환하는 함수 add(a, b)를 작성하세요. 함수 코드만 출력하세요."),
                ("json", "이름은 민수, 나이는 27세입니다. name과 age 키를 가진 JSON 객체만 출력하세요. 코드 블록은 쓰지 마세요."),
                ("korean", "대한민국의 수도가 어디인지 완전한 한국어 문장 하나로 답하세요."),
                ("niah2k", "아래 기록에서 파란 등대의 확인 번호를 찾으세요.\n@문서@\n파란 등대의 확인 번호만 숫자로 출력하세요."),
                ("niah8k", "아래 기록에서 파란 등대의 확인 번호를 찾으세요.\n@문서@\n파란 등대의 확인 번호만 숫자로 출력하세요."),
            ],
            "" => {}
            _ => return Err(format!("알 수 없는 프롬프트 모음: {suite}")),
        }
        let opts = ds_core::Hy41ChatOptions {
            enable_thinking: false,
            reasoning_effort: None,
            add_generation_prompt: true,
            preserve_thinking: None,
        };

        let load = Instant::now();
        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let cu = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(cu).map_err(err)?;
        let gib = 1073741824.0;
        let w = Hy41CoreWeights::load_core_only(dir, &driver, cu)?;
        // 승격 임계치(기본 2 = 서빙 기본값). `HY41_GATE_PROMOTE=0`이면 승격 끔(진단).
        let promote = match env_f("HY41_GATE_PROMOTE", 2.0) as u32 {
            0 => u32::MAX,
            v => v.max(2),
        };
        let mut e2e = Hy41E2eExecutor::new(&driver, &w, dir, ctx, budget, promote)?;
        eprintln!("HY41_GATE_INIT load_s={:.3} kv_init_s={:.3} dfly_bytes={} kv_b_bytes={} max_slot_bytes={} engram={} direct={}",
            load.elapsed().as_secs_f64(), e2e.kv_init_seconds(), e2e.dfly_arena_bytes(), e2e.kv_b_bytes(),
            e2e.slot_bytes, e2e.engram_enabled(), e2e.engram_direct_io());
        let (free, total) = driver.mem_get_info().map_err(err)?;
        eprintln!(
            "HY41_GATE_LOAD ctx={ctx} kv={} kv_cache_gib={:.3} cache_bias={} used_gib={:.2} free_gib={:.2} budget_gib={:.2} slots={} resident={}",
            e2e.kv_dtype_name(),
            e2e.kv_cache_bytes() as f64 / gib,
            e2e.cache_bias(),
            (total - free) as f64 / gib,
            free as f64 / gib,
            e2e.budget_bytes() as f64 / gib,
            e2e.slot_capacity(),
            e2e.resident_experts()
        );
        eprintln!("HY41_GATE_HOST {}", e2e.host_tier_status());
        let cached0 = ds_core::fitq2_pack::meminfo_bytes("Cached").unwrap_or(0) as f64;
        let (mut all_ms, mut all_n, mut all_h, mut all_m) = (0f64, 0usize, 0u64, 0u64);
        let mut prof = [0u64; 23];
        for (tag, text) in prompts {
            let rendered = ds_core::render_hy41_chat(&[ds_core::ChatMessage::user(text)], &[], &opts)
                .map_err(|e| format!("채팅 템플릿 실패: {e}"))?;
            let encode = |v: &str| tok.encode(v).map_err(|e| format!("인코드 실패: {e}"));
            let ids = if let Some((prefix, suffix)) = rendered.split_once("@문서@") {
                // 절반 지점에 서로 다른 번호를 한 번만 삽입하고 실제 입력 토큰 수를 고정한다.
                let (target, needle) = if tag == "niah2k" { (2048, "583194") } else { (8192, "726408") };
                let mut ids = encode(prefix)?;
                let tail = encode(suffix)?;
                let mut filler = Vec::new();
                for i in 1.. {
                    filler.extend(encode(&format!("항구 일지 {i}일차. 선원들은 부두에서 그물을 손질하고 창고의 물품을 확인했다.\n"))?);
                    if filler.len() >= target { break; }
                }
                ids.extend_from_slice(&filler[..target / 2 - ids.len()]);
                ids.extend(encode(&format!("\n파란 등대의 확인 번호는 {needle}이다.\n"))?);
                ids.extend_from_slice(&filler[ids.len()..target - tail.len()]);
                ids.extend(tail);
                ids
            } else { encode(&rendered)? };
            let gen = if tag == "json" && suite == "five" { env_f("HY41_GEN_LONG", 128.0) as usize } else { gen };
            e2e.reset_session();
            let (logits, _) = e2e.forward_prefill_chunked(&ids)?;
            let mut next = argmax_row(&logits, 0);
            let mut out = vec![next];
            let prev = e2e.profile_snapshot();
            let cs0 = e2e.cache_stats().prof();
            let (mut ms, mut n) = (0f64, 0usize);
            while out.len() < gen && next != EOS {
                let t = Instant::now();
                let l = e2e.forward_tokens(&[next])?;
                ms += t.elapsed().as_secs_f64() * 1e3;
                n += 1;
                next = argmax_row(&l, 0);
                out.push(next);
            }
            let d = e2e.profile_snapshot().delta(&prev);
            for (a, (now, before)) in prof.iter_mut().zip(e2e.cache_stats().prof().iter().zip(cs0)) {
                *a += now - before;
            }
            let txt = tok.decode(&out, true).unwrap_or_default();
            eprintln!(
                "HY41_GATE_PROMPT tag={tag} prompt_tok={} gen={} ms_tok={:.2} tok_s={:.2} hit_pct={:.2} prom={} text={:?}",
                ids.len(),
                out.len(),
                ms / n.max(1) as f64,
                n as f64 * 1000.0 / ms.max(1e-9),
                d.hit_rate(),
                d.promotions,
                txt
            );
            if tag.starts_with("niah") {
                let expected = if tag == "niah2k" { "583194" } else { "726408" };
                if txt.trim() != expected { return Err(format!("{tag} 확인 번호 불일치")); }
            }
            all_ms += ms;
            all_n += n;
            all_h += d.gpu_hits;
            all_m += d.cpu_misses;
        }
        {
            // 토큰당 미스 경로 분해(ms/tok): 풀 wall·busy 평균 활성 스레드·승격 동기화/복사·페이지폴트.
            let n = all_n.max(1) as f64;
            let ms = |v: u64| v as f64 / 1e6 / n;
            let [miss, prom, res, pool, busy, bar, wake, adm, adm_sync, adm_copy, minf, majf, ml, mb, bus, cpu, early, late, fast, t2c, t2w, t2b, t2ns] =
                prof;
            eprintln!(
                "HY41_GATE_FAST fast_tok={:.1} fast_pct_of_cpu={:.1} t2_cold_tok={:.1} t2_warm_tok={:.1} t2_read_ms_tok={:.2} t2_gbps={:.2} t2_reads={t2c}",
                fast as f64 / n,
                fast as f64 * 100.0 / cpu.max(1) as f64,
                t2c as f64 / n,
                t2w as f64 / n,
                ms(t2ns),
                t2b as f64 / t2ns.max(1) as f64
            );
            eprintln!(
                "HY41_GATE_MISSPROF miss_tok={:.1} prom_tok={:.1} miss_layers_tok={:.1} resolve_ms={:.2} pool_ms={:.2} busy_thr_avg={:.2} barrier_ms_thr={:.3} wake_ms={:.3} admit_ms={:.2} admit_sync_ms={:.2} admit_copy_ms={:.2} minflt_tok={:.0} majflt_tok={:.1} miss_gbps={:.2} us_per_miss={:.1} bus_tok={:.1} cpu_tok={:.1} fetch_early={early} fetch_late={late} bus_share={:.3} three_way={}",
                miss as f64 / n,
                prom as f64 / n,
                ml as f64 / n,
                ms(res),
                ms(pool),
                busy as f64 / pool.max(1) as f64,
                ms(bar) / crate::hy41_cpu_avx2::default_thread_count().max(1) as f64,
                ms(wake),
                ms(adm),
                ms(adm_sync),
                ms(adm_copy),
                minf as f64 / n,
                majf as f64 / n,
                mb as f64 / pool.max(1) as f64,
                pool as f64 / 1e3 / miss.max(1) as f64,
                bus as f64 / n,
                cpu as f64 / n,
                e2e.bus_share(),
                e2e.three_way()
            );
        }
        let (free2, _) = driver.mem_get_info().map_err(err)?;
        eprintln!(
            "HY41_GATE_HOST_END {} cached_delta_gib={:.3}",
            e2e.host_tier_status(),
            (ds_core::fitq2_pack::meminfo_bytes("Cached").unwrap_or(0) as f64 - cached0) / gib
        );
        eprintln!(
            "HY41_GATE_SUMMARY decode_n={all_n} ms_tok={:.2} tok_s={:.2} hit_pct={:.2} resident={} free_gib_end={:.2}",
            all_ms / all_n.max(1) as f64,
            all_n as f64 * 1000.0 / all_ms.max(1e-9),
            all_h as f64 * 100.0 / (all_h + all_m).max(1) as f64,
            e2e.resident_experts(),
            free2 as f64 / gib
        );
        drop(e2e);
        drop(w);
        driver.primary_ctx_release(0).map_err(err)?;
        Ok(())
    }

    /// 게이트 2: 42층 실모델 64토큰 `AR(M=1)` vs 내장 `DFly2.1 Spec K=4/K=7` 1:1 실측.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 42층·전 샤드(00..22)·GPU0/CPU 필요"]
    fn hy41_e2e_dfly_spec_64tok() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = Path::new(&root);
        let tok = ds_core::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("Hy41 토크나이저 로드 실패: {e}"))?;
        let prompt = "The capital of France is";
        let expected_prompt_ids = [802u32, 8778, 299, 12749, 341];
        let prompt_ids = match tok.encode(prompt) {
            Ok(ids) if ids == expected_prompt_ids => ids,
            _ => expected_prompt_ids.to_vec(),
        };
        let gen_tokens: usize = std::env::var("HY41_GEN_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64)
            .clamp(8, 1024);
        let budget_gib: f64 = std::env::var("HY41_VRAM_BUDGET_GIB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(HY41_DEFAULT_VRAM_BUDGET_GIB);
        let no_promote = std::env::var("HY41_DFLY_NO_PROMOTE").is_ok();
        let budget = if no_promote {
            crate::hy41_expert_cache::slot_bytes(13)? * 2
        } else {
            (budget_gib * 1024.0 * 1024.0 * 1024.0) as usize
        };
        let thr = if no_promote { u32::MAX } else { 2 };

        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let ctx = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(ctx).map_err(err)?;
        let w = Hy41CoreWeights::load_core_only(dir, &driver, ctx)?;
        let gib = 1024.0 * 1024.0 * 1024.0;
        let mut ar_tokens: Vec<u32> = Vec::new();
        let only_mode = std::env::var("HY41_DFLY_MODE").ok();
        for mode in ["ar", "k4", "k7"] {
            if only_mode.as_deref().is_some_and(|m| m != mode) {
                continue;
            }
            let t_e2e = Instant::now();
            let mut e2e = Hy41E2eExecutor::new(&driver, &w, dir, 128, budget, thr)?;
            let e2e_s = t_e2e.elapsed().as_secs_f64();
            let (free, total) = driver.mem_get_info().map_err(err)?;
            eprintln!(
                "HY41_DFLY_INIT mode={mode} engram={} direct_io={} total_gib={:.2} used_gib={:.2} free_gib={:.2} kv_init_s={:.3} dfly_load_s={:.3} dfly_arena_gib={:.3} dfly_scratch_gib={:.3} kv_b_gib={:.3} slots={} budget_gib={:.2} e2e_s={e2e_s:.3}",
                e2e.engram_enabled(),
                e2e.engram_direct_io(),
                total as f64 / gib,
                (total - free) as f64 / gib,
                free as f64 / gib,
                e2e.kv_init_seconds(),
                e2e.dfly_load_seconds(),
                e2e.dfly_arena_bytes() as f64 / gib,
                e2e.dfly_scratch_bytes() as f64 / gib,
                e2e.kv_b_bytes() as f64 / gib,
                e2e.slot_capacity(),
                e2e.budget_bytes() as f64 / gib,
            );
            let t_pf = Instant::now();
            let (logits, hidden) = e2e.forward_tokens_hidden(&prompt_ids)?;
            let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
            assert!(logits.iter().all(|v| v.is_finite()));
            let prof_start = e2e.profile_snapshot();
            let mut generated: Vec<u32> = Vec::with_capacity(gen_tokens + 8);
            let anchor = argmax_row(&logits, prompt_ids.len() - 1);
            generated.push(anchor);
            let mut decode_total_ms = 0.0f64;
            match mode {
                "ar" => {
                    let debug_rounds = std::env::var("HY41_DFLY_DEBUG_ROUNDS").is_ok();
                    let mut next = anchor;
                    let mut steps = 0usize;
                    while generated.len() < gen_tokens {
                        let t = Instant::now();
                        let l = e2e.forward_tokens(&[next])?;
                        decode_total_ms += t.elapsed().as_secs_f64() * 1e3;
                        if debug_rounds && steps < 4 {
                            let mut top5 = [(0u32, f32::NEG_INFINITY); 5];
                            for (i, &v) in l[..VOCAB].iter().enumerate() {
                                if v > top5[4].1 {
                                    top5[4] = (i as u32, v);
                                    for j in (1..5).rev() {
                                        if top5[j].1 > top5[j - 1].1 {
                                            top5.swap(j, j - 1);
                                        }
                                    }
                                }
                            }
                            eprintln!("HY41_AR_TOP5 step={steps} in={next} top5={top5:?}");
                        }
                        next = argmax_row(&l, 0);
                        generated.push(next);
                        steps += 1;
                    }
                    ar_tokens = generated.clone();
                    let prof_end = e2e.profile_snapshot();
                    let d = prof_end.delta(&prof_start);
                    let total_ms = prefill_ms + decode_total_ms;
                    eprintln!(
                        "HY41_DFLY_AR gen={} prefill_ms={:.2} decode_ms={:.2} avg_step_ms={:.2} decode_tok_s={:.2} total_tok_s={:.2} mla={:.2} shared={:.2} du={:.2} routed={:.2} ihc={:.2} lm={:.2} hits={} misses={} hit_pct={:.2} prom={} tokens={:?}",
                        gen_tokens,
                        prefill_ms,
                        decode_total_ms,
                        decode_total_ms / steps as f64,
                        steps as f64 * 1000.0 / decode_total_ms,
                        gen_tokens as f64 * 1000.0 / total_ms,
                        d.mla_attn_ms / steps as f64,
                        d.shared_mlp_ms / steps as f64,
                        d.router_down_up_ms / steps as f64,
                        d.routed_hybrid_moe_ms / steps as f64,
                        d.ihc_norm_ms / steps as f64,
                        d.lm_head_ms / steps as f64,
                        d.gpu_hits,
                        d.cpu_misses,
                        d.hit_rate(),
                        d.promotions,
                        generated
                    );
                }
                _ => {
                    let k = if mode == "k4" { 4 } else { 7 };
                    let mut anchor = anchor;
                    let mut target_hidden =
                        hidden[(prompt_ids.len() - 1) * D..prompt_ids.len() * D].to_vec();
                    let mut rounds = 0usize;
                    let mut acc_total = 0usize;
                    let mut draft_ms_total = 0.0f64;
                    let mut verify_ms_total = 0.0f64;
                    while generated.len() < gen_tokens {
                        let start = e2e.pos;
                        let t0 = Instant::now();
                        let draft = e2e.draft_dfly(anchor, &target_hidden, k)?;
                        let dm = t0.elapsed().as_secs_f64() * 1e3;
                        let mut vtok = Vec::with_capacity(k + 1);
                        vtok.push(anchor);
                        vtok.extend_from_slice(&draft.drafts);
                        let t1 = Instant::now();
                        let (vlog, vh) = e2e.forward_tokens_verify(&vtok)?;
                        let vm = t1.elapsed().as_secs_f64() * 1e3;
                        let mut acc = 0usize;
                        for i in 0..k {
                            let got = argmax_row(&vlog, i);
                            if got == draft.drafts[i] {
                                acc += 1;
                            } else {
                                break;
                            }
                        }
                        let mut targ = Vec::with_capacity(k + 1);
                        for i in 0..=k {
                            targ.push(argmax_row(&vlog, i));
                        }
                        let bonus = targ[acc];
                        if std::env::var("HY41_DFLY_DEBUG_ROUNDS").is_ok() {
                            if rounds < 2 {
                                let mut top5 = [(0u32, f32::NEG_INFINITY); 5];
                                for (i, &v) in vlog[..VOCAB].iter().enumerate() {
                                    if v > top5[4].1 {
                                        top5[4] = (i as u32, v);
                                        for j in (1..5).rev() {
                                            if top5[j].1 > top5[j - 1].1 {
                                                top5.swap(j, j - 1);
                                            }
                                        }
                                    }
                                }
                                eprintln!("HY41_SPEC_TOP5 mode={mode} r={rounds} start={start} anchor={anchor} top5={top5:?}");
                            }
                            eprintln!(
                                "HY41_DFLY_ROUND r={rounds} start={start} acc={acc} drafts={:?} target={:?} bonus={bonus} conf={:?}",
                                draft.drafts, targ, draft.confidences
                            );
                        }
                        for i in 0..acc {
                            generated.push(draft.drafts[i]);
                        }
                        generated.push(bonus);
                        let t2 = Instant::now();
                        e2e.commit_verify(start, 1 + acc)?;
                        let cm = t2.elapsed().as_secs_f64() * 1e3;
                        rounds += 1;
                        acc_total += acc;
                        draft_ms_total += dm;
                        verify_ms_total += vm;
                        decode_total_ms += dm + vm + cm;
                        anchor = bonus;
                        target_hidden = vh[acc * D..(acc + 1) * D].to_vec();
                    }
                    generated.truncate(gen_tokens);
                    let matches = ar_tokens
                        .iter()
                        .zip(&generated)
                        .filter(|(a, b)| a == b)
                        .count();
                    let first_diff = ar_tokens
                        .iter()
                        .zip(&generated)
                        .enumerate()
                        .find(|(_, (a, b))| a != b)
                        .map(|(i, (a, b))| format!("idx{i}: ar={a} spec={b}"))
                        .unwrap_or_else(|| "없음".into());
                    let prof_end = e2e.profile_snapshot();
                    let d = prof_end.delta(&prof_start);
                    let total_ms = prefill_ms + decode_total_ms;
                    eprintln!(
                        "HY41_DFLY_SPEC mode={mode} k={k} gen={} rounds={} avg_acc={:.3} tok_per_round={:.3} draft_ms={:.2} verify_ms={:.2} verify_tok_s={:.2} decode_ms={:.2} decode_tok_s={:.2} total_tok_s={:.2} prefill_ms={:.2} mla={:.2} shared={:.2} du={:.2} routed={:.2} ihc={:.2} lm={:.2} hits={} misses={} hit_pct={:.2} prom={} ar_match={}/{} first_diff={} tokens={:?}",
                        gen_tokens,
                        rounds,
                        acc_total as f64 / rounds as f64,
                        1.0 + acc_total as f64 / rounds as f64,
                        draft_ms_total / rounds as f64,
                        verify_ms_total / rounds as f64,
                        (gen_tokens - 1) as f64 * 1000.0 / verify_ms_total,
                        decode_total_ms,
                        (gen_tokens - 1) as f64 * 1000.0 / decode_total_ms,
                        gen_tokens as f64 * 1000.0 / total_ms,
                        prefill_ms,
                        d.mla_attn_ms / rounds as f64,
                        d.shared_mlp_ms / rounds as f64,
                        d.router_down_up_ms / rounds as f64,
                        d.routed_hybrid_moe_ms / rounds as f64,
                        d.ihc_norm_ms / rounds as f64,
                        d.lm_head_ms / rounds as f64,
                        d.gpu_hits,
                        d.cpu_misses,
                        d.hit_rate(),
                        d.promotions,
                        matches,
                        gen_tokens,
                        first_diff,
                        generated
                    );
                }
            }
            drop(e2e);
        }
        drop(w);
        driver.primary_ctx_release(0).map_err(err)?;
        eprintln!("HY41_DFLY_DONE");
        Ok(())
    }

    /// 실탄 ③-C: 5프롬프트(ko/py/math/en/json) 채팅·Greedy로 AR vs DFly 고정K vs 동적K A/B.
    /// `HY41_DYN_MODES`(기본 `ar,fix:4,dyn:5:0.58`) 각 모드: `ar` | `fix:K` | `dyn:MAXK:FLOOR`.
    /// 1회 적재로 모든 모드를 순차 실행하며, 동적K는 슬롯별 conf 보정(예측 vs 실제 채택)을 기록한다.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 42층·전 샤드(00..22)·GPU0/CPU 필요"]
    fn hy41_gate_dfly_dynamic() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = Path::new(&root);
        let tok = ds_core::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("Hy41 토크나이저 로드 실패: {e}"))?;
        let env_f = |k: &str, d: f64| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(d)
        };
        let ctx = env_f("HY41_CTX", 4096.0) as usize;
        let gen = env_f("HY41_GEN_TOKENS", 64.0) as usize;
        let gen_long = env_f("HY41_GEN_LONG", 128.0) as usize;
        let budget = (env_f("HY41_VRAM_BUDGET_GIB", HY41_DEFAULT_VRAM_BUDGET_GIB) * 1073741824.0) as usize;
        const EOS: u32 = 120025;
        let mut prompts: Vec<(&str, String, usize)> = vec![
            ("ko", "대한민국의 수도는 어디이며, 그 도시의 특징을 세 가지로 설명해 주세요.".into(), gen),
            ("py", "Write a Python function that returns the n-th Fibonacci number iteratively.".into(), gen),
            ("math", "12 × 17 + 35는 얼마인가요? 풀이 과정을 단계별로 보여 주세요.".into(), gen),
            ("en", "Explain in two sentences why the sky is blue.".into(), gen),
            ("json", "Output a JSON array of 6 user objects with fields id, name, email, age, city, active. Only JSON, no explanation.".into(), gen_long),
        ];
        // `HY41_DYN_LONG=문단반복수`: pos>=2048 DFly sparse 검증용 긴 문서 요약 프롬프트(~2.5K 토큰 ≈ 24).
        let long_n = env_f("HY41_DYN_LONG", 0.0) as usize;
        if long_n > 0 {
            let para = "In the early morning the harbor town woke slowly. Fishermen checked their nets, bakers pulled bread from stone ovens, and children ran along the sea wall toward school. The mayor had announced a plan to rebuild the old lighthouse, which had been dark for thirty years, and opinions in the market were sharply divided between nostalgia and cost. ";
            let mut doc = String::new();
            for i in 0..long_n {
                doc.push_str(&format!("Section {i}: {para}"));
            }
            doc.push_str("\n\nSummarize the document above in five bullet points, then list three risks of the lighthouse plan.");
            if std::env::var("HY41_DYN_ONLY_LONG").is_ok() {
                prompts.clear();
            }
            prompts.push(("long", doc, gen));
        }
        // `HY41_DYN_DOCS=파일`: `<<<DOC 태그>>>` 줄로 구분한 문서들을 기본 프롬프트 대신 사용한다
        // (다도메인 히트맵 캘리브레이션·장문 프리필 직후 디코드 측정용).
        if let Ok(path) = std::env::var("HY41_DYN_DOCS") {
            let text = std::fs::read_to_string(&path).map_err(|e| format!("HY41_DYN_DOCS 읽기 실패: {e}"))?;
            prompts.clear();
            for line in text.lines() {
                if let Some(tag) = line.strip_prefix("<<<DOC ").and_then(|s| s.strip_suffix(">>>")) {
                    prompts.push((Box::leak(tag.trim().to_string().into_boxed_str()), String::new(), gen));
                } else if let Some(last) = prompts.last_mut() {
                    last.1.push_str(line);
                    last.1.push('\n');
                }
            }
            prompts.retain(|p| !p.1.trim().is_empty());
            if prompts.is_empty() {
                return Err(format!("HY41_DYN_DOCS 문서 없음: {path}"));
            }
        }
        let modes: Vec<String> = std::env::var("HY41_DYN_MODES")
            .unwrap_or_else(|_| "ar,fix:4,dyn:5:0.58".into())
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let opts = ds_core::Hy41ChatOptions {
            enable_thinking: false,
            reasoning_effort: None,
            add_generation_prompt: true,
            preserve_thinking: None,
        };
        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let cu = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(cu).map_err(err)?;
        let w = Hy41CoreWeights::load_core_only(dir, &driver, cu)?;
        // 승격 임계치(기본 2, `HY41_GATE_PROMOTE`로 스윕; 0이면 승격 끔).
        let promote = match env_f("HY41_GATE_PROMOTE", 2.0) as u32 {
            0 => u32::MAX,
            v => v.max(2),
        };
        let mut e2e = Hy41E2eExecutor::new(&driver, &w, dir, ctx, budget, promote)?;
        eprintln!(
            "HY41_DYN_LOAD ctx={ctx} kv={} engram={} slots={} resident={} host={}",
            e2e.kv_dtype_name(),
            e2e.engram_enabled(),
            e2e.slot_capacity(),
            e2e.resident_experts(),
            e2e.host_tier_status()
        );
        let mut encoded = Vec::new();
        for (tag, text, g) in prompts {
            let rendered =
                ds_core::render_hy41_chat(&[ds_core::ChatMessage::user(&text)], &[], &opts)
                    .map_err(|e| format!("채팅 템플릿 실패: {e}"))?;
            let ids = tok.encode(&rendered).map_err(|e| format!("인코드 실패: {e}"))?;
            encoded.push((tag, ids, g));
        }
        let mut ar_ref: Vec<Vec<u32>> = vec![Vec::new(); encoded.len()];
        for mode in &modes {
            let parts: Vec<&str> = mode.split(':').collect();
            let (is_ar, max_k, floor) = match parts.as_slice() {
                ["ar"] => (true, 0usize, 0f32),
                ["fix", k] => (false, k.parse().unwrap_or(4), 0.0),
                ["dyn", k, f] => (false, k.parse().unwrap_or(5), f.parse().unwrap_or(0.58)),
                _ => return Err(format!("HY41_DYN_MODES 형식 오류: {mode}")),
            };
            // 슬롯별 보정: (conf 합, 제시 수, 실제 채택 수).
            let mut cal = [(0f64, 0u64, 0u64); 8];
            // (누적 conf 합, 조건부 비교 수(acc>=i), 조건부 채택 수(acc>i)).
            let mut calx = [(0f64, 0u64, 0u64); 8];
            let (mut cut_n, mut cut_conf) = (0u64, 0f64);
            let (mut m_ms, mut m_n, mut m_r, mut m_k, mut m_dm, mut m_vm) =
                (0f64, 0usize, 0usize, 0usize, 0f64, 0f64);
            let (mut m_h, mut m_m) = (0u64, 0u64);
            let (lh0, lm0) = e2e.engram_lru_stats();
            for (pi, (tag, ids, g)) in encoded.iter().enumerate() {
                e2e.reset_session();
                let (logits, hidden) = e2e.forward_prefill_chunked(ids)?;
                let first = argmax_row(&logits, 0);
                let mut out = vec![first];
                let prev = e2e.profile_snapshot();
                let (mut ms, mut rounds, mut ksum, mut dms, mut vms) =
                    (0f64, 0usize, 0usize, 0f64, 0f64);
                if is_ar {
                    let mut next = first;
                    while out.len() < *g && next != EOS {
                        let t = Instant::now();
                        let l = e2e.forward_tokens(&[next])?;
                        ms += t.elapsed().as_secs_f64() * 1e3;
                        rounds += 1;
                        next = argmax_row(&l, 0);
                        out.push(next);
                    }
                    ar_ref[pi] = out.clone();
                } else {
                    let mut anchor = first;
                    let mut th = hidden[hidden.len() - D..].to_vec();
                    while out.len() < *g && anchor != EOS {
                        let start = e2e.pos;
                        let t0 = Instant::now();
                        let dr = e2e.draft_dfly_dynamic(anchor, &th, max_k, floor)?;
                        let dm = t0.elapsed().as_secs_f64() * 1e3;
                        let n = dr.drafts.len();
                        let mut vtok = Vec::with_capacity(n + 1);
                        vtok.push(anchor);
                        vtok.extend_from_slice(&dr.drafts);
                        let t1 = Instant::now();
                        let (vlog, vh) = e2e.forward_tokens_verify(&vtok)?;
                        let vm = t1.elapsed().as_secs_f64() * 1e3;
                        let mut acc = 0usize;
                        while acc < n && argmax_row(&vlog, acc) == dr.drafts[acc] {
                            acc += 1;
                        }
                        let mut cumc = 1f64;
                        for (i, &c) in dr.confidences.iter().enumerate() {
                            cal[i].0 += c as f64;
                            cal[i].1 += 1;
                            if i < acc {
                                cal[i].2 += 1;
                            }
                            cumc *= c as f64;
                            calx[i].0 += cumc;
                            if i <= acc {
                                calx[i].1 += 1;
                                calx[i].2 += u64::from(i < acc);
                            }
                        }
                        if let Some(c) = dr.stop_conf {
                            cut_n += 1;
                            cut_conf += c as f64;
                        }
                        let bonus = argmax_row(&vlog, acc);
                        let t2 = Instant::now();
                        e2e.commit_verify(start, 1 + acc)?;
                        ms += dm + vm + t2.elapsed().as_secs_f64() * 1e3;
                        dms += dm;
                        vms += vm;
                        rounds += 1;
                        ksum += n;
                        out.extend_from_slice(&dr.drafts[..acc]);
                        out.push(bonus);
                        anchor = bonus;
                        th = vh[acc * D..(acc + 1) * D].to_vec();
                    }
                    out.truncate(*g);
                }
                let d = e2e.profile_snapshot().delta(&prev);
                let n_dec = out.len() - 1;
                let same = ar_ref[pi]
                    .iter()
                    .zip(&out)
                    .take_while(|(a, b)| a == b)
                    .count();
                eprintln!(
                    "HY41_DYN_PROMPT mode={mode} tag={tag} gen={} rounds={rounds} avg_k={:.2} tok_rnd={:.2} ms_rnd={:.2} draft_ms={:.2} verify_ms={:.2} ms_tok={:.2} tok_s={:.2} hit_pct={:.2} ar_prefix={same}/{}",
                    out.len(),
                    ksum as f64 / rounds.max(1) as f64,
                    n_dec as f64 / rounds.max(1) as f64,
                    ms / rounds.max(1) as f64,
                    dms / rounds.max(1) as f64,
                    vms / rounds.max(1) as f64,
                    ms / n_dec.max(1) as f64,
                    n_dec as f64 * 1000.0 / ms.max(1e-9),
                    d.hit_rate(),
                    ar_ref[pi].len()
                );
                m_ms += ms;
                m_n += n_dec;
                m_r += rounds;
                m_k += ksum;
                m_dm += dms;
                m_vm += vms;
                m_h += d.gpu_hits;
                m_m += d.cpu_misses;
            }
            let (lh1, lm1) = e2e.engram_lru_stats();
            let (lh, lm) = (lh1 - lh0, lm1 - lm0);
            let cal_s: Vec<String> = cal
                .iter()
                .enumerate()
                .filter(|(_, c)| c.1 > 0)
                .map(|(i, c)| {
                    let x = calx[i];
                    format!(
                        "s{i}:n={},conf={:.3},cacc={:.3},cum_conf={:.3},acc={:.3}",
                        c.1,
                        c.0 / c.1 as f64,
                        x.2 as f64 / x.1.max(1) as f64,
                        x.0 / c.1 as f64,
                        c.2 as f64 / c.1 as f64
                    )
                })
                .collect();
            eprintln!(
                "HY41_DYN_SUMMARY mode={mode} tok={m_n} rounds={m_r} avg_k={:.2} tok_rnd={:.2} ms_rnd={:.2} draft_ms={:.2} verify_ms={:.2} ms_tok={:.2} tok_s={:.2} hit_pct={:.2} engram_lru_hit_pct={:.2} (h={lh} m={lm}) cut={cut_n} cut_conf={:.3} cal=[{}]",
                m_k as f64 / m_r.max(1) as f64,
                m_n as f64 / m_r.max(1) as f64,
                m_ms / m_r.max(1) as f64,
                m_dm / m_r.max(1) as f64,
                m_vm / m_r.max(1) as f64,
                m_ms / m_n.max(1) as f64,
                m_n as f64 * 1000.0 / m_ms.max(1e-9),
                m_h as f64 * 100.0 / (m_h + m_m).max(1) as f64,
                lh as f64 * 100.0 / (lh + lm).max(1) as f64,
                cut_conf / cut_n.max(1) as f64,
                cal_s.join(" ")
            );
        }
        drop(e2e);
        drop(w);
        driver.primary_ctx_release(0).map_err(err)?;
        eprintln!("HY41_DYN_DONE");
        Ok(())
    }

    /// 대배치 프리필 정합·벤치: ① 동일 프롬프트 `HY41_PREFILL_CHUNK=16` vs 512 마지막 로짓 cos·Top-1,
    /// ② 64토큰 대배치 vs 토큰별(M=1×64), ③ `HY41_PF_BENCH`(기본 512,2048,8192) 콜드 프리필 + 16토큰 생성.
    /// 실행 예: flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 cargo test -p ds-cuda --release --lib
    /// hy41_prefill_superchunk -- --ignored --nocapture
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 42층·전 샤드·GPU0/CPU 필요"]
    fn hy41_prefill_superchunk() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = Path::new(&root);
        let tok = ds_core::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("토크나이저 로드 실패: {e}"))?;
        let env_num = |k: &str, d: f64| -> f64 {
            std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
        };
        let budget = (env_num("HY41_VRAM_BUDGET_GIB", HY41_DEFAULT_VRAM_BUDGET_GIB) * 1073741824.0) as usize;
        let bench: Vec<usize> = std::env::var("HY41_PF_BENCH")
            .unwrap_or_else(|_| "512,2048,8192".into())
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        let par_n = env_num("HY41_PF_PARITY_N", 384.0) as usize;
        let max_n = bench.iter().copied().max().unwrap_or(0).max(par_n).max(64);
        let cap = max_n + 64;
        let text = "In the early morning the harbor town woke slowly. Fishermen checked their nets, \
            bakers pulled bread from stone ovens, and children ran along the sea wall toward school. \
            The mayor had announced a plan to rebuild the old lighthouse, which had been dark for \
            thirty years, and opinions in the market were sharply divided between nostalgia and cost. \
            def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\
            서울의 겨울은 건조하고 바람이 차다. 사람들은 두꺼운 외투를 입고 지하철역으로 서둘러 걸어간다. \
            The quarterly report showed revenue growth of 12 percent, driven by cloud services. ";
        let base = tok.encode(text).map_err(|e| format!("encode 실패: {e}"))?;
        let mut ids = Vec::with_capacity(max_n);
        let mut k = 0u32;
        while ids.len() < max_n {
            ids.extend_from_slice(&base);
            // 반복 구간마다 숫자 토큰을 섞어 완전 반복을 피한다.
            ids.extend(tok.encode(&format!(" Section {k}: ")).unwrap_or_default());
            k += 1;
        }
        ids.truncate(max_n);

        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let ctx = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(ctx).map_err(err)?;
        let w = Hy41CoreWeights::load_core_only(dir, &driver, ctx)?;
        let set = |v: &str| std::env::set_var("HY41_PREFILL_CHUNK", v);
        let chunk = std::env::var("HY41_PF_CHUNK").unwrap_or_else(|_| "512".into());
        // 실행기 생성 시점의 청크로 프리필 스크래치(pf_reserve)를 예약하므로, 벤치 최대 청크를 생성 전에 설정한다
        // (생성 후 변경 시 기본 512 기준 예약 → chunk=8192 OOM의 근본 원인).
        set(&chunk);
        let mut e2e = Hy41E2eExecutor::new(&driver, &w, dir, cap, budget, 2)?;
        eprintln!("HY41_PF_LOAD cap={cap} resident={} host={}", e2e.resident_experts(), e2e.host_tier_status());
        let argmax = |l: &[f32]| argmax_row(l, 0);

        let skip_parity = std::env::var("HY41_PF_SKIP_PARITY").is_ok_and(|v| v == "1");
        let (mut gate1, mut gate2) = (true, true);
        if !skip_parity {
        // ① M=16 구 경로 vs M=chunk 신 경로.
        set("16");
        e2e.reset_session();
        let t = Instant::now();
        let (old, _) = e2e.forward_prefill_chunked(&ids[..par_n])?;
        let old_s = t.elapsed().as_secs_f64();
        set(&chunk);
        e2e.reset_session();
        let t = Instant::now();
        let (new, _) = e2e.forward_prefill_chunked(&ids[..par_n])?;
        let new_s = t.elapsed().as_secs_f64();
        let (cos, maxd) = metrics(&old, &new);
        let (ta, tb) = (argmax(&old), argmax(&new));
        eprintln!(
            "HY41_PF_PARITY n={par_n} cos={cos:.6} max_abs={maxd:.4} top1_old={ta} top1_new={tb} old_s={old_s:.2} ({:.1} tok/s) new_s={new_s:.2} ({:.1} tok/s)",
            par_n as f64 / old_s,
            par_n as f64 / new_s
        );
        // 구 경로 자체가 실행마다 상태(승격·분배) 의존으로 변동(구↔구 cos 0.92~0.999) → Top-1 일치를 게이트로, cos는 보고.
        gate1 = ta == tb;
        if std::env::var("HY41_PF_CONTROL").is_ok_and(|v| v == "1") {
            // 대조군: 구 경로 반복(상태 의존 변동).
            set("16");
            e2e.reset_session();
            let (old2, _) = e2e.forward_prefill_chunked(&ids[..par_n])?;
            let (c, _) = metrics(&old, &old2);
            eprintln!("HY41_PF_CTRL old_vs_old cos={c:.6} top1={}", argmax(&old2));
        }

        // ② 64토큰 대배치 vs 토큰별 M=1×64.
        set("64");
        e2e.reset_session();
        let (big, _) = e2e.forward_prefill_chunked(&ids[..64])?;
        e2e.reset_session();
        let mut one = Vec::new();
        for &t in &ids[..64] {
            one = e2e.forward_tokens(&[t])?;
        }
        let (cos64, maxd64) = metrics(&big, &one);
        let (t64a, t64b) = (argmax(&big), argmax(&one));
        eprintln!("HY41_PF_PARITY64 cos={cos64:.6} max_abs={maxd64:.4} top1_big={t64a} top1_m1={t64b}");
        gate2 = t64a == t64b;
        }

        // ③ 콜드 프리필 벤치 + `HY41_PF_DECODE`(기본 15)토큰 생성(디코드 Hit%·ms/tok, PCW 효과).
        let n_dec = env_num("HY41_PF_DECODE", 15.0) as usize;
        // `HY41_PF_TF=1`: 디코드 입력을 고정 토큰열로 강제(정책 A/B에서 생성 궤적 교란 제거).
        let forced: Option<Vec<u32>> = std::env::var("HY41_PF_TF").is_ok_and(|v| v == "1").then(|| {
            let t = "Tomorrow the committee will review the budget, the hospital schedule, and a short \
                proof that every bounded monotone sequence converges. 내일 회의에서는 예산과 일정, 그리고 \
                새 프로젝트의 위험 요인을 검토한다. ";
            let one = tok.encode(t).unwrap_or_default();
            one.iter().copied().cycle().take(n_dec).collect()
        });
        // 모델 선적재·디코드를 제외하고 프리필 중 원본 재조회가 디스크를 건드리는지 확인한다.
        let major_faults = || -> Option<u64> {
            let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
            stat.rsplit_once(')')?.1.split_whitespace().nth(9)?.parse().ok()
        };
        for &n in &bench {
            set(&chunk);
            e2e.reset_session();
            let (free0, total) = driver.mem_get_info().map_err(err)?;
            let p0 = e2e.profile_snapshot();
            let faults = major_faults();
            let t = Instant::now();
            let (logits, _) = e2e.forward_prefill_chunked(&ids[..n])?;
            let pf_s = t.elapsed().as_secs_f64();
            if let (Some(before), Some(after)) = (faults, major_faults()) {
                eprintln!("HY41_PF_MAJFLT n={n} count={}", after.saturating_sub(before));
            }
            let pd = e2e.profile_snapshot().delta(&p0);
            eprintln!(
                "HY41_PF_PHASE n={n} mla_attn={:.0}ms shared_mlp={:.0}ms router_down_up={:.0}ms ihc_norm={:.0}ms embed={:.0}ms (HY41_PROFILE_SYNC=1일 때 정확)",
                pd.mla_attn_ms, pd.shared_mlp_ms, pd.router_down_up_ms, pd.ihc_norm_ms, pd.embed_ms
            );
            let (free1, _) = driver.mem_get_info().map_err(err)?;
            let mut next = argmax(&logits);
            let mut out = vec![next];
            let (h0, m0) = (e2e.cache_stats().hits, e2e.cache_stats().misses);
            let t = Instant::now();
            for i in 0..n_dec {
                let l = e2e.forward_tokens(&[next])?;
                next = forced.as_ref().map_or_else(|| argmax(&l), |f| f[i]);
                out.push(next);
            }
            let dec_s = t.elapsed().as_secs_f64();
            let (dh, dm) = (e2e.cache_stats().hits - h0, e2e.cache_stats().misses - m0);
            eprintln!(
                "HY41_PF_DECODE n={n} tokens={n_dec} hit_pct={:.2} ms_per_tok={:.1} tok_s={:.2} pcw_total={}",
                dh as f64 * 100.0 / (dh + dm).max(1) as f64,
                dec_s * 1e3 / n_dec.max(1) as f64,
                n_dec as f64 / dec_s,
                e2e.cache.pf_stats.pcw
            );
            eprintln!(
                "HY41_PF_BENCH n={n} chunk={chunk} wall_sec={pf_s:.2} prefill_tps={:.1} decode_tps={:.2} vram_used_gib={:.2} (free {:.0}->{:.0} MiB) gen={:?}",
                n as f64 / pf_s,
                n_dec as f64 / dec_s,
                (total - free1.min(free0)) as f64 / 1073741824.0,
                free0 as f64 / 1048576.0,
                free1 as f64 / 1048576.0,
                tok.decode(&out, false).unwrap_or_default()
            );
        }
        drop(e2e);
        drop(w);
        driver.primary_ctx_release(0).map_err(err)?;
        eprintln!("HY41_PF_GATES gate1={gate1} gate2={gate2}");
        if !(gate1 && gate2) {
            return Err(format!("프리필 정합 게이트 실패: gate1={gate1} gate2={gate2}"));
        }
        Ok(())
    }

    /// 탐욕 `n`토큰(첫 토큰은 프리필 로짓에서) AR 생성.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn greedy(e: &mut Hy41E2eExecutor<'_, '_>, first: &[f32], n: usize) -> Result<Vec<u32>> {
        let mut next = argmax_row(first, 0);
        let mut out = vec![next];
        while out.len() < n {
            let l = e.forward_tokens(&[next])?;
            next = argmax_row(&l, 0);
            out.push(next);
        }
        Ok(out)
    }

    /// [H4-S36] 멀티턴 프리픽스 재사용 E2E(실모델·GPU0 단독): 1턴(`HY41_REUSE_CTX`, 기본 32768토큰) 프리필 +
    /// 16토큰 생성 뒤 2턴(1턴 + `HY41_REUSE_ADD`, 기본 128토큰)을 ① 재사용 ② 초기화 전량 프리필 ③ 전량 재실행
    /// (대조군)으로 비교한다. 승격·PCW·bus 승격 끔, δ=0, 디코드 미스 전부 CPU(bus 0: 미스의 bus/CPU 분배 순서가
    /// 세션 누적 빈도에 의존하고 CPU·GPU 산술은 비트 동일하지 않으므로)로 엔진 자체 결정론을 확보한다.
    /// 판정: 재사용 위치(청크 경계)·`pos`·히스토리·층별 `end`·새 체크포인트 일치, 로짓 비트 동일(①=②, ②=③),
    /// 탐욕 `HY41_REUSE_GEN`(기본 32)토큰 완전 일치, 갈라진 프롬프트는 재사용 0.
    /// 코퍼스: `HY41_REUSE_CORPUS` 또는 `HY41_LONGCTX_CORPUS`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실모델 Hy41·GPU0 단독 필요(멀티턴 프리픽스 재사용 E2E)"]
    fn hy41_prefix_reuse_e2e() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-3.05bpw".into());
        let dir = Path::new(&root);
        let num = |k: &str, d: usize| -> usize { std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d) };
        let (ctx, add, gen) = (num("HY41_REUSE_CTX", 32768), num("HY41_REUSE_ADD", 128), num("HY41_REUSE_GEN", 32));
        for (k, v) in [
            ("HY41_CACHE_BIAS", "0"),
            ("HY41_PREFILL_CACHE_BIAS", "0"),
            ("HY41_PCW", "0"),
            ("HY41_BUS_PROMOTE_K", "0"),
            ("HY41_PROMOTE_DURING_DECODE", "0"),
            ("HY41_BUS_SHARE", "0"),
        ] {
            if std::env::var(k).is_err() {
                std::env::set_var(k, v);
            }
        }
        let tok = ds_core::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("토크나이저 로드 실패: {e}"))?;
        let corpus = std::env::var("HY41_REUSE_CORPUS")
            .or_else(|_| std::env::var("HY41_LONGCTX_CORPUS"))
            .map_err(|_| "HY41_REUSE_CORPUS/HY41_LONGCTX_CORPUS 미지정".to_string())?;
        let text = std::fs::read_to_string(&corpus).map_err(|e| format!("코퍼스 읽기 실패: {e}"))?;
        let ids = tok.encode(&text).map_err(|e| format!("encode 실패: {e}"))?;
        if ids.len() < ctx + add + 600 {
            return Err(format!("코퍼스 토큰 부족 {} < {}", ids.len(), ctx + add + 600));
        }
        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let cu = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(cu).map_err(err)?;
        let w = Hy41CoreWeights::load_core_only(dir, &driver, cu)?;
        let budget = (HY41_DEFAULT_VRAM_BUDGET_GIB * 1073741824.0) as usize;
        let cap = ctx + add + gen + 640;
        let mut e = Hy41E2eExecutor::new(&driver, &w, dir, cap, budget, u32::MAX)?;
        if let Some(p) = crate::hy41_hw_profile::get() {
            eprintln!("REUSE_BANNER {}", p.banner);
        }
        eprintln!("REUSE_LOAD cap={cap} slots={} resident={} snap_mib={:.2}", e.slot_capacity(), e.resident_experts(),
            e.exec.ring_snapshot_bytes() as f64 / 1048576.0);
        let (p1, p2) = (&ids[..ctx], &ids[..ctx + add]);
        e.reset_session();
        let t = Instant::now();
        let (l1, _, r1) = e.prefill_reuse(p1)?;
        let turn1 = t.elapsed().as_secs_f64();
        let g = e.reuse_granularity();
        let c1 = reuse_checkpoint_for(ctx, g).ok_or("1턴 체크포인트 없음")?;
        assert_eq!(r1, 0, "첫 요청은 재사용 없음");
        assert_eq!(e.reuse_checkpoint(), Some(c1), "1턴 링 스냅샷 체크포인트");
        // 어시스턴트 응답 16토큰(디코드 경로가 링·DSA KV를 c1 이후로 덮어씀).
        let _ = greedy(&mut e, &l1, 17)?;
        assert_eq!(e.pos, ctx + 16);
        // ① 재사용.
        let t = Instant::now();
        let (lr, _, reused) = e.prefill_reuse(p2)?;
        let ttft_r = t.elapsed().as_secs_f64();
        assert_eq!(reused, c1, "재사용 위치");
        assert_eq!(e.pos, p2.len());
        assert_eq!(e.token_history.as_slice(), p2, "토큰 히스토리");
        assert!(e.exec.cache.iter().flatten().all(|c| c.end == p2.len()), "층별 end");
        assert_eq!(e.reuse_checkpoint(), reuse_checkpoint_for(p2.len(), g), "2턴 체크포인트 갱신");
        let gen_r = greedy(&mut e, &lr, gen)?;
        // ② 초기화 전량 프리필.
        e.reset_session();
        let t = Instant::now();
        let (lf, _, r0) = e.prefill_reuse(p2)?;
        let ttft_f = t.elapsed().as_secs_f64();
        assert_eq!(r0, 0);
        let gen_f = greedy(&mut e, &lf, gen)?;
        // ③ 대조군: 전량 프리필 재실행(엔진 자체 결정론 바닥).
        e.reset_session();
        let (lf2, _, _) = e.prefill_reuse(p2)?;
        let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let (cos_rf, max_rf) = metrics(&lr, &lf);
        let (cos_ff, max_ff) = metrics(&lf2, &lf);
        let same = gen_r.iter().zip(&gen_f).take_while(|(a, b)| a == b).count();
        eprintln!(
            "REUSE_E2E ctx={ctx} add={add} g={g} ckpt={c1} reused={reused} recompute={} turn1_s={turn1:.3} ttft_full_s={ttft_f:.3} ttft_reuse_s={ttft_r:.3} speedup={:.1}x",
            p2.len() - reused,
            ttft_f / ttft_r.max(1e-9)
        );
        eprintln!(
            "REUSE_LOGITS reuse_vs_full cos={cos_rf:.10} max_abs={max_rf:.3e} bit_diff={}/{} top1={}/{} | full_vs_full cos={cos_ff:.10} max_abs={max_ff:.3e} bit_diff={}/{}",
            bits(&lr, &lf),
            lr.len(),
            argmax_row(&lr, 0),
            argmax_row(&lf, 0),
            bits(&lf2, &lf),
            lf.len()
        );
        eprintln!(
            "REUSE_GEN same={same}/{gen} reuse={:?} full={:?}",
            tok.decode(&gen_r, false).unwrap_or_default(),
            tok.decode(&gen_f, false).unwrap_or_default()
        );
        // 갈라진 프롬프트(히스토리와 접두 불일치)는 초기화 후 전량 프리필.
        let (_, _, r3) = e.prefill_reuse(&ids[ctx + add..ctx + add + 600])?;
        eprintln!("REUSE_DIVERGE reused={r3} ckpt={:?}", e.reuse_checkpoint());
        drop(e);
        drop(w);
        driver.primary_ctx_release(0).map_err(err)?;
        assert_eq!(r3, 0, "갈라진 프롬프트 재사용 금지");
        assert_eq!(bits(&lf2, &lf), 0, "전량 프리필 결정론(동결 상태)");
        assert_eq!(bits(&lr, &lf), 0, "재사용 로짓 비트 불일치 cos={cos_rf}");
        assert_eq!(same, gen, "재사용·전량 프리필 탐욕 생성 불일치");
        Ok(())
    }
}

/// 롱컨텍스트 정식 벤치(실모델·GPU0, `#[ignore]`). SWA 링·DFly·히스토리 롤백에 실행기 내부 필드를 쓴다.
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "hy41_longctx_bench.rs"]
mod longctx_bench;
