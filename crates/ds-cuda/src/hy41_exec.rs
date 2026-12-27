//! Hy4.1-flash 단일 시퀀스 실행기. 모든 연산을 한 스트림에서 M=1..16 공용 순서로 실행한다.
//! 위치는 층별로 연속이어야 한다. 새 시퀀스는 각 층의 pos=0부터 시작한다.
//! Phase 1에서는 Engram과 라우팅된 전문가 합산을 호출자에게 남긴다.

use crate::cubin_registry::{embedded_cubin, KernelId, KernelId::*};
use crate::driver::{CudaDriver, CudaModule, CudaStream, DeviceBuf};
use crate::fitq2_exec::{fitq2_a8_scratch_layout, Fitq2Kernels};
use crate::hy41_weights::*;
use ds_core::fitq2_pack::{decode_fq_matrix, dequant_fq_matrix, Fitq2Pack, Fitq2Storage};
use std::ffi::c_void;

const D: usize = HY41_HIDDEN_SIZE as usize;
const ROWS: usize = 16;
const VOCAB: usize = 120832;
const MAX_K: usize = 64 * 256;
type Result<T> = std::result::Result<T, String>;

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
        || output.len() * 8 < w.len() / k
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
        butterfly(&mut tmp, k);
        for (i, (r, &v)) in rows.iter_mut().zip(&tmp).enumerate() {
            let neg = bit(input, i % k) ^ bit(output, b * 128 + i / k);
            *r = (v * scale) as f32 * if neg == 0 { 1. } else { -1. };
        }
    }
    Ok(())
}
fn unpack_kv(pack: &Fitq2Pack, w: &Hy41Linear, heads: usize) -> Result<Vec<f32>> {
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
            rot_out: 128,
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
            rot_out: 128,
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
    unrotate(
        &mut values,
        k,
        pack.part_bytes(sign, "bits").map_err(err)?,
        part("out_signs")?,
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
struct Fp32Gemv {
    _lib: libloading::Library,
    handle: Handle,
    gemv: Sgemv,
    destroy: unsafe extern "C" fn(Handle) -> i32,
}
impl Fp32Gemv {
    fn load(st: &CudaStream<'_>) -> Result<Self> {
        // SAFETY: cuBLAS v2 ABI. 핸들 파괴가 끝날 때까지 라이브러리를 보유한다.
        unsafe {
            let lib = crate::cublas_bf16::cublas_library_candidates()
                .into_iter()
                .find_map(|p| libloading::Library::new(p).ok())
                .ok_or("Hy41 cuBLAS 누락")?;
            let create = lib
                .get::<unsafe extern "C" fn(*mut Handle) -> i32>(b"cublasCreate_v2")
                .map_err(err)?;
            let set = lib
                .get::<unsafe extern "C" fn(Handle, Handle) -> i32>(b"cublasSetStream_v2")
                .map_err(err)?;
            let destroy = *lib.get(b"cublasDestroy_v2").map_err(err)?;
            let gemv = *lib.get(b"cublasSgemv_v2").map_err(err)?;
            let mut handle = std::ptr::null_mut();
            if create(&mut handle) != 0 {
                return Err("cuBLAS 초기화 실패".into());
            }
            let status = set(handle, st.handle());
            let obj = Self {
                _lib: lib,
                handle,
                gemv,
                destroy,
            };
            if status != 0 {
                return Err(format!("cuBLAS 스트림 오류 {status}"));
            }
            Ok(obj)
        }
    }
    fn apply(&self, w: u64, x: u64, y: u64, m: usize, n: usize, k: usize) -> Result<()> {
        for r in 0..m {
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
                    (x + 4 * (r * k) as u64) as _,
                    1,
                    &0.,
                    (y + 4 * (r * n) as u64) as _,
                    1,
                )
            };
            if s != 0 {
                return Err(format!("cuBLAS SGEMV 오류 {s}"));
            }
        }
        Ok(())
    }
}
impl Drop for Fp32Gemv {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.handle);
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
    bf: CudaModule<'d>,
    fp: Fp32Gemv,
    fit: Fitq2Kernels<'d>,
    st: CudaStream<'d>,
    a: DeviceBuf<'d>,
    scale: u64,
    sum: u64,
}
impl<'d> Kernels<'d> {
    fn new(d: &'d CudaDriver) -> Result<Self> {
        let st = d.stream_create(1).map_err(err)?;
        let (_, sc, su, len) = fitq2_a8_scratch_layout(ROWS, MAX_K)?;
        let a = d.mem_alloc(len).map_err(err)?;
        Ok(Self {
            mla: module(d, Hy41IhcPre.artifact_stem())?,
            idx: module(d, Hy41IdxPoolKey.artifact_stem())?,
            bf: module(d, crate::qwen4_fitq_gpu::QWEN4_CUBIN_STEM)?,
            fp: Fp32Gemv::load(&st)?,
            fit: Fitq2Kernels::load(d)?,
            st,
            scale: a.as_raw() + sc,
            sum: a.as_raw() + su,
            a,
        })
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
                if !self
                    .fit
                    .mma_m16_fused(&self.st, b, a, s, u, y, m, 0, 0, 0, 0, 1, false)?
                {
                    self.fit.mma_s8_b128_f32(&self.st, b, a, s, u, y, m)?;
                }
                Ok(())
            }
        }
    }
    fn norm(&self, w: &Hy41ExactParam, x: u64, m: usize, n: usize) -> Result<()> {
        check_shape(&w.name, &w.shape, &[n])?;
        let bf = match w.dtype {
            Hy41ExactDtype::Bf16 => 1i32,
            Hy41ExactDtype::F32 => 0,
            _ => return Err(format!("{} 정규화 형식 오류", w.name)),
        };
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
    kv: DeviceBuf<'d>,
    pools: Option<Pools<'d>>,
    end: usize,
}
fn upload<'d>(d: &'d CudaDriver, st: &CudaStream<'_>, data: &[u8]) -> Result<DeviceBuf<'d>> {
    let buf = d.mem_alloc(data.len()).map_err(err)?;
    buf.copy_from_host(data, st).map_err(err)?;
    st.synchronize().map_err(err)?;
    Ok(buf)
}
impl<'d> Cache<'d> {
    fn new(
        d: &'d CudaDriver,
        st: &CudaStream<'_>,
        pack: &Fitq2Pack,
        l: &Hy41LayerCore,
        cap: usize,
    ) -> Result<Self> {
        let b = unpack_kv(pack, &l.attn.kv_b_proj, if l.is_dsa { 32 } else { 64 })?;
        let kv_b = upload(d, st, bytes(&b))?;
        let kv = d
            .mem_alloc(4 * 576 * if l.is_dsa { cap } else { 512 })
            .map_err(err)?;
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
            kv,
            pools,
            end: 0,
        })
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
    shared: DeviceBuf<'d>,
    routed: DeviceBuf<'d>,
    router: DeviceBuf<'d>,
    ids: DeviceBuf<'d>,
    weights: DeviceBuf<'d>,
    logits: DeviceBuf<'d>,
}
impl<'w, 'd> Hy41Exec<'w, 'd> {
    pub fn new(driver: &'d CudaDriver, w: &'w Hy41CoreWeights<'d>, cap: usize) -> Result<Self> {
        if !(1..=1048576).contains(&cap) {
            return Err(format!("Hy41 컨텍스트 범위 오류 {cap}"));
        }
        let k = Kernels::new(driver)?;
        let buf = |width| driver.mem_alloc(ROWS * width * 4).map_err(err);
        let positions: Vec<_> = (0..cap as i32).flat_map(i32::to_le_bytes).collect();
        let pos = upload(driver, &k.st, &positions)?;
        // 풀 첫 위치만 읽지만 CUDA ABI는 절대 위치로 표를 색인한다.
        let mut table = vec![0f32; cap * 64];
        for (p, row) in table.chunks_exact_mut(64).enumerate().step_by(4) {
            for i in 0..32 {
                let angle = p as f32 * (1. / 1e7f32.powf(i as f32 / 32.));
                let (s, c) = angle.sin_cos();
                row[2 * i] = c;
                row[2 * i + 1] = s;
            }
        }
        let freqs = upload(driver, &k.st, bytes(&table))?;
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
            scores: buf(cap.div_ceil(4))?,
            sel: buf(512)?,
            shared: buf(D)?,
            routed: buf(1536)?,
            router: buf(512)?,
            ids: buf(16)?,
            weights: buf(16)?,
            logits: buf(VOCAB)?,
        })
    }
    pub fn stream(&self) -> &CudaStream<'d> {
        &self.k.st
    }
    /// [M,4,3072] FP32 잔차 스트림의 디바이스 주소.
    pub fn streams(&self) -> u64 {
        self.streams.as_raw()
    }
    pub fn embed_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        let m = tokens.len();
        check_rows(m)?;
        let mut h = vec![0.; m * 4 * D];
        for (&token, row) in tokens.iter().zip(h.chunks_exact_mut(4 * D)) {
            self.w.host_tables().read_row_f32(
                "model.embed_tokens.weight",
                token as usize,
                &mut row[..D],
            )?;
            for i in 1..4 {
                row.copy_within(0..D, i * D)
            }
        }
        self.streams
            .copy_from_host(bytes(&h), self.stream())
            .map_err(err)?;
        self.stream().synchronize().map_err(err)?;
        self.m = m;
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
        let f = f32_param(&h.hc_fn, 8 * 4 * D)?;
        let b = f32_param(&h.hc_base, 8)?;
        let s = f32_param(&h.hc_scale, 2)?;
        self.k.launch(
            Hy41IhcPre,
            m,
            1,
            256,
            args![self.streams(), f, b, s, self.x.as_raw(), self.post.as_raw()],
        )?;
        self.k.norm(norm, self.x.as_raw(), m, D)
    }
    fn post(&self, y: u64, norm: &Hy41ExactParam, m: usize) -> Result<()> {
        self.k.norm(norm, y, m, D)?;
        self.k.launch(
            Hy41IhcPost,
            12,
            m,
            256,
            args![self.streams(), y, self.post.as_raw()],
        )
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
        let (x, q, t, h) = (
            self.x.as_raw(),
            self.iq.as_raw(),
            self.ik.as_raw(),
            self.iw.as_raw(),
        );
        let (v, g) = (pool.value.as_raw(), pool.gate.as_raw());
        let offset = (start % 4 * 128 * 4) as u64;
        self.k
            .project(&w.query_projection, self.qr.as_raw(), q, m, 2048, 1024)?;
        self.k.rope(q, 0, pos, m, 16, 128, 1e7)?;
        self.k.project(&w.head_weight_projection, x, h, m, 16, D)?;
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
        self.k.launch(
            Hy41IdxScoreSelect,
            m,
            1,
            512,
            args![
                q,
                keys,
                h,
                pos,
                self.scores.as_raw(),
                self.sel.as_raw(),
                count as i32,
                0i32
            ],
        )
    }
    /// 연속 위치의 M개 토큰을 처리한 뒤 KV를 확정한다. SWA는 읽기가 끝난 뒤 링에 기록한다.
    pub fn run_attn_block(&mut self, layer_idx: usize, start: usize, m: usize) -> Result<()> {
        self.check(m)?;
        let l = self.w.layers.get(layer_idx).ok_or("Hy41 층 범위 오류")?;
        let end = self.cache[layer_idx].as_ref().map_or(0, |c| c.end);
        if start > self.cap.saturating_sub(m) || m > self.cap || (start != 0 && start != end) {
            return Err(format!(
                "L{layer_idx}: KV 위치 오류 pos={start}, M={m}, end={end}"
            ));
        }
        if self.cache[layer_idx].is_none() {
            self.cache[layer_idx] = Some(Cache::new(
                self.driver,
                self.stream(),
                self.w.pack(),
                l,
                self.cap,
            )?);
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
        let stage = if ring == 0 { 0u64 } else { self.stage.as_raw() };
        let append = |dst: u64, r: i32| {
            k.launch(
                Hy41MlaKvAppendI8,
                18,
                m,
                32,
                args![latent, pe, pos, dst, 0u64, 3i32, r],
            )
        };
        if ring == 0 {
            append(kv, 0)?
        } else {
            append(stage, -1)?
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
                0u64,
                stage,
                0u64,
                pos,
                self.sel.as_raw(),
                out,
                3i32,
                ring
            ],
        )?;
        if ring != 0 {
            append(kv, ring)?
        }
        k.exec_linear(&w.o_proj, out, x, m, D, h * 256)?;
        self.post(x, &w.post_proj_norm, m)?;
        self.cache[layer_idx].as_mut().unwrap().end = start + m;
        Ok(())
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
        self.pre(&l.hc_mlp, &l.post_attention_layernorm, m)?;
        self.swiglu(&w.gate_proj, &w.up_proj, &w.down_proj, m, 13824)?;
        self.post(self.shared.as_raw(), &w.post_fc2_norm, m)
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
            args![logits, bias, ids, weights],
        )?;
        let s = &w.shared_experts;
        self.swiglu(&s.gate_proj, &s.up_proj, &s.down_proj, m, 1536)?;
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
        self.k.launch(
            Hy41IhcHeadCollapse,
            m,
            1,
            256,
            args![self.streams(), f, b, s, x],
        )?;
        self.k.norm(&self.w.final_norm, x, m, D)?;
        self.k
            .exec_linear(&self.w.lm_head, x, self.logits.as_raw(), m, VOCAB, D)?;
        Ok(self.logits.as_raw())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::Path;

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
    fn read(e: &Hy41Exec<'_, '_>, addr: u64, n: usize) -> Vec<f32> {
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
    fn metrics(a: &[f32], b: &[f32]) -> (f64, f64) {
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
}
