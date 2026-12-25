//! 청크 프리필용 FP16/INT8 `cublasGemmEx` 최소 래퍼(`cublas_bf16.rs`는 수정하지 않고 라이브러리 탐색 함수만 재사용한다).
//!
//! Row-major `C[M,N] = X[M,K] · W[N,K]ᵀ` 를 column-major 동치 `Cᵀ[N,M] = Wᵀ·Xᵀ`로 실행한다.
//! FP16 입력/FP32 누산·출력(`CUBLAS_COMPUTE_32F`) 또는 INT8 입력/INT32 출력(`CUBLAS_COMPUTE_32I`).

use std::ffi::c_void;
use std::ptr;

use crate::cublas_bf16::cublas_library_candidates;

const CUDA_R_32F: i32 = 0;
const CUDA_R_16F: i32 = 2;
const CUDA_R_8I: i32 = 3;
const CUDA_R_32I: i32 = 10;
const OP_N: i32 = 0;
const OP_T: i32 = 1;
const COMPUTE_16F: i32 = 64;
const COMPUTE_32F: i32 = 68;
const COMPUTE_32I: i32 = 72;
const GEMM_DEFAULT: i32 = -1;

type Handle = *mut c_void;
type CreateFn = unsafe extern "C" fn(*mut Handle) -> i32;
type DestroyFn = unsafe extern "C" fn(Handle) -> i32;
type SetStreamFn = unsafe extern "C" fn(Handle, *mut c_void) -> i32;
#[allow(clippy::type_complexity)]
type GemmExFn = unsafe extern "C" fn(
    Handle, i32, i32, i32, i32, i32, *const c_void, *const c_void, i32, i32, *const c_void, i32, i32, *const c_void,
    *mut c_void, i32, i32, i32, i32,
) -> i32;

#[allow(clippy::type_complexity)]
type GemmSbExFn = unsafe extern "C" fn(
    Handle, i32, i32, i32, i32, i32, *const c_void, *const c_void, i32, i32, i64, *const c_void, i32, i32, i64,
    *const c_void, *mut c_void, i32, i32, i64, i32, i32, i32,
) -> i32;

pub struct CublasF16 {
    _lib: libloading::Library,
    handle: Handle,
    set_stream: SetStreamFn,
    gemm_ex: GemmExFn,
    gemm_sb_ex: GemmSbExFn,
    destroy: DestroyFn,
}

impl CublasF16 {
    pub fn load() -> Result<Self, String> {
        let mut last = String::from("cuBLAS 후보 경로 없음");
        for cand in cublas_library_candidates() {
            match Self::load_from(&cand) {
                Ok(c) => {
                    eprintln!("[qwen4-cublas] 활성: {cand}");
                    return Ok(c);
                }
                Err(e) => last = e,
            }
        }
        eprintln!(
            "[qwen4-cublas] 경고: libcublas 로드 실패({last}) — 수제 프리필 폴백(속도 저하 가능). \
             라이브러리 경로를 DS_CUBLAS_PATH로 직접 지정할 수 있습니다."
        );
        Err(last)
    }

    fn load_from(path: &str) -> Result<Self, String> {
        let lib = unsafe { libloading::Library::new(path) }.map_err(|e| format!("{path}: {e}"))?;
        macro_rules! sym {
            ($n:literal, $t:ty) => {{
                let s: libloading::Symbol<'_, $t> =
                    unsafe { lib.get(concat!($n, "\0").as_bytes()) }.map_err(|e| format!("{}: {e}", $n))?;
                *s
            }};
        }
        let create: CreateFn = sym!("cublasCreate_v2", CreateFn);
        let destroy: DestroyFn = sym!("cublasDestroy_v2", DestroyFn);
        let set_stream: SetStreamFn = sym!("cublasSetStream_v2", SetStreamFn);
        let gemm_ex: GemmExFn = sym!("cublasGemmEx", GemmExFn);
        let gemm_sb_ex: GemmSbExFn = sym!("cublasGemmStridedBatchedEx", GemmSbExFn);
        let mut handle: Handle = ptr::null_mut();
        let st = unsafe { create(&mut handle) };
        if st != 0 || handle.is_null() {
            return Err(format!("cublasCreate_v2 실패 {st}"));
        }
        Ok(Self { _lib: lib, handle, set_stream, gemm_ex, gemm_sb_ex, destroy })
    }

    /// `C[m,n] (f32) = beta·C + X[m,k] (f16) · W[n,k]ᵀ (f16)`. 포인터는 디바이스 주소.
    pub unsafe fn gemm_f16_nt(&self, m: usize, n: usize, k: usize, x: u64, w: u64, c: u64, beta: f32, stream: *mut c_void) -> Result<(), String> {
        let ss = (self.set_stream)(self.handle, stream);
        if ss != 0 {
            return Err(format!("cublasSetStream 실패 {ss}"));
        }
        let alpha = 1.0f32;
        let (n32, m32, k32) = (n as i32, m as i32, k as i32);
        let st = (self.gemm_ex)(
            self.handle, OP_T, OP_N, n32, m32, k32,
            &alpha as *const f32 as *const c_void,
            w as *const c_void, CUDA_R_16F, k32,
            x as *const c_void, CUDA_R_16F, k32,
            &beta as *const f32 as *const c_void,
            c as *mut c_void, CUDA_R_32F, n32,
            COMPUTE_32F, GEMM_DEFAULT,
        );
        if st != 0 {
            return Err(format!("cublasGemmEx(f16) 실패 {st}"));
        }
        Ok(())
    }

    /// `C[m,n] (f16) = beta·C + X[m,k] (f16) · W[n,k]ᵀ (f16)` with FP16 accumulate (`CUBLAS_COMPUTE_16F`, SM86 142 TFLOPS).
    /// `beta_one`이 참이면 기존 C에 누산한다(lo 잔차 합산용).
    pub unsafe fn gemm_f16_nt_acc16(&self, m: usize, n: usize, k: usize, x: u64, w: u64, c: u64, beta_one: bool, stream: *mut c_void) -> Result<(), String> {
        let ss = (self.set_stream)(self.handle, stream);
        if ss != 0 {
            return Err(format!("cublasSetStream 실패 {ss}"));
        }
        let alpha: u16 = 0x3C00; // f16 1.0
        let beta: u16 = if beta_one { 0x3C00 } else { 0 };
        let (n32, m32, k32) = (n as i32, m as i32, k as i32);
        let st = (self.gemm_ex)(
            self.handle, OP_T, OP_N, n32, m32, k32,
            &alpha as *const u16 as *const c_void,
            w as *const c_void, CUDA_R_16F, k32,
            x as *const c_void, CUDA_R_16F, k32,
            &beta as *const u16 as *const c_void,
            c as *mut c_void, CUDA_R_16F, n32,
            COMPUTE_16F, GEMM_DEFAULT,
        );
        if st != 0 {
            return Err(format!("cublasGemmEx(f16-acc16) 실패 {st}"));
        }
        Ok(())
    }

    /// `C[m,n] (i32) = X[m,k] (i8) · W[n,k]ᵀ (i8)`. m·n·k는 4의 배수.
    pub unsafe fn gemm_i8_nt(&self, m: usize, n: usize, k: usize, x: u64, w: u64, c: u64, stream: *mut c_void) -> Result<(), String> {
        let ss = (self.set_stream)(self.handle, stream);
        if ss != 0 {
            return Err(format!("cublasSetStream 실패 {ss}"));
        }
        let (alpha, beta) = (1i32, 0i32);
        let (n32, m32, k32) = (n as i32, m as i32, k as i32);
        let st = (self.gemm_ex)(
            self.handle, OP_T, OP_N, n32, m32, k32,
            &alpha as *const i32 as *const c_void,
            w as *const c_void, CUDA_R_8I, k32,
            x as *const c_void, CUDA_R_8I, k32,
            &beta as *const i32 as *const c_void,
            c as *mut c_void, CUDA_R_32I, n32,
            COMPUTE_32I, GEMM_DEFAULT,
        );
        if st != 0 {
            return Err(format!("cublasGemmEx(i8) 실패 {st}"));
        }
        Ok(())
    }
}

impl CublasF16 {
    /// split-K INT8: `C[s][m,n] (i32) = X[m, s·ks..(s+1)·ks] · W[n, s·ks..]ᵀ`, s = 0..splits (k = splits·ks, 부분합은 호출자가 합산).
    pub unsafe fn gemm_i8_nt_splitk(&self, m: usize, n: usize, k: usize, splits: usize, x: u64, w: u64, c: u64, stream: *mut c_void) -> Result<(), String> {
        let ss = (self.set_stream)(self.handle, stream);
        if ss != 0 {
            return Err(format!("cublasSetStream 실패 {ss}"));
        }
        let (alpha, beta) = (1i32, 0i32);
        let ks = k / splits;
        let (n32, m32, k32, ks32) = (n as i32, m as i32, k as i32, ks as i32);
        let st = (self.gemm_sb_ex)(
            self.handle, OP_T, OP_N, n32, m32, ks32,
            &alpha as *const i32 as *const c_void,
            w as *const c_void, CUDA_R_8I, k32, ks as i64,
            x as *const c_void, CUDA_R_8I, k32, ks as i64,
            &beta as *const i32 as *const c_void,
            c as *mut c_void, CUDA_R_32I, n32, (m * n) as i64,
            splits as i32, COMPUTE_32I, GEMM_DEFAULT,
        );
        if st != 0 {
            return Err(format!("cublasGemmStridedBatchedEx(i8 split-K) 실패 {st}"));
        }
        Ok(())
    }
}

impl Drop for CublasF16 {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.destroy)(self.handle);
        }
    }
}
