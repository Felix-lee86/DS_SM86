//! `libcublas.so.12` 동적 로딩 기반 BF16 Strided-Batched GEMM 래퍼.
//!
//! 프리필 어텐션의 QKᵀ / PV 행렬곱을 cuBLAS Tensor Core로 실행하기 위한
//! 최소 래퍼다. 라이브러리 미가용 시 안전하게 오류를 반환하고 호출자는
//! 기존 SIMT 어텐션 경로로 폴백한다.

use std::ffi::c_void;
use std::ptr;

pub const CUBLAS_BF16_LIB_LINUX: &str = "libcublas.so.12";
pub const CUBLAS_BF16_LIB_WINDOWS: &str = "cublas64_12.dll";

const CUDA_R_16BF: i32 = 14;
const CUDA_R_32F: i32 = 0;
const CUDA_R_8I: i32 = 3;
const CUDA_R_32I: i32 = 10;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUBLAS_COMPUTE_32I: i32 = 72;
const CUBLAS_GEMM_DEFAULT: i32 = -1;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: i32 = 99;
const CUBLAS_STATUS_SUCCESS: i32 = 0;

type CublasHandle = *mut c_void;

type CublasCreateFn = unsafe extern "C" fn(*mut CublasHandle) -> i32;
type CublasDestroyFn = unsafe extern "C" fn(CublasHandle) -> i32;
type CublasSetStreamFn = unsafe extern "C" fn(CublasHandle, *mut c_void) -> i32;
#[allow(clippy::too_many_arguments)]
type CublasGemmStridedBatchedExFn = unsafe extern "C" fn(
    CublasHandle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const c_void,
    *const c_void,
    i32,
    i32,
    i64,
    *const c_void,
    i32,
    i32,
    i64,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i64,
    i32,
    i32,
    i32,
) -> i32;

#[allow(clippy::too_many_arguments)]
type CublasGemmExFn = unsafe extern "C" fn(
    CublasHandle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const c_void,
    *const c_void,
    i32,
    i32,
    *const c_void,
    i32,
    i32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
) -> i32;

/// BF16 cuBLAS 래퍼 오류.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CublasBf16Error {
    LibraryUnavailable(String),
    SymbolLoadFailed(String),
    CublasStatus { op: &'static str, code: i32 },
    InvalidArgument(&'static str),
    NullPointer(&'static str),
}

impl std::fmt::Display for CublasBf16Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LibraryUnavailable(msg) => write!(f, "cuBLAS 라이브러리 로드 실패: {msg}"),
            Self::SymbolLoadFailed(sym) => write!(f, "cuBLAS 심볼 로드 실패: {sym}"),
            Self::CublasStatus { op, code } => write!(f, "{op} 실패 (CUBLAS_STATUS={code})"),
            Self::InvalidArgument(name) => write!(f, "유효하지 않은 인자: {name}"),
            Self::NullPointer(name) => write!(f, "필수 포인터 null: {name}"),
        }
    }
}

impl std::error::Error for CublasBf16Error {}

pub struct CublasBf16 {
    _library: libloading::Library,
    handle: CublasHandle,
    set_stream: CublasSetStreamFn,
    gemm_batched: CublasGemmStridedBatchedExFn,
    gemm_ex: CublasGemmExFn,
    destroy: CublasDestroyFn,
}

impl CublasBf16 {
    pub const fn default_library_name() -> &'static str {
        if cfg!(target_os = "windows") {
            CUBLAS_BF16_LIB_WINDOWS
        } else {
            CUBLAS_BF16_LIB_LINUX
        }
    }

    pub fn load() -> Result<Self, CublasBf16Error> {
        Self::load_from(Self::default_library_name())
    }

    pub fn load_from(library_name: &str) -> Result<Self, CublasBf16Error> {
        let library = unsafe { libloading::Library::new(library_name) }
            .map_err(|e| CublasBf16Error::LibraryUnavailable(format!("{library_name}: {e}")))?;
        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let sym: libloading::Symbol<'_, $ty> = unsafe {
                    library
                        .get(concat!($name, "\0").as_bytes())
                        .map_err(|e| CublasBf16Error::SymbolLoadFailed(format!("{}: {e}", $name)))?
                };
                *sym
            }};
        }
        let create: CublasCreateFn = load_sym!("cublasCreate_v2", CublasCreateFn);
        let destroy = load_sym!("cublasDestroy_v2", CublasDestroyFn);
        let set_stream = load_sym!("cublasSetStream_v2", CublasSetStreamFn);
        let gemm_batched = load_sym!(
            "cublasGemmStridedBatchedEx",
            CublasGemmStridedBatchedExFn
        );
        let gemm_ex = load_sym!("cublasGemmEx", CublasGemmExFn);
        let mut handle: CublasHandle = ptr::null_mut();
        let status = unsafe { create(&mut handle) };
        if status != CUBLAS_STATUS_SUCCESS || handle.is_null() {
            return Err(CublasBf16Error::CublasStatus {
                op: "cublasCreate_v2",
                code: status,
            });
        }
        Ok(Self {
            _library: library,
            handle,
            set_stream,
            gemm_batched,
            gemm_ex,
            destroy,
        })
    }

    /// BF16 A/B → FP32 C `C[m,n] = alpha * op(A)[m,k] * op(B)[k,n] + beta * C`
    /// strided-batched GEMM. 모든 행렬은 column-major 레이아웃이다.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_strided_batched(
        &self,
        transa: i32,
        transb: i32,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: *const u8,
        lda: usize,
        stride_a: i64,
        b: *const u8,
        ldb: usize,
        stride_b: i64,
        beta: f32,
        c: *mut f32,
        ldc: usize,
        stride_c: i64,
        batch_count: usize,
        stream: *mut c_void,
    ) -> Result<(), CublasBf16Error> {
        if m == 0 || n == 0 || k == 0 || batch_count == 0 {
            return Err(CublasBf16Error::InvalidArgument("gemm 차원/batch"));
        }
        let m32 = i32::try_from(m).map_err(|_| CublasBf16Error::InvalidArgument("m"))?;
        let n32 = i32::try_from(n).map_err(|_| CublasBf16Error::InvalidArgument("n"))?;
        let k32 = i32::try_from(k).map_err(|_| CublasBf16Error::InvalidArgument("k"))?;
        let lda32 = i32::try_from(lda).map_err(|_| CublasBf16Error::InvalidArgument("lda"))?;
        let ldb32 = i32::try_from(ldb).map_err(|_| CublasBf16Error::InvalidArgument("ldb"))?;
        let ldc32 = i32::try_from(ldc).map_err(|_| CublasBf16Error::InvalidArgument("ldc"))?;
        let batch32 = i32::try_from(batch_count)
            .map_err(|_| CublasBf16Error::InvalidArgument("batch_count"))?;
        if a.is_null() {
            return Err(CublasBf16Error::NullPointer("A"));
        }
        if b.is_null() {
            return Err(CublasBf16Error::NullPointer("B"));
        }
        if c.is_null() {
            return Err(CublasBf16Error::NullPointer("C"));
        }
        let ss = (self.set_stream)(self.handle, stream);
        if ss != CUBLAS_STATUS_SUCCESS {
            return Err(CublasBf16Error::CublasStatus {
                op: "cublasSetStream_v2",
                code: ss,
            });
        }
        let status = (self.gemm_batched)(
            self.handle,
            transa,
            transb,
            m32,
            n32,
            k32,
            &alpha as *const f32 as *const c_void,
            a as *const c_void,
            CUDA_R_16BF,
            lda32,
            stride_a,
            b as *const c_void,
            CUDA_R_16BF,
            ldb32,
            stride_b,
            &beta as *const f32 as *const c_void,
            c as *mut c_void,
            CUDA_R_32F,
            ldc32,
            stride_c,
            batch32,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT,
        );
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(CublasBf16Error::CublasStatus {
                op: "cublasGemmStridedBatchedEx",
                code: status,
            });
        }
        Ok(())
    }

    /// Row-major BF16 GEMM: `C[M, N] = A[M, K] (bf16) @ W[N, K]^T (bf16)` (FP32 누산).
    ///
    /// Column-major 동치 `C^T[N, M] = W^T[K, N]^T @ A^T[K, M]`로 `cublasGemmEx`를 실행한다.
    /// `out_f32`가 true면 C는 FP32, 아니면 BF16으로 쓴다. 비전 ViT/프로젝터용.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_row_nt(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a_bf16: *const u8,
        w_bf16: *const u8,
        c: *mut u8,
        out_f32: bool,
        stream: *mut c_void,
    ) -> Result<(), CublasBf16Error> {
        if m == 0 || n == 0 || k == 0 {
            return Err(CublasBf16Error::InvalidArgument("bf16 gemm 차원"));
        }
        let m32 = i32::try_from(n).map_err(|_| CublasBf16Error::InvalidArgument("n"))?;
        let n32 = i32::try_from(m).map_err(|_| CublasBf16Error::InvalidArgument("m"))?;
        let k32 = i32::try_from(k).map_err(|_| CublasBf16Error::InvalidArgument("k"))?;
        if a_bf16.is_null() {
            return Err(CublasBf16Error::NullPointer("A"));
        }
        if w_bf16.is_null() {
            return Err(CublasBf16Error::NullPointer("W"));
        }
        if c.is_null() {
            return Err(CublasBf16Error::NullPointer("C"));
        }
        let ss = (self.set_stream)(self.handle, stream);
        if ss != CUBLAS_STATUS_SUCCESS {
            return Err(CublasBf16Error::CublasStatus {
                op: "cublasSetStream_v2",
                code: ss,
            });
        }
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let status = (self.gemm_ex)(
            self.handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            m32,
            n32,
            k32,
            &alpha as *const f32 as *const c_void,
            w_bf16 as *const c_void,
            CUDA_R_16BF,
            k32,
            a_bf16 as *const c_void,
            CUDA_R_16BF,
            k32,
            &beta as *const f32 as *const c_void,
            c as *mut c_void,
            if out_f32 { CUDA_R_32F } else { CUDA_R_16BF },
            m32,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT,
        );
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(CublasBf16Error::CublasStatus {
                op: "cublasGemmEx(bf16)",
                code: status,
            });
        }
        Ok(())
    }

    /// Row-major INT8 GEMM: `C[M, N] (i32) = A[M, K] (i8) @ W[N, K]^T (i8)`.
    ///
    /// Column-major 동치 `C^T[N, M] = W^T[K, N]^T @ A^T[K, M]`로 `cublasGemmEx`
    /// INT8 Tensor Core IMMA(`CUBLAS_COMPUTE_32I`)를 실행한다.
    /// `m_pad`, `n`, `k`는 4의 배수여야 한다.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_i8_row_nt_i32(
        &self,
        m_pad: usize,
        n: usize,
        k: usize,
        a_i8: *const i8,
        w_i8: *const i8,
        c_i32: *mut i32,
        stream: *mut c_void,
    ) -> Result<(), CublasBf16Error> {
        self.gemm_i8_row_nt_i32_ldc(m_pad, n, k, n, a_i8, w_i8, c_i32, stream)
    }

    /// [`Self::gemm_i8_row_nt_i32`]와 같으나 출력 행 간격 `ldc`(>= n)를 지정한다.
    /// N-분할 GEMM이 전체 `[M, N_total]` 출력의 열 구간(`c_i32 + n0`)만 채울 때 쓴다.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_i8_row_nt_i32_ldc(
        &self,
        m_pad: usize,
        n: usize,
        k: usize,
        ldc: usize,
        a_i8: *const i8,
        w_i8: *const i8,
        c_i32: *mut i32,
        stream: *mut c_void,
    ) -> Result<(), CublasBf16Error> {
        if ldc < n {
            return Err(CublasBf16Error::InvalidArgument("i8 gemm ldc < n"));
        }
        let ldc32 = i32::try_from(ldc).map_err(|_| CublasBf16Error::InvalidArgument("ldc"))?;
        if m_pad == 0 || n == 0 || k == 0 || (m_pad & 3) != 0 || (n & 3) != 0 || (k & 3) != 0 {
            return Err(CublasBf16Error::InvalidArgument("i8 gemm 차원(4배수 필수)"));
        }
        let m32 = i32::try_from(n).map_err(|_| CublasBf16Error::InvalidArgument("n"))?;
        let n32 = i32::try_from(m_pad).map_err(|_| CublasBf16Error::InvalidArgument("m_pad"))?;
        let k32 = i32::try_from(k).map_err(|_| CublasBf16Error::InvalidArgument("k"))?;
        if a_i8.is_null() {
            return Err(CublasBf16Error::NullPointer("A"));
        }
        if w_i8.is_null() {
            return Err(CublasBf16Error::NullPointer("W"));
        }
        if c_i32.is_null() {
            return Err(CublasBf16Error::NullPointer("C"));
        }
        let ss = (self.set_stream)(self.handle, stream);
        if ss != CUBLAS_STATUS_SUCCESS {
            return Err(CublasBf16Error::CublasStatus {
                op: "cublasSetStream_v2",
                code: ss,
            });
        }
        let alpha: i32 = 1;
        let beta: i32 = 0;
        let status = (self.gemm_ex)(
            self.handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            m32,
            n32,
            k32,
            &alpha as *const i32 as *const c_void,
            w_i8 as *const c_void,
            CUDA_R_8I,
            k32,
            a_i8 as *const c_void,
            CUDA_R_8I,
            k32,
            &beta as *const i32 as *const c_void,
            c_i32 as *mut c_void,
            CUDA_R_32I,
            ldc32,
            CUBLAS_COMPUTE_32I,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        );
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(CublasBf16Error::CublasStatus {
                op: "cublasGemmEx(i8)",
                code: status,
            });
        }
        Ok(())
    }
}

impl Drop for CublasBf16 {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.destroy)(self.handle);
        }
    }
}

// SAFETY: 핸들은 단일 소유이며 MuseGpuSession 스레드에서만 호출된다.
unsafe impl Send for CublasBf16 {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_bf16_library_returns_safe_error() {
        match CublasBf16::load_from("__ds_sm86_missing_cublas_bf16__.so") {
            Err(CublasBf16Error::LibraryUnavailable(_)) => {}
            Err(other) => panic!("예상치 못한 에러: {other:?}"),
            Ok(_) => panic!("존재하지 않는 라이브러리가 로드되었습니다"),
        }
    }
}
