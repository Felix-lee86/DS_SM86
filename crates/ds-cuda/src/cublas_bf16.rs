//! `libcublas.so.12` 동적 로딩 기반 BF16 Strided-Batched GEMM 래퍼.
//!
//! 프리필 어텐션의 QKᵀ / PV 행렬곱을 cuBLAS Tensor Core로 실행하기 위한
//! 최소 래퍼다. 라이브러리 미가용 시 안전하게 오류를 반환하고 호출자는
//! 기존 SIMT 어텐션 경로로 폴백한다.

use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;

pub const CUBLAS_BF16_LIB_LINUX: &str = "libcublas.so.12";
pub const CUBLAS_BF16_LIB_WINDOWS: &str = "cublas64_12.dll";

/// 실제로 로드에 성공한 라이브러리 경로(미로드 시 `None`).
static LOADED_PATH: OnceLock<String> = OnceLock::new();
/// 전체 후보 실패 경고를 프로세스당 1회만 출력한다.
static FAILURE_WARNED: OnceLock<()> = OnceLock::new();

/// Linux 표준 CUDA 경로(`.so.12` 우선, CUDA 13 환경은 `.so.13`/무버전 폴백).
/// `DS_CUBLAS_PATH` 지정 시 최우선, `CUDA_HOME`/`CUDA_PATH` 기반 경로도 탐색한다.
pub fn cublas_library_candidates() -> Vec<String> {
    let ds_path = std::env::var("DS_CUBLAS_PATH").ok();
    let cuda_home = std::env::var("CUDA_HOME").ok();
    let cuda_path = std::env::var("CUDA_PATH").ok();
    cublas_library_candidates_from(ds_path.as_deref(), cuda_home.as_deref(), cuda_path.as_deref())
}

/// 환경변수 값을 명시적으로 받는 후보 목록 생성기(단위 테스트용).
pub fn cublas_library_candidates_from(
    ds_cublas_path: Option<&str>,
    cuda_home: Option<&str>,
    cuda_path: Option<&str>,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    fn push(out: &mut Vec<String>, path: String) {
        if !path.is_empty() && !out.iter().any(|p| p == &path) {
            out.push(path);
        }
    }
    if let Some(path) = ds_cublas_path.map(str::trim).filter(|p| !p.is_empty()) {
        push(&mut out, path.to_string());
    }
    let env_roots: Vec<&str> = [cuda_home, cuda_path]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    #[cfg(target_os = "windows")]
    {
        for root in &env_roots {
            push(&mut out, format!("{root}\\bin\\{CUBLAS_BF16_LIB_WINDOWS}"));
        }
        push(&mut out, CUBLAS_BF16_LIB_WINDOWS.to_string());
    }
    #[cfg(not(target_os = "windows"))]
    {
        for root in &env_roots {
            let root = root.trim_end_matches('/');
            for rel in [
                "lib64/libcublas.so.12",
                "targets/x86_64-linux/lib/libcublas.so.12",
                "lib64/libcublas.so.13",
                "targets/x86_64-linux/lib/libcublas.so.13",
            ] {
                push(&mut out, format!("{root}/{rel}"));
            }
        }
        for path in [
            "libcublas.so.12",
            "/usr/local/cuda/lib64/libcublas.so.12",
            "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12",
            "/usr/local/cuda-12/lib64/libcublas.so.12",
            "/usr/local/cuda-12.6/targets/x86_64-linux/lib/libcublas.so.12",
            "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcublas.so.12",
            "/usr/lib/x86_64-linux-gnu/libcublas.so.12",
        ] {
            push(&mut out, path.to_string());
        }
        // CUDA 13 컨테이너(예: strata-opt:sm86)처럼 `.so.12`가 없는 환경 대비 폴백.
        // 절대 표준 경로를 상대 SONAME보다 먼저 시도해 실제 로드 경로를 로그에 남긴다.
        for path in [
            "/usr/local/cuda/lib64/libcublas.so.13",
            "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.13",
            "libcublas.so.13",
            "/usr/local/cuda-13/lib64/libcublas.so.13",
            "/usr/local/cuda-13.0/lib64/libcublas.so.13",
            "/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcublas.so.13",
            "/usr/lib/x86_64-linux-gnu/libcublas.so.13",
            "libcublas.so",
            "/usr/local/cuda/lib64/libcublas.so",
            "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so",
            "/usr/lib/x86_64-linux-gnu/libcublas.so",
        ] {
            push(&mut out, path.to_string());
        }
    }
    out
}

/// 프로세스에서 실제로 로드된 cuBLAS 경로(로드 전/실패 시 `None`).
pub fn loaded_path() -> Option<&'static str> {
    LOADED_PATH.get().map(String::as_str)
}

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
        let candidates = cublas_library_candidates();
        let mut last_error: Option<CublasBf16Error> = None;
        for candidate in &candidates {
            match Self::load_from(candidate) {
                Ok(library) => {
                    LOADED_PATH.get_or_init(|| {
                        eprintln!("[cublas] 활성: {candidate}");
                        candidate.clone()
                    });
                    return Ok(library);
                }
                Err(err) => last_error = Some(err),
            }
        }
        let last_error = last_error.unwrap_or_else(|| {
            CublasBf16Error::LibraryUnavailable("cuBLAS 후보 경로 없음".to_string())
        });
        FAILURE_WARNED.get_or_init(|| {
            eprintln!(
                "[cublas] 경고: libcublas.so.12 로드 실패 → 프리필 저속 폴백 (마지막 오류: {last_error}). 해결: DS_CUBLAS_PATH=/실제경로/libcublas.so.12 설정 후 재기동"
            );
        });
        Err(last_error)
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

    /// 이 핸들(라이브러리)을 공유하는 추가 cuBLAS 심볼을 조회한다(Hy41 FP32 GEMV/GEMM 1핸들 공유).
    ///
    /// # Safety
    /// `T`는 `name` 심볼의 C ABI 함수 포인터 타입이어야 하며, 반환값은 `self`보다 오래 쓰면 안 된다.
    pub unsafe fn shared_symbol<T: Copy>(&self, name: &str) -> Result<T, CublasBf16Error> {
        let sym: libloading::Symbol<'_, T> = self
            ._library
            .get(format!("{name}\0").as_bytes())
            .map_err(|e| CublasBf16Error::SymbolLoadFailed(format!("{name}: {e}")))?;
        Ok(*sym)
    }

    /// 공유용 원시 핸들(파괴는 `self`의 Drop만 한다).
    pub fn raw_handle(&self) -> *mut c_void {
        self.handle
    }

    /// 핸들 스트림 지정(공유 사용자가 호출 직전에 자기 스트림으로 맞춘다).
    pub fn set_stream(&self, stream: *mut c_void) -> Result<(), CublasBf16Error> {
        // SAFETY: 살아 있는 핸들과 호출자가 보장하는 유효 스트림.
        let ss = unsafe { (self.set_stream)(self.handle, stream) };
        if ss == CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(CublasBf16Error::CublasStatus { op: "cublasSetStream_v2", code: ss })
        }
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
        self.gemm_bf16_row_nt_ldc(m, n, k, a_bf16, w_bf16, c, n, out_f32, stream)
    }

    /// [`Self::gemm_bf16_row_nt`]와 같되 C의 행 stride(`ldc >= n`, 원소 단위)를 지정한다.
    /// Muse exact BF16 LM-head(실 vocab 202,048행 → 로짓 stride 202,112)용.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_row_nt_ldc(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a_bf16: *const u8,
        w_bf16: *const u8,
        c: *mut u8,
        ldc: usize,
        out_f32: bool,
        stream: *mut c_void,
    ) -> Result<(), CublasBf16Error> {
        if m == 0 || n == 0 || k == 0 || ldc < n {
            return Err(CublasBf16Error::InvalidArgument("bf16 gemm 차원"));
        }
        let ldc32 = i32::try_from(ldc).map_err(|_| CublasBf16Error::InvalidArgument("ldc"))?;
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
            ldc32,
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

    #[test]
    fn cublas_candidates_keep_order_and_cuda_env_paths() {
        let plain = cublas_library_candidates_from(None, None, None);
        if cfg!(target_os = "windows") {
            assert_eq!(plain.first().map(String::as_str), Some(CUBLAS_BF16_LIB_WINDOWS));
        } else {
            let expected = [
                "libcublas.so.12",
                "/usr/local/cuda/lib64/libcublas.so.12",
                "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12",
                "/usr/local/cuda-12/lib64/libcublas.so.12",
                "/usr/local/cuda-12.6/targets/x86_64-linux/lib/libcublas.so.12",
                "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcublas.so.12",
                "/usr/lib/x86_64-linux-gnu/libcublas.so.12",
            ];
            assert_eq!(&plain[..expected.len()], &expected);
            assert!(plain.contains(&"/usr/local/cuda/lib64/libcublas.so.13".to_string()));
        }

        let with_home = cublas_library_candidates_from(
            Some("/opt/custom/libcublas.so.12"),
            Some("/opt/cuda-home"),
            None,
        );
        assert_eq!(with_home.first().map(String::as_str), Some("/opt/custom/libcublas.so.12"));
        let with_path = cublas_library_candidates_from(None, None, Some("/opt/cuda-path"));
        if cfg!(target_os = "windows") {
            assert!(with_home.contains(&"/opt/cuda-home\\bin\\cublas64_12.dll".to_string()));
            assert!(with_path.contains(&"/opt/cuda-path\\bin\\cublas64_12.dll".to_string()));
        } else {
            assert!(with_home.contains(&"/opt/cuda-home/lib64/libcublas.so.12".to_string()));
            assert!(with_home.contains(
                &"/opt/cuda-home/targets/x86_64-linux/lib/libcublas.so.12".to_string()
            ));
            assert!(with_path.contains(&"/opt/cuda-path/lib64/libcublas.so.12".to_string()));
            assert!(with_path.contains(
                &"/opt/cuda-path/targets/x86_64-linux/lib/libcublas.so.12".to_string()
            ));
        }
    }

    #[test]
    fn ds_cublas_path_env_has_highest_priority() {
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os("DS_CUBLAS_PATH");
        std::env::set_var("DS_CUBLAS_PATH", "/tmp/ds-custom/libcublas.so.12");
        let candidates = cublas_library_candidates();
        match prev {
            Some(value) => std::env::set_var("DS_CUBLAS_PATH", value),
            None => std::env::remove_var("DS_CUBLAS_PATH"),
        }
        assert_eq!(
            candidates.first().map(String::as_str),
            Some("/tmp/ds-custom/libcublas.so.12")
        );
    }
}
