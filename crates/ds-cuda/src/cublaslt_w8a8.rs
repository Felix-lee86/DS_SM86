//! `libcublasLt.so.12` 동적 로딩 기반 W8A8 INT8 GEMM 래퍼.
//!
//! 핵심 목표는 GPU/드라이버가 없는 호스트(빌드 서버, CI)에서도 컴파일과
//! 단위 테스트가 안전하게 통과하는 것이다. cuBLASLt 라이브러리는 런타임에
//! [`libloading`]으로 지연 로드하며, 부재 시 [`CublasLtError::LibraryUnavailable`]을
//! 반환한다.
//!
//! 지원 연산은 TN 레이아웃의 W8A8 GEMM이다(열 우선 column-major 기준):
//! `C[M,N] = alpha * op(A)[M,K] * op(B)[K,N] + beta * C[M,N]`,
//! 여기서 `A`는 `K x M` (`transa = T`), `B`는 `K x N` (`transb = N`),
//! 입력/출력 `CUDA_R_8I × CUDA_R_8I → CUDA_R_32I`,compute type
//! `CUBLAS_COMPUTE_32I`이다. 안전한 커널 실행을 위해 `M`, `N`, `K`가 모두
//! 16의 배수(16바이트 정렬)인지 검증한다.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::ptr;

/// Linux에서 동적 로드할 cuBLASLt 라이브러리 파일명.
pub const CUBLASLT_LIB_LINUX: &str = "libcublasLt.so.12";
/// Windows에서 동적 로드할 cuBLASLt 라이브러리 파일명.
pub const CUBLASLT_LIB_WINDOWS: &str = "cublasLt64_12.dll";

/// TN 레이아웃 W8A8 GEMM 차원의 16바이트 정렬 단위.
pub const W8A8_ALIGN: usize = 16;

// cuBLASLt / CUDA 상수 (cublasLt.h, cuda_runtime_api.h 기준).
const CUDA_R_8I: i32 = 3;
const CUDA_R_32I: i32 = 10;
const CUBLAS_COMPUTE_32I: i32 = 70;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const CUBLASLT_MATMUL_DESC_TRANSA: i32 = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: i32 = 4;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 0;
const CUBLAS_STATUS_SUCCESS: i32 = 0;

type CublasLtHandle = *mut c_void;
type CublasLtMatmulDesc = *mut c_void;
type CublasLtMatrixLayout = *mut c_void;
type CublasLtMatmulPreference = *mut c_void;

type CublasLtCreateFn = unsafe extern "C" fn(*mut CublasLtHandle) -> i32;
type CublasLtDestroyFn = unsafe extern "C" fn(CublasLtHandle) -> i32;
type CublasLtMatmulDescCreateFn =
    unsafe extern "C" fn(*mut CublasLtMatmulDesc, i32, i32) -> i32;
type CublasLtMatmulDescDestroyFn = unsafe extern "C" fn(CublasLtMatmulDesc) -> i32;
type CublasLtMatmulDescSetAttributeFn =
    unsafe extern "C" fn(CublasLtMatmulDesc, i32, *const c_void, usize) -> i32;
type CublasLtMatrixLayoutCreateFn =
    unsafe extern "C" fn(*mut CublasLtMatrixLayout, i32, u64, u64, i64) -> i32;
type CublasLtMatrixLayoutDestroyFn = unsafe extern "C" fn(CublasLtMatrixLayout) -> i32;
type CublasLtMatmulPreferenceCreateFn =
    unsafe extern "C" fn(*mut CublasLtMatmulPreference) -> i32;
type CublasLtMatmulPreferenceDestroyFn = unsafe extern "C" fn(CublasLtMatmulPreference) -> i32;
type CublasLtMatmulPreferenceSetAttributeFn =
    unsafe extern "C" fn(CublasLtMatmulPreference, i32, *const c_void, usize) -> i32;
type CublasLtMatmulAlgoGetHeuristicFn = unsafe extern "C" fn(
    CublasLtHandle,
    CublasLtMatmulDesc,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatmulPreference,
    *mut c_void,
    i32,
    *mut i32,
) -> i32;
type CublasLtMatmulFn = unsafe extern "C" fn(
    CublasLtHandle,
    CublasLtMatmulDesc,
    *const c_void,
    *const c_void,
    CublasLtMatrixLayout,
    *const c_void,
    CublasLtMatrixLayout,
    *const c_void,
    *const c_void,
    CublasLtMatrixLayout,
    *mut c_void,
    CublasLtMatrixLayout,
    *const c_void,
    *mut c_void,
    usize,
    *mut c_void,
) -> i32;

/// cuBLASLt W8A8 래퍼 에러.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CublasLtError {
    /// cuBLASLt 동적 라이브러리를 찾거나 열 수 없음.
    LibraryUnavailable(String),
    /// 라이브러리는 열렸으나 필요한 심볼이 없음.
    SymbolLoadFailed(String),
    /// cuBLASLt API 호출이 실패 상태를 반환함.
    CublasStatus { op: &'static str, code: i32 },
    /// 차원이 0이거나 TN 레이아웃 제약을 위반함.
    InvalidDimension { name: &'static str, value: usize },
    /// M/N/K 또는 선행 차원(ld)이 16바이트 정렬이 아님.
    Alignment { name: &'static str, value: usize },
    /// 호스트 버퍼가 선언된 레이아웃보다 작음.
    BufferTooSmall {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// 필수 포인터 인자가 null임.
    NullPointer(&'static str),
    /// `cublasLtMatmulAlgoGetHeuristic`이 사용 가능한 알고리즘을 찾지 못함.
    HeuristicUnavailable,
}

impl fmt::Display for CublasLtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryUnavailable(name) => {
                write!(f, "cuBLASLt 라이브러리를 사용할 수 없습니다: {name}")
            }
            Self::SymbolLoadFailed(sym) => {
                write!(f, "cuBLASLt 심볼 로드 실패: {sym}")
            }
            Self::CublasStatus { op, code } => {
                write!(f, "{op} 실패 (CUBLAS_STATUS={code})")
            }
            Self::InvalidDimension { name, value } => {
                write!(f, "유효하지 않은 GEMM 차원 {name}={value}")
            }
            Self::Alignment { name, value } => {
                write!(
                    f,
                    "{name}={value}은(는) {W8A8_ALIGN}의 배수여야 합니다(16바이트 정렬)"
                )
            }
            Self::BufferTooSmall {
                name,
                expected,
                actual,
            } => write!(
                f,
                "{name} 버퍼 크기가 부족합니다: 최소 {expected}, 실제 {actual}"
            ),
            Self::NullPointer(name) => write!(f, "필수 포인터 {name}이(가) null입니다"),
            Self::HeuristicUnavailable => {
                write!(f, "cuBLASLt W8A8 Matmul 알고리즘을 찾을 수 없습니다")
            }
        }
    }
}

impl std::error::Error for CublasLtError {}

/// 동적으로 로드한 cuBLASLt 함수 포인터 묶음.
struct CublasLtApi {
    _library: libloading::Library,
    create: CublasLtCreateFn,
    destroy: CublasLtDestroyFn,
    matmul_desc_create: CublasLtMatmulDescCreateFn,
    matmul_desc_destroy: CublasLtMatmulDescDestroyFn,
    matmul_desc_set_attr: CublasLtMatmulDescSetAttributeFn,
    layout_create: CublasLtMatrixLayoutCreateFn,
    layout_destroy: CublasLtMatrixLayoutDestroyFn,
    pref_create: CublasLtMatmulPreferenceCreateFn,
    pref_destroy: CublasLtMatmulPreferenceDestroyFn,
    pref_set_attr: CublasLtMatmulPreferenceSetAttributeFn,
    algo_get_heuristic: CublasLtMatmulAlgoGetHeuristicFn,
    matmul: CublasLtMatmulFn,
}

impl CublasLtApi {
    unsafe fn load(library_name: &str) -> Result<Self, CublasLtError> {
        let library = libloading::Library::new(library_name).map_err(|e| {
            CublasLtError::LibraryUnavailable(format!("{library_name}: {e}"))
        })?;

        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let sym: libloading::Symbol<'_, $ty> = library
                    .get(concat!($name, "\0").as_bytes())
                    .map_err(|e| {
                        CublasLtError::SymbolLoadFailed(format!("{}: {e}", $name))
                    })?;
                *sym
            }};
        }

        let api = Self {
            create: load_sym!("cublasLtCreate", CublasLtCreateFn),
            destroy: load_sym!("cublasLtDestroy", CublasLtDestroyFn),
            matmul_desc_create: load_sym!(
                "cublasLtMatmulDescCreate",
                CublasLtMatmulDescCreateFn
            ),
            matmul_desc_destroy: load_sym!(
                "cublasLtMatmulDescDestroy",
                CublasLtMatmulDescDestroyFn
            ),
            matmul_desc_set_attr: load_sym!(
                "cublasLtMatmulDescSetAttribute",
                CublasLtMatmulDescSetAttributeFn
            ),
            layout_create: load_sym!(
                "cublasLtMatrixLayoutCreate",
                CublasLtMatrixLayoutCreateFn
            ),
            layout_destroy: load_sym!(
                "cublasLtMatrixLayoutDestroy",
                CublasLtMatrixLayoutDestroyFn
            ),
            pref_create: load_sym!(
                "cublasLtMatmulPreferenceCreate",
                CublasLtMatmulPreferenceCreateFn
            ),
            pref_destroy: load_sym!(
                "cublasLtMatmulPreferenceDestroy",
                CublasLtMatmulPreferenceDestroyFn
            ),
            pref_set_attr: load_sym!(
                "cublasLtMatmulPreferenceSetAttribute",
                CublasLtMatmulPreferenceSetAttributeFn
            ),
            algo_get_heuristic: load_sym!(
                "cublasLtMatmulAlgoGetHeuristic",
                CublasLtMatmulAlgoGetHeuristicFn
            ),
            matmul: load_sym!("cublasLtMatmul", CublasLtMatmulFn),
            _library: library,
        };
        Ok(api)
    }
}

fn check_status(op: &'static str, code: i32) -> Result<(), CublasLtError> {
    if code == CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(CublasLtError::CublasStatus { op, code })
    }
}

struct MatmulDescGuard<'a> {
    api: &'a CublasLtApi,
    desc: CublasLtMatmulDesc,
}

impl Drop for MatmulDescGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.matmul_desc_destroy)(self.desc);
        }
    }
}

struct LayoutGuard<'a> {
    api: &'a CublasLtApi,
    layout: CublasLtMatrixLayout,
}

impl Drop for LayoutGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.layout_destroy)(self.layout);
        }
    }
}

struct PrefGuard<'a> {
    api: &'a CublasLtApi,
    pref: CublasLtMatmulPreference,
}

impl Drop for PrefGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.pref_destroy)(self.pref);
        }
    }
}

/// cuBLASLt 라이브러리의 opaque `cublasLtMatmulHeuristicResult_t` 저장 공간.
/// ABI 크기 변화에 대비해 충분한 크기와 정렬을 확보한다.
#[repr(C, align(64))]
struct HeuristicResultBuffer([u8; 256]);

/// 캐시된 cuBLASLt GEMM 디스크립터/알고리즘 계획.
struct CachedPlan {
    desc: CublasLtMatmulDesc,
    a_layout: CublasLtMatrixLayout,
    b_layout: CublasLtMatrixLayout,
    c_layout: CublasLtMatrixLayout,
    d_layout: CublasLtMatrixLayout,
    heuristic: HeuristicResultBuffer,
}

type PlanKey = (usize, usize, usize, usize, usize, usize, usize);

/// 동적 로딩된 cuBLASLt W8A8 INT8 GEMM 래퍼.
pub struct CublasLtW8A8 {
    api: CublasLtApi,
    handle: CublasLtHandle,
    plans: RefCell<HashMap<PlanKey, CachedPlan>>,
}

impl CublasLtW8A8 {
    /// 현재 OS에 맞는 라이브러리 파일명.
    pub const fn default_library_name() -> &'static str {
        if cfg!(target_os = "windows") {
            CUBLASLT_LIB_WINDOWS
        } else {
            CUBLASLT_LIB_LINUX
        }
    }

    /// 플랫폼 기본 라이브러리를 지연 로드하고 핸들을 생성한다.
    pub fn load() -> Result<Self, CublasLtError> {
        Self::load_from(Self::default_library_name())
    }

    /// 지정한 파일명/경로로 라이브러리를 로드하고 핸들을 생성한다.
    pub fn load_from(library_name: &str) -> Result<Self, CublasLtError> {
        let api = unsafe { CublasLtApi::load(library_name)? };
        let mut handle: CublasLtHandle = ptr::null_mut();
        check_status("cublasLtCreate", unsafe { (api.create)(&mut handle) })?;
        if handle.is_null() {
            return Err(CublasLtError::NullPointer("cublasLtHandle"));
        }
        Ok(Self {
            api,
            handle,
            plans: RefCell::new(HashMap::new()),
        })
    }

    /// 라이브러리가 로드 가능한지(핸들 생성 가능 여부)만 확인한다.
    pub fn probe() -> bool {
        Self::load().is_ok()
    }

    /// W8A8 TN GEMM에 필요한 차원/정렬을 사전 검증한다.
    pub fn validate_tn_dims(m: usize, n: usize, k: usize) -> Result<(), CublasLtError> {
        for (name, value) in [("M", m), ("N", n), ("K", k)] {
            if value == 0 {
                return Err(CublasLtError::InvalidDimension { name, value });
            }
            if value % W8A8_ALIGN != 0 {
                return Err(CublasLtError::Alignment { name, value });
            }
        }
        Ok(())
    }

    /// cuBLASLt W8A8 TN GEMM 실행(디바이스 포인터 + 스트림).
    ///
    /// - `A`: `K x M` column-major (`transa = T`, `CUDA_R_8I`), `lda >= K`
    /// - `B`: `K x N` column-major (`transb = N`, `CUDA_R_8I`), `ldb >= K`
    /// - `C`/`D`: `M x N` column-major (`CUDA_R_32I`), `ldc >= M`
    /// - `alpha`, `beta`: 호스트 `i32` 스칼라
    ///
    /// # Safety
    /// 포인터들은 유효한 디바이스 메모리/스트림을 가리켜야 하며, `workspace`가
    /// null이 아니면 `workspace_bytes`만큼 유효해야 한다.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_tn_i8(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: i32,
        a: *const i8,
        lda: usize,
        b: *const i8,
        ldb: usize,
        beta: i32,
        c_in: *const i32,
        d_out: *mut i32,
        ldc: usize,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), CublasLtError> {
        Self::validate_tn_dims(m, n, k)?;
        if a.is_null() {
            return Err(CublasLtError::NullPointer("A"));
        }
        if b.is_null() {
            return Err(CublasLtError::NullPointer("B"));
        }
        if c_in.is_null() {
            return Err(CublasLtError::NullPointer("C"));
        }
        if d_out.is_null() {
            return Err(CublasLtError::NullPointer("D"));
        }
        if lda < k {
            return Err(CublasLtError::InvalidDimension { name: "lda", value: lda });
        }
        if ldb < k {
            return Err(CublasLtError::InvalidDimension { name: "ldb", value: ldb });
        }
        if ldc < m {
            return Err(CublasLtError::InvalidDimension { name: "ldc", value: ldc });
        }
        if !workspace.is_null() && workspace_bytes == 0 {
            return Err(CublasLtError::InvalidDimension {
                name: "workspace_bytes",
                value: workspace_bytes,
            });
        }

        let key: PlanKey = (
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            workspace_bytes,
        );
        let mut plans = self.plans.borrow_mut();
        if !plans.contains_key(&key) {
            let plan = unsafe { self.build_plan(m, n, k, lda, ldb, ldc, workspace_bytes) }?;
            plans.insert(key, plan);
        }
        let plan = plans
            .get(&key)
            .ok_or(CublasLtError::HeuristicUnavailable)?;

        check_status(
            "cublasLtMatmul",
            (self.api.matmul)(
                self.handle,
                plan.desc,
                &alpha as *const i32 as *const c_void,
                a as *const c_void,
                plan.a_layout,
                b as *const c_void,
                plan.b_layout,
                &beta as *const i32 as *const c_void,
                c_in as *const c_void,
                plan.c_layout,
                d_out as *mut c_void,
                plan.d_layout,
                plan.heuristic.0.as_ptr() as *const c_void,
                workspace,
                workspace_bytes,
                stream,
            ),
        )?;
        Ok(())
    }

    unsafe fn build_plan(
        &self,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        workspace_bytes: usize,
    ) -> Result<CachedPlan, CublasLtError> {
        let m64 = m as u64;
        let n64 = n as u64;
        let k64 = k as u64;

        let mut desc: CublasLtMatmulDesc = ptr::null_mut();
        check_status(
            "cublasLtMatmulDescCreate",
            (self.api.matmul_desc_create)(&mut desc, CUBLAS_COMPUTE_32I, CUDA_R_32I),
        )?;
        if desc.is_null() {
            return Err(CublasLtError::NullPointer("cublasLtMatmulDesc"));
        }
        let desc_guard = MatmulDescGuard {
            api: &self.api,
            desc,
        };

        let transa = CUBLAS_OP_T;
        let transb = CUBLAS_OP_N;
        check_status(
            "cublasLtMatmulDescSetAttribute(TRANSA)",
            (self.api.matmul_desc_set_attr)(
                desc_guard.desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                &transa as *const i32 as *const c_void,
                std::mem::size_of::<i32>(),
            ),
        )?;
        check_status(
            "cublasLtMatmulDescSetAttribute(TRANSB)",
            (self.api.matmul_desc_set_attr)(
                desc_guard.desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                &transb as *const i32 as *const c_void,
                std::mem::size_of::<i32>(),
            ),
        )?;

        let mut a_layout: CublasLtMatrixLayout = ptr::null_mut();
        check_status(
            "cublasLtMatrixLayoutCreate(A)",
            (self.api.layout_create)(&mut a_layout, CUDA_R_8I, k64, m64, lda as i64),
        )?;
        if a_layout.is_null() {
            return Err(CublasLtError::NullPointer("cublasLtMatrixLayout(A)"));
        }
        let a_guard = LayoutGuard {
            api: &self.api,
            layout: a_layout,
        };

        let mut b_layout: CublasLtMatrixLayout = ptr::null_mut();
        check_status(
            "cublasLtMatrixLayoutCreate(B)",
            (self.api.layout_create)(&mut b_layout, CUDA_R_8I, k64, n64, ldb as i64),
        )?;
        if b_layout.is_null() {
            return Err(CublasLtError::NullPointer("cublasLtMatrixLayout(B)"));
        }
        let b_guard = LayoutGuard {
            api: &self.api,
            layout: b_layout,
        };

        let mut c_layout: CublasLtMatrixLayout = ptr::null_mut();
        check_status(
            "cublasLtMatrixLayoutCreate(C)",
            (self.api.layout_create)(&mut c_layout, CUDA_R_32I, m64, n64, ldc as i64),
        )?;
        if c_layout.is_null() {
            return Err(CublasLtError::NullPointer("cublasLtMatrixLayout(C)"));
        }
        let c_guard = LayoutGuard {
            api: &self.api,
            layout: c_layout,
        };

        let mut d_layout: CublasLtMatrixLayout = ptr::null_mut();
        check_status(
            "cublasLtMatrixLayoutCreate(D)",
            (self.api.layout_create)(&mut d_layout, CUDA_R_32I, m64, n64, ldc as i64),
        )?;
        if d_layout.is_null() {
            return Err(CublasLtError::NullPointer("cublasLtMatrixLayout(D)"));
        }
        let d_guard = LayoutGuard {
            api: &self.api,
            layout: d_layout,
        };

        let mut pref: CublasLtMatmulPreference = ptr::null_mut();
        check_status(
            "cublasLtMatmulPreferenceCreate",
            (self.api.pref_create)(&mut pref),
        )?;
        if pref.is_null() {
            return Err(CublasLtError::NullPointer("cublasLtMatmulPreference"));
        }
        let pref_guard = PrefGuard {
            api: &self.api,
            pref,
        };
        let max_ws: u64 = workspace_bytes as u64;
        check_status(
            "cublasLtMatmulPreferenceSetAttribute(MAX_WORKSPACE_BYTES)",
            (self.api.pref_set_attr)(
                pref_guard.pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &max_ws as *const u64 as *const c_void,
                std::mem::size_of::<u64>(),
            ),
        )?;

        let mut heuristic = HeuristicResultBuffer([0u8; 256]);
        let mut returned: i32 = 0;
        check_status(
            "cublasLtMatmulAlgoGetHeuristic",
            (self.api.algo_get_heuristic)(
                self.handle,
                desc_guard.desc,
                a_guard.layout,
                b_guard.layout,
                c_guard.layout,
                d_guard.layout,
                pref_guard.pref,
                heuristic.0.as_mut_ptr() as *mut c_void,
                1,
                &mut returned,
            ),
        )?;
        if returned <= 0 {
            return Err(CublasLtError::HeuristicUnavailable);
        }

        let desc_raw = desc_guard.desc;
        let a_raw = a_guard.layout;
        let b_raw = b_guard.layout;
        let c_raw = c_guard.layout;
        let d_raw = d_guard.layout;
        std::mem::forget(desc_guard);
        std::mem::forget(a_guard);
        std::mem::forget(b_guard);
        std::mem::forget(c_guard);
        std::mem::forget(d_guard);
        Ok(CachedPlan {
            desc: desc_raw,
            a_layout: a_raw,
            b_layout: b_raw,
            c_layout: c_raw,
            d_layout: d_raw,
            heuristic,
        })
    }
}

impl Drop for CublasLtW8A8 {
    fn drop(&mut self) {
        let plans: Vec<CachedPlan> = self.plans.borrow_mut().drain().map(|(_, p)| p).collect();
        for plan in plans {
            unsafe {
                let _ = (self.api.matmul_desc_destroy)(plan.desc);
                let _ = (self.api.layout_destroy)(plan.a_layout);
                let _ = (self.api.layout_destroy)(plan.b_layout);
                let _ = (self.api.layout_destroy)(plan.c_layout);
                let _ = (self.api.layout_destroy)(plan.d_layout);
            }
        }
        unsafe {
            let _ = (self.api.destroy)(self.handle);
        }
    }
}

/// CPU 참조 W8A8 TN GEMM (호스트 검증 전용).
///
/// `gemm_tn_i8`와 동일한 column-major TN 레이아웃 규약을 사용한다:
/// A는 `K x M`, B는 `K x N`, 출력 C는 `M x N`.
pub fn gemm_tn_i8_ref(
    m: usize,
    n: usize,
    k: usize,
    alpha: i32,
    a: &[i8],
    lda: usize,
    b: &[i8],
    ldb: usize,
    beta: i32,
    c_in: &[i32],
    ldc: usize,
) -> Result<Vec<i32>, CublasLtError> {
    CublasLtW8A8::validate_tn_dims(m, n, k)?;
    if lda < k {
        return Err(CublasLtError::InvalidDimension { name: "lda", value: lda });
    }
    if ldb < k {
        return Err(CublasLtError::InvalidDimension { name: "ldb", value: ldb });
    }
    if ldc < m {
        return Err(CublasLtError::InvalidDimension { name: "ldc", value: ldc });
    }
    let a_expected = lda * m;
    if a.len() < a_expected {
        return Err(CublasLtError::BufferTooSmall {
            name: "A",
            expected: a_expected,
            actual: a.len(),
        });
    }
    let b_expected = ldb * n;
    if b.len() < b_expected {
        return Err(CublasLtError::BufferTooSmall {
            name: "B",
            expected: b_expected,
            actual: b.len(),
        });
    }
    let c_expected = ldc * n;
    if c_in.len() < c_expected {
        return Err(CublasLtError::BufferTooSmall {
            name: "C",
            expected: c_expected,
            actual: c_in.len(),
        });
    }

    let mut out = vec![0i32; c_expected];
    for col in 0..n {
        for row in 0..m {
            let mut acc: i32 = 0;
            for p in 0..k {
                let av = a[p + row * lda] as i32;
                let bv = b[p + col * ldb] as i32;
                acc += av * bv;
            }
            let prev = c_in[row + col * ldc];
            out[row + col * ldc] = alpha * acc + beta * prev;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_ref_tn_i8_matches_naive() {
        // M=16, N=16, K=16, lda=ldb=16, ldc=16.
        let m = 16;
        let n = 16;
        let k = 16;
        let mut a = vec![0i8; k * m];
        let mut b = vec![0i8; k * n];
        let mut c = vec![0i32; m * n];
        for i in 0..a.len() {
            a[i] = ((i * 7 + 3) % 23) as i8 - 11;
        }
        for i in 0..b.len() {
            b[i] = ((i * 5 + 1) % 19) as i8 - 9;
        }
        for i in 0..c.len() {
            c[i] = (i as i32 % 5) - 2;
        }

        let out = gemm_tn_i8_ref(m, n, k, 1, &a, k, &b, k, 1, &c, m).unwrap();
        // 수동 naive 계산과 비교.
        for col in 0..n {
            for row in 0..m {
                let mut acc = 0i32;
                for p in 0..k {
                    acc += a[p + row * k] as i32 * b[p + col * k] as i32;
                }
                assert_eq!(out[row + col * m], acc + c[row + col * m]);
            }
        }
    }

    #[test]
    fn cpu_ref_rejects_unaligned_dims() {
        let err = gemm_tn_i8_ref(15, 16, 16, 1, &[], 16, &[], 16, 0, &[], 16)
            .unwrap_err();
        assert_eq!(
            err,
            CublasLtError::Alignment { name: "M", value: 15 }
        );
        let err = gemm_tn_i8_ref(16, 16, 8, 1, &[], 16, &[], 16, 0, &[], 16)
            .unwrap_err();
        assert_eq!(
            err,
            CublasLtError::Alignment { name: "K", value: 8 }
        );
    }

    #[test]
    fn cpu_ref_rejects_small_buffers() {
        let err = gemm_tn_i8_ref(16, 16, 16, 1, &[0i8; 10], 16, &[0i8; 256], 16, 0, &[0i32; 256], 16)
            .unwrap_err();
        assert_eq!(
            err,
            CublasLtError::BufferTooSmall {
                name: "A",
                expected: 256,
                actual: 10,
            }
        );
    }

    #[test]
    fn missing_library_returns_safe_error() {
        match CublasLtW8A8::load_from("__ds_sm86_missing_cublaslt__.so") {
            Err(CublasLtError::LibraryUnavailable(_)) => {}
            Err(other) => panic!("예상치 못한 에러: {other:?}"),
            Ok(_) => panic!("존재하지 않는 라이브러리가 로드되었습니다"),
        }
    }

    #[test]
    fn validate_tn_dims_handles_zero_and_alignment() {
        assert_eq!(
            CublasLtW8A8::validate_tn_dims(0, 16, 16).unwrap_err(),
            CublasLtError::InvalidDimension { name: "M", value: 0 }
        );
        assert_eq!(
            CublasLtW8A8::validate_tn_dims(32, 16, 16),
            Ok(())
        );
        assert!(CublasLtW8A8::validate_tn_dims(16, 17, 16).is_err());
    }
}
