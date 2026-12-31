//! `libloading` 기반 CUDA Driver API 동적 래퍼.
//!
//! CUDA 드라이버(`libcuda.so.1` / `nvcuda.dll`)를 실행 시점에 지연 로드하므로
//! 드라이버가 설치되지 않은 빌드·테스트 환경에서도 라이브러리 로드 자체는
//! 안전하게 [`CudaError::DriverUnavailable`]로 실패한다.
//!
//! 모든 GPU 자원은 RAII 래퍼([`DeviceBuf`], [`PinnedBuf`], [`CudaStream`],
//! [`CudaEvent`], [`CudaModule`], [`CudaFunc`], [`CudaGraph`],
//! [`CudaGraphExec`])로 감싸 드롭 시 해당 Driver API로 반납한다.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString, OsStr};
use std::fmt;
use std::marker::PhantomData;
use std::ptr;

use libloading::Library;

/// CUDA Driver API 결과 코드.
pub type CUresult = c_int;
/// CUDA 성공 결과 코드.
pub const CUDA_SUCCESS: CUresult = 0;

/// CUDA 디바이스 핸들.
pub type CUdevice = c_int;
/// CUDA 디바이스/호스트 포인터(64비트 고정).
pub type CUdeviceptr = u64;
/// CUDA 컨텍스트 핸들.
pub type CUcontext = *mut c_void;
/// CUDA 스트림 핸들.
pub type CUstream = *mut c_void;
/// CUDA 이벤트 핸들.
pub type CUevent = *mut c_void;
/// CUDA 모듈 핸들.
pub type CUmodule = *mut c_void;
/// CUDA 커널 함수 핸들.
pub type CUfunction = *mut c_void;
/// CUDA 그래프 핸들.
pub type CUgraph = *mut c_void;
/// CUDA 실행 가능 그래프 핸들.
pub type CUgraphExec = *mut c_void;

/// CUDA 디바이스 UUID(16바이트).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CuUuid {
    pub bytes: [u8; 16],
}

/// `cuMemHostAlloc` 플래그.
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 0x04;

/// `cuStreamCreate` 비동기/논블로킹 스트림 플래그.
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;

/// `cuStreamBeginCapture_v2` 캡처 모드.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum StreamCaptureMode {
    Global = 0,
    ThreadLocal = 1,
    Relaxed = 2,
}

impl Default for StreamCaptureMode {
    fn default() -> Self {
        Self::ThreadLocal
    }
}

/// 드라이버 래퍼 오류.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    /// CUDA 드라이버 라이브러리를 찾거나 열 수 없음(미설치 환경 포함).
    DriverUnavailable(String),
    /// 드라이버는 열렸으나 필요한 심볼이 없음.
    MissingSymbol(String),
    /// CUDA Driver API 호출이 실패한 결과 코드.
    Driver {
        function: &'static str,
        code: CUresult,
    },
    /// 호출 인자 검증 실패.
    InvalidArgument(String),
    /// 복사 길이가 대상 버퍼 크기를 초과함.
    BufferTooSmall { needed: usize, available: usize },
    /// 다른 드라이버 인스턴스에서 생성된 핸들을 혼용함.
    DriverMismatch(&'static str),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DriverUnavailable(msg) => write!(f, "CUDA 드라이버 사용 불가: {msg}"),
            Self::MissingSymbol(msg) => write!(f, "CUDA 드라이버 심볼 누락: {msg}"),
            Self::Driver { function, code } => {
                write!(f, "CUDA Driver API {function} 실패 (코드 {code})")
            }
            Self::InvalidArgument(msg) => write!(f, "CUDA 래퍼 인자 오류: {msg}"),
            Self::BufferTooSmall { needed, available } => write!(
                f,
                "CUDA 버퍼 크기 부족: 필요 {needed}바이트, 가용 {available}바이트"
            ),
            Self::DriverMismatch(ctx) => {
                write!(f, "서로 다른 CudaDriver 인스턴스의 핸들 혼용: {ctx}")
            }
        }
    }
}

impl std::error::Error for CudaError {}

impl CudaError {
    fn from_result(function: &'static str, code: CUresult) -> Self {
        Self::Driver { function, code }
    }
}

/// 드라이버 래퍼 결과 타입.
pub type CudaResult<T> = std::result::Result<T, CudaError>;

fn check(function: &'static str, code: CUresult) -> CudaResult<()> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::from_result(function, code))
    }
}

/// 현재 OS에서 로드할 CUDA 드라이버 라이브러리 파일명.
pub const fn driver_library_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "nvcuda.dll"
    }
    #[cfg(target_os = "linux")]
    {
        "libcuda.so.1"
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        "libcuda.so.1"
    }
}

/// 필수로 로드하는 CUDA Driver API 심볼 목록(테스트·문서용).
pub const REQUIRED_SYMBOLS: [&str; 38] = [
    "cuInit",
    "cuDeviceGetCount",
    "cuDeviceGet",
    "cuDeviceGetName",
    "cuDeviceTotalMem_v2",
    "cuDeviceGetAttribute",
    "cuDeviceGetUuid",
    "cuDevicePrimaryCtxRetain",
    "cuCtxSetCurrent",
    "cuMemAlloc_v2",
    "cuMemFree_v2",
    "cuMemGetInfo_v2",
    "cuMemHostAlloc",
    "cuMemFreeHost",
    "cuMemcpyHtoDAsync_v2",
    "cuMemcpyDtoHAsync_v2",
    "cuMemcpyDtoDAsync_v2",
    "cuStreamCreate",
    "cuStreamWaitEvent",
    "cuStreamSynchronize",
    "cuEventCreate",
    "cuEventRecord",
    "cuEventRecordWithFlags",
    "cuEventSynchronize",
    "cuEventQuery",
    "cuModuleLoadData",
    "cuModuleGetFunction",
    "cuLaunchKernel",
    "cuStreamBeginCapture_v2",
    "cuStreamEndCapture",
    "cuGraphInstantiateWithFlags",
    "cuGraphLaunch",
    "cuDevicePrimaryCtxRelease_v2",
    "cuStreamDestroy_v2",
    "cuEventDestroy_v2",
    "cuModuleUnload",
    "cuGraphDestroy",
    "cuGraphExecDestroy",
];

type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type FnCuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnCuDeviceGetUuid = unsafe extern "C" fn(*mut CuUuid, CUdevice) -> CUresult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CUdevice) -> CUresult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult;
type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CUresult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
type FnCuMemcpyDtoDAsync =
    unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult;
type FnCuStreamWaitEvent = unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuStreamDestroy = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult;
type FnCuEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> CUresult;
type FnCuEventRecordWithFlags = unsafe extern "C" fn(CUevent, CUstream, c_uint) -> CUresult;
type FnCuEventSynchronize = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventQuery = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventDestroy = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnCuFuncSetAttribute = unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnCuStreamBeginCapture =
    unsafe extern "C" fn(CUstream, StreamCaptureMode) -> CUresult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult;
type FnCuGraphLaunch = unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult;
type FnCuGraphDestroy = unsafe extern "C" fn(CUgraph) -> CUresult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CUgraphExec) -> CUresult;
type FnCuDeviceCanAccessPeer = unsafe extern "C" fn(*mut c_int, CUdevice, CUdevice) -> CUresult;
type FnCuCtxEnablePeerAccess = unsafe extern "C" fn(CUcontext, c_uint) -> CUresult;
type FnCuMemcpyPeerAsync = unsafe extern "C" fn(
    CUdeviceptr,
    CUcontext,
    CUdeviceptr,
    CUcontext,
    usize,
    CUstream,
) -> CUresult;

/// 선택 로드(멀티 GPU P2P) 심볼 목록. 하나라도 없으면 P2P 기능만 비활성(필수 아님).
pub const OPTIONAL_PEER_SYMBOLS: [&str; 3] =
    ["cuDeviceCanAccessPeer", "cuCtxEnablePeerAccess", "cuMemcpyPeerAsync"];
/// `CUDA_ERROR_PEER_ACCESS_UNSUPPORTED`(P2P 미지원 토폴로지).
pub const CUDA_ERROR_PEER_ACCESS_UNSUPPORTED: CUresult = 217;
/// `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED`(이미 활성 — 성공으로 취급).
pub const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CUresult = 704;

/// 멀티 GPU P2P 선택 심볼 묶음(3개 모두 있을 때만 `Some`).
#[derive(Clone, Copy)]
struct PeerSymbols {
    can_access: FnCuDeviceCanAccessPeer,
    enable: FnCuCtxEnablePeerAccess,
    memcpy_async: FnCuMemcpyPeerAsync,
}

impl PeerSymbols {
    fn load(library: &Library) -> Option<Self> {
        // SAFETY: 심볼 시그니처는 CUDA Driver API 공개 헤더(cuda.h)와 동일하다.
        unsafe {
            Some(Self {
                can_access: *library
                    .get::<FnCuDeviceCanAccessPeer>(b"cuDeviceCanAccessPeer")
                    .ok()?,
                enable: *library
                    .get::<FnCuCtxEnablePeerAccess>(b"cuCtxEnablePeerAccess")
                    .ok()?,
                memcpy_async: *library.get::<FnCuMemcpyPeerAsync>(b"cuMemcpyPeerAsync").ok()?,
            })
        }
    }
}

struct DriverSymbols {
    cu_init: FnCuInit,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_get_uuid: FnCuDeviceGetUuid,
    cu_device_total_mem_v2: FnCuDeviceTotalMem,
    cu_device_get_attribute: FnCuDeviceGetAttribute,
    cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_mem_alloc_v2: FnCuMemAlloc,
    cu_mem_free_v2: FnCuMemFree,
    cu_mem_get_info_v2: FnCuMemGetInfo,
    cu_mem_host_alloc: FnCuMemHostAlloc,
    cu_mem_free_host: FnCuMemFreeHost,
    cu_memcpy_htod_async_v2: FnCuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async_v2: FnCuMemcpyDtoHAsync,
    cu_memcpy_dtod_async_v2: FnCuMemcpyDtoDAsync,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_destroy_v2: FnCuStreamDestroy,
    cu_event_create: FnCuEventCreate,
    cu_event_record: FnCuEventRecord,
    cu_event_record_with_flags: FnCuEventRecordWithFlags,
    cu_event_synchronize: FnCuEventSynchronize,
    cu_event_query: FnCuEventQuery,
    cu_event_destroy_v2: FnCuEventDestroy,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_module_unload: FnCuModuleUnload,
    cu_func_set_attribute: FnCuFuncSetAttribute,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_stream_begin_capture_v2: FnCuStreamBeginCapture,
    cu_stream_end_capture: FnCuStreamEndCapture,
    cu_graph_instantiate_with_flags: FnCuGraphInstantiateWithFlags,
    cu_graph_launch: FnCuGraphLaunch,
    cu_graph_destroy: FnCuGraphDestroy,
    cu_graph_exec_destroy: FnCuGraphExecDestroy,
    /// 선택 P2P 심볼(부재 시 `None` → Pinned 경유 폴백).
    peer: Option<PeerSymbols>,
}

macro_rules! load_symbol {
    ($library:expr, $name:literal, $ty:ty) => {{
        let symbol = unsafe { $library.get::<$ty>($name.as_bytes()) }.map_err(|e| {
            CudaError::MissingSymbol(format!("{}: {e}", $name))
        })?;
        *symbol
    }};
}

impl DriverSymbols {
    fn load(library: &Library) -> CudaResult<Self> {
        Ok(Self {
            cu_init: load_symbol!(library, "cuInit", FnCuInit),
            cu_device_get_count: load_symbol!(
                library,
                "cuDeviceGetCount",
                FnCuDeviceGetCount
            ),
            cu_device_get: load_symbol!(library, "cuDeviceGet", FnCuDeviceGet),
            cu_device_total_mem_v2: load_symbol!(library, "cuDeviceTotalMem_v2", FnCuDeviceTotalMem),
            cu_device_get_attribute: load_symbol!(library, "cuDeviceGetAttribute", FnCuDeviceGetAttribute),
            cu_device_get_name: load_symbol!(library, "cuDeviceGetName", FnCuDeviceGetName),
            cu_device_get_uuid: load_symbol!(
                library,
                "cuDeviceGetUuid",
                FnCuDeviceGetUuid
            ),
            cu_device_primary_ctx_retain: load_symbol!(
                library,
                "cuDevicePrimaryCtxRetain",
                FnCuDevicePrimaryCtxRetain
            ),
            cu_device_primary_ctx_release: load_symbol!(
                library,
                "cuDevicePrimaryCtxRelease_v2",
                FnCuDevicePrimaryCtxRelease
            ),
            cu_ctx_set_current: load_symbol!(
                library,
                "cuCtxSetCurrent",
                FnCuCtxSetCurrent
            ),
            cu_mem_alloc_v2: load_symbol!(library, "cuMemAlloc_v2", FnCuMemAlloc),
            cu_mem_free_v2: load_symbol!(library, "cuMemFree_v2", FnCuMemFree),
            cu_mem_get_info_v2: load_symbol!(
                library,
                "cuMemGetInfo_v2",
                FnCuMemGetInfo
            ),
            cu_mem_host_alloc: load_symbol!(
                library,
                "cuMemHostAlloc",
                FnCuMemHostAlloc
            ),
            cu_mem_free_host: load_symbol!(
                library,
                "cuMemFreeHost",
                FnCuMemFreeHost
            ),
            cu_memcpy_htod_async_v2: load_symbol!(
                library,
                "cuMemcpyHtoDAsync_v2",
                FnCuMemcpyHtoDAsync
            ),
            cu_memcpy_dtoh_async_v2: load_symbol!(
                library,
                "cuMemcpyDtoHAsync_v2",
                FnCuMemcpyDtoHAsync
            ),
            cu_memcpy_dtod_async_v2: load_symbol!(
                library,
                "cuMemcpyDtoDAsync_v2",
                FnCuMemcpyDtoDAsync
            ),
            cu_stream_create: load_symbol!(
                library,
                "cuStreamCreate",
                FnCuStreamCreate
            ),
            cu_stream_wait_event: load_symbol!(
                library,
                "cuStreamWaitEvent",
                FnCuStreamWaitEvent
            ),
            cu_stream_synchronize: load_symbol!(
                library,
                "cuStreamSynchronize",
                FnCuStreamSynchronize
            ),
            cu_stream_destroy_v2: load_symbol!(
                library,
                "cuStreamDestroy_v2",
                FnCuStreamDestroy
            ),
            cu_event_create: load_symbol!(library, "cuEventCreate", FnCuEventCreate),
            cu_event_record: load_symbol!(library, "cuEventRecord", FnCuEventRecord),
            cu_event_record_with_flags: load_symbol!(
                library,
                "cuEventRecordWithFlags",
                FnCuEventRecordWithFlags
            ),
            cu_event_synchronize: load_symbol!(
                library,
                "cuEventSynchronize",
                FnCuEventSynchronize
            ),
            cu_event_query: load_symbol!(library, "cuEventQuery", FnCuEventQuery),
            cu_event_destroy_v2: load_symbol!(
                library,
                "cuEventDestroy_v2",
                FnCuEventDestroy
            ),
            cu_module_load_data: load_symbol!(
                library,
                "cuModuleLoadData",
                FnCuModuleLoadData
            ),
            cu_module_get_function: load_symbol!(
                library,
                "cuModuleGetFunction",
                FnCuModuleGetFunction
            ),
            cu_module_unload: load_symbol!(
                library,
                "cuModuleUnload",
                FnCuModuleUnload
            ),
            cu_func_set_attribute: load_symbol!(
                library,
                "cuFuncSetAttribute",
                FnCuFuncSetAttribute
            ),
            cu_launch_kernel: load_symbol!(
                library,
                "cuLaunchKernel",
                FnCuLaunchKernel
            ),
            cu_stream_begin_capture_v2: load_symbol!(
                library,
                "cuStreamBeginCapture_v2",
                FnCuStreamBeginCapture
            ),
            cu_stream_end_capture: load_symbol!(
                library,
                "cuStreamEndCapture",
                FnCuStreamEndCapture
            ),
            cu_graph_instantiate_with_flags: load_symbol!(
                library,
                "cuGraphInstantiateWithFlags",
                FnCuGraphInstantiateWithFlags
            ),
            cu_graph_launch: load_symbol!(library, "cuGraphLaunch", FnCuGraphLaunch),
            cu_graph_destroy: load_symbol!(
                library,
                "cuGraphDestroy",
                FnCuGraphDestroy
            ),
            cu_graph_exec_destroy: load_symbol!(
                library,
                "cuGraphExecDestroy",
                FnCuGraphExecDestroy
            ),
            peer: PeerSymbols::load(library),
        })
    }
}

/// 디바이스 0 GPU 텔레메트리(장치 전체 기준, 엔진 가중치와 무관).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuTelemetry {
    pub name: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub used_bytes: u64,
}

fn query_gpu_telemetry_uncached() -> Option<GpuTelemetry> {
    // 호출 스레드 컨텍스트 상태를 오염시키지 않도록 전용 스레드에서 조회한다.
    // Primary Context는 참조 카운트라 엔진이 쓰는 컨텍스트를 깨뜨리지 않는다.
    std::thread::spawn(|| {
        let driver = CudaDriver::load().ok()?;
        driver.init().ok()?;
        if driver.device_count().ok()? == 0 {
            return None;
        }
        let dev = driver.device(0).ok()?;
        let name = driver.device_name(dev).ok()?;
        let ctx = driver.primary_ctx_retain(dev).ok()?;
        let info = driver
            .ctx_set_current(ctx)
            .and_then(|_| driver.mem_get_info());
        let _ = driver.ctx_set_current(ptr::null_mut());
        let _ = driver.primary_ctx_release(dev);
        let (free, total) = info.ok()?;
        if total == 0 {
            return None;
        }
        Some(GpuTelemetry {
            name,
            total_bytes: total,
            free_bytes: free,
            used_bytes: total.saturating_sub(free),
        })
    })
    .join()
    .ok()
    .flatten()
}

/// 이미 로드 가능한 CUDA 드라이버로 디바이스 0의 이름/전체/여유/사용 VRAM을 조회한다.
/// 실패하면 `None`. 1초 캐시(대시보드 폴링 부하 방지).
pub fn query_gpu_telemetry() -> Option<GpuTelemetry> {
    static CACHE: std::sync::Mutex<Option<(std::time::Instant, Option<GpuTelemetry>)>> =
        std::sync::Mutex::new(None);
    let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, value)) = guard.as_ref() {
        if at.elapsed() < std::time::Duration::from_secs(1) {
            return value.clone();
        }
    }
    let value = query_gpu_telemetry_uncached();
    *guard = Some((std::time::Instant::now(), value.clone()));
    value
}

/// CUDA Driver API 동적 로더 및 호출 래퍼.
///
/// 라이브러리의 수명은 이 구조체가 소유하며, 모든 RAII 래퍼는 `&CudaDriver`를
/// 빌려 사용하므로 라이브러리 언로드 이후의 댕글링 호출을 타입 수준에서 막는다.
pub struct CudaDriver {
    _library: Library,
    symbols: DriverSymbols,
}

impl CudaDriver {
    /// 현재 OS의 기본 CUDA 드라이버 라이브러리를 로드한다.
    pub fn load() -> CudaResult<Self> {
        Self::load_from(driver_library_name())
    }

    /// 지정한 이름/경로의 동적 라이브러리에서 CUDA Driver API 심볼을 로드한다.
    pub fn load_from<P: AsRef<OsStr>>(name: P) -> CudaResult<Self> {
        let path = name.as_ref();
        let library = unsafe { Library::new(path) }.map_err(|e| {
            CudaError::DriverUnavailable(format!("{}: {e}", path.to_string_lossy()))
        })?;
        let symbols = DriverSymbols::load(&library)?;
        Ok(Self {
            _library: library,
            symbols,
        })
    }

    fn ensure_same_driver(&self, other: &CudaDriver) -> CudaResult<()> {
        if std::ptr::eq(self, other) {
            Ok(())
        } else {
            Err(CudaError::DriverMismatch("CudaDriver 인스턴스 불일치"))
        }
    }

    /// `cuInit`.
    pub fn init(&self) -> CudaResult<()> {
        check("cuInit", unsafe { (self.symbols.cu_init)(0) })
    }

    /// `cuDeviceGetCount` — 가용 CUDA 디바이스 수.
    pub fn device_count(&self) -> CudaResult<u32> {
        let mut count: c_int = 0;
        check(
            "cuDeviceGetCount",
            unsafe { (self.symbols.cu_device_get_count)(&mut count) },
        )?;
        if count < 0 {
            return Err(CudaError::InvalidArgument(format!(
                "cuDeviceGetCount 음수 반환: {count}"
            )));
        }
        Ok(count as u32)
    }

    /// `cuDeviceGet` — 순번으로 디바이스 핸들 조회.
    pub fn device(&self, ordinal: c_int) -> CudaResult<CUdevice> {
        if ordinal < 0 {
            return Err(CudaError::InvalidArgument(format!(
                "디바이스 순번은 0 이상이어야 함: {ordinal}"
            )));
        }
        let mut device: CUdevice = 0;
        check(
            "cuDeviceGet",
            unsafe { (self.symbols.cu_device_get)(&mut device, ordinal) },
        )?;
        Ok(device)
    }

    /// `cuDeviceGetName` — 디바이스 이름(예: `NVIDIA GeForce RTX 3090`).
    pub fn device_name(&self, device: CUdevice) -> CudaResult<String> {
        let mut buf = [0 as c_char; 128];
        check("cuDeviceGetName", unsafe {
            (self.symbols.cu_device_get_name)(buf.as_mut_ptr(), buf.len() as c_int, device)
        })?;
        let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
        Ok(String::from_utf8_lossy(&bytes).trim().to_string())
    }

    /// `cuDeviceTotalMem_v2` — 디바이스 전체 메모리(MiB, 컨텍스트 없이 조회 가능).
    pub fn device_total_mem_mib(&self, device: CUdevice) -> CudaResult<u32> {
        let mut bytes: usize = 0;
        check(
            "cuDeviceTotalMem_v2",
            unsafe { (self.symbols.cu_device_total_mem_v2)(&mut bytes, device) },
        )?;
        Ok((bytes / (1024 * 1024)) as u32)
    }

    /// `cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT=16)` — SM 개수.
    pub fn device_sm_count(&self, device: CUdevice) -> CudaResult<u32> {
        let mut value: c_int = 0;
        check(
            "cuDeviceGetAttribute",
            unsafe { (self.symbols.cu_device_get_attribute)(&mut value, 16, device) },
        )?;
        Ok(value.max(0) as u32)
    }

    /// `cuDeviceGetUuid` — 디바이스 UUID 16바이트.
    pub fn device_uuid(&self, device: CUdevice) -> CudaResult<[u8; 16]> {
        let mut uuid = CuUuid::default();
        check(
            "cuDeviceGetUuid",
            unsafe { (self.symbols.cu_device_get_uuid)(&mut uuid, device) },
        )?;
        Ok(uuid.bytes)
    }

    /// `cuDevicePrimaryCtxRetain` — 디바이스 Primary Context 획득.
    pub fn primary_ctx_retain(&self, device: CUdevice) -> CudaResult<CUcontext> {
        let mut ctx: CUcontext = ptr::null_mut();
        check(
            "cuDevicePrimaryCtxRetain",
            unsafe { (self.symbols.cu_device_primary_ctx_retain)(&mut ctx, device) },
        )?;
        Ok(ctx)
    }

    /// `cuDevicePrimaryCtxRelease_v2` — Primary Context 참조 해제.
    pub fn primary_ctx_release(&self, device: CUdevice) -> CudaResult<()> {
        check(
            "cuDevicePrimaryCtxRelease_v2",
            unsafe { (self.symbols.cu_device_primary_ctx_release)(device) },
        )
    }

    /// `cuCtxSetCurrent` — 현재 스레드의 CUDA 컨텍스트 설정.
    pub fn ctx_set_current(&self, ctx: CUcontext) -> CudaResult<()> {
        check(
            "cuCtxSetCurrent",
            unsafe { (self.symbols.cu_ctx_set_current)(ctx) },
        )
    }

    /// `cuMemGetInfo_v2` — 가용/전체 디바이스 메모리 바이트 `(free, total)`.
    pub fn mem_get_info(&self) -> CudaResult<(u64, u64)> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        check(
            "cuMemGetInfo_v2",
            unsafe { (self.symbols.cu_mem_get_info_v2)(&mut free, &mut total) },
        )?;
        Ok((free as u64, total as u64))
    }

    /// `cuMemAlloc_v2` — 디바이스 메모리 할당(RAII [`DeviceBuf`]).
    pub fn mem_alloc(&self, bytesize: usize) -> CudaResult<DeviceBuf<'_>> {
        if bytesize == 0 {
            return Err(CudaError::InvalidArgument(
                "mem_alloc bytesize는 1 이상이어야 함".into(),
            ));
        }
        let mut dptr: CUdeviceptr = 0;
        check(
            "cuMemAlloc_v2",
            unsafe { (self.symbols.cu_mem_alloc_v2)(&mut dptr, bytesize) },
        )?;
        Ok(DeviceBuf {
            driver: self,
            ptr: dptr,
            bytesize,
        })
    }

    /// `cuMemHostAlloc` 기본(portable) 플래그 — Pinned 호스트 메모리 할당(RAII [`PinnedBuf`]).
    pub fn mem_host_alloc(&self, bytesize: usize) -> CudaResult<PinnedBuf<'_>> {
        self.mem_host_alloc_with_flags(bytesize, CU_MEMHOSTALLOC_PORTABLE)
    }

    /// `cuMemHostAlloc` — 플래그 지정 Pinned 호스트 메모리 할당(RAII [`PinnedBuf`]).
    pub fn mem_host_alloc_with_flags(
        &self,
        bytesize: usize,
        flags: c_uint,
    ) -> CudaResult<PinnedBuf<'_>> {
        if bytesize == 0 {
            return Err(CudaError::InvalidArgument(
                "mem_host_alloc bytesize는 1 이상이어야 함".into(),
            ));
        }
        let mut host_ptr: *mut c_void = ptr::null_mut();
        check(
            "cuMemHostAlloc",
            unsafe { (self.symbols.cu_mem_host_alloc)(&mut host_ptr, bytesize, flags) },
        )?;
        Ok(PinnedBuf {
            driver: self,
            ptr: host_ptr,
            bytesize,
        })
    }

    /// `cuMemcpyHtoDAsync_v2` — 호스트 슬라이스 → 디바이스 버퍼 비동기 복사.
    pub fn memcpy_h2d_async(
        &self,
        dst: &DeviceBuf<'_>,
        src: &[u8],
        stream: &CudaStream<'_>,
    ) -> CudaResult<()> {
        self.ensure_same_driver(dst.driver)?;
        self.ensure_same_driver(stream.driver)?;
        if src.len() > dst.bytesize {
            return Err(CudaError::BufferTooSmall {
                needed: src.len(),
                available: dst.bytesize,
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        check(
            "cuMemcpyHtoDAsync_v2",
            unsafe {
                (self.symbols.cu_memcpy_htod_async_v2)(
                    dst.ptr,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    stream.handle,
                )
            },
        )
    }

    /// `cuMemcpyHtoDAsync_v2` — 원시 디바이스 주소(아레나 서브영역 등)로 비동기 복사.
    pub fn memcpy_h2d_async_at(
        &self,
        dst: CUdeviceptr,
        src: &[u8],
        stream: &CudaStream<'_>,
    ) -> CudaResult<()> {
        self.ensure_same_driver(stream.driver)?;
        if dst == 0 {
            return Err(CudaError::InvalidArgument(
                "memcpy_h2d_async_at dst가 0입니다".into(),
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        check(
            "cuMemcpyHtoDAsync_v2",
            unsafe {
                (self.symbols.cu_memcpy_htod_async_v2)(
                    dst,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    stream.handle,
                )
            },
        )
    }

    /// `cuMemcpyDtoHAsync_v2` — 원시 디바이스 주소(아레나 서브영역 등)에서 호스트로 비동기 복사.
    pub fn memcpy_d2h_async_at(
        &self,
        dst: &mut [u8],
        src: CUdeviceptr,
        stream: &CudaStream<'_>,
    ) -> CudaResult<()> {
        self.ensure_same_driver(stream.driver)?;
        if src == 0 {
            return Err(CudaError::InvalidArgument(
                "memcpy_d2h_async_at src가 0입니다".into(),
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        check(
            "cuMemcpyDtoHAsync_v2",
            unsafe {
                (self.symbols.cu_memcpy_dtoh_async_v2)(
                    dst.as_mut_ptr().cast::<c_void>(),
                    src,
                    dst.len(),
                    stream.handle,
                )
            },
        )
    }

    /// `cuMemcpyDtoHAsync_v2` — 디바이스 버퍼 → 호스트 슬라이스 비동기 복사.
    pub fn memcpy_d2h_async(
        &self,
        dst: &mut [u8],
        src: &DeviceBuf<'_>,
        stream: &CudaStream<'_>,
    ) -> CudaResult<()> {
        self.ensure_same_driver(src.driver)?;
        self.ensure_same_driver(stream.driver)?;
        if dst.len() > src.bytesize {
            return Err(CudaError::BufferTooSmall {
                needed: dst.len(),
                available: src.bytesize,
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        check(
            "cuMemcpyDtoHAsync_v2",
            unsafe {
                (self.symbols.cu_memcpy_dtoh_async_v2)(
                    dst.as_mut_ptr().cast::<c_void>(),
                    src.ptr,
                    dst.len(),
                    stream.handle,
                )
            },
        )
    }

    /// `cuMemcpyDtoDAsync_v2` — 원시 디바이스 주소 간 비동기 복사.
    pub fn memcpy_dtod_async_at(
        &self,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        bytes: usize,
        stream: &CudaStream<'_>,
    ) -> CudaResult<()> {
        self.ensure_same_driver(stream.driver)?;
        if dst == 0 {
            return Err(CudaError::InvalidArgument(
                "memcpy_dtod_async_at dst가 0입니다".into(),
            ));
        }
        if src == 0 {
            return Err(CudaError::InvalidArgument(
                "memcpy_dtod_async_at src가 0입니다".into(),
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        check(
            "cuMemcpyDtoDAsync_v2",
            unsafe {
                (self.symbols.cu_memcpy_dtod_async_v2)(dst, src, bytes, stream.handle)
            },
        )
    }

    /// `cuStreamCreate` — 스트림 생성(RAII [`CudaStream`]).
    pub fn stream_create(&self, flags: c_uint) -> CudaResult<CudaStream<'_>> {
        let mut handle: CUstream = ptr::null_mut();
        check(
            "cuStreamCreate",
            unsafe { (self.symbols.cu_stream_create)(&mut handle, flags) },
        )?;
        Ok(CudaStream {
            driver: self,
            handle,
        })
    }

    /// `cuStreamWaitEvent` — 다른 스트림의 이벤트 완료까지 스트림 대기(호스트 블로킹 없음).
    pub fn stream_wait_event(
        &self,
        stream: &CudaStream<'_>,
        event: &CudaEvent<'_>,
    ) -> CudaResult<()> {
        self.ensure_same_driver(stream.driver)?;
        self.ensure_same_driver(event.driver)?;
        stream.wait_event(event)
    }

    /// `cuStreamSynchronize` — 스트림 완료 대기.
    pub fn stream_synchronize(&self, stream: &CudaStream<'_>) -> CudaResult<()> {
        self.ensure_same_driver(stream.driver)?;
        stream.synchronize()
    }

    /// `cuEventCreate` — 이벤트 생성(RAII [`CudaEvent`]).
    pub fn event_create(&self, flags: c_uint) -> CudaResult<CudaEvent<'_>> {
        let mut handle: CUevent = ptr::null_mut();
        check(
            "cuEventCreate",
            unsafe { (self.symbols.cu_event_create)(&mut handle, flags) },
        )?;
        Ok(CudaEvent {
            driver: self,
            handle,
        })
    }

    /// `cuEventRecord` — 이벤트 기록.
    pub fn event_record(&self, event: &CudaEvent<'_>, stream: &CudaStream<'_>) -> CudaResult<()> {
        self.ensure_same_driver(event.driver)?;
        self.ensure_same_driver(stream.driver)?;
        event.record(stream)
    }

    /// `cuEventSynchronize` — 이벤트 완료 대기.
    pub fn event_synchronize(&self, event: &CudaEvent<'_>) -> CudaResult<()> {
        self.ensure_same_driver(event.driver)?;
        event.synchronize()
    }

    /// `cuModuleLoadData` — cubin 이미지로 모듈 로드(RAII [`CudaModule`]).
    pub fn module_load_data(&self, image: &[u8]) -> CudaResult<CudaModule<'_>> {
        if image.is_empty() {
            return Err(CudaError::InvalidArgument(
                "module_load_data 이미지가 비어 있음".into(),
            ));
        }
        let mut handle: CUmodule = ptr::null_mut();
        check(
            "cuModuleLoadData",
            unsafe {
                (self.symbols.cu_module_load_data)(&mut handle, image.as_ptr().cast::<c_void>())
            },
        )?;
        Ok(CudaModule {
            driver: self,
            handle,
            extra: Vec::new(),
            routes: RefCell::new(HashMap::new()),
        })
    }

    /// 분할된 cubin 그룹(`cubin_registry::SPLIT_GROUPS`)을 한 [`CudaModule`]로 로드한다.
    ///
    /// 첫 이미지가 기본 모듈이고 나머지는 형제 모듈이다. [`CudaModule::function`]이 커널 이름으로
    /// 소속 모듈을 자동 라우팅하므로 호출부는 단일 모듈과 같은 방식으로 쓴다.
    /// 이미지가 1개면 [`Self::module_load_data`]와 동일하다.
    pub fn module_load_group(&self, images: &[&[u8]]) -> CudaResult<CudaModule<'_>> {
        let Some((first, rest)) = images.split_first() else {
            return Err(CudaError::InvalidArgument(
                "module_load_group 이미지 목록이 비어 있음".into(),
            ));
        };
        let mut module = self.module_load_data(first)?;
        for image in rest {
            // 중간 실패 시 `module`의 Drop이 이미 로드한 핸들을 모두 해제한다.
            if image.is_empty() {
                return Err(CudaError::InvalidArgument(
                    "module_load_group 이미지가 비어 있음".into(),
                ));
            }
            let mut handle: CUmodule = ptr::null_mut();
            check("cuModuleLoadData", unsafe {
                (self.symbols.cu_module_load_data)(&mut handle, image.as_ptr().cast::<c_void>())
            })?;
            module.extra.push(handle);
        }
        Ok(module)
    }

    /// `cuStreamBeginCapture_v2` — 스트림 그래프 캡처 시작.
    pub fn stream_begin_capture(
        &self,
        stream: &CudaStream<'_>,
        mode: StreamCaptureMode,
    ) -> CudaResult<()> {
        self.ensure_same_driver(stream.driver)?;
        check(
            "cuStreamBeginCapture_v2",
            unsafe { (self.symbols.cu_stream_begin_capture_v2)(stream.handle, mode) },
        )
    }

    /// `cuStreamEndCapture` — 스트림 그래프 캡처 종료(RAII [`CudaGraph`]).
    pub fn stream_end_capture(&self, stream: &CudaStream<'_>) -> CudaResult<CudaGraph<'_>> {
        self.ensure_same_driver(stream.driver)?;
        let mut graph: CUgraph = ptr::null_mut();
        check(
            "cuStreamEndCapture",
            unsafe { (self.symbols.cu_stream_end_capture)(stream.handle, &mut graph) },
        )?;
        Ok(CudaGraph {
            driver: self,
            handle: graph,
            _marker: PhantomData,
        })
    }

    /// `cuGraphInstantiateWithFlags` — 캡처 그래프를 실행 핸들로 인스턴스화.
    pub fn graph_instantiate_with_flags(
        &self,
        graph: &CudaGraph<'_>,
        flags: u64,
    ) -> CudaResult<CudaGraphExec<'_>> {
        self.ensure_same_driver(graph.driver)?;
        let mut exec: CUgraphExec = ptr::null_mut();
        check(
            "cuGraphInstantiateWithFlags",
            unsafe {
                (self.symbols.cu_graph_instantiate_with_flags)(
                    &mut exec,
                    graph.handle,
                    flags,
                )
            },
        )?;
        Ok(CudaGraphExec {
            driver: self,
            handle: exec,
            _marker: PhantomData,
        })
    }

    /// P2P 선택 심볼(`cuDeviceCanAccessPeer`/`cuCtxEnablePeerAccess`/`cuMemcpyPeerAsync`) 로드 여부.
    pub fn peer_symbols_available(&self) -> bool {
        self.symbols.peer.is_some()
    }

    fn peer(&self, what: &str) -> CudaResult<PeerSymbols> {
        self.symbols
            .peer
            .ok_or_else(|| CudaError::MissingSymbol(format!("{what}: P2P 선택 심볼 부재")))
    }

    /// `cuDeviceCanAccessPeer` — `device`가 `peer`의 메모리를 직접 접근할 수 있는지.
    pub fn device_can_access_peer(&self, device: CUdevice, peer: CUdevice) -> CudaResult<bool> {
        let sym = self.peer("cuDeviceCanAccessPeer")?;
        let mut can: c_int = 0;
        check("cuDeviceCanAccessPeer", unsafe { (sym.can_access)(&mut can, device, peer) })?;
        Ok(can != 0)
    }

    /// `cuCtxEnablePeerAccess` — 현재 컨텍스트에서 `peer_ctx` 메모리 접근 활성화
    /// (`ALREADY_ENABLED`는 성공으로 취급).
    pub fn ctx_enable_peer_access(&self, peer_ctx: CUcontext) -> CudaResult<()> {
        let sym = self.peer("cuCtxEnablePeerAccess")?;
        match unsafe { (sym.enable)(peer_ctx, 0) } {
            CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => Ok(()),
            code => check("cuCtxEnablePeerAccess", code),
        }
    }

    /// `cuMemcpyPeerAsync` — 서로 다른 컨텍스트(디바이스) 간 비동기 복사.
    pub fn memcpy_peer_async(
        &self,
        dst: CUdeviceptr,
        dst_ctx: CUcontext,
        src: CUdeviceptr,
        src_ctx: CUcontext,
        bytes: usize,
        stream: &CudaStream<'_>,
    ) -> CudaResult<()> {
        self.ensure_same_driver(stream.driver)?;
        let sym = self.peer("cuMemcpyPeerAsync")?;
        if dst == 0 || src == 0 {
            return Err(CudaError::InvalidArgument(
                "memcpy_peer_async 포인터가 0입니다".into(),
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        check("cuMemcpyPeerAsync", unsafe {
            (sym.memcpy_async)(dst, dst_ctx, src, src_ctx, bytes, stream.handle)
        })
    }

    /// `cuGraphLaunch` — 인스턴스화된 그래프를 스트림에 제출.
    pub fn graph_launch(
        &self,
        exec: &CudaGraphExec<'_>,
        stream: &CudaStream<'_>,
    ) -> CudaResult<()> {
        self.ensure_same_driver(exec.driver)?;
        self.ensure_same_driver(stream.driver)?;
        check(
            "cuGraphLaunch",
            unsafe { (self.symbols.cu_graph_launch)(exec.handle, stream.handle) },
        )
    }
}

/// 디바이스 메모리 RAII 버퍼(`cuMemAlloc_v2` / `cuMemFree_v2`).
pub struct DeviceBuf<'a> {
    driver: &'a CudaDriver,
    ptr: CUdeviceptr,
    bytesize: usize,
}

impl<'a> DeviceBuf<'a> {
    /// 원시 디바이스 포인터.
    pub fn as_raw(&self) -> CUdeviceptr {
        self.ptr
    }

    /// 할당 바이트 수.
    pub fn len(&self) -> usize {
        self.bytesize
    }

    /// 빈 버퍼 여부(항상 false — 0바이트 할당은 거부).
    pub fn is_empty(&self) -> bool {
        self.bytesize == 0
    }

    /// 호스트 슬라이스 → 디바이스 버퍼 비동기 복사.
    pub fn copy_from_host(&self, src: &[u8], stream: &CudaStream<'_>) -> CudaResult<()> {
        self.driver.memcpy_h2d_async(self, src, stream)
    }

    /// 디바이스 버퍼 → 호스트 슬라이스 비동기 복사.
    pub fn copy_to_host(&self, dst: &mut [u8], stream: &CudaStream<'_>) -> CudaResult<()> {
        self.driver.memcpy_d2h_async(dst, self, stream)
    }
}

impl Drop for DeviceBuf<'_> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = unsafe { (self.driver.symbols.cu_mem_free_v2)(self.ptr) };
        }
    }
}

/// Pinned 호스트 메모리 RAII 버퍼(`cuMemHostAlloc` / `cuMemFreeHost`).
pub struct PinnedBuf<'a> {
    driver: &'a CudaDriver,
    ptr: *mut c_void,
    bytesize: usize,
}

// SAFETY: PinnedBuf는 CUDA가 반환한 호스트 포인터의 단일 소유자이며, 해제는 Drop에서
// 원래 드라이버로 1회 수행된다. 스레드 간 소유 이동은 포인터 값 자체를 공유하지 않는다.
unsafe impl Send for PinnedBuf<'_> {}

impl<'a> PinnedBuf<'a> {
    /// 원시 호스트 포인터.
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    /// 원시 가변 호스트 포인터.
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// 할당 바이트 수.
    pub fn len(&self) -> usize {
        self.bytesize
    }

    /// 빈 버퍼 여부(항상 false — 0바이트 할당은 거부).
    pub fn is_empty(&self) -> bool {
        self.bytesize == 0
    }

    /// 불변 바이트 슬라이스.
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.bytesize) }
    }

    /// 가변 바이트 슬라이스.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<u8>(), self.bytesize) }
    }

    /// 슬라이스 데이터를 버퍼 앞부분에 복사.
    pub fn write(&mut self, data: &[u8]) -> CudaResult<()> {
        if data.len() > self.bytesize {
            return Err(CudaError::BufferTooSmall {
                needed: data.len(),
                available: self.bytesize,
            });
        }
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.cast::<u8>(), data.len());
        }
        Ok(())
    }
}

impl Drop for PinnedBuf<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { (self.driver.symbols.cu_mem_free_host)(self.ptr) };
        }
    }
}

/// CUDA 스트림 RAII 래퍼(`cuStreamCreate` / `cuStreamDestroy_v2`).
pub struct CudaStream<'a> {
    driver: &'a CudaDriver,
    handle: CUstream,
}

impl<'a> CudaStream<'a> {
    /// 원시 스트림 핸들.
    pub fn handle(&self) -> CUstream {
        self.handle
    }

    /// `cuStreamWaitEvent` — 이 스트림의 후속 작업을 이벤트 완료까지 대기.
    pub fn wait_event(&self, event: &CudaEvent<'_>) -> CudaResult<()> {
        self.driver.ensure_same_driver(event.driver)?;
        check(
            "cuStreamWaitEvent",
            unsafe {
                (self.driver.symbols.cu_stream_wait_event)(self.handle, event.handle, 0)
            },
        )
    }

    /// `cuStreamSynchronize`.
    pub fn synchronize(&self) -> CudaResult<()> {
        check(
            "cuStreamSynchronize",
            unsafe { (self.driver.symbols.cu_stream_synchronize)(self.handle) },
        )
    }

    /// 비동기 복사: 디바이스 버퍼로 호스트 데이터 전송.
    pub fn memcpy_h2d_async(&self, dst: &DeviceBuf<'_>, src: &[u8]) -> CudaResult<()> {
        self.driver.memcpy_h2d_async(dst, src, self)
    }

    /// 비동기 복사: 디바이스 버퍼에서 호스트로 수신.
    pub fn memcpy_d2h_async(&self, dst: &mut [u8], src: &DeviceBuf<'_>) -> CudaResult<()> {
        self.driver.memcpy_d2h_async(dst, src, self)
    }

    /// 그래프 캡처 시작.
    pub fn begin_capture(&self, mode: StreamCaptureMode) -> CudaResult<()> {
        self.driver.stream_begin_capture(self, mode)
    }

    /// 그래프 캡처 종료.
    pub fn end_capture(&self) -> CudaResult<CudaGraph<'a>> {
        self.driver.stream_end_capture(self)
    }
}

impl Drop for CudaStream<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { (self.driver.symbols.cu_stream_destroy_v2)(self.handle) };
        }
    }
}

/// CUDA 이벤트 RAII 래퍼(`cuEventCreate` / `cuEventDestroy_v2`).
pub struct CudaEvent<'a> {
    driver: &'a CudaDriver,
    handle: CUevent,
}

impl<'a> CudaEvent<'a> {
    /// 원시 이벤트 핸들.
    pub fn handle(&self) -> CUevent {
        self.handle
    }

    /// `cuEventRecord`.
    pub fn record(&self, stream: &CudaStream<'_>) -> CudaResult<()> {
        self.driver.ensure_same_driver(stream.driver)?;
        check(
            "cuEventRecord",
            unsafe { (self.driver.symbols.cu_event_record)(self.handle, stream.handle) },
        )
    }

    /// `cuEventRecordWithFlags(CU_EVENT_RECORD_EXTERNAL)`.
    /// 스트림 캡처 중에는 그래프에 **외부 이벤트 기록 노드**로 들어가, 그래프 실행 후
    /// 호스트 `cuEventSynchronize`/`cuEventQuery`로 대기할 수 있다(일반 `cuEventRecord`는 캡처
    /// 내부 의존성으로만 기록되어 그래프 밖 동기화가 `CUDA_ERROR_INVALID_VALUE`).
    pub fn record_external(&self, stream: &CudaStream<'_>) -> CudaResult<()> {
        const CU_EVENT_RECORD_EXTERNAL: c_uint = 0x1;
        self.driver.ensure_same_driver(stream.driver)?;
        check("cuEventRecordWithFlags", unsafe {
            (self.driver.symbols.cu_event_record_with_flags)(
                self.handle,
                stream.handle,
                CU_EVENT_RECORD_EXTERNAL,
            )
        })
    }

    /// `cuEventSynchronize`.
    pub fn synchronize(&self) -> CudaResult<()> {
        check(
            "cuEventSynchronize",
            unsafe { (self.driver.symbols.cu_event_synchronize)(self.handle) },
        )
    }

    /// `cuEventQuery` — 비차단 완료 확인(`true` = 완료, `false` = `CUDA_ERROR_NOT_READY`).
    pub fn query(&self) -> CudaResult<bool> {
        const CUDA_ERROR_NOT_READY: CUresult = 600;
        match unsafe { (self.driver.symbols.cu_event_query)(self.handle) } {
            CUDA_ERROR_NOT_READY => Ok(false),
            code => check("cuEventQuery", code).map(|()| true),
        }
    }
}

impl Drop for CudaEvent<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { (self.driver.symbols.cu_event_destroy_v2)(self.handle) };
        }
    }
}

/// 분할 그룹의 커널 이름 라우팅: 캐시된 모듈을 먼저 조회하고, 없으면 모듈 0..count를 차례로 조회해
/// 처음 성공한 모듈 번호를 기억한다. 전부 실패하면 첫 모듈의 오류를 돌려준다.
fn resolve_route<T>(
    routes: &RefCell<HashMap<String, usize>>,
    name: &str,
    count: usize,
    mut probe: impl FnMut(usize) -> CudaResult<T>,
) -> CudaResult<T> {
    let cached = routes.borrow().get(name).copied();
    if let Some(index) = cached {
        return probe(index);
    }
    let mut first_err = None;
    for index in 0..count {
        match probe(index) {
            Ok(found) => {
                routes.borrow_mut().insert(name.to_owned(), index);
                return Ok(found);
            }
            Err(err) => {
                first_err.get_or_insert(err);
            }
        }
    }
    Err(first_err.expect("모듈이 최소 1개 있음"))
}

/// CUDA 모듈 RAII 래퍼(`cuModuleLoadData` / `cuModuleUnload`).
pub struct CudaModule<'a> {
    driver: &'a CudaDriver,
    handle: CUmodule,
    /// 같은 그룹의 나머지 분할 모듈 핸들(단일 모듈이면 빈 벡터).
    extra: Vec<CUmodule>,
    /// 커널 이름 → 모듈 번호(0=`handle`, n=`extra[n-1]`). 분할 그룹에서만 사용하는 첫 조회 캐시.
    routes: RefCell<HashMap<String, usize>>,
}

impl<'a> CudaModule<'a> {
    /// 원시 모듈 핸들.
    pub fn handle(&self) -> CUmodule {
        self.handle
    }

    /// `cuModuleGetFunction` — 모듈 내 커널 함수 조회(RAII [`CudaFunc`]).
    pub fn function<'m>(&'m self, name: &str) -> CudaResult<CudaFunc<'m, 'a>> {
        if name.is_empty() {
            return Err(CudaError::InvalidArgument(
                "커널 함수 이름이 비어 있음".into(),
            ));
        }
        let c_name = CString::new(name).map_err(|_| {
            CudaError::InvalidArgument(format!("커널 함수 이름에 NUL 포함: {name:?}"))
        })?;
        let get = |module: CUmodule| -> CudaResult<CUfunction> {
            let mut handle: CUfunction = ptr::null_mut();
            check("cuModuleGetFunction", unsafe {
                (self.driver.symbols.cu_module_get_function)(&mut handle, module, c_name.as_ptr())
            })?;
            Ok(handle)
        };
        let handle = if self.extra.is_empty() {
            get(self.handle)?
        } else {
            resolve_route(&self.routes, name, self.module_count(), |index| get(self.nth_module(index)))?
        };
        Ok(CudaFunc { module: self, handle })
    }

    fn nth_module(&self, index: usize) -> CUmodule {
        if index == 0 {
            self.handle
        } else {
            self.extra[index - 1]
        }
    }

    /// 이 모듈이 묶은 cubin 수(분할 그룹이면 2 이상).
    pub fn module_count(&self) -> usize {
        1 + self.extra.len()
    }
}

impl Drop for CudaModule<'_> {
    fn drop(&mut self) {
        for index in 0..=self.extra.len() {
            let handle = self.nth_module(index);
            if !handle.is_null() {
                let _ = unsafe { (self.driver.symbols.cu_module_unload)(handle) };
            }
        }
    }
}

/// CUDA 커널 함수 핸들(소속 [`CudaModule`]을 빌려 수명 보장).
pub struct CudaFunc<'m, 'd> {
    module: &'m CudaModule<'d>,
    handle: CUfunction,
}

impl<'m, 'd> CudaFunc<'m, 'd> {
    /// 원시 함수 핸들.
    pub fn handle(&self) -> CUfunction {
        self.handle
    }

    /// `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` — 48 KiB 초과 동적 smem 허용.
    pub fn set_max_dynamic_smem(&self, bytes: c_int) -> CudaResult<()> {
        check(
            "cuFuncSetAttribute",
            unsafe { (self.module.driver.symbols.cu_func_set_attribute)(self.handle, 8, bytes) },
        )
    }

    /// `cuLaunchKernel` — 원시 커널 인자 배열로 커널 실행.
    ///
    /// # Safety
    /// `kernel_params`/`extra`가 가리키는 포인터 배열과 각 인자는 CUDA 커널 ABI에
    /// 맞게 유효해야 하며, 호출이 끝날 때까지 살아 있어야 한다.
    pub unsafe fn launch_raw(
        &self,
        grid: [c_uint; 3],
        block: [c_uint; 3],
        shared_mem_bytes: c_uint,
        stream: &CudaStream<'_>,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CudaResult<()> {
        let driver = self.module.driver;
        driver.ensure_same_driver(stream.driver)?;
        if grid.contains(&0) || block.contains(&0) {
            return Err(CudaError::InvalidArgument(format!(
                "grid/block 차원은 0이면 안 됨: grid={grid:?}, block={block:?}"
            )));
        }
        check(
            "cuLaunchKernel",
            (driver.symbols.cu_launch_kernel)(
                self.handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                stream.handle(),
                kernel_params,
                extra,
            ),
        )
    }
}

/// CUDA 그래프 RAII 래퍼(`cuStreamEndCapture` / `cuGraphDestroy`).
pub struct CudaGraph<'a> {
    driver: &'a CudaDriver,
    handle: CUgraph,
    // CudaStream::end_capture 결과가 스트림 수명과 독립적임을 명시.
    _marker: PhantomData<&'a CudaStream<'a>>,
}

impl<'a> CudaGraph<'a> {
    /// 원시 그래프 핸들.
    pub fn handle(&self) -> CUgraph {
        self.handle
    }

    /// 그래프를 실행 핸들로 인스턴스화.
    pub fn instantiate(&self, flags: u64) -> CudaResult<CudaGraphExec<'a>> {
        self.driver.graph_instantiate_with_flags(self, flags)
    }
}

impl Drop for CudaGraph<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { (self.driver.symbols.cu_graph_destroy)(self.handle) };
        }
    }
}

/// CUDA 실행 그래프 RAII 래퍼(`cuGraphInstantiateWithFlags` / `cuGraphExecDestroy`).
pub struct CudaGraphExec<'a> {
    driver: &'a CudaDriver,
    handle: CUgraphExec,
    _marker: PhantomData<&'a CudaGraph<'a>>,
}

// SAFETY: `CudaGraphExec`는 CUDA 그래프 실행 핸들의 단일 소유자이며, 실제
// `cuGraphLaunch` 호출은 항상 실행 스레드가 Primary Context를 바인딩한 뒤
// `&self`로 직렬 수행한다(동시 접근 없음). `MuseGpuSession::capture_graph`와
// 동일한 소유 이동 전제로 스레드 간 전달을 허용한다.
unsafe impl Send for CudaGraphExec<'_> {}

impl<'a> CudaGraphExec<'a> {
    /// 원시 실행 그래프 핸들.
    pub fn handle(&self) -> CUgraphExec {
        self.handle
    }

    /// 스트림에 실행 그래프 제출.
    pub fn launch(&self, stream: &CudaStream<'_>) -> CudaResult<()> {
        self.driver.graph_launch(self, stream)
    }
}

impl Drop for CudaGraphExec<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { (self.driver.symbols.cu_graph_exec_destroy)(self.handle) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 분할 그룹 라우팅: 첫 조회는 모듈을 차례로 탐색해 기억하고, 이후엔 기억한 모듈만 조회한다.
    #[test]
    fn module_group_routing_probes_in_order_then_caches() {
        // 모듈 0: {a}, 모듈 1: {b, c}, 모듈 2: {d}
        let owner = |index: usize, name: &str| -> CudaResult<usize> {
            let syms: [&[&str]; 3] = [&["a"], &["b", "c"], &["d"]];
            if syms[index].contains(&name) {
                Ok(index * 100)
            } else {
                Err(CudaError::InvalidArgument(format!("{name} 없음(모듈 {index})")))
            }
        };
        let routes = RefCell::new(HashMap::new());
        let mut probes = Vec::new();
        let found = resolve_route(&routes, "d", 3, |i| {
            probes.push(i);
            owner(i, "d")
        });
        assert_eq!(found.unwrap(), 200);
        assert_eq!(probes, vec![0, 1, 2], "첫 조회는 모듈을 순서대로 탐색");
        let mut probes = Vec::new();
        let again = resolve_route(&routes, "d", 3, |i| {
            probes.push(i);
            owner(i, "d")
        });
        assert_eq!(again.unwrap(), 200);
        assert_eq!(probes, vec![2], "두 번째 조회는 캐시된 모듈만");
        assert_eq!(resolve_route(&routes, "a", 3, |i| owner(i, "a")).unwrap(), 0);
        assert_eq!(resolve_route(&routes, "c", 3, |i| owner(i, "c")).unwrap(), 100);
        // 어느 모듈에도 없으면 첫 모듈의 오류, 캐시 오염 없음.
        let err = resolve_route(&routes, "zzz", 3, |i| owner(i, "zzz")).unwrap_err();
        assert!(matches!(err, CudaError::InvalidArgument(m) if m.contains("모듈 0")));
        assert!(!routes.borrow().contains_key("zzz"));
        assert_eq!(routes.borrow().len(), 3);
    }

    #[test]
    fn missing_driver_returns_driver_unavailable() {
        let result = CudaDriver::load_from("__ds_sm86_cuda_driver_missing__");
        match result {
            Err(CudaError::DriverUnavailable(msg)) => {
                assert!(msg.contains("__ds_sm86_cuda_driver_missing__"));
            }
            Err(other) => panic!("DriverUnavailable 기대, 실제: {other:?}"),
            Ok(_) => panic!("존재하지 않는 라이브러리가 로드됨"),
        }
    }

    #[test]
    fn symbol_table_is_well_formed() {
        assert_eq!(REQUIRED_SYMBOLS.len(), 38);
        let mut unique: Vec<&str> = REQUIRED_SYMBOLS.to_vec();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), REQUIRED_SYMBOLS.len(), "중복 심볼 존재");
        assert!(REQUIRED_SYMBOLS.iter().all(|s| !s.is_empty()));
        for required in [
            "cuInit",
            "cuDeviceGetCount",
            "cuDeviceGet",
            "cuDeviceGetUuid",
            "cuDevicePrimaryCtxRetain",
            "cuCtxSetCurrent",
            "cuMemAlloc_v2",
            "cuMemFree_v2",
            "cuMemGetInfo_v2",
            "cuMemHostAlloc",
            "cuMemFreeHost",
            "cuMemcpyHtoDAsync_v2",
            "cuMemcpyDtoHAsync_v2",
            "cuMemcpyDtoDAsync_v2",
            "cuStreamCreate",
            "cuStreamWaitEvent",
            "cuStreamSynchronize",
            "cuEventCreate",
            "cuEventRecord",
            "cuEventSynchronize",
            "cuModuleLoadData",
            "cuModuleGetFunction",
            "cuLaunchKernel",
            "cuStreamBeginCapture_v2",
            "cuStreamEndCapture",
            "cuGraphInstantiateWithFlags",
            "cuGraphLaunch",
        ] {
            assert!(REQUIRED_SYMBOLS.contains(&required), "누락: {required}");
        }
    }

    #[test]
    fn optional_peer_symbols_are_not_required() {
        // P2P 심볼은 선택 로드: 필수 목록(38개)에 섞이지 않아야 기존 단일 GPU 기동이 불변이다.
        for sym in OPTIONAL_PEER_SYMBOLS {
            assert!(!REQUIRED_SYMBOLS.contains(&sym), "선택 심볼이 필수 목록에 포함: {sym}");
        }
        assert_eq!(CUDA_ERROR_PEER_ACCESS_UNSUPPORTED, 217);
        assert_eq!(CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED, 704);
    }

    #[test]
    fn driver_library_name_matches_os() {
        #[cfg(target_os = "windows")]
        assert_eq!(driver_library_name(), "nvcuda.dll");
        #[cfg(target_os = "linux")]
        assert_eq!(driver_library_name(), "libcuda.so.1");
        assert!(!driver_library_name().is_empty());
    }

    #[test]
    fn cuda_result_maps_to_driver_error() {
        let err = CudaError::from_result("cuInit", 999);
        assert_eq!(
            err,
            CudaError::Driver {
                function: "cuInit",
                code: 999
            }
        );
        assert!(err.to_string().contains("cuInit"));
        assert_eq!(check("cuInit", CUDA_SUCCESS), Ok(()));
    }

    #[test]
    fn capture_mode_defaults_to_thread_local() {
        assert_eq!(StreamCaptureMode::default(), StreamCaptureMode::ThreadLocal);
        assert_eq!(StreamCaptureMode::Global as u32, 0);
        assert_eq!(StreamCaptureMode::Relaxed as u32, 2);
    }

    #[test]
    fn d2h_copy_reads_device_bytes_into_host_buffer() {
        let Ok(driver) = CudaDriver::load() else {
            return; // CUDA 드라이버가 없는 CI/로컬에서는 건너뜀
        };
        if driver.init().is_err() || driver.device_count().unwrap_or(0) == 0 {
            return;
        }
        let Ok(device) = driver.device(0) else {
            return;
        };
        let Ok(context) = driver.primary_ctx_retain(device) else {
            return;
        };
        if driver.ctx_set_current(context).is_err() {
            let _ = driver.primary_ctx_release(device);
            return;
        }
        let result = (|| -> CudaResult<()> {
            let buf = driver.mem_alloc(16)?;
            let pattern: [u8; 16] = [
                0x51, 0x5F, 0x06, 0x56, 0x1E, 0x56, 0x76, 0x12,
                0x81, 0x9A, 0x03, 0x44, 0x55, 0x66, 0x77, 0x88,
            ];
            let stream = driver.stream_create(CU_STREAM_NON_BLOCKING)?;
            let mut via_raw = [0u8; 16];
            let mut via_buf = [0u8; 16];
            driver.memcpy_h2d_async(&buf, &pattern, &stream)?;
            driver.memcpy_d2h_async_at(&mut via_raw, buf.as_raw(), &stream)?;
            driver.memcpy_d2h_async(&mut via_buf, &buf, &stream)?;
            driver.stream_synchronize(&stream)?;
            assert_eq!(via_raw, pattern, "DtoH 원시 포인터 인자 순서 회귀");
            assert_eq!(via_buf, pattern, "DtoH 버퍼 인자 순서 회귀");
            Ok(())
        })();
        let _ = driver.ctx_set_current(context);
        let _ = driver.primary_ctx_release(device);
        result.expect("CUDA DtoH 왕복");
    }
}
