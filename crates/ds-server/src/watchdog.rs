//! C4-P26-1: 공통 12종 치명 오류 Watchdog + `exit(2)` 자가 복구.
//!
//! CUDA sticky 오류(700/716/719 등)는 컨텍스트를 영구 오염시켜 이후 모든 커널이 실패하는데,
//! HTTP 서버는 살아 있어 `/health`가 200 좀비로 남는다. 이 모듈은 치명 오류를 12종으로 분류해
//! `AtomicU64` 카운터에 기록하고, 컨텍스트 복구가 불가능한 종류면 즉시 `exit(2)`로 프로세스를
//! 내려 systemd/컨테이너 재시작이 새 컨텍스트로 복구하게 한다.
//! HTTP 요청 스레드(tokio 워커) 패닉은 기존처럼 격리한다(해당 요청만 실패).

use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Map, Value};

/// 치명 오류 종류(12종).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum FatalFaultKind {
    /// Xid/sticky 계열 기타 CUDA 오류(710 assert, 714/715/717/718, 999 unknown 등).
    CudaXidOrSticky = 0,
    /// `CUDA_ERROR_ILLEGAL_ADDRESS` (700).
    CudaIllegalAddress = 1,
    /// `CUDA_ERROR_OUT_OF_MEMORY` (2).
    CudaOom = 2,
    /// `CUDA_ERROR_LAUNCH_FAILED` (719).
    CudaLaunchFailure = 3,
    /// `CUDA_ERROR_MISALIGNED_ADDRESS` (716).
    CudaMisalignedAddress = 4,
    /// cuBLAS/cuBLASLt 실패.
    CublasFailure = 5,
    /// CUDA Graph 캡처/인스턴스화 실패.
    GraphCaptureFailure = 6,
    /// KV 풀 고갈.
    KvPoolExhausted = 7,
    /// 디스크/파일 I/O 실패.
    IoFailure = 8,
    /// GPU 워커·스케줄러 스레드 패닉.
    WorkerThreadPanic = 9,
    /// 스케줄러 불변식 위반.
    SchedulerInvariant = 10,
    /// 기타 치명 오류.
    OtherFatal = 11,
}

/// 종류 수.
pub const FAULT_KINDS: usize = 12;

impl FatalFaultKind {
    pub const ALL: [Self; FAULT_KINDS] = [
        Self::CudaXidOrSticky,
        Self::CudaIllegalAddress,
        Self::CudaOom,
        Self::CudaLaunchFailure,
        Self::CudaMisalignedAddress,
        Self::CublasFailure,
        Self::GraphCaptureFailure,
        Self::KvPoolExhausted,
        Self::IoFailure,
        Self::WorkerThreadPanic,
        Self::SchedulerInvariant,
        Self::OtherFatal,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::CudaXidOrSticky => "cuda_xid_or_sticky",
            Self::CudaIllegalAddress => "cuda_illegal_address",
            Self::CudaOom => "cuda_oom",
            Self::CudaLaunchFailure => "cuda_launch_failure",
            Self::CudaMisalignedAddress => "cuda_misaligned_address",
            Self::CublasFailure => "cublas_failure",
            Self::GraphCaptureFailure => "graph_capture_failure",
            Self::KvPoolExhausted => "kv_pool_exhausted",
            Self::IoFailure => "io_failure",
            Self::WorkerThreadPanic => "worker_thread_panic",
            Self::SchedulerInvariant => "scheduler_invariant",
            Self::OtherFatal => "other_fatal",
        }
    }

    /// GPU 컨텍스트가 영구 오염(또는 실행 스레드 소실)되어 프로세스 재시작만이 복구인가.
    /// OOM·KV 고갈·I/O·cuBLAS·그래프 캡처는 요청 단위로 실패시키고 계속 서비스한다.
    pub fn requires_restart(self) -> bool {
        matches!(
            self,
            Self::CudaXidOrSticky
                | Self::CudaIllegalAddress
                | Self::CudaLaunchFailure
                | Self::CudaMisalignedAddress
                | Self::WorkerThreadPanic
        )
    }
}

static COUNTERS: [AtomicU64; FAULT_KINDS] = [const { AtomicU64::new(0) }; FAULT_KINDS];

/// 카운터 1 증가.
pub fn record(kind: FatalFaultKind) {
    COUNTERS[kind as usize].fetch_add(1, Ordering::Relaxed);
}

/// 현재 카운트.
pub fn count(kind: FatalFaultKind) -> u64 {
    COUNTERS[kind as usize].load(Ordering::Relaxed)
}

/// `/health`의 `watchdog` 필드: `{ "<kind>": n, ..., "total": n }`.
pub fn snapshot_json() -> Value {
    let mut m = Map::new();
    let mut total = 0u64;
    for k in FatalFaultKind::ALL {
        let n = count(k);
        total += n;
        m.insert(k.as_str().to_string(), json!(n));
    }
    m.insert("total".into(), json!(total));
    Value::Object(m)
}

/// CUDA Driver 결과 코드(+문맥 문자열)를 분류한다. 치명 아님(성공·인자 오류 등)이면 `None`.
pub fn classify_cuda_error(code: i32, ctx: &str) -> Option<FatalFaultKind> {
    let c = ctx.to_ascii_lowercase();
    Some(match code {
        0 => return None,
        2 => FatalFaultKind::CudaOom,
        700 => FatalFaultKind::CudaIllegalAddress,
        716 => FatalFaultKind::CudaMisalignedAddress,
        719 => FatalFaultKind::CudaLaunchFailure,
        // 710 assert, 714 hw stack, 715 illegal instr, 717 invalid addr space, 718 invalid pc,
        // 999 unknown, 46 device unavailable, 101 invalid device(=Xid 후 분리) — 컨텍스트 복구 불가.
        710 | 714 | 715 | 717 | 718 | 999 | 46 | 101 => FatalFaultKind::CudaXidOrSticky,
        // 900 stream capture unsupported, 901 invalidated, 904 capture unjoined/wrong thread 등.
        900..=910 => FatalFaultKind::GraphCaptureFailure,
        _ if c.contains("cublas") => FatalFaultKind::CublasFailure,
        _ if c.contains("graph") || c.contains("capture") => FatalFaultKind::GraphCaptureFailure,
        _ => return None,
    })
}

/// 문자열 오류 메시지를 분류한다(드라이버 래퍼 `"... 실패 (코드 N)"` + 키워드).
pub fn classify_error_text(msg: &str) -> Option<FatalFaultKind> {
    if let Some(code) = cuda_code_in(msg) {
        if let Some(k) = classify_cuda_error(code, msg) {
            return Some(k);
        }
    }
    let m = msg.to_ascii_lowercase();
    if m.contains("cublas") && (m.contains("실패") || m.contains("fail")) {
        Some(FatalFaultKind::CublasFailure)
    } else if m.contains("kv") && (m.contains("고갈") || m.contains("exhaust")) {
        Some(FatalFaultKind::KvPoolExhausted)
    } else if msg.contains("불변식") || m.contains("invariant") {
        Some(FatalFaultKind::SchedulerInvariant)
    } else {
        None
    }
}

/// 드라이버 래퍼 형식 `"(코드 N)"`에서 정수 N을 뽑는다.
fn cuda_code_in(msg: &str) -> Option<i32> {
    const PAT: &str = "(코드 ";
    let i = msg.find(PAT)?;
    let digits: String = msg[i + PAT.len()..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// 치명 오류를 기록하고, 재시작이 필요한 종류면 `exit(2)`로 프로세스를 내린다(테스트 빌드는 종료 생략).
pub fn report_fatal(kind: FatalFaultKind, ctx: &str) {
    record(kind);
    if kind.requires_restart() {
        eprintln!("[watchdog] 치명 오류 {}: {ctx} — GPU 컨텍스트 복구 불가, exit(2)로 재시작 위임", kind.as_str());
        #[cfg(not(test))]
        std::process::exit(2);
    } else {
        eprintln!("[watchdog] 오류 기록 {}: {ctx}", kind.as_str());
    }
}

/// CUDA 결과 코드 보고(치명 분류일 때만 기록/종료). 분류 결과를 돌려준다.
pub fn report_fatal_cuda(code: i32, ctx: &str) -> Option<FatalFaultKind> {
    let kind = classify_cuda_error(code, ctx)?;
    report_fatal(kind, ctx);
    Some(kind)
}

/// 추론 오류 메시지를 관찰한다(분류되면 기록/필요 시 종료).
pub fn observe_error_text(msg: &str) -> Option<FatalFaultKind> {
    if let Some(kind) = cuda_code_in(msg).and_then(|code| report_fatal_cuda(code, msg)) {
        return Some(kind);
    }
    let kind = classify_error_text(msg)?;
    report_fatal(kind, msg);
    Some(kind)
}

/// 패닉한 스레드 이름이 GPU/스케줄러 치명 스레드인가(HTTP·tokio 스레드는 격리).
pub fn is_fatal_thread(name: Option<&str>) -> bool {
    name.is_some_and(|n| n.starts_with("ds-gpu-worker") || n.starts_with("ds-c4-"))
}

/// GPU 워커·스케줄러 스레드 패닉을 치명 오류로 처리하는 패닉 훅을 설치한다(기존 훅은 그대로 호출).
pub fn install_worker_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        prev(info);
        let name = std::thread::current().name().map(str::to_string);
        if is_fatal_thread(name.as_deref()) {
            report_fatal(FatalFaultKind::WorkerThreadPanic, &format!("스레드 {name:?} 패닉: {info}"));
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifier_maps_twelve_kinds() {
        use FatalFaultKind as K;
        assert_eq!(classify_cuda_error(0, ""), None);
        assert_eq!(classify_cuda_error(2, ""), Some(K::CudaOom));
        assert_eq!(classify_cuda_error(700, ""), Some(K::CudaIllegalAddress));
        assert_eq!(classify_cuda_error(716, ""), Some(K::CudaMisalignedAddress));
        assert_eq!(classify_cuda_error(719, ""), Some(K::CudaLaunchFailure));
        for c in [710, 714, 715, 717, 718, 999] {
            assert_eq!(classify_cuda_error(c, ""), Some(K::CudaXidOrSticky), "{c}");
        }
        assert_eq!(classify_cuda_error(901, ""), Some(K::GraphCaptureFailure));
        assert_eq!(classify_cuda_error(1, "cublasLtMatmul"), Some(K::CublasFailure));
        assert_eq!(classify_cuda_error(1, "cuGraphInstantiate"), Some(K::GraphCaptureFailure));
        assert_eq!(classify_cuda_error(1, "cuMemcpy"), None, "인자 오류는 치명 아님");
        assert_eq!(classify_error_text("추론 실패: CUDA Driver API cuStreamSynchronize 실패 (코드 716)"), Some(K::CudaMisalignedAddress));
        assert_eq!(classify_error_text("cublas gemm 실패"), Some(K::CublasFailure));
        assert_eq!(classify_error_text("KV 풀 고갈"), Some(K::KvPoolExhausted));
        assert_eq!(classify_error_text("스케줄러 불변식 위반"), Some(K::SchedulerInvariant));
        assert_eq!(classify_error_text("프롬프트가 너무 깁니다"), None);
        assert!(is_fatal_thread(Some("ds-gpu-worker")) && is_fatal_thread(Some("ds-c4-scheduler")));
        assert!(!is_fatal_thread(Some("tokio-runtime-worker")) && !is_fatal_thread(None));
        let restart: Vec<_> = K::ALL.iter().filter(|k| k.requires_restart()).collect();
        assert_eq!(restart.len(), 5);
        assert_eq!(K::ALL.len(), 12);
    }

    #[test]
    fn counters_and_snapshot_json() {
        let before = count(FatalFaultKind::IoFailure);
        let total0 = snapshot_json()["total"].as_u64().unwrap();
        report_fatal(FatalFaultKind::IoFailure, "디스크 읽기 실패");
        assert_eq!(report_fatal_cuda(0, ""), None);
        assert_eq!(report_fatal_cuda(700, "test"), Some(FatalFaultKind::CudaIllegalAddress));
        assert_eq!(count(FatalFaultKind::IoFailure), before + 1);
        let snap = snapshot_json();
        assert!(snap["cuda_illegal_address"].as_u64().unwrap() >= 1);
        assert_eq!(snap.as_object().unwrap().len(), FAULT_KINDS + 1);
        assert!(snap["total"].as_u64().unwrap() >= total0 + 2);
    }
}
