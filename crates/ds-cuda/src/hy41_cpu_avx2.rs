//! Hy4.1-flash 물리 12코어 CPU AVX2/FMA 전문가 엔진 — Rust FFI 래퍼 + Lock-Free 스레드풀.
//!
//! 설계: `docs/DESIGN_HY41.md` Phase 2 (Zero-Copy FITQ 2.0 + Pinned Doorbell).
//!
//! - [`Hy41Avx2Tensor`]: `crates/ds-cuda/csrc/hy41_avx2.c`의 C ABI 구조체(제로카피 스트림/스케일/부호).
//! - [`Hy41CpuExpertPool`]: 물리 코어 수(`DS_HY41_CPU_THREADS`, 기본 `min(물리코어, 12)`) 만큼의
//!   전용 워커 스레드가 **전문가 단위(barrier 0회)** 로 Cold 전문가를 처리하는 Lock-Free 풀.
//!   세대 카운터(`AtomicU32` doorbell) + `fetch_add(1)` 작업 분배 + 스레드 로컬 누적 버퍼 합산.
//! - [`Hy41DoorbellSlot`]: GPU Pinned Doorbell 연동용 공유 슬롯 레이아웃(`seq`/`done_seq` 플래그).
//!
//! 이 모듈은 `ds-cuda` 내부 모듈이지만 `crate::` 의존성이 없어 `rustc`로 단독 검증/벤치도 가능하다.
//! C 오브젝트는 `crates/ds-cuda/csrc/hy41_avx2.c`를 `-O3 -mavx2 -mfma -mf16c`로 컴파일해 링크한다.

use std::cell::UnsafeCell;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::atomic::{
    AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// 은닉 차원.
pub const HY41_HIDDEN: usize = 3072;
/// LatentMoE 중간 차원.
pub const HY41_INTER: usize = 1536;
/// A8 block-128 블록 수(`1536 / 128`).
pub const HY41_A8_BLOCKS: usize = 12;
/// 배치 최대 토큰 수(AR=1 + DFly Spec `M<=8`).
pub const HY41_MAX_M: usize = 8;
/// 기본 최대 물리 코어 수(Phase 0 실측: HT 24보다 물리 12코어 우세).
pub const HY41_MAX_DEFAULT_THREADS: usize = 12;

/// C ABI `Hy41Avx2Tensor`와 동일 레이아웃.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Hy41Avx2Tensor {
    /// FITQ 2.0 code id `0..=15` (`15 = plain8`).
    pub code_id: u32,
    /// 출력 행 `N` (gate_up=3072, down=1536).
    pub n: u32,
    /// 입력 열 `K` (128 배수; 1536).
    pub k: u32,
    /// 코드별 역양자화 `unit`(FP32).
    pub unit: f32,
    /// packed: `[K/16, N/16, W]` u32 타일 스트림(mmap 제로카피) / plain8: `[N,K]` u8.
    pub streams: *const c_void,
    /// 행별 스케일 `s_row[N]` (FP32, mmap 제로카피).
    pub s_row: *const f32,
    /// 출력 부호 `out_signs` (`ceil(N/32)` u32, 비트 1 = -1).
    pub out_signs: *const u32,
    /// `down` 입력 부호 `sign_in` (`ceil(K/32)` u32); gate_up에서는 미사용(`null` 가능).
    pub sign_in: *const u32,
}

// 호출자가 유효 수명/포인터를 보장하는 C ABI 설명자(제로카피 mmap/핀 메모리)라 스레드 간 공유를 허용한다.
unsafe impl Send for Hy41Avx2Tensor {}
unsafe impl Sync for Hy41Avx2Tensor {}

impl Hy41Avx2Tensor {
    /// FITQ 2.0 packed(`0..=14`) 또는 `plain8`(`15`) 텐서 설명자 생성.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        code_id: u32,
        n: u32,
        k: u32,
        unit: f32,
        streams: *const c_void,
        s_row: *const f32,
        out_signs: *const u32,
        sign_in: *const u32,
    ) -> Self {
        Self {
            code_id,
            n,
            k,
            unit,
            streams,
            s_row,
            out_signs,
            sign_in,
        }
    }

    /// Hy4.1 전문가 투영 계약(`N/K` 배수, code 범위, 필수 포인터)을 검증한다.
    pub fn validate(&self, label: &str) -> Result<(), String> {
        if self.code_id > 15 {
            return Err(format!("{label}: code_id {} 범위 초과(0..=15)", self.code_id));
        }
        if self.n == 0 || self.n % 16 != 0 {
            return Err(format!("{label}: n={}가 16의 양의 배수가 아님", self.n));
        }
        if self.k == 0 || self.k % 128 != 0 {
            return Err(format!("{label}: k={}가 128의 양의 배수가 아님", self.k));
        }
        if self.streams.is_null() {
            return Err(format!("{label}: streams 포인터가 null"));
        }
        if self.s_row.is_null() {
            return Err(format!("{label}: s_row 포인터가 null"));
        }
        if self.out_signs.is_null() {
            return Err(format!("{label}: out_signs 포인터가 null"));
        }
        Ok(())
    }
}

extern "C" {
    /// `m`(1..=8) 토큰 배치에 필요한 스크래치 바이트 수.
    pub fn hy41_avx2_scratch_bytes(m: i32) -> usize;
    /// FITQ 2.0 타일 1개(256 q)를 `fitq2_sm86.cuh` `tile_row<C>`/`load_row_t` 바이트 그대로 디코드한다.
    pub fn hy41_avx2_decode_tile(code_id: u32, words: *const u32, out: *mut u8);
    /// 단일 전문가 전체 파이프라인(gate_up → mid → down → router weight 기록).
    pub fn hy41_avx2_run_expert_batch(
        gate_up: *const Hy41Avx2Tensor,
        down: *const Hy41Avx2Tensor,
        x_i8: *const i8,
        scale_a: *const f32,
        sum_a: *const i32,
        m_tokens: i32,
        router_w: *const f32,
        y_exp: *mut f32,
        scratch: *mut c_void,
    );
}

/// CPU 스크래치 바이트 수(안전 래퍼).
pub fn scratch_bytes(m: usize) -> usize {
    let mm = m.clamp(1, HY41_MAX_M) as i32;
    unsafe { hy41_avx2_scratch_bytes(mm) }
}

/// Fitq2 2.0 타일 디코드 안전 래퍼(참조: `kernels/sm86/fitq2_sm86.cuh`).
pub fn decode_tile(code_id: u32, words: &[u32]) -> Result<[u8; 256], String> {
    if code_id > 15 {
        return Err(format!("decode_tile: code_id {code_id} 범위 초과"));
    }
    if words.is_empty() {
        return Err("decode_tile: words 비어 있음".into());
    }
    let mut out = [0u8; 256];
    unsafe {
        hy41_avx2_decode_tile(code_id, words.as_ptr(), out.as_mut_ptr());
    }
    Ok(out)
}

/// 단일 전문가 배치를 동기 실행하는 안전 래퍼(테스트/단건 검증용).
#[allow(clippy::too_many_arguments)]
pub fn run_expert_batch(
    gate_up: &Hy41Avx2Tensor,
    down: &Hy41Avx2Tensor,
    x_i8: &[i8],
    scale_a: &[f32],
    sum_a: &[i32],
    m_tokens: usize,
    router_w: &[f32],
    y_exp: &mut [f32],
    scratch: &mut [u8],
) -> Result<(), String> {
    if !(1..=HY41_MAX_M).contains(&m_tokens) {
        return Err(format!("run_expert_batch: m_tokens {m_tokens} 범위 초과(1..=8)"));
    }
    gate_up.validate("gate_up")?;
    down.validate("down")?;
    if gate_up.n as usize != HY41_HIDDEN || gate_up.k as usize != HY41_INTER {
        return Err(format!(
            "run_expert_batch: gate_up shape [{},{}] != [{HY41_HIDDEN},{HY41_INTER}]",
            gate_up.n, gate_up.k
        ));
    }
    if down.n as usize != HY41_INTER || down.k as usize != HY41_INTER {
        return Err(format!(
            "run_expert_batch: down shape [{},{}] != [{HY41_INTER},{HY41_INTER}]",
            down.n, down.k
        ));
    }
    if x_i8.len() != m_tokens * HY41_INTER {
        return Err(format!("run_expert_batch: x_i8 길이 {} != {}", x_i8.len(), m_tokens * HY41_INTER));
    }
    if scale_a.len() != m_tokens * HY41_A8_BLOCKS || sum_a.len() != m_tokens * HY41_A8_BLOCKS {
        return Err("run_expert_batch: scale_a/sum_a 길이 불일치".into());
    }
    if router_w.len() < m_tokens {
        return Err(format!("run_expert_batch: router_w 길이 {} < {m_tokens}", router_w.len()));
    }
    if y_exp.len() != m_tokens * HY41_INTER {
        return Err(format!("run_expert_batch: y_exp 길이 {} != {}", y_exp.len(), m_tokens * HY41_INTER));
    }
    let need = scratch_bytes(m_tokens);
    if scratch.len() < need {
        return Err(format!("run_expert_batch: scratch {}B < 필요 {need}B", scratch.len()));
    }
    unsafe {
        hy41_avx2_run_expert_batch(
            gate_up,
            down,
            x_i8.as_ptr(),
            scale_a.as_ptr(),
            sum_a.as_ptr(),
            m_tokens as i32,
            router_w.as_ptr(),
            y_exp.as_mut_ptr(),
            scratch.as_mut_ptr() as *mut c_void,
        );
    }
    Ok(())
}

/// 전문가 1개 = `gate_up` + `down` 가중치 + 토큰별 라우터 가중치(공유배치).
#[derive(Clone, Copy, Debug)]
pub struct ColdExpertJob {
    /// `gate_up[3072,1536]` (shared `sign_in`은 GPU가 입력 회전 시 적용).
    pub gate_up: Hy41Avx2Tensor,
    /// `down[1536,1536]` (`sign_in`/`out_signs`는 전문가별).
    pub down: Hy41Avx2Tensor,
    /// 토큰별 라우터 가중치(비활성 토큰은 0.0).
    pub router_w: [f32; HY41_MAX_M],
}

unsafe impl Send for ColdExpertJob {}
unsafe impl Sync for ColdExpertJob {}

impl ColdExpertJob {
    /// 라우터 가중치 0으로 초기화된 전문가 잡 생성.
    pub fn new(gate_up: Hy41Avx2Tensor, down: Hy41Avx2Tensor) -> Self {
        Self {
            gate_up,
            down,
            router_w: [0.0f32; HY41_MAX_M],
        }
    }

    /// 토큰별 라우터 가중치 설정.
    pub fn with_weights(mut self, weights: &[f32]) -> Self {
        self.router_w[..weights.len().min(HY41_MAX_M)]
            .copy_from_slice(&weights[..weights.len().min(HY41_MAX_M)]);
        self
    }
}

/// 1개 층의 Cold 미스 전문가 배치 요청(배치 내 모든 전문가가 동일 `M` 토큰 공유).
pub struct ColdBatchRequest<'a> {
    /// 토큰 수 `1..=8`.
    pub m_tokens: usize,
    /// Cold 전문가 목록(호출자가 소유, 완료까지 유지).
    pub experts: &'a [ColdExpertJob],
    /// 공용 A8 입력 `[M, 1536]` int8 (GPU가 1회 회전·양자화).
    pub x_i8: &'a [i8],
    /// A8 블록 스케일 `[M, 12]` FP32.
    pub scale_a: &'a [f32],
    /// A8 블록 합 `[M, 12]` int32.
    pub sum_a: &'a [i32],
    /// 합산 출력 `[M, 1536]` FP32 (전문가 기여 합).
    pub y_out: &'a mut [f32],
}

/// 풀 실행 1회 통계.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hy41PoolStats {
    /// 배치 제출~완료까지 wall time(ns).
    pub wall_ns: u64,
    /// Doorbell 세대 증가~첫 워커 깨어남 지연(ns).
    pub wakeup_ns: u64,
    /// 워커 스레드 수.
    pub n_threads: usize,
    /// 처리한 전문가 수.
    pub n_experts: usize,
}

/// GPU Pinned Doorbell 공유 슬롯 레이아웃(64B 정렬, 128B).
///
/// GPU(또는 다른 디바이스)가 슬롯을 채우고 `seq`를 Release로 올리면 CPU가 관찰 후
/// `cold_ids`/`cold_weights`로 Cold 전문가 배치를 실행하고 `done_seq`로 응답한다.
/// 포인터 필드는 Pinned Host 주소를 `u64`로 표현한다.
#[repr(C, align(64))]
pub struct Hy41DoorbellSlot {
    /// 요청 세대 번호(monotonic; GPU가 마지막에 Release 증가).
    pub seq: AtomicU32,
    /// 층 인덱스 `0..41`.
    pub layer_id: AtomicU32,
    /// 토큰 수 `1..=8`.
    pub m_tokens: AtomicU32,
    /// Cold 전문가 수.
    pub n_cold: AtomicU32,
    /// `x_i8[M,1536]` Pinned 주소.
    pub x_i8: AtomicU64,
    /// `scale_a[M,12]` Pinned 주소.
    pub scale_a: AtomicU64,
    /// `sum_a[M,12]` Pinned 주소.
    pub sum_a: AtomicU64,
    /// `cold_ids[n_cold]`(u32) 주소.
    pub cold_ids: AtomicU64,
    /// `cold_weights[n_cold][M]`(f32) 주소.
    pub cold_weights: AtomicU64,
    /// CPU 완료 세대 번호(처리 후 Release 기록).
    pub done_seq: AtomicU32,
    reserved0: u32,
    /// `y_out[M,1536]` 합산 출력 Pinned 주소.
    pub y_out: AtomicU64,
    _reserved: [u8; 48],
}

impl Hy41DoorbellSlot {
    /// 0으로 초기화된 슬롯 생성(64B 정렬).
    pub fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            layer_id: AtomicU32::new(0),
            m_tokens: AtomicU32::new(0),
            n_cold: AtomicU32::new(0),
            x_i8: AtomicU64::new(0),
            scale_a: AtomicU64::new(0),
            sum_a: AtomicU64::new(0),
            cold_ids: AtomicU64::new(0),
            cold_weights: AtomicU64::new(0),
            done_seq: AtomicU32::new(0),
            reserved0: 0,
            y_out: AtomicU64::new(0),
            _reserved: [0u8; 48],
        }
    }

    /// 슬롯 메타데이터를 기록하고 `seq`를 Release로 올려 Doorbell을 울린다.
    #[allow(clippy::too_many_arguments)]
    pub fn publish(
        &self,
        seq: u32,
        layer_id: u32,
        m_tokens: u32,
        n_cold: u32,
        x_i8: u64,
        scale_a: u64,
        sum_a: u64,
        cold_ids: u64,
        cold_weights: u64,
        y_out: u64,
    ) {
        self.layer_id.store(layer_id, Ordering::Relaxed);
        self.m_tokens.store(m_tokens, Ordering::Relaxed);
        self.n_cold.store(n_cold, Ordering::Relaxed);
        self.x_i8.store(x_i8, Ordering::Relaxed);
        self.scale_a.store(scale_a, Ordering::Relaxed);
        self.sum_a.store(sum_a, Ordering::Relaxed);
        self.cold_ids.store(cold_ids, Ordering::Relaxed);
        self.cold_weights.store(cold_weights, Ordering::Relaxed);
        self.y_out.store(y_out, Ordering::Relaxed);
        self.seq.store(seq, Ordering::Release);
    }

    /// 특정 세대 완료까지 스핀 대기(성공 시 `true`).
    pub fn wait_done(&self, seq: u32) -> bool {
        let mut spins = 0u32;
        loop {
            if self.done_seq.load(Ordering::Acquire) == seq {
                return true;
            }
            spins = spins.wrapping_add(1);
            if spins < 1_000_000 {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }
}

impl Default for Hy41DoorbellSlot {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Lock-Free 전문가-단위 스레드풀
// ---------------------------------------------------------------------------

struct ThreadBuf {
    scratch: Vec<u8>,
    acc: Vec<f32>,
    tmp: Vec<f32>,
}

/// `UnsafeCell<ThreadBuf>`는 tid별 단일 소유자(워커)만 쓰고, 완료 후 최종 합산 스레드만 읽는다.
struct ThreadSlot(UnsafeCell<ThreadBuf>);
unsafe impl Sync for ThreadSlot {}
unsafe impl Send for ThreadSlot {}

struct JobDesc {
    m: usize,
    len: usize,
    n_experts: usize,
    x_i8: *const i8,
    scale_a: *const f32,
    sum_a: *const i32,
    experts: *const ColdExpertJob,
    y_out: *mut f32,
    submit_instant: Instant,
    first_wake: AtomicU32,
    wake_ns: AtomicU64,
}

unsafe impl Send for JobDesc {}
unsafe impl Sync for JobDesc {}

struct Shared {
    n_threads: usize,
    generation: AtomicU32,
    done_generation: AtomicU32,
    job: AtomicPtr<JobDesc>,
    next_expert: AtomicUsize,
    threads_done: AtomicUsize,
    active_mask: AtomicUsize,
    parked: AtomicUsize,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
    shutdown: AtomicU32,
    slots: Vec<ThreadSlot>,
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// 물리 코어 수 추정(Linux `/proc/cpuinfo`의 `(physical id, core id)` 고유 쌍).
fn physical_core_count() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let mut set: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut phys: Option<u32> = None;
        let mut core: Option<u32> = None;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("physical id") {
                phys = rest
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<u32>().ok());
            } else if let Some(rest) = line.strip_prefix("core id") {
                core = rest
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<u32>().ok());
            } else if line.trim().is_empty() {
                if let (Some(p), Some(c)) = (phys, core) {
                    set.insert((p, c));
                }
                phys = None;
                core = None;
            }
        }
        if let (Some(p), Some(c)) = (phys, core) {
            set.insert((p, c));
        }
        if !set.is_empty() {
            return Some(set.len());
        }
    }
    None
}

/// 기본 스레드 수: `DS_HY41_CPU_THREADS` 우선, 없으면 `min(물리코어, 12)`.
pub fn default_thread_count() -> usize {
    if let Ok(raw) = std::env::var("DS_HY41_CPU_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n >= 1 {
                return n.min(64);
            }
        }
    }
    let phys = physical_core_count().unwrap_or_else(|| {
        thread::available_parallelism()
            .map(|n| (n.get() / 2).max(1))
            .unwrap_or(1)
    });
    phys.min(HY41_MAX_DEFAULT_THREADS)
}

/// 물리 12코어 전용 Lock-Free 전문가-단위 스레드풀.
pub struct Hy41CpuExpertPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Hy41CpuExpertPool {
    /// 기본 스레드 수(`DS_HY41_CPU_THREADS` 또는 `min(물리코어, 12)`)로 풀 생성.
    pub fn new() -> Result<Self, String> {
        Self::with_threads(default_thread_count())
    }

    /// 지정한 스레드 수로 풀 생성.
    pub fn with_threads(n_threads: usize) -> Result<Self, String> {
        if n_threads == 0 || n_threads > 64 {
            return Err(format!("Hy41CpuExpertPool: thread 수 {n_threads} 부적합"));
        }
        if !(is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c"))
        {
            return Err("Hy41CpuExpertPool: CPU가 AVX2/FMA/F16C를 지원하지 않음".into());
        }
        let need_scratch = scratch_bytes(HY41_MAX_M);
        let acc_len = HY41_MAX_M * HY41_INTER;
        let mut slots = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            slots.push(ThreadSlot(UnsafeCell::new(ThreadBuf {
                scratch: vec![0u8; need_scratch],
                acc: vec![0.0f32; acc_len],
                tmp: vec![0.0f32; acc_len],
            })));
        }
        let shared = Arc::new(Shared {
            n_threads,
            generation: AtomicU32::new(0),
            done_generation: AtomicU32::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            next_expert: AtomicUsize::new(0),
            threads_done: AtomicUsize::new(0),
            active_mask: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            shutdown: AtomicU32::new(0),
            slots,
        });
        let spin_limit: u32 = 20_000;
        let mut workers = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let sh = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("hy41-cpu-{tid}"))
                .spawn(move || worker_main(sh, tid, spin_limit))
                .map_err(|e| format!("Hy41CpuExpertPool: 워커 {tid} 생성 실패: {e}"))?;
            workers.push(handle);
        }
        Ok(Self { shared, workers })
    }

    /// 실제 생성된 워커 스레드 수.
    pub fn num_threads(&self) -> usize {
        self.shared.n_threads
    }

    /// 1개 층의 Cold 전문가 배치를 제출하고 완료까지 대기한다.
    pub fn run_batch(&self, req: &mut ColdBatchRequest<'_>) -> Result<Hy41PoolStats, String> {
        let m = req.m_tokens;
        if !(1..=HY41_MAX_M).contains(&m) {
            return Err(format!("run_batch: m_tokens {m} 범위 초과(1..=8)"));
        }
        if req.x_i8.len() != m * HY41_INTER {
            return Err(format!("run_batch: x_i8 길이 {} != {}", req.x_i8.len(), m * HY41_INTER));
        }
        if req.scale_a.len() != m * HY41_A8_BLOCKS || req.sum_a.len() != m * HY41_A8_BLOCKS {
            return Err("run_batch: scale_a/sum_a 길이 불일치".into());
        }
        if req.y_out.len() != m * HY41_INTER {
            return Err(format!(
                "run_batch: y_out 길이 {} != {}",
                req.y_out.len(),
                m * HY41_INTER
            ));
        }
        for (i, ex) in req.experts.iter().enumerate() {
            ex.gate_up.validate(&format!("experts[{i}].gate_up"))?;
            ex.down.validate(&format!("experts[{i}].down"))?;
            if ex.gate_up.n as usize != HY41_HIDDEN || ex.gate_up.k as usize != HY41_INTER {
                return Err(format!(
                    "run_batch: experts[{i}].gate_up shape [{},{}] 오류",
                    ex.gate_up.n, ex.gate_up.k
                ));
            }
            if ex.down.n as usize != HY41_INTER || ex.down.k as usize != HY41_INTER {
                return Err(format!(
                    "run_batch: experts[{i}].down shape [{},{}] 오류",
                    ex.down.n, ex.down.k
                ));
            }
        }
        if req.experts.is_empty() {
            req.y_out.fill(0.0);
            return Ok(Hy41PoolStats {
                wall_ns: 0,
                wakeup_ns: 0,
                n_threads: self.shared.n_threads,
                n_experts: 0,
            });
        }

        // 이전 세대 완료 상태에서 카운터 초기화(워커는 generation 변경 전까지 작업 상태를 읽지 않음).
        self.shared.next_expert.store(0, Ordering::SeqCst);
        self.shared.threads_done.store(0, Ordering::SeqCst);
        self.shared.active_mask.store(0, Ordering::SeqCst);

        let len = m * HY41_INTER;
        let job = JobDesc {
            m,
            len,
            n_experts: req.experts.len(),
            x_i8: req.x_i8.as_ptr(),
            scale_a: req.scale_a.as_ptr(),
            sum_a: req.sum_a.as_ptr(),
            experts: req.experts.as_ptr(),
            y_out: req.y_out.as_mut_ptr(),
            submit_instant: Instant::now(),
            first_wake: AtomicU32::new(0),
            wake_ns: AtomicU64::new(0),
        };
        let job_ptr = &job as *const JobDesc as *mut JobDesc;
        self.shared.job.store(job_ptr, Ordering::Release);
        let t0 = Instant::now();
        let gen = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;

        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.wake_lock.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }

        let mut spins: u64 = 0;
        while self.shared.done_generation.load(Ordering::Acquire) != gen {
            if spins < 2_000_000 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        let wall_ns = t0.elapsed().as_nanos() as u64;
        let wakeup_ns = job.wake_ns.load(Ordering::Relaxed);
        Ok(Hy41PoolStats {
            wall_ns,
            wakeup_ns,
            n_threads: self.shared.n_threads,
            n_experts: req.experts.len(),
        })
    }
}

impl Drop for Hy41CpuExpertPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(1, Ordering::SeqCst);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        {
            let _guard = self.shared.wake_lock.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_main(shared: Arc<Shared>, tid: usize, spin_limit: u32) {
    let mut last_gen: u32 = 0;
    loop {
        let mut spin: u32 = 0;
        let gen = loop {
            if shared.shutdown.load(Ordering::Acquire) != 0 {
                return;
            }
            let cur = shared.generation.load(Ordering::Acquire);
            if cur != last_gen {
                break cur;
            }
            if spin < spin_limit {
                spin += 1;
                std::hint::spin_loop();
                continue;
            }
            // 유휴 시 condvar park(<10ms wait_timeout으로 shutdown 안전 확보).
            shared.parked.fetch_add(1, Ordering::SeqCst);
            let guard = shared.wake_lock.lock().unwrap();
            let cur2 = shared.generation.load(Ordering::Acquire);
            if cur2 == last_gen {
                let _ = shared
                    .wake_cv
                    .wait_timeout(guard, Duration::from_millis(10))
                    .unwrap();
            }
            shared.parked.fetch_sub(1, Ordering::SeqCst);
            spin = 0;
        };
        if shared.shutdown.load(Ordering::Acquire) != 0 {
            return;
        }
        last_gen = gen;
        let job_ptr = shared.job.load(Ordering::Acquire);
        if job_ptr.is_null() {
            continue;
        }
        let job = unsafe { &*job_ptr };
        if job
            .first_wake
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let ns = job.submit_instant.elapsed().as_nanos() as u64;
            job.wake_ns.store(ns, Ordering::Relaxed);
        }

        let mut touched = false;
        loop {
            let idx = shared.next_expert.fetch_add(1, Ordering::AcqRel);
            if idx >= job.n_experts {
                break;
            }
            let slot = unsafe { &mut *shared.slots[tid].0.get() };
            if !touched {
                slot.acc[..job.len].fill(0.0);
                touched = true;
                shared.active_mask.fetch_or(1usize << tid, Ordering::AcqRel);
            }
            let ex = unsafe { &*job.experts.add(idx) };
            unsafe {
                hy41_avx2_run_expert_batch(
                    &ex.gate_up,
                    &ex.down,
                    job.x_i8,
                    job.scale_a,
                    job.sum_a,
                    job.m as i32,
                    ex.router_w.as_ptr(),
                    slot.tmp.as_mut_ptr(),
                    slot.scratch.as_mut_ptr() as *mut c_void,
                );
            }
            for i in 0..job.len {
                slot.acc[i] += slot.tmp[i];
            }
        }

        let done = shared.threads_done.fetch_add(1, Ordering::AcqRel) + 1;
        if done == shared.n_threads {
            let mask = shared.active_mask.swap(0, Ordering::AcqRel);
            let y = unsafe { std::slice::from_raw_parts_mut(job.y_out, job.len) };
            y.fill(0.0);
            let mut mm = mask;
            while mm != 0 {
                let bit = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                let slot = unsafe { &*shared.slots[bit].0.get() };
                for i in 0..job.len {
                    y[i] += slot.acc[i];
                }
            }
            shared.done_generation.store(gen, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_bytes_grows_with_m() {
        let a = scratch_bytes(1);
        let b = scratch_bytes(8);
        assert!(a > 0);
        assert!(b > a);
    }

    #[test]
    fn decode_plain8_xors_0x80() {
        let mut raw = [0u8; 256];
        for (i, v) in raw.iter_mut().enumerate() {
            *v = (i as u8).wrapping_mul(3).wrapping_add(7);
        }
        let mut words = [0u32; 64];
        for i in 0..64 {
            words[i] = u32::from_le_bytes([
                raw[4 * i],
                raw[4 * i + 1],
                raw[4 * i + 2],
                raw[4 * i + 3],
            ]);
        }
        let out = decode_tile(15, &words).unwrap();
        for i in 0..256 {
            assert_eq!(out[i], raw[i] ^ 0x80);
        }
    }

    #[test]
    fn doorbell_publish_and_wait() {
        let slot = Arc::new(Hy41DoorbellSlot::new());
        let s2 = Arc::clone(&slot);
        let h = thread::spawn(move || {
            while s2.seq.load(Ordering::Acquire) != 7 {
                std::hint::spin_loop();
            }
            assert_eq!(s2.layer_id.load(Ordering::Relaxed), 3);
            assert_eq!(s2.n_cold.load(Ordering::Relaxed), 4);
            s2.done_seq.store(7, Ordering::Release);
        });
        slot.publish(7, 3, 8, 4, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000);
        assert!(slot.wait_done(7));
        h.join().unwrap();
    }

    #[test]
    fn pool_empty_batch_zeroes_output() {
        let pool = match Hy41CpuExpertPool::with_threads(2) {
            Ok(p) => p,
            Err(_) => return, // AVX2 없는 환경 스킵
        };
        let x = [0i8; HY41_INTER];
        let sc = [0.0f32; HY41_A8_BLOCKS];
        let sm = [0i32; HY41_A8_BLOCKS];
        let mut y = [1.0f32; HY41_INTER];
        let mut req = ColdBatchRequest {
            m_tokens: 1,
            experts: &[],
            x_i8: &x,
            scale_a: &sc,
            sum_a: &sm,
            y_out: &mut y,
        };
        let st = pool.run_batch(&mut req).unwrap();
        assert_eq!(st.n_experts, 0);
        assert!(y.iter().all(|v| *v == 0.0));
    }
}
