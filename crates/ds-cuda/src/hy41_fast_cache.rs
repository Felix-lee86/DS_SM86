//! Hy4.1 호스트 RAM 계층 — CPU 고속 포맷 예산제 슬랩 + 저-RAM Tier 2 NVMe `O_DIRECT` 저장소.
//!
//! - [`FastSlab`]: FITQ2 Miss 전문가를 Q6_0/Q5_0 g32(`hy41_avx2.c` code 16/17)로 1회 변환해
//!   고정 예산(`HY41_CPU_FAST_GIB`) 익명 슬랩에 상주시킨다. 부팅 시 히트맵 차상위 Warm 선변환
//!   (12코어 병렬) + 실행 중 Lazy On-First-Miss(백그라운드 1스레드). 슬랩이 차면 신규 등록만 멈춘다
//!   (교체 0 = 오버헤드 0).
//! - [`Tier2Store`]: RAM 예산이 MoE 샤드 전량 + 16 GiB에 못 미치면 프리폴트를 끄고, 히트맵 상위
//!   Warm 전문가만 RAM(예산 내)에 두며 나머지 Cold Tail은 `O_DIRECT` 4 KiB 정렬 `pread`로 읽는다
//!   (페이지캐시 오염 0 B, 스왑·OOM 0).
//! - [`RamPolicy`]: `HY41_RAM_BUDGET_GIB=auto|<GiB>` 결정 규칙.

use crate::hy41_cpu_avx2::*;
use crate::hy41_expert_cache::{Expert, Projection};
use ds_core::fitq2_pack::{meminfo_bytes, Fitq2DirectReader, DIRECT_ALIGN};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;

/// (층, 전문가) 키.
pub type Key = (u16, u16);
type Result<T> = std::result::Result<T, String>;

const GIB: u64 = 1 << 30;
/// OS·타 프로세스용 여유 RAM.
pub const RAM_RESERVE: u64 = 16 * GIB;
/// `auto` 고속 슬랩 판정 후 남길 실여유(예산 추정은 모델 상주 페이지 제외, 선변환 가드는 `MemFree` 기준).
pub const FAST_RESERVE: u64 = 12 * GIB;

fn env(k: &str) -> Option<String> {
    std::env::var(k).ok().map(|v| v.trim().to_ascii_lowercase()).filter(|v| !v.is_empty())
}

// ---------------------------------------------------------------------------
// 익명 매핑
// ---------------------------------------------------------------------------

/// `MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE` 영역: 첫 쓰기 페이지만 RSS로 커밋되고 4 KiB 정렬이다.
pub struct AnonRegion {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for AnonRegion {}
unsafe impl Sync for AnonRegion {}

extern "C" {
    // qwen4_weights.rs 선언과 동일 시그니처(clashing_extern_declarations 경고 방지).
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
}

/// FITQ2 스트림 바이트 수(`[K/16, N/16, W]` u32).
fn streams_len(t: &Hy41Avx2Tensor) -> usize {
    ds_core::fitq2_pack::FqCode::from_code_id(t.code_id)
        .map_or(0, |c| (t.n as usize / 16) * (t.k as usize / 16) * c.words_per_tile() * 4)
}

/// 슬랩으로 옮긴 전문가의 FITQ2 스트림 페이지를 회수한다(`MADV_PAGEOUT`, 페이지 내부 구간만 →
/// 이웃 전문가 공유 경계 페이지는 유지). 전문가당 RAM 사본을 1개로 만들어 슬랩 순비용을
/// 5.5 → ~2 MiB/exp로 줄인다. 회수된 스트림은 CPU 고정(버스·승격 제외) 전문가만이라 재접근이 없다.
fn release_streams(t: &Hy41Avx2Tensor) {
    let p = t.streams as usize;
    let a = p.div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
    let b = (p + streams_len(t)) & !(DIRECT_ALIGN - 1);
    if b > a {
        // MADV_PAGEOUT(21): 깨끗한 파일 페이지는 즉시 페이지캐시에서 내려간다.
        unsafe { madvise(a as *mut u8, b - a, 21) };
    }
}

impl AnonRegion {
    pub fn new(len: usize) -> Result<Self> {
        let len = len.max(DIRECT_ALIGN).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        // PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE
        let p = unsafe { mmap(std::ptr::null_mut(), len, 3, 0x02 | 0x20 | 0x4000, -1, 0) };
        if p as isize == -1 {
            return Err(format!("익명 mmap {len} B 실패"));
        }
        if len >= 2 << 20 && std::env::var("HY41_SLAB_HUGEPAGE").ok().as_deref() == Some("1") {
            // 14 = MADV_HUGEPAGE: 4 KiB anon 슬랩의 TLB/프리페치 손실 A/B용(기본 off).
            unsafe { madvise(p, len, 14) };
        }
        Ok(Self { ptr: p, len })
    }
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for AnonRegion {
    fn drop(&mut self) {
        unsafe { munmap(self.ptr, self.len) };
    }
}

// ---------------------------------------------------------------------------
// RAM 정책
// ---------------------------------------------------------------------------

/// 전문가 샤드 RAM 정책.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamPolicy {
    /// 전 샤드 RAM 상주(`MADV_POPULATE_READ`, 기존 경로·성능 그대로).
    Full,
    /// RAM 예산(바이트): 프리폴트 끔 + Warm RAM + Cold Tail `O_DIRECT`.
    Budget(u64),
}

impl RamPolicy {
    /// `HY41_RAM_BUDGET_GIB=auto|<GiB>`(기본 auto). auto: `MemAvailable ≥ 샤드 + 16 GiB`면 Full,
    /// 아니면 `MemAvailable - 16 GiB`(최소 2 GiB). 숫자: 샤드 전량 이상이면 Full, 아니면 그 예산.
    pub fn from_env(shard_bytes: u64) -> Self {
        let avail = meminfo_bytes("MemAvailable").unwrap_or(u64::MAX);
        Self::decide(env("HY41_RAM_BUDGET_GIB").as_deref(), shard_bytes, avail)
    }

    pub fn decide(raw: Option<&str>, shard_bytes: u64, avail: u64) -> Self {
        match raw.and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0) {
            Some(gib) => {
                let b = (gib * GIB as f64) as u64;
                if b >= shard_bytes {
                    Self::Full
                } else {
                    Self::Budget(b)
                }
            }
            None if avail >= shard_bytes.saturating_add(RAM_RESERVE) => Self::Full,
            None => Self::Budget(avail.saturating_sub(RAM_RESERVE).max(2 * GIB)),
        }
    }
}

// ---------------------------------------------------------------------------
// CPU 고속 포맷 슬랩
// ---------------------------------------------------------------------------

/// CPU 고속 포맷.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastFmt {
    Off,
    Q6,
    Q5,
    Q4,
}

impl FastFmt {
    pub fn code(self) -> Option<u32> {
        match self {
            Self::Off => None,
            Self::Q6 => Some(HY41_CODE_Q6G32),
            Self::Q5 => Some(HY41_CODE_Q5G32),
            Self::Q4 => Some(HY41_CODE_Q4G32),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Q6 => "q6",
            Self::Q5 => "q5",
            Self::Q4 => "q4",
        }
    }
}

/// `HY41_CPU_FAST_FMT=off|q6|q5|q4|auto`(기본 auto) + `HY41_CPU_FAST_GIB` → (포맷, 슬랩 바이트).
/// `keep`: 반드시 RAM에 남아야 하는 전문가 샤드 페이지 바이트. `MemAvailable`은 이 페이지를 회수
/// 가능 캐시로 포함하므로 정확히 한 번 빼야 실여유(`free`)가 된다(비전문가 샤드는 GPU 업로드 후
/// 불필요라 `keep`에서 제외). `stream`: 슬랩 전문가 1개 변환 시 회수되는 원본 스트림 바이트
/// (회수 없으면 0). `max_slots`: 슬랩 후보 전문가 수(이보다 큰 슬랩은 무의미).
pub fn fast_config(keep: u64, stream: f64, max_slots: usize) -> (FastFmt, u64) {
    let avail = meminfo_bytes("MemAvailable").unwrap_or(0);
    fast_config_decide(
        env("HY41_CPU_FAST_FMT").as_deref(),
        env("HY41_CPU_FAST_GIB").and_then(|v| v.parse::<f64>().ok()),
        avail.saturating_sub(keep),
        stream,
        max_slots,
    )
}

/// 순증 비율 `net = 1 - stream/slot(fmt)`(선택 포맷의 실제 슬롯 크기). auto: 실여유 ≥ 16 GiB면 q6,
/// 예산 = min(후보 전량, (실여유 - 12 GiB)/net). 명시 GiB는 (실여유 - 2 GiB)/net 상한(OOM 방지).
pub fn fast_config_decide(fmt: Option<&str>, gib: Option<f64>, free: u64, stream: f64, max_slots: usize) -> (FastFmt, u64) {
    let fmt = match fmt.unwrap_or("auto") {
        "off" | "0" => return (FastFmt::Off, 0),
        "q6" => FastFmt::Q6,
        "q5" => FastFmt::Q5,
        "q4" => FastFmt::Q4,
        _ if free >= RAM_RESERVE => FastFmt::Q6,
        _ => return (FastFmt::Off, 0),
    };
    let slot = fast_expert_bytes(fmt.code().unwrap_or(0)).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
    let net = (1.0 - stream.max(0.0) / slot as f64).clamp(0.1, 1.0);
    let scale = |b: u64| (b as f64 / net) as u64;
    let auto = scale(free.saturating_sub(FAST_RESERVE)).min((max_slots * slot) as u64);
    let bytes = gib
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map_or(auto, |g| (g * GIB as f64) as u64)
        .min(scale(free.saturating_sub(2 * GIB)));
    if bytes < slot as u64 {
        return (FastFmt::Off, 0);
    }
    (fmt, bytes)
}

struct ConvJob {
    key: Key,
    slot: usize,
    gu: Hy41Avx2Tensor,
    dn: Hy41Avx2Tensor,
    release: bool,
}

/// 슬랩 통계.
#[derive(Clone, Copy, Debug, Default)]
pub struct FastStats {
    /// 고속 포맷으로 실행된 CPU 전문가 수.
    pub hits: u64,
    /// 부팅 선변환 / Lazy 변환 완료 / 큐 포화로 버린 요청 수.
    pub prewarmed: u64,
    pub lazy_done: u64,
    pub dropped: u64,
    /// 변환 그룹 중 손실(반올림 폴백) 그룹 수와 전체 그룹 수.
    pub lossy_groups: u64,
    pub total_groups: u64,
    /// 부팅 선변환 소요(ns).
    pub prewarm_ns: u64,
}

/// Q6_0/Q5_0 고정 슬롯 예산 슬랩(교체 없음).
pub struct FastSlab {
    pub fmt: FastFmt,
    code: u32,
    slot_len: usize,
    gu_len: usize,
    cap: usize,
    region: Arc<AnonRegion>,
    ready: HashMap<Key, usize>,
    pending: HashSet<Key>,
    next: usize,
    tx: Option<SyncSender<ConvJob>>,
    rx: Receiver<(Key, usize, u64)>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    /// 변환 후 원본 FITQ2 스트림 페이지 회수(전량 RAM 모드 기본 켬, `HY41_CPU_FAST_RELEASE=0`이면 끔).
    release: bool,
    pub stats: FastStats,
}

/// 전문가 1개를 `dst`(slot_len)로 변환. 반환: 손실 그룹 수.
unsafe fn convert_expert(code: u32, gu_len: usize, gu: &Hy41Avx2Tensor, dn: &Hy41Avx2Tensor, dst: *mut u8) -> u64 {
    let total = fast_expert_bytes(code);
    let out = unsafe { std::slice::from_raw_parts_mut(dst, total) };
    let (a, b) = out.split_at_mut(gu_len);
    let l1 = unsafe { fast_convert(gu, code, a) }.unwrap_or(0);
    let l2 = unsafe { fast_convert(dn, code, b) }.unwrap_or(0);
    l1 + l2
}

const GROUPS_PER_EXPERT: u64 = ((HY41_HIDDEN + HY41_INTER) * HY41_INTER / 32) as u64;

impl FastSlab {
    /// `bytes` 예산 슬랩 생성(포맷 off 또는 슬롯 0개면 `None`). Lazy 변환 스레드 1개를 띄운다.
    pub fn new(fmt: FastFmt, bytes: u64) -> Result<Option<Self>> {
        let Some(code) = fmt.code() else {
            return Ok(None);
        };
        let slot_len = fast_expert_bytes(code).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        let cap = (bytes as usize) / slot_len;
        if cap == 0 {
            return Ok(None);
        }
        let region = Arc::new(AnonRegion::new(cap * slot_len)?);
        let gu_len = fast_row_bytes(code, HY41_INTER) * HY41_HIDDEN;
        let (tx, jobs) = sync_channel::<ConvJob>(64);
        let (done_tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (reg, st) = (Arc::clone(&region), Arc::clone(&stop));
        let worker = std::thread::Builder::new()
            .name("hy41-fastconv".into())
            .spawn(move || {
                for j in jobs {
                    if st.load(Ordering::Acquire) {
                        continue;
                    }
                    let dst = unsafe { reg.ptr().add(j.slot * slot_len) };
                    let lossy = unsafe { convert_expert(code, gu_len, &j.gu, &j.dn, dst) };
                    if j.release {
                        release_streams(&j.gu);
                        release_streams(&j.dn);
                    }
                    if done_tx.send((j.key, j.slot, lossy)).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("hy41-fastconv 스레드 생성 실패: {e}"))?;
        Ok(Some(Self {
            fmt,
            code,
            slot_len,
            gu_len,
            cap,
            region,
            ready: HashMap::new(),
            pending: HashSet::new(),
            next: 0,
            tx: Some(tx),
            rx,
            stop,
            worker: Some(worker),
            release: false,
            stats: FastStats::default(),
        }))
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }
    /// 슬롯 상한을 `n`(이미 배정한 슬롯 이상)으로 줄인다(실측 RAM 가드).
    pub fn limit(&mut self, n: usize) {
        self.cap = self.cap.min(n.max(self.next));
    }
    /// 배정된 슬롯 수(선변환 + Lazy 대기 포함).
    pub fn assigned(&self) -> usize {
        self.next
    }
    /// 원본 스트림 회수 여부 설정(소스가 mmap일 때만 켠다).
    pub fn set_release(&mut self, on: bool) {
        self.release = on;
    }
    pub fn len(&self) -> usize {
        self.ready.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ready.is_empty()
    }
    /// 슬롯 1개 바이트.
    pub fn slot_len(&self) -> usize {
        self.slot_len
    }
    pub fn contains(&self, key: Key) -> bool {
        self.ready.contains_key(&key)
    }

    /// Lazy 변환 완료분을 반영한다(층 실행마다 호출, 비차단).
    pub fn poll(&mut self) {
        while let Ok((k, s, lossy)) = self.rx.try_recv() {
            self.pending.remove(&k);
            self.ready.insert(k, s);
            self.stats.lazy_done += 1;
            self.stats.lossy_groups += lossy;
            self.stats.total_groups += GROUPS_PER_EXPERT;
        }
    }

    /// 변환 완료 전문가면 고속 포맷 설명자 쌍을 돌려준다(s_row/unit/부호는 원본 공유).
    pub fn lookup(&mut self, key: Key, gu: &Hy41Avx2Tensor, dn: &Hy41Avx2Tensor) -> Option<(Hy41Avx2Tensor, Hy41Avx2Tensor)> {
        let s = *self.ready.get(&key)?;
        self.stats.hits += 1;
        let p = unsafe { self.region.ptr().add(s * self.slot_len) };
        Some((
            fast_tensor(gu, self.code, p),
            fast_tensor(dn, self.code, unsafe { p.add(self.gu_len) }),
        ))
    }

    /// Lazy On-First-Miss 등록(빈 슬롯이 있을 때만, 큐 포화 시 버림).
    /// # Safety
    /// `gu`/`dn` 포인터는 변환이 끝나거나 [`FastSlab::shutdown`]까지 유효해야 한다(mmap·Warm RAM).
    pub unsafe fn request(&mut self, key: Key, gu: Hy41Avx2Tensor, dn: Hy41Avx2Tensor) {
        if self.next >= self.cap || self.ready.contains_key(&key) || self.pending.contains(&key) {
            return;
        }
        let Some(tx) = &self.tx else {
            return;
        };
        match tx.try_send(ConvJob { key, slot: self.next, gu, dn, release: self.release }) {
            Ok(()) => {
                self.pending.insert(key);
                self.next += 1;
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => self.stats.dropped += 1,
        }
    }

    /// 부팅 Warm 선변환: 빈 슬롯 순서대로 `threads`개 스레드 병렬 변환. 반환: 등록 수.
    /// # Safety
    /// 각 텐서 포인터는 호출 동안 유효해야 한다.
    pub unsafe fn prewarm(&mut self, items: &[(Key, Hy41Avx2Tensor, Hy41Avx2Tensor)], threads: usize) -> usize {
        let t = std::time::Instant::now();
        let mut todo: Vec<(Key, usize, Hy41Avx2Tensor, Hy41Avx2Tensor)> = Vec::new();
        for &(k, gu, dn) in items {
            if self.next >= self.cap {
                break;
            }
            if self.ready.contains_key(&k) || self.pending.contains(&k) {
                continue;
            }
            todo.push((k, self.next, gu, dn));
            self.next += 1;
        }
        let threads = threads.clamp(1, 64);
        let (code, gu_len, slot_len, release) = (self.code, self.gu_len, self.slot_len, self.release);
        let base = self.region.ptr() as usize;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let lossy = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(_, slot, gu, dn)) = todo.get(i) else {
                        break;
                    };
                    let dst = (base + slot * slot_len) as *mut u8;
                    let l = unsafe { convert_expert(code, gu_len, &gu, &dn, dst) };
                    if release {
                        release_streams(&gu);
                        release_streams(&dn);
                    }
                    lossy.fetch_add(l, Ordering::Relaxed);
                });
            }
        });
        for &(k, slot, _, _) in &todo {
            self.ready.insert(k, slot);
        }
        self.stats.prewarmed += todo.len() as u64;
        self.stats.lossy_groups += lossy.into_inner();
        self.stats.total_groups += GROUPS_PER_EXPERT * todo.len() as u64;
        self.stats.prewarm_ns += t.elapsed().as_nanos() as u64;
        todo.len()
    }

    /// 백그라운드 변환 중단·합류(남은 큐는 건너뜀). 소스 mmap 해제 전에 반드시 호출한다.
    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.tx.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        self.poll();
        self.pending.clear();
    }
}

impl Drop for FastSlab {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ---------------------------------------------------------------------------
// 저-RAM Tier 2 저장소
// ---------------------------------------------------------------------------

/// Tier 2 통계.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tier2Stats {
    /// Warm RAM 적중 / O_DIRECT로 읽은 Cold 전문가 수 / Warm 등록 수(부팅+Lazy).
    pub warm_hits: u64,
    pub cold_reads: u64,
    pub warm_admits: u64,
    /// 부호 소형 파트 최초 O_DIRECT 조회 수.
    pub small_reads: u64,
}

/// 4bpw는 행 스케일과 스트림이 연속이다. 분리 배치에서는 두 스트림만 직접 읽고
/// 이미 FP32로 확장된 행 스케일은 호스트 팩에서 빌린다.
#[derive(Clone, Copy)]
struct ExpertRead {
    src: usize,
    len: usize,
    split: Option<[(usize, usize); 2]>,
}

impl ExpertRead {
    fn new(ex: &Expert<'_>) -> Self {
        let parts = [ex.gate_up.streams, ex.gate_up.rows, ex.down.streams, ex.down.rows];
        let lo = parts.iter().map(|p| p.as_ptr() as usize).min().unwrap();
        let hi = parts.iter().map(|p| p.as_ptr() as usize + p.len()).max().unwrap();
        let size: usize = parts.iter().map(|p| p.len()).sum();
        if hi - lo <= size + DIRECT_ALIGN {
            return Self { src: lo, len: hi - lo, split: None };
        }
        let streams = [ex.gate_up.streams, ex.down.streams].map(|s| (s.as_ptr() as usize, s.len()));
        let len = streams[0].1.div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN + streams[1].1;
        Self { src: 0, len, split: Some(streams) }
    }

    fn read(self, reader: &Fitq2DirectReader, buf: &mut [u8]) -> Result<usize> {
        let Some(streams) = self.split else {
            return reader.read_span(self.src, self.len, buf).map_err(|e| e.to_string());
        };
        let mut pos = 0;
        for (addr, len) in streams {
            let dst = buf.get_mut(pos..).ok_or("전문가 읽기 슬롯 부족")?;
            let off = reader.read_span(addr, len, dst).map_err(|e| e.to_string())?;
            dst.copy_within(off..off + len, 0);
            pos += len.div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        }
        Ok(0)
    }
}

/// 저장된 전문가: 구간 시작 원본 주소 + 영역 내 데이터 시작 주소 + 부호 파트(소형 캐시 주소).
#[derive(Clone, Copy)]
struct Placed {
    src: usize,
    dst: usize,
}

/// `ex`의 주 파트를 `p`(원본 구간 → 복사본) 기준으로 옮기고 부호 파트는 `signs`로 교체한 뷰.
unsafe fn rebase<'a>(ex: Expert<'a>, p: Placed, signs: [&'a [u8]; 4]) -> Expert<'a> {
    let mv = |s: &'a [u8]| -> &'a [u8] {
        if p.src == 0 {
            let offset = if s.as_ptr() == ex.gate_up.streams.as_ptr() {
                0
            } else if s.as_ptr() == ex.down.streams.as_ptr() {
                ex.gate_up.streams.len().div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN
            } else {
                return s;
            };
            return unsafe { std::slice::from_raw_parts((p.dst + offset) as *const u8, s.len()) };
        }
        if s.is_empty() {
            return s;
        }
        unsafe { std::slice::from_raw_parts((p.dst + (s.as_ptr() as usize - p.src)) as *const u8, s.len()) }
    };
    Expert {
        gate_up: Projection {
            streams: mv(ex.gate_up.streams),
            rows: mv(ex.gate_up.rows),
            out_signs: signs[0],
            in_signs: signs[3],
            ..ex.gate_up
        },
        down: Projection {
            streams: mv(ex.down.streams),
            rows: mv(ex.down.rows),
            out_signs: signs[1],
            in_signs: signs[2],
            ..ex.down
        },
    }
}

/// Warm RAM(예산 내, 교체 없음) + Cold Tail O_DIRECT 아레나 + 부호 소형 파트 RAM 캐시.
pub struct Tier2Store {
    reader: Fitq2DirectReader,
    warm: AnonRegion,
    warm_used: usize,
    warm_map: HashMap<Key, Placed>,
    small: HashMap<usize, Box<[u32]>>,
    arena: Option<AnonRegion>,
    slot_len: usize,
    pub budget: u64,
    pub stats: Tier2Stats,
}

impl Tier2Store {
    /// `warm_bytes`: Warm RAM 영역 예산, `max_expert`: 전문가 주 구간 최대 바이트.
    pub fn new(reader: Fitq2DirectReader, budget: u64, warm_bytes: u64, max_expert: usize) -> Result<Self> {
        Ok(Self {
            reader,
            warm: AnonRegion::new((warm_bytes as usize).max(DIRECT_ALIGN))?,
            warm_used: 0,
            warm_map: HashMap::new(),
            small: HashMap::new(),
            arena: None,
            slot_len: (max_expert + 4 * DIRECT_ALIGN).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN,
            budget,
            stats: Tier2Stats::default(),
        })
    }

    pub fn reader(&self) -> &Fitq2DirectReader {
        &self.reader
    }
    pub fn warm_len(&self) -> usize {
        self.warm_map.len()
    }
    pub fn warm_bytes_used(&self) -> usize {
        self.warm_used
    }
    pub fn warm_capacity_bytes(&self) -> usize {
        self.warm.len()
    }
    pub fn contains(&self, key: Key) -> bool {
        self.warm_map.contains_key(&key)
    }

    /// 부호 파트 1개를 RAM 소형 캐시(4바이트 정렬)로 바꾼다(최초 1회 O_DIRECT).
    fn small_part<'a>(&mut self, s: &'a [u8]) -> Result<&'a [u8]> {
        if s.is_empty() {
            return Ok(s);
        }
        let key = s.as_ptr() as usize;
        if !self.small.contains_key(&key) {
            let win = self.reader.window_len(key, s.len());
            let tmp = AnonRegion::new(win)?;
            let buf = unsafe { std::slice::from_raw_parts_mut(tmp.ptr(), tmp.len()) };
            let off = self.reader.read_span(key, s.len(), buf).map_err(|e| e.to_string())?;
            let mut v = vec![0u32; s.len().div_ceil(4)].into_boxed_slice();
            unsafe { std::ptr::copy_nonoverlapping(tmp.ptr().add(off), v.as_mut_ptr().cast::<u8>(), s.len()) };
            self.small.insert(key, v);
            self.stats.small_reads += 1;
        }
        let v = &self.small[&key];
        // 소형 캐시는 저장소 수명 동안 이동·해제되지 않는다(Box 힙 주소 고정).
        Ok(unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), s.len()) })
    }

    fn signs<'a>(&mut self, ex: &Expert<'a>) -> Result<[&'a [u8]; 4]> {
        Ok([
            self.small_part(ex.gate_up.out_signs)?,
            self.small_part(ex.down.out_signs)?,
            self.small_part(ex.down.in_signs)?,
            self.small_part(ex.gate_up.in_signs)?,
        ])
    }

    fn ensure_arena(&mut self, n: usize) -> Result<*mut u8> {
        let need = n.max(1) * self.slot_len;
        if self.arena.as_ref().map_or(true, |a| a.len() < need) {
            self.arena = Some(AnonRegion::new(need.next_power_of_two())?);
        }
        Ok(self.arena.as_ref().map_or(std::ptr::null_mut(), |a| a.ptr()))
    }

    /// `[(ptr,len)]` 구간들을 슬롯(`base + i*slot_len`)에 병렬 O_DIRECT 읽기(최대 8스레드).
    fn read_parallel(&self, spans: &[ExpertRead], base: *mut u8) -> Result<Vec<usize>> {
        let slot = self.slot_len;
        let base = base as usize;
        let read = |i: usize| -> Result<usize> {
            let buf = unsafe { std::slice::from_raw_parts_mut((base + i * slot) as *mut u8, slot) };
            spans[i].read(&self.reader, buf)
        };
        if spans.len() <= 1 {
            return (0..spans.len()).map(read).collect();
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut offs = vec![0usize; spans.len()];
        let res: Vec<Result<Vec<(usize, usize)>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..spans.len().min(8))
                .map(|_| {
                    sc.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= spans.len() {
                                break Ok(out);
                            }
                            out.push((i, read(i)?));
                        }
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("O_DIRECT 스레드 패닉".into()))).collect()
        });
        for r in res {
            for (i, o) in r? {
                offs[i] = o;
            }
        }
        Ok(offs)
    }

    /// Warm에 남는 자리가 있으면 `src`(창 시작 주소, 길이 win)를 복사해 등록한다.
    fn admit_warm(&mut self, key: Key, span_src: usize, data: usize, win_start: usize, win: usize) -> Option<Placed> {
        if self.warm_used + win > self.warm.len() || self.warm_map.contains_key(&key) {
            return None;
        }
        let dst = unsafe { self.warm.ptr().add(self.warm_used) };
        unsafe { std::ptr::copy_nonoverlapping(win_start as *const u8, dst, win) };
        let placed = Placed {
            src: span_src,
            dst: dst as usize + (data - win_start),
        };
        self.warm_used += win;
        self.warm_map.insert(key, placed);
        self.stats.warm_admits += 1;
        Some(placed)
    }

    /// 미스 전문가들의 mmap 뷰를 Warm RAM 또는 O_DIRECT 아레나 복사본 뷰로 바꾼다.
    /// 반환: 각 항목이 수명 내내 안정적인 메모리(Warm)인지 여부(아레나는 다음 호출에서 재사용).
    pub fn materialize<'a>(&mut self, items: &mut [(Key, &mut Expert<'a>)]) -> Result<Vec<bool>> {
        let mut stable = vec![true; items.len()];
        let mut cold: Vec<usize> = Vec::new();
        for (i, (k, ex)) in items.iter_mut().enumerate() {
            if let Some(&p) = self.warm_map.get(k) {
                let s = self.signs(ex)?;
                **ex = unsafe { rebase(**ex, p, s) };
                self.stats.warm_hits += 1;
            } else {
                cold.push(i);
            }
        }
        if cold.is_empty() {
            return Ok(stable);
        }
        let spans: Vec<ExpertRead> = cold.iter().map(|&i| ExpertRead::new(items[i].1)).collect();
        let base = self.ensure_arena(cold.len())?;
        let offs = self.read_parallel(&spans, base)?;
        for (j, &i) in cold.iter().enumerate() {
            let win_start = base as usize + j * self.slot_len;
            let data = win_start + offs[j];
            let ExpertRead { src, len, .. } = spans[j];
            let win = (offs[j] + len).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
            let key = items[i].0;
            let placed = match self.admit_warm(key, src, data, win_start, win) {
                Some(p) => p,
                None => {
                    stable[i] = false;
                    Placed { src, dst: data }
                }
            };
            let s = self.signs(items[i].1)?;
            *items[i].1 = unsafe { rebase(*items[i].1, placed, s) };
            self.stats.cold_reads += 1;
        }
        Ok(stable)
    }

    /// 부팅 Warm 채우기(히트맵 순위, 남는 Warm 영역까지). 반환: 등록 수.
    pub fn prefill(&mut self, items: &[(Key, Expert<'_>)]) -> Result<usize> {
        let mut n = 0usize;
        for chunk in items.chunks(64) {
            let todo: Vec<&(Key, Expert<'_>)> = chunk.iter().filter(|(k, _)| !self.warm_map.contains_key(k)).collect();
            if todo.is_empty() {
                continue;
            }
            let spans: Vec<ExpertRead> = todo.iter().map(|(_, ex)| ExpertRead::new(ex)).collect();
            let base = self.ensure_arena(todo.len())?;
            let offs = self.read_parallel(&spans, base)?;
            for (j, (k, ex)) in todo.iter().enumerate() {
                let win_start = base as usize + j * self.slot_len;
                let win = (offs[j] + spans[j].len).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
                if self.admit_warm(*k, spans[j].src, win_start + offs[j], win_start, win).is_none() {
                    return Ok(n);
                }
                self.signs(ex)?;
                n += 1;
            }
        }
        Ok(n)
    }

    /// 단건 O_DIRECT 읽기(GPU 핫 선적재용, Warm 미등록·아레나 슬롯 0 재사용 — 다음 호출 전까지 유효).
    pub fn read_one<'a>(&mut self, ex: Expert<'a>) -> Result<Expert<'a>> {
        let spans = [ExpertRead::new(&ex)];
        let base = self.ensure_arena(1)?;
        let offs = self.read_parallel(&spans, base)?;
        let s = self.signs(&ex)?;
        self.stats.cold_reads += 1;
        let placed = Placed {
            src: spans[0].src,
            dst: base as usize + offs[0],
        };
        Ok(unsafe { rebase(ex, placed, s) })
    }
}

// ---------------------------------------------------------------------------
// 슬랩 전문가 비동기 승격 재조회(원본 스트림 회수 시)
// ---------------------------------------------------------------------------

struct FetchJob {
    key: Key,
    ex: Expert<'static>,
}

/// 원본 FITQ2 스트림을 회수한 슬랩 전문가가 GPU 승격 후보가 되면, 백그라운드 스레드가
/// O_DIRECT로 FITQ2 주 구간을 다시 읽어 두고 다음 층 실행에서 기존 업로드 경로로 승격한다
/// (핫패스 정지 0, 페이지캐시 0 B). 동시 진행 최대 4건, 초과 요청은 버린다.
pub struct PromoteFetcher {
    tx: Option<SyncSender<FetchJob>>,
    /// 사용 끝난 버퍼 반납(선폴트된 고정 6개 순환 → 페이지 폴트·mmap 0).
    give_back: std::sync::mpsc::Sender<AnonRegion>,
    /// 완료(`Some`) 또는 읽기 실패(`None`, 버퍼는 워커가 이미 반납) 통지.
    rx: Receiver<(Key, Option<(AnonRegion, Expert<'static>)>)>,
    worker: Option<JoinHandle<()>>,
    inflight: HashSet<Key>,
    /// 요청 / 완료(승격에 사용) / 버림 수.
    pub requested: u64,
    pub used: u64,
    pub dropped: u64,
}

impl PromoteFetcher {
    pub fn new(reader: Fitq2DirectReader, slot_len: usize) -> Result<Self> {
        let (tx, jobs) = sync_channel::<FetchJob>(4);
        let (done, rx) = channel();
        let (give_back, free) = channel::<AnonRegion>();
        let back = give_back.clone();
        let slot_len = (slot_len + 4 * DIRECT_ALIGN).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        for _ in 0..6 {
            let r = AnonRegion::new(slot_len)?;
            unsafe { std::ptr::write_bytes(r.ptr(), 0, r.len()) };
            let _ = give_back.send(r);
        }
        let worker = std::thread::Builder::new()
            .name("hy41-promofetch".into())
            .spawn(move || {
                for j in jobs {
                    let plan = ExpertRead::new(&j.ex);
                    let Ok(reg) = free.recv() else { break };
                    let buf = unsafe { std::slice::from_raw_parts_mut(reg.ptr(), reg.len()) };
                    let Ok(off) = plan.read(&reader, buf) else {
                        // 실패 시 버퍼를 즉시 반납하고 inflight 해제를 통지한다(누수·영구 데드락 방지).
                        let _ = back.send(reg);
                        if done.send((j.key, None)).is_err() {
                            break;
                        }
                        continue;
                    };
                    let placed = Placed { src: plan.src, dst: reg.ptr() as usize + off };
                    let e = j.ex;
                    // 부호 파트는 회수 대상이 아니므로 원본(mmap) 그대로 쓴다.
                    let ex = unsafe {
                        rebase(e, placed, [e.gate_up.out_signs, e.down.out_signs, e.down.in_signs, e.gate_up.in_signs])
                    };
                    if done.send((j.key, Some((reg, ex)))).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("hy41-promofetch 스레드 생성 실패: {e}"))?;
        Ok(Self {
            tx: Some(tx),
            give_back,
            rx,
            worker: Some(worker),
            inflight: HashSet::new(),
            requested: 0,
            used: 0,
            dropped: 0,
        })
    }

    /// 재조회 요청(중복·포화 시 무시).
    /// # Safety
    /// `ex`의 mmap 슬라이스(주소 계산·부호 파트)는 [`PromoteFetcher::shutdown`]까지 유효해야 한다.
    pub unsafe fn request(&mut self, key: Key, ex: Expert<'_>) {
        if self.inflight.contains(&key) {
            return;
        }
        let Some(tx) = &self.tx else { return };
        let ex: Expert<'static> = unsafe { std::mem::transmute::<Expert<'_>, Expert<'static>>(ex) };
        match tx.try_send(FetchJob { key, ex }) {
            Ok(()) => {
                self.inflight.insert(key);
                self.requested += 1;
            }
            Err(_) => self.dropped += 1,
        }
    }

    /// 완료된 재조회 1건(영역은 업로드 복사가 끝날 때까지 호출자가 보관).
    pub fn take(&mut self) -> Option<(Key, AnonRegion, Expert<'static>)> {
        loop {
            let (key, r) = self.rx.try_recv().ok()?;
            self.inflight.remove(&key);
            match r {
                Some((reg, ex)) => return Some((key, reg, ex)),
                None => self.dropped += 1,
            }
        }
    }

    /// 업로드 복사가 끝난 버퍼를 반납한다.
    pub fn recycle(&self, r: AnonRegion) {
        let _ = self.give_back.send(r);
    }

    pub fn shutdown(&mut self) {
        self.tx.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

impl Drop for PromoteFetcher {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_policy_rules() {
        let shard = 77 * GIB;
        assert_eq!(RamPolicy::decide(None, shard, 120 * GIB), RamPolicy::Full);
        assert_eq!(RamPolicy::decide(None, shard, 60 * GIB), RamPolicy::Budget(44 * GIB));
        assert_eq!(RamPolicy::decide(None, shard, 10 * GIB), RamPolicy::Budget(2 * GIB));
        assert_eq!(RamPolicy::decide(Some("16"), shard, 120 * GIB), RamPolicy::Budget(16 * GIB));
        assert_eq!(RamPolicy::decide(Some("100"), shard, 30 * GIB), RamPolicy::Full);
        assert_eq!(RamPolicy::decide(Some("auto"), shard, 120 * GIB), RamPolicy::Full);
    }

    #[test]
    fn fast_config_rules() {
        let q5 = fast_expert_bytes(HY41_CODE_Q5G32).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        let q6 = fast_expert_bytes(HY41_CODE_Q6G32).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        let all = 1 << 20; // 후보 상한 비활성
        assert_eq!(fast_config_decide(Some("off"), None, 100 * GIB, 0.0, all), (FastFmt::Off, 0));
        // auto: 실여유 - 12 GiB, 28 GiB 상한 없음.
        assert_eq!(fast_config_decide(None, None, 20 * GIB, 0.0, all), (FastFmt::Q6, 8 * GIB));
        assert_eq!(fast_config_decide(Some("auto"), None, 60 * GIB, 0.0, all), (FastFmt::Q6, 48 * GIB));
        assert_eq!(fast_config_decide(None, None, 10 * GIB, 0.0, all).0, FastFmt::Off);
        // 후보 전량 상한.
        assert_eq!(fast_config_decide(Some("q5"), None, 60 * GIB, 0.0, 100), (FastFmt::Q5, (100 * q5) as u64));
        // 명시 예산 보존(실여유 - 2 GiB 상한).
        assert_eq!(fast_config_decide(Some("q5"), Some(20.0), 60 * GIB, 0.0, all), (FastFmt::Q5, 20 * GIB));
        assert_eq!(fast_config_decide(Some("q6"), Some(20.0), 12 * GIB, 0.0, all), (FastFmt::Q6, 10 * GIB));
        // 순증은 선택 포맷 슬롯 기준: stream = slot/2 → net 0.5.
        let h6 = q6 as f64 / 2.0;
        assert_eq!(fast_config_decide(None, None, 20 * GIB, h6, all), (FastFmt::Q6, 16 * GIB));
        assert_eq!(fast_config_decide(Some("q6"), Some(28.0), 20 * GIB, h6, all), (FastFmt::Q6, 28 * GIB));
        let (_, b5) = fast_config_decide(Some("q5"), None, 20 * GIB, h6, all);
        let (_, b6) = fast_config_decide(Some("q6"), None, 20 * GIB, h6, all);
        assert!(b5 > b6, "같은 스트림이면 Q5 순증이 작아 예산이 커야 한다");
    }

    #[test]
    fn anon_region_rw() {
        let r = AnonRegion::new(10_000).unwrap();
        assert_eq!(r.len() % DIRECT_ALIGN, 0);
        unsafe {
            r.ptr().write(7);
            r.ptr().add(r.len() - 1).write(9);
            assert_eq!(r.ptr().read(), 7);
        }
    }
}
