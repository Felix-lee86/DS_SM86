//! Hy4.1의 한 모델 전용 전역 전문가 캐시. 키는 (층, 전문가)이다.
//! 라우터와 층 공용 입력 회전은 호출자가 한 번만 실행한다.
//! 실제 down 부호는 전문가마다 다르므로 두 경로 모두 역회전 후 가중합한다.

use crate::cubin_registry::{embedded_cubin, KernelId, KernelId::*};
use crate::driver::{CudaDriver, CudaEvent, CudaModule, CudaStream, DeviceBuf, PinnedBuf};
use crate::hy41_cpu_avx2::*;
use crate::hy41_fast_cache::{FastSlab, PromoteFetcher, Tier2Store};
use crate::hy41_weights::Hy41ResolvedProj;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use std::ffi::c_void;
use std::mem::size_of_val;

const D: usize = HY41_INTER;
const TOP: usize = 16;
const MAX: usize = TOP * HY41_MAX_M;
const OUT: usize = HY41_MAX_M * D * 4;
const NONE: usize = usize::MAX;
/// 상주 마스크 대상 MoE 층 수(L1..=L41)와 바이트 수(41×512 = 20,992 B).
const RESIDENT_LAYERS: usize = 41;
const RESIDENT_BYTES: usize = RESIDENT_LAYERS * 512;
type Key = (u16, u16);
type Result<T> = std::result::Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

// 아래에서 패딩 없는 정수와 FP32 슬라이스에만 사용한다.
fn bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), size_of_val(s)) }
}
fn stream_len(n: usize, code: u32) -> Result<usize> {
    let w = ds_core::fitq2_pack::FqCode::from_code_id(code)
        .ok_or_else(|| format!("지원하지 않는 FITQ2 코덱 {code}"))?
        .words_per_tile();
    Ok((n / 16) * (D / 16) * w * 4)
}

#[derive(Clone, Copy)]
pub struct Projection<'a> {
    pub code: u32,
    pub unit: f32,
    pub streams: &'a [u8],
    pub rows: &'a [u8],
    pub out_signs: &'a [u8],
    pub in_signs: &'a [u8],
}

impl<'a> TryFrom<Hy41ResolvedProj<'a>> for Projection<'a> {
    type Error = String;
    fn try_from(p: Hy41ResolvedProj<'a>) -> Result<Self> {
        let t = p.meta;
        if t.rot_in != 128 || !matches!(t.rot_out, 1 | 128) || (t.rot_out == 1) != p.out_signs.is_empty() || t.a8_block_size != 128 || t.k != D as u32 {
            return Err("Hy41 회전·A8 블록 또는 입력 차원 오류".into());
        }
        Ok(Self {
            code: t.code_id,
            unit: t.unit,
            streams: p.streams,
            rows: p.s_row,
            out_signs: p.out_signs,
            in_signs: p.sign_in,
        })
    }
}
impl Projection<'_> {
    fn validate(&self, n: usize) -> Result<()> {
        let want = stream_len(n, self.code)?;
        if !(5..=13).contains(&self.code)
            || !self.unit.is_finite()
            || self.streams.len() != want
            || self.rows.len() != n * 4
            || (!self.out_signs.is_empty() && self.out_signs.len() != n / 8)
            || self.in_signs.len() != D / 8
            || [self.streams, self.rows, self.out_signs, self.in_signs]
                .iter()
                .any(|s| !s.is_empty() && s.as_ptr() as usize % 4 != 0)
        {
            return Err(format!("Hy41 전문가 형식 오류 (N={n}, code={})", self.code));
        }
        Ok(())
    }
    pub(crate) fn cpu(self, n: usize) -> Hy41Avx2Tensor {
        Hy41Avx2Tensor::new(
            self.code,
            n as u32,
            D as u32,
            self.unit,
            self.streams.as_ptr().cast(),
            self.rows.as_ptr().cast(),
            if self.out_signs.is_empty() { std::ptr::null() } else { self.out_signs.as_ptr().cast() },
            self.in_signs.as_ptr().cast(),
        )
    }
}
#[derive(Clone, Copy)]
pub struct Expert<'a> {
    pub gate_up: Projection<'a>,
    pub down: Projection<'a>,
}
impl Expert<'_> {
    fn validate(self) -> Result<()> {
        self.gate_up.validate(2 * D)?;
        self.down.validate(D)
    }
}

/// 상한 코덱에 맞춘 고정 슬롯 크기 (`fq1p75(5)..=fq5p5(13)` 지원).
pub fn slot_bytes(max_code: u32) -> Result<usize> {
    if !(5..=13).contains(&max_code) {
        return Err("슬롯 코덱은 fq1p75(5)~fq5p5(13)만 지원".into());
    }
    Ok(stream_len(3 * D, max_code)? + 3 * D * 4 + 5 * D / 8)
}

/// 전문가 1개의 실소요 VRAM 바이트 수.
fn expert_bytes(ex: Expert<'_>) -> usize {
    [ex.gate_up, ex.down].iter().map(|p| {
        p.streams.len() + p.rows.len() + p.in_signs.len() + p.out_signs.len()
    }).sum()
}

/// 매니페스트 `streams` 바이트 길이로 계산한 전문가 슬롯 실소요 바이트(행 스케일·부호 포함).
pub fn expert_bytes_from_streams(gate_up_streams: usize, down_streams: usize) -> usize {
    gate_up_streams + down_streams + 3 * D * 4 + 5 * D / 8
}

/// 오름차순 히스토그램을 패딩 낭비 `Σ 개수×(구간 최대−크기)` 최소인 `k`개 이하 연속 구간으로 묶는다.
/// 반환: 오름차순 `(구간 슬롯 크기 = 구간 최대 크기, 소속 전문가 수)`.
pub fn exact_tier_groups(hist: &[(usize, usize)], k: usize) -> Vec<(usize, usize)> {
    let mut h: Vec<(usize, usize)> = hist.iter().copied().filter(|x| x.1 > 0).collect();
    h.sort_unstable();
    h.dedup_by(|b, a| {
        if a.0 == b.0 {
            a.1 += b.1;
            true
        } else {
            false
        }
    });
    let n = h.len();
    if n == 0 {
        return Vec::new();
    }
    let k = k.clamp(1, n);
    // 구간 [i, j]의 낭비 = cnt(i..=j)×size_j − Σ cnt×size.
    let mut pc = vec![0u128; n + 1];
    let mut ps = vec![0u128; n + 1];
    for (i, &(sz, c)) in h.iter().enumerate() {
        pc[i + 1] = pc[i] + c as u128;
        ps[i + 1] = ps[i] + (c as u128) * (sz as u128);
    }
    let cost = |i: usize, j: usize| (pc[j + 1] - pc[i]) * h[j].0 as u128 - (ps[j + 1] - ps[i]);
    // dp[g][j]: 앞 j+1개를 g+1개 구간으로 묶은 최소 낭비, cut[g][j]: 마지막 구간 시작.
    let mut dp = vec![vec![u128::MAX; n]; k];
    let mut cut = vec![vec![0usize; n]; k];
    for j in 0..n {
        dp[0][j] = cost(0, j);
    }
    for g in 1..k {
        for j in g..n {
            for i in g..=j {
                let v = dp[g - 1][i - 1].saturating_add(cost(i, j));
                if v < dp[g][j] {
                    dp[g][j] = v;
                    cut[g][j] = i;
                }
            }
        }
    }
    let mut out = Vec::with_capacity(k);
    let (mut g, mut j) = (k - 1, n - 1);
    loop {
        let i = if g == 0 { 0 } else { cut[g][j] };
        out.push((h[j].0, (pc[j + 1] - pc[i]) as usize));
        if g == 0 {
            break;
        }
        j = i - 1;
        g -= 1;
    }
    out.reverse();
    out
}

/// 정확 티어 `(슬롯 크기, 용량)` 명세. 용량은 소속 전문가 수에 비례(동일 상주율)하며 구간 인원을
/// 넘지 않고, 내림 잔여 예산은 상주율이 가장 낮은 구간부터 1슬롯씩 채운다.
/// 예산이 최대 슬롯 32개 미만이면 최대 크기 단일 티어로 둔다.
pub fn exact_tier_spec(hist: &[(usize, usize)], max_tiers: usize, budget: usize) -> Vec<(usize, usize)> {
    let groups = exact_tier_groups(hist, max_tiers);
    let Some(&(max_len, _)) = groups.last() else {
        return Vec::new();
    };
    if budget < max_len * 32 || groups.len() == 1 {
        let total: usize = groups.iter().map(|g| g.1).sum();
        return vec![(max_len, (budget / max_len).min(total))];
    }
    let weight: u128 = groups.iter().map(|&(l, c)| (l * c) as u128).sum();
    let mut spec: Vec<(usize, usize)> = groups
        .iter()
        .map(|&(l, c)| (l, ((budget as u128 * c as u128 / weight) as usize).min(c)))
        .collect();
    let mut left = budget.saturating_sub(spec.iter().map(|&(l, c)| l * c).sum());
    loop {
        let pick = spec
            .iter()
            .zip(&groups)
            .enumerate()
            .filter(|(_, ((l, cap), (_, n)))| cap < n && *l <= left)
            .min_by(|a, b| {
                let ra = (a.1).0 .1 as u128 * (b.1).1 .1 as u128;
                let rb = (b.1).0 .1 as u128 * (a.1).1 .1 as u128;
                ra.cmp(&rb)
            })
            .map(|(i, _)| i);
        let Some(i) = pick else { break };
        spec[i].1 += 1;
        left -= spec[i].0;
    }
    spec
}

struct Tier<'d> {
    slots: DeviceBuf<'d>,
    slot_len: usize,
    lru: Lru,
}

struct PendingPromote {
    tier: usize,
    slot_idx: usize,
    key: Key,
}

#[derive(Default, Clone, Copy)]
struct Slot {
    key: Option<Key>,
    prev: usize,
    next: usize,
    gate: [u64; 6],
    down: [u64; 6],
    /// 노후화 사용 빈도(관여 토큰 수 누적, `HY41_DECAY_TOKENS`마다 반감).
    freq: u32,
    /// 마지막 사용 시각(캐시 틱 = 층 호출 단위).
    last: u64,
}
/// 최근 사용 보호 창(틱): 약 2토큰(41 MoE 층 × 2).
const PROTECT_TICKS: u64 = 2 * RESIDENT_LAYERS as u64;
struct Lru {
    slots: Vec<Slot>,
    index: HashMap<Key, usize>,
    first: usize,
    last: usize,
    capacity: usize,
    /// `HY41_EVICT_POLICY=lfu`: 보호 창 밖에서 (freq, last) 최소 슬롯 퇴거. 기본 `lru`: 꼬리 퇴거.
    lfu: bool,
    /// 현재 틱(캐시가 호출마다 갱신).
    now: u64,
}
impl Lru {
    fn new(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            index: HashMap::with_capacity(capacity),
            first: NONE,
            last: NONE,
            capacity,
            lfu: false,
            now: 0,
        }
    }
    fn touch(&mut self, i: usize) {
        self.slots[i].last = self.now;
        if self.first == i {
            return;
        }
        let Slot { prev, next, .. } = self.slots[i];
        if prev != NONE {
            self.slots[prev].next = next;
        }
        if next != NONE {
            self.slots[next].prev = prev;
        }
        if self.last == i {
            self.last = prev;
        }
        if self.first != NONE {
            self.slots[self.first].prev = i;
        } else {
            self.last = i;
        }
        self.slots[i].prev = NONE;
        self.slots[i].next = self.first;
        self.first = i;
    }
    /// 꽉 찬 티어의 퇴거 대상 슬롯. LFU는 보호 창 밖 (freq, last) 최소(전부 보호면 LRU 꼬리).
    fn victim(&self) -> usize {
        if !self.lfu {
            return self.last;
        }
        let now = self.now;
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.key.is_some() && s.last.saturating_add(PROTECT_TICKS) < now)
            .min_by_key(|(_, s)| (s.freq, s.last))
            .map_or(self.last, |(i, _)| i)
    }
    /// 교체 없이 들어갈 수 있으면 None, 아니면 퇴거 대상의 빈도.
    fn victim_freq(&self) -> Option<u32> {
        (self.slots.len() >= self.capacity).then(|| self.slots[self.victim()].freq)
    }
    /// 꽉 찬 티어의 퇴거 대상이 보호 창(`PROTECT_TICKS`) 안에 실제 사용된 슬롯인지(선적재 후 미사용 = `last` 0 제외).
    /// 층 루프(1→41)는 순환 접근이라 LRU 꼬리가 곧 다음 층에서 다시 쓸 전문가일 수 있다 → 추가 승격(PCW·bus D2D)
    /// 퇴거를 막아 thrashing을 방지한다(S24: PCW가 직전 청크의 다음 층 전문가를 밀어내 8K 프리필 bus +1,001).
    fn victim_recent(&self) -> bool {
        self.slots.len() >= self.capacity && {
            let last = self.slots[self.victim()].last;
            last > 0 && last.saturating_add(PROTECT_TICKS) >= self.now
        }
    }
    /// 전 슬롯 빈도 반감(노후화).
    fn decay(&mut self, times: u32) {
        let sh = times.min(31);
        for s in &mut self.slots {
            s.freq >>= sh;
        }
    }
    #[cfg(test)]
    fn reserve(&mut self) -> usize {
        self.reserve_evict().0
    }
    /// 슬롯을 확보하고 교체로 밀려난 키를 함께 돌려준다(새 슬롯 빈도 0).
    fn reserve_evict(&mut self) -> (usize, Option<Key>) {
        let i = if self.slots.len() < self.capacity {
            self.slots.push(Slot {
                prev: NONE,
                next: NONE,
                ..Slot::default()
            });
            self.slots.len() - 1
        } else {
            self.victim()
        };
        let old = self.slots[i].key.take();
        if let Some(old) = old {
            self.index.remove(&old);
        }
        self.slots[i].freq = 0;
        self.touch(i);
        (i, old)
    }
}

#[derive(Default, Debug, Clone)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
    /// 미스 경로 계측(ns): 해석/검증, CPU 풀 wall, 워커 busy 합, 배리어 합, 첫 깨어남.
    pub resolve_ns: u64,
    pub pool_ns: u64,
    pub pool_busy_ns: u64,
    pub pool_barrier_ns: u64,
    pub pool_wake_ns: u64,
    /// 승격 계측(ns): 전체, 동기화(flush+컴퓨트 스트림), 핀 업로드 memcpy.
    pub admit_ns: u64,
    pub admit_sync_ns: u64,
    pub admit_copy_ns: u64,
    /// 풀 실행 중 프로세스 페이지폴트(minor/major).
    pub pool_minflt: u64,
    pub pool_majflt: u64,
    /// 미스가 있었던 층 수, CPU가 처리한 전문가 스트림 바이트.
    pub miss_layers: u64,
    pub miss_bytes: u64,
    /// 3-Way 분배: PCIe Scratch / CPU 처리 전문가 수, CPU 완료 시 PCIe 완료(early)/미완(late) 층 수.
    pub bus_experts: u64,
    pub cpu_experts: u64,
    pub fetch_early: u64,
    pub fetch_late: u64,
    /// CPU 고속 포맷(Q6/Q5)으로 실행한 전문가 수.
    pub fast_cpu: u64,
    /// 저-RAM Tier 2: O_DIRECT로 읽은 Cold 전문가 / Warm RAM 적중 / 읽은 바이트 / pread ns.
    pub t2_cold: u64,
    pub t2_warm: u64,
    pub t2_bytes: u64,
    pub t2_ns: u64,
}

impl CacheStats {
    /// 미스 경로 계측 필드 묶음(진단 출력/델타 계산용).
    pub fn prof(&self) -> [u64; 23] {
        [
            self.misses,
            self.promotions,
            self.resolve_ns,
            self.pool_ns,
            self.pool_busy_ns,
            self.pool_barrier_ns,
            self.pool_wake_ns,
            self.admit_ns,
            self.admit_sync_ns,
            self.admit_copy_ns,
            self.pool_minflt,
            self.pool_majflt,
            self.miss_layers,
            self.miss_bytes,
            self.bus_experts,
            self.cpu_experts,
            self.fetch_early,
            self.fetch_late,
            self.fast_cpu,
            self.t2_cold,
            self.t2_warm,
            self.t2_bytes,
            self.t2_ns,
        ]
    }
}

/// 프로세스 누적 (minor, major) 페이지폴트.
fn faults() -> (u64, u64) {
    extern "C" {
        fn getrusage(who: i32, usage: *mut i64) -> i32;
    }
    let mut r = [0i64; 18];
    if unsafe { getrusage(0, r.as_mut_ptr()) } != 0 {
        return (0, 0);
    }
    (r[8] as u64, r[9] as u64)
}

/// 한 층의 Top-16과 층 공용 sign_in + FWHT128 적용을 마친 A8 입력.
pub struct RoutedBatch<'a> {
    pub layer: u16,
    pub ids: &'a [u32],
    pub weights: &'a [f32],
    pub x: &'a [i8],
    pub scales: &'a [f32],
    pub sums: &'a [i32],
    pub residual: Option<&'a [f32]>,
}
impl RoutedBatch<'_> {
    fn rows(&self) -> Result<usize> {
        let m = self.ids.len() / TOP;
        if !(1..=HY41_MAX_M).contains(&m)
            || self.ids.len() != m * TOP
            || self.weights.len() != m * TOP
            || self.x.len() != m * D
            || self.scales.len() != m * 12
            || self.sums.len() != m * 12
            || self.residual.is_some_and(|s| s.len() != m * D)
            || self.ids.iter().any(|&i| i >= 512)
            || self.weights.iter().any(|w| !w.is_finite())
        {
            return Err("Hy41 Top-16 또는 A8 배치 오류".into());
        }
        Ok(m)
    }
}

// 연속한 투영별 6열 다음에 [활성 수,M] 가중치가 온다.
#[derive(Default)]
struct ActiveExpertTable {
    gate: [Vec<u64>; 6],
    down: [Vec<u64>; 6],
    weights: Vec<f32>,
}
impl ActiveExpertTable {
    fn push(&mut self, s: Slot, w: &[f32]) {
        for j in 0..6 {
            self.gate[j].push(s.gate[j]);
            self.down[j].push(s.down[j]);
        }
        self.weights.extend_from_slice(w);
    }
}
macro_rules! args{
    ($($x:expr),* $(,)?)=>{&mut [$( &$x as *const _ as *mut c_void ),*]}
}

/// 미스 전문가 1개(3-Way 분배 입력).
struct MissExpert<'a> {
    id: u16,
    ex: Expert<'a>,
    w: [f32; HY41_MAX_M],
    /// 이 전문가를 공유하는 활성 토큰 수.
    nt: u32,
    bytes: usize,
    cnt: u32,
}

/// 슬롯 1개 배치: gate/down 테이블 열 + (원본 파트, 슬롯 내 오프셋) 8개 + 총 길이.
struct SlotLayout<'e> {
    gate: [u64; 6],
    down: [u64; 6],
    parts: [(&'e [u8], usize); 8],
    len: usize,
}

/// 한 층 MoE 장치 주소(Hit 테이블 h개 + Scratch 테이블 s개, 가중치 [h+s][M]).
struct MoeAddrs {
    hit_tab: u64,
    bus_tab: u64,
    weights: u64,
    x: u64,
    sc: u64,
    su: u64,
    gu: u64,
    mid: u64,
    down: u64,
    hit: u64,
    m: u32,
    h: u32,
    s: u32,
    residual: u64,
}

/// 동적 `bus_share` 상한.
const BUS_SHARE_MAX: f32 = 0.85;
/// PCW(프리필 링 D2D 승격) 층당 기본 상한(`HY41_PCW_K`).
const PCW_K_DEFAULT: usize = 32;
/// 디코드 bus 공짜 D2D 추가 승격 기본값: 층 호출당 상한(`HY41_BUS_PROMOTE_K`, 0=끔)과 최소 관측 수(`HY41_BUS_PROMOTE_MIN`).
const BUS_PROMOTE_K_DEFAULT: usize = 4;
const BUS_PROMOTE_MIN_DEFAULT: usize = 2;
/// 스테이징 복사 조각 크기(워커 간 균등 분배·그룹 완료 지연 최소화).
const COPY_CHUNK: usize = 256 * 1024;

/// 층당 미스 `m`개 중 PCIe Scratch로 보낼 개수(`round(m × share)`).
fn adaptive_bus_count(m: usize, share: f32) -> usize {
    ((m as f32) * share.clamp(0.0, BUS_SHARE_MAX)).round() as usize
}

/// 슬롯 배치의 각 파트를 `dst_base + 오프셋`으로 옮기는 복사 조각을 추가한다.
fn push_copies(out: &mut Vec<CopyTask>, lay: &SlotLayout<'_>, dst_base: *mut u8, group: usize) {
    for &(src, off) in &lay.parts {
        let mut done = 0usize;
        while done < src.len() {
            let n = (src.len() - done).min(COPY_CHUNK);
            out.push(CopyTask {
                src: unsafe { src.as_ptr().add(done) },
                dst: unsafe { dst_base.add(off + done) },
                len: n,
                group,
            });
            done += n;
        }
    }
}

fn launch_on(
    module: &CudaModule<'_>,
    st: &CudaStream<'_>,
    id: KernelId,
    grid: [u32; 3],
    threads: u32,
    p: &mut [*mut c_void],
) -> Result<()> {
    let f = module.function(id.symbol()).map_err(err)?;
    unsafe { f.launch_raw(grid, [threads, 1, 1], 0, st, p.as_mut_ptr(), std::ptr::null_mut()) }
        .map_err(err)
}

/// 대배치 프리필 그룹 GEMM 타일 행 수(`HY41_PF_MOE_TILE` = 16 | 32 | 64, 기본 32).
/// 다행 타일은 한 번 푼 가중치를 16·TM 토큰이 공유해 16행마다 반복되던 언팩을 없앤다(비트 동일).
/// 32행(119 regs)은 SM당 2블록이라 블록 간 언팩·MMA가 겹친다(64행은 155 regs·1블록).
fn pf_moe_tile() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        match std::env::var("HY41_PF_MOE_TILE").ok().and_then(|v| v.trim().parse().ok()) {
            Some(16) => 16,
            Some(64) => 64,
            _ => 32,
        }
    })
}

/// [`pf_moe_tile`] 행 수에 맞는 그룹 GEMM 커널을 발행한다.
fn launch_grouped(
    module: &CudaModule<'_>,
    st: &CudaStream<'_>,
    rows: usize,
    grid: [u32; 3],
    p: &mut [*mut c_void],
) -> Result<()> {
    let sym = match rows {
        16 => Hy41PfMoeGemmGrouped.symbol(),
        32 => "hy41_pf_moe_gemm_grouped_m32",
        _ => "hy41_pf_moe_gemm_grouped_m64",
    };
    let f = module.function(sym).map_err(err)?;
    unsafe { f.launch_raw(grid, [256, 1, 1], 0, st, p.as_mut_ptr(), std::ptr::null_mut()) }
        .map_err(err)
}

/// Hit 전문가 GPU 디스패치: 활성 표를 핀 `input`에 모아 `data`로 H2D 1회, gate_up→mid→down 체인 발행.
/// `bufs = [gu, mid, down, hit, y]`. 풀 실행 중(워커 기상 후) 메인 스레드 poll에서도 호출된다.
#[allow(clippy::too_many_arguments)]
fn hits_impl(
    input: &mut PinnedBuf<'_>,
    data: &DeviceBuf<'_>,
    st: &CudaStream<'_>,
    module: &CudaModule<'_>,
    bufs: [u64; 5],
    b: &RoutedBatch<'_>,
    m: usize,
    tab: &ActiveExpertTable,
    bus: &ActiveExpertTable,
    device_a8: Option<[u64; 3]>,
    direct: bool,
) -> Result<MoeAddrs> {
    let h = tab.gate[0].len() as u32;
    let s = bus.gate[0].len() as u32;
    let mut pos = 0usize;
    let base = data.as_raw();
    let mut append = |v: &[u8], align: usize| {
        pos = (pos + align - 1) & !(align - 1);
        let addr = base + pos as u64;
        input.as_mut_slice()[pos..pos + v.len()].copy_from_slice(v);
        pos += v.len();
        addr
    };
    for col in tab.gate.iter().chain(&tab.down) {
        append(bytes(col), 8);
    }
    let bus_tab = base + 96 * h as u64;
    for col in bus.gate.iter().chain(&bus.down) {
        append(bytes(col), 8);
    }
    // 가중치는 [Hit h | Scratch s][M] 연속 배치 → reduce 1회가 고정 순서로 합산한다.
    let weights = append(bytes(&tab.weights), 4);
    append(bytes(&bus.weights), 4);
    let [x, sc, su] = if h + s == 0 {
        [0; 3]
    } else {
        device_a8.unwrap_or_else(|| {
            [
                append(bytes(b.x), 16),
                append(bytes(b.scales), 4),
                append(bytes(b.sums), 4),
            ]
        })
    };
    let residual = b.residual.map_or(0, |r| append(bytes(r), 4));
    data.copy_from_host(&input.as_slice()[..pos], st).map_err(err)?;
    let addrs = MoeAddrs {
        hit_tab: base,
        bus_tab,
        weights,
        x,
        sc,
        su,
        gu: bufs[0],
        mid: bufs[1],
        down: bufs[2],
        hit: if direct { bufs[4] } else { bufs[3] },
        m: m as u32,
        h,
        s,
        residual,
    };
    if h > 0 {
        moe_chain(module, st, &addrs, addrs.hit_tab, h, 0)?;
    }
    if s == 0 {
        moe_reduce(module, st, &addrs)?;
    }
    Ok(addrs)
}

/// 테이블 `tab`의 전문가 `count`개를 [Hit|Scratch] 통합 버퍼의 `off`번째 위치부터 실행한다
/// (gate_up → mid → down). `off=0, count=h`(Scratch 없음)이면 기존 단일 경로와 주소가 같다.
fn moe_chain(
    module: &CudaModule<'_>,
    st: &CudaStream<'_>,
    a: &MoeAddrs,
    tab: u64,
    count: u32,
    off: u32,
) -> Result<()> {
    let (m, total) = (a.m as u64, (a.h + a.s) as u64);
    let o = off as u64;
    let down_tab = tab + 48 * count as u64;
    let gu = a.gu + o * m * 3072 * 4;
    let mid = a.mid + o * m * 1536;
    let scales = a.mid + total * m * 1536 + o * m * 48;
    let sums = a.mid + total * m * (1536 + 48) + o * m * 48;
    let down = a.down + o * m * 1536 * 4;
    let mm = a.m;
    launch_on(
        module,
        st,
        Hy41MoeProject,
        [24, count, 1],
        256,
        args![tab, a.x, a.sc, a.su, gu, mm, 3072i32],
    )?;
    launch_on(
        module,
        st,
        Hy41MoeMid,
        [12, a.m, count],
        128,
        args![down_tab, gu, mid, scales, sums],
    )?;
    launch_on(
        module,
        st,
        Hy41MoeProject,
        [12, count, 1],
        256,
        args![down_tab, mid, scales, sums, down, mm, 1536i32],
    )
}

/// [Hit|Scratch] 전 전문가를 고정 순서로 가중 합산해 `hit` 버퍼에 쓴다.
fn moe_reduce(module: &CudaModule<'_>, st: &CudaStream<'_>, a: &MoeAddrs) -> Result<()> {
    let total = a.h + a.s;
    launch_on(
        module,
        st,
        Hy41MoeReduce,
        [12, a.m, 1],
        128,
        args![a.down, a.weights, a.hit, total],
    )
}


/// 대배치 프리필 그룹 1개(`M<=16` 행)의 Top-16 라우팅과 A8 입력(호스트 뷰 + 장치 주소).
pub struct PrefillGroup<'a> {
    pub ids: &'a [u32],
    pub weights: &'a [f32],
    pub x: &'a [i8],
    pub scales: &'a [f32],
    pub sums: &'a [i32],
    /// 장치 A8 `[x, scales, sums]` 주소(그룹 전용 사본).
    pub a8: [u64; 3],
}

/// 대배치 프리필 실행 통계(누적).
#[derive(Default, Debug, Clone)]
pub struct PrefillStats {
    pub layers: u64,
    pub hit_experts: u64,
    pub bus_experts: u64,
    pub cpu_experts: u64,
    pub bus_bytes: u64,
    pub plan_ns: u64,
    pub bus_ns: u64,
    pub cpu_ns: u64,
    pub drain_ns: u64,
    /// PCW(프리필 PCIe 링 → VRAM 슬롯 D2D 승격) 횟수.
    pub pcw: u64,
    /// 선행 H2D: 버퍼 크기(MiB, 최근 할당)·할당 직후 VRAM 여유(MiB)·선행 전문가 수·바이트·
    /// bus 중 선행분으로 투입한 수·호스트 소요(어텐션 대기 중 복사+발행).
    pub pre_mib: u64,
    pub pre_free_mib: u64,
    pub pre_experts: u64,
    pub pre_bytes: u64,
    pub pre_used: u64,
    pub pre_ns: u64,
}

// 기존 디코드 gu/mid/down 버퍼가 수용하는 행 수. 전문가 하나는 분할하지 않는다.
const PF_ROWS: usize = MAX * HY41_MAX_M;

#[derive(Default)]
struct PfRoute {
    groups: usize,
    rows: Vec<(u32, f32)>,
}

type PfItem<'a> = (Slot, &'a PfRoute);

/// 한 층의 메타데이터 상한. 전문가당 테이블 96B, 배치당 CSR 오프셋과 정렬,
/// 배정당 (토큰, 전문가) 8B + (행, 가중치) 8B + 최대 타일 하나 12B.
fn pf_plan_bytes(nt: usize) -> usize {
    let experts = 512.min(nt * TOP);
    nt.div_ceil(HY41_MAX_M) * 24 + experts * (96 + (nt + 1) * 4 + 16) + nt * TOP * 28
}

/// 지연 할당하는 링, 작업 목록, 출력과 CPU 부분합의 실제 장치 크기.
pub(crate) fn pf_device_bytes(nt: usize, slot_len: usize) -> usize {
    prefill_slots() * slot_len + pf_plan_bytes(nt) + 2 * nt * D * 4
}

/// 대배치 프리필 전용 장치·핀 버퍼. PCIe 링은 2뱅크 교대(호스트 복사 ↔ H2D·GEMM 중첩).
struct PrefillBufs<'d> {
    groups: usize,
    bank_slots: usize,
    ring: DeviceBuf<'d>,
    stage: PinnedBuf<'d>,
    bank_ready: [CudaEvent<'d>; 2],
    bank_free: [CudaEvent<'d>; 2],
    tab_in: PinnedBuf<'d>,
    tab_dev: DeviceBuf<'d>,
    tab_pos: usize,
    copy_pool: Option<Hy41CpuExpertPool<'d>>,
    y: DeviceBuf<'d>,
    cpu: PinnedBuf<'d>,
    cpu_dev: DeviceBuf<'d>,
    cpu_ev: CudaEvent<'d>,
    cpu_used: bool,
}

/// 프리필 선행 H2D 버퍼. 어텐션 대기(호스트·PCIe 유휴) 중 다음 MoE 층의 비상주 전문가를 실길이로
/// 올려 두고, 라우팅 후 bus 몫 중 선행분은 같은 패스 구성에 PCIe 대기 없이 투입한다(산출 비트 동일).
/// 장치 버퍼는 프리필마다 할당·반납(디코드 VRAM 여유 원복), 핀 버퍼는 재사용한다.
struct PrefetchBufs<'d> {
    host: PinnedBuf<'d>,
    dev: Option<DeviceBuf<'d>>,
    /// 선행 H2D 완료(copy_st). 소비 패스는 st에서 대기, 핀 버퍼 재사용 전 호스트에서 대기.
    ready: CudaEvent<'d>,
    /// 현재 내용의 층과 전문가별 장치 슬롯(gate/down 테이블 열).
    layer: Option<u16>,
    map: HashMap<u16, Slot>,
}

/// `HY41_PF_PREFETCH_MIB`(기본 320, 0=끔): 선행 버퍼 요청 크기. 실제 크기는 할당 시점 여유 − 128 MiB 상한.
fn prefetch_request() -> usize {
    std::env::var("HY41_PF_PREFETCH_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(320)
        .min(4096)
        << 20
}
/// 선행 버퍼 할당 후 남길 VRAM 안전 여유.
const PREFETCH_MARGIN: usize = 128 << 20;
/// 선행 H2D 조각 크기: 다른 스트림의 작은 H2D가 CE에서 오래 줄 서지 않게 명령 경계를 둔다.
const PREFETCH_PIECE: usize = 2 << 20;

/// `HY41_PREFILL_SLOTS`(기본 24, 2뱅크 합계, 4..=64): 프리필 PCIe 링 슬롯 수.
fn prefill_slots() -> usize {
    std::env::var("HY41_PREFILL_SLOTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(24)
        .clamp(4, 64)
        & !1
}

pub struct Hy41ExpertCache<'d> {
    driver: &'d CudaDriver,
    st: CudaStream<'d>,
    copy_st: CudaStream<'d>,
    /// 장치 경로(`run_device`) 완료 이벤트. 소비 스트림이 GPU에서 대기해 층별 호스트 동기화를 없앤다.
    done: CudaEvent<'d>,
    module: CudaModule<'d>,
    pool: Hy41CpuExpertPool<'d>,
    tiers: Vec<Tier<'d>>,
    max_slot_len: usize,
    pending: Option<PendingPromote>,
    threshold: u32,
    counts: HashMap<Key, u32>,
    /// 진단 전용 `HY41_SKIP_CPU_MISS=1`: 미스 전문가를 CPU로 보내지 않고 버린다(VRAM-Only 실측).
    skip_cpu_miss: bool,
    /// 3-Way PCIe Scratch(`HY41_PCIE_3WAY`, 기본 1): 장치 슬롯 S개 + 동일 크기 Pinned 스테이징.
    /// 층마다 라우터 D2H 동기화가 직전 층 GPU 작업 완료를 보장하므로 1뱅크로 충분하다
    /// (전문가별 그룹 단위 H2D가 복사·전송을 파이프라인한다).
    scratch: Option<DeviceBuf<'d>>,
    staging: Option<PinnedBuf<'d>>,
    scratch_slots: usize,
    /// 동적 PCIe 분배율(`HY41_BUS_SHARE`=auto(기본, 시작 0.40) 또는 고정값 0..=0.85).
    bus_share: f32,
    bus_auto: bool,
    /// Spec 검증창(M>=4) LRU 보호(`HY41_PROTECT_LRU=1`, 기본 0). 실측(K=4, δ=0.02): 보호 시 승격
    /// 852→283회, Hit 46.8→40.9%, 라운드당 검증 269→300 ms로 역효과라 기본 비활성.
    protect_lru: bool,
    /// 디코드 중 승격/LRU 교체 활성 여부(`HY41_PROMOTE_DURING_DECODE=0`으로 정적 Hot 집합 고정).
    promote_during_decode: bool,
    /// Scratch H2D 완료(copy_st) / Scratch 소비 완료(st) / 승격 교체 보호(st) 이벤트.
    fetch_ev: CudaEvent<'d>,
    scr_ev: CudaEvent<'d>,
    evict_ev: CudaEvent<'d>,
    fetch_pending: bool,
    scratch_used: bool,
    /// Cache-Aware Routing 상주 마스크 `[41][512]` 핀 미러(1=GPU 슬롯 공개됨) + 장치 사본 + 층별 dirty.
    resident: PinnedBuf<'d>,
    resident_dev: DeviceBuf<'d>,
    resident_dirty: Vec<bool>,
    pub stats: CacheStats,
    /// 캐시 틱(층 호출마다 +1)과 처리 토큰 수(L1 기준). `decay_tokens`마다 빈도 반감.
    tick: u64,
    tokens: u64,
    decay_tokens: u64,
    /// PCW 층당 최대 승격 수(`HY41_PCW_K`, 기본 32. `HY41_PCW=0`이면 끔 = 0).
    pcw_k: usize,
    /// 디코드 bus 공짜 D2D 추가 승격: 층 호출당 최대 수(`HY41_BUS_PROMOTE_K`)와 bus 후보 최소 관측 수
    /// (`HY41_BUS_PROMOTE_MIN`), 기본 4 / 2. 이미 Scratch에 올라온 전문가라 추가 PCIe 0 B.
    bus_promote_k: usize,
    bus_promote_min: u32,
    /// 승격 후보를 항상 bus(Scratch)에 태운다(`HY41_PROMO_BUS=1` opt-in). S24 실측: 기본 bus auto에선
    /// 분배율이 후보를 이미 태워 이득 0(AR5 PB on 32.2/33.5 vs off 34.3/33.5 t/s, Hit 동일)이고
    /// fetch_late만 +34%라 기본은 끔. 고정 bus 분배율(예 0.2)에서만 pool −5%.
    promo_bus: bool,
    /// 대배치 프리필 전용 버퍼(최초 `run_prefill_layer`에서 지연 할당).
    pf: Option<PrefillBufs<'d>>,
    /// 프리필 선행 H2D 버퍼(최초 `prefetch_layer`에서 지연 할당).
    pre: Option<PrefetchBufs<'d>>,
    /// bus 패스 표를 copy_st로 올린 뒤 st가 대기하는 순서 이벤트.
    tab_ev: CudaEvent<'d>,
    pub pf_stats: PrefillStats,
    /// 대배치 프리필 CPU 희소 러너 스크래치.
    sparse: SparseScratch,
    /// CPU 고속 포맷 예산 슬랩(`enable_fast`, 기본 없음).
    fast: Option<FastSlab>,
    /// 슬랩 원본을 회수하지 않아 프리필 전송에 쓸 수 있는 경우만 참.
    pub(crate) pf_keep_streams: bool,
    /// 저-RAM Tier 2 저장소(`enable_tier2`, 기본 없음 = mmap 직접 참조).
    t2: Option<Tier2Store>,
    /// 원본 스트림 회수 슬랩 전문가의 비동기 승격 재조회(`enable_fast`에 리더를 주면 생성).
    fetch: Option<PromoteFetcher>,
    upload: PinnedBuf<'d>,
    input: PinnedBuf<'d>,
    result: PinnedBuf<'d>,
    data: DeviceBuf<'d>,
    gu: DeviceBuf<'d>,
    mid: DeviceBuf<'d>,
    down: DeviceBuf<'d>,
    hit: DeviceBuf<'d>,
    miss: DeviceBuf<'d>,
    y: DeviceBuf<'d>,
}
impl<'d> Hy41ExpertCache<'d> {
    /// budget은 슬롯 전용 바이트 예산. threshold는 서로 다른 배치에서의 최소 관측 횟수.
    /// `max_code >= 12`이고 예산이 충분하면 3단 코덱 계층(fq3p5 28% / fq5 67% / fq5p5 5%)으로
    /// VRAM 낭비를 줄여 동일 예산에 더 많은 전문가를 상주시킨다.
    pub fn new(d: &'d CudaDriver, budget: usize, max_code: u32, threshold: u32) -> Result<Self> {
        let max_len = slot_bytes(max_code)?;
        let mut spec = Vec::new();
        if max_code >= 13 && budget >= max_len * 32 {
            let s_len = slot_bytes(9)?; // fq1p75..fq3p5 (3.12 MiB)
            let m_len = slot_bytes(12)?; // fq4..fq5 (4.44 MiB)
            let l_len = max_len; // fq5p5 (4.89 MiB)
            let s_cap = ((budget * 28 / 100) / s_len).min(41 * 512);
            let l_cap = ((budget * 5 / 100) / l_len).max(1).min(41 * 512);
            let rem = budget.saturating_sub(s_cap * s_len + l_cap * l_len);
            let m_cap = (rem / m_len).min(41 * 512);
            spec.extend([(s_len, s_cap), (m_len, m_cap), (l_len, l_cap)]);
        } else if max_code >= 10 && budget >= max_len * 32 {
            let s_len = slot_bytes(9)?;
            let s_cap = ((budget * 30 / 100) / s_len).min(41 * 512);
            let rem = budget.saturating_sub(s_cap * s_len);
            let l_cap = (rem / max_len).max(1).min(41 * 512);
            spec.extend([(s_len, s_cap), (max_len, l_cap)]);
        } else {
            spec.push((max_len, (budget / max_len).min(41 * 512)));
        }
        Self::with_tiers(d, budget, &spec, max_len, threshold)
    }

    /// 실측 전문가 바이트 히스토그램 `(크기, 개수)`로 정확 다단 티어를 구성한다.
    /// `max_tiers`개 이하 연속 구간으로 패딩 낭비를 최소화하고(DP), 티어 용량은 소속 전문가 수에
    /// 비례(모든 티어 동일 상주율)시킨다. 슬롯·Scratch 상한은 모델 실측 최대 전문가 크기다.
    pub fn new_exact(
        d: &'d CudaDriver,
        budget: usize,
        hist: &[(usize, usize)],
        max_tiers: usize,
        threshold: u32,
    ) -> Result<Self> {
        let max_len = hist.iter().map(|h| h.0).max().ok_or("전문가 크기 히스토그램 비어 있음")?;
        let spec = exact_tier_spec(hist, max_tiers, budget);
        Self::with_tiers(d, budget, &spec, max_len, threshold)
    }

    fn with_tiers(
        d: &'d CudaDriver,
        budget: usize,
        spec: &[(usize, usize)],
        max_len: usize,
        threshold: u32,
    ) -> Result<Self> {
        if budget < max_len || threshold < 2 {
            return Err("슬롯 1개 이상, 승격 임계치 2 이상 필요".into());
        }
        let mem = |n| d.mem_alloc(n).map_err(err);
        let pin = |n| d.mem_host_alloc(n).map_err(err);
        let mut tiers = Vec::new();
        for &(len, cap) in spec {
            if cap > 0 {
                tiers.push(Tier {
                    slots: mem(cap * len)?,
                    slot_len: len,
                    lru: Lru::new(cap),
                });
            }
        }
        let space = 16 + MAX * (12 * 8 + 4 * HY41_MAX_M) + HY41_MAX_M * (D + 96) + OUT + 64;
        let three_way = std::env::var("HY41_PCIE_3WAY").ok().as_deref() != Some("0");
        let scratch_slots = std::env::var("HY41_PCIE_SCRATCH_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, HY41_MAX_COPY_GROUPS - 1);
        let fixed_share = std::env::var("HY41_BUS_SHARE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, BUS_SHARE_MAX));
        // 실측(4bpw, δ=0.02 4프롬프트 AR): LFU+PCW 기본 시 Hit 71.6→62.2% 회귀 → 기본 퇴거는 LRU(LFU opt-in).
        let lfu = std::env::var("HY41_EVICT_POLICY").ok().as_deref() == Some("lfu");
        for t in &mut tiers {
            t.lru.lfu = lfu;
        }
        let env_usize = |k: &str, d: usize| {
            std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(d)
        };
        // PCW 기본 활성(S24 실측, 3.05bpw AR5 δ0.02: K 0→16→32 Hit 83.42→83.62→84.07%, 첫 프롬프트
        // ko 77.95→83.30%). `HY41_PCW=0`으로 끄고 `HY41_PCW_K`(기본 32, 최대 64)로 층당 상한을 바꾼다.
        let pcw_k = if std::env::var("HY41_PCW").is_ok_and(|v| v.trim() == "0") {
            0
        } else {
            env_usize("HY41_PCW_K", PCW_K_DEFAULT).min(64)
        };
        // bus 공짜 D2D 추가 승격 기본 활성(S24 실측, 정식 히트맵 AR5 δ0.02 bus 0.2: Hit 83.42→84.91%,
        // pool 17.51→16.19 ms/tok, 27.5→29.6 t/s). K=2와 8이 동일(층당 bus 여분 ≈1)해 K=4, MIN=1은 Hit 동일이라 MIN=2.
        let bus_promote_k = env_usize("HY41_BUS_PROMOTE_K", BUS_PROMOTE_K_DEFAULT).min(HY41_MAX_COPY_GROUPS);
        let bus_promote_min = env_usize("HY41_BUS_PROMOTE_MIN", BUS_PROMOTE_MIN_DEFAULT).max(1) as u32;
        let decay_tokens = env_usize("HY41_DECAY_TOKENS", 512).max(16) as u64;
        let image = embedded_cubin(Hy41MoeProject.artifact_stem()).ok_or("Hy41 MoE cubin 누락")?;
        let st0 = d.stream_create(1).map_err(err)?;
        Ok(Self {
            driver: d,
            st: d.stream_create(1).map_err(err)?,
            copy_st: d.stream_create(1).map_err(err)?,
            // CU_EVENT_DISABLE_TIMING(0x2): 순서 보장 전용.
            done: d.event_create(0x2).map_err(err)?,
            module: d.module_load_data(image).map_err(err)?,
            pool: Hy41CpuExpertPool::pinned(d)?,
            tiers,
            max_slot_len: max_len,
            pending: None,
            threshold,
            counts: HashMap::new(),
            skip_cpu_miss: std::env::var("HY41_SKIP_CPU_MISS").is_ok_and(|v| v == "1"),
            scratch: if three_way {
                Some(mem(scratch_slots * max_len)?)
            } else {
                None
            },
            staging: if three_way {
                Some(pin(scratch_slots * max_len)?)
            } else {
                None
            },
            scratch_slots,
            bus_share: fixed_share.unwrap_or(0.40),
            bus_auto: fixed_share.is_none(),
            protect_lru: std::env::var("HY41_PROTECT_LRU").is_ok_and(|v| v == "1"),
            promote_during_decode: !std::env::var("HY41_PROMOTE_DURING_DECODE")
                .is_ok_and(|v| v.trim() == "0"),
            fetch_ev: d.event_create(0x2).map_err(err)?,
            scr_ev: d.event_create(0x2).map_err(err)?,
            evict_ev: d.event_create(0x2).map_err(err)?,
            fetch_pending: false,
            scratch_used: false,
            resident: {
                let mut p = pin(RESIDENT_BYTES)?;
                p.as_mut_slice().fill(0);
                p
            },
            resident_dev: {
                let buf = mem(RESIDENT_BYTES)?;
                buf.copy_from_host(&[0u8; RESIDENT_BYTES], &st0).map_err(err)?;
                st0.synchronize().map_err(err)?;
                buf
            },
            resident_dirty: vec![false; RESIDENT_LAYERS],
            stats: CacheStats::default(),
            tick: 0,
            tokens: 0,
            decay_tokens,
            pcw_k,
            bus_promote_k,
            bus_promote_min,
            promo_bus: std::env::var("HY41_PROMO_BUS").is_ok_and(|v| v.trim() == "1"),
            pf: None,
            pre: None,
            tab_ev: d.event_create(0x2).map_err(err)?,
            pf_stats: PrefillStats::default(),
            sparse: SparseScratch::default(),
            fast: None,
            pf_keep_streams: false,
            t2: None,
            fetch: None,
            upload: pin(max_len)?,
            input: pin(space)?,
            result: pin(OUT)?,
            data: mem(space)?,
            gu: mem(MAX * OUT * 2)?,
            mid: mem(MAX * HY41_MAX_M * (D + 96))?,
            down: mem(MAX * OUT)?,
            hit: mem(OUT)?,
            miss: mem(OUT)?,
            y: mem(OUT)?,
        })
    }

    /// CPU 고속 포맷 슬랩을 붙인다(이후 CPU 미스는 변환 완료분부터 Q6/Q5 직결 실행).
    /// `fetch`: 슬랩이 원본 스트림을 회수할 때 승격용 O_DIRECT 재조회기.
    pub fn enable_fast(&mut self, slab: FastSlab, fetch: Option<PromoteFetcher>) {
        self.fast = Some(slab);
        self.fetch = fetch;
    }

    /// 비동기 승격 재조회 (요청, 사용, 버림) 수.
    pub fn fetch_stats(&self) -> (u64, u64, u64) {
        self.fetch.as_ref().map_or((0, 0, 0), |f| (f.requested, f.used, f.dropped))
    }

    /// 저-RAM Tier 2 저장소를 붙인다(이후 미스 전문가는 Warm RAM 또는 O_DIRECT 복사본으로 실행).
    pub fn enable_tier2(&mut self, store: Tier2Store) {
        self.t2 = Some(store);
    }

    pub fn fast_slab(&self) -> Option<&FastSlab> {
        self.fast.as_ref()
    }
    pub fn fast_slab_mut(&mut self) -> Option<&mut FastSlab> {
        self.fast.as_mut()
    }
    pub fn tier2(&self) -> Option<&Tier2Store> {
        self.t2.as_ref()
    }
    pub fn tier2_mut(&mut self) -> Option<&mut Tier2Store> {
        self.t2.as_mut()
    }

    /// GPU 슬롯에 공개된 전문가인지(LRU 갱신 없음).
    pub fn contains(&self, layer: u16, id: u16) -> bool {
        self.tiers.iter().any(|t| t.lru.index.contains_key(&(layer, id)))
    }

    /// 백그라운드 변환을 멈춘다. 소스 mmap(팩) 해제 전에 호출해야 한다.
    pub fn shutdown_background(&mut self) {
        if let Some(f) = self.fast.as_mut() {
            f.shutdown();
        }
        if let Some(f) = self.fetch.as_mut() {
            f.shutdown();
        }
    }

    /// 전체 계층 합산 GPU 슬롯 수용량.
    pub fn total_capacity(&self) -> usize {
        self.tiers.iter().map(|t| t.lru.capacity).sum()
    }

    fn tier_for_size(&self, size: usize) -> Option<usize> {
        self.tiers.iter().position(|t| size <= t.slot_len)
    }

    /// 층 호출 1회 진입: 틱 증가, L1에서 토큰 수 누적·경계 통과 시 빈도 반감.
    fn advance(&mut self, layer: u16, m: usize) {
        self.tick += 1;
        if layer == 1 {
            let before = self.tokens / self.decay_tokens;
            self.tokens += m as u64;
            let n = (self.tokens / self.decay_tokens - before) as u32;
            if n > 0 {
                for t in &mut self.tiers {
                    t.lru.decay(n);
                }
            }
        }
        for t in &mut self.tiers {
            t.lru.now = self.tick;
        }
    }

    /// 슬롯 조회(히트 시 최근 사용 갱신 + 빈도 `uses` 가산).
    fn lookup_slot(&mut self, key: Key, uses: u32) -> Option<Slot> {
        for tier in &mut self.tiers {
            if let Some(&i) = tier.lru.index.get(&key) {
                tier.lru.touch(i);
                let s = &mut tier.lru.slots[i];
                s.freq = s.freq.saturating_add(uses);
                return Some(*s);
            }
        }
        None
    }

    /// 비동기 copy_st에서 진행 중인 직전 승격 H2D를 확정해 LRU 인덱스에 공개한다.
    pub fn flush_promotions(&mut self) -> Result<()> {
        if let Some(p) = self.pending.take() {
            self.copy_st.synchronize().map_err(err)?;
            let tier = &mut self.tiers[p.tier];
            tier.lru.slots[p.slot_idx].key = Some(p.key);
            tier.lru.index.insert(p.key, p.slot_idx);
            self.counts.remove(&p.key);
            self.set_resident(p.key, 1);
        }
        Ok(())
    }

    /// 상주 마스크 1바이트를 갱신하고 해당 층을 dirty로 표시한다(층 1..=41만 대상).
    fn set_resident(&mut self, (layer, id): Key, v: u8) {
        let (l, e) = (layer as usize, id as usize);
        if !(1..=RESIDENT_LAYERS).contains(&l) || e >= 512 {
            return;
        }
        let i = (l - 1) * 512 + e;
        if self.resident.as_slice()[i] != v {
            self.resident.as_mut_slice()[i] = v;
            self.resident_dirty[l - 1] = true;
        }
    }

    /// `layer`(1..=41)의 장치 상주 마스크 주소. dirty면 해당 층 512 B만 `st`에 비동기 H2D로 갱신한다.
    /// 핀 미러는 같은 `st`의 다음 동기화(E2E: 라우터 D2H 동기화) 전까지 이 층 행을 수정하지 않는다.
    pub fn resident_mask_for(&mut self, layer: usize, st: &CudaStream<'_>) -> Result<u64> {
        if !(1..=RESIDENT_LAYERS).contains(&layer) {
            return Err(format!("상주 마스크 층 범위 오류: {layer}"));
        }
        let off = (layer - 1) * 512;
        let dev = self.resident_dev.as_raw() + off as u64;
        if std::mem::take(&mut self.resident_dirty[layer - 1]) {
            self.driver
                .memcpy_h2d_async_at(dev, &self.resident.as_slice()[off..off + 512], st)
                .map_err(err)?;
        }
        Ok(dev)
    }

    /// 호스트 미러 기준 상주 전문가 수(진단).
    pub fn resident_count(&self) -> usize {
        self.resident.as_slice().iter().filter(|&&b| b != 0).count()
    }

    /// 승격 대상 슬롯(또는 Scratch 슬롯) `base`에 전문가를 배치할 때의 테이블 열과 복사 파트.
    /// 배치 순서는 gate(streams, rows, out_signs, in_signs) → down(동일)이며 승격 슬롯·Scratch 공용이다.
    fn slot_layout<'e>(ex: Expert<'e>, base: u64) -> SlotLayout<'e> {
        let mut parts = [(&[][..], 0usize); 8];
        let mut offset = 0usize;
        let mut cols = [[0u64; 6]; 2];
        for (pi, p) in [ex.gate_up, ex.down].into_iter().enumerate() {
            for (col, src) in [p.streams, p.rows, p.out_signs, p.in_signs]
                .into_iter()
                .enumerate()
            {
                cols[pi][col] = if src.is_empty() { 0 } else { base + offset as u64 };
                parts[pi * 4 + col] = (src, offset);
                offset += src.len();
            }
            cols[pi][4] = p.code as u64;
            cols[pi][5] = p.unit.to_bits() as u64;
        }
        SlotLayout {
            gate: cols[0],
            down: cols[1],
            parts,
            len: offset,
        }
    }

    fn admit_inner(&mut self, layer: u16, id: u16, ex: Expert<'_>, sync_now: bool) -> Result<()> {
        let t_admit = Instant::now();
        let r = self.admit_body(layer, id, ex, sync_now);
        self.stats.admit_ns += t_admit.elapsed().as_nanos() as u64;
        r
    }

    fn admit_body(&mut self, layer: u16, id: u16, ex: Expert<'_>, sync_now: bool) -> Result<()> {
        // 직전 승격 H2D(약 0.38 ms)는 다음 층 계산(수 ms) 중 이미 완료됨 → upload 핀 버퍼 안전 회수.
        let t_sync = Instant::now();
        self.flush_promotions()?;
        self.stats.admit_sync_ns += t_sync.elapsed().as_nanos() as u64;
        let key = (layer, id);
        if self.lookup_slot(key, 0).is_some() {
            return Ok(());
        }
        ex.validate()?;
        let size = expert_bytes(ex);
        let ti = self.tier_for_size(size).ok_or("전문가 슬롯 크기 초과")?;
        let tier = &mut self.tiers[ti];
        // 티어가 꽉 차 교체가 발생할 때만 컴퓨트 스트림의 구 슬롯 읽기가 끝났음을 보장.
        if tier.lru.slots.len() >= tier.lru.capacity {
            let t_sync = Instant::now();
            self.st.synchronize().map_err(err)?;
            self.stats.admit_sync_ns += t_sync.elapsed().as_nanos() as u64;
        }
        let t_copy = Instant::now();
        let (i, evicted) = tier.lru.reserve_evict();
        let base = tier.slots.as_raw() + (i * tier.slot_len) as u64;
        let lay = Self::slot_layout(ex, base);
        for (src, off) in lay.parts {
            self.upload.as_mut_slice()[off..off + src.len()].copy_from_slice(src);
        }
        let slot = &mut tier.lru.slots[i];
        slot.gate = lay.gate;
        slot.down = lay.down;
        slot.freq = 1;
        self.stats.admit_copy_ns += t_copy.elapsed().as_nanos() as u64;
        self.driver
            .memcpy_h2d_async_at(base, &self.upload.as_slice()[..lay.len], &self.copy_st)
            .map_err(err)?;
        self.pending = Some(PendingPromote {
            tier: ti,
            slot_idx: i,
            key,
        });
        if let Some(old) = evicted {
            self.set_resident(old, 0);
        }
        self.stats.promotions += 1;
        if sync_now {
            self.flush_promotions()?;
        }
        Ok(())
    }

    /// 해당 전문가가 들어갈 티어에 빈 슬롯이 있는지(교체 없이 수용 가능한지).
    pub fn has_free_slot_for(&self, ex: Expert<'_>) -> bool {
        self.tier_for_size(expert_bytes(ex))
            .is_some_and(|ti| self.tiers[ti].lru.slots.len() < self.tiers[ti].lru.capacity)
    }

    /// 티어별 잔여 빈 슬롯 수(`preload_hot` 빈도순 사전 선별용).
    pub fn tier_free_counts(&self) -> Vec<usize> {
        self.tiers
            .iter()
            .map(|t| t.lru.capacity.saturating_sub(t.lru.slots.len()))
            .collect()
    }

    /// 전문가 바이트 크기에 대응하는 티어 인덱스(메타 전용, 데이터 접근 없음).
    pub fn tier_index_for(&self, ex: Expert<'_>) -> Option<usize> {
        self.tier_for_size(expert_bytes(ex))
    }

    /// 동기 워밍업/승격(호출 즉시 GPU LRU에서 히트 가능).
    pub fn admit(&mut self, layer: u16, id: u16, ex: Expert<'_>) -> Result<()> {
        self.admit_inner(layer, id, ex, true)
    }

    /// 현재 동적 PCIe 분배율 `bus_share`(0.0..=0.85).
    pub fn bus_share(&self) -> f32 {
        self.bus_share
    }

    /// 3-Way(GPU Hit ∥ PCIe Scratch ∥ CPU) 활성 여부.
    pub fn three_way(&self) -> bool {
        self.scratch.is_some()
    }

    /// PCIe 정책 변경: `enabled=false`면 Scratch를 해제해 순수 CPU 행 분할로 고정,
    /// `fixed_share=Some(v)`면 동적 피드백을 끄고 분배율을 고정한다(A/B·정합 검증용).
    pub fn set_pcie_policy(&mut self, enabled: bool, fixed_share: Option<f32>) -> Result<()> {
        self.copy_st.synchronize().map_err(err)?;
        self.st.synchronize().map_err(err)?;
        self.fetch_pending = false;
        self.scratch_used = false;
        if !enabled {
            self.scratch = None;
            self.staging = None;
        } else if self.scratch.is_none() {
            return Err("PCIe Scratch가 생성 시 비활성(HY41_PCIE_3WAY=0)".into());
        }
        if let Some(v) = fixed_share {
            self.bus_share = v.clamp(0.0, BUS_SHARE_MAX);
            self.bus_auto = false;
        }
        Ok(())
    }

    /// 승격 슬롯을 확보하고(교체 키 비공개 처리) 슬롯 테이블 열을 기록한다. 반환: (티어, 슬롯, 주소, 길이).
    fn reserve_promote_slot(&mut self, ex: Expert<'_>) -> Result<(usize, usize, u64, usize)> {
        let ti = self
            .tier_for_size(expert_bytes(ex))
            .ok_or("전문가 슬롯 크기 초과")?;
        let tier = &mut self.tiers[ti];
        let (i, evicted) = tier.lru.reserve_evict();
        let base = tier.slots.as_raw() + (i * tier.slot_len) as u64;
        let lay = Self::slot_layout(ex, base);
        tier.lru.slots[i].gate = lay.gate;
        tier.lru.slots[i].down = lay.down;
        if let Some(old) = evicted {
            self.set_resident(old, 0);
        }
        self.stats.promotions += 1;
        Ok((ti, i, base, lay.len))
    }

    fn launch(
        &self,
        id: KernelId,
        grid: [u32; 3],
        threads: u32,
        p: &mut [*mut c_void],
    ) -> Result<()> {
        launch_on(&self.module, &self.st, id, grid, threads, p)
    }

    fn hits(
        &mut self,
        b: &RoutedBatch<'_>,
        m: usize,
        tab: &ActiveExpertTable,
        bus: &ActiveExpertTable,
        device_a8: Option<[u64; 3]>,
        direct: bool,
    ) -> Result<MoeAddrs> {
        let bufs = [self.gu.as_raw(), self.mid.as_raw(), self.down.as_raw(), self.hit.as_raw(), self.y.as_raw()];
        hits_impl(&mut self.input, &self.data, &self.st, &self.module, bufs, b, m, tab, bus, device_a8, direct)
    }

    /// resolve는 캐시 미스에 대해서만 호출한다. 예를 들어 층별 테이블의
    /// resolve(pack,id)를 호출한 뒤 두 투영을 try_into()로 변환한다.
    pub fn run<'a>(
        &mut self,
        b: &RoutedBatch<'_>,
        resolve: impl FnMut(usize) -> Result<Expert<'a>>,
        y: &mut [f32],
    ) -> Result<()> {
        self.execute(b, resolve, Some(y), None, false)
    }

    /// GPU에 이미 준비된 FITQ2 A8 스크래치를 재사용한다. CPU에는 같은 값의
    /// 호스트 뷰를 넘긴다. 결과는 GPU에 유지되며 유효 범위는 앞쪽 M×1536개다.
    /// 호스트 동기화 없이 반환하고 `consumer` 스트림이 완료 이벤트를 GPU에서 대기한다.
    /// 핀 버퍼(`input`/`result`) 재사용은 다음 호출 전 소비 스트림 동기화가 보장해야 한다
    /// (E2E는 다음 층 라우터 D2H 직전 동기화로 충족).
    pub fn run_device<'a>(
        &mut self,
        b: &RoutedBatch<'_>,
        resolve: impl FnMut(usize) -> Result<Expert<'a>>,
        a8: &DeviceBuf<'_>,
        max_rows: usize,
        max_k: usize,
        consumer: &CudaStream<'_>,
    ) -> Result<&DeviceBuf<'d>> {
        let (_, s, u, need) = crate::fitq2_exec::fitq2_a8_scratch_layout(max_rows, max_k)?;
        if max_rows < b.rows()? || max_k < D || a8.len() < need {
            return Err("A8 장치 버퍼 크기 오류".into());
        }
        let x = a8.as_raw();
        self.run_device_a8(b, resolve, [x, x + s, x + u], consumer)
    }

    /// 라우팅 D2H 완료 후 같은 A8을 재사용한다. 주소 수명은 run_device와 같다.
    pub(crate) fn run_device_a8<'a>(
        &mut self,
        b: &RoutedBatch<'_>,
        resolve: impl FnMut(usize) -> Result<Expert<'a>>,
        a8: [u64; 3],
        consumer: &CudaStream<'_>,
    ) -> Result<&DeviceBuf<'d>> {
        self.execute(b, resolve, None, Some(a8), false)?;
        consumer.wait_event(&self.done).map_err(err)?;
        Ok(&self.y)
    }

    fn execute<'a>(
        &mut self,
        b: &RoutedBatch<'_>,
        mut resolve: impl FnMut(usize) -> Result<Expert<'a>>,
        y: Option<&mut [f32]>,
        device_a8: Option<[u64; 3]>,
        serial: bool,
    ) -> Result<()> {
        let m = b.rows()?;
        if y.as_ref().is_some_and(|v| v.len() != m * D) {
            return Err("Hy41 출력 크기 오류".into());
        }
        // 직전 승격이 동일 층(단일 층 반복·다음 토큰 진입)이면 H2D 완료를 확정해 즉시 히트 반영.
        if self.pending.as_ref().is_some_and(|p| p.key.0 == b.layer) {
            self.flush_promotions()?;
        }
        // 같은 전문가가 여러 토큰에 등장해도 디코드는 한 번. 토큰 간 합산 순서는 불변.
        let mut routes = std::collections::BTreeMap::new();
        for (i, (&id, &w)) in b.ids.iter().zip(b.weights).enumerate() {
            if w == 0.0 {
                continue;
            }
            routes.entry(id as u16).or_insert([0f32; HY41_MAX_M])[i / TOP] += w;
        }
        self.advance(b.layer, m);
        let mut active = ActiveExpertTable::default();
        let mut misses: Vec<MissExpert<'a>> = Vec::new();
        for (id, w) in routes {
            let key = (b.layer, id);
            let uses = w[..m].iter().filter(|&&v| v != 0.0).count().max(1) as u32;
            if let Some(slot) = self.lookup_slot(key, uses) {
                active.push(slot, &w[..m]);
                self.stats.hits += 1;
            } else if self.skip_cpu_miss {
                self.stats.misses += 1;
            } else {
                let t_res = Instant::now();
                let ex = resolve(id as usize)?;
                ex.validate()?;
                let bytes = expert_bytes(ex);
                self.stats.misses += 1;
                self.stats.miss_bytes += bytes as u64;
                let nt = w[..m].iter().filter(|&&v| v != 0.0).count() as u32;
                let c = self.counts.entry(key).or_default();
                *c = c.saturating_add(nt.max(1));
                misses.push(MissExpert {
                    id,
                    ex,
                    w,
                    nt,
                    bytes,
                    cnt: *c,
                });
                self.stats.resolve_ns += t_res.elapsed().as_nanos() as u64;
            }
        }

        // 저-RAM Tier 2: 미스 전문가 mmap 뷰 → Warm RAM 또는 O_DIRECT 아레나 복사본(페이지캐시 0 B).
        let mut stable = vec![true; misses.len()];
        if let Some(t2) = self.t2.as_mut() {
            let (c0, w0) = (t2.stats.cold_reads, t2.stats.warm_hits);
            let r = t2.reader();
            let (b0, n0) = (
                r.bytes.load(std::sync::atomic::Ordering::Relaxed),
                r.ns.load(std::sync::atomic::Ordering::Relaxed),
            );
            let mut items: Vec<(Key, &mut Expert<'a>)> =
                misses.iter_mut().map(|x| ((b.layer, x.id), &mut x.ex)).collect();
            stable = t2.materialize(&mut items)?;
            let r = t2.reader();
            self.stats.t2_cold += t2.stats.cold_reads - c0;
            self.stats.t2_warm += t2.stats.warm_hits - w0;
            self.stats.t2_bytes += r.bytes.load(std::sync::atomic::Ordering::Relaxed) - b0;
            self.stats.t2_ns += r.ns.load(std::sync::atomic::Ordering::Relaxed) - n0;
        }
        // 고속 포맷 준비 여부: 고속 전문가는 CPU 고정(3-Way 버스·승격 제외, 동적 bus_share가 나머지를 재분배).
        if let Some(f) = self.fast.as_mut() {
            f.poll();
        }
        let fast_ready: Vec<bool> = misses
            .iter()
            .map(|x| self.fast.as_ref().is_some_and(|f| f.contains((b.layer, x.id))))
            .collect();

        // 승격 후보 1개: 높은 빈도 우선, 동률 시 낮은 ID(결정론적). Spec 검증창(M>=4)은
        // LRU 보호: 빈 슬롯이 있을 때만 승격해 burst 미스가 따뜻한 슬롯을 밀어내지 않게 한다.
        let lru_ok = !(self.protect_lru && m >= 4);
        let mut promo = if self.promote_during_decode {
            misses
                .iter()
                .enumerate()
                .filter(|(_, x)| {
                    x.cnt >= self.threshold
                        && x.bytes <= self.max_slot_len
                        && (lru_ok || self.has_free_slot_for(x.ex))
                })
                .min_by(|(_, a), (_, b)| b.cnt.cmp(&a.cnt).then_with(|| a.id.cmp(&b.id)))
                .map(|(i, _)| i)
        } else {
            None
        };

        // 원본 스트림을 회수한 슬랩 전문가는 이번에 승격하지 않고 비동기 재조회를 건다. 이번 호출에
        // 승격이 없으면 완료된 재조회 1건을 기존 업로드 경로로 승격한다(층 무관, 키 명시).
        let mut _fetched_hold = None;
        let mut ext_promo: Option<(Key, Expert<'a>)> = None;
        if let (Some(i), Some(f)) = (promo, self.fetch.as_mut()) {
            if fast_ready[i] {
                unsafe { f.request((b.layer, misses[i].id), misses[i].ex) };
                promo = None;
            }
        }
        if self.promote_during_decode && promo.is_none() {
            while let Some((k, reg, ex)) = self.fetch.as_mut().and_then(|f| f.take()) {
                if self.contains(k.0, k.1) || expert_bytes(ex) > self.max_slot_len {
                    if let Some(f) = self.fetch.as_ref() {
                        f.recycle(reg);
                    }
                    continue;
                }
                if let Some(f) = self.fetch.as_mut() {
                    f.used += 1;
                }
                ext_promo = Some((k, unsafe { std::mem::transmute::<Expert<'static>, Expert<'a>>(ex) }));
                _fetched_hold = Some(reg);
                break;
            }
        }

        // 3-Way 분배: 우선순위(승격 후보 → 공유 토큰 수↓ → blob 크기↑ → 빈도↓ → ID↑) 앞쪽
        // adaptive_bus_count개를 PCIe Scratch로, 나머지를 CPU 행 분할로 보낸다.
        let mut on_bus = vec![false; misses.len()];
        let mut bus_idx: Vec<usize> = Vec::new();
        if self.scratch.is_some() {
            // 승격 후보는 어차피 PCIe로 같은 바이트를 올리므로 bus에 태워 GPU가 계산하고 D2D로 승격한다
            // (`HY41_PROMO_BUS=1` opt-in: CPU 계산 + 별도 H2D 업로드 이중 지불 제거).
            let floor = usize::from(self.promo_bus && promo.is_some());
            let want = adaptive_bus_count(misses.len(), self.bus_share).max(floor).min(self.scratch_slots);
            let mut order: Vec<usize> = (0..misses.len()).collect();
            order.sort_by(|&i, &j| {
                let (a, b) = (&misses[i], &misses[j]);
                (promo != Some(i))
                    .cmp(&(promo != Some(j)))
                    .then(b.nt.cmp(&a.nt))
                    .then(a.bytes.cmp(&b.bytes))
                    .then(b.cnt.cmp(&a.cnt))
                    .then(a.id.cmp(&b.id))
            });
            for i in order {
                if bus_idx.len() >= want {
                    break;
                }
                if misses[i].bytes <= self.max_slot_len && !fast_ready[i] {
                    on_bus[i] = true;
                    bus_idx.push(i);
                }
            }
            // 선택은 우선순위, 실행·합산 순서는 ID 순(misses는 ID 오름차순)으로 고정한다.
            bus_idx.sort_unstable();
        }
        let mut bus = ActiveExpertTable::default();
        let mut bus_lens: Vec<usize> = Vec::new();
        let mut copies: Vec<CopyTask> = Vec::new();
        let slot_len = self.max_slot_len;
        if !bus_idx.is_empty() {
            // 직전 층 스테이징 H2D 완료 확인(정상 흐름에선 이미 완료 → query로 동기화 호출 생략).
            if self.fetch_pending {
                if !self.fetch_ev.query().map_err(err)? {
                    self.fetch_ev.synchronize().map_err(err)?;
                }
                self.fetch_pending = false;
            }
            let scr = self.scratch.as_ref().map_or(0, |s| s.as_raw());
            let stage = self
                .staging
                .as_ref()
                .map_or(std::ptr::null_mut(), |p| p.as_mut_ptr().cast::<u8>());
            for (g, &i) in bus_idx.iter().enumerate() {
                let lay = Self::slot_layout(misses[i].ex, scr + (g * slot_len) as u64);
                bus.push(
                    Slot {
                        gate: lay.gate,
                        down: lay.down,
                        ..Slot::default()
                    },
                    &misses[i].w[..m],
                );
                push_copies(&mut copies, &lay, unsafe { stage.add(g * slot_len) }, g);
                bus_lens.push(lay.len);
            }
            self.stats.bus_experts += bus_idx.len() as u64;
        }
        // 승격 후보가 CPU 쪽이면 스테이징 업로드 복사도 풀 워커가 병렬 처리한다.
        let mut promo_upload_len = 0usize;
        let upload_src = match promo {
            Some(i) if !on_bus[i] => Some(misses[i].ex),
            None => ext_promo.map(|(_, ex)| ex),
            _ => None,
        };
        if let Some(src) = upload_src {
            self.flush_promotions()?;
            let lay = Self::slot_layout(src, 0);
            push_copies(
                &mut copies,
                &lay,
                self.upload.as_mut_ptr().cast::<u8>(),
                HY41_MAX_COPY_GROUPS - 1,
            );
            promo_upload_len = lay.len;
        }
        let mut n_fast = 0u64;
        let cold: Vec<ColdExpertJob> = misses
            .iter()
            .enumerate()
            .filter(|(i, _)| !on_bus[*i])
            .map(|(i, x)| {
                let (gu, dn) = (x.ex.gate_up.cpu(2 * D), x.ex.down.cpu(D));
                let (gu, dn) = match self.fast.as_mut() {
                    Some(f) => match f.lookup((b.layer, x.id), &gu, &dn) {
                        Some(p) => {
                            n_fast += 1;
                            p
                        }
                        None => {
                            // Lazy On-First-Miss: 수명이 안정적인 소스(mmap·Warm RAM)만 백그라운드 변환.
                            if stable[i] {
                                unsafe { f.request((b.layer, x.id), gu, dn) };
                            }
                            (gu, dn)
                        }
                    },
                    None => (gu, dn),
                };
                ColdExpertJob::new(gu, dn).with_weights(&x.w[..m])
            })
            .collect();
        self.stats.cpu_experts += cold.len() as u64;
        self.stats.fast_cpu += n_fast;

        let compute = (|| {
            // CPU 합산과 잔차가 없으면 최종 버퍼에 직접 축약한다.
            let direct = cold.is_empty() && b.residual.is_none();
            let pooled = !cold.is_empty() || !copies.is_empty();
            // 풀이 돌면 Hit GPU 디스패치(표 H2D + gate_up/mid/down 런치)를 워커 기상 직후 첫 poll에서
            // 발행해 호스트 API 시간을 CPU Cold 계산 뒤로 숨긴다(직렬·풀 미사용 시 기존 순서, 스트림 순서 동일).
            let mut addrs_opt = if !pooled || serial {
                Some(self.hits(b, m, &active, &bus, device_a8, direct)?)
            } else {
                None
            };
            if serial {
                self.st.synchronize().map_err(err)?;
            }
            let len = m * D * 4;
            let mut miss = 0u64;
            let s = bus_idx.len();
            if pooled {
                if s > 0 && self.scratch_used {
                    // 직전 Scratch 소비(GPU) 완료 후에만 덮어쓴다(GPU 측 대기, 호스트 무차단).
                    self.copy_st.wait_event(&self.scr_ev).map_err(err)?;
                }
                let out = unsafe {
                    std::slice::from_raw_parts_mut(self.result.as_mut_ptr().cast::<f32>(), m * D)
                };
                let mut req = ColdBatchRequest {
                    m_tokens: m,
                    experts: &cold,
                    x_i8: b.x,
                    scale_a: b.scales,
                    sum_a: b.sums,
                    y_out: out,
                };
                let Self {
                    ref mut pool,
                    driver,
                    ref st,
                    ref copy_st,
                    ref fetch_ev,
                    ref scr_ev,
                    ref module,
                    ref staging,
                    ref scratch,
                    ref mut stats,
                    ref mut input,
                    ref data,
                    ref gu,
                    ref mid,
                    ref down,
                    ref hit,
                    y: ref y_dev,
                    ..
                } = *self;
                let bufs = [gu.as_raw(), mid.as_raw(), down.as_raw(), hit.as_raw(), y_dev.as_raw()];
                let mut next_g = 0usize;
                let mut launched = s == 0;
                let mut fail: Option<String> = None;
                let poll = |done: &dyn Fn(usize) -> bool| {
                    if fail.is_some() {
                        return;
                    }
                    if addrs_opt.is_none() {
                        match hits_impl(input, data, st, module, bufs, b, m, &active, &bus, device_a8, direct) {
                            Ok(a) => addrs_opt = Some(a),
                            Err(e) => {
                                fail = Some(e);
                                return;
                            }
                        }
                    }
                    if launched {
                        return;
                    }
                    let Some(addrs) = addrs_opt.as_ref() else {
                        return;
                    };
                    let r = (|| -> Result<()> {
                        let (Some(stg), Some(scr)) = (staging.as_ref(), scratch.as_ref()) else {
                            return Err("PCIe Scratch 미할당".into());
                        };
                        while next_g < s && done(next_g) {
                            let off = next_g * slot_len;
                            // 워커가 다른 그룹 구간을 쓰는 중이므로 완료된 구간만 슬라이스로 만든다.
                            let src = unsafe {
                                std::slice::from_raw_parts(stg.as_ptr().cast::<u8>().add(off), bus_lens[next_g])
                            };
                            driver
                                .memcpy_h2d_async_at(scr.as_raw() + off as u64, src, copy_st)
                                .map_err(err)?;
                            next_g += 1;
                        }
                        if next_g == s {
                            fetch_ev.record(copy_st).map_err(err)?;
                            st.wait_event(fetch_ev).map_err(err)?;
                            moe_chain(module, st, addrs, addrs.bus_tab, addrs.s, addrs.h)?;
                            moe_reduce(module, st, addrs)?;
                            scr_ev.record(st).map_err(err)?;
                            launched = true;
                        }
                        Ok(())
                    })();
                    if let Err(e) = r {
                        fail = Some(e);
                    }
                };
                let f0 = faults();
                let t_pool = Instant::now();
                let ps = unsafe { pool.run_layer_with(b.layer as u32, &mut req, &copies, poll) }?;
                stats.pool_ns += t_pool.elapsed().as_nanos() as u64;
                let f1 = faults();
                stats.pool_minflt += f1.0.saturating_sub(f0.0);
                stats.pool_majflt += f1.1.saturating_sub(f0.1);
                stats.pool_busy_ns += ps.busy_ns;
                stats.pool_barrier_ns += ps.barrier_ns;
                stats.pool_wake_ns += ps.wakeup_ns;
                stats.miss_layers += 1;
                if let Some(e) = fail {
                    return Err(e);
                }
                if !launched {
                    return Err("PCIe Scratch 발행 누락".into());
                }
                if s > 0 {
                    self.scratch_used = true;
                    self.fetch_pending = true;
                    // 동적 bus_share(zero-sync): CPU 완료 시점에 PCIe가 아직 복사 중이면 PCIe가 느림.
                    let ready = self.fetch_ev.query().map_err(err)?;
                    if ready {
                        self.stats.fetch_early += 1;
                    } else {
                        self.stats.fetch_late += 1;
                    }
                    if self.bus_auto {
                        let d = if ready { 0.01 } else { -0.01 };
                        self.bus_share = (self.bus_share + d).clamp(0.0, BUS_SHARE_MAX);
                    }
                }
                if !cold.is_empty() {
                    self.miss
                        .copy_from_host(&self.result.as_slice()[..len], &self.st)
                        .map_err(err)?;
                    miss = self.miss.as_raw();
                }
            }
            let addrs = addrs_opt.ok_or("Hit GPU 디스패치 누락")?;
            if !direct {
                self.launch(
                    Hy41MoeFinish,
                    [(m * 12) as u32, 1, 1],
                    128,
                    args![self.hit.as_raw(), miss, addrs.residual, self.y.as_raw()],
                )?;
            }
            if y.is_some() {
                self.y
                    .copy_to_host(&mut self.result.as_mut_slice()[..len], &self.st)
                    .map_err(err)?;
            }
            Ok::<(), String>(())
        })();
        // 승격: Scratch에 이미 올라온 전문가는 st에서 D2D로 슬롯에 복사해 즉시 공개(호스트 복사 0),
        // CPU 쪽 후보는 풀이 채운 업로드 버퍼를 copy_st로 H2D(교체 슬롯 보호는 GPU 이벤트 대기).
        let promote = (|| -> Result<()> {
            compute.clone()?;
            let t_adm = Instant::now();
            // bus 공짜 D2D 추가 승격(`HY41_BUS_PROMOTE_K`>0): 주 승격 외 Scratch 전문가 중 관측 수가
            // `bus_promote_min` 이상인 것을 빈도순으로 D2D 승격한다. 퇴거 대상이 최근 사용(보호 창)이면
            // 건너뛰어 thrashing을 막는다. 산출값은 승격 여부와 무관(이번 층 계산은 이미 발행됨).
            if self.bus_promote_k > 0 && self.promote_during_decode && !bus_idx.is_empty() {
                let mut extra: Vec<usize> = (0..bus_idx.len())
                    .filter(|&g| promo != Some(bus_idx[g]) && misses[bus_idx[g]].cnt >= self.bus_promote_min)
                    .collect();
                extra.sort_by(|&a, &c| misses[bus_idx[c]].cnt.cmp(&misses[bus_idx[a]].cnt).then(a.cmp(&c)));
                let scr = self.scratch.as_ref().map_or(0, |s| s.as_raw());
                let mut done = 0usize;
                for g in extra {
                    if done >= self.bus_promote_k {
                        break;
                    }
                    let x = &misses[bus_idx[g]];
                    let Some(ti) = self.tier_for_size(x.bytes) else { continue };
                    if self.tiers[ti].lru.victim_recent() {
                        continue;
                    }
                    let key = (b.layer, x.id);
                    let (ti, si, base, n) = self.reserve_promote_slot(x.ex)?;
                    self.driver
                        .memcpy_dtod_async_at(base, scr + (g * slot_len) as u64, n, &self.st)
                        .map_err(err)?;
                    let tier = &mut self.tiers[ti];
                    tier.lru.slots[si].key = Some(key);
                    tier.lru.slots[si].freq = x.cnt;
                    tier.lru.index.insert(key, si);
                    self.counts.remove(&key);
                    self.set_resident(key, 1);
                    done += 1;
                }
                if done > 0 {
                    self.scr_ev.record(&self.st).map_err(err)?;
                }
            }
            let (key, src_ex, bus_g, cnt) = match (promo, ext_promo) {
                (Some(i), _) => (
                    (b.layer, misses[i].id),
                    misses[i].ex,
                    bus_idx.iter().position(|&x| x == i),
                    misses[i].cnt,
                ),
                (None, Some((k, ex))) => (k, ex, None, self.threshold),
                _ => {
                    self.stats.admit_ns += t_adm.elapsed().as_nanos() as u64;
                    return Ok(());
                }
            };
            if let Some(g) = bus_g {
                let src = self.scratch.as_ref().map_or(0, |s| s.as_raw()) + (g * slot_len) as u64;
                let (ti, si, base, n) = self.reserve_promote_slot(src_ex)?;
                self.driver
                    .memcpy_dtod_async_at(base, src, n, &self.st)
                    .map_err(err)?;
                // 다음 층 Scratch 덮어쓰기가 이 D2D 읽기 뒤에 오도록 소비 이벤트를 다시 기록한다.
                self.scr_ev.record(&self.st).map_err(err)?;
                let tier = &mut self.tiers[ti];
                tier.lru.slots[si].key = Some(key);
                tier.lru.slots[si].freq = cnt;
                tier.lru.index.insert(key, si);
                self.counts.remove(&key);
                self.set_resident(key, 1);
            } else {
                let (ti, si, base, n) = self.reserve_promote_slot(src_ex)?;
                self.tiers[ti].lru.slots[si].freq = cnt;
                if n != promo_upload_len {
                    return Err("승격 업로드 길이 불일치".into());
                }
                self.evict_ev.record(&self.st).map_err(err)?;
                self.copy_st.wait_event(&self.evict_ev).map_err(err)?;
                self.driver
                    .memcpy_h2d_async_at(base, &self.upload.as_slice()[..n], &self.copy_st)
                    .map_err(err)?;
                self.pending = Some(PendingPromote {
                    tier: ti,
                    slot_idx: si,
                    key,
                });
            }
            self.stats.admit_ns += t_adm.elapsed().as_nanos() as u64;
            Ok(())
        })();
        // 중간 오류·호스트 출력 때는 핀 버퍼 재사용 전에 발행된 DMA를 마친다.
        // 장치 출력은 완료 이벤트만 기록하고 소비 스트림이 GPU에서 대기한다.
        if compute.is_err() || promote.is_err() || y.is_some() {
            self.st.synchronize().map_err(err)?;
        } else {
            self.done.record(&self.st).map_err(err)?;
        }
        // 업로드 복사(풀 워커)가 끝났으므로 재조회 버퍼를 반납한다.
        if let (Some(r), Some(f)) = (_fetched_hold.take(), self.fetch.as_ref()) {
            f.recycle(r);
        }
        compute?;
        promote?;
        if let Some(y) = y {
            y.copy_from_slice(unsafe {
                std::slice::from_raw_parts(self.result.as_ptr().cast::<f32>(), m * D)
            });
        }
        Ok(())
    }
}

impl<'d> Hy41ExpertCache<'d> {
    /// 프리필 버퍼를 `groups`개 그룹 이상으로 보장한다(작으면 재할당).
    fn ensure_prefill(&mut self, groups: usize) -> Result<()> {
        if self.pf.as_ref().is_some_and(|p| p.groups >= groups) {
            return Ok(());
        }
        if self.pf.is_some() {
            // 링·표를 쓰는 진행 중 복사·패스가 끝난 뒤에만 해제한다.
            self.copy_st.synchronize().map_err(err)?;
            self.st.synchronize().map_err(err)?;
        }
        self.pf = None;
        let d = self.driver;
        let slots = prefill_slots();
        let slot_len = self.max_slot_len;
        let tab_bytes = pf_plan_bytes(groups * HY41_MAX_M);
        // 복사 전용 스레드 수를 따로 지정한 경우에만 별도 영속 풀을 둔다.
        let copy_pool = std::env::var("HY41_PREFILL_COPY_THREADS")
            .ok().and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 64))
            .filter(|&n| n != self.pool.num_threads())
            .map(Hy41CpuExpertPool::with_threads)
            .transpose()?;
        let mem = |n| d.mem_alloc(n).map_err(err);
        let pin = |n| d.mem_host_alloc(n).map_err(err);
        let ev = || d.event_create(0x2).map_err(err);
        self.pf = Some(PrefillBufs {
            groups,
            bank_slots: slots / 2,
            ring: mem(slots * slot_len)?,
            stage: pin(slots * slot_len)?,
            bank_ready: [ev()?, ev()?],
            bank_free: [ev()?, ev()?],
            tab_in: pin(tab_bytes)?,
            tab_dev: mem(tab_bytes)?,
            tab_pos: 0,
            copy_pool,
            y: mem(groups * OUT)?,
            cpu: pin(groups * OUT)?,
            cpu_dev: mem(groups * OUT)?,
            cpu_ev: ev()?,
            cpu_used: false,
        });
        Ok(())
    }

    /// 프리필 전용 장치 버퍼 총 바이트(진단).
    pub fn prefill_bytes(&self) -> usize {
        self.pf.as_ref().map_or(0, |p| {
            p.ring.len() + p.tab_dev.len() + p.y.len() + p.cpu_dev.len()
        })
    }

    /// 선행 장치 버퍼를 보장한다. 크기 = min(요청, 현재 여유 − 128 MiB). 요청 0·여유 부족·할당 실패면
    /// 선행 없이 기존 링만 쓴다(OOM 없음). 핀 버퍼는 요청 크기로 1회 할당해 재사용한다.
    fn ensure_prefetch(&mut self) -> Result<()> {
        let req = prefetch_request();
        if req == 0 || self.pre.as_ref().is_some_and(|p| p.dev.is_some()) {
            return Ok(());
        }
        let d = self.driver;
        let (free, _) = d.mem_get_info().map_err(err)?;
        let size = req.min((free as usize).saturating_sub(PREFETCH_MARGIN)) & !((1usize << 20) - 1);
        if size < 2 * self.max_slot_len {
            return Ok(());
        }
        if self.pre.as_ref().map_or(true, |p| p.host.len() < size) {
            self.pre = Some(PrefetchBufs {
                host: d.mem_host_alloc(req).map_err(err)?,
                dev: None,
                ready: d.event_create(0x2).map_err(err)?,
                layer: None,
                map: HashMap::new(),
            });
        }
        let Ok(dev) = d.mem_alloc(size) else {
            return Ok(());
        };
        let pre = self.pre.as_mut().ok_or("선행 버퍼 미할당")?;
        pre.dev = Some(dev);
        pre.layer = None;
        pre.map.clear();
        let (free, _) = d.mem_get_info().map_err(err)?;
        self.pf_stats.pre_mib = (size >> 20) as u64;
        self.pf_stats.pre_free_mib = free >> 20;
        Ok(())
    }

    /// 어텐션 대기 중(라우팅 전) 호출: 층 `layer`의 후보 `order`(우선순위 순 전문가 ID) 중 비상주 전문가를
    /// 선행 버퍼에 실길이 패킹하고, 풀 복사 그룹이 끝나는 대로 copy_st에 조각 H2D를 발행한다.
    /// LRU·빈도·상주 상태는 읽기만 한다(패스 구성·승격 결정 불변 → 산출 비트 동일).
    pub fn prefetch_layer<'a>(
        &mut self,
        layer: u16,
        groups: usize,
        order: &[u16],
        mut resolve: impl FnMut(usize) -> Result<Expert<'a>>,
    ) -> Result<()> {
        if self.t2.is_some() || groups == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        self.ensure_prefill(groups)?;
        self.ensure_prefetch()?;
        let Some((host, dev, cap)) = self.pre.as_mut().and_then(|p| {
            let dev = p.dev.as_ref()?;
            Some((p.host.as_mut_ptr().cast::<u8>(), dev.as_raw(), dev.len()))
        }) else {
            return Ok(());
        };
        {
            let pre = self.pre.as_mut().ok_or("선행 버퍼 미할당")?;
            // 핀 버퍼: 직전 선행 H2D 완료 후 덮어쓴다. 장치 버퍼: 직전 층 패스·PCW(st, 층 끝 done) 완료 후 덮어쓴다.
            pre.ready.synchronize().map_err(err)?;
            pre.layer = None;
            pre.map.clear();
        }
        self.copy_st.wait_event(&self.done).map_err(err)?;
        let group_bytes = (cap / (HY41_MAX_COPY_GROUPS - 1)).max(1);
        let mut seen = [false; 512];
        let mut map = HashMap::new();
        let mut tasks = Vec::new();
        // (그룹, 시작, 끝) — 그룹은 연속 구간이며 발행은 그룹 순서대로.
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut total = 0usize;
        for &id in order {
            let i = id as usize;
            if i >= 512 || seen[i] {
                continue;
            }
            seen[i] = true;
            if self.contains(layer, id)
                || (!self.pf_keep_streams && self.fast.as_ref().is_some_and(|f| f.contains((layer, id))))
            {
                continue;
            }
            let ex = resolve(i)?;
            ex.validate()?;
            let len = expert_bytes(ex);
            if len > self.max_slot_len || total + len > cap {
                continue;
            }
            let g = (total / group_bytes).min(HY41_MAX_COPY_GROUPS - 2);
            let lay = Self::slot_layout(ex, dev + total as u64);
            push_copies(&mut tasks, &lay, unsafe { host.add(total) }, g);
            match spans.last_mut() {
                Some(s) if s.0 == g => s.2 = total + lay.len,
                _ => spans.push((g, total, total + lay.len)),
            }
            map.insert(id, Slot { gate: lay.gate, down: lay.down, ..Slot::default() });
            total += lay.len;
        }
        if tasks.is_empty() {
            self.pf_stats.pre_ns += t0.elapsed().as_nanos() as u64;
            return Ok(());
        }
        let n = map.len();
        let mut unused = [0f32; D];
        let x = [0i8; D];
        let (sc, su) = ([0f32; 12], [0i32; 12]);
        let mut req = ColdBatchRequest {
            m_tokens: 1, experts: &[], x_i8: &x, scale_a: &sc, sum_a: &su, y_out: &mut unused,
        };
        let (driver, copy_st) = (self.driver, &self.copy_st);
        let pool = match self.pf.as_mut().and_then(|p| p.copy_pool.as_mut()) {
            Some(p) => p,
            None => &mut self.pool,
        };
        let mut next = 0usize;
        let mut fail: Option<String> = None;
        let poll = |done: &dyn Fn(usize) -> bool| {
            while fail.is_none() && next < spans.len() && done(spans[next].0) {
                let (_, lo, hi) = spans[next];
                let mut o = lo;
                while o < hi {
                    let end = (o + PREFETCH_PIECE).min(hi);
                    // SAFETY: 완료된 그룹 구간만 읽는다(워커는 다른 그룹 구간을 쓰는 중).
                    let src = unsafe { std::slice::from_raw_parts(host.add(o).cast_const(), end - o) };
                    if let Err(x) = driver.memcpy_h2d_async_at(dev + o as u64, src, copy_st) {
                        fail = Some(err(x));
                        return;
                    }
                    o = end;
                }
                next += 1;
            }
        };
        // SAFETY: 각 전문가 구간은 서로 겹치지 않고 반환 전까지 원본(mmap)과 핀 버퍼가 유효하다.
        unsafe { pool.run_layer_with(layer as u32, &mut req, &tasks, poll) }?;
        if let Some(e) = fail {
            return Err(e);
        }
        if next != spans.len() {
            return Err("선행 H2D 그룹 미발행".into());
        }
        let pre = self.pre.as_mut().ok_or("선행 버퍼 미할당")?;
        pre.ready.record(&self.copy_st).map_err(err)?;
        pre.layer = Some(layer);
        pre.map = map;
        self.pf_stats.pre_experts += n as u64;
        self.pf_stats.pre_bytes += total as u64;
        self.pf_stats.pre_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// 프리필 종료: 진행 중 선행 H2D·패스를 확정하고 장치 선행 버퍼를 반납한다(디코드 VRAM 여유 원복).
    pub fn release_prefetch(&mut self) -> Result<()> {
        if self.pre.as_ref().is_some_and(|p| p.dev.is_some()) {
            self.copy_st.synchronize().map_err(err)?;
            self.st.synchronize().map_err(err)?;
            if let Some(p) = self.pre.as_mut() {
                p.dev = None;
                p.layer = None;
                p.map.clear();
            }
        }
        Ok(())
    }

    /// 한 패스의 순서를 유지한 채 4096행 단위로 잘라 투영한다.
    /// mid는 gather와 down 입력이 교대로, cpu_dev는 CPU 결과 업로드 전 부분합이 사용한다.
    /// `up`이면 표 H2D를 copy_st(앞선 링 데이터 뒤)로 보내고 st는 순서 이벤트만 대기한다:
    /// st의 표 H2D가 CE에서 다음 링 청크 전송 뒤에 줄 서 GPU가 청크마다 유휴가 되는 직렬화를 없앤다.
    fn pf_pass(&mut self, items: &[PfItem<'_>], nt: usize, init: &mut bool, up: bool) -> Result<()> {
        // 청크가 PF_ROWS보다 크면 한 전문가에 PF_ROWS를 넘는 토큰이 몰릴 수 있다.
        // 그런 경우에만 라우트 행을 PF_ROWS 이하로 잘라 같은 슬롯을 참조하는 가상 항목을 만든다.
        let oversized = items.iter().any(|(_, r)| r.rows.len() > PF_ROWS);
        let owned: Vec<(Slot, PfRoute)> = if oversized {
            let mut v = Vec::new();
            for &(slot, route) in items {
                for ch in route.rows.chunks(PF_ROWS) {
                    v.push((slot, PfRoute { groups: route.groups, rows: ch.to_vec() }));
                }
            }
            v
        } else {
            Vec::new()
        };
        let flattened: Vec<PfItem<'_>> = if oversized {
            owned.iter().map(|(s, r)| (*s, r)).collect()
        } else {
            items.to_vec()
        };
        let items = &flattened[..];
        let pb = self.pf.as_mut().ok_or("프리필 버퍼 미할당")?;
        let src = pb.tab_dev.as_raw();
        let mut begin = 0;
        while begin < items.len() {
            let mut end = begin;
            let mut rows = 0;
            while end < items.len() && rows + items[end].1.rows.len() <= PF_ROWS {
                rows += items[end].1.rows.len();
                end += 1;
            }
            if rows == 0 {
                return Err("프리필 전문가 행 범위 오류".into());
            }
            let batch = &items[begin..end];
            // 16행 이하 전문가만 있는 배치(짧은 프롬프트)는 다행 타일 이득이 없고 16행 커널이 빠르다(실측 +23%).
            let tile_rows = if batch.iter().any(|(_, r)| r.rows.len() > HY41_MAX_M) {
                pf_moe_tile()
            } else {
                HY41_MAX_M
            };
            let mut tiles = Vec::with_capacity(rows.div_ceil(tile_rows) + batch.len());
            let mut assign = Vec::with_capacity(rows);
            let mut entries = vec![[0u32; 2]; rows];
            let mut offsets = vec![0u32; nt + 1];
            for (e, (_, route)) in batch.iter().enumerate() {
                let n = route.rows.len();
                for r in (0..n).step_by(tile_rows) {
                    tiles.push([e as u32, (assign.len() + r) as u32, (n-r).min(tile_rows) as u32]);
                }
                for &(tok, _) in &route.rows {
                    assign.push([tok, e as u32]);
                    offsets[tok as usize] += 1;
                }
            }
            // 끝 오프셋부터 역순으로 채워 시작 오프셋과 패스 내 순서를 동시에 얻는다.
            for t in 1..=nt {
                offsets[t] += offsets[t-1];
            }
            let mut row = rows;
            for (_, route) in batch.iter().rev() {
                for &(tok, w) in route.rows.iter().rev() {
                    row -= 1;
                    let cursor = &mut offsets[tok as usize];
                    *cursor -= 1;
                    entries[*cursor as usize] = [row as u32, w.to_bits()];
                }
            }
            // 한 층 내에서는 업로드 영역을 덮어쓰지 않는다. 층 끝 done이 재사용을 보장한다.
            let start = (pb.tab_pos + 7) & !7;
            let mut pos = start;
            let buf = pb.tab_in.as_mut_slice();
            let mut put = |v: &[u8]| {
                let addr = src + pos as u64;
                buf[pos..pos+v.len()].copy_from_slice(v);
                pos += v.len();
                addr
            };
            let tab = src + start as u64;
            for down in [false, true] {
                for j in 0..6 {
                    for (slot, _) in batch {
                        let col = if down { slot.down[j] } else { slot.gate[j] };
                        put(&col.to_le_bytes());
                    }
                }
            }
            let a = put(bytes(&assign));
            let ent = put(bytes(&entries));
            let work = put(bytes(&tiles));
            let csr = put(bytes(&offsets));
            pb.tab_pos = pos;
            if up {
                self.driver.memcpy_h2d_async_at(tab, &buf[start..pos], &self.copy_st).map_err(err)?;
                self.tab_ev.record(&self.copy_st).map_err(err)?;
                self.st.wait_event(&self.tab_ev).map_err(err)?;
            } else {
                self.driver.memcpy_h2d_async_at(tab, &buf[start..pos], &self.st).map_err(err)?;
            }

            let count = batch.len() as u32;
            let down_tab = tab + 48 * count as u64;
            let x = self.mid.as_raw();
            let sc = x + (rows * D) as u64;
            let su = sc + (rows * 48) as u64;
            let gu = self.gu.as_raw();
            let down = self.down.as_raw();
            let tile_count = tiles.len() as u32;
            let launch = |id, grid, threads, p: &mut [*mut c_void]| {
                launch_on(&self.module, &self.st, id, grid, threads, p)
            };
            launch(Hy41PfMoeGatherA8, [rows as u32, 1, 1], 96, args![src, a, x, sc, su])?;
            launch_grouped(&self.module, &self.st, tile_rows, [24, tile_count, 1],
                args![tab, count, work, x, sc, su, gu, 3072i32])?;
            launch(Hy41PfMoeMidGrouped, [12, rows as u32, 1], 128,
                args![down_tab, count, a, gu, x, sc, su])?;
            launch_grouped(&self.module, &self.st, tile_rows, [12, tile_count, 1],
                args![down_tab, count, work, x, sc, su, down, 1536i32])?;
            launch(Hy41PfMoeFinishBatch, [12, nt as u32, 1], 128,
                args![down, csr, ent, pb.cpu_dev.as_raw(), pb.y.as_raw(),
                      (begin == 0) as i32, (end == items.len()) as i32, *init as i32])?;
            begin = end;
        }
        *init |= !items.is_empty();
        Ok(())
    }

    /// 대배치 프리필 1개 층 MoE: 청크 전체(그룹 G개 × 16행)의 Top-16을 전문가별로 묶어
    /// ① VRAM 상주 전문가는 GPU 일괄, ② 비상주 고빈도(관여 그룹 수 > 임계)는 PCIe 링으로
    /// 전문가당 1회 H2D 후 GPU 일괄, ③ 저빈도 꼬리는 CPU가 전문가별로 처리한다.
    /// PCW(기본 활성, 층당 `HY41_PCW_K`=32, `HY41_PCW=0`이면 끔): 링에 올라온 비상주 전문가 중 퇴거 대상보다 프롬프트 사용 빈도가
    /// 높은 것만 D2D 승격(추가 전송 0 B). 산출값은 승격 여부와 무관(같은 가중치·같은 커널 경로). 반환: 장치 출력 `[G][16×1536]` FP32 기준 주소
    /// (그룹 g는 `+ g×16×1536×4`). `consumer`는 완료 이벤트를 GPU에서 대기한다.
    pub fn run_prefill_layer<'a>(
        &mut self,
        layer: u16,
        groups: &[PrefillGroup<'_>],
        mut resolve: impl FnMut(usize) -> Result<Expert<'a>>,
        consumer: &CudaStream<'_>,
    ) -> Result<u64> {
        let t_plan = Instant::now();
        let ng = groups.len();
        if ng == 0 {
            return Err("프리필 그룹 없음".into());
        }
        if self.t2.is_some() {
            return Err("프리필 대배치: Tier 2 미지원".into());
        }
        for gr in groups {
            let m = gr.ids.len() / TOP;
            if !(1..=HY41_MAX_M).contains(&m)
                || gr.ids.len() != m * TOP
                || gr.weights.len() != m * TOP
                || gr.x.len() != m * D
                || gr.scales.len() != m * 12
                || gr.sums.len() != m * 12
                || gr.ids.iter().any(|&i| i >= 512)
            {
                return Err("프리필 그룹 배치 오류".into());
            }
        }
        let nt = ng * HY41_MAX_M;
        self.ensure_prefill(ng)?;
        self.flush_promotions()?;
        // ID 순으로 순회하며 같은 토큰·전문가의 중복 가중치는 기존 순서로 병합한다.
        let mut routes: Vec<PfRoute> = (0..512).map(|_| PfRoute::default()).collect();
        for (g, gr) in groups.iter().enumerate() {
            for (i, (&id, &w)) in gr.ids.iter().zip(gr.weights).enumerate() {
                if w == 0.0 {
                    continue;
                }
                let tok = (g * HY41_MAX_M + i / TOP) as u32;
                let route = &mut routes[id as usize];
                if let Some((prev, sum)) = route.rows.last_mut() {
                    if *prev == tok {
                        *sum += w;
                        continue;
                    }
                }
                if route.rows.last().map_or(true, |x| x.0 as usize / HY41_MAX_M != g) {
                    route.groups += 1;
                }
                route.rows.push((tok, w));
            }
        }
        let total_rows: usize = groups.iter().map(|g| g.ids.len() / TOP).sum();
        self.advance(layer, total_rows);
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        for (id, v) in routes.iter_mut().enumerate() {
            v.rows.retain(|&(_, w)| w != 0.0);
            if v.rows.is_empty() {
                continue;
            }
            let id = id as u16;
            if let Some(slot) = self.lookup_slot((layer, id), v.rows.len() as u32) {
                hits.push((slot, &*v));
            } else {
                let ex = resolve(id as usize)?;
                ex.validate()?;
                misses.push((id, ex, expert_bytes(ex), &*v));
            }
        }
        if let Some(f) = self.fast.as_mut() {
            f.poll();
        }
        // 관여 그룹 수가 적은 꼬리만 CPU로 보낸다. 회수된 슬랩 원본의 디스크 폴트는 피한다.
        let cpu_groups = std::env::var("HY41_PREFILL_CPU_GROUPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(if self.fast.is_some() { 2 } else { 1 });
        let (mut bus, mut cpu): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        for (i, x) in misses.iter().enumerate() {
            let slab = self.fast.as_ref().is_some_and(|f| f.contains((layer, x.0)));
            let tail = if slab { x.3.rows.len() <= cpu_groups } else { x.3.groups <= cpu_groups };
            if (slab && !self.pf_keep_streams) || tail || x.2 > self.max_slot_len {
                cpu.push(i);
            } else {
                bus.push(i);
            }
        }
        bus.sort_by(|&a, &b| misses[b].3.groups.cmp(&misses[a].3.groups).then(a.cmp(&b)));
        self.stats.hits += hits.len() as u64;
        self.stats.misses += misses.len() as u64;
        self.pf_stats.layers += 1;
        self.pf_stats.hit_experts += hits.len() as u64;
        self.pf_stats.bus_experts += bus.len() as u64;
        self.pf_stats.cpu_experts += cpu.len() as u64;
        self.pf_stats.plan_ns += t_plan.elapsed().as_nanos() as u64;

        let mut init = false;
        // ③ CPU 몫(고속 슬랩 + 저빈도 꼬리): 전문가별 관여 토큰을 청크 전역으로 모아
        // 가중치 1회 로드 희소 실행. 별도 스레드에서 ①②(GPU·PCIe 링)와 완전 중첩한다.
        let mut cpu_jobs: Vec<SparseExpertJob> = Vec::with_capacity(cpu.len());
        let mut cpu_grp = vec![false; ng];
        for &mi in &cpu {
            let (id, ex, _, v) = &misses[mi];
            let (gu, dn) = (ex.gate_up.cpu(2 * D), ex.down.cpu(D));
            let (gu, dn) = match self.fast.as_mut() {
                Some(f) => f.lookup((layer, *id), &gu, &dn).unwrap_or((gu, dn)),
                None => (gu, dn),
            };
            let (rows, w) = v.rows.iter().copied().unzip();
            for &(tok, _) in &v.rows {
                cpu_grp[tok as usize / HY41_MAX_M] = true;
            }
            cpu_jobs.push(SparseExpertJob { gate_up: gu, down: dn, rows, w });
        }
        let rows: Vec<A8Row> = (0..nt)
            .map(|t| {
                let (g, r) = (t / HY41_MAX_M, t % HY41_MAX_M);
                let gr = &groups[g];
                let r = r.min(gr.ids.len() / TOP - 1);
                A8Row {
                    x: gr.x[r * D..].as_ptr(),
                    sc: gr.scales[r * 12..].as_ptr(),
                    su: gr.sums[r * 12..].as_ptr(),
                }
            })
            .collect();
        let cpu_threads = std::env::var("HY41_PREFILL_CPU_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| self.pool.num_threads());
        let cpu_y = {
            let pb = self.pf.as_mut().ok_or("프리필 버퍼 미할당")?;
            if pb.cpu_used {
                pb.cpu_ev.synchronize().map_err(err)?;
            }
            // SAFETY: 핀 버퍼 `cpu`는 그룹 G×OUT 바이트이며 아래 스코프 동안 CPU 스레드만 쓴다.
            unsafe { std::slice::from_raw_parts_mut(pb.cpu.as_mut_ptr().cast::<f32>(), nt * D) }
        };
        // 이번 층 선행분(bus 순서별 슬롯). 라우팅 후 실제 bus에 든 것만 쓰고 나머지 선행분은 무시한다.
        let pre_slots: Vec<Option<Slot>> = match self.pre.as_ref() {
            Some(p) if p.layer == Some(layer) && p.dev.is_some() => {
                bus.iter().map(|&mi| p.map.get(&misses[mi].0).copied()).collect()
            }
            _ => vec![None; bus.len()],
        };
        let pre_used = pre_slots.iter().filter(|s| s.is_some()).count();
        self.pf_stats.pre_used += pre_used as u64;
        let mut sparse = std::mem::take(&mut self.sparse);
        let (gpu_res, cpu_res) = std::thread::scope(|sc| {
            let cpu_h = (!cpu_jobs.is_empty()).then(|| {
                let (sparse, jobs, rows) = (&mut sparse, &cpu_jobs, &rows);
                let y = &mut *cpu_y;
                sc.spawn(move || {
                    let t = Instant::now();
                    unsafe { run_sparse_tokens(sparse, cpu_threads, jobs, rows, y) }.map(|_| t.elapsed())
                })
            });
            let gpu = (|| -> Result<()> {
                let pb = self.pf.as_mut().ok_or("프리필 버퍼 미할당")?;
                let src: Vec<_> = groups.iter().map(|g| g.a8).collect();
                pb.tab_pos = bytes(&src).len();
                let buf = &mut pb.tab_in.as_mut_slice()[..pb.tab_pos];
                buf.copy_from_slice(bytes(&src));
                self.driver.memcpy_h2d_async_at(pb.tab_dev.as_raw(), buf, &self.st).map_err(err)?;
                let t_bus = Instant::now();
                // hits 패스를 링 복사보다 먼저 발행한다: st 표 H2D가 CE에서 링 청크 전송 뒤에 줄 서지 않는다.
                self.pf_pass(&hits, nt, &mut init, false)?;
                if bus.is_empty() {
                    return Ok(());
                }
                if pre_used > 0 {
                    // 선행 H2D 완료는 hits 패스 뒤 st에서 1회 대기한다(hits 패스는 대기 없음).
                    let pre = self.pre.as_ref().ok_or("선행 버퍼 미할당")?;
                    self.st.wait_event(&pre.ready).map_err(err)?;
                }
                let slot_len = self.max_slot_len;
                let mut unused = [0f32; D];
                let mut req = ColdBatchRequest {
                    m_tokens: 1, experts: &[], x_i8: &groups[0].x[..D],
                    scale_a: &groups[0].scales[..12], sum_a: &groups[0].sums[..12],
                    y_out: &mut unused,
                };
                let bank_slots = self.pf.as_ref().map_or(1, |p| p.bank_slots);
                let mut pcw_done = 0usize;
                // 링 뱅크는 링을 쓰는 청크에만 교대 배정한다(선행분만으로 찬 청크는 링·PCIe 대기 없음).
                let mut ring_k = 0usize;
                for (r, chunk) in bus.chunks(bank_slots).enumerate() {
                    // 패스 구성(청크 경계·순서)은 선행 여부와 무관하게 고정 → 합산 순서·PCW 결정 비트 동일.
                    let pre_c = &pre_slots[r * bank_slots..r * bank_slots + chunk.len()];
                    let mut slots = Vec::with_capacity(chunk.len());
                    let mut bank = None;
                    if pre_c.iter().any(Option::is_none) {
                        let b = ring_k & 1;
                        let (ring, stage) = {
                            let pb = self.pf.as_mut().ok_or("프리필 버퍼 미할당")?;
                            // 핀 버퍼는 이전 H2D 직후 재사용한다. 장치 뱅크는 GEMM·PCW까지 보호한다.
                            if ring_k >= 2 {
                                pb.bank_ready[b].synchronize().map_err(err)?;
                                self.copy_st.wait_event(&pb.bank_free[b]).map_err(err)?;
                            }
                            let o = b * bank_slots * slot_len;
                            (
                                pb.ring.as_raw() + o as u64,
                                unsafe { pb.stage.as_mut_ptr().cast::<u8>().add(o) },
                            )
                        };
                        let mut tasks = Vec::new();
                        let mut total = 0usize;
                        for (k, &mi) in chunk.iter().enumerate() {
                            let slot = match pre_c[k] {
                                Some(s) => s,
                                None => {
                                    // 실길이로 붙여 슬롯 패딩을 전송하지 않는다. 각 길이는 16B 배수다.
                                    let lay = Self::slot_layout(misses[mi].1, ring + total as u64);
                                    push_copies(&mut tasks, &lay, unsafe { stage.add(total) }, 0);
                                    total += lay.len;
                                    Slot { gate: lay.gate, down: lay.down, ..Slot::default() }
                                }
                            };
                            slots.push((slot, misses[mi].3));
                        }
                        let pb = self.pf.as_mut().ok_or("프리필 버퍼 미할당")?;
                        let pool = pb.copy_pool.as_mut().unwrap_or(&mut self.pool);
                        // SAFETY: 뱅크 내 연속·비중첩 영역이며, 풀 반환 전까지 원본과 핀 버퍼 모두 유효하다.
                        unsafe { pool.run_layer_with(layer as u32, &mut req, &tasks, |_| {}) }?;
                        let src = unsafe { std::slice::from_raw_parts(stage.cast_const(), total) };
                        self.driver.memcpy_h2d_async_at(ring, src, &self.copy_st).map_err(err)?;
                        self.pf_stats.bus_bytes += total as u64;
                        pb.bank_ready[b].record(&self.copy_st).map_err(err)?;
                        bank = Some(b);
                        ring_k += 1;
                    } else {
                        for (k, &mi) in chunk.iter().enumerate() {
                            slots.push((pre_c[k].ok_or("선행 슬롯 누락")?, misses[mi].3));
                        }
                    }
                    // 표 H2D는 copy_st(링 데이터 뒤)로 보낸다 → st는 tab_ev(데이터 완료 포함)만 대기.
                    self.pf_pass(&slots, nt, &mut init, true)?;
                    // PCW: 링에 이미 올라온 전문가 중 퇴거 대상보다 프롬프트 사용 빈도가 높은 것을
                    // 같은 스트림 D2D로 VRAM 슬롯에 승격(추가 PCIe·DRAM 0 B, 링 재사용 전 순서 보장).
                    for (k, &mi) in chunk.iter().enumerate() {
                        if pcw_done >= self.pcw_k {
                            break;
                        }
                        let (id, ex, _, v) = misses[mi];
                        let nt = v.rows.len() as u32;
                        let Some(ti) = self.tier_for_size(expert_bytes(ex)) else { continue };
                        let lru = &self.tiers[ti].lru;
                        if lru.victim_freq().is_some_and(|f| nt <= f) || lru.victim_recent() {
                            continue;
                        }
                        let key = (layer, id);
                        let (ti, si, base, n) = self.reserve_promote_slot(ex)?;
                        self.driver
                            .memcpy_dtod_async_at(base, slots[k].0.gate[0], n, &self.st)
                            .map_err(err)?;
                        let t = &mut self.tiers[ti];
                        t.lru.slots[si].key = Some(key);
                        t.lru.slots[si].freq = nt;
                        t.lru.index.insert(key, si);
                        self.counts.remove(&key);
                        self.set_resident(key, 1);
                        self.pf_stats.pcw += 1;
                        pcw_done += 1;
                    }
                    if let Some(b) = bank {
                        let pb = self.pf.as_mut().ok_or("프리필 버퍼 미할당")?;
                        pb.bank_free[b].record(&self.st).map_err(err)?;
                    }
                }
                self.pf_stats.bus_ns += t_bus.elapsed().as_nanos() as u64;
                Ok(())
            })();
            let cpu = match cpu_h {
                Some(h) => h.join().map_err(|_| "CPU 희소 스레드 패닉".to_string()).and_then(|r| r),
                None => Ok(Duration::ZERO),
            };
            (gpu, cpu)
        });
        self.sparse = sparse;
        gpu_res?;
        let t_cpu = cpu_res?;
        self.pf_stats.cpu_ns += t_cpu.as_nanos() as u64;
        if !cpu_jobs.is_empty() {
            let pb = self.pf.as_mut().ok_or("프리필 버퍼 미할당")?;
            let last = cpu_grp.iter().rposition(|&v| v).map_or(0, |g| g + 1);
            self.driver
                .memcpy_h2d_async_at(pb.cpu_dev.as_raw(), &pb.cpu.as_slice()[..last * OUT], &self.st)
                .map_err(err)?;
            for g in (0..ng).filter(|&g| cpu_grp[g]) {
                let m = groups[g].ids.len() / TOP;
                let y = pb.y.as_raw() + (g * OUT) as u64;
                let res = if init { y } else { 0u64 };
                launch_on(
                    &self.module,
                    &self.st,
                    Hy41MoeFinish,
                    [(m * 12) as u32, 1, 1],
                    128,
                    args![pb.cpu_dev.as_raw() + (g * OUT) as u64, 0u64, res, y],
                )?;
            }
            pb.cpu_ev.record(&self.st).map_err(err)?;
            pb.cpu_used = true;
        }
        if !init && cpu_grp.iter().any(|&v| !v) {
            return Err("프리필 그룹 출력 누락".into());
        }
        let t_drain = Instant::now();
        self.done.record(&self.st).map_err(err)?;
        self.done.synchronize().map_err(err)?;
        consumer.wait_event(&self.done).map_err(err)?;
        self.pf_stats.drain_ns += t_drain.elapsed().as_nanos() as u64;
        Ok(self.pf.as_ref().map_or(0, |p| p.y.as_raw()))
    }
}
impl Drop for Hy41ExpertCache<'_> {
    fn drop(&mut self) {
        let _ = self.copy_st.synchronize();
        let _ = self.st.synchronize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_core::fitq2_pack::{decode_fq_matrix, decode_fq_tile, FqCode};
    use std::time::Instant;

    fn rnd(s: &mut u32) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        *s
    }
    fn words(c: u32) -> usize {
        FqCode::from_code_id(c).map_or(64, |f| f.words_per_tile())
    }

    #[test]
    fn exact_tier_groups_dp() {
        // 4bpw 실측 히스토그램 축약: 크기 오름차순, 낭비 최소 구간 분할·인원 보존·예산 비례 검증.
        let h = [(100, 10), (110, 2), (200, 30), (210, 30), (300, 5)];
        assert_eq!(exact_tier_groups(&h, 5), h.to_vec());
        assert_eq!(exact_tier_groups(&h, 3), vec![(110, 12), (210, 60), (300, 5)]);
        assert_eq!(exact_tier_groups(&h, 1), vec![(300, 77)]);
        assert_eq!(exact_tier_groups(&[(5, 2), (5, 3)], 4), vec![(5, 5)]);
        assert!(exact_tier_groups(&[], 4).is_empty());
        let spec = exact_tier_spec(&h, 3, 300 * 40);
        let used: usize = spec.iter().map(|&(l, c)| l * c).sum();
        assert!(used <= 300 * 40 && 300 * 40 - used < 110, "{spec:?}");
        for (&(_, cap), &(_, n)) in spec.iter().zip(&exact_tier_groups(&h, 3)) {
            assert!(cap <= n);
        }
        // 예산이 전원 수용보다 크면 각 구간 인원으로 포화.
        assert_eq!(exact_tier_spec(&h, 3, 1 << 30), vec![(110, 12), (210, 60), (300, 5)]);
        // 작은 예산(최대 슬롯 32개 미만)은 최대 크기 단일 티어.
        assert_eq!(exact_tier_spec(&h, 3, 300 * 10), vec![(300, 10)]);
    }

    #[test]
    fn tile_parity() {
        if !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("fma")
            || !is_x86_feature_detected!("f16c")
        {
            return;
        }
        let mut seed = 145;
        for c in 0..16 {
            assert!(decode_tile(c, &vec![0; words(c) - 1]).is_err());
            for _ in 0..64 {
                let raw: Vec<_> = (0..words(c)).map(|_| rnd(&mut seed)).collect();
                let mut reference = if let Some(code) = FqCode::from_code_id(c) {
                    decode_fq_tile(code, &raw).unwrap()
                } else {
                    bytes(&raw).try_into().unwrap()
                };
                if c >= 12 {
                    for x in &mut reference {
                        *x ^= 128;
                    }
                }
                assert_eq!(decode_tile(c, &raw).unwrap(), reference, "코덱 {c}");
            }
        }
    }

    #[test]
    fn evict_lfu_protects_recent() {
        let mut l = Lru::new(3);
        l.lfu = true;
        for id in 0..3 {
            let i = l.reserve();
            l.slots[i].key = Some((1, id));
            l.slots[i].freq = [5, 1, 9][id as usize];
            l.index.insert((1, id), i);
        }
        // 모두 보호 창 안: LRU 꼬리(0번) 퇴거로 폴백.
        assert_eq!(l.victim(), 0);
        l.now = 1000;
        assert_eq!(l.victim_freq(), Some(1));
        l.touch(1); // 1번이 최근 사용 → 보호, 다음 최저 빈도 0번(5).
        assert_eq!(l.victim(), 0);
        l.decay(1);
        assert_eq!(l.slots[2].freq, 4);
        assert_eq!(l.reserve(), 0);
        assert!(!l.index.contains_key(&(1, 0)));
    }

    #[test]
    fn evict_least_recent() {
        let mut l = Lru::new(2);
        for id in 0..2 {
            let i = l.reserve();
            l.slots[i].key = Some((1, id));
            l.index.insert((1, id), i);
        }
        l.touch(0);
        assert_eq!(l.reserve(), 1);
        assert!(l.index.contains_key(&(1, 0)));
        assert!(!l.index.contains_key(&(1, 1)));
    }

    struct Matrix {
        c: u32,
        q: Vec<u32>,
        rows: Vec<f32>,
        out: Vec<u32>,
        input: Vec<u32>,
    }
    impl Matrix {
        fn new(seed: &mut u32, c: u32, n: usize) -> Self {
            Self {
                c,
                q: (0..n * D / 256 * words(c)).map(|_| rnd(seed)).collect(),
                rows: (0..n)
                    .map(|_| 0.002 + (rnd(seed) % 500) as f32 * 0.00001)
                    .collect(),
                out: (0..n / 32).map(|_| rnd(seed)).collect(),
                input: (0..D / 32).map(|_| rnd(seed)).collect(),
            }
        }
        fn view(&self) -> Projection<'_> {
            Projection {
                code: self.c,
                unit: 0.25,
                streams: bytes(&self.q),
                rows: bytes(&self.rows),
                out_signs: bytes(&self.out),
                in_signs: bytes(&self.input),
            }
        }
        fn scalar(&self, x: &[i8], sc: &[f32], su: &[i32]) -> Vec<f32> {
            let n = self.rows.len();
            let (mut q, centre) = if let Some(code) = FqCode::from_code_id(self.c) {
                (
                    decode_fq_matrix(code, &self.q, n, D).unwrap(),
                    code.centre_s8(),
                )
            } else {
                (bytes(&self.q).to_vec(), 0.)
            };
            if self.c >= 12 {
                for z in &mut q {
                    *z ^= 128;
                }
            }
            let mut y = vec![0.; x.len() / D * n];
            for (t, row) in y.chunks_exact_mut(n).enumerate() {
                for (r, v) in row.iter_mut().enumerate() {
                    let mut a = 0.;
                    for b in 0..12 {
                        let i = t * 12 + b;
                        let k = r * D + b * 128;
                        let dot: i32 = q[k..k + 128]
                            .iter()
                            .zip(&x[i * 128..])
                            .map(|(&w, &z)| w as i8 as i32 * z as i32)
                            .sum();
                        a = sc[i].mul_add(dot as f32 - centre * su[i] as f32, a);
                    }
                    *v = a * (self.rows[r] * self.view().unit);
                }
                for block in row.chunks_exact_mut(128) {
                    fwht(block);
                }
                for (i, v) in row.iter_mut().enumerate() {
                    *v = sign(*v, &self.out, i) * NORM;
                }
            }
            y
        }
    }
    const NORM: f32 = 0.08838834764831844;
    fn sign(v: f32, s: &[u32], i: usize) -> f32 {
        if s[i / 32] >> (i % 32) & 1 == 1 {
            -v
        } else {
            v
        }
    }
    fn fwht(x: &mut [f32]) {
        for power in 0..7 {
            let h = 1 << power;
            for chunk in x.chunks_exact_mut(2 * h) {
                for j in 0..h {
                    let (a, b) = (chunk[j], chunk[j + h]);
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
            }
        }
    }
    struct Model {
        gate: Matrix,
        down: Matrix,
    }
    impl Model {
        fn new(seed: &mut u32, g: u32, d: u32) -> Self {
            Self {
                gate: Matrix::new(seed, g, 2 * D),
                down: Matrix::new(seed, d, D),
            }
        }
        fn view(&self) -> Expert<'_> {
            Expert {
                gate_up: self.gate.view(),
                down: self.down.view(),
            }
        }
        fn reference(&self, b: &RoutedBatch<'_>) -> Vec<f32> {
            let gu = self.gate.scalar(b.x, b.scales, b.sums);
            let mut x = vec![];
            let mut scales = vec![];
            let mut sums = vec![];
            for row in gu.chunks_exact(2 * D) {
                for j in (0..D).step_by(128) {
                    let mut v = [0.; 128];
                    for (i, z) in v.iter_mut().enumerate() {
                        let g = row[j + i].min(10.);
                        let u = row[D + j + i].clamp(-10., 10.);
                        *z = sign(g / (1. + (-g).exp()) * u, &self.down.input, j + i);
                    }
                    fwht(&mut v);
                    let peak = v.iter().map(|a| (a * NORM).abs()).fold(1e-8f32, f32::max);
                    let inv = 127. / peak;
                    let q = v.map(|z| (z * NORM * inv).round_ties_even().clamp(-127., 127.) as i8);
                    x.extend_from_slice(&q);
                    scales.push(peak / 127.);
                    sums.push(q.iter().map(|&z| z as i32).sum());
                }
            }
            self.down.scalar(&x, &scales, &sums)
        }
    }
    struct Inputs {
        x: Vec<i8>,
        sc: Vec<f32>,
        su: Vec<i32>,
        ids: Vec<u32>,
        w: Vec<f32>,
        r: Vec<f32>,
    }
    impl Inputs {
        fn new(seed: &mut u32, m: usize) -> Self {
            let x: Vec<_> = (0..m * D)
                .map(|_| (rnd(seed) % 255) as i16 - 127)
                .map(|v| v as i8)
                .collect();
            let su = x
                .chunks_exact(128)
                .map(|b| b.iter().map(|&v| v as i32).sum())
                .collect();
            Self {
                x,
                sc: (0..m * 12)
                    .map(|_| 0.008 + (rnd(seed) % 20) as f32 * 0.001)
                    .collect(),
                su,
                ids: (0..m * TOP)
                    .map(|i| ((i + i / TOP * 7) % TOP) as u32)
                    .collect(),
                w: (0..m * TOP)
                    .map(|i| 0.04 + (i % TOP) as f32 * 0.025)
                    .collect(),
                r: (0..m * D)
                    .map(|_| (rnd(seed) % 91) as f32 * 0.0001)
                    .collect(),
            }
        }
        fn batch(&self, t: usize, m: usize) -> RoutedBatch<'_> {
            let range = |n| t * n..(t + m) * n;
            RoutedBatch {
                layer: 1,
                ids: &self.ids[range(TOP)],
                weights: &self.w[range(TOP)],
                x: &self.x[range(D)],
                scales: &self.sc[range(12)],
                sums: &self.su[range(12)],
                residual: Some(&self.r[range(D)]),
            }
        }
    }
    fn cos(a: &[f32], b: &[f32]) -> f64 {
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| x as f64 * y as f64)
                .sum::<f64>()
        };
        dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
    }

    #[test]
    #[ignore = "SM86 실장치에서 기존 16행 투영과 그룹 프리필을 비트 대조"]
    fn grouped_prefill_bits() -> Result<()> {
        let d = CudaDriver::load().map_err(err)?;
        d.init().map_err(err)?;
        let ctx = d.primary_ctx_retain(0).map_err(err)?;
        d.ctx_set_current(ctx).map_err(err)?;
        let st = d.stream_create(1).map_err(err)?;
        let mut seed = 937;
        let models: Vec<_> = (0..TOP).map(|i| Model::new(&mut seed, 5 + i as u32 % 9, 13 - i as u32 % 9)).collect();
        let resolve = |i: usize| Ok(models[i].view());
        // 전부 상주하면 4096행을 넘고, 마지막 그룹은 3행이다.
        let n = 275;
        let mut input = Inputs::new(&mut seed, n);
        for t in (1..n).step_by(2) {
            input.w[t * TOP] = 0.;
            input.ids[t * TOP + 1] = input.ids[t * TOP + 2];
        }
        let mut pin = d.mem_host_alloc(n * (D + 96)).map_err(err)?;
        let dev = d.mem_alloc(pin.len()).map_err(err)?;
        let mut pos = 0;
        let mut groups = Vec::new();
        for t in (0..n).step_by(HY41_MAX_M) {
            let m = (n-t).min(HY41_MAX_M);
            let b = input.batch(t, m);
            let mut a8 = [0; 3];
            for (dst, data) in a8.iter_mut().zip([bytes(b.x), bytes(b.scales), bytes(b.sums)]) {
                *dst = dev.as_raw() + pos as u64;
                pin.as_mut_slice()[pos..pos+data.len()].copy_from_slice(data);
                pos += data.len();
            }
            groups.push(PrefillGroup { ids: b.ids, weights: b.weights, x: b.x, scales: b.scales, sums: b.sums, a8 });
        }
        d.memcpy_h2d_async_at(dev.as_raw(), pin.as_slice(), &st).map_err(err)?;
        st.synchronize().map_err(err)?;
        let mut reference = Hy41ExpertCache::new(&d, TOP * slot_bytes(13)?, 13, u32::MAX)?;
        for (i, m) in models.iter().enumerate() {
            reference.admit(1, i as u16, m.view())?;
        }
        let mut output = d.mem_host_alloc(n * D * 4).map_err(err)?;
        // 선행 H2D 변형: 청크 일부 선행(+상주 후보 무시) / 첫 청크 전부 + 둘째 청크 일부 선행. 패스 구성 불변 → 기대값 동일.
        let all: Vec<u16> = (0..12).chain([13]).collect();
        for (hot, pre, used) in [(TOP, &[][..], 0), (4, &[][..], 0), (0, &[][..], 0), (4, &[5, 9, 14, 1][..], 3), (0, &all[..], 13)] {
            let mut cache = Hy41ExpertCache::new(&d, TOP * slot_bytes(13)?, 13, u32::MAX)?;
            for (i, m) in models.iter().take(hot).enumerate() {
                cache.admit(1, i as u16, m.view())?;
            }
            if !pre.is_empty() {
                cache.prefetch_layer(1, groups.len(), pre, resolve)?;
            }
            let y = cache.run_prefill_layer(1, &groups, resolve, &st)?;
            assert_eq!(cache.pf_stats.pre_used, used, "선행 투입 수");
            d.memcpy_d2h_async_at(output.as_mut_slice(), y, &st).map_err(err)?;
            st.synchronize().map_err(err)?;
            let mut expected = vec![0f32; n * D];
            let mut lo = 0;
            while lo < TOP {
                let hi = if lo == 0 && hot > 0 { hot } else { (lo + prefill_slots()/2).min(TOP) };
                for t in (0..n).step_by(HY41_MAX_M) {
                    let m = (n-t).min(HY41_MAX_M);
                    let mut b = input.batch(t, m);
                    let w: Vec<_> = b.ids.iter().zip(b.weights).map(|(&id,&v)| {
                        if (lo..hi).contains(&(id as usize)) { v } else { 0. }
                    }).collect();
                    b.weights = &w;
                    b.residual = None;
                    let mut part = vec![0f32; m * D];
                    reference.run(&b, resolve, &mut part)?;
                    for (v, p) in expected[t*D..].iter_mut().zip(part) {
                        *v += p;
                    }
                }
                lo = hi;
            }
            let diff = bytes(&expected).chunks_exact(4).zip(output.as_slice().chunks_exact(4)).filter(|(a,b)| a != b).count();
            eprintln!("상주={hot} 선행={used} 비트 차이={diff}/{}", n*D);
            assert_eq!(diff, 0);
        }
        drop((reference, output, pin, dev, st));
        d.primary_ctx_release(0).map_err(err)?;
        Ok(())
    }

    #[test]
    #[ignore = "16종 1536차원 전체 스칼라 대조는 release에서 수행"]
    fn pipeline_parity() {
        let mut seed = 436;
        let input = Inputs::new(&mut seed, 2);
        let b = input.batch(0, 2);
        for c in 0..16 {
            let model = Model::new(&mut seed, c, c);
            let ex = model.view();
            let mut expected = model.reference(&b);
            let mut got = vec![0.; 2 * D];
            let w = [0.125, 0.37];
            for (i, v) in expected.iter_mut().enumerate() {
                *v *= w[i / D];
            }
            unsafe {
                run_expert_batch(
                    &ex.gate_up.cpu(2 * D),
                    &ex.down.cpu(D),
                    b.x,
                    b.scales,
                    b.sums,
                    2,
                    &w,
                    &mut got,
                    &mut vec![0; scratch_bytes(2)],
                )
            }
            .unwrap();
            let max = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            println!(
                "code={c} max_abs_err={max} cos={:.10}",
                cos(&got, &expected)
            );
            assert_eq!(
                bytes(&got)
                    .iter()
                    .zip(bytes(&expected))
                    .filter(|(a, b)| a != b)
                    .count(),
                0
            );
        }
    }

    #[test]
    #[ignore = "GPU0 전용 잠금 안에서 실행"]
    fn hybrid() {
        let driver = CudaDriver::load().unwrap();
        driver.init().unwrap();
        let gpu = driver.device(0).unwrap();
        let ctx = driver.primary_ctx_retain(gpu).unwrap();
        driver.ctx_set_current(ctx).unwrap();
        let mut seed = 9937;
        let mut models: Vec<_> = (0..16)
            .map(|i| Model::new(&mut seed, 5 + i % 9, 13 - i % 9))
            .collect();
        let signs = models[0].gate.input.clone();
        for model in &mut models {
            model.gate.input.clone_from(&signs);
        }
        let input = Inputs::new(&mut seed, 16);
        let resolve = |i: usize| Ok(models[i].view());
        let b = input.batch(0, 16);
        let mut reference = vec![0.; D * 16];
        for (e, model) in models.iter().enumerate() {
            let one = model.reference(&b);
            for t in 0..16 {
                let k = b.ids[t * TOP..(t + 1) * TOP]
                    .iter()
                    .position(|&id| id == e as u32)
                    .unwrap();
                for j in t * D..(t + 1) * D {
                    reference[j] += one[j] * b.weights[t * TOP + k];
                }
            }
        }
        for (a, r) in reference.iter_mut().zip(&input.r) {
            *a += r;
        }
        let mut gpu_ref = vec![];
        let mut hybrid_ref = vec![];
        let len = slot_bytes(13).unwrap();
        for h in [16, 10, 0] {
            let mut cache = Hy41ExpertCache::new(&driver, 16 * len, 13, u32::MAX).unwrap();
            // AR==Spec 비트 동일 단언은 순수 CPU 미스 경로(3-Way 끔) 계약이다.
            cache.set_pcie_policy(false, None).unwrap();
            for i in 0..h {
                cache.admit(1, i as u16, models[i].view()).unwrap();
            }
            let mut full = vec![0.; D * 16];
            cache.run(&b, resolve, &mut full).unwrap();
            assert_eq!(cache.stats.hits, h as u64);
            if h == 16 {
                gpu_ref = full.clone();
            }
            if h == 10 {
                hybrid_ref = full.clone();
            }
            for m in [1, 4, 8, 16] {
                let mut y = vec![0.; D * m];
                cache.run(&input.batch(0, m), resolve, &mut y).unwrap();
                let c = cos(&y, &reference[..m * D]);
                let g = cos(&y, &gpu_ref[..m * D]);
                let z = if h == 0 {
                    cos(&y, &hybrid_ref[..m * D])
                } else {
                    1.
                };
                println!("hit={h} M={m} scalar={c:.10} gpu={g:.10} hybrid={z:.10}");
                assert!(c >= 0.99999 && g >= 0.99999 && z >= 0.99999);
                assert!(bytes(&y) == bytes(&full[..m * D]));
                if m == 4 {
                    for t in 0..4 {
                        let mut one = vec![0.; D];
                        cache.run(&input.batch(t, 1), resolve, &mut one).unwrap();
                        assert!(bytes(&one) == bytes(&y[t * D..(t + 1) * D]));
                    }
                    println!("hit={h} ARx4=Spec 비트 일치");
                }
                if h == 10 && std::env::var_os("HY41_BENCH").is_some() {
                    let mut times = [Vec::new(), Vec::new()];
                    for j in 0..36 {
                        for k in [j % 2, 1 - j % 2] {
                            let now = Instant::now();
                            cache
                                .execute(&input.batch(0, m), resolve, Some(&mut y), None, k == 0)
                                .unwrap();
                            if j >= 5 {
                                times[k].push(now.elapsed().as_secs_f64() * 1e6);
                            }
                        }
                    }
                    for v in &mut times {
                        v.sort_by(f64::total_cmp);
                    }
                    println!(
                        "M={m} 순차={:.1}us 병렬={:.1}us",
                        times[0][15], times[1][15]
                    );
                }
            }
        }
        // 입력 복사 없이 장치에 있는 A8을 재사용하고 희소 경로별 누적 순서를 확인한다.
        {
            let mut cache = Hy41ExpertCache::new(&driver, 10 * len, 13, u32::MAX).unwrap();
            // AR==Spec 비트 동일 단언은 순수 CPU 미스 경로(3-Way 끔) 계약이다.
            cache.set_pcie_policy(false, None).unwrap();
            for id in 0..10 {
                cache.admit(1, id, models[id as usize].view()).unwrap();
            }
            let (_, s, u, size) = crate::fitq2_exec::fitq2_a8_scratch_layout(16, D).unwrap();
            let mut data = vec![0u8; size];
            for (i, v) in [
                (0, bytes(b.x)),
                (s as usize, bytes(b.scales)),
                (u as usize, bytes(b.sums)),
            ] {
                data[i..i + v.len()].copy_from_slice(v);
            }
            let st = driver.stream_create(1).unwrap();
            let dev = driver.mem_alloc(size).unwrap();
            dev.copy_from_host(&data, &st).unwrap();
            st.synchronize().unwrap();
            let ans = cache.run_device(&b, resolve, &dev, 16, D, &st).unwrap();
            let mut raw = vec![0u8; OUT];
            ans.copy_to_host(&mut raw, &st).unwrap();
            st.synchronize().unwrap();
            assert!(raw == bytes(&hybrid_ref));
            let mut sparse = Inputs::new(&mut seed, 4);
            for (j, id) in sparse.ids.iter_mut().enumerate() {
                if j / TOP % 2 == 1 {
                    *id += 16;
                }
            }
            let at = |i: usize| Ok(models[i % 16].view());
            let mut all = vec![0.; 4 * D];
            cache.run(&sparse.batch(0, 4), at, &mut all).unwrap();
            for t in 0..4 {
                let mut one = vec![0.; D];
                cache.run(&sparse.batch(t, 1), at, &mut one).unwrap();
                assert!(bytes(&one) == bytes(&all[t * D..(t + 1) * D]));
            }
        }
        // 실제 승격, 교체, 다음 배치의 혼합 히트를 확인한다.
        {
            let mut cache = Hy41ExpertCache::new(&driver, len, 13, 2).unwrap();
            // AR==Spec 비트 동일 단언은 순수 CPU 미스 경로(3-Way 끔) 계약이다.
            cache.set_pcie_policy(false, None).unwrap();
            let mut y = vec![0.; D];
            for n in 0..3 {
                cache.run(&input.batch(0, 1), resolve, &mut y).unwrap();
                assert_eq!(cache.stats.promotions, n);
                assert!(cos(&y, &reference[..D]) >= 0.99999);
            }
            assert_eq!(cache.stats.hits, 1);
        }
        driver.primary_ctx_release(gpu).unwrap();
    }

    /// 게이트: 3-Way(PCIe Scratch GPU 실행) vs 순수 CPU 행 분할 층 출력 정합(cos ≥ 0.999999).
    /// 실모델 L1/10/21/41 × M=1,4, 승격 없음(Hit 0) → 미스 전량이 분배 대상.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 모델 파일 + GPU0 필요"]
    fn real_model_three_way_parity() {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = std::path::Path::new(&root);
        let pack = ds_core::fitq2_pack::Fitq2Pack::open_matching(dir, |m| {
            crate::hy41_weights::hy41_shards(m, true)
        }).unwrap();
        let index = crate::hy41_weights::Hy41HostExpertIndex::from_manifest(pack.manifest()).unwrap();
        let driver = CudaDriver::load().unwrap();
        driver.init().unwrap();
        let ctx = driver.primary_ctx_retain(0).unwrap();
        driver.ctx_set_current(ctx).unwrap();
        let len = slot_bytes(13).unwrap();
        let mut cpu = Hy41ExpertCache::new(&driver, len, 13, u32::MAX).unwrap();
        cpu.set_pcie_policy(false, None).unwrap();
        let mut worst = 1.0f64;
        let mut worst_abs = 0.0f64;
        let mut n = 0usize;
        for share in [0.5f32, 0.85] {
            let mut bus = Hy41ExpertCache::new(&driver, len, 13, u32::MAX).unwrap();
            bus.set_pcie_policy(true, Some(share)).unwrap();
            let mut seed = 99u32;
            for m in [1usize, 4] {
                let input = Inputs::new(&mut seed, m);
                for layer in [1usize, 10, 21, 41] {
                    let table = index.layer(layer).unwrap();
                    let mut ids = Vec::with_capacity(m * TOP);
                    for t in 0..m {
                        let mut used = std::collections::HashSet::new();
                        while used.len() < TOP {
                            // 토큰 간 일부 공유(nt>1)가 생기도록 0..48 범위에서 고른다.
                            let id = (rnd(&mut seed) % 48) as u32 + (t as u32 % 2) * 8;
                            if used.insert(id) {
                                ids.push(id);
                            }
                        }
                    }
                    let ws: Vec<f32> = (0..m * TOP).map(|i| 0.02 + (i % TOP) as f32 * 0.005).collect();
                    let batch = RoutedBatch {
                        layer: layer as u16,
                        ids: &ids,
                        weights: &ws,
                        x: &input.x,
                        scales: &input.sc,
                        sums: &input.su,
                        residual: None,
                    };
                    let resolve = |id: usize| -> Result<Expert<'_>> {
                        let r = table.resolve(&pack, id)?;
                        Ok(Expert {
                            gate_up: Projection::try_from(r.gate_up)?,
                            down: Projection::try_from(r.down)?,
                        })
                    };
                    let mut y_cpu = vec![0f32; m * D];
                    let mut y_bus = vec![0f32; m * D];
                    let b0 = bus.stats.bus_experts;
                    cpu.run(&batch, resolve, &mut y_cpu).unwrap();
                    bus.run(&batch, resolve, &mut y_bus).unwrap();
                    assert!(bus.stats.bus_experts > b0, "PCIe 분배 0건");
                    let c = cos(&y_cpu, &y_bus);
                    let a = y_cpu
                        .iter()
                        .zip(&y_bus)
                        .map(|(p, q)| (*p as f64 - *q as f64).abs())
                        .fold(0.0, f64::max);
                    worst = worst.min(c);
                    worst_abs = worst_abs.max(a);
                    n += 1;
                }
            }
            eprintln!(
                "THREE_WAY_PARITY share={share} bus={} cpu={} early={} late={}",
                bus.stats.bus_experts, bus.stats.cpu_experts, bus.stats.fetch_early, bus.stats.fetch_late
            );
        }
        eprintln!("THREE_WAY_PARITY cases={n} worst_cos={worst:.10} worst_abs={worst_abs:.3e}");
        drop(cpu);
        driver.primary_ctx_release(0).unwrap();
        assert!(worst >= 0.999999, "3-Way vs CPU 정합 미달: {worst}");
    }

    /// CPU 전용 실모델 전문가 풀 벤치(GPU 불필요): 층별 무작위 Cold 전문가 n개 × M 토큰.
    /// `HY41_CPU_BENCH_N`(쉼표 목록, 기본 1,2,4,6,8,11,12,24), `HY41_CPU_BENCH_M`(기본 1).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 전문가 샤드 필요(GPU 불필요)"]
    fn real_cpu_pool_bench() {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = std::path::Path::new(&root);
        let pack = ds_core::fitq2_pack::Fitq2Pack::open_matching(dir, |m| {
            crate::hy41_weights::hy41_shards(m, true)
        }).unwrap();
        let index = crate::hy41_weights::Hy41HostExpertIndex::from_manifest(pack.manifest()).unwrap();
        if std::env::var("HY41_PREFAULT").ok().as_deref() != Some("0") {
            let t = std::time::Instant::now();
            let b = pack.populate_read();
            eprintln!(
                "HY41_CPU_BENCH prefault {:.1} GiB {:.2}s",
                b as f64 / 1073741824.0,
                t.elapsed().as_secs_f64()
            );
        }
        let ns: Vec<usize> = std::env::var("HY41_CPU_BENCH_N")
            .unwrap_or_else(|_| "1,2,4,6,8,11,12,24".into())
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        let m: usize = std::env::var("HY41_CPU_BENCH_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let mut pool = Hy41CpuExpertPool::new().unwrap();
        let mut seed = 4242u32;
        let input = Inputs::new(&mut seed, m);
        let mut y = vec![0f32; m * D];
        for &n in &ns {
            let (mut wall, mut busy, mut bytes, mut cnt) = (0u64, 0u64, 0u64, 0u64);
            for rep in 0..82usize {
                let layer = 1 + rep % 41;
                let table = index.layer(layer).unwrap();
                let mut jobs = Vec::new();
                let mut used = std::collections::HashSet::new();
                while jobs.len() < n {
                    let id = (rnd(&mut seed) % 512) as usize;
                    if !used.insert(id) {
                        continue;
                    }
                    let r = table.resolve(&pack, id).unwrap();
                    let ex = Expert {
                        gate_up: Projection::try_from(r.gate_up).unwrap(),
                        down: Projection::try_from(r.down).unwrap(),
                    };
                    bytes += expert_bytes(ex) as u64;
                    jobs.push(
                        ColdExpertJob::new(ex.gate_up.cpu(2 * D), ex.down.cpu(D))
                            .with_weights(&vec![0.1f32; m]),
                    );
                }
                let mut req = ColdBatchRequest {
                    m_tokens: m,
                    experts: &jobs,
                    x_i8: &input.x,
                    scale_a: &input.sc,
                    sum_a: &input.su,
                    y_out: &mut y,
                };
                let st = unsafe { pool.run_batch(&mut req) }.unwrap();
                wall += st.wall_ns;
                busy += st.busy_ns;
                cnt += n as u64;
            }
            eprintln!(
                "HY41_CPU_BENCH n={n} m={m} thr={} us_per_layer={:.1} us_per_exp={:.1} gbps={:.2} busy_thr={:.2}",
                pool.num_threads(),
                wall as f64 / 1e3 / 82.0,
                wall as f64 / 1e3 / cnt as f64,
                bytes as f64 / wall as f64,
                busy as f64 / wall as f64
            );
        }
    }

    /// 게이트(GPU 불필요): 실모델 전문가 6개 원본 FITQ2 vs Q6_0(cos ≥ 0.9990) / Q5_0(cos ≥ 0.9970)
    /// + Cold 96전문가 물리 12코어 벤치(`μs/exp`, 실효 GB/s; 4세트 순환으로 L3 재사용 제거).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 전문가 샤드 필요(GPU 불필요)"]
    fn real_fast_format_cos_and_bench() {
        use crate::hy41_cpu_avx2::{fast_convert, fast_expert_bytes, fast_row_bytes, fast_tensor};
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = std::path::Path::new(&root);
        let pack = ds_core::fitq2_pack::Fitq2Pack::open_matching(dir, |m| {
            crate::hy41_weights::hy41_shards(m, true)
        }).unwrap();
        let index = crate::hy41_weights::Hy41HostExpertIndex::from_manifest(pack.manifest()).unwrap();
        let b = pack.populate_read();
        eprintln!("FAST_REAL prefault {:.1} GiB", b as f64 / 1073741824.0);
        let resolve = |layer: usize, id: usize| {
            let r = index.layer(layer).unwrap().resolve(&pack, id).unwrap();
            Expert {
                gate_up: Projection::try_from(r.gate_up).unwrap(),
                down: Projection::try_from(r.down).unwrap(),
            }
        };
        let convert = |ex: Expert<'_>, code: u32| -> (Vec<u8>, ColdExpertJob, u64) {
            let rb = fast_row_bytes(code, D);
            let mut buf = vec![0u8; fast_expert_bytes(code)];
            let (gu, dn) = (ex.gate_up.cpu(2 * D), ex.down.cpu(D));
            let (a, b) = buf.split_at_mut(rb * 2 * D);
            let lossy = unsafe { fast_convert(&gu, code, a).unwrap() + fast_convert(&dn, code, b).unwrap() };
            let job = ColdExpertJob::new(
                fast_tensor(&gu, code, buf.as_ptr()),
                fast_tensor(&dn, code, unsafe { buf.as_ptr().add(rb * 2 * D) }),
            );
            (buf, job, lossy)
        };
        // 1) 정확성: 층·코덱이 다른 6개 전문가, M=1 단일 스레드 전 파이프라인 출력 cos.
        let mut seed = 2027u32;
        let input = Inputs::new(&mut seed, 1);
        let picks = [(1usize, 3usize), (5, 100), (11, 7), (21, 300), (33, 42), (41, 511)];
        let mut worst = [1.0f64; 3];
        let groups = ((3 * D * D) / 32) as u64;
        for &(layer, id) in &picks {
            let ex = resolve(layer, id);
            let orig = ColdExpertJob::new(ex.gate_up.cpu(2 * D), ex.down.cpu(D));
            let mut scratch = vec![0u8; scratch_bytes(1)];
            let mut y0 = vec![0f32; D];
            unsafe { run_expert_batch(&orig.gate_up, &orig.down, &input.x[..D], &input.sc[..12], &input.su[..12], 1, &[1.0], &mut y0, &mut scratch) }.unwrap();
            for (fi, code) in [HY41_CODE_Q6G32, HY41_CODE_Q5G32, HY41_CODE_Q4G32].into_iter().enumerate() {
                let tc = Instant::now();
                let (_buf, job, lossy) = convert(ex, code);
                let conv_ms = tc.elapsed().as_secs_f64() * 1e3;
                let mut y1 = vec![0f32; D];
                unsafe { run_expert_batch(&job.gate_up, &job.down, &input.x[..D], &input.sc[..12], &input.su[..12], 1, &[1.0], &mut y1, &mut scratch) }.unwrap();
                let c = cos(&y0, &y1);
                worst[fi] = worst[fi].min(c);
                eprintln!(
                    "FAST_REAL_COS L{layer} E{id} codes=({},{}) fmt={code} cos={c:.6} lossy_pct={:.2} conv_ms={conv_ms:.1}",
                    ex.gate_up.code, ex.down.code, lossy as f64 * 100.0 / groups as f64
                );
            }
        }
        eprintln!("FAST_REAL_COS worst_q6={:.6} worst_q5={:.6} worst_q4={:.6}", worst[0], worst[1], worst[2]);
        // 2) Cold 벤치: 96전문가 × 4세트(서로 다른 전문가) → 12개씩 층 배치, 세트 순환.
        let mut pool = Hy41CpuExpertPool::new().unwrap();
        let mut rng = 99u32;
        let mut keys = std::collections::HashSet::new();
        while keys.len() < 384 {
            keys.insert((1 + rnd(&mut rng) as usize % 41, rnd(&mut rng) as usize % 512));
        }
        let keys: Vec<_> = keys.into_iter().collect();
        let mut y = vec![0f32; D];
        for code in [0u32, HY41_CODE_Q6G32, HY41_CODE_Q5G32, HY41_CODE_Q4G32] {
            let mut bufs = Vec::new();
            let mut jobs = Vec::new();
            let mut bytes_per = Vec::new();
            for &(l, i) in &keys {
                let ex = resolve(l, i);
                if code == 0 {
                    jobs.push(ColdExpertJob::new(ex.gate_up.cpu(2 * D), ex.down.cpu(D)).with_weights(&[0.1]));
                    bytes_per.push(expert_bytes(ex) as u64);
                } else {
                    let (b, j, _) = convert(ex, code);
                    bufs.push(b);
                    jobs.push(j.with_weights(&[0.1]));
                    bytes_per.push(fast_expert_bytes(code) as u64);
                }
            }
            let (mut wall, mut bytes, mut n) = (0u64, 0u64, 0u64);
            for rep in 0..3 {
                for chunk in 0..4 {
                    let r = chunk * 96..chunk * 96 + 96;
                    let mut req = ColdBatchRequest {
                        m_tokens: 1,
                        experts: &jobs[r.clone()],
                        x_i8: &input.x[..D],
                        scale_a: &input.sc[..12],
                        sum_a: &input.su[..12],
                        y_out: &mut y,
                    };
                    let st = unsafe { pool.run_batch(&mut req) }.unwrap();
                    if rep > 0 {
                        wall += st.wall_ns;
                        bytes += bytes_per[r].iter().sum::<u64>();
                        n += 96;
                    }
                }
            }
            eprintln!(
                "FAST_REAL_BENCH fmt={} thr={} us_per_exp={:.1} gbps={:.2}",
                if code == 0 { "fitq2".to_string() } else { code.to_string() },
                pool.num_threads(),
                wall as f64 / 1e3 / n as f64,
                bytes as f64 / wall as f64
            );
        }
        assert!(worst[0] >= 0.9990, "Q6 cos 미달 {}", worst[0]);
        assert!(worst[1] >= 0.9970, "Q5 cos 미달 {}", worst[1]);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 모델 파일 + GPU0 필요"]
    fn real_model_gpu_cpu_parity() {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = std::path::Path::new(&root);
        let pack = ds_core::fitq2_pack::Fitq2Pack::open_matching(dir, |m| {
            crate::hy41_weights::hy41_shards(m, true)
        }).unwrap();
        let index = crate::hy41_weights::Hy41HostExpertIndex::from_manifest(pack.manifest()).unwrap();
        let driver = CudaDriver::load().unwrap();
        driver.init().unwrap();
        let ctx = driver.primary_ctx_retain(0).unwrap();
        driver.ctx_set_current(ctx).unwrap();

        let len = slot_bytes(13).unwrap();
        let mut cpu_cache = Hy41ExpertCache::new(&driver, len, 13, u32::MAX).unwrap();
        let mut gpu_cache = Hy41ExpertCache::new(&driver, len, 13, u32::MAX).unwrap();
        let mut seed = 777u32;
        let input = Inputs::new(&mut seed, 4);
        let mut checked = 0usize;
        let mut worst_abs = 0.0f64;
        let mut worst_cos = 1.0f64;
        let mut bad = 0usize;

        for layer in [1usize, 10, 21, 41] {
            let table = index.layer(layer).unwrap();
            // 각 (gate_code, down_code) 조합 대표 + 앞 16개 전문가 점검
            let mut seen = std::collections::HashSet::new();
            let mut pick = Vec::new();
            for id in 0..512usize {
                let r = table.resolve(&pack, id).unwrap();
                let key = (r.gate_up.meta.code_id, r.down.meta.code_id);
                if id < 16 || seen.insert(key) {
                    pick.push((id, key.0, key.1));
                }
            }
            for &(id, gc, dc) in &pick {
                let r = table.resolve(&pack, id).unwrap();
                let ex = Expert {
                    gate_up: Projection::try_from(r.gate_up).unwrap(),
                    down: Projection::try_from(r.down).unwrap(),
                };
                let ids = vec![id as u32; TOP];
                let mut ws = vec![0.0f32; TOP];
                ws[0] = 1.0;
                let batch = RoutedBatch {
                    layer: layer as u16,
                    ids: &ids,
                    weights: &ws,
                    x: &input.x[..D],
                    scales: &input.sc[..12],
                    sums: &input.su[..12],
                    residual: None,
                };
                gpu_cache.admit(layer as u16, id as u16, ex).unwrap();
                let mut y_cpu = vec![0.0f32; D];
                let mut y_gpu = vec![0.0f32; D];
                cpu_cache.run(&batch, |_| Ok(ex), &mut y_cpu).unwrap();
                gpu_cache.run(&batch, |_| Ok(ex), &mut y_gpu).unwrap();
                let c = cos(&y_cpu, &y_gpu);
                let max_abs = y_cpu
                    .iter()
                    .zip(&y_gpu)
                    .map(|(a, b)| (*a as f64 - *b as f64).abs())
                    .fold(0.0f64, f64::max);
                checked += 1;
                if max_abs > worst_abs {
                    worst_abs = max_abs;
                }
                if c < worst_cos {
                    worst_cos = c;
                }
                if c < 0.99999 {
                    bad += 1;
                    eprintln!(
                        "BAD L{layer} id={id} gate_c={gc} down_c={dc} cos={c:.10} max_abs={max_abs:.6e}"
                    );
                }
            }
        }
        eprintln!(
            "REAL_PARITY checked={checked} bad={bad} worst_cos={worst_cos:.10} worst_abs={worst_abs:.6e}"
        );
        drop(cpu_cache);
        drop(gpu_cache);
        driver.primary_ctx_release(0).unwrap();
        assert_eq!(bad, 0, "실모델 GPU↔CPU 불일치 {bad}건 발견");
    }
}
