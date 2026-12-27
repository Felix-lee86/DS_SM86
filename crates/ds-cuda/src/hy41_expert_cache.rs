//! Hy4.1의 한 모델 전용 전역 전문가 캐시. 키는 (층, 전문가)이다.
//! 라우터와 층 공용 입력 회전은 호출자가 한 번만 실행한다.
//! 실제 down 부호는 전문가마다 다르므로 두 경로 모두 역회전 후 가중합한다.

use crate::cubin_registry::{embedded_cubin, KernelId, KernelId::*};
use crate::driver::{CudaDriver, CudaEvent, CudaModule, CudaStream, DeviceBuf, PinnedBuf};
use crate::hy41_cpu_avx2::*;
use crate::hy41_weights::Hy41ResolvedProj;
use std::collections::HashMap;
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
        if t.rot_in != 128 || t.rot_out != 128 || t.a8_block_size != 128 || t.k != D as u32 {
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
            || self.out_signs.len() != n / 8
            || self.in_signs.len() != D / 8
            || [self.streams, self.rows, self.out_signs, self.in_signs]
                .iter()
                .any(|s| s.as_ptr() as usize % 4 != 0)
        {
            return Err(format!("Hy41 전문가 형식 오류 (N={n}, code={})", self.code));
        }
        Ok(())
    }
    fn cpu(self, n: usize) -> Hy41Avx2Tensor {
        Hy41Avx2Tensor::new(
            self.code,
            n as u32,
            D as u32,
            self.unit,
            self.streams.as_ptr().cast(),
            self.rows.as_ptr().cast(),
            self.out_signs.as_ptr().cast(),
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
    ex.gate_up.streams.len() + ex.down.streams.len() + 3 * D * 4 + 5 * D / 8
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
}
struct Lru {
    slots: Vec<Slot>,
    index: HashMap<Key, usize>,
    first: usize,
    last: usize,
    capacity: usize,
}
impl Lru {
    fn new(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            index: HashMap::with_capacity(capacity),
            first: NONE,
            last: NONE,
            capacity,
        }
    }
    fn touch(&mut self, i: usize) {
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
    #[cfg(test)]
    fn reserve(&mut self) -> usize {
        self.reserve_evict().0
    }
    /// 슬롯을 확보하고 교체로 밀려난 키를 함께 돌려준다.
    fn reserve_evict(&mut self) -> (usize, Option<Key>) {
        let i = if self.slots.len() < self.capacity {
            self.slots.push(Slot {
                prev: NONE,
                next: NONE,
                ..Slot::default()
            });
            self.slots.len() - 1
        } else {
            self.last
        };
        let old = self.slots[i].key.take();
        if let Some(old) = old {
            self.index.remove(&old);
        }
        self.touch(i);
        (i, old)
    }
}

#[derive(Default, Debug)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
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
    /// Cache-Aware Routing 상주 마스크 `[41][512]` 핀 미러(1=GPU 슬롯 공개됨) + 장치 사본 + 층별 dirty.
    resident: PinnedBuf<'d>,
    resident_dev: DeviceBuf<'d>,
    resident_dirty: Vec<bool>,
    pub stats: CacheStats,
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
        if budget < max_len || threshold < 2 {
            return Err("슬롯 1개 이상, 승격 임계치 2 이상 필요".into());
        }
        let mem = |n| d.mem_alloc(n).map_err(err);
        let pin = |n| d.mem_host_alloc(n).map_err(err);
        let mut tiers = Vec::new();
        if max_code >= 13 && budget >= max_len * 32 {
            let s_len = slot_bytes(9)?; // fq1p75..fq3p5 (3.12 MiB)
            let m_len = slot_bytes(12)?; // fq4..fq5 (4.44 MiB)
            let l_len = max_len; // fq5p5 (4.89 MiB)
            let s_cap = ((budget * 28 / 100) / s_len).min(41 * 512);
            let l_cap = ((budget * 5 / 100) / l_len).max(1).min(41 * 512);
            let rem = budget.saturating_sub(s_cap * s_len + l_cap * l_len);
            let m_cap = (rem / m_len).min(41 * 512);
            for (len, cap) in [(s_len, s_cap), (m_len, m_cap), (l_len, l_cap)] {
                if cap > 0 {
                    tiers.push(Tier {
                        slots: mem(cap * len)?,
                        slot_len: len,
                        lru: Lru::new(cap),
                    });
                }
            }
        } else if max_code >= 10 && budget >= max_len * 32 {
            let s_len = slot_bytes(9)?;
            let s_cap = ((budget * 30 / 100) / s_len).min(41 * 512);
            let rem = budget.saturating_sub(s_cap * s_len);
            let l_cap = (rem / max_len).max(1).min(41 * 512);
            for (len, cap) in [(s_len, s_cap), (max_len, l_cap)] {
                if cap > 0 {
                    tiers.push(Tier {
                        slots: mem(cap * len)?,
                        slot_len: len,
                        lru: Lru::new(cap),
                    });
                }
            }
        } else {
            let cap = (budget / max_len).min(41 * 512);
            tiers.push(Tier {
                slots: mem(cap * max_len)?,
                slot_len: max_len,
                lru: Lru::new(cap),
            });
        }
        let space = 16 + MAX * (12 * 8 + 4 * HY41_MAX_M) + HY41_MAX_M * (D + 96) + OUT;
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

    /// 전체 계층 합산 GPU 슬롯 수용량.
    pub fn total_capacity(&self) -> usize {
        self.tiers.iter().map(|t| t.lru.capacity).sum()
    }

    fn tier_for_size(&self, size: usize) -> Option<usize> {
        self.tiers.iter().position(|t| size <= t.slot_len)
    }

    fn lookup_slot(&mut self, key: Key) -> Option<Slot> {
        for tier in &mut self.tiers {
            if let Some(&i) = tier.lru.index.get(&key) {
                tier.lru.touch(i);
                return Some(tier.lru.slots[i]);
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

    fn admit_inner(&mut self, layer: u16, id: u16, ex: Expert<'_>, sync_now: bool) -> Result<()> {
        // 직전 승격 H2D(약 0.38 ms)는 다음 층 계산(수 ms) 중 이미 완료됨 → upload 핀 버퍼 안전 회수.
        self.flush_promotions()?;
        let key = (layer, id);
        if self.lookup_slot(key).is_some() {
            return Ok(());
        }
        ex.validate()?;
        let size = expert_bytes(ex);
        let ti = self.tier_for_size(size).ok_or("전문가 슬롯 크기 초과")?;
        let tier = &mut self.tiers[ti];
        // 티어가 꽉 차 교체가 발생할 때만 컴퓨트 스트림의 구 슬롯 읽기가 끝났음을 보장.
        if tier.lru.slots.len() >= tier.lru.capacity {
            self.st.synchronize().map_err(err)?;
        }
        let (i, evicted) = tier.lru.reserve_evict();
        let base = tier.slots.as_raw() + (i * tier.slot_len) as u64;
        let mut offset = 0;
        let mut pack = |p: Projection<'_>| {
            let mut cols = [0u64; 6];
            for (col, src) in [p.streams, p.rows, p.out_signs, p.in_signs]
                .iter()
                .enumerate()
            {
                cols[col] = base + offset as u64;
                self.upload.as_mut_slice()[offset..offset + src.len()].copy_from_slice(src);
                offset += src.len();
            }
            cols[4] = p.code as u64;
            cols[5] = p.unit.to_bits() as u64;
            cols
        };
        let slot = &mut tier.lru.slots[i];
        slot.gate = pack(ex.gate_up);
        slot.down = pack(ex.down);
        self.driver
            .memcpy_h2d_async_at(base, &self.upload.as_slice()[..offset], &self.copy_st)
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

    /// 동기 워밍업/승격(호출 즉시 GPU LRU에서 히트 가능).
    pub fn admit(&mut self, layer: u16, id: u16, ex: Expert<'_>) -> Result<()> {
        self.admit_inner(layer, id, ex, true)
    }

    fn launch(
        &self,
        id: KernelId,
        grid: [u32; 3],
        threads: u32,
        p: &mut [*mut c_void],
    ) -> Result<()> {
        let f = self.module.function(id.symbol()).map_err(err)?;
        unsafe {
            f.launch_raw(
                grid,
                [threads, 1, 1],
                0,
                &self.st,
                p.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
        .map_err(err)
    }

    fn hits(
        &mut self,
        b: &RoutedBatch<'_>,
        m: usize,
        tab: &ActiveExpertTable,
        device_a8: Option<[u64; 3]>,
    ) -> Result<u64> {
        let h = tab.gate[0].len() as u32;
        let mut pos = 0usize;
        let base = self.data.as_raw();
        let mut append = |v: &[u8], align: usize| {
            pos = (pos + align - 1) & !(align - 1);
            let addr = base + pos as u64;
            self.input.as_mut_slice()[pos..pos + v.len()].copy_from_slice(v);
            pos += v.len();
            addr
        };
        for col in tab.gate.iter().chain(&tab.down) {
            append(bytes(col), 8);
        }
        let weights = append(bytes(&tab.weights), 4);
        let [x, sc, su] = if h == 0 {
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
        self.data
            .copy_from_host(&self.input.as_slice()[..pos], &self.st)
            .map_err(err)?;
        let m = m as u32;
        let down = base + 48 * h as u64;
        if h > 0 {
            self.launch(
                Hy41MoeProject,
                [24, h, 1],
                256,
                args![base, x, sc, su, self.gu.as_raw(), m, 3072i32],
            )?;
            let a = self.mid.as_raw();
            let scales = a + u64::from(h * m) * 1536;
            let sums = scales + u64::from(h * m) * 48;
            self.launch(
                Hy41MoeMid,
                [12, m, h],
                128,
                args![down, self.gu.as_raw(), a, scales, sums],
            )?;
            self.launch(
                Hy41MoeProject,
                [12, h, 1],
                256,
                args![down, a, scales, sums, self.down.as_raw(), m, 1536i32],
            )?;
        }
        self.launch(
            Hy41MoeReduce,
            [12, m, 1],
            128,
            args![self.down.as_raw(), weights, self.hit.as_raw(), h],
        )?;
        Ok(residual)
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
        self.execute(b, resolve, None, Some([x, x + s, x + u]), false)?;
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
            routes.entry(id as u16).or_insert([0f32; HY41_MAX_M])[i / TOP] += w;
        }
        let mut active = ActiveExpertTable {
            gate: Default::default(),
            down: Default::default(),
            weights: Vec::new(),
        };
        let mut cold = Vec::new();
        let mut promote_cands: Vec<(u16, Expert<'a>, u32)> = Vec::new();
        for (id, w) in routes {
            let key = (b.layer, id);
            if let Some(slot) = self.lookup_slot(key) {
                active.push(slot, &w[..m]);
                self.stats.hits += 1;
            } else if self.skip_cpu_miss {
                self.stats.misses += 1;
            } else {
                let ex = resolve(id as usize)?;
                ex.validate()?;
                cold.push(
                    ColdExpertJob::new(ex.gate_up.cpu(2 * D), ex.down.cpu(D)).with_weights(&w[..m]),
                );
                self.stats.misses += 1;
                let tok_hits = w[..m].iter().filter(|&&v| v != 0.0).count() as u32;
                let c = self.counts.entry(key).or_default();
                *c = c.saturating_add(tok_hits.max(1));
                if *c >= self.threshold && expert_bytes(ex) <= self.max_slot_len {
                    promote_cands.push((id, ex, *c));
                }
            }
        }
        let compute = (|| {
            let residual = self.hits(b, m, &active, device_a8)?;
            if serial {
                self.st.synchronize().map_err(err)?;
            }
            let len = m * D * 4;
            let mut miss = 0u64;
            if !cold.is_empty() {
                // GPU 발행 직후 핀 메모리의 세대 번호를 올린다. 여기서 CPU만 기다린다.
                // 포인터는 검증한 mmap 슬라이스에서 왔고 풀의 마지막 워커까지 유효하다.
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
                unsafe { self.pool.run_layer(b.layer as u32, &mut req) }?;
                self.miss
                    .copy_from_host(&self.result.as_slice()[..len], &self.st)
                    .map_err(err)?;
                miss = self.miss.as_raw();
            }
            self.launch(
                Hy41MoeFinish,
                [(m * 12) as u32, 1, 1],
                128,
                args![self.hit.as_raw(), miss, residual, self.y.as_raw()],
            )?;
            if y.is_some() {
                self.y
                    .copy_to_host(&mut self.result.as_mut_slice()[..len], &self.st)
                    .map_err(err)?;
            }
            Ok::<(), String>(())
        })();
        // 중간 오류·호스트 출력 때는 핀 버퍼 재사용 전에 발행된 DMA를 마친다.
        // 장치 출력은 완료 이벤트만 기록하고 소비 스트림이 GPU에서 대기한다.
        if compute.is_err() || y.is_some() {
            self.st.synchronize().map_err(err)?;
        } else {
            self.done.record(&self.st).map_err(err)?;
        }
        compute?;
        if let Some(y) = y {
            y.copy_from_slice(unsafe {
                std::slice::from_raw_parts(self.result.as_ptr().cast::<f32>(), m * D)
            });
        }
        if !promote_cands.is_empty() {
            // 높은 빈도 우선, 동률 시 낮은 ID 우선(결정론적).
            // 층당 1개만 비동기 발행해 copy_st H2D(0.4ms)를 다음 층 연산과 100% 오버랩(0-blocking).
            promote_cands.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            let (id, ex, _) = promote_cands[0];
            self.admit_inner(b.layer, id, ex, false)?;
        }
        Ok(())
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

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 모델 파일 + GPU0 필요"]
    fn real_model_gpu_cpu_parity() {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = std::path::Path::new(&root);
        let shards: Vec<usize> = (0..23).collect();
        let pack = ds_core::fitq2_pack::Fitq2Pack::open_selected(dir, &shards).unwrap();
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
