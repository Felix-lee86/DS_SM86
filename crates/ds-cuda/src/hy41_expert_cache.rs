//! Hy4.1의 한 모델 전용 전역 전문가 캐시. 키는 (층, 전문가)이다.
//! 라우터와 층 공용 입력 회전은 호출자가 한 번만 실행한다.
//! 실제 down 부호는 전문가마다 다르므로 두 경로 모두 역회전 후 가중합한다.

use crate::cubin_registry::{embedded_cubin, KernelId, KernelId::*};
use crate::driver::{CudaDriver, CudaModule, CudaStream, DeviceBuf, PinnedBuf};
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
type Key = (u16, u16);
type Result<T> = std::result::Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

// 아래에서 패딩 없는 정수와 FP32 슬라이스에만 사용한다.
fn bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), size_of_val(s)) }
}
fn stream_len(n: usize, code: u32) -> usize {
    n * D / 16 * (code as usize - 2)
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
        if !(6..=12).contains(&self.code)
            || !self.unit.is_finite()
            || self.streams.len() != stream_len(n, self.code)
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

/// 상한 코덱에 맞춘 고정 슬롯 크기. 더 작은 혼합 코덱은 같은 슬롯에 그대로 들어간다.
pub fn slot_bytes(max_code: u32) -> Result<usize> {
    if !(6..=12).contains(&max_code) {
        return Err("슬롯 코덱은 fq2~fq5만 지원".into());
    }
    Ok(stream_len(3 * D, max_code) + 3 * D * 4 + 5 * D / 8)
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
    fn reserve(&mut self) -> usize {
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
        if let Some(old) = self.slots[i].key.take() {
            self.index.remove(&old);
        }
        self.touch(i);
        i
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
    module: CudaModule<'d>,
    pool: Hy41CpuExpertPool<'d>,
    slots: DeviceBuf<'d>,
    slot_len: usize,
    lru: Lru,
    threshold: u32,
    counts: HashMap<Key, u32>,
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
    pub fn new(d: &'d CudaDriver, budget: usize, max_code: u32, threshold: u32) -> Result<Self> {
        let len = slot_bytes(max_code)?;
        let cap = (budget / len).min(41 * 512);
        if cap == 0 || threshold < 2 {
            return Err("슬롯 1개 이상, 승격 임계치 2 이상 필요".into());
        }
        let space = 16 + MAX * (12 * 8 + 4 * HY41_MAX_M) + HY41_MAX_M * (D + 96) + OUT;
        let mem = |n| d.mem_alloc(n).map_err(err);
        let pin = |n| d.mem_host_alloc(n).map_err(err);
        let image = embedded_cubin(Hy41MoeProject.artifact_stem()).ok_or("Hy41 MoE cubin 누락")?;
        Ok(Self {
            driver: d,
            st: d.stream_create(1).map_err(err)?,
            module: d.module_load_data(image).map_err(err)?,
            pool: Hy41CpuExpertPool::pinned(d)?,
            slots: mem(cap * len)?,
            slot_len: len,
            lru: Lru::new(cap),
            threshold,
            counts: HashMap::new(),
            stats: CacheStats::default(),
            upload: pin(len)?,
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

    /// 워밍업 또는 승격. DMA가 끝나기 전에는 같은 고정 호스트 슬롯을 덮어쓰지 않는다.
    pub fn admit(&mut self, layer: u16, id: u16, ex: Expert<'_>) -> Result<()> {
        let key = (layer, id);
        if let Some(&i) = self.lru.index.get(&key) {
            self.lru.touch(i);
            return Ok(());
        }
        ex.validate()?;
        let size = ex.gate_up.streams.len() + ex.down.streams.len() + 3 * D * 4 + 5 * D / 8;
        if size > self.slot_len {
            return Err("전문가 슬롯 크기 초과".into());
        }
        self.st.synchronize().map_err(err)?;
        let i = self.lru.reserve();
        let base = self.slots.as_raw() + (i * self.slot_len) as u64;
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
        let slot = &mut self.lru.slots[i];
        slot.gate = pack(ex.gate_up);
        slot.down = pack(ex.down);
        self.driver
            .memcpy_h2d_async_at(base, &self.upload.as_slice()[..offset], &self.st)
            .map_err(err)?;
        slot.key = Some(key);
        self.lru.index.insert(key, i);
        self.counts.remove(&key);
        self.stats.promotions += 1;
        Ok(())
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
    pub fn run_device<'a>(
        &mut self,
        b: &RoutedBatch<'_>,
        resolve: impl FnMut(usize) -> Result<Expert<'a>>,
        a8: &DeviceBuf<'_>,
        max_rows: usize,
        max_k: usize,
    ) -> Result<&DeviceBuf<'d>> {
        let (_, s, u, need) = crate::fitq2_exec::fitq2_a8_scratch_layout(max_rows, max_k)?;
        if max_rows < b.rows()? || max_k < D || a8.len() < need {
            return Err("A8 장치 버퍼 크기 오류".into());
        }
        let x = a8.as_raw();
        self.execute(b, resolve, None, Some([x, x + s, x + u]), false)?;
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
        let mut promote = None;
        for (id, w) in routes {
            let key = (b.layer, id);
            if let Some(&i) = self.lru.index.get(&key) {
                self.lru.touch(i);
                active.push(self.lru.slots[i], &w[..m]);
                self.stats.hits += 1;
            } else {
                let ex = resolve(id as usize)?;
                ex.validate()?;
                cold.push(
                    ColdExpertJob::new(ex.gate_up.cpu(2 * D), ex.down.cpu(D)).with_weights(&w[..m]),
                );
                self.stats.misses += 1;
                let c = self.counts.entry(key).or_default();
                *c = c.saturating_add(1);
                // 배치당 최대 한 명만 승격한다. 한 배치 안의 중복 선택은 한 표로 센다.
                if *c >= self.threshold
                    && ex.gate_up.streams.len() + ex.down.streams.len() + 3 * D * 4 + 5 * D / 8
                        <= self.slot_len
                    && promote.as_ref().is_none_or(|&(_, _, best)| *c > best)
                {
                    promote = Some((id, ex, *c));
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
        // 중간 오류 때에도 핀 버퍼를 재사용하기 전에 발행된 DMA를 마친다.
        self.st.synchronize().map_err(err)?;
        compute?;
        if let Some(y) = y {
            y.copy_from_slice(unsafe {
                std::slice::from_raw_parts(self.result.as_ptr().cast::<f32>(), m * D)
            });
        }
        if let Some((id, ex, _)) = promote {
            self.admit(b.layer, id, ex)?;
        }
        Ok(())
    }
}
impl Drop for Hy41ExpertCache<'_> {
    fn drop(&mut self) {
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
            .map(|i| Model::new(&mut seed, 6 + i % 7, 12 - i % 7))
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
        let len = slot_bytes(12).unwrap();
        for h in [16, 10, 0] {
            let mut cache = Hy41ExpertCache::new(&driver, 16 * len, 12, u32::MAX).unwrap();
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
            let mut cache = Hy41ExpertCache::new(&driver, 10 * len, 12, u32::MAX).unwrap();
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
            let ans = cache.run_device(&b, resolve, &dev, 16, D).unwrap();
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
            let mut cache = Hy41ExpertCache::new(&driver, len, 12, 2).unwrap();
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
}
