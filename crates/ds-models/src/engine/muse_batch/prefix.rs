//! 같은 스트림에서만 접근하는 두 개의 불변 프리필 경계. 링을 과거로 되감지 않는다.
use super::*;
use ds_cuda::muse_gpu_exec::{MUSE_KV_CELL_BYTES, MUSE_NUM_GLOBAL_LAYERS};
use ds_cuda::muse_slots::{MUSE_BOUND_BLOCK_TOKENS, MUSE_SWA_RING_SLOT_BYTES};
use std::hash::{DefaultHasher, Hash, Hasher};

fn key(tokens: &[u32]) -> u64 {
    let mut h = DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

struct Snapshot<B> {
    hash: u64,
    tokens: Vec<u32>,
    bytes: u64,
    data: B,
    ring: Option<(i64, i64)>,
    argmax: Option<u32>,
}

pub(super) struct PrefixCache<B = DeviceBuf<'static>> {
    entries: Vec<Snapshot<B>>,
    limit: u64,
    vram: u64,
}

impl<B> PrefixCache<B> {
    pub(super) fn new(raw: Option<&str>, vram: u64) -> Self {
        let mib = raw.map_or(512, |v| v.trim().parse::<u64>().unwrap_or(0));
        Self {
            entries: vec![],
            limit: mib.saturating_mul(1 << 20).min(vram),
            vram,
        }
    }

    fn lookup(&mut self, prompt: &[u32], greedy: bool) -> Option<&Snapshot<B>> {
        let (i, _) = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let n = e.tokens.len();
                (n < prompt.len() || (n == prompt.len() && greedy && e.argmax.is_some()))
                    && key(&prompt[..n]) == e.hash
                    && prompt[..n] == e.tokens
            })
            .max_by_key(|(_, e)| e.tokens.len())?;
        let hit = self.entries.remove(i);
        self.entries.push(hit);
        self.entries.last()
    }

    fn reserve(&mut self, bytes: u64, tokens: &[u32], available: u64) -> bool {
        let limit = self.limit.min(available);
        if bytes > limit || self.entries.iter().any(|e| e.tokens == tokens) {
            return false;
        }
        while self.entries.len() >= 2 || self.used() > limit - bytes {
            self.entries.remove(0);
        }
        true
    }

    fn used(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }
}

fn segments(g: &MuseGpuState, len: usize) -> Vec<(u64, u64)> {
    let b = g.batch.as_ref().unwrap();
    let l = b.layout;
    let base = g.kv_pool.as_ref().unwrap().as_raw() + b.active as u64 * l.stride();
    let mut parts = Vec::with_capacity(30);
    for i in 0..u64::from(MUSE_NUM_GLOBAL_LAYERS) {
        parts.push((
            base + i * l.near_layer_bytes(),
            len as u64 * u64::from(MUSE_KV_CELL_BYTES),
        ));
        let blocks = len.div_ceil(MUSE_BOUND_BLOCK_TOKENS) as u64;
        parts.push((
            base + l.bounds_off() + i * l.bounds_layer_bytes(),
            blocks * l.bounds_layer_bytes() / (l.slot_ctx / MUSE_BOUND_BLOCK_TOKENS) as u64,
        ));
    }
    parts.push((base + l.ring_off(), MUSE_SWA_RING_SLOT_BYTES));
    if let Some(df) = &g.dflash {
        parts.extend(df.slot_ring_planes());
    }
    parts
}

fn transfer(
    session: &ds_cuda::muse_gpu_exec::MuseGpuSession<'_>,
    data: &DeviceBuf<'_>,
    parts: &[(u64, u64)],
    restore: bool,
) -> Result<()> {
    if parts.iter().map(|p| p.1).sum::<u64>() != data.len() as u64 {
        return Err(gpu_error("Muse 공유 프리픽스 크기 불일치"));
    }
    let mut buf = data.as_raw();
    for &(ptr, bytes) in parts {
        let (dst, src) = if restore { (ptr, buf) } else { (buf, ptr) };
        session
            .driver()
            .memcpy_dtod_async_at(dst, src, bytes as usize, session.stream())
            .map_err(gpu_error)?;
        buf += bytes;
    }
    Ok(())
}

impl InferenceEngine {
    pub fn shared_prefix_enabled(&self) -> bool {
        self.muse_gpu
            .as_ref()
            .and_then(|g| g.batch.as_ref())
            .is_some_and(|b| b.prefix.limit > 0)
    }

    pub fn save_slot_prefix(
        &mut self,
        slot: usize,
        tokens: &[u32],
        final_chunk: bool,
    ) -> Result<()> {
        self.select_slot(slot)?;
        if tokens.len() != self.committed_kv_len() as usize {
            return Err(gpu_error("공유 프리픽스 확정 길이 불일치"));
        }
        let greedy = gpu_sample_mode(&self.sampler.config) == GpuSampleMode::Argmax;
        let g = self.muse_gpu.as_deref_mut().unwrap();
        let Some(b) = &g.batch else { return Ok(()) };
        if b.prefix.limit == 0
            || tokens.is_empty()
            || tokens.len() > b.layout.near_cap
            || !g.image_spans.is_empty()
        {
            return Ok(());
        }
        let parts = segments(g, tokens.len());
        let bytes = parts.iter().map(|p| p.1).sum();
        let cache = &mut g.batch.as_mut().unwrap().prefix;
        let driver = g.session.driver();
        driver
            .ctx_set_current(g.executor.context())
            .map_err(gpu_error)?;
        let (free, total) = driver.mem_get_info().map_err(gpu_error)?;
        let fixed = total.saturating_sub(free).saturating_sub(cache.used());
        if !cache.reserve(bytes, tokens, cache.vram.saturating_sub(fixed)) {
            return Ok(());
        }
        let Ok(data) = driver.mem_alloc(bytes as usize) else {
            return Ok(());
        };
        transfer(&g.session, &data, &parts, false)?;
        cache.entries.push(Snapshot {
            hash: key(tokens),
            tokens: tokens.to_vec(),
            bytes,
            data,
            ring: g.dflash.as_ref().map(|d| d.ring_range()),
            argmax: if final_chunk && greedy {
                g.precomputed_token
            } else {
                None
            },
        });
        Ok(())
    }

    pub fn restore_slot_prefix(&mut self, slot: usize, prompt: &[u32]) -> Result<usize> {
        self.select_slot(slot)?;
        let greedy = gpu_sample_mode(&self.sampler.config) == GpuSampleMode::Argmax;
        let g = self.muse_gpu.as_deref_mut().unwrap();
        let Some(b) = &mut g.batch else { return Ok(0) };
        if !g.image_spans.is_empty() {
            return Ok(0);
        }
        let Some(hit) = b.prefix.lookup(prompt, greedy) else {
            return Ok(0);
        };
        let len = hit.tokens.len();
        let parts = segments(g, len);
        let hit = g.batch.as_ref().unwrap().prefix.entries.last().unwrap();
        g.session
            .driver()
            .ctx_set_current(g.executor.context())
            .map_err(gpu_error)?;
        transfer(&g.session, &hit.data, &parts, true)?;
        if let (Some(df), Some(range)) = (&mut g.dflash, hit.ring) {
            df.restore_slot_range(range);
        }
        g.drafter.reset();
        g.drafter.record_committed(&prompt[..len]);
        g.precomputed_token = if len == prompt.len() {
            hit.argmax
        } else {
            None
        };
        self.runtime.set_committed_kv_len(len as u32);
        Ok(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn add(c: &mut PrefixCache<()>, t: &[u32], bytes: u64) {
        assert!(c.reserve(bytes, t, u64::MAX));
        c.entries.push(Snapshot {
            hash: key(t),
            tokens: t.to_vec(),
            bytes,
            data: (),
            ring: None,
            argmax: Some(7),
        });
    }

    #[test]
    fn longest_safe_prefix_and_lru() {
        let mut c = PrefixCache::new(None, u64::MAX);
        assert_eq!(c.limit, 512 << 20);
        add(&mut c, &[1], 10);
        add(&mut c, &[1, 2], 10);
        assert_eq!(c.lookup(&[1, 2, 3], false).unwrap().tokens, [1, 2]);
        assert_eq!(c.lookup(&[1, 2], false).unwrap().tokens, [1]);
        add(&mut c, &[3], 10);
        assert_eq!(c.lookup(&[1, 2], true).unwrap().tokens, [1]);
        assert!(c.lookup(&[9], true).is_none());
        c.entries[0].hash = key(&[9]);
        assert!(c.lookup(&[9], true).is_none());
    }

    #[test]
    fn budget_disable_and_eviction() {
        let mut c = PrefixCache::<()>::new(Some("0"), u64::MAX);
        assert!(!c.reserve(1, &[1], 100));
        let mut c = PrefixCache::new(Some("1"), 100);
        add(&mut c, &[1], 60);
        assert!(!c.reserve(101, &[2], 200));
        assert!(!c.reserve(80, &[2], 79));
        assert_eq!(c.used(), 60);
        add(&mut c, &[2], 90);
        assert_eq!(c.used(), 90);
        assert!(c.lookup(&[1], true).is_none());
    }
}
