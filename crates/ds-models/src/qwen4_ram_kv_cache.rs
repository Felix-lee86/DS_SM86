//! Qwen4 Host RAM 멀티-세션 LRU Prefix/KV 캐시.
//!
//! Qwen4는 GDN(30층 재귀 상태) + Full-Attn(10층 KV) + QSA(블록 키) 하이브리드이므로
//! GPU에는 직전 1개 세션의 4-정렬 체크포인트(`PrefixStateBuf`, ~116 MiB)만 상주한다.
//! 세션이 전환될 때 퇴거되는 체크포인트를 Host RAM에 보관해 두면, 이전 세션으로
//! 돌아왔을 때 전체 프리필을 다시 계산하지 않고 PCIe H2D(~10~20 ms)로 복원해
//! O(1)에 가까운 TTFT를 유지할 수 있다.
//!
//! - **엄격 접두(strict prefix) 전용**: GDN 재귀 상태는 역산(rewind)이 불가하므로
//!   `prompt.len() > slot.tokens.len() && prompt[..slot.tokens.len()] == slot.tokens[..]`
//!   조건을 만족하는 슬롯 중 가장 긴 체크포인트만 매칭한다.
//! - **4 GiB 여유 RAM 보호**: `warm_host_tables`의 `warm_fits` 규칙과 동일하게
//!   Linux `MemAvailable` 기준 최소 4 GiB를 남길 수 있을 때만 아카이브한다.

use ds_cuda::qwen4_gpu_exec::Qwen4PrefixHostDump;

/// 기본 Host RAM 캐시 상한(4 GiB). `DS_RAM_KV_CACHE_MIB=0`으로 비활성화 가능.
pub const DEFAULT_QWEN4_RAM_KV_MIB: usize = 4096;
/// 기본 최소 아카이브 토큰 수(Qwen4 GPU Prefix 캐시 임계와 동일).
pub const DEFAULT_QWEN4_RAM_KV_MIN_TOKENS: usize = 256;
/// 호스트 시스템 안전 여유(4 GiB, `warm_fits`와 동일).
pub const DEFAULT_MIN_FREE_RESERVE_BYTES: u64 = 4 << 30;

/// Host RAM 캐시에 저장되는 페이로드 계약(CUDA 없이 단위 테스트 가능하도록 추상화).
pub trait RamKvPayload {
    fn approx_bytes(&self) -> usize;
    fn checkpoint_len(&self) -> usize;
    fn kv_fp16(&self) -> bool;
    fn has_drafter(&self) -> bool;
}

impl RamKvPayload for Qwen4PrefixHostDump {
    fn approx_bytes(&self) -> usize {
        self.approx_bytes()
    }
    fn checkpoint_len(&self) -> usize {
        self.checkpoint_len
    }
    fn kv_fp16(&self) -> bool {
        self.kv_fp16
    }
    fn has_drafter(&self) -> bool {
        self.has_drafter()
    }
}

/// Qwen4 Host RAM Prefix/KV 캐시 설정.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4RamKvConfig {
    pub max_bytes: usize,
    pub min_tokens: usize,
    pub min_free_reserve_bytes: u64,
}

impl Default for Qwen4RamKvConfig {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_QWEN4_RAM_KV_MIB << 20,
            min_tokens: DEFAULT_QWEN4_RAM_KV_MIN_TOKENS,
            min_free_reserve_bytes: DEFAULT_MIN_FREE_RESERVE_BYTES,
        }
    }
}

impl Qwen4RamKvConfig {
    /// 환경변수(`DS_RAM_KV_CACHE_MIB`, `DS_RAM_KV_MIN_TOKENS`)에서 설정을 읽는다.
    pub fn from_env() -> Self {
        Self::from_env_with(|k| std::env::var(k).ok())
    }

    pub fn from_env_with(get: impl Fn(&str) -> Option<String>) -> Self {
        let mut cfg = Self::default();
        if let Some(raw) = get("DS_RAM_KV_CACHE_MIB") {
            if let Ok(mib) = raw.trim().parse::<usize>() {
                cfg.max_bytes = mib.saturating_mul(1 << 20);
            }
        }
        if let Some(raw) = get("DS_RAM_KV_MIN_TOKENS") {
            if let Ok(min_toks) = raw.trim().parse::<usize>() {
                cfg.min_tokens = min_toks.max(4);
            }
        }
        cfg
    }

    pub fn enabled(&self) -> bool {
        self.max_bytes > 0
    }
}

/// 캐시에서 꺼낸 매칭 엔트리.
#[derive(Clone, Debug)]
pub struct Qwen4RamKvEntry<P> {
    pub tokens: Vec<u32>,
    pub payload: P,
}

/// 캐시 누적 통계.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4RamKvStats {
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub skipped_low_ram: u64,
}

struct Slot<P> {
    tokens: Vec<u32>,
    payload: P,
    bytes: usize,
    last_used_seq: u64,
}

/// Qwen4 멀티-세션 Host RAM LRU Prefix/KV 캐시.
pub struct Qwen4RamKvCache<P = Qwen4PrefixHostDump> {
    cfg: Qwen4RamKvConfig,
    slots: Vec<Slot<P>>,
    used_bytes: usize,
    seq: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    skipped_low_ram: u64,
}

impl<P: RamKvPayload> Qwen4RamKvCache<P> {
    pub fn new(cfg: Qwen4RamKvConfig) -> Self {
        Self {
            cfg,
            slots: Vec::new(),
            used_bytes: 0,
            seq: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            skipped_low_ram: 0,
        }
    }

    pub fn from_env() -> Self {
        Self::new(Qwen4RamKvConfig::from_env())
    }

    pub fn config(&self) -> Qwen4RamKvConfig {
        self.cfg
    }

    pub fn stats(&self) -> Qwen4RamKvStats {
        Qwen4RamKvStats {
            entries: self.slots.len(),
            used_bytes: self.used_bytes,
            max_bytes: self.cfg.max_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            skipped_low_ram: self.skipped_low_ram,
        }
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.used_bytes = 0;
    }

    /// D2H 다운로드 전에 캐시 상한·정렬·호스트 여유 RAM 조건을 사전 점검한다.
    pub fn can_accept_estimate(
        &self,
        token_len: usize,
        estimated_bytes: usize,
        mem_available: Option<u64>,
    ) -> bool {
        if !self.cfg.enabled()
            || token_len < self.cfg.min_tokens
            || token_len % 4 != 0
            || estimated_bytes == 0
            || estimated_bytes > self.cfg.max_bytes
        {
            return false;
        }
        if let Some(avail) = mem_available {
            if avail.saturating_sub(estimated_bytes as u64) < self.cfg.min_free_reserve_bytes {
                return false;
            }
        }
        true
    }

    /// `prompt`의 엄격 접두(strict prefix) 중 가장 긴 일치 체크포인트를 꺼낸다.
    ///
    /// 일치 항목이 여러 개면 토큰 길이가 가장 긴 슬롯을 선택하고,
    /// 동률이면 가장 최근에 사용된 슬롯을 선택한다.
    pub fn take_best_match(
        &mut self,
        prompt: &[u32],
        kv_fp16: bool,
        has_drafter: bool,
    ) -> Option<Qwen4RamKvEntry<P>> {
        if !self.cfg.enabled() {
            return None;
        }
        if prompt.len() <= 4 {
            self.misses += 1;
            return None;
        }
        let best_idx = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                let len = s.tokens.len();
                len > 0
                    && prompt.len() > len
                    && s.payload.kv_fp16() == kv_fp16
                    && s.payload.has_drafter() == has_drafter
                    && prompt[..len] == s.tokens[..]
            })
            .max_by_key(|(_, s)| (s.tokens.len(), s.last_used_seq))
            .map(|(i, _)| i);

        match best_idx {
            Some(idx) => {
                let slot = self.slots.swap_remove(idx);
                self.used_bytes = self.used_bytes.saturating_sub(slot.bytes);
                self.hits += 1;
                Some(Qwen4RamKvEntry {
                    tokens: slot.tokens,
                    payload: slot.payload,
                })
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    /// 체크포인트 스냅샷을 Host RAM LRU 캐시에 삽입한다.
    ///
    /// 조건(비활성·최소 토큰 미달·4-정렬 위반·단일 엔트리 상한 초과·여유 RAM 부족)에
    /// 걸리면 기존 엔트리를 퇴거하지 않고 `false`를 반환한다.
    pub fn insert(
        &mut self,
        tokens: Vec<u32>,
        payload: P,
        mem_available: Option<u64>,
    ) -> bool {
        let bytes = payload.approx_bytes();
        if !self.cfg.enabled()
            || tokens.len() < self.cfg.min_tokens
            || tokens.len() % 4 != 0
            || tokens.len() != payload.checkpoint_len()
            || bytes == 0
            || bytes > self.cfg.max_bytes
        {
            return false;
        }
        if let Some(avail) = mem_available {
            if avail.saturating_sub(bytes as u64) < self.cfg.min_free_reserve_bytes {
                self.skipped_low_ram += 1;
                return false;
            }
        }
        // 동일 토큰열·동일 구성의 기존 슬롯은 교체한다.
        if let Some(dup) = self.slots.iter().position(|s| {
            s.tokens == tokens
                && s.payload.kv_fp16() == payload.kv_fp16()
                && s.payload.has_drafter() == payload.has_drafter()
        }) {
            let old = self.slots.swap_remove(dup);
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        }
        // 예산 초과 시 가장 오래된(LRU) 슬롯부터 퇴거한다.
        while self.used_bytes.saturating_add(bytes) > self.cfg.max_bytes {
            let Some((lru_idx, _)) = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used_seq)
            else {
                break;
            };
            let evicted = self.slots.swap_remove(lru_idx);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.bytes);
            self.evictions += 1;
        }
        self.seq = self.seq.saturating_add(1);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.slots.push(Slot {
            tokens,
            payload,
            bytes,
            last_used_seq: self.seq,
        });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MockPayload {
        bytes: usize,
        checkpoint_len: usize,
        kv_fp16: bool,
        has_drafter: bool,
        tag: u32,
    }

    impl RamKvPayload for MockPayload {
        fn approx_bytes(&self) -> usize {
            self.bytes
        }
        fn checkpoint_len(&self) -> usize {
            self.checkpoint_len
        }
        fn kv_fp16(&self) -> bool {
            self.kv_fp16
        }
        fn has_drafter(&self) -> bool {
            self.has_drafter
        }
    }

    fn toks(len: usize, seed: u32) -> Vec<u32> {
        (0..len as u32).map(|i| seed * 10_000 + i).collect()
    }

    fn cfg(max_bytes: usize, min_tokens: usize) -> Qwen4RamKvConfig {
        Qwen4RamKvConfig {
            max_bytes,
            min_tokens,
            min_free_reserve_bytes: 4 << 30,
        }
    }

    #[test]
    fn config_parses_env_overrides_and_zero_disable() {
        let disabled = Qwen4RamKvConfig::from_env_with(|k| match k {
            "DS_RAM_KV_CACHE_MIB" => Some("0".into()),
            _ => None,
        });
        assert!(!disabled.enabled());
        assert_eq!(disabled.max_bytes, 0);

        let custom = Qwen4RamKvConfig::from_env_with(|k| match k {
            "DS_RAM_KV_CACHE_MIB" => Some("2048".into()),
            "DS_RAM_KV_MIN_TOKENS" => Some("512".into()),
            _ => None,
        });
        assert!(custom.enabled());
        assert_eq!(custom.max_bytes, 2048 << 20);
        assert_eq!(custom.min_tokens, 512);
    }

    #[test]
    fn strict_prefix_only_rejects_equal_shorter_and_diverged() {
        let mut cache = Qwen4RamKvCache::new(cfg(1024, 8));
        let base = toks(8, 1);
        assert!(cache.insert(
            base.clone(),
            MockPayload { bytes: 100, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 1 },
            None,
        ));
        // 동일 길이는 GDN이 마지막 토큰 로짓을 얻으려면 ≥1토큰이 필요하므로 MISS여야 한다.
        assert!(cache.take_best_match(&base, true, true).is_none());
        // 더 짧은 프롬프트도 MISS.
        assert!(cache.take_best_match(&base[..4], true, true).is_none());
        // 분기된 프롬프트도 MISS.
        let mut diverged = base.clone();
        diverged[7] = 999_999;
        diverged.push(1);
        assert!(cache.take_best_match(&diverged, true, true).is_none());
        // 엄격 접두(+1 토큰)는 HIT!
        let mut extended = base.clone();
        extended.push(42);
        let hit = cache.take_best_match(&extended, true, true).expect("엄격 접두 HIT");
        assert_eq!(hit.payload.tag, 1);
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 3);
        assert_eq!(cache.stats().used_bytes, 0);
    }

    #[test]
    fn selects_longest_matching_checkpoint() {
        let mut cache = Qwen4RamKvCache::new(cfg(1024, 8));
        let full = toks(20, 1);
        assert!(cache.insert(
            full[..8].to_vec(),
            MockPayload { bytes: 100, checkpoint_len: 8, kv_fp16: true, has_drafter: false, tag: 8 },
            None,
        ));
        assert!(cache.insert(
            full[..16].to_vec(),
            MockPayload { bytes: 200, checkpoint_len: 16, kv_fp16: true, has_drafter: false, tag: 16 },
            None,
        ));
        let hit = cache.take_best_match(&full, true, false).expect("최장 접두 HIT");
        assert_eq!(hit.payload.tag, 16);
        assert_eq!(hit.tokens.len(), 16);
        // 남은 8토큰 슬롯은 그대로 유지
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().used_bytes, 100);
    }

    #[test]
    fn rejects_non_4_aligned_and_below_min_tokens() {
        let mut cache = Qwen4RamKvCache::new(cfg(1024, 16));
        assert!(!cache.insert(
            toks(12, 1),
            MockPayload { bytes: 100, checkpoint_len: 12, kv_fp16: true, has_drafter: true, tag: 1 },
            None,
        ));
        assert!(!cache.insert(
            toks(18, 1),
            MockPayload { bytes: 100, checkpoint_len: 18, kv_fp16: true, has_drafter: true, tag: 2 },
            None,
        ));
        assert!(!cache.insert(
            toks(16, 1),
            MockPayload { bytes: 100, checkpoint_len: 12, kv_fp16: true, has_drafter: true, tag: 3 },
            None,
        ));
        assert_eq!(cache.stats().entries, 0);
    }

    #[test]
    fn lru_evicts_oldest_entries_to_stay_within_budget() {
        let mut cache = Qwen4RamKvCache::new(cfg(250, 8));
        assert!(cache.insert(
            toks(8, 1),
            MockPayload { bytes: 100, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 1 },
            None,
        ));
        assert!(cache.insert(
            toks(8, 2),
            MockPayload { bytes: 100, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 2 },
            None,
        ));
        // 세 번째(100B) 삽입 → 합계 300B > 250B → 가장 오래된 tag=1 퇴거
        assert!(cache.insert(
            toks(8, 3),
            MockPayload { bytes: 100, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 3 },
            None,
        ));
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().used_bytes, 200);
        let mut p1 = toks(8, 1);
        p1.push(0);
        let mut p2 = toks(8, 2);
        p2.push(0);
        let mut p3 = toks(8, 3);
        p3.push(0);
        assert!(cache.take_best_match(&p1, true, true).is_none());
        assert_eq!(cache.take_best_match(&p2, true, true).unwrap().payload.tag, 2);
        assert_eq!(cache.take_best_match(&p3, true, true).unwrap().payload.tag, 3);
    }

    #[test]
    fn duplicate_tokens_replace_without_leaking_bytes() {
        let mut cache = Qwen4RamKvCache::new(cfg(500, 8));
        let base = toks(8, 1);
        assert!(cache.insert(
            base.clone(),
            MockPayload { bytes: 150, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 1 },
            None,
        ));
        assert!(cache.insert(
            base.clone(),
            MockPayload { bytes: 180, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 2 },
            None,
        ));
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().used_bytes, 180);
        let mut ext = base;
        ext.push(7);
        assert_eq!(cache.take_best_match(&ext, true, true).unwrap().payload.tag, 2);
    }

    #[test]
    fn isolates_kv_fp16_and_drafter_configurations() {
        let mut cache = Qwen4RamKvCache::new(cfg(1024, 8));
        let base = toks(8, 1);
        assert!(cache.insert(
            base.clone(),
            MockPayload { bytes: 100, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 1 },
            None,
        ));
        let mut ext = base;
        ext.push(1);
        // kv_fp16 불일치 -> MISS
        assert!(cache.take_best_match(&ext, false, true).is_none());
        // has_drafter 불일치 -> MISS
        assert!(cache.take_best_match(&ext, true, false).is_none());
        // 정확히 일치할 때만 HIT
        assert_eq!(cache.take_best_match(&ext, true, true).unwrap().payload.tag, 1);
    }

    #[test]
    fn mem_available_reserve_guard_skips_insert_without_evicting() {
        let mut cache = Qwen4RamKvCache::new(cfg(1024 << 20, 8));
        // 10 GiB 가용 → 4 GiB 여유 확보 가능 → 삽입 성공
        assert!(cache.insert(
            toks(8, 1),
            MockPayload { bytes: 200 << 20, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 1 },
            Some(10 << 30),
        ));
        // 4.1 GiB 가용에서 200 MiB 삽입 → 남는 RAM 3.9 GiB < 4 GiB → 스킵(기존 슬롯 보존)
        assert!(!cache.insert(
            toks(8, 2),
            MockPayload { bytes: 200 << 20, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 2 },
            Some((4 << 30) + (100 << 20)),
        ));
        assert_eq!(cache.stats().skipped_low_ram, 1);
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().evictions, 0);
    }

    #[test]
    fn oversized_entry_is_rejected_safely() {
        let mut cache = Qwen4RamKvCache::new(cfg(100, 8));
        assert!(!cache.insert(
            toks(8, 1),
            MockPayload { bytes: 101, checkpoint_len: 8, kv_fp16: true, has_drafter: true, tag: 1 },
            None,
        ));
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.stats().used_bytes, 0);
    }

    #[test]
    fn can_accept_estimate_matches_insert_guards() {
        let cache = Qwen4RamKvCache::<MockPayload>::new(cfg(500 << 20, 256));
        assert!(!cache.can_accept_estimate(128, 100 << 20, Some(16 << 30)));
        assert!(!cache.can_accept_estimate(258, 100 << 20, Some(16 << 30)));
        assert!(!cache.can_accept_estimate(256, 600 << 20, Some(16 << 30)));
        assert!(!cache.can_accept_estimate(256, 200 << 20, Some((4 << 30) + (50 << 20))));
        assert!(cache.can_accept_estimate(256, 200 << 20, Some(8 << 30)));
    }
}
