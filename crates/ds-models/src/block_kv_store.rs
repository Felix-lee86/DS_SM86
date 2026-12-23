//! 블록 단위 Global NoPE KV 캐시(`BlockKvStore`).
//!
//! 문서 순서 변경·시스템 프롬프트 수정·중간 삽입으로 Prefix Cache LCP가 0이 되는
//! 상황에서도, 이미 계산된 Global NoPE 13레이어의 INT8 KV 블록을 행렬곱 0회로
//! `memcpy` 조립하기 위한 호스트 RAM 블록 저장소다.
//!
//! - 각 블록은 토큰열 전체 해시(`token_hash`)로 식별하고 앞 `anchor_len`(64)토큰의
//!   롤링 다항식 해시(`anchor_hash`)로 `O(N)` 스캔 중 후보를 찾는다.
//! - 후보를 찾은 뒤에는 `tokens == entry.tokens` 전체 비교로 해시 충돌 오매칭을 차단한다.
//! - 예산 초과 시 LRU(`lru` front)부터 퇴출하며 `anchor_index`도 함께 정리한다.

use std::collections::{HashMap, VecDeque};

/// 기본 블록 토큰 수(64의 배수, 최소 512).
pub const DEFAULT_BLOCK_TOKENS: usize = 4096;
/// 기본 블록 KV 예산(MiB): 16 GiB. `0`이면 비활성.
pub const DEFAULT_BLOCK_KV_RAM_MIB: u64 = 16_384;
/// 앵커 매칭 길이(토큰).
pub const ANCHOR_LEN: usize = 64;

const MIB: u64 = 1024 * 1024;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
/// 롤링 다항식 해시 기저(홀수, 32비트 토큰 값보다 큼).
const ROLL_BASE: u64 = 0x9e37_79b1_85eb_ca87;

/// 블록 KV 저장소 설정.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockKvConfig {
    /// 저장/조립 활성 여부.
    pub enabled: bool,
    /// 기본 블록 토큰 수(64의 배수, 최소 512).
    pub block_tokens: usize,
    /// 호스트 RAM 예산(바이트). 0이면 비활성.
    pub budget_bytes: usize,
    /// 앞부분 앵커 매칭 길이(토큰).
    pub anchor_len: usize,
}

impl Default for BlockKvConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            block_tokens: DEFAULT_BLOCK_TOKENS,
            budget_bytes: (DEFAULT_BLOCK_KV_RAM_MIB * MIB) as usize,
            anchor_len: ANCHOR_LEN,
        }
    }
}

impl BlockKvConfig {
    /// 환경변수(`DS_BLOCK_KV`, `DS_BLOCK_KV_TOKENS`, `DS_BLOCK_KV_RAM_MIB`)에서 설정을 읽는다.
    pub fn from_env() -> Self {
        let enabled = !matches!(
            std::env::var("DS_BLOCK_KV")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0") | Some("off") | Some("false")
        );
        let raw_tokens = std::env::var("DS_BLOCK_KV_TOKENS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_BLOCK_TOKENS);
        let block_tokens = (raw_tokens / 64 * 64).max(512);
        let mib = std::env::var("DS_BLOCK_KV_RAM_MIB")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_BLOCK_KV_RAM_MIB);
        let budget_bytes = usize::try_from(mib.saturating_mul(MIB)).unwrap_or(usize::MAX);
        Self {
            enabled,
            block_tokens,
            budget_bytes,
            anchor_len: ANCHOR_LEN,
        }
    }
}

/// 저장된 단일 KV 블록.
#[derive(Debug, Clone)]
pub struct BlockKvEntry {
    /// 블록 토큰열 전체 해시(FNV-1a).
    pub token_hash: u64,
    /// 앞 64토큰의 롤링 다항식 해시.
    pub anchor_hash: u64,
    /// 블록을 구성하는 토큰열.
    pub tokens: Vec<u32>,
    /// Global NoPE 레이어별 `tokens.len() * cell_bytes` INT8 KV 바이트.
    pub global_layers: Vec<Vec<u8>>,
    /// 토큰 + KV 바이트 합계(호스트 RAM 점유).
    pub total_bytes: usize,
}

/// 조립 계획 세그먼트.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockSegment {
    /// 저장 블록을 `dst_start` 위치로 `memcpy` 복사한다(`len`토큰).
    Copy {
        dst_start: usize,
        len: usize,
        token_hash: u64,
    },
    /// `[start, end)` 구간을 실제 프리필로 계산한다.
    Compute { start: usize, end: usize },
}

/// `BlockKvStore::plan_assembly` 결과.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlockAssemblyPlan {
    /// 위치 순 세그먼트 목록.
    pub segments: Vec<BlockSegment>,
    /// `Copy`로 복사할 총 토큰 수.
    pub copy_tokens: usize,
    /// `Compute`로 계산할 총 토큰 수.
    pub compute_tokens: usize,
}

/// 토큰열 전체 FNV-1a 64비트 해시.
pub fn token_hash(tokens: &[u32]) -> u64 {
    let mut h = FNV_OFFSET;
    for &t in tokens {
        for byte in t.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

#[inline]
fn poly_token(t: u32) -> u64 {
    u64::from(t).wrapping_add(1)
}

/// 고정 길이 토큰열의 다항식 해시(롤링 해시와 동일 함수).
fn poly_hash(tokens: &[u32]) -> u64 {
    let mut h = 0u64;
    for &t in tokens {
        h = h.wrapping_mul(ROLL_BASE).wrapping_add(poly_token(t));
    }
    h
}

/// `anchor_len` 토큰의 `ROLL_BASE^anchor_len`.
fn roll_pow(anchor_len: usize) -> u64 {
    let mut p = 1u64;
    for _ in 0..anchor_len {
        p = p.wrapping_mul(ROLL_BASE);
    }
    p
}

/// 블록 KV LRU 저장소.
#[derive(Debug)]
pub struct BlockKvStore {
    cfg: BlockKvConfig,
    entries: HashMap<u64, BlockKvEntry>,
    anchor_index: HashMap<u64, Vec<u64>>,
    lru: VecDeque<u64>,
    used_bytes: usize,
}

impl BlockKvStore {
    /// 설정으로 빈 저장소를 만든다.
    pub fn new(cfg: BlockKvConfig) -> Self {
        Self {
            cfg,
            entries: HashMap::new(),
            anchor_index: HashMap::new(),
            lru: VecDeque::new(),
            used_bytes: 0,
        }
    }

    /// 환경변수 기반 저장소를 만든다.
    pub fn from_env() -> Self {
        Self::new(BlockKvConfig::from_env())
    }

    /// 저장소 활성 여부(`enabled && budget_bytes > 0`).
    pub fn enabled(&self) -> bool {
        self.cfg.enabled && self.cfg.budget_bytes > 0
    }

    /// 설정 스냅샷.
    pub fn config(&self) -> BlockKvConfig {
        self.cfg
    }

    /// 블록 토큰 수 설정.
    pub fn block_tokens(&self) -> usize {
        self.cfg.block_tokens
    }

    /// 현재 보관 중인 블록 수.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 비어 있는지 여부.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 현재 호스트 RAM 점유 바이트.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// 해당 토큰 해시 블록이 이미 저장돼 있는지 확인한다(D2H 스킵용).
    pub fn contains_hash(&self, hash: u64) -> bool {
        self.entries.contains_key(&hash)
    }

    /// 저장된 블록을 조회한다.
    pub fn get_entry(&self, token_hash: u64) -> Option<&BlockKvEntry> {
        self.entries.get(&token_hash)
    }

    /// 모든 블록을 비운다.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.anchor_index.clear();
        self.lru.clear();
        self.used_bytes = 0;
    }

    fn touch(&mut self, hash: u64) {
        if let Some(pos) = self.lru.iter().position(|&h| h == hash) {
            self.lru.remove(pos);
        }
        self.lru.push_back(hash);
    }

    fn remove_anchor(&mut self, anchor_hash: u64, token_hash: u64) {
        let mut remove_key = false;
        if let Some(list) = self.anchor_index.get_mut(&anchor_hash) {
            if let Some(pos) = list.iter().position(|&h| h == token_hash) {
                list.swap_remove(pos);
            }
            if list.is_empty() {
                remove_key = true;
            }
        }
        if remove_key {
            self.anchor_index.remove(&anchor_hash);
        }
    }

    fn evict_one(&mut self) -> bool {
        let Some(hash) = self.lru.pop_front() else {
            return false;
        };
        if let Some(entry) = self.entries.remove(&hash) {
            self.used_bytes = self.used_bytes.saturating_sub(entry.total_bytes);
            self.remove_anchor(entry.anchor_hash, hash);
        }
        true
    }

    /// 블록을 저장한다. 이미 있으면 MRU로 touch하고 `true`.
    ///
    /// `tokens.len()`은 `block_tokens`와 같거나, 최소 `1024` 이상이고 64의 배수여야 한다.
    pub fn insert_block(&mut self, tokens: Vec<u32>, global_layers: Vec<Vec<u8>>) -> bool {
        if !self.enabled()
            || tokens.len() < self.cfg.anchor_len
            || tokens.len() % 64 != 0
            || (tokens.len() != self.cfg.block_tokens && tokens.len() < 1024)
            || global_layers.is_empty()
        {
            return false;
        }
        let first_len = global_layers[0].len();
        if first_len == 0 || global_layers.iter().any(|l| l.len() != first_len) {
            return false;
        }
        let hash = token_hash(&tokens);
        if self.entries.contains_key(&hash) {
            self.touch(hash);
            return true;
        }
        let anchor_hash = poly_hash(&tokens[..self.cfg.anchor_len]);
        let kv_bytes: usize = global_layers.iter().map(Vec::len).sum();
        let total_bytes = kv_bytes
            .saturating_add(tokens.len().saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add(std::mem::size_of::<BlockKvEntry>());
        if total_bytes == 0 || total_bytes > self.cfg.budget_bytes {
            return false;
        }
        while self.used_bytes.saturating_add(total_bytes) > self.cfg.budget_bytes {
            if !self.evict_one() {
                break;
            }
        }
        if self.used_bytes.saturating_add(total_bytes) > self.cfg.budget_bytes {
            return false;
        }
        let entry = BlockKvEntry {
            token_hash: hash,
            anchor_hash,
            tokens,
            global_layers,
            total_bytes,
        };
        self.anchor_index.entry(anchor_hash).or_default().push(hash);
        self.entries.insert(hash, entry);
        self.lru.push_back(hash);
        self.used_bytes = self.used_bytes.saturating_add(total_bytes);
        true
    }

    /// `prefix_tokens` 앞부분에서 저장 블록을 최대한 복사하는 조립 계획을 만든다.
    ///
    /// 호출자는 이미 끝 `2,048`토큰(SWA 창/DFlash2 링)을 떼어낸 슬라이스를 넘긴다.
    pub fn plan_assembly(&mut self, prefix_tokens: &[u32]) -> BlockAssemblyPlan {
        let mut plan = BlockAssemblyPlan::default();
        let len = prefix_tokens.len();
        let anchor_len = self.cfg.anchor_len;
        if !self.enabled() || len < anchor_len || self.entries.is_empty() {
            if len > 0 {
                plan.segments.push(BlockSegment::Compute {
                    start: 0,
                    end: len,
                });
                plan.compute_tokens = len;
            }
            return plan;
        }
        let pow = roll_pow(anchor_len);
        let mut h = poly_hash(&prefix_tokens[..anchor_len]);
        let mut i = 0usize;
        let mut compute_start: Option<usize> = None;
        let flush_compute = |plan: &mut BlockAssemblyPlan,
                             compute_start: &mut Option<usize>,
                             end: usize| {
            if let Some(start) = compute_start.take() {
                if end > start {
                    plan.segments.push(BlockSegment::Compute { start, end });
                    plan.compute_tokens += end - start;
                }
            }
        };
        while i < len {
            let mut matched: Option<(u64, usize)> = None;
            if i + anchor_len <= len {
                if let Some(candidates) = self.anchor_index.get(&h) {
                    let mut best_len = 0usize;
                    for &th in candidates {
                        if let Some(entry) = self.entries.get(&th) {
                            let e_len = entry.tokens.len();
                            if i + e_len <= len && e_len > best_len
                                && prefix_tokens[i..i + e_len].as_ref() == entry.tokens.as_slice()
                            {
                                best_len = e_len;
                                matched = Some((th, e_len));
                            }
                        }
                    }
                }
            }
            if let Some((th, blen)) = matched {
                flush_compute(&mut plan, &mut compute_start, i);
                plan.segments.push(BlockSegment::Copy {
                    dst_start: i,
                    len: blen,
                    token_hash: th,
                });
                plan.copy_tokens += blen;
                self.touch(th);
                i += blen;
                if i + anchor_len <= len {
                    h = poly_hash(&prefix_tokens[i..i + anchor_len]);
                }
                continue;
            }
            if compute_start.is_none() {
                compute_start = Some(i);
            }
            let old = i;
            i += 1;
            if i + anchor_len <= len && old + anchor_len < len {
                let out = poly_token(prefix_tokens[old]);
                let inc = poly_token(prefix_tokens[old + anchor_len]);
                h = h
                    .wrapping_mul(ROLL_BASE)
                    .wrapping_add(inc)
                    .wrapping_sub(out.wrapping_mul(pow));
            }
        }
        flush_compute(&mut plan, &mut compute_start, len);
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(budget: usize, block_tokens: usize) -> BlockKvConfig {
        BlockKvConfig {
            enabled: true,
            block_tokens,
            budget_bytes: budget,
            anchor_len: ANCHOR_LEN,
        }
    }

    fn tokens(seed: u32, n: usize) -> Vec<u32> {
        (0..n).map(|i| seed.wrapping_add(i as u32)).collect()
    }

    fn kv(n: usize, layers: usize) -> Vec<Vec<u8>> {
        (0..layers)
            .map(|l| vec![(l as u8).wrapping_add(1); n * 16])
            .collect()
    }

    #[test]
    fn basic_insert_and_same_order_assembly() {
        let mut store = BlockKvStore::new(cfg(64 * 1024 * 1024, 512));
        let a = tokens(1, 512);
        assert!(store.insert_block(a.clone(), kv(512, 2)));
        assert!(store.contains_hash(token_hash(&a)));
        let plan = store.plan_assembly(&a);
        assert_eq!(plan.copy_tokens, 512);
        assert_eq!(plan.compute_tokens, 0);
        assert_eq!(
            plan.segments,
            vec![BlockSegment::Copy {
                dst_start: 0,
                len: 512,
                token_hash: token_hash(&a),
            }]
        );
        // 전체 일치 실패 시 Compute로 전환된다.
        let mut other = a.clone();
        other[100] ^= 0xffff;
        let plan = store.plan_assembly(&other);
        assert_eq!(plan.copy_tokens, 0);
        assert_eq!(plan.compute_tokens, 512);
    }

    #[test]
    fn full_reorder_a_b_c_to_c_a_b_copies_all_blocks() {
        let mut store = BlockKvStore::new(cfg(64 * 1024 * 1024, 512));
        let a = tokens(10_000, 512);
        let b = tokens(20_000, 512);
        let c = tokens(30_000, 512);
        for blk in [&a, &b, &c] {
            assert!(store.insert_block(blk.clone(), kv(512, 2)));
        }
        let mut reordered = Vec::new();
        reordered.extend_from_slice(&c);
        reordered.extend_from_slice(&a);
        reordered.extend_from_slice(&b);
        let plan = store.plan_assembly(&reordered);
        assert_eq!(plan.copy_tokens, 1536);
        assert_eq!(plan.compute_tokens, 0);
        let copies: Vec<_> = plan
            .segments
            .iter()
            .filter_map(|s| match s {
                BlockSegment::Copy {
                    dst_start, len, ..
                } => Some((*dst_start, *len)),
                _ => None,
            })
            .collect();
        assert_eq!(copies, vec![(0, 512), (512, 512), (1024, 512)]);
    }

    #[test]
    fn shifted_system_prompt_still_matches_documents() {
        let mut store = BlockKvStore::new(cfg(64 * 1024 * 1024, 512));
        let sys1 = tokens(1, 37);
        let sys2 = tokens(900, 19);
        let a = tokens(50_000, 512);
        let b = tokens(60_000, 512);
        let mut old_prompt = Vec::new();
        old_prompt.extend_from_slice(&sys1);
        old_prompt.extend_from_slice(&a);
        old_prompt.extend_from_slice(&b);
        // 원본 프롬프트의 A/B 영역을 그리드 정렬로 저장했다고 가정.
        assert!(store.insert_block(
            old_prompt[sys1.len()..sys1.len() + 512].to_vec(),
            kv(512, 1)
        ));
        assert!(store.insert_block(
            old_prompt[sys1.len() + 512..sys1.len() + 1024].to_vec(),
            kv(512, 1)
        ));
        let mut new_prompt = Vec::new();
        new_prompt.extend_from_slice(&sys2);
        new_prompt.extend_from_slice(&a);
        new_prompt.extend_from_slice(&b);
        let plan = store.plan_assembly(&new_prompt);
        assert_eq!(plan.copy_tokens, 1024);
        let copies: Vec<_> = plan
            .segments
            .iter()
            .filter_map(|s| match s {
                BlockSegment::Copy {
                    dst_start, len, ..
                } => Some((*dst_start, *len)),
                _ => None,
            })
            .collect();
        assert_eq!(copies, vec![(sys2.len(), 512), (sys2.len() + 512, 512)]);
    }

    #[test]
    fn lru_eviction_cleans_anchor_index() {
        // 각 블록 크기: 512*4 + 2레이어*512*16 = 2048 + 16384 = 18432 + entry overhead.
        let entry_bytes = 512 * 4 + 2 * 512 * 16 + std::mem::size_of::<BlockKvEntry>();
        let mut store = BlockKvStore::new(cfg(entry_bytes * 2, 512));
        let a = tokens(1, 512);
        let b = tokens(2, 512);
        let c = tokens(3, 512);
        assert!(store.insert_block(a.clone(), kv(512, 2)));
        assert!(store.insert_block(b.clone(), kv(512, 2)));
        assert_eq!(store.len(), 2);
        assert!(store.insert_block(c.clone(), kv(512, 2)));
        assert_eq!(store.len(), 2);
        assert!(!store.contains_hash(token_hash(&a)));
        assert!(store.contains_hash(token_hash(&b)));
        assert!(store.contains_hash(token_hash(&c)));
        assert_eq!(store.used_bytes(), entry_bytes * 2);
        // 퇴출된 A는 조립되지 않는다.
        let plan = store.plan_assembly(&a);
        assert_eq!(plan.copy_tokens, 0);
        // anchor_index에 퇴출된 해시가 남지 않는다.
        let total_indexed: usize = store.anchor_index.values().map(Vec::len).sum();
        assert_eq!(total_indexed, 2);
    }

    #[test]
    fn hash_collision_guard_requires_full_token_equality() {
        let mut store = BlockKvStore::new(cfg(64 * 1024 * 1024, 512));
        let a = tokens(100, 512);
        assert!(store.insert_block(a.clone(), kv(512, 1)));
        let th = token_hash(&a);
        // 앵커 해시가 같은 후보가 잘못 매핑된 상황을 인위적으로 만든다.
        let fake = tokens(999_000, 512);
        let fake_anchor = poly_hash(&fake[..ANCHOR_LEN]);
        store.anchor_index.insert(fake_anchor, vec![th]);
        // 해시 충돌로 후보는 잡히지만 전체 토큰 비교에서 거절돼야 한다.
        let plan = store.plan_assembly(&fake);
        assert_eq!(plan.copy_tokens, 0);
        assert_eq!(plan.compute_tokens, 512);
        // 정상 토큰은 여전히 매칭된다.
        let plan_ok = store.plan_assembly(&a);
        assert_eq!(plan_ok.copy_tokens, 512);
    }

    #[test]
    fn rolling_hash_matches_poly_hash_on_windows() {
        let data = tokens(7, 300);
        let anchor_len = 64;
        let pow = roll_pow(anchor_len);
        let mut h = poly_hash(&data[..anchor_len]);
        for i in 0..(data.len() - anchor_len) {
            assert_eq!(h, poly_hash(&data[i..i + anchor_len]));
            let out = poly_token(data[i]);
            let inc = poly_token(data[i + anchor_len]);
            h = h
                .wrapping_mul(ROLL_BASE)
                .wrapping_add(inc)
                .wrapping_sub(out.wrapping_mul(pow));
        }
        assert_eq!(h, poly_hash(&data[data.len() - anchor_len..]));
    }

    #[test]
    fn invalid_lengths_and_disabled_store_are_rejected() {
        let mut store = BlockKvStore::new(cfg(64 * 1024 * 1024, 512));
        assert!(!store.insert_block(tokens(1, 256), kv(256, 1)));
        assert!(!store.insert_block(tokens(1, 513), kv(513, 1)));
        let mut disabled = BlockKvStore::new(BlockKvConfig {
            enabled: false,
            ..cfg(64 * 1024 * 1024, 512)
        });
        assert!(!disabled.insert_block(tokens(1, 512), kv(512, 1)));
        let plan = disabled.plan_assembly(&tokens(1, 512));
        assert_eq!(plan.copy_tokens, 0);
        assert_eq!(plan.compute_tokens, 512);
    }
}
