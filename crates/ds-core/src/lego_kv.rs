//! 레고 KV 청크 캐시 매니저.
//!
//! `docs/DESIGN_SPEC.md` ADR-09 및 §2.2 ③에 따라 20,480토큰 단위의 KV 청크를
//! 메타데이터와 함께 보관하고, 요청 프롬프트에 대한 복원 계획(`LegoPlan`)을 만든다.
//!
//! 핵심 불변식:
//! - **Exact 풀**은 동일 프리픽스·동일 절대 위치(`orig_start_pos`, `prev_prefix_hash`)만
//!   매칭하며 0% 재계산으로 복원한다.
//! - **Approx 풀**은 명시적 옵트인(`allow_approx`)일 때만 사용하고, 순서가 바뀐 청크의
//!   앞 10% 경계 구간을 재계산 대상으로 분리한다.
//! - Approx 세션에서 저장한 청크는 Approx 풀에만 기록되며 Exact 풀을 오염시키지 않는다.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;

use crate::types::CacheRestoreMode;

/// 기본 레고 KV 청크 크기(토큰 수).
pub const DEFAULT_CHUNK_TOKENS: usize = 20_480;
/// 각 풀의 기본 LRU 슬롯 수.
pub const DEFAULT_LRU_SLOTS: usize = 8;
/// SWA 꼬리 Pre-RoPE 보존 행 수.
pub const SWA_TAIL_ROWS: usize = 2_048;
/// Approx 모드에서 청크 앞쪽에 재계산할 비율(10%).
pub const APPROX_RECOMPUTE_DIVISOR: usize = 10;
/// Phase 0 메타데이터 기본값(토큰당 1바이트). 실제 모델의 바이트 오프셋은
/// 모델 플레이너가 메타데이터를 채워 넣는다.
pub const DEFAULT_GLOBAL_NOPE_BYTES_PER_TOKEN: u64 = 4;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const PREFIX_MIX: u64 = 0x9e37_79b9_7f4a_7c15;

/// 청크 하나의 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkMeta {
    /// 청크 토큰 시퀀스의 FNV-1a 해시.
    pub token_hash: u64,
    /// 청크에 포함된 토큰 수.
    pub token_count: usize,
    /// Global NoPE KV가 차지하는 바이트 범위.
    pub global_nope_bytes: Range<u64>,
    /// SWA 꼬리 Pre-RoPE 2,048행의 절대 위치 범위.
    pub swa_tail_pre_rope_rows: Range<u32>,
    /// 드래프터 링 꼬리 상태가 이 청크와 함께 저장되었는지 여부.
    pub drafter_ring_tail: bool,
}

/// 캐시 풀에 저장된 청크 항목.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegoChunk {
    /// 청크 메타데이터.
    pub meta: ChunkMeta,
    /// 저장 당시 프롬프트 내 절대 시작 위치.
    pub orig_start_pos: u32,
    /// 저장 당시 직전 청크까지의 프리픽스 해시(첫 청크는 0).
    pub prev_prefix_hash: u64,
}

/// 매칭 결과에서 복원할 청크 하나.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredChunk {
    /// 복원할 청크의 메타데이터.
    pub meta: ChunkMeta,
    /// 캐시에 저장될 때의 절대 시작 위치.
    pub orig_start_pos: u32,
    /// 현재 프롬프트에서 이 청크가 차지하는 전체 토큰 범위.
    pub prompt_range: Range<usize>,
    /// 실제로 캐시에서 복원할 토큰 범위(Approx에서는 앞 10%를 제외).
    pub restore_range: Range<usize>,
}

/// `match_prompt`가 산출하는 실행 계획.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegoPlan {
    /// 계획 모드. Approx 복원이 하나도 없으면 Exact(전체 프리필 폴백 포함).
    pub mode: CacheRestoreMode,
    /// 복원할 청크 목록.
    pub restored_chunks: Vec<RestoredChunk>,
    /// 정상 프리필로 재계산해야 하는 토큰 구간 목록(정렬·병합됨).
    pub recompute_ranges: Vec<Range<usize>>,
}

impl LegoPlan {
    /// 재계산할 토큰 총 수.
    pub fn recompute_tokens(&self) -> usize {
        self.recompute_ranges.iter().map(|r| r.end - r.start).sum()
    }

    /// 캐시에서 복원할 토큰 총 수.
    pub fn restored_tokens(&self) -> usize {
        self.restored_chunks
            .iter()
            .map(|c| c.restore_range.end - c.restore_range.start)
            .sum()
    }
}

#[derive(Debug, Clone)]
struct ChunkPool {
    entries: HashMap<u64, LegoChunk>,
    /// front = 가장 최근 사용, back = 가장 오래된 항목.
    lru: VecDeque<u64>,
    capacity: usize,
}

impl ChunkPool {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(capacity),
            lru: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn peek(&self, token_hash: u64) -> Option<&LegoChunk> {
        self.entries.get(&token_hash)
    }

    fn contains(&self, token_hash: u64, token_count: usize) -> bool {
        self.entries
            .get(&token_hash)
            .is_some_and(|entry| entry.meta.token_count == token_count)
    }

    fn touch(&mut self, token_hash: u64) {
        if let Some(pos) = self.lru.iter().position(|&key| key == token_hash) {
            self.lru.remove(pos);
        }
        self.lru.push_front(token_hash);
    }

    fn get_touch(&mut self, token_hash: u64) -> Option<LegoChunk> {
        let entry = self.entries.get(&token_hash)?.clone();
        self.touch(token_hash);
        Some(entry)
    }

    fn insert(&mut self, entry: LegoChunk) {
        let token_hash = entry.meta.token_hash;
        if self.entries.contains_key(&token_hash) {
            self.touch(token_hash);
        } else {
            if self.lru.len() >= self.capacity {
                if let Some(evicted) = self.lru.pop_back() {
                    self.entries.remove(&evicted);
                }
            }
            self.lru.push_front(token_hash);
        }
        self.entries.insert(token_hash, entry);
    }
}

/// 레고 KV 청크 캐시 매니저(Exact/Approx 풀 분리, 각 풀 LRU 8슬롯).
#[derive(Debug, Clone)]
pub struct LegoKvCache {
    chunk_tokens: usize,
    lru_capacity: usize,
    approx_recompute_tokens: usize,
    exact_pool: ChunkPool,
    approx_pool: ChunkPool,
}

impl Default for LegoKvCache {
    fn default() -> Self {
        Self::new()
    }
}

impl LegoKvCache {
    /// 기본 설정(청크 20,480토큰, 풀별 LRU 8슬롯)으로 캐시를 만든다.
    pub fn new() -> Self {
        Self::with_config(DEFAULT_CHUNK_TOKENS, DEFAULT_LRU_SLOTS)
    }

    /// 청크 크기와 풀별 LRU 슬롯 수를 지정해 캐시를 만든다.
    pub fn with_config(chunk_tokens: usize, lru_capacity: usize) -> Self {
        assert!(chunk_tokens > 0, "chunk_tokens must be > 0");
        assert!(lru_capacity > 0, "lru_capacity must be > 0");
        let approx_recompute_tokens = (chunk_tokens / APPROX_RECOMPUTE_DIVISOR).max(1);
        Self {
            chunk_tokens,
            lru_capacity,
            approx_recompute_tokens,
            exact_pool: ChunkPool::new(lru_capacity),
            approx_pool: ChunkPool::new(lru_capacity),
        }
    }

    pub fn chunk_tokens(&self) -> usize {
        self.chunk_tokens
    }

    pub fn lru_capacity(&self) -> usize {
        self.lru_capacity
    }

    pub fn approx_recompute_tokens(&self) -> usize {
        self.approx_recompute_tokens
    }

    pub fn exact_len(&self) -> usize {
        self.exact_pool.len()
    }

    pub fn approx_len(&self) -> usize {
        self.approx_pool.len()
    }

    /// Exact 풀에 해당 토큰 청크가 저장되어 있는지 확인한다(진단·테스트용).
    pub fn exact_contains_tokens(&self, tokens: &[u32]) -> bool {
        self.exact_pool.contains(hash_tokens(tokens), tokens.len())
    }

    /// Approx 풀에 해당 토큰 청크가 저장되어 있는지 확인한다(진단·테스트용).
    pub fn approx_contains_tokens(&self, tokens: &[u32]) -> bool {
        self.approx_pool.contains(hash_tokens(tokens), tokens.len())
    }

    /// 프롬프트 전체를 청크 단위로 저장한다.
    ///
    /// `mode == Exact`면 Exact 풀에만, `Approx`면 Approx 풀에만 기록한다.
    /// 부분 꼬리 청크도 하나의 청크로 저장하며, 마지막 청크에만
    /// `drafter_ring_tail = true`를 설정한다.
    pub fn store_prompt(&mut self, tokens: &[u32], mode: CacheRestoreMode) {
        let total_chunks = tokens.chunks(self.chunk_tokens).len();
        let mut prev_prefix_hash = 0u64;

        for (index, chunk) in tokens.chunks(self.chunk_tokens).enumerate() {
            let target_start = index * self.chunk_tokens;
            let orig_start_pos = u32::try_from(target_start).unwrap_or(u32::MAX);
            let end_pos = orig_start_pos.saturating_add(chunk.len() as u32);
            let token_hash = hash_tokens(chunk);
            let tail_rows = chunk.len().min(SWA_TAIL_ROWS) as u32;
            let nope_start = u64::from(orig_start_pos) * DEFAULT_GLOBAL_NOPE_BYTES_PER_TOKEN;
            let nope_end = nope_start + chunk.len() as u64 * DEFAULT_GLOBAL_NOPE_BYTES_PER_TOKEN;

            let entry = LegoChunk {
                meta: ChunkMeta {
                    token_hash,
                    token_count: chunk.len(),
                    global_nope_bytes: nope_start..nope_end,
                    swa_tail_pre_rope_rows: end_pos.saturating_sub(tail_rows)..end_pos,
                    drafter_ring_tail: index + 1 == total_chunks,
                },
                orig_start_pos,
                prev_prefix_hash,
            };

            match mode {
                CacheRestoreMode::Exact => self.exact_pool.insert(entry),
                CacheRestoreMode::Approx => self.approx_pool.insert(entry),
            }

            prev_prefix_hash = chain_prefix_hash(prev_prefix_hash, token_hash);
        }
    }

    /// 프롬프트에 대한 복원·재계산 계획을 만든다.
    ///
    /// 1. 먼저 프롬프트 시작부터 연속된 Exact 청크를 찾는다(동일 위치·동일 프리픽스).
    /// 2. 전부 Exact 매칭되면 0% 재계산 Exact 계획을 반환한다.
    /// 3. 미매칭이 남고 `allow_approx == false`면 Exact 매칭분 뒤를 전부 재계산한다
    ///    (매칭이 없으면 전체 프리필 폴백).
    /// 4. `allow_approx == true`면 남은 청크를 토큰 해시로 Approx 풀/Exact 풀에서
    ///    찾아 앞 10% 경계를 `recompute_ranges`로 분리한다.
    pub fn match_prompt(&mut self, tokens: &[u32], allow_approx: bool) -> LegoPlan {
        if tokens.is_empty() {
            return LegoPlan {
                mode: CacheRestoreMode::Exact,
                restored_chunks: Vec::new(),
                recompute_ranges: Vec::new(),
            };
        }

        let chunk_size = self.chunk_tokens;
        let mut exact_restored = Vec::new();
        let mut matched_end = 0usize;
        let mut prev_prefix_hash = 0u64;

        // 1) 프리픽스부터 연속 Exact 매칭.
        for (index, chunk) in tokens.chunks(chunk_size).enumerate() {
            let target_start = index * chunk_size;
            let token_hash = hash_tokens(chunk);
            let is_exact_hit = self.exact_pool.peek(token_hash).is_some_and(|entry| {
                entry.meta.token_count == chunk.len()
                    && entry.orig_start_pos as usize == target_start
                    && entry.prev_prefix_hash == prev_prefix_hash
            });
            if !is_exact_hit {
                break;
            }
            let entry = self
                .exact_pool
                .get_touch(token_hash)
                .expect("exact hit entry must exist");
            let target_end = target_start + chunk.len();
            exact_restored.push(RestoredChunk {
                meta: entry.meta,
                orig_start_pos: entry.orig_start_pos,
                prompt_range: target_start..target_end,
                restore_range: target_start..target_end,
            });
            matched_end = target_end;
            prev_prefix_hash = chain_prefix_hash(prev_prefix_hash, token_hash);
        }

        if matched_end == tokens.len() {
            return LegoPlan {
                mode: CacheRestoreMode::Exact,
                restored_chunks: exact_restored,
                recompute_ranges: Vec::new(),
            };
        }

        if !allow_approx {
            let mut recompute_ranges = Vec::new();
            if matched_end < tokens.len() {
                recompute_ranges.push(matched_end..tokens.len());
            }
            return LegoPlan {
                mode: CacheRestoreMode::Exact,
                restored_chunks: exact_restored,
                recompute_ranges,
            };
        }

        // 2) Approx 옵트인: 남은 청크를 토큰 해시로 재매칭하고 앞 10%를 분리.
        let mut restored_chunks = exact_restored;
        let mut recompute_ranges = Vec::new();
        let mut used_approx = false;

        for (index, chunk) in tokens.chunks(chunk_size).enumerate() {
            let target_start = index * chunk_size;
            let target_end = target_start + chunk.len();
            if target_end <= matched_end {
                continue;
            }

            let token_hash = hash_tokens(chunk);
            let entry = self.find_approx_source(token_hash, chunk.len());
            let Some(entry) = entry else {
                push_merged(&mut recompute_ranges, target_start..target_end);
                continue;
            };

            let recompute_len = self.approx_recompute_tokens.min(chunk.len());
            if recompute_len < chunk.len() {
                let restore_start = target_start + recompute_len;
                restored_chunks.push(RestoredChunk {
                    meta: entry.meta,
                    orig_start_pos: entry.orig_start_pos,
                    prompt_range: target_start..target_end,
                    restore_range: restore_start..target_end,
                });
                push_merged(&mut recompute_ranges, target_start..restore_start);
                used_approx = true;
            } else {
                // 청크 전체가 경계 재계산 범위 이하이면 복원하지 않는다.
                push_merged(&mut recompute_ranges, target_start..target_end);
            }
        }

        LegoPlan {
            mode: if used_approx {
                CacheRestoreMode::Approx
            } else {
                CacheRestoreMode::Exact
            },
            restored_chunks,
            recompute_ranges,
        }
    }

    /// Approx 매칭용 조회: Exact 풀을 우선 읽고, 없으면 Approx 풀을 읽는다.
    /// 어느 풀에도 쓰기를 하지 않으므로 Exact 캐시를 오염시키지 않는다.
    fn find_approx_source(&mut self, token_hash: u64, token_count: usize) -> Option<LegoChunk> {
        let exact_hit = self
            .exact_pool
            .peek(token_hash)
            .is_some_and(|entry| entry.meta.token_count == token_count);
        if exact_hit {
            return self.exact_pool.get_touch(token_hash);
        }
        let approx_hit = self
            .approx_pool
            .peek(token_hash)
            .is_some_and(|entry| entry.meta.token_count == token_count);
        if approx_hit {
            return self.approx_pool.get_touch(token_hash);
        }
        None
    }
}

fn push_merged(ranges: &mut Vec<Range<usize>>, range: Range<usize>) {
    if range.start >= range.end {
        return;
    }
    if let Some(last) = ranges.last_mut() {
        if last.end >= range.start {
            last.end = last.end.max(range.end);
            return;
        }
    }
    ranges.push(range);
}

fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// 토큰 시퀀스의 안정적 해시(청크 해시 인덱스 키).
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut hash = FNV_OFFSET;
    for &token in tokens {
        hash = fnv1a64(hash, &token.to_le_bytes());
    }
    fnv1a64(hash, &(tokens.len() as u64).to_le_bytes())
}

fn chain_prefix_hash(prev: u64, chunk_hash: u64) -> u64 {
    let mixed = prev ^ PREFIX_MIX;
    let next = fnv1a64(mixed, &chunk_hash.to_le_bytes());
    fnv1a64(next, b"lego-prefix")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_chunk(seed: u32, len: usize) -> Vec<u32> {
        (0..len)
            .map(|i| seed.wrapping_mul(1_000_000).wrapping_add(i as u32))
            .collect()
    }

    fn concat(chunks: &[&[u32]]) -> Vec<u32> {
        let mut out = Vec::new();
        for chunk in chunks {
            out.extend_from_slice(chunk);
        }
        out
    }

    #[test]
    fn defaults_match_spec() {
        let cache = LegoKvCache::new();
        assert_eq!(cache.chunk_tokens(), 20_480);
        assert_eq!(cache.lru_capacity(), 8);
        assert_eq!(cache.approx_recompute_tokens(), 2_048);
        assert_eq!(cache.exact_len(), 0);
        assert_eq!(cache.approx_len(), 0);
    }

    #[test]
    fn exact_same_order_abc_restores_with_zero_recompute() {
        let a = make_chunk(1, DEFAULT_CHUNK_TOKENS);
        let b = make_chunk(2, DEFAULT_CHUNK_TOKENS);
        let c = make_chunk(3, DEFAULT_CHUNK_TOKENS);
        let prompt = concat(&[&a, &b, &c]);

        let mut cache = LegoKvCache::new();
        cache.store_prompt(&prompt, CacheRestoreMode::Exact);

        let plan = cache.match_prompt(&prompt, false);
        assert_eq!(plan.mode, CacheRestoreMode::Exact);
        assert_eq!(plan.restored_chunks.len(), 3);
        assert!(plan.recompute_ranges.is_empty());
        assert_eq!(plan.recompute_tokens(), 0);
        assert_eq!(plan.restored_tokens(), prompt.len());

        for (i, restored) in plan.restored_chunks.iter().enumerate() {
            let start = i * DEFAULT_CHUNK_TOKENS;
            let end = start + DEFAULT_CHUNK_TOKENS;
            assert_eq!(restored.prompt_range, start..end);
            assert_eq!(restored.restore_range, start..end);
            assert_eq!(restored.orig_start_pos as usize, start);
            assert_eq!(restored.meta.token_count, DEFAULT_CHUNK_TOKENS);
        }

        // 메타데이터 필수 항목 검증: 해시·Global NoPE 범위·SWA 꼬리 2,048행·드래프터 플래그.
        let first = &plan.restored_chunks[0].meta;
        assert_eq!(first.token_hash, hash_tokens(&a));
        assert_eq!(
            first.global_nope_bytes,
            0..DEFAULT_CHUNK_TOKENS as u64 * DEFAULT_GLOBAL_NOPE_BYTES_PER_TOKEN
        );
        assert_eq!(
            first.swa_tail_pre_rope_rows,
            (DEFAULT_CHUNK_TOKENS - SWA_TAIL_ROWS) as u32..DEFAULT_CHUNK_TOKENS as u32
        );
        assert!(!first.drafter_ring_tail);
        let last = &plan.restored_chunks[2].meta;
        assert_eq!(
            last.swa_tail_pre_rope_rows,
            (3 * DEFAULT_CHUNK_TOKENS - SWA_TAIL_ROWS) as u32..(3 * DEFAULT_CHUNK_TOKENS) as u32
        );
        assert!(last.drafter_ring_tail);
    }

    #[test]
    fn approx_reordered_cab_recomputes_10_percent_boundaries() {
        let a = make_chunk(1, DEFAULT_CHUNK_TOKENS);
        let b = make_chunk(2, DEFAULT_CHUNK_TOKENS);
        let c = make_chunk(3, DEFAULT_CHUNK_TOKENS);
        let original = concat(&[&a, &b, &c]);
        let reordered = concat(&[&c, &a, &b]);

        let mut cache = LegoKvCache::new();
        cache.store_prompt(&original, CacheRestoreMode::Exact);

        // 옵트인 없이는 재배열 프롬프트를 복원하지 못하고 전체 프리필로 폴백한다.
        let exact_only = cache.match_prompt(&reordered, false);
        assert_eq!(exact_only.mode, CacheRestoreMode::Exact);
        assert!(exact_only.restored_chunks.is_empty());
        assert_eq!(exact_only.recompute_ranges, vec![0..reordered.len()]);

        // 옵트인 시 C+A+B 세 청크 모두 매칭되고 각 앞 10%(2,048토큰)만 재계산한다.
        let plan = cache.match_prompt(&reordered, true);
        assert_eq!(plan.mode, CacheRestoreMode::Approx);
        assert_eq!(plan.restored_chunks.len(), 3);
        assert_eq!(plan.recompute_ranges.len(), 3);
        let mut expected_recompute = Vec::new();
        for i in 0..3 {
            let start = i * DEFAULT_CHUNK_TOKENS;
            let boundary = start + 2_048;
            let end = start + DEFAULT_CHUNK_TOKENS;
            expected_recompute.push(start..boundary);
            let restored = &plan.restored_chunks[i];
            assert_eq!(restored.prompt_range, start..end);
            assert_eq!(restored.restore_range, boundary..end);
        }
        assert_eq!(plan.recompute_ranges, expected_recompute);
        assert_eq!(plan.recompute_tokens(), 3 * 2_048);
        assert_eq!(plan.restored_tokens(), 3 * (DEFAULT_CHUNK_TOKENS - 2_048));
        assert_eq!(
            plan.recompute_tokens() * 10,
            reordered.len(),
            "재계산 비율은 정확히 10%여야 한다"
        );

        // Approx 매칭은 Exact 풀을 쓰지 않으며, Approx 저장도 Exact 풀을 오염시키지 않는다.
        assert_eq!(cache.exact_len(), 3);
        assert_eq!(cache.approx_len(), 0);
        cache.store_prompt(&reordered, CacheRestoreMode::Approx);
        assert_eq!(cache.exact_len(), 3);
        assert_eq!(cache.approx_len(), 3);

        // Approx 풀에만 있는 C+A+B는 Exact 모드로 조회되지 않는다.
        let exact_after_approx = cache.match_prompt(&reordered, false);
        assert!(exact_after_approx.restored_chunks.is_empty());
        assert_eq!(
            exact_after_approx.recompute_ranges,
            vec![0..reordered.len()]
        );

        // 원본 A+B+C Exact 매칭은 여전히 0% 재계산으로 성립한다.
        let original_plan = cache.match_prompt(&original, false);
        assert_eq!(original_plan.mode, CacheRestoreMode::Exact);
        assert_eq!(original_plan.restored_chunks.len(), 3);
        assert!(original_plan.recompute_ranges.is_empty());
    }

    #[test]
    fn lru_evicts_least_recently_used_chunk_after_eight_slots() {
        let chunks: Vec<Vec<u32>> = (0..9)
            .map(|seed| make_chunk(seed + 10, DEFAULT_CHUNK_TOKENS))
            .collect();

        // 청크 9개를 한 프롬프트로 저장하면 LRU 8슬롯을 초과해 첫 청크가 퇴출된다.
        let all: Vec<Vec<u32>> = chunks.clone();
        let refs: Vec<&[u32]> = all.iter().map(|c| c.as_slice()).collect();
        let prompt = concat(&refs);

        let mut cache = LegoKvCache::new();
        cache.store_prompt(&prompt, CacheRestoreMode::Exact);
        assert_eq!(cache.exact_len(), 8);
        assert!(!cache.exact_contains_tokens(&chunks[0]));
        for chunk in &chunks[1..=8] {
            assert!(cache.exact_contains_tokens(chunk));
        }

        // Approx 조회로 청크 1을 최근 사용으로 승격시킨 뒤 새 청크를 넣으면
        // 이전 최고령(청크 2)이 퇴출되고 청크 1은 남아야 한다.
        let touch_plan = cache.match_prompt(&chunks[1], true);
        assert_eq!(touch_plan.restored_chunks.len(), 1);

        let extra = make_chunk(99, DEFAULT_CHUNK_TOKENS);
        cache.store_prompt(&extra, CacheRestoreMode::Exact);
        assert_eq!(cache.exact_len(), 8);
        assert!(cache.exact_contains_tokens(&chunks[1]));
        assert!(!cache.exact_contains_tokens(&chunks[2]));
        assert!(cache.exact_contains_tokens(&extra));
    }

    #[test]
    fn cache_miss_falls_back_to_full_prefill() {
        let mut cache = LegoKvCache::new();
        let prompt = make_chunk(42, 123);

        let plan = cache.match_prompt(&prompt, false);
        assert_eq!(plan.mode, CacheRestoreMode::Exact);
        assert!(plan.restored_chunks.is_empty());
        assert_eq!(plan.recompute_ranges, vec![0..prompt.len()]);
        assert_eq!(plan.recompute_tokens(), prompt.len());
        assert_eq!(plan.restored_tokens(), 0);

        // Approx 옵트인이라도 캐시에 아무것도 없으면 동일하게 전체 프리필로 폴백한다.
        let approx_plan = cache.match_prompt(&prompt, true);
        assert_eq!(approx_plan.mode, CacheRestoreMode::Exact);
        assert!(approx_plan.restored_chunks.is_empty());
        assert_eq!(approx_plan.recompute_ranges, vec![0..prompt.len()]);
    }
}
