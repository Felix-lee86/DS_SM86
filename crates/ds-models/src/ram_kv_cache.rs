//! Host RAM 멀티-슬롯 KV 캐시(512K 세션 전환 TTFT 최소화).
//!
//! RTX 3090 프리필 완료 시점의 프롬프트 KV 상태
//! (13개 Global NoPE Near KV + 39개 SWA 2,048 링 + 선택 DFlash2 5층 링)를
//! 호스트 RAM에 LRU로 보관한다. 다른 세션(예: 128K)을 처리한 뒤 기존 512K 세션으로
//! 돌아와도 500초 콜드 프리필 대신 PCIe H2D(~0.25초)만으로 즉시 복원한다.

use std::collections::VecDeque;

use ds_cuda::DflashRingSnapshot;

use crate::engine::common_prefix_len;

/// 기본 호스트 RAM KV 캐시 예산(MiB): 16 GiB (512K 풀 세션 최대 4개 + VRAM 1개).
pub const DEFAULT_RAM_KV_CACHE_MIB: u64 = 16_384;

/// RAM 캐시에 아카이브할 최소 커밋 토큰 수(기본 512토큰 미만은 재프리필이 더 빠름).
pub const DEFAULT_RAM_KV_MIN_TOKENS: usize = 512;

/// RAM 캐시 히트를 허용할 최소 공통 접두사 길이.
pub const RAM_KV_MIN_LCP: usize = 16;

const MIB: u64 = 1024 * 1024;

/// Host RAM KV 캐시 설정.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamKvCacheConfig {
    /// 호스트 RAM 최대 사용량(바이트). 0이면 RAM 캐시 비활성.
    pub budget_bytes: usize,
    /// 아카이브 대상 최소 커밋 토큰 수.
    pub min_tokens: usize,
}

impl Default for RamKvCacheConfig {
    fn default() -> Self {
        Self {
            budget_bytes: (DEFAULT_RAM_KV_CACHE_MIB * MIB) as usize,
            min_tokens: DEFAULT_RAM_KV_MIN_TOKENS,
        }
    }
}

impl RamKvCacheConfig {
    /// 환경변수(`DS_RAM_KV_CACHE_MIB`, `DS_RAM_KV_MIN_TOKENS`)에서 설정을 읽는다.
    pub fn from_env() -> Self {
        let mib = std::env::var("DS_RAM_KV_CACHE_MIB")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_RAM_KV_CACHE_MIB);
        let min_tokens = std::env::var("DS_RAM_KV_MIN_TOKENS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_RAM_KV_MIN_TOKENS);
        Self {
            budget_bytes: usize::try_from(mib.saturating_mul(MIB)).unwrap_or(usize::MAX),
            min_tokens,
        }
    }
}

/// Host RAM에 보관된 단일 세션의 KV 스냅샷.
#[derive(Debug, Clone)]
pub struct RamKvSlot {
    /// 스냅샷 시점에 KV/DFlash2에 정확히 커밋된 토큰열.
    pub tokens: Vec<u32>,
    /// 스냅샷 시점의 실제 KV 커밋 길이(`<= near_cells`).
    pub committed_len: u32,
    /// Global NoPE 레이어별 `[0..committed_len * cell_bytes]` INT8 KV 바이트.
    pub global_layers: Vec<Vec<u8>>,
    /// SWA 전체 레이어 링 버퍼 연속 스냅샷(`swa_ring_bytes`).
    pub swa_ring: Vec<u8>,
    /// 투기 디코드 활성 시 DFlash2 5층 링 스냅샷.
    pub dflash_ring: Option<DflashRingSnapshot>,
    /// 프리필 직후의 확정적 argmax. 동일 프롬프트에서만 마지막 토큰 재계산을 생략한다.
    pub greedy_token: Option<u32>,
    /// 이 슬롯이 점유하는 총 호스트 RAM 바이트 수.
    pub total_bytes: usize,
}

impl RamKvSlot {
    /// 각 버퍼 크기를 합산해 슬롯을 생성한다.
    pub fn new(
        tokens: Vec<u32>,
        committed_len: u32,
        global_layers: Vec<Vec<u8>>,
        swa_ring: Vec<u8>,
        dflash_ring: Option<DflashRingSnapshot>,
    ) -> Self {
        let global_bytes: usize = global_layers.iter().map(Vec::len).sum();
        let dflash_bytes = dflash_ring.as_ref().map_or(0, DflashRingSnapshot::byte_len);
        let tok_bytes = tokens.len().saturating_mul(std::mem::size_of::<u32>());
        let total_bytes = global_bytes
            .saturating_add(swa_ring.len())
            .saturating_add(dflash_bytes)
            .saturating_add(tok_bytes);
        Self {
            tokens,
            committed_len,
            global_layers,
            swa_ring,
            dflash_ring,
            greedy_token: None,
            total_bytes,
        }
    }
}

/// LRU 기반 멀티-슬롯 Host RAM KV 캐시.
///
/// 앞쪽(`front`)이 가장 오래된(LRU) 슬롯, 뒤쪽(`back`)이 가장 최근(MRU) 슬롯이다.
#[derive(Debug)]
pub struct RamKvCache {
    cfg: RamKvCacheConfig,
    slots: VecDeque<RamKvSlot>,
    used_bytes: usize,
}

impl RamKvCache {
    /// 설정으로 빈 RAM KV 캐시를 만든다.
    pub fn new(cfg: RamKvCacheConfig) -> Self {
        Self {
            cfg,
            slots: VecDeque::new(),
            used_bytes: 0,
        }
    }

    /// 환경변수 기반 기본 캐시를 만든다.
    pub fn from_env() -> Self {
        Self::new(RamKvCacheConfig::from_env())
    }

    /// 캐시 활성 여부(`budget_bytes > 0`).
    pub fn enabled(&self) -> bool {
        self.cfg.budget_bytes > 0
    }

    /// 현재 설정.
    pub fn config(&self) -> RamKvCacheConfig {
        self.cfg
    }

    /// 현재 보관 중인 슬롯 수.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// 현재 점유 중인 호스트 RAM 바이트 수.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// 모든 슬롯을 비운다.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.used_bytes = 0;
    }

    /// 슬롯을 삽입한다. 예산 초과 시 가장 오래된 슬롯부터 제거하며,
    /// 단일 슬롯이 전체 예산보다 크거나 최소 토큰 미만이면 무시한다.
    pub fn insert(&mut self, slot: RamKvSlot) -> bool {
        if self.cfg.budget_bytes == 0
            || (slot.committed_len as usize) < self.cfg.min_tokens
            || slot.total_bytes == 0
            || slot.total_bytes > self.cfg.budget_bytes
        {
            return false;
        }
        // 동일한 커밋 길이·토큰열의 기존 슬롯은 먼저 제거해 중복 점유를 막는다.
        if let Some(dup_idx) = self
            .slots
            .iter()
            .position(|s| s.committed_len == slot.committed_len && s.tokens == slot.tokens)
        {
            if let Some(old) = self.slots.remove(dup_idx) {
                self.used_bytes = self.used_bytes.saturating_sub(old.total_bytes);
            }
        }
        while self.used_bytes.saturating_add(slot.total_bytes) > self.cfg.budget_bytes {
            let Some(evicted) = self.slots.pop_front() else {
                break;
            };
            self.used_bytes = self.used_bytes.saturating_sub(evicted.total_bytes);
        }
        if self.used_bytes.saturating_add(slot.total_bytes) > self.cfg.budget_bytes {
            return false;
        }
        self.used_bytes = self.used_bytes.saturating_add(slot.total_bytes);
        self.slots.push_back(slot);
        true
    }

    /// 지정 인덱스의 슬롯을 꺼내 반환한다(VRAM 복원 시 중복 RAM 점유 방지).
    pub fn take(&mut self, index: usize) -> Option<RamKvSlot> {
        let slot = self.slots.remove(index)?;
        self.used_bytes = self.used_bytes.saturating_sub(slot.total_bytes);
        Some(slot)
    }

    /// 프롬프트 전체 및 다음 argmax가 모두 보존된 슬롯만 완전 히트로 반환한다.
    pub fn exact_greedy_match(&self, prompt: &[u32], require_dflash: bool) -> Option<usize> {
        self.slots.iter().position(|slot| {
            slot.greedy_token.is_some()
                && slot.committed_len as usize == prompt.len()
                && slot.tokens == prompt
                && (!require_dflash || slot.dflash_ring.as_ref().is_some_and(|df| {
                    (df.ring_from..=df.ring_end).contains(&(prompt.len() as i64))
                }))
        })
    }

    /// 새 프롬프트와 가장 긴 안전한 공통 접두사(LCP)를 갖는 슬롯 `(index, lcp)`를 찾는다.
    ///
    /// - `lcp == prompt.len()`이면 마지막 1토큰의 로짓 계산을 위해 `prompt.len() - 1`로 자른다.
    /// - `lcp < RAM_KV_MIN_LCP`이거나 `near_cells` 초과이면 제외한다.
    /// - SWA 링(`swa_window`)이 한 바퀴 이상 덮어써진 구간(`committed > swa_window`이고
    ///   `committed - lcp >= swa_window`)은 제외한다.
    /// - 투기 디코드(`require_dflash = true`)일 때는 DFlash2 링 스냅샷이 존재하고
    ///   `[ring_from, ring_end]` 및 `dflash_ring_cells` 범위 안이어야 한다.
    pub fn find_best_match(
        &self,
        prompt: &[u32],
        near_cells: u32,
        swa_window: u32,
        require_dflash: bool,
        dflash_ring_cells: usize,
    ) -> Option<(usize, usize)> {
        if !self.enabled() || prompt.len() <= 1 || near_cells == 0 {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            let committed_cap = (slot.committed_len as usize).min(slot.tokens.len());
            if committed_cap < RAM_KV_MIN_LCP {
                continue;
            }
            let mut lcp = common_prefix_len(&slot.tokens[..committed_cap], prompt);
            if lcp == prompt.len() {
                lcp = prompt.len() - 1;
            }
            if lcp < RAM_KV_MIN_LCP || lcp > near_cells as usize || lcp > slot.committed_len as usize {
                continue;
            }
            // SWA 링 용량 가드: 링이 한 바퀴 이상 돌아 lcp 직전 창이 덮어써진 경우 거절.
            if swa_window > 0
                && slot.committed_len > swa_window
                && (slot.committed_len as usize).saturating_sub(lcp) >= swa_window as usize
            {
                continue;
            }
            // 투기 디코드 활성 시 DFlash2 링 유효성 가드.
            if require_dflash {
                let Some(df) = slot.dflash_ring.as_ref() else {
                    continue;
                };
                let pos = lcp as i64;
                if pos < df.ring_from || pos > df.ring_end {
                    continue;
                }
                if dflash_ring_cells > 0
                    && (slot.committed_len as usize).saturating_sub(lcp) >= dflash_ring_cells
                {
                    continue;
                }
            }
            // 동률 LCP면 더 최근(뒤쪽 인덱스) 슬롯을 우선한다.
            if best.map_or(true, |(_, best_lcp)| lcp >= best_lcp) {
                best = Some((idx, lcp));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_slot(tokens: Vec<u32>, payload_bytes: usize, df: Option<(i64, i64)>) -> RamKvSlot {
        let committed_len = tokens.len() as u32;
        let dflash_ring = df.map(|(ring_from, ring_end)| DflashRingSnapshot {
            ring_k: vec![0u8; 64],
            ring_v: vec![0u8; 64],
            ring_from,
            ring_end,
        });
        RamKvSlot::new(
            tokens,
            committed_len,
            vec![vec![1u8; payload_bytes]],
            vec![2u8; 64],
            dflash_ring,
        )
    }

    #[test]
    fn lru_eviction_respects_budget_and_oversized_rejected() {
        let mut cache = RamKvCache::new(RamKvCacheConfig {
            budget_bytes: 2_500,
            min_tokens: 16,
        });
        let s1 = make_slot((0..32).collect(), 1_000, None);
        let s2 = make_slot((100..132).collect(), 1_000, None);
        let s3 = make_slot((200..232).collect(), 1_000, None);
        assert!(cache.insert(s1));
        assert!(cache.insert(s2));
        assert_eq!(cache.slot_count(), 2);
        // 3번째 삽입 시 가장 오래된 s1이 밀려난다.
        assert!(cache.insert(s3));
        assert_eq!(cache.slot_count(), 2);
        assert!(cache.used_bytes() <= 2_500);
        // s1은 사라지고 s2, s3만 남는다.
        let q1: Vec<u32> = (0..32).chain([999]).collect();
        let q2: Vec<u32> = (100..132).chain([999]).collect();
        assert_eq!(cache.find_best_match(&q1, 4096, 2048, false, 0), None);
        assert_eq!(cache.find_best_match(&q2, 4096, 2048, false, 0), Some((0, 32)));
        // 단일 슬롯이 전체 예산 초과면 거부된다.
        let huge = make_slot((300..332).collect(), 5_000, None);
        assert!(!cache.insert(huge));
        assert_eq!(cache.slot_count(), 2);
    }

    #[test]
    fn find_best_match_picks_longest_lcp_and_leaves_last_token() {
        let mut cache = RamKvCache::new(RamKvCacheConfig {
            budget_bytes: 100_000,
            min_tokens: 16,
        });
        let s_short = make_slot((0..64).collect(), 512, None);
        let s_long = make_slot((0..256).collect(), 512, None);
        assert!(cache.insert(s_short));
        assert!(cache.insert(s_long));

        // 완전 일치 프롬프트는 마지막 1토큰을 남긴다.
        let exact: Vec<u32> = (0..256).collect();
        assert_eq!(cache.find_best_match(&exact, 4096, 2048, false, 0), Some((1, 255)));

        // 후속 질문이 붙으면 전체 256토큰을 재사용한다.
        let followup: Vec<u32> = (0..256).chain([777, 778]).collect();
        assert_eq!(cache.find_best_match(&followup, 4096, 2048, false, 0), Some((1, 256)));
    }

    #[test]
    fn exact_greedy_hit_requires_same_prompt_argmax_and_valid_dflash() {
        let mut cache = RamKvCache::new(RamKvCacheConfig {
            budget_bytes: 10_000,
            min_tokens: 16,
        });
        let prompt: Vec<u32> = (0..32).collect();
        let mut slot = make_slot(prompt.clone(), 512, Some((0, 32)));
        assert!(cache.insert(slot.clone()));
        assert_eq!(cache.exact_greedy_match(&prompt, true), None);
        slot.greedy_token = Some(0);
        assert!(cache.insert(slot.clone()));
        assert_eq!(cache.exact_greedy_match(&prompt, true), Some(0));
        assert_eq!(cache.exact_greedy_match(&prompt[..31], true), None);
        let mut other = prompt.clone();
        other[31] += 1;
        assert_eq!(cache.exact_greedy_match(&other, true), None);
        slot.dflash_ring.as_mut().unwrap().ring_end = 31;
        assert!(cache.insert(slot.clone()));
        assert_eq!(cache.exact_greedy_match(&prompt, true), None);
        slot.dflash_ring = None;
        assert!(cache.insert(slot));
        assert_eq!(cache.exact_greedy_match(&prompt, true), None);
        assert_eq!(cache.exact_greedy_match(&prompt, false), Some(0));
    }

    #[test]
    fn swa_and_dflash_ring_guards_reject_overwritten_history() {
        let mut cache = RamKvCache::new(RamKvCacheConfig {
            budget_bytes: 100_000,
            min_tokens: 16,
        });
        // committed_len = 5000, SWA window = 2048, DFlash ring = [2888, 5000].
        let toks: Vec<u32> = (0..5000).collect();
        let slot = make_slot(toks, 1024, Some((2888, 5000)));
        assert!(cache.insert(slot));

        // lcp = 1000 → committed - lcp = 4000 >= 2048 (SWA 덮어쓰기) → 거절.
        let diverged_early: Vec<u32> = (0..1000).chain([99_999]).collect();
        assert_eq!(
            cache.find_best_match(&diverged_early, 8192, 2048, false, 2112),
            None
        );

        // lcp = 4990 → committed - lcp = 10 < 2048, DFlash 범위 안 → 허용.
        let diverged_late: Vec<u32> = (0..4990).chain([99_999]).collect();
        assert_eq!(
            cache.find_best_match(&diverged_late, 8192, 2048, true, 2112),
            Some((0, 4990))
        );

        // DFlash 스냅샷 없는 슬롯은 require_dflash=true일 때 거절.
        cache.clear();
        let no_df = make_slot((0..100).collect(), 512, None);
        assert!(cache.insert(no_df));
        let q: Vec<u32> = (0..100).chain([1]).collect();
        assert_eq!(cache.find_best_match(&q, 4096, 2048, true, 2112), None);
        assert_eq!(cache.find_best_match(&q, 4096, 2048, false, 2112), Some((0, 100)));
    }

    #[test]
    fn take_removes_slot_and_reclaims_bytes() {
        let mut cache = RamKvCache::new(RamKvCacheConfig {
            budget_bytes: 10_000,
            min_tokens: 16,
        });
        let s1 = make_slot((0..32).collect(), 1_000, None);
        assert!(cache.insert(s1));
        assert!(cache.used_bytes() > 1_000);
        let taken = cache.take(0).expect("slot 0");
        assert_eq!(taken.committed_len, 32);
        assert_eq!(cache.slot_count(), 0);
        assert_eq!(cache.used_bytes(), 0);
    }
}
