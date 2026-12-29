//! Qwen4 다중 슬롯(DS_MAX_RUNNING ≥ 2) 공유 Prefix LRU — Muse Phase 2-B(`muse_batch/prefix.rs`)와 같은 KISS 패턴.
//!
//! * 키 = 토큰 해시 + 원문 대조(해시 충돌 무오염). 예산 = `DS_SHARED_PREFIX_MIB`(기본 512 MiB, `0`이면 비활성).
//! * 스냅샷(VRAM) = FullAttn Near KV+스케일 `L × 10,880 B` + QSA 블록 키 `L × 640 B` + 슬롯 고정 상태 116 MiB(GDN S·링, PLE, QSA 원시 키).
//!   `L ≤ near_cap`, `L % 4 == 0`(블록 키 완성 경계)만 저장한다 → 복원은 슬롯 파티션으로 `cuMemcpyDtoDAsync`만 한다.
//! * 조회는 프롬프트보다 **짧은** 최장 일치 접두어만(마지막 토큰은 항상 새로 계산해 첫 토큰 로짓을 얻는다).
//! * `DS_MAX_RUNNING == 1`은 기존 1슬롯 O(1) Prefix 스냅샷 캐시를 그대로 쓴다(이 모듈 비활성).

use std::hash::{DefaultHasher, Hash, Hasher};

/// 기본 예산(MiB).
pub const SHARED_PREFIX_DEFAULT_MIB: u64 = 512;

fn key(tokens: &[u32]) -> u64 {
    let mut h = DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

pub(crate) struct Snapshot<B> {
    hash: u64,
    pub(crate) tokens: Vec<u32>,
    pub(crate) bytes: u64,
    pub(crate) data: B,
}

/// 바이트 예산 LRU(앞 = 가장 오래 안 쓴 항목).
pub(crate) struct PrefixLru<B> {
    entries: Vec<Snapshot<B>>,
    limit: u64,
}

impl<B> PrefixLru<B> {
    /// `raw` = `DS_SHARED_PREFIX_MIB`(미지정 → 512, 비숫자 → 0 = 비활성).
    pub(crate) fn new(raw: Option<&str>) -> Self {
        let mib = raw.map_or(SHARED_PREFIX_DEFAULT_MIB, |v| v.trim().parse::<u64>().unwrap_or(0));
        Self { entries: Vec::new(), limit: mib.saturating_mul(1 << 20) }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.limit > 0
    }

    pub(crate) fn used(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// `prompt`보다 짧은 최장 일치 스냅샷(해시 + 원문 대조). 적중 항목을 MRU로 옮긴다.
    pub(crate) fn lookup(&mut self, prompt: &[u32]) -> Option<&Snapshot<B>> {
        let (i, _) = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let n = e.tokens.len();
                n < prompt.len() && key(&prompt[..n]) == e.hash && prompt[..n] == e.tokens[..]
            })
            .max_by_key(|(_, e)| e.tokens.len())?;
        let hit = self.entries.remove(i);
        self.entries.push(hit);
        self.entries.last()
    }

    /// `bytes` 크기 새 스냅샷 자리를 만든다(LRU 축출). 예산 초과·중복이면 false(저장 생략).
    pub(crate) fn reserve(&mut self, bytes: u64, tokens: &[u32]) -> bool {
        if bytes > self.limit || self.entries.iter().any(|e| e.tokens == tokens) {
            return false;
        }
        while self.used() > self.limit - bytes {
            self.entries.remove(0);
        }
        true
    }

    /// [`Self::reserve`] 성공 후 호출한다.
    pub(crate) fn insert(&mut self, tokens: &[u32], bytes: u64, data: B) {
        self.entries.push(Snapshot { hash: key(tokens), tokens: tokens.to_vec(), bytes, data });
    }

    #[cfg(test)]
    fn tokens(&self) -> Vec<Vec<u32>> {
        self.entries.iter().map(|e| e.tokens.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn add(c: &mut PrefixLru<()>, t: &[u32], bytes: u64) -> bool {
        let ok = c.reserve(bytes, t);
        if ok {
            c.insert(t, bytes, ());
        }
        ok
    }

    #[test]
    fn budget_env_contract() {
        assert_eq!(PrefixLru::<()>::new(None).limit, 512 * MIB);
        assert_eq!(PrefixLru::<()>::new(Some(" 1024 ")).limit, 1024 * MIB);
        let off = PrefixLru::<()>::new(Some("0"));
        assert!(!off.enabled());
        assert!(!PrefixLru::<()>::new(Some("x")).enabled(), "비숫자 → 비활성");
        let mut off = off;
        assert!(!add(&mut off, &[1, 2, 3, 4], 1), "DS_SHARED_PREFIX_MIB=0 → 저장 0");
        assert!(off.lookup(&[1, 2, 3, 4, 5]).is_none());
    }

    #[test]
    fn longest_strict_prefix_with_text_check() {
        let mut c = PrefixLru::new(None);
        assert!(add(&mut c, &[1, 2, 3, 4], 120 * MIB));
        assert!(add(&mut c, &[1, 2, 3, 4, 5, 6, 7, 8], 121 * MIB));
        assert!(add(&mut c, &[9, 9, 9, 9], 120 * MIB));
        assert_eq!(c.lookup(&[1, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap().tokens.len(), 8, "최장 일치");
        assert_eq!(c.lookup(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap().tokens.len(), 4, "같은 길이는 제외(마지막 토큰 재계산)");
        assert_eq!(c.lookup(&[1, 2, 3, 4, 0]).unwrap().tokens, [1, 2, 3, 4]);
        assert!(c.lookup(&[1, 2, 3]).is_none());
        assert!(c.lookup(&[2, 2, 3, 4, 5]).is_none());
        // 해시 일치·원문 불일치는 거부(원문 대조).
        c.entries[0].tokens = vec![7, 7, 7, 7];
        let h = key(&[5, 5, 5, 5]);
        c.entries[0].hash = h;
        assert!(c.lookup(&[5, 5, 5, 5, 1]).is_none());
        assert!(!add(&mut c, &[1, 2, 3, 4, 5, 6, 7, 8], 1), "중복 저장 생략");
    }

    #[test]
    fn lru_eviction_respects_budget() {
        let mut c = PrefixLru::new(Some("512"));
        for i in 0..4u32 {
            assert!(add(&mut c, &[i; 4], 120 * MIB));
        }
        assert_eq!(c.used(), 480 * MIB);
        // [0] 적중 → MRU. 다음 저장은 가장 오래 안 쓴 [1]부터 축출.
        assert!(c.lookup(&[0, 0, 0, 0, 1]).is_some());
        assert!(add(&mut c, &[8; 8], 150 * MIB));
        assert_eq!(c.tokens(), vec![vec![2; 4], vec![3; 4], vec![0; 4], vec![8; 8]]);
        assert!(c.used() <= 512 * MIB);
        // 예산보다 큰 스냅샷은 저장 생략(기존 항목 보존).
        assert!(!add(&mut c, &[7; 4], 513 * MIB));
        assert_eq!(c.tokens().len(), 4);
        // 예산 전체 크기 하나는 전부 축출 후 수용.
        assert!(add(&mut c, &[6; 4], 512 * MIB));
        assert_eq!(c.tokens(), vec![vec![6; 4]]);
    }
}
