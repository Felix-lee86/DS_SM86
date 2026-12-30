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

/// Qwen4 토크나이저(`tiktoken.model` + `tokenizer_config.json`, 서버 실측) 특수/역할 토큰 ID.
pub(crate) const QWEN4_IM_START: u32 = 248_045;
pub(crate) const QWEN4_IM_END: u32 = 248_046;
/// `"system"` 랭크(`<|im_start|>system\n` = `[248045, 8678, 198]`).
pub(crate) const QWEN4_ROLE_SYSTEM: u32 = 8678;
/// `"\n"` 랭크.
pub(crate) const QWEN4_NL: u32 = 198;
/// 시스템 경계 체크포인트 최소 길이(짧은 프롬프트에 116 MiB 스냅샷 낭비 방지).
pub(crate) const SYS_CHECKPOINT_MIN: usize = 256;

/// 선두의 연속된 시스템 턴(`<|im_start|>system\n…<|im_end|>\n`, effort 블록 + 사용자 시스템 프롬프트)이 끝나는 위치.
/// 선두가 시스템 턴이 아니거나 `<|im_end|>`가 없으면 `None`.
pub(crate) fn system_prefix_end(prompt: &[u32]) -> Option<usize> {
    let mut i = 0;
    let mut end = None;
    while prompt.get(i) == Some(&QWEN4_IM_START) && prompt.get(i + 1) == Some(&QWEN4_ROLE_SYSTEM) {
        let Some(j) = prompt[i + 2..].iter().position(|&t| t == QWEN4_IM_END) else { break };
        let mut e = i + 2 + j + 1;
        if prompt.get(e) == Some(&QWEN4_NL) {
            e += 1;
        }
        end = Some(e);
        i = e;
    }
    end
}

/// 시스템 경계 체크포인트 `sys_chk = sys_end & !3`. 조건: `256 ≤ sys_chk < chunk_end`, `sys_chk ≤ near_cap`.
pub(crate) fn system_checkpoint(prompt: &[u32], chunk_end: usize, near_cap: usize) -> Option<usize> {
    let chk = system_prefix_end(prompt)? & !3;
    (chk >= SYS_CHECKPOINT_MIN && chk < chunk_end && chk <= near_cap).then_some(chk)
}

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

    /// `<|im_start|>system\n` + 본문 n토큰 + `<|im_end|>\n`.
    fn sys_turn(body: usize, fill: u32) -> Vec<u32> {
        let mut v = vec![QWEN4_IM_START, QWEN4_ROLE_SYSTEM, QWEN4_NL];
        v.extend(vec![fill; body]);
        v.extend([QWEN4_IM_END, QWEN4_NL]);
        v
    }

    /// `<|im_start|>user\n` 질문 + 생성 프롬프트 꼬리.
    fn user_turn(q: &[u32]) -> Vec<u32> {
        let mut v = vec![QWEN4_IM_START, 846, QWEN4_NL];
        v.extend_from_slice(q);
        v.extend([QWEN4_IM_END, QWEN4_NL, QWEN4_IM_START, 74455, QWEN4_NL, 248_068]);
        v
    }

    #[test]
    fn system_boundary_detection() {
        // effort 블록(짧은 시스템) + 사용자 시스템 프롬프트 → 두 블록 모두 끝난 위치.
        let effort = sys_turn(7, 11);
        let sys = sys_turn(1000, 22);
        let prompt = [effort.clone(), sys.clone(), user_turn(&[5, 6, 7])].concat();
        let sys_end = effort.len() + sys.len();
        assert_eq!(system_prefix_end(&prompt), Some(sys_end));
        assert_eq!(prompt[sys_end], QWEN4_IM_START, "경계 직후 = 사용자 턴 시작");
        let chk = system_checkpoint(&prompt, prompt.len(), 1 << 20).unwrap();
        assert_eq!(chk, sys_end & !3, "4-정렬 내림");
        assert!(chk % 4 == 0 && chk <= sys_end);
        // 4-비정렬 경계도 내림.
        let p2 = [sys_turn(300, 1), user_turn(&[9])].concat();
        let e2 = system_prefix_end(&p2).unwrap();
        assert_eq!(e2, 305);
        assert_eq!(system_checkpoint(&p2, p2.len(), 1 << 20), Some(304));
        // 시스템 없음 / 짧음(effort만) → None.
        assert_eq!(system_prefix_end(&user_turn(&[1, 2])), None);
        let short = [effort, user_turn(&[1; 500])].concat();
        assert!(system_prefix_end(&short).unwrap() < 256);
        assert_eq!(system_checkpoint(&short, short.len(), 1 << 20), None);
        // `<|im_end|>` 없는 잘린 시스템 턴 → None.
        assert_eq!(system_prefix_end(&[QWEN4_IM_START, QWEN4_ROLE_SYSTEM, QWEN4_NL, 1, 2, 3]), None);
        // near_cap 초과·chunk_end 이상이면 생략.
        assert_eq!(system_checkpoint(&prompt, prompt.len(), chk - 4), None);
        assert_eq!(system_checkpoint(&prompt, chk, 1 << 20), None);
        assert_eq!(system_checkpoint(&prompt, chk + 4, 1 << 20), Some(chk));
    }

    #[test]
    fn same_system_different_questions_hit_sys_checkpoint() {
        let sys = [sys_turn(7, 11), sys_turn(8190, 22)].concat();
        let reqs: Vec<Vec<u32>> = (0..4u32).map(|q| [sys.clone(), user_turn(&[100 + q; 37])].concat()).collect();
        let mut c = PrefixLru::new(None);
        // 요청 1: sys_chk 저장(이후 chunk_end 저장은 요청마다 다름).
        let chk = system_checkpoint(&reqs[0], reqs[0].len() & !3, 1 << 20).unwrap();
        assert!(add(&mut c, &reqs[0][..chk], 200 * MIB));
        // 요청 2·3·4: 서로 다른 질문이어도 전부 sys_chk 스냅샷 적중.
        for r in &reqs[1..] {
            assert_eq!(system_checkpoint(r, r.len() & !3, 1 << 20), Some(chk));
            assert_eq!(c.lookup(r).unwrap().tokens.len(), chk, "시스템 경계 적중");
        }
        // 멀티턴 연장: 요청 1의 chunk_end 스냅샷이 더 길어 우선 적중.
        let end1 = reqs[0].len() & !3;
        assert!(add(&mut c, &reqs[0][..end1], 200 * MIB));
        let follow = [reqs[0].clone(), vec![7; 50], user_turn(&[8; 20])].concat();
        assert_eq!(c.lookup(&follow).unwrap().tokens.len(), end1);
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
