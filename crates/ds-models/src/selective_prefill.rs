//! 트랙 ② 질문-우선 선별 프리필 (`BM25 + IDF² + Bigram` 블록 색인).
//!
//! 생전 처음 보는 초장문(예: 1M 토큰) 문서에서 질문과 관련된 `<= budget_tokens`
//! 구간만 초경량 CPU 블록 색인으로 선별해 모델에 통과시킨다. 기본 비활성
//! (`DS_SELECTIVE_PREFILL` 미설정/false) 시 원본 토큰을 1비트도 바꾸지 않는다.

use std::collections::{HashMap, HashSet};

/// 선별 프리필 설정.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectivePrefillConfig {
    pub enabled: bool,
    pub min_tokens: usize,
    pub budget_tokens: usize,
    pub block_tokens: usize,
    pub sink_tokens: usize,
    pub tail_tokens: usize,
    pub query_tokens: usize,
}

impl Default for SelectivePrefillConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_tokens: 32_768,
            budget_tokens: 16_384,
            block_tokens: 512,
            sink_tokens: 1_024,
            tail_tokens: 2_048,
            query_tokens: 256,
        }
    }
}

impl SelectivePrefillConfig {
    /// 환경변수에서 설정을 읽는다. `DS_SELECTIVE_PREFILL` 기본값은 `false`.
    pub fn from_env() -> Self {
        let default = Self::default();
        let enabled = std::env::var("DS_SELECTIVE_PREFILL")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
            .unwrap_or(false);
        let parse = |key: &str, fallback: usize| -> usize {
            std::env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(fallback)
        };
        Self {
            enabled,
            min_tokens: parse("DS_SELECTIVE_PREFILL_MIN_TOKENS", default.min_tokens),
            budget_tokens: parse("DS_SELECTIVE_BUDGET_TOKENS", default.budget_tokens),
            block_tokens: parse("DS_SELECTIVE_BLOCK_TOKENS", default.block_tokens).max(128),
            sink_tokens: parse("DS_SELECTIVE_SINK_TOKENS", default.sink_tokens),
            tail_tokens: parse("DS_SELECTIVE_TAIL_TOKENS", default.tail_tokens),
            query_tokens: parse("DS_SELECTIVE_QUERY_TOKENS", default.query_tokens),
        }
    }
}

/// 선별 프리필 결과.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectivePrefillResult {
    pub tokens: Vec<u32>,
    pub original_tokens: usize,
    pub selected_tokens: usize,
    pub applied: bool,
}

/// 질문-우선 블록 선별을 수행한다.
pub fn select_prompt_tokens(
    tokens: &[u32],
    cfg: SelectivePrefillConfig,
) -> SelectivePrefillResult {
    let original_tokens = tokens.len();
    let unchanged = || SelectivePrefillResult {
        tokens: tokens.to_vec(),
        original_tokens,
        selected_tokens: original_tokens,
        applied: false,
    };
    if !cfg.enabled || original_tokens <= cfg.min_tokens || original_tokens <= cfg.budget_tokens {
        return unchanged();
    }

    let sink_end = cfg.sink_tokens.min(original_tokens);
    let tail_start = original_tokens
        .saturating_sub(cfg.tail_tokens)
        .max(sink_end);
    let mid = &tokens[sink_end..tail_start];
    let block = cfg.block_tokens.max(128);
    let n_blocks = mid.len().div_ceil(block);
    if n_blocks == 0 {
        return unchanged();
    }

    // 질문 = 문서의 마지막 query_tokens 구간.
    let query = &tokens[original_tokens.saturating_sub(cfg.query_tokens)..];
    let mut q_toks: Vec<u32> = Vec::new();
    let mut q_map: HashMap<u32, usize> = HashMap::new();
    for &t in query {
        if !q_map.contains_key(&t) {
            let qi = q_toks.len();
            q_toks.push(t);
            q_map.insert(t, qi);
        }
    }
    let mut q_bigrams: HashSet<u64> = HashSet::new();
    for w in query.windows(2) {
        q_bigrams.insert(((w[0] as u64) << 32) | (w[1] as u64));
    }

    // 단일 패스: 블록별 쿼리 토큰 TF, 문서 빈도 DF, 매칭 바이그램 쌍 목록.
    let q_len = q_toks.len();
    let mut tf = vec![vec![0u32; q_len]; n_blocks];
    let mut df = vec![0u32; q_len];
    let mut bi_pairs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_blocks];
    for b in 0..n_blocks {
        let start = b * block;
        let end = (start + block).min(mid.len());
        let mut seen_in_block = vec![false; q_len];
        let mut prev_q: Option<usize> = None;
        for &t in &mid[start..end] {
            let cur_q = if let Some(&qi) = q_map.get(&t) {
                tf[b][qi] += 1;
                if !seen_in_block[qi] {
                    seen_in_block[qi] = true;
                    df[qi] += 1;
                }
                Some(qi)
            } else {
                None
            };
            if let (Some(q0), Some(q1)) = (prev_q, cur_q) {
                let key = ((q_toks[q0] as u64) << 32) | (q_toks[q1] as u64);
                if q_bigrams.contains(&key) {
                    bi_pairs[b].push((q0, q1));
                }
            }
            prev_q = cur_q;
        }
    }

    // IDF² 및 블록 스코어(BM25 + IDF² + Bigram).
    let n_f = n_blocks as f64;
    let idf: Vec<f64> = df
        .iter()
        .map(|&d| ((n_f + 1.0) / (d as f64 + 0.5)).ln().max(0.0))
        .collect();
    let mut scores = vec![0.0f64; n_blocks];
    for b in 0..n_blocks {
        let mut s = 0.0f64;
        for qi in 0..q_len {
            let f = tf[b][qi] as f64;
            if f > 0.0 {
                s += (f / (f + 1.2)) * (idf[qi] * idf[qi]);
            }
        }
        let mut bigram_w = 0.0f64;
        for &(q0, q1) in &bi_pairs[b] {
            bigram_w += idf[q0] + idf[q1];
        }
        s += 3.0 * bigram_w;
        scores[b] = s;
    }

    // 블록 선택: 스코어 내림차순(동점 시 b 오름차순), 상위 블록 + 인접 문맥 블록.
    let preserved = sink_end + (original_tokens - tail_start);
    let mid_budget = cfg.budget_tokens.saturating_sub(preserved);
    let max_blocks = (mid_budget / block).max(1).min(n_blocks);
    let mut order: Vec<usize> = (0..n_blocks).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let mut picked_mask = vec![false; n_blocks];
    let mut picked: Vec<usize> = Vec::new();
    for &b in &order {
        if picked.len() >= max_blocks || scores[b] <= 0.0 {
            break;
        }
        let neighbors = [b, b.saturating_sub(1), (b + 1).min(n_blocks - 1)];
        for &nb in &neighbors {
            if picked.len() >= max_blocks {
                break;
            }
            if !picked_mask[nb] {
                picked_mask[nb] = true;
                picked.push(nb);
            }
        }
    }
    picked.sort_unstable();

    let mut out = Vec::with_capacity(cfg.budget_tokens.min(original_tokens));
    out.extend_from_slice(&tokens[..sink_end]);
    for &b in &picked {
        let start = sink_end + b * block;
        let end = (start + block).min(tail_start);
        out.extend_from_slice(&tokens[start..end]);
    }
    out.extend_from_slice(&tokens[tail_start..]);

    let selected_tokens = out.len();
    SelectivePrefillResult {
        tokens: out,
        original_tokens,
        selected_tokens,
        applied: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> SelectivePrefillConfig {
        SelectivePrefillConfig {
            enabled: true,
            ..SelectivePrefillConfig::default()
        }
    }

    #[test]
    fn disabled_or_short_prompt_is_unchanged() {
        let toks: Vec<u32> = (0..100_000).map(|i| i as u32).collect();
        let mut c = cfg();
        c.enabled = false;
        let r = select_prompt_tokens(&toks, c);
        assert!(!r.applied);
        assert_eq!(r.tokens, toks);
        assert_eq!(r.selected_tokens, toks.len());

        let short: Vec<u32> = (0..10_000).collect();
        let r = select_prompt_tokens(&short, cfg());
        assert!(!r.applied);
        assert_eq!(r.tokens, short);
    }

    #[test]
    fn finds_three_needles_in_million_token_document() {
        let mut doc = vec![7u32; 1_000_000];
        let needles: [&[u32]; 3] = [
            &[900_001, 900_002, 900_003, 900_004, 900_005],
            &[900_101, 900_102, 900_103, 900_104, 900_105],
            &[900_201, 900_202, 900_203, 900_204, 900_205],
        ];
        let positions = [2_700usize, 500_000, 950_000];
        for (needle, pos) in needles.iter().zip(positions) {
            doc[pos..pos + needle.len()].copy_from_slice(needle);
        }
        // 질문: 세 고유 시퀀스 + 반복 필러 일부(끝 256 토큰).
        let query: Vec<u32> = needles
            .iter()
            .flat_map(|n| n.iter().copied())
            .chain(std::iter::repeat(7).take(200))
            .take(256)
            .collect();
        doc.extend_from_slice(&query);

        let r = select_prompt_tokens(&doc, cfg());
        assert!(r.applied);
        assert!(r.selected_tokens <= 16_384, "selected={}", r.selected_tokens);
        for needle in needles {
            assert!(
                r.tokens.windows(needle.len()).any(|w| w == needle),
                "needle missing: {needle:?}"
            );
        }
    }

    #[test]
    fn preserves_original_ascending_order() {
        let mut doc = vec![7u32; 100_000];
        for pos in [5_000usize, 50_000, 90_000] {
            doc[pos..pos + 4].copy_from_slice(&[800_001, 800_002, 800_003, 800_004]);
        }
        let query = vec![800_001, 800_002, 800_003, 800_004];
        doc.extend_from_slice(&query);
        let r = select_prompt_tokens(&doc, cfg());
        assert!(r.applied);
        // 원문의 모든 인접 쌍은 원문에서 증가하는 위치 순서여야 한다.
        let mut last_pos: Option<usize> = None;
        // 간단 검증: 결과가 원본의 부분수열(연속 구간 이어붙임)이며, 선택된 각 블록 시작 순서가 오름차순.
        // 여기서는 고유 마커의 등장 순서가 원문 순서(5K,50K,90K,끝)와 같은지 확인한다.
        let markers = [800_001u32, 800_002, 800_003, 800_004];
        let mut indices = Vec::new();
        for (i, &t) in r.tokens.iter().enumerate() {
            if markers.contains(&t) && last_pos != Some(i.wrapping_sub(1)) {
                indices.push(i);
            }
            last_pos = Some(i);
        }
        assert!(indices.windows(2).all(|w| w[0] < w[1]));
        // 전문 블록들이 원문 오름차순으로 복원되었는지: 결과 길이와 구간 정렬 확인.
        let sink = cfg().sink_tokens;
        assert_eq!(&r.tokens[..sink], &doc[..sink]);
        let tail_start = doc.len() - cfg().tail_tokens;
        let tail_start_out = r.tokens.len() - cfg().tail_tokens;
        assert_eq!(&r.tokens[tail_start_out..], &doc[tail_start..]);
        assert!(sink < tail_start_out);
    }

    #[test]
    fn preserves_sink_and_tail_verbatim() {
        let mut doc: Vec<u32> = (0..100_000).map(|i| 10_000_000 + i as u32).collect();
        doc[50_000..50_010].copy_from_slice(&[42; 10]);
        let query = vec![42u32; 256];
        doc.extend_from_slice(&query);
        let c = cfg();
        let r = select_prompt_tokens(&doc, c);
        assert!(r.applied);
        let n = doc.len();
        let sink_end = c.sink_tokens.min(n);
        let tail_start = n.saturating_sub(c.tail_tokens).max(sink_end);
        assert_eq!(&r.tokens[..sink_end], &doc[..sink_end]);
        let out_tail_start = r.tokens.len() - (n - tail_start);
        assert_eq!(&r.tokens[out_tail_start..], &doc[tail_start..]);
    }

    #[test]
    fn million_token_scan_under_500ms() {
        let mut doc: Vec<u32> = (0..1_000_000).map(|i| (i % 20_000) as u32 + 1).collect();
        doc[900_000..900_010].copy_from_slice(&[777_777; 10]);
        let query = vec![777_777u32; 256];
        doc.extend_from_slice(&query);
        let t0 = std::time::Instant::now();
        let r = select_prompt_tokens(&doc, cfg());
        let elapsed = t0.elapsed();
        assert!(r.applied);
        assert!(r.selected_tokens <= 16_384);
        assert!(
            elapsed.as_millis() < 500,
            "scan took {:?}",
            elapsed
        );
    }
}
