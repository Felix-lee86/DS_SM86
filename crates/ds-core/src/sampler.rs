//! Greedy / Temperature / Top-K / Top-P / Min-P 샘플러와 결정론적 시드 RNG.
//!
//! `docs/DESIGN_SPEC.md` Phase 0-10 공통 코어로, 디코드 루프와 투기적 검증기가
//! 동일한 분포 변환 규칙을 공유하도록 한다.
//!
//! - `temperature <= 0.0`(또는 비유한 값)이면 결정론적 argmax를 사용하며,
//!   동점은 항상 작은 토큰 ID를 우선한다.
//! - `temperature > 0.0`이면 온도 스케일링 후 Top-K, Min-P, Top-P(nucleus)를 적용한다.
//! - RNG는 SplitMix64로 시드를 확장하고 xorshift64*로 난수를 생성한다.
//! - `SpeculativeVerifier`는 Greedy 정확 일치 검증과 무손실 Rejection Sampling
//!   (`min(1, p/q)` 수락 + `norm(max(0, p-q))` 보정)을 제공한다.

use std::cmp::Ordering;

const XORSHIFT_STAR_MUL: u64 = 0x2545_F491_4F6C_DD1D;

/// 샘플러 설정.
///
/// - `temperature`: `0.0` 이하이거나 비유한 값이면 Greedy(argmax) 모드.
/// - `top_k`: `0`이면 비활성, `1` 이상이면 상위 K개 토큰만 유지.
/// - `top_p`: `(0.0, 1.0)` 구간이면 nucleus 샘플링 적용, 그 외에는 비활성.
/// - `min_p`: `(0.0, 1.0]` 구간이면 최대 확률 대비 상대 임계값 필터 적용, `<= 0`이면 비활성.
/// - `seed`: `Sampler::new` / `SamplerConfig::rng`가 사용하는 결정론적 시드.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        }
    }
}

impl SamplerConfig {
    /// Greedy(argmax) 설정을 만든다.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        }
    }

    /// Greedy 모드 여부. 0 이하·NaN·무한대 온도는 Greedy로 간주한다.
    pub fn is_greedy(&self) -> bool {
        !(self.temperature.is_finite() && self.temperature > 0.0)
    }

    /// 설정 시드로부터 결정론적 RNG를 생성한다.
    pub fn rng(&self) -> SamplerRng {
        SamplerRng::from_seed(self.seed)
    }
}

/// SplitMix64 시드 확장 + xorshift64* 결정론적 RNG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamplerRng {
    state: u64,
}

impl SamplerRng {
    /// 시드에서 RNG를 초기화한다. 시드 0도 비영 상태로 변환된다.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm_state = seed;
        let state = splitmix64(&mut sm_state);
        Self {
            state: if state == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                state
            },
        }
    }

    /// 다음 64비트 난수(xorshift64* 출력).
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(XORSHIFT_STAR_MUL)
    }

    /// `[0, 1)` 구간의 f64 난수(상위 53비트 사용).
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// `[0, 1)` 구간의 f32 난수(상위 24비트 사용).
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 설정과 RNG를 함께 보관하는 상태ful 샘플러.
#[derive(Debug, Clone)]
pub struct Sampler {
    pub config: SamplerConfig,
    pub rng: SamplerRng,
}

impl Sampler {
    /// 설정 시드로 RNG를 초기화한 샘플러를 만든다.
    pub fn new(config: SamplerConfig) -> Self {
        let rng = SamplerRng::from_seed(config.seed);
        Self { config, rng }
    }

    /// 시드를 바꾸고 RNG를 재초기화한다.
    pub fn reseed(&mut self, seed: u64) {
        self.config.seed = seed;
        self.rng = SamplerRng::from_seed(seed);
    }

    /// 로짓에서 다음 토큰을 샘플링한다.
    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        sample_logits(logits, &self.config, &mut self.rng)
    }
}

/// 로짓을 설정에 따라 변환해 다음 토큰 ID를 샘플링한다.
///
/// 빈 로짓은 `0`을 반환한다. 입력 로짓 슬라이스는 변경하지 않는다.
pub fn sample_logits(logits: &mut [f32], config: &SamplerConfig, rng: &mut SamplerRng) -> u32 {
    sample_logits_ref(logits, config, rng)
}

fn sample_logits_ref(logits: &[f32], config: &SamplerConfig, rng: &mut SamplerRng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if config.is_greedy() {
        return argmax_token(logits);
    }
    let probs = filtered_probs(logits, config);
    sample_from_probs(&probs, rng)
}

/// 동점 시 작은 토큰 ID를 우선하는 결정론적 argmax.
fn argmax_token(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &raw) in logits.iter().enumerate() {
        let val = if raw.is_nan() {
            f32::NEG_INFINITY
        } else {
            raw
        };
        // strict `>`로 동점이면 먼저(작은 ID)를 유지한다.
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

fn cmp_score_desc(a_score: f64, a_id: usize, b_score: f64, b_id: usize) -> Ordering {
    b_score.total_cmp(&a_score).then_with(|| a_id.cmp(&b_id))
}

/// Temperature + Top-K + Top-P를 적용한 정규화 확률 분포를 만든다.
/// `SamplerConfig`의 Temperature/Top-K/Min-P/Top-P 필터를 적용한 정규화 확률을
/// `f32`로 반환한다. 투기적 트리 거절 샘플링 등 호스트 검증 경로에서 사용한다.
pub fn filtered_probs_f32(logits: &[f32], config: &SamplerConfig) -> Vec<f32> {
    filtered_probs(logits, config)
        .into_iter()
        .map(|p| p as f32)
        .collect()
}

fn filtered_probs(logits: &[f32], config: &SamplerConfig) -> Vec<f64> {
    let n = logits.len();
    let mut probs = vec![0.0f64; n];
    if n == 0 {
        return probs;
    }

    let temperature = config.temperature as f64;
    let scores: Vec<f64> = logits
        .iter()
        .map(|&raw| {
            let val = if raw.is_nan() {
                f64::NEG_INFINITY
            } else {
                raw as f64
            };
            val / temperature
        })
        .collect();

    let mut max_score = f64::NEG_INFINITY;
    for &score in &scores {
        if score > max_score {
            max_score = score;
        }
    }
    if max_score == f64::NEG_INFINITY {
        return probs;
    }

    let weight = |score: f64| -> f64 {
        if max_score == f64::INFINITY {
            if score == f64::INFINITY {
                1.0
            } else {
                0.0
            }
        } else {
            (score - max_score).exp()
        }
    };

    let top_k = if config.top_k == 0 {
        n
    } else {
        (config.top_k as usize).min(n)
    };
    let top_p = config.top_p;
    let apply_top_p = top_p.is_finite() && top_p > 0.0 && top_p < 1.0;
    let min_p = config.min_p as f64;
    let apply_min_p = min_p.is_finite() && min_p > 0.0;

    // 필터가 없으면 정렬·인덱스 벡터 없이 한 패스로 끝낸다.
    if top_k == n && !apply_top_p && !apply_min_p {
        let mut sum = 0.0;
        for (idx, &score) in scores.iter().enumerate() {
            let w = weight(score);
            probs[idx] = w;
            sum += w;
        }
        if sum > 0.0 && sum.is_finite() {
            for p in &mut probs {
                *p /= sum;
            }
        }
        return probs;
    }

    let mut candidates: Vec<usize> = (0..n).collect();
    if top_k < n {
        candidates.select_nth_unstable_by(top_k - 1, |&a, &b| {
            cmp_score_desc(scores[a], a, scores[b], b)
        });
        candidates.truncate(top_k);
    }
    candidates.sort_unstable_by(|&a, &b| cmp_score_desc(scores[a], a, scores[b], b));

    let mut total = 0.0;
    for &idx in &candidates {
        let w = weight(scores[idx]);
        probs[idx] = w;
        total += w;
    }
    if total <= 0.0 || !total.is_finite() {
        return probs;
    }

    let keep = {
        let mut keep = candidates.len();
        if apply_min_p {
            // Softmax 직후 최대 확률 대비 상대 임계값 미만 후보를 제거한다(Top-1 보존).
            let threshold = probs[candidates[0]] * min_p;
            let mut cut = 1usize;
            for &idx in &candidates[1..] {
                if probs[idx] < threshold {
                    break;
                }
                cut += 1;
            }
            keep = cut;
        }
        if apply_top_p {
            let kept_sum: f64 = candidates[..keep].iter().map(|&idx| probs[idx]).sum();
            let threshold = top_p as f64;
            let mut cumulative = 0.0;
            if kept_sum > 0.0 && kept_sum.is_finite() {
                for (pos, &idx) in candidates[..keep].iter().enumerate() {
                    cumulative += probs[idx];
                    if cumulative / kept_sum >= threshold {
                        keep = pos + 1;
                        break;
                    }
                }
            }
        }
        keep
    };

    for &idx in &candidates[keep..] {
        probs[idx] = 0.0;
    }
    let included_sum: f64 = candidates[..keep].iter().map(|&idx| probs[idx]).sum();
    if included_sum > 0.0 && included_sum.is_finite() {
        for &idx in &candidates[..keep] {
            probs[idx] /= included_sum;
        }
    }
    // `scores`는 더 이상 필요 없다.
    probs
}

fn sample_from_probs(probs: &[f64], rng: &mut SamplerRng) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let r = rng.next_f64();
    let mut cumulative = 0.0;
    for (idx, &p) in probs.iter().enumerate() {
        if p <= 0.0 {
            continue;
        }
        cumulative += p;
        if r < cumulative {
            return idx as u32;
        }
    }
    probs
        .iter()
        .rposition(|&p| p > 0.0)
        .unwrap_or(0) as u32
}

/// GPU 상위-K 후보 로짓에서 재구성한 필터링 확률 분포(점수 내림차순).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseDist {
    /// 후보 토큰 ID(점수 내림차순, 동점은 작은 ID 우선).
    pub ids: Vec<u32>,
    /// 후보별 정규화 확률(합계 1).
    pub probs: Vec<f64>,
}

impl SparseDist {
    /// 토큰의 확률(후보에 없으면 0).
    pub fn prob(&self, token: u32) -> f64 {
        self.ids
            .iter()
            .position(|&id| id == token)
            .map(|i| self.probs[i])
            .unwrap_or(0.0)
    }
}

/// 희소 필터링이 전체 로짓 폴백을 요구하는 경우.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseDistError {
    /// 후보 목록만으로는 필터링된 지지집합을 정확히 담을 수 없다.
    NeedFullLogits,
}

/// 후보 `(token_id, logit)` 목록으로부터 [`filtered_probs`]와 같은 의미의
/// Temperature/Top-K/Top-P/Min-P 필터링 분포를 만든다.
///
/// * `top_k > 0`이면 후보가 상위 `top_k`를 포함하기만 하면 정확하다.
/// * `top_k == 0`이면 `min_p`/`top_p`가 후보 밖 꼬리를 잘라내는지 검증한다.
///   `min_p`만 활성일 때는 마지막 후보 점수가 임계값 미만이어야 하고,
///   `top_p`만 활성일 때는 `full_total_weight`(전체 어휘의 가중치 합)가 필요하며
///   누적 질량이 후보 안에서 `top_p`에 도달해야 한다.
pub fn filtered_probs_sparse(
    candidates: &[(u32, f32)],
    config: &SamplerConfig,
    full_total_weight: Option<f64>,
) -> Result<SparseDist, SparseDistError> {
    if candidates.is_empty() {
        return Ok(SparseDist { ids: Vec::new(), probs: Vec::new() });
    }
    let temperature = config.temperature as f64;
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(SparseDistError::NeedFullLogits);
    }
    let mut cands: Vec<(u32, f64)> = candidates
        .iter()
        .map(|&(id, raw)| {
            let v = if raw.is_nan() { f64::NEG_INFINITY } else { raw as f64 };
            (id, v / temperature)
        })
        .collect();
    cands.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    });

    let apply_top_p = config.top_p.is_finite() && config.top_p > 0.0 && config.top_p < 1.0;
    let min_p = config.min_p as f64;
    let apply_min_p = min_p.is_finite() && min_p > 0.0;

    let k = if config.top_k == 0 {
        cands.len()
    } else {
        let tk = config.top_k as usize;
        if tk > cands.len() {
            return Err(SparseDistError::NeedFullLogits);
        }
        tk
    };
    let cands = &cands[..k];
    let max_score = cands[0].1;
    if max_score == f64::NEG_INFINITY {
        return Ok(SparseDist { ids: Vec::new(), probs: Vec::new() });
    }
    let weight = |score: f64| -> f64 {
        if max_score == f64::INFINITY {
            if score == f64::INFINITY { 1.0 } else { 0.0 }
        } else {
            (score - max_score).exp()
        }
    };
    let mut weights: Vec<f64> = cands.iter().map(|&(_, s)| weight(s)).collect();
    let top1_w = weights[0];

    if config.top_k == 0 {
        if !apply_top_p && !apply_min_p {
            return Err(SparseDistError::NeedFullLogits);
        }
        if apply_min_p {
            // 후보 밖 꼬리는 모두 마지막 후보 이하 점수다. 마지막 후보가 min_p
            // 임계값 미만이면 min_p 필터가 후보 밖 토큰을 전부 제거한다.
            let threshold_score = max_score + min_p.ln();
            if !(cands[k - 1].1 < threshold_score - 1e-4) {
                return Err(SparseDistError::NeedFullLogits);
            }
        } else if apply_top_p && full_total_weight.is_none() {
            return Err(SparseDistError::NeedFullLogits);
        }
    }

    let mut keep = k;
    if apply_min_p {
        let threshold = top1_w * min_p;
        let mut cut = 1usize;
        for j in 1..k {
            if weights[j] < threshold {
                break;
            }
            cut += 1;
        }
        keep = cut;
    }
    if apply_top_p {
        let kept_sum = if config.top_k == 0 && !apply_min_p {
            let total = full_total_weight.ok_or(SparseDistError::NeedFullLogits)?;
            if !(total.is_finite() && total > 0.0) {
                return Err(SparseDistError::NeedFullLogits);
            }
            let cand_sum: f64 = weights[..keep].iter().sum();
            if total + 1e-4 * total.max(1.0) < cand_sum {
                return Err(SparseDistError::NeedFullLogits);
            }
            total
        } else {
            weights[..keep].iter().sum()
        };
        if keep == 0 || !(kept_sum > 0.0 && kept_sum.is_finite()) {
            return Err(SparseDistError::NeedFullLogits);
        }
        let threshold = config.top_p as f64;
        let mut cumulative = 0.0;
        let mut found = None;
        for pos in 0..keep {
            cumulative += weights[pos];
            let ratio = cumulative / kept_sum;
            if ratio >= threshold {
                // total_weight가 근사치(f32 LSE)일 때 경계선 뒤집힘을 막는다.
                if config.top_k == 0 && !apply_min_p && ratio < threshold + 1e-4 {
                    return Err(SparseDistError::NeedFullLogits);
                }
                found = Some(pos + 1);
                break;
            }
        }
        keep = found.ok_or(SparseDistError::NeedFullLogits)?;
    }
    let included_sum: f64 = weights[..keep].iter().sum();
    if !(included_sum > 0.0 && included_sum.is_finite()) {
        return Err(SparseDistError::NeedFullLogits);
    }
    let mut ids = Vec::with_capacity(keep);
    let mut probs = Vec::with_capacity(keep);
    for i in 0..keep {
        weights[i] /= included_sum;
        ids.push(cands[i].0);
        probs.push(weights[i]);
    }
    Ok(SparseDist { ids, probs })
}

/// 드래프트 제안 분포 `q`용 희소 필터: 후보 밖 꼬리가 필터로 잘리지 않아도
/// 후보 집합 위에서 재정규화한 **유효한 제안 분포**를 만든다.
///
/// 거절 샘플링은 어떤 제안 분포 `q`에도 무손실이므로, 초안 쪽은 전체 어휘
/// 가중치 합 없이도 후보 밖 질량을 잘라낼 수 있다. 타깃 분포 `p`에는
/// [`filtered_probs_sparse`]를 사용해야 한다.
pub fn proposal_probs_sparse(
    candidates: &[(u32, f32)],
    config: &SamplerConfig,
) -> Result<SparseDist, SparseDistError> {
    if candidates.is_empty() {
        return Ok(SparseDist { ids: Vec::new(), probs: Vec::new() });
    }
    let temperature = config.temperature as f64;
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(SparseDistError::NeedFullLogits);
    }
    let mut cands: Vec<(u32, f64)> = candidates
        .iter()
        .map(|&(id, raw)| {
            let v = if raw.is_nan() { f64::NEG_INFINITY } else { raw as f64 };
            (id, v / temperature)
        })
        .collect();
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let apply_top_p = config.top_p.is_finite() && config.top_p > 0.0 && config.top_p < 1.0;
    let min_p = config.min_p as f64;
    let apply_min_p = min_p.is_finite() && min_p > 0.0;
    let k = if config.top_k == 0 {
        cands.len()
    } else {
        let tk = config.top_k as usize;
        if tk > cands.len() {
            return Err(SparseDistError::NeedFullLogits);
        }
        tk
    };
    let cands = &cands[..k];
    let max_score = cands[0].1;
    if max_score == f64::NEG_INFINITY {
        return Ok(SparseDist { ids: Vec::new(), probs: Vec::new() });
    }
    let mut weights: Vec<f64> = cands
        .iter()
        .map(|&(_, s)| if max_score == f64::INFINITY { if s == f64::INFINITY { 1.0 } else { 0.0 } } else { (s - max_score).exp() })
        .collect();
    let mut keep = k;
    if apply_min_p {
        let threshold = weights[0] * min_p;
        let mut cut = 1usize;
        for j in 1..k {
            if weights[j] < threshold {
                break;
            }
            cut += 1;
        }
        keep = cut;
    }
    if apply_top_p {
        let kept_sum: f64 = weights[..keep].iter().sum();
        if keep > 0 && kept_sum > 0.0 && kept_sum.is_finite() {
            let threshold = config.top_p as f64;
            let mut cumulative = 0.0;
            let mut cut = keep;
            for pos in 0..keep {
                cumulative += weights[pos];
                if cumulative / kept_sum >= threshold {
                    cut = pos + 1;
                    break;
                }
            }
            keep = cut;
        }
    }
    let included_sum: f64 = weights[..keep].iter().sum();
    if !(included_sum > 0.0 && included_sum.is_finite()) {
        return Err(SparseDistError::NeedFullLogits);
    }
    let mut ids = Vec::with_capacity(keep);
    let mut probs = Vec::with_capacity(keep);
    for i in 0..keep {
        weights[i] /= included_sum;
        ids.push(cands[i].0);
        probs.push(weights[i]);
    }
    Ok(SparseDist { ids, probs })
}

/// [`SparseDist`]에서 하나의 토큰을 샘플링한다(빈 분포면 0).
pub fn sample_sparse(dist: &SparseDist, rng: &mut SamplerRng) -> u32 {
    if dist.ids.is_empty() {
        return 0;
    }
    let r = rng.next_f64();
    let mut cumulative = 0.0;
    for (i, &p) in dist.probs.iter().enumerate() {
        if p <= 0.0 {
            continue;
        }
        cumulative += p;
        if r < cumulative {
            return dist.ids[i];
        }
    }
    dist.probs
        .iter()
        .rposition(|&p| p > 0.0)
        .map(|i| dist.ids[i])
        .unwrap_or(0)
}

/// 희소 분포 기반 단일 위치 거절 샘플링 결과.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseRejection {
    Accepted,
    Rejected { token: u32 },
}

/// 타깃 `p`와 드래프트 `q`에 대해 `token`을 `min(1, p(token)/q(token))`로 수락하고,
/// 거절 시 `norm(max(0, p-q))`에서 보정 토큰을 뽑는다.
pub fn rejection_verify_step(
    p: &SparseDist,
    q: &SparseDist,
    token: u32,
    rng: &mut SamplerRng,
) -> SparseRejection {
    let p_tok = p.prob(token);
    let q_tok = q.prob(token);
    let accept_prob = if q_tok > 0.0 { (p_tok / q_tok).min(1.0) } else { 0.0 };
    if accept_prob >= 1.0 {
        return SparseRejection::Accepted;
    }
    if accept_prob > 0.0 && rng.next_f64() < accept_prob {
        return SparseRejection::Accepted;
    }
    // q 확률 조회를 이진 탐색으로 O(K log K)에 처리한다.
    let mut q_sorted: Vec<(u32, f64)> = q.ids.iter().copied().zip(q.probs.iter().copied()).collect();
    q_sorted.sort_unstable_by_key(|x| x.0);
    let q_prob = |id: u32| -> f64 {
        q_sorted
            .binary_search_by_key(&id, |x| x.0)
            .map(|i| q_sorted[i].1)
            .unwrap_or(0.0)
    };
    let mut resid = Vec::with_capacity(p.ids.len());
    let mut sum = 0.0;
    for (&id, &p_prob) in p.ids.iter().zip(p.probs.iter()) {
        let diff = (p_prob - q_prob(id)).max(0.0);
        resid.push(diff);
        sum += diff;
    }
    let token = if sum > 0.0 && sum.is_finite() {
        let r = rng.next_f64();
        let mut cumulative = 0.0;
        let mut last = 0u32;
        let mut any = false;
        for (i, &w) in resid.iter().enumerate() {
            if w <= 0.0 {
                continue;
            }
            last = p.ids[i];
            any = true;
            cumulative += w / sum;
            if r < cumulative {
                return SparseRejection::Rejected { token: p.ids[i] };
            }
        }
        if any { last } else { 0 }
    } else {
        // 수치 폴백: 원래 p 분포에서 샘플링.
        let r = rng.next_f64();
        let mut cumulative = 0.0;
        let mut out = p.ids.first().copied().unwrap_or(0);
        for (i, &p_prob) in p.probs.iter().enumerate() {
            cumulative += p_prob;
            if r < cumulative {
                out = p.ids[i];
                break;
            }
        }
        out
    };
    SparseRejection::Rejected { token }
}

/// 투기적 검증 결과.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VerifyResult {
    /// 수락된 초안 토큰 목록(접두 순서).
    pub accepted_tokens: Vec<u32>,
    /// 수락 토큰 수. 항상 `accepted_tokens.len()`과 같다.
    pub accepted_len: usize,
    /// 마지막에 확정할 보너스/교정 토큰.
    pub bonus_token: u32,
}

impl VerifyResult {
    fn new(accepted_tokens: Vec<u32>, bonus_token: u32) -> Self {
        let accepted_len = accepted_tokens.len();
        Self {
            accepted_tokens,
            accepted_len,
            bonus_token,
        }
    }
}

/// DFlash2(`spec16`, M=17) / MTP(`spec4`, M=4) 체인 검증기.
///
/// Greedy 모드는 타깃 argmax와 초안 토큰의 정확 일치를 확인하고,
/// 확률적 모드는 `min(1, p/q)` 수락 후 거절 시 `norm(max(0, p-q))`에서
/// 보정 토큰을 샘플링해 분포 무손실성을 보장한다.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculativeVerifier {
    pub config: SamplerConfig,
}

impl SpeculativeVerifier {
    pub fn new(config: SamplerConfig) -> Self {
        Self { config }
    }

    /// 설정에 따라 Greedy 또는 확률적 검증을 수행한다.
    ///
    /// `target_logits`는 초안 길이 `n`보다 하나 많은 `n+1` 분포(마지막은 보너스
    /// 분포)를 가져야 하며, 확률적 모드에서는 `draft_logits`가 최소 `n`개여야 한다.
    pub fn verify<T, D>(
        &self,
        target_logits: &[T],
        draft_logits: &[D],
        draft_tokens: &[u32],
        rng: &mut SamplerRng,
    ) -> VerifyResult
    where
        T: AsRef<[f32]>,
        D: AsRef<[f32]>,
    {
        if self.config.is_greedy() {
            self.verify_greedy(target_logits, draft_tokens)
        } else {
            self.verify_stochastic(target_logits, draft_logits, draft_tokens, rng)
        }
    }

    /// Greedy 정확 일치 검증.
    ///
    /// 각 위치에서 타깃 argmax와 초안 토큰이 같으면 수락하고, 처음 어긋나는
    /// 위치의 타깃 argmax를 보너스 토큰으로 반환한다. 모두 일치하면 `n`번째
    /// 타깃 분포에서 보너스 토큰을 선택한다.
    pub fn verify_greedy<T>(&self, target_logits: &[T], draft_tokens: &[u32]) -> VerifyResult
    where
        T: AsRef<[f32]>,
    {
        let n = draft_tokens.len();
        assert!(
            target_logits.len() > n,
            "target_logits must include the bonus distribution (len >= draft_tokens.len() + 1)"
        );

        let mut accepted = Vec::with_capacity(n);
        for i in 0..n {
            let chosen = argmax_token(target_logits[i].as_ref());
            if draft_tokens[i] == chosen {
                accepted.push(draft_tokens[i]);
            } else {
                return VerifyResult::new(accepted, chosen);
            }
        }
        let bonus = argmax_token(target_logits[n].as_ref());
        VerifyResult::new(accepted, bonus)
    }

    /// 확률적 무손실 Rejection Sampling 검증.
    ///
    /// 각 위치에서 타깃 분포 `p`와 초안 분포 `q`를 만들고, 초안 토큰을
    /// `min(1, p[q]/q[q])` 확률로 수락한다. 거절하면 `norm(max(0, p-q))`
    /// 보정 분포에서 보너스 토큰을 뽑아 즉시 반환한다.
    pub fn verify_stochastic<T, D>(
        &self,
        target_logits: &[T],
        draft_logits: &[D],
        draft_tokens: &[u32],
        rng: &mut SamplerRng,
    ) -> VerifyResult
    where
        T: AsRef<[f32]>,
        D: AsRef<[f32]>,
    {
        if self.config.is_greedy() {
            return self.verify_greedy(target_logits, draft_tokens);
        }

        let n = draft_tokens.len();
        assert!(
            target_logits.len() > n,
            "target_logits must include the bonus distribution (len >= draft_tokens.len() + 1)"
        );
        assert!(
            draft_logits.len() >= n,
            "draft_logits must cover every draft token (len >= draft_tokens.len())"
        );

        let mut accepted = Vec::with_capacity(n);
        for i in 0..n {
            let p_logits = target_logits[i].as_ref();
            let q_logits = draft_logits[i].as_ref();
            assert_eq!(
                p_logits.len(),
                q_logits.len(),
                "target/draft vocabulary size mismatch at position {i}"
            );

            let p = filtered_probs(p_logits, &self.config);
            let q = filtered_probs(q_logits, &self.config);

            match rejection_step(&p, &q, draft_tokens[i], rng) {
                RejectionOutcome::Accepted => accepted.push(draft_tokens[i]),
                RejectionOutcome::Rejected { bonus_token } => {
                    return VerifyResult::new(accepted, bonus_token);
                }
            }
        }

        let bonus = sample_logits_ref(target_logits[n].as_ref(), &self.config, rng);
        VerifyResult::new(accepted, bonus)
    }
}

enum RejectionOutcome {
    Accepted,
    Rejected { bonus_token: u32 },
}

/// 단일 위치에 대한 수락/거절 판정. 거절 시 보정 분포에서 토큰을 샘플링한다.
fn rejection_step(p: &[f64], q: &[f64], token: u32, rng: &mut SamplerRng) -> RejectionOutcome {
    let idx = token as usize;
    let p_tok = p.get(idx).copied().unwrap_or(0.0);
    let q_tok = q.get(idx).copied().unwrap_or(0.0);
    let accept_prob = if q_tok > 0.0 {
        (p_tok / q_tok).min(1.0)
    } else {
        0.0
    };

    if accept_prob >= 1.0 {
        return RejectionOutcome::Accepted;
    }
    if accept_prob > 0.0 && rng.next_f64() < accept_prob {
        return RejectionOutcome::Accepted;
    }

    let residual = residual_distribution(p, q);
    let bonus_token = sample_from_probs(&residual, rng);
    RejectionOutcome::Rejected { bonus_token }
}

/// `norm(max(0, p-q))` 보정 분포. 수치적 폴백으로만 원래 `p`를 사용한다.
fn residual_distribution(p: &[f64], q: &[f64]) -> Vec<f64> {
    let n = p.len();
    let mut residual = vec![0.0f64; n];
    let mut sum = 0.0;
    for i in 0..n {
        let pi = p[i].max(0.0);
        let qi = q.get(i).copied().unwrap_or(0.0).max(0.0);
        let diff = (pi - qi).max(0.0);
        residual[i] = diff;
        sum += diff;
    }

    if sum > 0.0 && sum.is_finite() {
        for value in &mut residual {
            *value /= sum;
        }
        return residual;
    }

    let p_sum: f64 = p.iter().map(|&v| v.max(0.0)).sum();
    if p_sum > 0.0 && p_sum.is_finite() {
        for i in 0..n {
            residual[i] = p[i].max(0.0) / p_sum;
        }
    }
    residual
}

// ───────────── C4-P26-1: Coupled Stateless Gumbel-Max 샘플러(전 모델 공용) ─────────────

/// Gumbel 난수 `u`의 하한/상한(`ln(0)`·`ln(1)=0` 발산 방지).
const GUMBEL_U_MIN: f64 = 1e-12;
const GUMBEL_U_MAX: f64 = 1.0 - 1e-12;
/// 이 온도 이하는 결정론적 greedy.
const GUMBEL_GREEDY_TEMP: f32 = 0.01;

/// `(seed, abs_pos, token_id)`만으로 정해지는 무상태 균등 난수 `u ∈ [1e-12, 1-1e-12]`.
///
/// 상태가 없으므로 배치 `B×K` 검증·CUDA Graph 재생·후보 순서와 무관하게 같은 위치·토큰은
/// 항상 같은 Gumbel 잡음을 받는다(드래프트와 타깃이 같은 잡음을 공유 = coupled).
pub fn gumbel_uniform(seed: u64, abs_pos: usize, token_id: u32) -> f64 {
    let mut s = seed;
    let a = splitmix64(&mut s);
    s = a ^ (abs_pos as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let b = splitmix64(&mut s);
    s = b ^ u64::from(token_id).wrapping_mul(0xA076_1D64_78BD_642F);
    let c = splitmix64(&mut s);
    // 상위 53비트 → (0, 1) 중앙값 격자.
    let u = (((c >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64));
    u.clamp(GUMBEL_U_MIN, GUMBEL_U_MAX)
}

/// 후보 `(token_id, logit)`에서 Coupled Stateless Gumbel-Max로 토큰 하나를 고른다.
///
/// - `NaN`/`±Inf` 로짓은 배제한다. 유한 로짓이 하나도 없으면 가장 작은 `token_id`(빈 입력은 0).
/// - `temperature <= 0.01` 또는 비유한이면 greedy argmax(동률은 작은 `token_id`).
/// - 그 외: `f64` softmax(`logit / T`) → `top_p ∈ (0, 1)`이면 nucleus(확률 내림차순·동률 작은 ID, 최소 1개)
///   → `score = ln p + G(u)`, `G(u) = -ln(-ln u)`, `u = gumbel_uniform(seed, abs_pos, token_id)` 최대 토큰.
///
/// 정렬 키가 `(확률, token_id)`로 전순서이고 잡음이 `token_id`에만 의존하므로 `cands` 순서와 무관하다.
/// `cands`는 내부 정렬로 순서가 바뀐다.
pub fn sample_gumbel_max_top_k(
    cands: &mut [(u32, f32)],
    temperature: f32,
    top_p: f32,
    seed: u64,
    abs_pos: usize,
) -> u32 {
    // 유한 로짓 우선 → 로짓 내림차순 → token_id 오름차순.
    cands.sort_unstable_by(|a, b| match (a.1.is_finite(), b.1.is_finite()) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.0.cmp(&b.0),
        (true, true) => b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)),
    });
    let n = cands.iter().take_while(|c| c.1.is_finite()).count();
    let Some(&(first_id, _)) = cands.first() else {
        return 0;
    };
    if n == 0 || !(temperature.is_finite() && temperature > GUMBEL_GREEDY_TEMP) {
        return first_id;
    }
    let finite = &cands[..n];
    let inv_t = 1.0 / f64::from(temperature);
    let max_x = f64::from(finite[0].1) * inv_t;
    let weights: Vec<f64> = finite.iter().map(|c| (f64::from(c.1) * inv_t - max_x).exp()).collect();
    let total: f64 = weights.iter().sum();
    // 정렬 순서 = 확률 내림차순(같은 로짓 = 같은 확률이면 작은 ID 먼저) → nucleus 컷.
    let keep = if top_p > 0.0 && top_p < 1.0 {
        let target = f64::from(top_p) * total;
        let mut acc = 0.0;
        let mut k = 0;
        for w in &weights {
            acc += w;
            k += 1;
            if acc >= target {
                break;
            }
        }
        k.max(1)
    } else {
        n
    };
    let kept_total: f64 = weights[..keep].iter().sum();
    let mut best: Option<(f64, u32)> = None;
    for (c, w) in finite[..keep].iter().zip(&weights[..keep]) {
        let p = w / kept_total;
        if p <= 0.0 {
            continue;
        }
        let u = gumbel_uniform(seed, abs_pos, c.0);
        let score = p.ln() - (-u.ln()).ln();
        let better = match best {
            None => true,
            Some((bs, bid)) => score > bs || (score == bs && c.0 < bid),
        };
        if better {
            best = Some((score, c.0));
        }
    }
    best.map_or(first_id, |(_, id)| id)
}

/// [C4-P26-2A] 슬롯 1개의 Coupled Gumbel-Max Spec 수락(혼합 온도 배치에서 슬롯마다 독립 호출).
///
/// - `rows[i]`: 입력 `x_i`(i=0 확정 루트, i≥1 드래프트 `drafts[i-1]`)의 타깃 후보 `(token_id, logit)`.
///   행 i는 절대 위치 `base_pos + i + 1`의 토큰을 예측한다.
/// - 타깃 표본 `y_i = sample_gumbel_max_top_k(rows[i], T, top_p, seed, base_pos + i + 1)`.
///   드래프터도 같은 `(seed, abs_pos, token_id)` 잡음으로 뽑았다면 분포가 같을 때 표본이 일치하고,
///   불일치 시 `y_i` 자체가 타깃 분포의 정확한 표본이므로 0% 분포 편향.
/// - 수락: `y_i == drafts[i]`인 동안 진행. 반환 `(acc, emitted)`, `acc ∈ [1, K]` = 방출 토큰 수 =
///   커밋할 KV 행 수(입력 `x_0..x_{acc-1}`), `emitted = y_0..y_{acc-1}`(마지막이 다음 루트).
/// - `T <= 0.01`이면 greedy argmax(동률 작은 ID) → 기존 greedy Spec과 비트 동일.
pub fn coupled_spec_accept(
    rows: &mut [Vec<(u32, f32)>],
    drafts: &[u32],
    temperature: f32,
    top_p: f32,
    seed: u64,
    base_pos: usize,
) -> (usize, Vec<u32>) {
    assert!(!rows.is_empty() && drafts.len() + 1 == rows.len(), "행 수 = 드래프트 + 1");
    spec_accept_by(drafts, |i| sample_gumbel_max_top_k(&mut rows[i], temperature, top_p, seed, base_pos + i + 1))
}

/// T>0 후보 선별 상한(전체 정렬 O(V log V) 회피).
const CAND_TOP: usize = 1024;

/// T>0 행 후보와 실효 `top_p`. 분포는 전체 어휘 기준과 같게 유지한다.
/// - `top_k > 0`: 상위 `top_k`만(top-k 후 top-p 관례).
/// - nucleus가 상위 1024 안에서 끝나면 그 1024개 + `top_p' = top_p·Z_all/Z_top`(같은 컷 지점).
/// - 그 외(`top_p >= 1` 등): 전체 유한 어휘.
/// 배치 Spec 공통(Muse C4-P26-2A2 · Qwen4 C4-P26-2B).
pub fn spec_row_candidates(logits: &[f32], temperature: f32, top_k: u32, top_p: f32) -> (Vec<(u32, f32)>, f32) {
    let mut all: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .map(|(i, &x)| (i as u32, x))
        .collect();
    let by_logit = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0));
    let keep = if top_k > 0 { top_k as usize } else { CAND_TOP };
    if all.len() <= keep {
        return (all, top_p);
    }
    all.select_nth_unstable_by(keep - 1, by_logit);
    if top_k > 0 {
        all.truncate(keep);
        return (all, top_p);
    }
    if !(top_p > 0.0 && top_p < 1.0) {
        return (all, top_p);
    }
    let inv_t = 1.0 / f64::from(temperature);
    let max_x = all[..keep].iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
    let w = |x: f32| ((f64::from(x) - f64::from(max_x)) * inv_t).exp();
    let z_top: f64 = all[..keep].iter().map(|c| w(c.1)).sum();
    let z_all: f64 = z_top + all[keep..].iter().map(|c| w(c.1)).sum::<f64>();
    let target = f64::from(top_p) * z_all;
    if target > z_top {
        return (all, top_p);
    }
    all.truncate(keep);
    (all, (target / z_top) as f32)
}

/// [`coupled_spec_accept`]의 수락 규칙 본체: 행 `i`의 타깃 표본 `sample(i)`(필요한 행만 지연 계산)이
/// `drafts[i]`와 같은 동안 진행한다. 반환 `(acc ∈ [1, drafts+1], 방출 y_0..y_{acc-1})`.
pub fn spec_accept_by(drafts: &[u32], mut sample: impl FnMut(usize) -> u32) -> (usize, Vec<u32>) {
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    for i in 0..=drafts.len() {
        let y = sample(i);
        emitted.push(y);
        if drafts.get(i) != Some(&y) {
            break;
        }
    }
    (emitted.len(), emitted)
}

#[cfg(test)]
mod gumbel_tests {
    use super::*;

    #[test]
    fn coupled_spec_accept_greedy_full_partial_and_mixed_temperature() {
        // 행 i 후보: 정답 토큰 10+i가 최대 로짓.
        let mk = |k: usize| -> Vec<Vec<(u32, f32)>> {
            (0..k).map(|i| vec![(10 + i as u32, 5.0), (99, 1.0), (7, 0.5)]).collect()
        };
        // 전부 수락(K=4 → acc=4, 마지막 y가 다음 루트).
        let (acc, out) = coupled_spec_accept(&mut mk(4), &[10, 11, 12], 0.0, 1.0, 1, 100);
        assert_eq!((acc, out), (4, vec![10, 11, 12, 13]));
        // 두 번째 드래프트 거절 → acc=2, 정정 토큰 11.
        let (acc, out) = coupled_spec_accept(&mut mk(4), &[10, 99, 12], 0.0, 1.0, 1, 100);
        assert_eq!((acc, out), (2, vec![10, 11]));
        // 첫 드래프트 거절 → acc=1(루트 1토큰만 방출).
        let (acc, _) = coupled_spec_accept(&mut mk(5), &[7, 11, 12, 13], 0.0, 1.0, 1, 0);
        assert_eq!(acc, 1);
        // T>0: 드래프터가 같은 (seed, abs_pos) 잡음으로 뽑은 토큰은 같은 분포면 항상 수락된다.
        let seed = 0xC4_26;
        let mut rows: Vec<Vec<(u32, f32)>> =
            (0..8).map(|i| (0..32u32).map(|t| (t, ((t * 7 + i) % 13) as f32 * 0.3)).collect()).collect();
        let drafts: Vec<u32> = (0..7)
            .map(|i| sample_gumbel_max_top_k(&mut rows[i].clone(), 0.8, 0.95, seed, 50 + i + 1))
            .collect();
        let (acc, out) = coupled_spec_accept(&mut rows, &drafts, 0.8, 0.95, seed, 50);
        assert_eq!(acc, 8);
        assert_eq!(&out[..7], &drafts[..]);
    }

    #[test]
    fn coupled_spec_accept_is_unbiased_target_sample() {
        // 드래프트가 엉터리여도 방출 첫 토큰 = 타깃 Gumbel 표본(드래프트와 무관) → 분포 편향 0.
        let mut hist = [0usize; 4];
        for seed in 0..4000u64 {
            let cands = vec![(0u32, 0.0f32), (1, 1.0), (2, 2.0), (3, 0.5)];
            let mut rows = vec![cands.clone(), cands];
            let (_, out) = coupled_spec_accept(&mut rows, &[3], 1.0, 1.0, seed, 7);
            let mut solo = vec![(0u32, 0.0f32), (1, 1.0), (2, 2.0), (3, 0.5)];
            assert_eq!(out[0], sample_gumbel_max_top_k(&mut solo, 1.0, 1.0, seed, 8));
            hist[out[0] as usize] += 1;
        }
        // softmax(0,1,2,0.5) ≈ (0.0826, 0.2245, 0.6103, 0.1362)
        let p = [0.0826, 0.2245, 0.6103, 0.1362];
        for (h, q) in hist.iter().zip(p) {
            assert!(((*h as f64) / 4000.0 - q).abs() < 0.03, "{hist:?}");
        }
    }

    #[test]
    fn greedy_is_deterministic_ties_small_id_and_skips_nan() {
        let mut c = vec![(7, 1.0), (3, 2.0), (5, 2.0), (1, f32::NAN), (0, f32::INFINITY)];
        for t in [0.0, 0.01, -1.0, f32::NAN, f32::INFINITY] {
            let mut cc = c.clone();
            assert_eq!(sample_gumbel_max_top_k(&mut cc, t, 1.0, 42, 9), 3, "T={t}");
        }
        assert_eq!(sample_gumbel_max_top_k(&mut c, 0.0, 0.5, 0, 0), 3);
        let mut all_bad = vec![(9, f32::NAN), (4, f32::NEG_INFINITY)];
        assert_eq!(sample_gumbel_max_top_k(&mut all_bad, 1.0, 1.0, 0, 0), 4);
        assert_eq!(sample_gumbel_max_top_k(&mut [], 1.0, 1.0, 0, 0), 0);
        // 샘플링 모드에서도 NaN/Inf 후보는 절대 선택되지 않는다.
        for pos in 0..500 {
            let mut cc = vec![(1, f32::NAN), (2, 0.0), (3, f32::INFINITY), (4, 0.0)];
            let id = sample_gumbel_max_top_k(&mut cc, 1.0, 1.0, 1, pos);
            assert!(id == 2 || id == 4);
        }
    }

    #[test]
    fn stateless_reproducible_and_diverse() {
        let base: Vec<(u32, f32)> = (0..32).map(|i| (i, (i as f32 * 0.37).sin())).collect();
        let draw = |seed, pos| sample_gumbel_max_top_k(&mut base.clone(), 0.8, 0.95, seed, pos);
        for pos in 0..64 {
            assert_eq!(draw(123, pos), draw(123, pos), "같은 (seed, pos) 100% 재현");
        }
        let by_pos: std::collections::HashSet<u32> = (0..64).map(|p| draw(123, p)).collect();
        let by_seed: std::collections::HashSet<u32> = (0..64).map(|s| draw(s, 5)).collect();
        assert!(by_pos.len() > 4, "abs_pos 다양성 {}", by_pos.len());
        assert!(by_seed.len() > 4, "seed 다양성 {}", by_seed.len());
        let u = gumbel_uniform(0, 0, 0);
        assert!((GUMBEL_U_MIN..=GUMBEL_U_MAX).contains(&u));
    }

    #[test]
    fn unbiased_frequencies_match_softmax() {
        let probs = [0.5f64, 0.25, 0.15, 0.10];
        let cands: Vec<(u32, f32)> = probs.iter().enumerate().map(|(i, p)| (i as u32 + 100, p.ln() as f32)).collect();
        let n = 20_000usize;
        let mut hist = [0usize; 4];
        for pos in 0..n {
            let id = sample_gumbel_max_top_k(&mut cands.clone(), 1.0, 1.0, 0xC4_0026, pos);
            hist[(id - 100) as usize] += 1;
        }
        for (h, p) in hist.iter().zip(probs) {
            let f = *h as f64 / n as f64;
            assert!((f - p).abs() <= 0.015, "빈도 {f:.4} vs 이론 {p}");
        }
    }

    #[test]
    fn nucleus_keeps_top_mass_and_at_least_one() {
        let probs = [0.5f64, 0.25, 0.15, 0.10];
        let cands: Vec<(u32, f32)> = probs.iter().enumerate().map(|(i, p)| (i as u32, p.ln() as f32)).collect();
        for pos in 0..2000 {
            // top_p 0.7 → {0, 1}(누적 0.75 ≥ 0.7).
            assert!(sample_gumbel_max_top_k(&mut cands.clone(), 1.0, 0.7, 7, pos) <= 1);
            // 아주 작은 top_p → 최소 1개(최상위) 유지.
            assert_eq!(sample_gumbel_max_top_k(&mut cands.clone(), 1.0, 1e-6, 7, pos), 0);
        }
    }

    #[test]
    fn draft_invariant_under_candidate_order() {
        let base: Vec<(u32, f32)> = (0..16).map(|i| (i * 3 + 1, ((i * 7) % 5) as f32 * 0.4)).collect();
        for pos in 0..200 {
            let want = sample_gumbel_max_top_k(&mut base.clone(), 0.9, 0.9, 99, pos);
            let mut rev = base.clone();
            rev.reverse();
            assert_eq!(sample_gumbel_max_top_k(&mut rev, 0.9, 0.9, 99, pos), want);
            let mut rot = base.clone();
            rot.rotate_left(pos % 16);
            assert_eq!(sample_gumbel_max_top_k(&mut rot, 0.9, 0.9, 99, pos), want);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stochastic_config(seed: u64) -> SamplerConfig {
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed,
        }
    }

    #[test]
    fn rng_is_deterministic_and_bounded() {
        let mut a = SamplerRng::from_seed(42);
        let mut b = SamplerRng::from_seed(42);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
            let f = a.next_f64();
            let g = b.next_f64();
            assert_eq!(f, g);
            assert!((0.0..1.0).contains(&f));
            let f32_val = a.next_f32();
            let f32_val_b = b.next_f32();
            assert_eq!(f32_val, f32_val_b);
            assert!((0.0..1.0).contains(&f32_val));
        }
        // 시드 0도 비영 상태로 정상 동작해야 한다.
        let mut z = SamplerRng::from_seed(0);
        let mut z2 = SamplerRng::from_seed(0);
        assert_eq!(z.next_u64(), z2.next_u64());
    }

    #[test]
    fn greedy_is_deterministic_and_prefers_low_token_id_on_ties() {
        let config = SamplerConfig::greedy();
        let mut rng = SamplerRng::from_seed(1);

        let mut logits = vec![0.5, 1.0, 1.0, 0.2];
        let expected = logits.clone();
        for _ in 0..16 {
            assert_eq!(sample_logits(&mut logits, &config, &mut rng), 1);
        }
        assert_eq!(logits, expected);

        let mut tied = vec![1.0, 1.0, 1.0];
        assert_eq!(sample_logits(&mut tied, &config, &mut rng), 0);

        let mut shifted = vec![0.5, 2.0, 2.0, 0.1];
        assert_eq!(sample_logits(&mut shifted, &config, &mut rng), 1);

        let mut with_nan = vec![f32::NAN, 1.5, 1.5];
        assert_eq!(sample_logits(&mut with_nan, &config, &mut rng), 1);

        // 음수/NaN 온도는 Greedy로 처리한다.
        let mut neg = SamplerConfig::greedy();
        neg.temperature = -1.0;
        assert_eq!(sample_logits(&mut logits, &neg, &mut rng), 1);
    }

    #[test]
    fn sampling_is_reproducible_for_same_seed() {
        let config = stochastic_config(12345);
        let mut rng_a = SamplerRng::from_seed(config.seed);
        let mut rng_b = SamplerRng::from_seed(config.seed);
        for _ in 0..100 {
            let mut logits_a = vec![1.0, 2.0, 0.5, -0.25];
            let mut logits_b = logits_a.clone();
            assert_eq!(
                sample_logits(&mut logits_a, &config, &mut rng_a),
                sample_logits(&mut logits_b, &config, &mut rng_b)
            );
        }
    }

    #[test]
    fn top_k_limits_support() {
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
            seed: 9,
        };
        let mut rng = SamplerRng::from_seed(9);
        let mut logits = vec![3.0, 2.0, 1.0, -5.0];
        for _ in 0..2000 {
            let token = sample_logits(&mut logits, &config, &mut rng);
            assert!(token == 0 || token == 1, "unexpected token {token}");
        }

        let top1 = SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            seed: 9,
        };
        for _ in 0..100 {
            assert_eq!(sample_logits(&mut logits, &top1, &mut rng), 0);
        }
    }

    #[test]
    fn top_p_limits_support_to_nucleus() {
        // 1번 토큰이 압도적으로 커서 top_p=0.1이면 사실상 1번만 남는다.
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.1,
            min_p: 0.0,
            seed: 3,
        };
        let mut rng = SamplerRng::from_seed(3);
        let mut logits = vec![-10.0, 10.0, -10.0];
        for _ in 0..500 {
            assert_eq!(sample_logits(&mut logits, &config, &mut rng), 1);
        }

        // 보조 검증: nucleus 경계에서 확률 합이 top_p를 넘는 첫 토큰까지 포함한다.
        let probs = filtered_probs(&logits, &config);
        assert_eq!(probs[0], 0.0);
        assert_eq!(probs[2], 0.0);
        assert!((probs[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn temperature_changes_distribution_shape() {
        let low = SamplerConfig {
            temperature: 0.01,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 5,
        };
        let high = SamplerConfig {
            temperature: 100.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 5,
        };
        let logits = vec![0.0, 1.0, 2.0];
        let low_probs = filtered_probs(&logits, &low);
        let high_probs = filtered_probs(&logits, &high);
        assert!(low_probs[2] > 0.999);
        assert!((high_probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(high_probs[0] > low_probs[0]);
    }

    #[test]
    fn min_p_filters_relative_to_max_and_renormalizes_before_top_p() {
        // 확률 [0.5, 0.3, 0.15, 0.05] (Top-K 비활성).
        let logits = vec![
            (0.5_f32).ln(),
            (0.3_f32).ln(),
            (0.15_f32).ln(),
            (0.05_f32).ln(),
        ];
        let base = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.5,
            seed: 7,
        };
        let probs = filtered_probs(&logits, &base);
        // 임계값 0.5*0.5=0.25: 0.5, 0.3만 유지 후 재정규화.
        assert!(probs[3] == 0.0);
        assert!((probs[0] - 0.5 / 0.8).abs() < 1e-6);
        assert!((probs[1] - 0.3 / 0.8).abs() < 1e-6);
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // min_p 필터 후 재정규화된 분포에 Top-P 적용: 0.625 >= 0.6 → 토큰 0만.
        let with_top_p = SamplerConfig { top_p: 0.6, ..base };
        let probs = filtered_probs(&logits, &with_top_p);
        assert!((probs[0] - 1.0).abs() < 1e-12);
        assert_eq!(probs[1], 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);

        // min_p=1.0은 Top-1만 유지한다.
        let top1 = SamplerConfig { min_p: 1.0, ..base };
        let probs = filtered_probs(&logits, &top1);
        assert!((probs[0] - 1.0).abs() < 1e-12);
        assert_eq!(probs[1], 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);

        // min_p <= 0/비유한 값은 비활성(Top-P=1이면 전체 유지).
        for min_p in [0.0_f32, -0.5, f32::NAN] {
            let cfg = SamplerConfig { min_p, ..base };
            let probs = filtered_probs(&logits, &cfg);
            assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(probs[3] > 0.0, "min_p={min_p}에서 후보가 제거됨");
        }

        // 샘플링 지원 집합은 min_p 유지 후보로 제한된다.
        let mut rng = SamplerRng::from_seed(7);
        for _ in 0..200 {
            let token = sample_logits(&mut logits.clone(), &base, &mut rng);
            assert!(token == 0 || token == 1, "unexpected token {token}");
        }

        // Greedy/비양수 온도에서는 min_p가 무시된다(argmax).
        let greedy = SamplerConfig { temperature: 0.0, min_p: 1.0, ..base };
        let mut rng = SamplerRng::from_seed(7);
        assert_eq!(sample_logits(&mut logits.clone(), &greedy, &mut rng), 0);
        // 동점 최대 확률은 min_p=1.0에서도 모두 보존된다.
        let tied = vec![0.0_f32, 0.0];
        let probs = filtered_probs(&tied, &top1);
        assert!((probs[0] - 0.5).abs() < 1e-12);
        assert!((probs[1] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn greedy_speculative_boundaries() {
        let verifier = SpeculativeVerifier::new(SamplerConfig::greedy());

        // 전체 수락
        let target_all = vec![
            vec![0.0, 0.0, 5.0, 0.0],
            vec![0.0, 4.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 3.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 9.0],
        ];
        let res = verifier.verify_greedy(&target_all, &[2, 1, 3]);
        assert_eq!(res.accepted_len, 3);
        assert_eq!(res.accepted_tokens, vec![2, 1, 3]);
        assert_eq!(res.bonus_token, 5);

        // 0 수락
        let res = verifier.verify_greedy(&target_all[..1], &[]);
        assert_eq!(res.accepted_len, 0);
        assert!(res.accepted_tokens.is_empty());
        let target_zero = vec![
            vec![0.0, 0.0, 5.0, 0.0],
            vec![0.0; 4],
            vec![0.0; 4],
            vec![0.0; 4],
        ];
        let res = verifier.verify_greedy(&target_zero, &[3, 1, 0]);
        assert_eq!(res.accepted_len, 0);
        assert_eq!(res.bonus_token, 2);

        // 부분 수락: 앞 2개 일치, 3번째 불일치
        let target_partial = vec![
            vec![0.0, 0.0, 5.0, 0.0],
            vec![0.0, 4.0, 0.0, 0.0],
            vec![4.0, 0.0, 0.0, 0.0],
            vec![0.0; 4],
        ];
        let res = verifier.verify_greedy(&target_partial, &[2, 1, 3]);
        assert_eq!(res.accepted_len, 2);
        assert_eq!(res.accepted_tokens, vec![2, 1]);
        assert_eq!(res.bonus_token, 0);

        // 동점 규칙: 타깃 [1,1]의 argmax는 0, 초안 1은 거절되고 보너스는 0.
        let tied = vec![vec![1.0, 1.0], vec![0.0, 0.0]];
        let res = verifier.verify_greedy(&tied, &[1]);
        assert_eq!(res.accepted_len, 0);
        assert_eq!(res.bonus_token, 0);
    }

    #[test]
    fn stochastic_speculative_all_accept_and_bonus() {
        let config = stochastic_config(7);
        let verifier = SpeculativeVerifier::new(config);
        let shared = vec![1.0, 2.0, 3.0, 0.5];
        let bonus_logits = vec![0.2, 0.1, 0.9, 0.3];
        let target = vec![shared.clone(), shared.clone(), bonus_logits.clone()];
        let draft = vec![shared.clone(), shared.clone()];

        let mut rng = SamplerRng::from_seed(7);
        let res = verifier.verify(&target, &draft, &[2, 1], &mut rng);

        assert_eq!(res.accepted_len, 2);
        assert_eq!(res.accepted_tokens, vec![2, 1]);

        // 수락 확률이 1이면 RNG를 소비하지 않으므로 보너스는 첫 난수 추출 결과다.
        let mut expected_rng = SamplerRng::from_seed(7);
        let mut bonus_buf = bonus_logits.clone();
        let expected_bonus = sample_logits(&mut bonus_buf, &config, &mut expected_rng);
        assert_eq!(res.bonus_token, expected_bonus);
    }

    #[test]
    fn stochastic_speculative_zero_accept() {
        // top_k=1: 타깃은 토큰 0만, 초안 분포는 토큰 1만 지지한다.
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            seed: 11,
        };
        let verifier = SpeculativeVerifier::new(config);
        let target = vec![vec![5.0, 0.0], vec![0.0, 0.0]];
        let draft = vec![vec![0.0, 5.0]];

        let mut rng = SamplerRng::from_seed(11);
        let res = verifier.verify_stochastic(&target, &draft, &[1], &mut rng);
        assert_eq!(res.accepted_len, 0);
        assert!(res.accepted_tokens.is_empty());
        // 거절 보정 분포는 타깃의 토큰 0에만 질량을 가진다.
        assert_eq!(res.bonus_token, 0);
    }

    #[test]
    fn stochastic_speculative_partial_accept() {
        let config = stochastic_config(13);
        let verifier = SpeculativeVerifier::new(config);
        let shared = vec![2.0, 1.0, 0.0];
        let target = vec![
            shared.clone(),
            vec![2.0, f32::NEG_INFINITY, f32::NEG_INFINITY],
            vec![0.0, 0.0, 0.0],
        ];
        let draft = vec![
            shared,
            vec![f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY],
        ];

        let mut rng = SamplerRng::from_seed(13);
        let res = verifier.verify_stochastic(&target, &draft, &[0, 1], &mut rng);
        assert_eq!(res.accepted_len, 1);
        assert_eq!(res.accepted_tokens, vec![0]);
        // 두 번째 위치는 p[1]=0, q[1]=1이므로 반드시 거절되고 보정은 토큰 0이다.
        assert_eq!(res.bonus_token, 0);
    }

    fn synthetic_chain_logits(prefix: &[u32], vocab: usize) -> Vec<f32> {
        // 접두 해시로 결정되는 결정론적 타깃 분포(테스트용 합성 모델).
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &t in prefix {
            h ^= u64::from(t).wrapping_add(0x9e37_79b9);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            h ^= h >> 29;
        }
        let best = (h % vocab as u64) as usize;
        let mut logits = vec![-2.0f32; vocab];
        for (i, slot) in logits.iter_mut().enumerate() {
            let noise = ((h.rotate_left((i % 63) as u32) >> 8) & 0xff) as f32 / 512.0;
            *slot = noise - 1.5;
        }
        logits[best] = 9.0;
        logits
    }

    #[test]
    fn greedy_spec16_matches_baseline_losslessly_across_accept_and_reject() {
        let vocab = 32usize;
        let target_tokens = 80usize;
        let prompt = [5u32, 7, 11];
        let config = SamplerConfig::greedy();
        let mut rng = SamplerRng::from_seed(0);

        // 기준선: 매 토큰 1회씩 greedy 자가회귀.
        let mut baseline = Vec::with_capacity(target_tokens);
        let mut prefix: Vec<u32> = prompt.to_vec();
        for _ in 0..target_tokens {
            let mut logits = synthetic_chain_logits(&prefix, vocab);
            let tok = sample_logits(&mut logits, &config, &mut rng);
            baseline.push(tok);
            prefix.push(tok);
        }

        // 투기적 경로: 루트 1 + 초안 16 = M=17 배치 검증, 수락 접두만 커밋.
        let verifier = SpeculativeVerifier::new(config);
        let mut committed_prefix: Vec<u32> = prompt.to_vec();
        let mut next_logits = synthetic_chain_logits(&committed_prefix, vocab);
        let mut spec_tokens = Vec::with_capacity(target_tokens + 16);
        let mut committed_kv_rows: Vec<u32> = Vec::new();
        let mut window_idx = 0usize;
        let mut saw_reject = false;
        let mut saw_partial_or_full = false;

        while spec_tokens.len() < target_tokens {
            let root = sample_logits(&mut next_logits.clone(), &config, &mut rng);
            let k = 16usize;
            // 결정론적 초안: 일부 창은 정답을 맞히고 일부는 의도적으로 틀리게 제안한다.
            let mut after_root = committed_prefix.clone();
            after_root.push(root);
            let correct_next = sample_logits(
                &mut synthetic_chain_logits(&after_root, vocab),
                &config,
                &mut rng,
            );
            let first_draft = if window_idx % 3 == 1 {
                (correct_next + 1) % vocab as u32
            } else {
                correct_next
            };
            let drafts = vec![first_draft; k];

            // M=K+1 검증 배치: 행 i 입력은 확정 접두 + 루트 + 초안[0..i],
            // 행 i 로짓은 그 다음 토큰(초안[i] 위치)을 예측한다.
            let mut batch_target = Vec::with_capacity(k + 1);
            let mut row_prefix = after_root.clone();
            for i in 0..=k {
                batch_target.push(synthetic_chain_logits(&row_prefix, vocab));
                if i < k {
                    row_prefix.push(drafts[i]);
                }
            }
            let result = verifier.verify_greedy(&batch_target, &drafts);
            assert_eq!(result.accepted_len, result.accepted_tokens.len());
            if result.accepted_len < k {
                saw_reject = true;
            }
            if result.accepted_len > 0 {
                saw_partial_or_full = true;
            }

            // KV 커밋/방출: 루트 + 수락 초안만. 거절 초안과 보너스는 커밋하지 않는다.
            let mut committed = Vec::with_capacity(1 + result.accepted_len);
            committed.push(root);
            committed.extend_from_slice(&result.accepted_tokens);
            for &tok in &committed {
                committed_prefix.push(tok);
                committed_kv_rows.push(tok);
                spec_tokens.push(tok);
            }
            // 보너스/교정 로짓(행 accepted_len)이 다음 창의 루트 분포가 된다.
            next_logits = batch_target[result.accepted_len].clone();
            window_idx += 1;
        }

        assert_eq!(&spec_tokens[..target_tokens], &baseline[..], "greedy 무손실 일치");
        assert_eq!(&committed_kv_rows[..target_tokens], &baseline[..], "커밋 KV 토큰도 일치");
        assert!(saw_reject, "거절 경계가 한 번도 발생하지 않음");
        assert!(saw_partial_or_full, "수락 경계가 한 번도 발생하지 않음");
    }

    #[test]
    fn greedy_spec_boundaries_k16_and_rollback_keep_only_accepted_rows() {
        let verifier = SpeculativeVerifier::new(SamplerConfig::greedy());
        // K=16, 행 17개. 모든 행의 argmax가 초안과 같으면 16개 전부 수락.
        let all_accept: Vec<Vec<f32>> = (0..17)
            .map(|i| {
                let mut v = vec![0.0f32; 4];
                v[i % 4] = 5.0;
                v
            })
            .collect();
        let drafts: Vec<u32> = (0..16).map(|i| (i % 4) as u32).collect();
        let res_all = verifier.verify_greedy(&all_accept, &drafts);
        assert_eq!(res_all.accepted_len, 16);
        assert_eq!(res_all.accepted_tokens, drafts);
        assert_eq!(res_all.bonus_token, 0);

        // 경계: 15개 수락 후 16번째 불일치 -> 15 수락 + 교정 토큰.
        let mut partial = all_accept.clone();
        partial[15] = vec![0.0, 0.0, 0.0, 7.0]; // argmax=3, draft[15]=3? 15%4=3 -> 맞음
        partial[15] = vec![0.0, 7.0, 0.0, 0.0]; // argmax=1, draft[15]=3 -> 불일치
        let res_partial = verifier.verify_greedy(&partial, &drafts);
        assert_eq!(res_partial.accepted_len, 15);
        assert_eq!(res_partial.bonus_token, 1);

        // 경계: 0번째 불일치 -> 0 수락 + 교정 토큰.
        let mut zero = all_accept.clone();
        zero[0] = vec![0.0, 0.0, 0.0, 9.0]; // draft[0]=0, argmax=3
        let res_zero = verifier.verify_greedy(&zero, &drafts);
        assert_eq!(res_zero.accepted_len, 0);
        assert!(res_zero.accepted_tokens.is_empty());
        assert_eq!(res_zero.bonus_token, 3);

        // KV 롤백 시뮬레이션: WindowKvScratch에는 17행이 있으나
        // 커밋 대상은 accepted_len+1행(루트 포함)뿐이며 거절 행은 확정 KV에 남지 않는다.
        let mut committed_kv: Vec<u32> = vec![100, 101];
        let root = 7u32;
        let mut scratch: Vec<u32> = vec![0; 17];
        scratch[0] = root;
        for i in 0..16 {
            scratch[i + 1] = 30 + i as u32; // 초안 행 30..45
        }
        // 앞 15개 수락, 16번째(45) 거절, 보너스/교정 50.
        let accepted: Vec<u32> = scratch[1..16].to_vec();
        let mut commit_rows = Vec::with_capacity(1 + accepted.len());
        commit_rows.push(root);
        commit_rows.extend_from_slice(&accepted);
        committed_kv.extend_from_slice(&commit_rows);
        assert_eq!(committed_kv.len(), 2 + 1 + 15);
        assert_eq!(committed_kv.last().copied(), Some(44));
        assert!(!committed_kv.contains(&45), "거절 초안 행은 커밋되지 않아야 함");
        assert!(!committed_kv.contains(&50), "보너스는 다음 창 루트로만 사용");

        // 다음 창은 스크래치를 0부터 다시 덮어쓰므로 이전 거절 행이 재사용되지 않는다.
        scratch.fill(0);
        scratch[0] = 50;
        assert_eq!(scratch[0], 50);
        assert!(scratch[1..].iter().all(|&t| t == 0));
    }

    #[test]
    fn rejection_sampling_is_distribution_lossless() {
        let p = [0.5f64, 0.3, 0.2];
        let q = [0.2f64, 0.5, 0.3];
        let p_logits: Vec<f32> = p.iter().map(|&v| (v.ln()) as f32).collect();
        let q_logits: Vec<f32> = q.iter().map(|&v| (v.ln()) as f32).collect();

        let config = stochastic_config(2024);
        let verifier = SpeculativeVerifier::new(config);
        let target = vec![p_logits.clone(), p_logits.clone()];
        let draft = vec![q_logits.clone()];

        // 1회 표본을 만들 때마다 초안 토큰을 q에서 샘플링하고 검증한다.
        let trials = 30_000usize;
        let mut proposal_rng = SamplerRng::from_seed(99);
        let mut verify_rng = SamplerRng::from_seed(2024);
        let mut counts = [0usize; 3];
        let mut accepted_total = 0usize;

        for _ in 0..trials {
            let mut q_buf = q_logits.clone();
            let draft_token = sample_logits(&mut q_buf, &config, &mut proposal_rng);
            let res = verifier.verify_stochastic(
                &target,
                &draft,
                &[draft_token],
                &mut verify_rng,
            );
            let first_token = if res.accepted_len == 1 {
                accepted_total += 1;
                res.accepted_tokens[0]
            } else {
                res.bonus_token
            };
            assert_eq!(res.accepted_len, res.accepted_tokens.len());
            counts[first_token as usize] += 1;
        }

        // 이론 수락률 = sum(min(p_i, q_i)) = 0.2 + 0.3 + 0.2 = 0.7
        let accepted_rate = accepted_total as f64 / trials as f64;
        assert!(
            (accepted_rate - 0.7).abs() < 0.02,
            "acceptance rate {accepted_rate} deviates from 0.7"
        );

        // 최종 방출 분포는 타깃 p와 일치해야 한다(무손실).
        for (i, &expected) in p.iter().enumerate() {
            let observed = counts[i] as f64 / trials as f64;
            assert!(
                (observed - expected).abs() < 0.015,
                "token {i}: observed {observed}, expected {expected}"
            );
        }
    }
    #[test]
    fn sparse_filter_matches_dense_filtered_probs() {
        let logits: Vec<f32> = (0..32).map(|i| ((i * 37) % 19) as f32 * 0.31 - 2.0).collect();
        let cands: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        let configs = [
            SamplerConfig { temperature: 0.8, top_k: 8, top_p: 0.9, min_p: 0.0, seed: 1 },
            SamplerConfig { temperature: 1.3, top_k: 16, top_p: 0.0, min_p: 0.05, seed: 2 },
            SamplerConfig { temperature: 0.5, top_k: 0, top_p: 0.85, min_p: 0.02, seed: 3 },
        ];
        for cfg in configs {
            let dense = filtered_probs(&logits, &cfg);
            let sparse = filtered_probs_sparse(&cands, &cfg, None).expect("희소 필터");
            let mut dense_sorted: Vec<(u32, f64)> = dense
                .iter()
                .enumerate()
                .filter(|&(_, &p)| p > 0.0)
                .map(|(i, &p)| (i as u32, p))
                .collect();
            dense_sorted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            assert_eq!(sparse.ids, dense_sorted.iter().map(|x| x.0).collect::<Vec<_>>());
            for (a, b) in sparse.probs.iter().zip(dense_sorted.iter()) {
                assert!((a - b.1).abs() < 1e-10);
            }
        }
        // top_k=0 + top_p만 활성: 전체 가중치 합을 제공해야 정확하다.
        let cfg = SamplerConfig { temperature: 0.9, top_k: 0, top_p: 0.9, min_p: 0.0, seed: 4 };
        let max_score = logits.iter().map(|&v| v as f64 / cfg.temperature as f64).fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = logits.iter().map(|&v| ((v as f64 / cfg.temperature as f64) - max_score).exp()).sum();
        let sparse = filtered_probs_sparse(&cands, &cfg, Some(total)).expect("전체 합");
        let dense = filtered_probs(&logits, &cfg);
        for (i, &p) in dense.iter().enumerate() {
            let got = sparse.prob(i as u32);
            assert!((got - p).abs() < 1e-10, "i={i} got={got} dense={p}");
        }
    }

    #[test]
    fn rejection_sampling_is_lossless_monte_carlo_100k() {
        let n = 8usize;
        let p_logits: Vec<f32> = vec![0.4, 1.7, -0.3, 0.9, 2.4, -1.2, 0.1, 1.1];
        let q_logits: Vec<f32> = vec![1.2, 0.5, 0.8, -0.4, 1.8, 0.3, -0.7, 0.6];
        let p_c: Vec<(u32, f32)> = p_logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        let q_c: Vec<(u32, f32)> = q_logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        let cfg = SamplerConfig { temperature: 0.8, top_k: n as u32, top_p: 0.92, min_p: 0.02, seed: 7 };
        let p = filtered_probs_sparse(&p_c, &cfg, None).expect("p");
        let q = filtered_probs_sparse(&q_c, &cfg, None).expect("q");
        let dense_p = filtered_probs(&p_logits, &cfg);

        let trials = 100_000usize;
        let mut rng = SamplerRng::from_seed(20261225);
        let mut counts = vec![0usize; n];
        for _ in 0..trials {
            let draft = sample_sparse(&q, &mut rng);
            let out = match rejection_verify_step(&p, &q, draft, &mut rng) {
                SparseRejection::Accepted => draft,
                SparseRejection::Rejected { token } => token,
            };
            counts[out as usize] += 1;
        }
        let mut l1 = 0.0f64;
        for i in 0..n {
            let empirical = counts[i] as f64 / trials as f64;
            l1 += (empirical - dense_p[i]).abs();
        }
        assert!(l1 < 0.005, "Monte Carlo L1={l1}");
    }

}
