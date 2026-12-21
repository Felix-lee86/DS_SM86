//! Muse DFlash 무손실 투기적 디코드 공용 정책.
//!
//! - `DS_SPEC_DECODE=1` 토글로만 활성화한다(기본 off).
//! - 검증 창은 `루트 1 + 초안 K` = `M=K+1` 행이며 K는 최대 16이다.
//! - 타깃 검증에서 수락된 접두(`루트 + accepted K`)만 KV에 커밋하고
//!   거절된 초안 행은 `WindowKvScratch`에만 남겨 롤백 오염을 막는다.
//! - 보너스/교정 토큰은 다음 창의 루트 로짓으로 넘겨 한 창 지연 방출한다.
//!
//! 실제 DFlash2 5층 드래프터는 `ds-cuda`의 [`DflashGpuState`](ds_cuda::DflashGpuState)가
//! GPU VRAM 상주 가중치로 실행하며, 본 모듈은 그 결과를 검증 창 계약(`1..=16`,
//! 길이 보정, 안전 폴백)으로 정규화해 엔진에 공급한다.

use ds_core::VerifyResult;

/// 한 검증 창의 최대 초안 토큰 수(루트 1 제외).
pub const MAX_SPEC_DRAFT_TOKENS: usize = 16;

/// 환경변수 문자열을 투기적 디코드 활성 여부로 해석한다. 기본값은 off.
pub fn spec_decode_enabled_from(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON")
    )
}

/// `DS_SPEC_DECODE` 환경변수(기본 off, `1`이면 on).
pub fn spec_decode_enabled() -> bool {
    spec_decode_enabled_from(std::env::var("DS_SPEC_DECODE").ok().as_deref())
}

/// GPU Top-K/Top-P + 거절 샘플링 검증창 활성 범위 판정.
///
/// `temperature > 0`(유한) && `1 <= top_k <= 64` && `0 < top_p <= 1.0`이면
/// GPU 샘플링 커널로 손실 없는 투기적 검증을 수행할 수 있다. `top_k == 0`
/// (비활성)이나 `top_k > 64`, 범위 밖 `top_p`는 기존 호스트 샘플링 경로로
/// 안전 폴백한다.
pub fn gpu_topkp_sampling_supported(config: &ds_core::SamplerConfig) -> bool {
    !config.is_greedy()
        && (1..=ds_cuda::SAMPLE_TOPK_MAX_K).contains(&config.top_k)
        && config.top_p.is_finite()
        && config.top_p > 0.0
        && config.top_p <= 1.0
}

/// GPU M=16 검증창(그래프 argmax 또는 GPU Top-K/Top-P 거절 샘플링) 활성 정책.
///
/// - greedy(argmax)은 기존 정확 일치 검증을 사용한다.
/// - `temperature > 0`은 공식 권장 범위(`top_k <= 64`, `0 < top_p <= 1.0`)에서
///   GPU 샘플링 + 거절 샘플링으로 무손실 검증한다.
/// - 그 밖의 온도/top_k/top_p(또는 `DS_DEBUG_LOGITS=1`)는 단일 토큰 호스트
///   샘플링 경로로 안전 폴백한다.
pub fn gpu_spec_verify_enabled(config: &ds_core::SamplerConfig) -> bool {
    config.is_greedy() || gpu_topkp_sampling_supported(config)
}

/// 요청 초안 수를 모델 계약(최대 16)과 남은 컨텍스트 범위로 제한한다.
///
/// `position`은 현재 확정 KV 길이(루트 위치)이며, 검증 배치의 마지막 위치는
/// `position + k`이므로 `position + k < max_context`를 만족해야 한다.
pub fn effective_draft_tokens(requested: usize, position: u32, max_context: u32) -> usize {
    let remaining = max_context.saturating_sub(position);
    let room = remaining.saturating_sub(1) as usize;
    requested.min(MAX_SPEC_DRAFT_TOKENS).min(room)
}

/// 검증 결과에서 실제로 KV에 커밋할 토큰 열(`루트 + 수락 초안`)을 만든다.
///
/// 보너스/교정 토큰은 아직 타깃 순전파 입력이 아니므로 커밋하지 않는다.
pub fn committed_spec_tokens(root_token: u32, result: &VerifyResult) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(1 + result.accepted_tokens.len());
    tokens.push(root_token);
    tokens.extend_from_slice(&result.accepted_tokens);
    tokens
}

/// GPU 배치 argmax가 돌려준 행별 타깃 토큰 ID로 greedy 검증을 수행한다.
///
/// `target_ids`는 초안 `n`개보다 하나 많은 `n+1`개(마지막은 보너스 행)여야
/// 한다. `SpeculativeVerifier::verify_greedy`와 완전히 동일한 규칙(접두 일치
/// 수락, 첫 불일치 위치의 타깃 argmax를 보너스로 반환)을 사용한다.
pub fn verify_greedy_argmax_ids(
    draft_tokens: &[u32],
    target_ids: &[u32],
) -> Option<VerifyResult> {
    let n = draft_tokens.len();
    if target_ids.len() <= n {
        return None;
    }
    let mut accepted = Vec::with_capacity(n);
    for i in 0..n {
        if draft_tokens[i] == target_ids[i] {
            accepted.push(draft_tokens[i]);
        } else {
            let accepted_len = accepted.len();
            return Some(VerifyResult {
                accepted_tokens: accepted,
                accepted_len,
                bonus_token: target_ids[i],
            });
        }
    }
    let accepted_len = accepted.len();
    Some(VerifyResult {
        accepted_tokens: accepted,
        accepted_len,
        bonus_token: target_ids[n],
    })
}

/// 서버 `Muse-Glimmer-1.5-30B-NVFP4.basalt` 메타에서 확인한 DFlash 구조.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DflashStructure {
    pub layers: u32,
    pub block_size: u32,
    pub mask_token_id: u32,
    pub target_layers: [u32; 5],
    pub conv_kernel: u32,
    pub conv_group: u32,
    pub selector_rank: u32,
    pub selector_top_k: u32,
    pub sliding_window: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_attention_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl DflashStructure {
    /// `Muse-Glimmer-1.5-30B-NVFP4.basalt` v2의 dflash 메타 실측값.
    pub const fn muse_glimmer_15() -> Self {
        Self {
            layers: 5,
            block_size: 16,
            mask_token_id: 201_818,
            target_layers: [1, 13, 25, 37, 49],
            conv_kernel: 2,
            conv_group: 16,
            selector_rank: 256,
            selector_top_k: 16,
            sliding_window: 2_048,
            hidden_size: 6_656,
            intermediate_size: 19_968,
            num_attention_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            vocab_size: 202_048,
            rope_theta: 500_000.0,
            rms_eps: 1e-5,
        }
    }
}

/// DFlash 초안 공급 상태.
///
/// 현재 단계에서는 5층 NVFP4 드래프터 가중치 실행 대신 최근 커밋 이력의
/// 반복 패턴(간단한 bigram 연속)으로 초안을 만들고, 부족분은 루트 토큰으로
/// 채운다. 어떤 초안이든 타깃 `M=K+1` 배치가 greedy 무손실로 검증하므로
/// 출력 정확도에는 영향이 없고, 드래프터 실행 커널은 동일 계약 뒤에 교체 가능하다.
#[derive(Debug, Clone)]
pub struct DflashDrafter {
    pub structure: DflashStructure,
    history: Vec<u32>,
}

impl Default for DflashDrafter {
    fn default() -> Self {
        Self::new(DflashStructure::muse_glimmer_15())
    }
}

impl DflashDrafter {
    pub fn new(structure: DflashStructure) -> Self {
        Self {
            structure,
            history: Vec::new(),
        }
    }

    /// 확정된 토큰을 드래프터 문맥 이력에 반영한다(최근 4,096개만 유지).
    pub fn record_committed(&mut self, tokens: &[u32]) {
        const HISTORY_CAP: usize = 4_096;
        self.history.extend_from_slice(tokens);
        if self.history.len() > HISTORY_CAP {
            let start = self.history.len() - HISTORY_CAP;
            self.history.drain(..start);
        }
    }

    /// 세션 초기화 시 드래프터 이력을 비운다.
    pub fn reset(&mut self) {
        self.history.clear();
    }

    /// 루트 토큰 뒤 최대 `k`개 초안을 생성한다.
    pub fn propose(&self, root_token: u32, k: usize) -> Vec<u32> {
        let k = k.min(MAX_SPEC_DRAFT_TOKENS);
        let mut drafts = Vec::with_capacity(k);
        if k == 0 {
            return drafts;
        }
        // 루트 토큰까지 포함한 마지막 bigram `(history.last, root_token)`과 같은
        // 패턴이 과거에 있었다면 그 뒤 연속을 제안한다. `history[i+2]`는 루트
        // 자신이 아니라 루트 다음에 올 토큰이다.
        if self.history.len() >= 2 {
            let last = self.history[self.history.len() - 1];
            for i in (0..self.history.len() - 1).rev() {
                if self.history[i] == last && self.history[i + 1] == root_token {
                    let mut j = i + 2;
                    while drafts.len() < k && j < self.history.len() {
                        drafts.push(self.history[j]);
                        j += 1;
                    }
                    break;
                }
            }
        }
        let fill = drafts.last().copied().unwrap_or(root_token);
        while drafts.len() < k {
            drafts.push(fill);
        }
        drafts
    }

    /// GPU 드래프터 제안을 받아 길이를 정규화하고, GPU 미가용/실패 시
    /// 기존 안전 bigram 폴백으로 되돌린다.
    ///
    /// - GPU 제안이 비어 있으면 폴백을 사용한다.
    /// - 제안이 `k`보다 짧으면 마지막 제안(없으면 루트)으로 채운다.
    /// - `k`를 초과하는 제안은 잘라낸다.
    pub fn propose_gpu_or_fallback<F>(&self, root_token: u32, k: usize, gpu: F) -> Vec<u32>
    where
        F: FnOnce() -> Option<Vec<u32>>,
    {
        let k = k.min(MAX_SPEC_DRAFT_TOKENS);
        if k == 0 {
            return Vec::new();
        }
        if let Some(mut drafts) = gpu() {
            drafts.truncate(k);
            if !drafts.is_empty() {
                let fill = *drafts.last().unwrap_or(&root_token);
                while drafts.len() < k {
                    drafts.push(fill);
                }
                return drafts;
            }
        }
        self.propose(root_token, k)
    }

    /// 현재 이력(테스트·진단용).
    pub fn history(&self) -> &[u32] {
        &self.history
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggle_defaults_off_and_enables_only_when_requested() {
        assert!(!spec_decode_enabled_from(None));
        assert!(!spec_decode_enabled_from(Some("0")));
        assert!(!spec_decode_enabled_from(Some("")));
        assert!(!spec_decode_enabled_from(Some("false")));
        assert!(spec_decode_enabled_from(Some("1")));
        assert!(spec_decode_enabled_from(Some(" 1 ")));
        assert!(spec_decode_enabled_from(Some("true")));
    }

    #[test]
    fn effective_k_is_capped_to_16_and_remaining_context() {
        assert_eq!(effective_draft_tokens(16, 0, 128), 16);
        assert_eq!(effective_draft_tokens(64, 0, 1 << 20), 16);
        assert_eq!(effective_draft_tokens(16, 10, 30), 16);
        assert_eq!(effective_draft_tokens(16, 20, 30), 9);
        assert_eq!(effective_draft_tokens(16, 28, 30), 1);
        assert_eq!(effective_draft_tokens(16, 29, 30), 0);
        assert_eq!(effective_draft_tokens(16, 30, 30), 0);
    }

    #[test]
    fn dflash_structure_matches_server_pack_metadata() {
        let s = DflashStructure::muse_glimmer_15();
        assert_eq!(s.layers, 5);
        assert_eq!(s.block_size, 16);
        assert_eq!(s.mask_token_id, 201_818);
        assert_eq!(s.target_layers, [1, 13, 25, 37, 49]);
        assert_eq!(s.conv_kernel, 2);
        assert_eq!(s.conv_group, 16);
        assert_eq!(s.selector_rank, 256);
        assert_eq!(s.selector_top_k, 16);
        assert_eq!(s.sliding_window, 2_048);
        assert_eq!(s.hidden_size, 6_656);
        assert_eq!(s.intermediate_size, 19_968);
        assert_eq!(s.num_attention_heads, 32);
        assert_eq!(s.num_kv_heads, 8);
        assert_eq!(s.head_dim, 128);
        assert_eq!(s.vocab_size, 202_048);
    }

    #[test]
    fn drafter_proposes_bounded_chain_and_commits_only_accepted() {
        let mut drafter = DflashDrafter::default();
        drafter.record_committed(&[1, 2, 3, 4, 1, 2, 7, 8]);
        let drafts = drafter.propose(9, 4);
        assert_eq!(drafts.len(), 4);
        // 이력의 마지막 bigram (7,8)은 과거 패턴이 없으므로 루트 반복으로 채운다.
        assert_eq!(drafts, vec![9, 9, 9, 9]);

        drafter.record_committed(&[5, 6]);
        let drafts = drafter.propose(0, 5);
        // 이력의 마지막 bigram (5,6)은 과거에 없어 루트 0 반복, 길이는 5로 제한.
        assert_eq!(drafts.len(), 5);
        assert_eq!(drafts, vec![0; 5]);

        let result = VerifyResult {
            accepted_tokens: vec![9, 9],
            accepted_len: 2,
            bonus_token: 42,
        };
        assert_eq!(committed_spec_tokens(7, &result), vec![7, 9, 9]);
        // 거절/보너스 토큰은 커밋 열에 포함되지 않는다.
        assert!(!committed_spec_tokens(7, &result).contains(&42));
    }

    #[test]
    fn drafter_predicts_after_root_not_root_itself() {
        let mut drafter = DflashDrafter::default();
        // 과거에 (2,3) 뒤에 4,5가 이어졌다.
        drafter.record_committed(&[1, 2, 3, 4, 5, 1, 2]);
        // 현재 루트 3은 이력 마지막 2 뒤에 온 토큰이다.
        let drafts = drafter.propose(3, 3);
        // 수정 전에는 (1,2) 뒤의 3(루트 자신)을 뽑았으나, 이제는 루트 다음 4,5를 뽑는다.
        assert_eq!(drafts, vec![4, 5, 1]);
    }

    #[test]
    fn gpu_proposal_is_clamped_padded_and_falls_back_safely() {
        let mut drafter = DflashDrafter::default();
        drafter.record_committed(&[1, 2, 3, 4, 5, 1, 2]);
        // GPU 제안 3개(요청 8개): 마지막 값으로 채움.
        let out = drafter.propose_gpu_or_fallback(3, 8, || Some(vec![10, 11, 12]));
        assert_eq!(out, vec![10, 11, 12, 12, 12, 12, 12, 12]);
        // GPU 제안 초과분은 절단.
        let out = drafter.propose_gpu_or_fallback(3, 2, || Some(vec![7, 8, 9]));
        assert_eq!(out, vec![7, 8]);
        // GPU 미가용/빈 제안이면 기존 bigram 폴백.
        let fallback = drafter.propose(3, 3);
        assert_eq!(drafter.propose_gpu_or_fallback(3, 3, || None), fallback);
        assert_eq!(drafter.propose_gpu_or_fallback(3, 3, || Some(vec![])), fallback);
        // k=0은 GPU 호출 없이 빈 벡터.
        let mut called = false;
        let none = drafter.propose_gpu_or_fallback(3, 0, || {
            called = true;
            Some(vec![1])
        });
        assert!(none.is_empty());
        assert!(!called);
    }

    #[test]
    fn argmax_ids_verify_matches_greedy_verifier_exactly() {
        use ds_core::{SamplerConfig, SpeculativeVerifier};

        let verifier = SpeculativeVerifier::new(SamplerConfig::greedy());
        let drafts = vec![3u32, 4, 5, 6];
        // 모두 일치: accepted 4개, 보너스는 마지막 행.
        let all = vec![3u32, 4, 5, 6, 9];
        let by_ids = verify_greedy_argmax_ids(&drafts, &all).unwrap();
        let all_logits: Vec<Vec<f32>> = vec![
            vec![0.0, 0.0, 0.0, 3.0],
            vec![0.0, 0.0, 0.0, 0.0, 4.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0],
        ];
        let expect = verifier.verify_greedy(&all_logits, &drafts);
        assert_eq!(by_ids, expect);

        // 중간 불일치: accepted는 접두만, 보너스는 불일치 행의 argmax.
        let partial = vec![3u32, 4, 8, 6, 9];
        let by_ids = verify_greedy_argmax_ids(&drafts, &partial).unwrap();
        let partial_logits: Vec<Vec<f32>> = vec![
            vec![0.0, 0.0, 0.0, 3.0],
            vec![0.0, 0.0, 0.0, 0.0, 4.0],
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![0.0, 0.0, 0.0, 6.0],
            vec![0.0, 9.0],
        ];
        let expect = verifier.verify_greedy(&partial_logits, &drafts);
        assert_eq!(by_ids, expect);
        assert_eq!(by_ids.accepted_len, 2);
        assert_eq!(by_ids.bonus_token, 8);
        // 대상 행이 초안 수+1보다 짧으면 안전하게 None.
        assert!(verify_greedy_argmax_ids(&drafts, &[3, 4, 5, 6]).is_none());
        assert!(verify_greedy_argmax_ids(&[], &[7]).is_some());
    }

    #[test]
    fn topkp_sampling_range_enables_gpu_spec_window_and_out_of_range_falls_back() {
        use ds_core::SamplerConfig;

        // 공식 권장 샘플링(temp=0.6, top_p=0.95, top_k=40) 허용.
        let official = SamplerConfig {
            temperature: 0.6,
            top_k: 40,
            top_p: 0.95,
            seed: 1,
        };
        assert!(gpu_topkp_sampling_supported(&official));
        assert!(gpu_spec_verify_enabled(&official));

        // 경계값 허용: top_k=1/64, top_p=0.0<->1.0.
        for (top_k, top_p) in [(1u32, 1.0f32), (64, 0.5), (40, 1.0), (40, 1e-6)] {
            let cfg = SamplerConfig {
                temperature: 0.6,
                top_k,
                top_p,
                seed: 1,
            };
            assert!(
                gpu_spec_verify_enabled(&cfg),
                "top_k={top_k} top_p={top_p}"
            );
        }

        // 범위 밖은 호스트 샘플링 폴백.
        for (top_k, top_p) in [
            (0u32, 1.0f32),
            (65, 0.95),
            (40, 0.0),
            (40, -0.1),
            (40, 1.0001),
            (40, f32::NAN),
        ] {
            let cfg = SamplerConfig {
                temperature: 0.6,
                top_k,
                top_p,
                seed: 1,
            };
            assert!(
                !gpu_spec_verify_enabled(&cfg),
                "범위 밖 설정이 허용됨: top_k={top_k} top_p={top_p}"
            );
        }
        for temperature in [f32::NAN, f32::INFINITY, -1.0] {
            let cfg = SamplerConfig {
                temperature,
                top_k: 40,
                top_p: 0.95,
                seed: 1,
            };
            // 비유한/음수 온도는 코어 계약상 greedy로 간주되어 기존 argmax 경로.
            assert!(gpu_spec_verify_enabled(&cfg));
        }
    }

    #[test]
    fn temp_gt_zero_disables_gpu_spec_window_and_keeps_lossless_randomized_fallback() {
        use ds_core::{sample_logits, SamplerConfig, SamplerRng, SpeculativeVerifier};

        // greedy는 GPU M=16 검증창을 활성화한다(비유한 온도는 코어 계약상 greedy).
        assert!(gpu_spec_verify_enabled(&SamplerConfig::greedy()));
        for temperature in [0.01f32, 0.7, 1.0, 100.0] {
            let cfg = SamplerConfig {
                temperature,
                top_k: 0,
                top_p: 1.0,
                seed: 1,
            };
            assert!(!gpu_spec_verify_enabled(&cfg), "temperature={temperature}");
        }

        // temp > 0의 손실 없는 rejection sampling 계약을 몬테카를로로 회귀 검증한다.
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 17,
        };
        let verifier = SpeculativeVerifier::new(config);
        // 타깃 분포 p = [1/6, 2/6, 3/6].
        let target_pos = vec![0.0f32, 2.0f32.ln(), 3.0f32.ln()];
        let bonus = vec![0.0f32; 3];
        let target = vec![target_pos.clone(), bonus];
        // 초안 분포 q = [4/6, 1/6, 1/6].
        let draft = vec![vec![4.0f32.ln(), 0.0, 0.0]];

        let samples = 24_000usize;
        let mut counts = [0usize; 3];
        let mut rng = config.rng();
        let mut draft_rng = SamplerRng::from_seed(991);
        for _ in 0..samples {
            let mut draft_logits = draft[0].clone();
            let draft_token = sample_logits(&mut draft_logits, &config, &mut draft_rng);
            let result = verifier.verify_stochastic(&target, &draft, &[draft_token], &mut rng);
            let first_token = if result.accepted_len > 0 {
                result.accepted_tokens[0]
            } else {
                result.bonus_token
            };
            counts[first_token as usize] += 1;
        }
        let expected = [
            samples as f64 / 6.0,
            samples as f64 * 2.0 / 6.0,
            samples as f64 * 3.0 / 6.0,
        ];
        let tolerance = samples as f64 * 0.03;
        for i in 0..3 {
            assert!(
                (counts[i] as f64 - expected[i]).abs() <= tolerance,
                "토큰 {i} 분포 왜곡: counts={counts:?}, expected={expected:?}"
            );
        }
    }
}
