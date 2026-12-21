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

/// Phase 8-2 동적 DDTree 최대 노드 수(루트 포함).
pub const MAX_TREE_NODES: usize = 32;
/// DDTree 최대 깊이(루트 깊이 0 기준, RoPE 위치 `p0 + depth`).
pub const MAX_TREE_DEPTH: u32 = 16;

/// `DS_DDTREE=1`일 때만 동적 `M=32` DDTree 검증을 활성화한다(기본 OFF: GPU 트리 샘플링·CUDA Graph 완료 전까지 opt-in).
pub fn ddtree_enabled_from(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON")
    )
}

/// `DS_DDTREE` 환경변수(기본 ON, `0`이면 기존 M=16 직선 체인 폴백).
pub fn ddtree_enabled() -> bool {
    ddtree_enabled_from(std::env::var("DS_DDTREE").ok().as_deref())
}

/// 드래프터가 깊이별로 제안한 후보 토큰 1개.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeCandidate {
    /// 후보 토큰 ID.
    pub token_id: u32,
    /// 해당 부모의 자식 후보 집합에서 정규화된 드래프터 확률 `q`.
    pub prob: f32,
    /// Best-First 점수에 사용하는 드래프터 로그확률.
    pub logprob: f32,
}

/// 한 깊이(루트 다음 토큰 위치)의 드래프터 Top-K 후보 집합.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthCandidateSet {
    pub candidates: Vec<TreeCandidate>,
}

/// DDTree 노드 1개.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DdTreeNode {
    pub token_id: u32,
    /// 부모 노드 인덱스(루트는 자기 자신 0).
    pub parent_idx: usize,
    /// 루트 깊이 0 기준 깊이(1..=16).
    pub depth: u32,
    /// 노드 인덱스 비트마스크(자기 자신과 모든 조상을 포함).
    pub ancestor_mask: u32,
}

/// 동적 Best-First DDTree(최대 32노드, 최대 깊이 16).
#[derive(Debug, Clone, PartialEq)]
pub struct DdTree {
    pub nodes: Vec<DdTreeNode>,
    /// 각 노드의 드래프터 후보 확률(루트는 1.0).
    pub node_q: Vec<f32>,
    /// 각 노드의 누적 Best-First 점수(루트는 0.0).
    pub node_score: Vec<f32>,
}

impl DdTree {
    pub fn root_token(&self) -> u32 {
        self.nodes.first().map_or(0, |n| n.token_id)
    }

    pub fn max_depth(&self) -> u32 {
        self.nodes.iter().map(|n| n.depth).max().unwrap_or(0)
    }

    /// 깊이별 RoPE 위치 `p0 + depth` 벡터.
    pub fn positions(&self, root_pos: u32) -> Vec<u32> {
        self.nodes
            .iter()
            .map(|n| root_pos.saturating_add(n.depth))
            .collect()
    }

    /// 각 노드의 조상 비트마스크 벡터(StepMeta `tree_mask`와 동일 순서).
    pub fn ancestor_masks(&self) -> Vec<u32> {
        self.nodes.iter().map(|n| n.ancestor_mask).collect()
    }

    /// 트리 구조 불변식 검증(루트/부모 위상/깊이/조상 마스크/상한).
    pub fn validate(&self) -> bool {
        let n = self.nodes.len();
        if n == 0 || n > MAX_TREE_NODES {
            return false;
        }
        let root = &self.nodes[0];
        if root.parent_idx != 0 || root.depth != 0 || root.ancestor_mask != 1 {
            return false;
        }
        for (idx, node) in self.nodes.iter().enumerate().skip(1) {
            if idx >= 32 || node.parent_idx >= idx {
                return false;
            }
            let parent = &self.nodes[node.parent_idx];
            if node.depth == 0
                || node.depth > MAX_TREE_DEPTH
                || node.depth != parent.depth + 1
            {
                return false;
            }
            let expected_mask = parent.ancestor_mask | (1u32 << idx);
            if node.ancestor_mask != expected_mask {
                return false;
            }
            if node.ancestor_mask & 1 == 0 || node.ancestor_mask & (1u32 << idx) == 0 {
                return false;
            }
        }
        self.node_q.len() == n && self.node_score.len() == n
    }
}

struct HeapEntry {
    parent_idx: usize,
    depth: u32,
    token_id: u32,
    q: f32,
    score: f32,
    serial: u64,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score
            && self.depth == other.depth
            && self.token_id == other.token_id
            && self.parent_idx == other.parent_idx
            && self.serial == other.serial
    }
}
impl Eq for HeapEntry {}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // BinaryHeap은 최대 힙: 점수 높은 순, 동점이면 얕은 깊이(저확신 구간 폭 확장),
        // 그다음 낮은 토큰 ID/부모 인덱스/생성 순으로 결정적 정렬한다.
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.token_id.cmp(&self.token_id))
            .then_with(|| other.parent_idx.cmp(&self.parent_idx))
            .then_with(|| other.serial.cmp(&self.serial))
    }
}

/// 32노드 DDTree에서 Top-1 직선 체인에 무조건 예약하는 깊이 1~15 노드 수.
pub const DDTREE_SPINE_RESERVED_NODES: usize = 15;

/// DFlash2 1회 포워드의 깊이별 Top-K 후보와 pairwise selector 점수로
/// 척추 보존형 Best-First 최대 힙 동적 DDTree를 구성한다.
///
/// - 루트(노드 0)는 `root_token`, 깊이 0, `ancestor_mask=1`.
/// - `depth_sets[d-1]`은 깊이 `d` 후보 집합이며 최대 깊이 16까지만 확장한다.
/// - 먼저 깊이 1~15의 Top-1 후보를 직선 체인(척추)으로 무조건 예약해
///   JSON/코드처럼 확신이 높은 구간의 연속 수락 경로를 보존한다.
/// - 32노드에서 깊이 1의 상위 5개 후보까지 먼저 확보하고 나머지는 Best-First로 배분한다.
/// - 노드 수는 `max_nodes`(최대 32)로 제한하며 부모 인덱스는 항상 자식보다 작다.
pub fn build_ddtree<F>(
    root_token: u32,
    depth_sets: &[DepthCandidateSet],
    compat: F,
    max_nodes: usize,
) -> DdTree
where
    F: Fn(&DdTreeNode, &TreeCandidate, u32) -> f32,
{
    let limit = max_nodes.clamp(1, MAX_TREE_NODES);
    let mut tree = DdTree {
        nodes: vec![DdTreeNode {
            token_id: root_token,
            parent_idx: 0,
            depth: 0,
            ancestor_mask: 1,
        }],
        node_q: vec![1.0],
        node_score: vec![0.0],
    };
    if limit <= 1 {
        return tree;
    }
    let depth_count = depth_sets.len().min(MAX_TREE_DEPTH as usize);
    if depth_count == 0 {
        return tree;
    }

    // 1) 깊이 1~15 Top-1 직선 체인을 먼저 무조건 예약한다.
    let spine_len = (limit - 1)
        .min(DDTREE_SPINE_RESERVED_NODES)
        .min(depth_count);
    for d in 1..=spine_len {
        let cands = &depth_sets[d - 1].candidates;
        let top1 = cands
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.logprob.is_nan() && !c.prob.is_nan() && c.logprob.is_finite())
            .max_by(|a, b| {
                a.1.logprob
                    .total_cmp(&b.1.logprob)
                    .then_with(|| b.0.cmp(&a.0))
            });
        let Some((_, cand)) = top1 else {
            break;
        };
        let parent_idx = tree.nodes.len() - 1;
        let parent = tree.nodes[parent_idx].clone();
        let bonus = compat(&parent, cand, d as u32);
        let bonus = if bonus.is_finite() { bonus } else { 0.0 };
        let mut score = tree.node_score[parent_idx] + cand.logprob + bonus;
        if !score.is_finite() {
            score = tree.node_score[parent_idx] + cand.logprob;
        }
        let idx = tree.nodes.len();
        let ancestor_mask = parent.ancestor_mask | (1u32 << idx);
        tree.nodes.push(DdTreeNode {
            token_id: cand.token_id,
            parent_idx,
            depth: d as u32,
            ancestor_mask,
        });
        tree.node_q.push(cand.prob.max(0.0));
        tree.node_score.push(score);
    }

    // 루트의 상위 5개 후보는 깊은 경로의 점수와 무관하게 확보한다.
    if limit == MAX_TREE_NODES && spine_len == DDTREE_SPINE_RESERVED_NODES {
        let mut front: Vec<_> = depth_sets[0]
            .candidates
            .iter()
            .filter(|c| c.logprob.is_finite() && c.prob.is_finite())
            .collect();
        front.sort_by(|a, b| b.logprob.total_cmp(&a.logprob));
        for cand in front.into_iter().take(5) {
            let score = cand.logprob + compat(&tree.nodes[0], cand, 1);
            if !score.is_finite() || tree.nodes.iter().skip(1).any(|n| {
                n.parent_idx == 0 && n.token_id == cand.token_id
            }) {
                continue;
            }
            let idx = tree.nodes.len();
            tree.nodes.push(DdTreeNode {
                token_id: cand.token_id,
                parent_idx: 0,
                depth: 1,
                ancestor_mask: 1 | (1u32 << idx),
            });
            tree.node_q.push(cand.prob.max(0.0));
            tree.node_score.push(score);
        }
    }

    // 2) 척추 노드(루트 포함)의 모든 자식 후보를 Best-First 힙에 올린다.
    let mut heap = std::collections::BinaryHeap::new();
    let mut serial = 0u64;
    let has_child = |tree: &DdTree, parent_idx: usize, token_id: u32| -> bool {
        tree.nodes
            .iter()
            .enumerate()
            .skip(1)
            .any(|(idx, n)| n.parent_idx == parent_idx && n.token_id == token_id && idx > 0)
    };
    let push_children = |heap: &mut std::collections::BinaryHeap<HeapEntry>,
                             tree: &DdTree,
                             parent_idx: usize,
                             serial: &mut u64| {
        let parent = &tree.nodes[parent_idx];
        let child_depth = parent.depth + 1;
        if child_depth > MAX_TREE_DEPTH {
            return;
        }
        let d = child_depth as usize;
        if d > depth_sets.len() {
            return;
        }
        let parent_score = tree.node_score[parent_idx];
        for cand in &depth_sets[d - 1].candidates {
            if cand.logprob.is_nan() || cand.prob.is_nan() || !cand.logprob.is_finite() {
                continue;
            }
            if has_child(tree, parent_idx, cand.token_id) {
                continue;
            }
            let bonus = compat(parent, cand, child_depth);
            if !bonus.is_finite() {
                continue;
            }
            let score = parent_score + cand.logprob + bonus;
            if !score.is_finite() {
                continue;
            }
            heap.push(HeapEntry {
                parent_idx,
                depth: child_depth,
                token_id: cand.token_id,
                q: cand.prob.max(0.0),
                score,
                serial: *serial,
            });
            *serial += 1;
        }
    };
    for parent_idx in 0..tree.nodes.len() {
        push_children(&mut heap, &tree, parent_idx, &mut serial);
    }

    // 3) 남은 슬롯을 Best-First로 채운다(동점은 얕은 깊이 우선 → 앞단 분기).
    while tree.nodes.len() < limit {
        let Some(entry) = heap.pop() else {
            break;
        };
        if has_child(&tree, entry.parent_idx, entry.token_id) {
            continue;
        }
        let idx = tree.nodes.len();
        let parent_mask = tree.nodes[entry.parent_idx].ancestor_mask;
        tree.nodes.push(DdTreeNode {
            token_id: entry.token_id,
            parent_idx: entry.parent_idx,
            depth: entry.depth,
            ancestor_mask: parent_mask | (1u32 << idx),
        });
        tree.node_q.push(entry.q);
        tree.node_score.push(entry.score);
        push_children(&mut heap, &tree, idx, &mut serial);
    }
    tree
}

/// 트리 검증의 무손실 거절 샘플링 결과.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeSampleResult {
    /// 커밋할 노드 경로(루트 0 포함, 수락된 자식 순서).
    pub path_nodes: Vec<usize>,
    /// 수락된 초안 토큰(루트 제외).
    pub accepted_tokens: Vec<u32>,
    /// 거절/리프에서 타깃 분포로 뽑은 보너스(교정) 토큰.
    pub bonus_token: u32,
}

fn sample_from_probs_f32(probs: &[f32], u: f32) -> u32 {
    let mut cum = 0.0f32;
    let mut last = 0u32;
    let mut found = false;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 && p.is_finite() {
            last = idx as u32;
            found = true;
            cum += p;
            if u < cum {
                return idx as u32;
            }
        }
    }
    if found {
        last
    } else {
        0
    }
}

/// 루트에서 시작해 타깃 분포 `p(x)`와 해당 부모의 자식 후보 분포 `q(x)`로
/// 형제 후보를 거절 샘플링하고 수락된 경로만 반환한다(분포 무손실).
///
/// 각 단계에서 자식 후보의 `q`를 정규화해 제안하고, `min(1, p(x)/q(x))`로
/// 수락한다. 거절 시 `norm(max(0, p - q))` 잔여 분포에서 보너스 토큰을 뽑는다.
/// 따라서 첫 출력 토큰의 주변 분포는 정확히 타깃 `p`와 일치한다.
pub fn sample_tree_rejection<T>(
    tree: &DdTree,
    target_logits: &[T],
    config: &ds_core::SamplerConfig,
    rng: &mut ds_core::SamplerRng,
) -> Option<TreeSampleResult>
where
    T: AsRef<[f32]>,
{
    if !tree.validate() || target_logits.len() < tree.nodes.len() {
        return None;
    }
    let mut path_nodes = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut current = 0usize;
    loop {
        let p = ds_core::filtered_probs_f32(target_logits[current].as_ref(), config);
        if p.is_empty() {
            return None;
        }
        let children: Vec<usize> = (1..tree.nodes.len())
            .filter(|&idx| tree.nodes[idx].parent_idx == current)
            .collect();
        if children.is_empty() {
            let bonus = sample_from_probs_f32(&p, rng.next_f32());
            return Some(TreeSampleResult {
                path_nodes,
                accepted_tokens,
                bonus_token: bonus,
            });
        }
        let q_sum: f32 = children
            .iter()
            .map(|&idx| tree.node_q[idx].max(0.0))
            .sum();
        let uniform = 1.0 / children.len() as f32;
        let q_norm: Vec<f32> = children
            .iter()
            .map(|&idx| {
                if q_sum > 0.0 && q_sum.is_finite() {
                    tree.node_q[idx].max(0.0) / q_sum
                } else {
                    uniform
                }
            })
            .collect();
        // q 제안 분포에서 자식 1개를 뽑는다.
        let mut cum = 0.0f32;
        let u_prop = rng.next_f32();
        let mut pick_pos = children.len() - 1;
        for (pos, &q) in q_norm.iter().enumerate() {
            cum += q;
            if u_prop < cum {
                pick_pos = pos;
                break;
            }
        }
        let child_idx = children[pick_pos];
        let token = tree.nodes[child_idx].token_id as usize;
        let p_child = p.get(token).copied().unwrap_or(0.0).max(0.0);
        let q_child = q_norm[pick_pos].max(1e-30);
        let accept_prob = (p_child / q_child).min(1.0);
        if rng.next_f32() < accept_prob {
            path_nodes.push(child_idx);
            accepted_tokens.push(tree.nodes[child_idx].token_id);
            current = child_idx;
            continue;
        }
        // 거절: 잔여 분포 norm(max(0, p - q))에서 보너스 토큰을 샘플링한다.
        let mut residual = p.clone();
        for (pos, &c_idx) in children.iter().enumerate() {
            let t = tree.nodes[c_idx].token_id as usize;
            if let Some(slot) = residual.get_mut(t) {
                *slot = (*slot - q_norm[pos]).max(0.0);
            }
        }
        let total: f32 = residual.iter().sum();
        let bonus = if total > 0.0 && total.is_finite() {
            for r in &mut residual {
                *r /= total;
            }
            sample_from_probs_f32(&residual, rng.next_f32())
        } else {
            sample_from_probs_f32(&p, rng.next_f32())
        };
        return Some(TreeSampleResult {
            path_nodes,
            accepted_tokens,
            bonus_token: bonus,
        });
    }
}

/// Greedy(타깃 argmax) 트리 검증: 루트에서 자식 토큰이 타깃 argmax와 일치하는
/// 경로를 따라가며, 처음 불일치한 노드의 타깃 argmax를 보너스로 반환한다.
pub fn greedy_tree_result(
    tree: &DdTree,
    target_ids: &[u32],
) -> Option<(Vec<usize>, ds_core::VerifyResult)> {
    if !tree.validate() || target_ids.len() < tree.nodes.len() {
        return None;
    }
    let mut path_nodes = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut current = 0usize;
    loop {
        let next = *target_ids.get(current)?;
        let child = (1..tree.nodes.len()).find(|&idx| {
            tree.nodes[idx].parent_idx == current && tree.nodes[idx].token_id == next
        });
        if let Some(child_idx) = child {
            path_nodes.push(child_idx);
            accepted_tokens.push(next);
            current = child_idx;
            if accepted_tokens.len() > MAX_TREE_DEPTH as usize {
                return None;
            }
        } else {
            let accepted_len = accepted_tokens.len();
            return Some((
                path_nodes,
                ds_core::VerifyResult {
                    accepted_tokens,
                    accepted_len,
                    bonus_token: next,
                },
            ));
        }
    }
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

    #[test]
    fn ddtree_builder_enforces_32_nodes_max_depth_16_masks_and_rope() {
        // 16개 깊이에 후보 2개씩(최대 깊이 16).
        let sets: Vec<DepthCandidateSet> = (0..MAX_TREE_DEPTH)
            .map(|d| DepthCandidateSet {
                candidates: vec![
                    TreeCandidate {
                        token_id: 100 + d * 2,
                        prob: 0.5,
                        logprob: 0.0,
                    },
                    TreeCandidate {
                        token_id: 101 + d * 2,
                        prob: 0.5,
                        logprob: -0.01,
                    },
                ],
            })
            .collect();
        let tree = build_ddtree(7, &sets, |_, _, _| 0.0, MAX_TREE_NODES);
        assert_eq!(tree.nodes.len(), 32);
        assert!(tree.validate());
        assert!(tree.max_depth() <= MAX_TREE_DEPTH);
        assert_eq!(tree.nodes[0].token_id, 7);
        assert_eq!(tree.nodes[0].ancestor_mask, 1);
        for (idx, node) in tree.nodes.iter().enumerate().skip(1) {
            assert!(node.parent_idx < idx);
            assert_eq!(node.depth, tree.nodes[node.parent_idx].depth + 1);
            assert!(node.depth <= MAX_TREE_DEPTH);
            assert_eq!(
                node.ancestor_mask,
                tree.nodes[node.parent_idx].ancestor_mask | (1u32 << idx)
            );
            assert_eq!(node.ancestor_mask & 1, 1);
            assert_eq!(node.ancestor_mask & (1u32 << idx), 1u32 << idx);
        }
        let positions = tree.positions(1000);
        let masks = tree.ancestor_masks();
        for (i, node) in tree.nodes.iter().enumerate() {
            assert_eq!(positions[i], 1000 + node.depth);
            assert_eq!(masks[i], node.ancestor_mask);
        }

        // 고확신 구간: 최상위 후보가 압도적이면 32노드 안에서 깊이 16까지 곧게 뻗는다.
        let confident: Vec<DepthCandidateSet> = (0..MAX_TREE_DEPTH)
            .map(|d| DepthCandidateSet {
                candidates: vec![
                    TreeCandidate {
                        token_id: 10 + d,
                        prob: 0.99,
                        logprob: 0.0,
                    },
                    TreeCandidate {
                        token_id: 200 + d,
                        prob: 0.01,
                        logprob: -10.0,
                    },
                ],
            })
            .collect();
        let deep = build_ddtree(1, &confident, |_, _, _| 0.0, MAX_TREE_NODES);
        assert!(deep.validate());
        assert_eq!(deep.max_depth(), MAX_TREE_DEPTH);
        assert!(deep.nodes.len() >= 17);
        // 깊이 16 체인이 존재한다.
        assert!(deep.nodes.iter().any(|n| n.depth == MAX_TREE_DEPTH));

        // 저확신 구간: 후보 점수가 동일하면 앞단(깊이 1~4)을 넓게 분기한다.
        let uncertain: Vec<DepthCandidateSet> = (0..MAX_TREE_DEPTH)
            .map(|d| DepthCandidateSet {
                candidates: (0..4)
                    .map(|k| TreeCandidate {
                        token_id: 1000 + d * 10 + k,
                        prob: 0.25,
                        logprob: 0.0,
                    })
                    .collect(),
            })
            .collect();
        let wide = build_ddtree(1, &uncertain, |_, _, _| 0.0, MAX_TREE_NODES);
        assert!(wide.validate());
        assert_eq!(wide.nodes.len(), MAX_TREE_NODES);
        // 척추(깊이 1~15 Top-1)는 저확신 구간에서도 무조건 예약된다.
        for depth in 1..=DDTREE_SPINE_RESERVED_NODES as u32 {
            assert!(
                wide.nodes.iter().any(|n| n.depth == depth),
                "척추 깊이 {depth} 누락"
            );
        }
        for depth in 1..=2u32 {
            let count = wide.nodes.iter().filter(|n| n.depth == depth).count();
            assert!(count >= 2, "깊이 {depth} 분기 부족: {count}");
        }
        assert!(wide.max_depth() >= DDTREE_SPINE_RESERVED_NODES as u32);
        // 깊이 16을 넘는 후보 집합은 확장하지 않는다.
        let mut over = sets.clone();
        over.push(DepthCandidateSet {
            candidates: vec![TreeCandidate {
                token_id: 9999,
                prob: 1.0,
                logprob: 100.0,
            }],
        });
        let capped = build_ddtree(7, &over, |_, _, _| 0.0, MAX_TREE_NODES);
        assert!(capped.validate());
        assert!(capped.max_depth() <= MAX_TREE_DEPTH);
    }

    #[test]
    fn ddtree_tree_rejection_is_lossless_and_beats_linear_chain_low_confidence() {
        use ds_core::{filtered_probs_f32, SamplerConfig, SamplerRng};

        // (1) 단일 부모 + 후보 1개 트리에서 첫 출력 토큰 분포가 타깃 p와 일치(무손실).
        let sets = vec![DepthCandidateSet {
            candidates: vec![TreeCandidate {
                token_id: 0,
                prob: 1.0,
                logprob: 0.0,
            }],
        }];
        let tree = build_ddtree(0, &sets, |_, _, _| 0.0, MAX_TREE_NODES);
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 17,
        };
        // 타깃 p = [1/6, 2/6, 3/6].
        let target_logits = vec![
            vec![0.0f32, 2.0f32.ln(), 3.0f32.ln()],
            vec![0.0f32, 0.0f32, 0.0f32],
        ];
        let p = filtered_probs_f32(&target_logits[0], &config);
        let samples = 20_000usize;
        let mut counts = [0usize; 3];
        let mut rng = SamplerRng::from_seed(991);
        for _ in 0..samples {
            let res = sample_tree_rejection(&tree, &target_logits, &config, &mut rng)
                .expect("트리 샘플 결과");
            let token = if let Some(&accepted) = res.accepted_tokens.first() {
                accepted
            } else {
                res.bonus_token
            };
            counts[token as usize] += 1;
        }
        let tol = samples as f64 * 0.03;
        for i in 0..3 {
            let expected = samples as f64 * p[i] as f64;
            assert!(
                (counts[i] as f64 - expected).abs() <= tol,
                "토큰 {i} 분포 왜곡: counts={counts:?}, expected={expected:?}"
            );
        }

        // (2) 저확신 분포에서 분기 트리가 직선 체인보다 기대 수락 길이가 높다.
        let two_tok_logits = |_: usize| vec![0.0f32, 0.0f32];
        // 직선 체인: 깊이 1..=4 각 1후보(q=1).
        let chain_sets: Vec<DepthCandidateSet> = (0..4)
            .map(|_| DepthCandidateSet {
                candidates: vec![TreeCandidate {
                    token_id: 0,
                    prob: 1.0,
                    logprob: 0.0,
                }],
            })
            .collect();
        let chain = build_ddtree(0, &chain_sets, |_, _, _| 0.0, MAX_TREE_NODES);
        // 분기 트리: 깊이 1..=4 이진 트리(1+2+4+8+16=31노드), q=0.5씩.
        let branch_sets: Vec<DepthCandidateSet> = (0..4)
            .map(|_| DepthCandidateSet {
                candidates: vec![
                    TreeCandidate {
                        token_id: 0,
                        prob: 0.5,
                        logprob: 0.0,
                    },
                    TreeCandidate {
                        token_id: 1,
                        prob: 0.5,
                        logprob: 0.0,
                    },
                ],
            })
            .collect();
        let branch = build_ddtree(0, &branch_sets, |_, _, _| 0.0, MAX_TREE_NODES);
        assert!(chain.validate() && branch.validate());
        let trials = 4_000usize;
        let mut chain_total = 0usize;
        let mut branch_total = 0usize;
        let mut rng_chain = SamplerRng::from_seed(123);
        let mut rng_branch = SamplerRng::from_seed(456);
        for _ in 0..trials {
            let chain_logits: Vec<Vec<f32>> =
                (0..chain.nodes.len()).map(two_tok_logits).collect();
            let chain_res = sample_tree_rejection(&chain, &chain_logits, &config, &mut rng_chain)
                .expect("체인 샘플");
            chain_total += chain_res.accepted_tokens.len();
            let branch_logits: Vec<Vec<f32>> = (0..branch.nodes.len())
                .map(|_| two_tok_logits(0))
                .collect();
            let branch_res =
                sample_tree_rejection(&branch, &branch_logits, &config, &mut rng_branch)
                    .expect("분기 샘플");
            branch_total += branch_res.accepted_tokens.len();
        }
        let chain_avg = chain_total as f64 / trials as f64;
        let branch_avg = branch_total as f64 / trials as f64;
        assert!(
            branch_avg > chain_avg + 1.0,
            "저확신 구간 분기 이점 부족: branch={branch_avg:.3}, chain={chain_avg:.3}"
        );
    }

    #[test]
    fn ddtree_env_toggle_defaults_on_and_zero_falls_back_to_chain() {
        assert!(!ddtree_enabled_from(None));
        assert!(ddtree_enabled_from(Some("1")));
        assert!(ddtree_enabled_from(Some("on")));
        assert!(!ddtree_enabled_from(Some("0")));
        assert!(!ddtree_enabled_from(Some("false")));
        assert!(!ddtree_enabled_from(Some("off")));
    }

    #[test]
    fn ddtree_spine_is_reserved_and_extra_slots_fill_front_branches() {
        // 깊이 1~15마다 Top-1과 낮은 후보 4개를 둔다.
        let sets: Vec<DepthCandidateSet> = (0..15usize)
            .map(|d| {
                let mut candidates = vec![TreeCandidate {
                    token_id: 10_000 + d as u32,
                    prob: 0.7,
                    logprob: 0.0,
                }];
                for k in 1..5u32 {
                    candidates.push(TreeCandidate {
                        token_id: 20_000 + d as u32 * 10 + k,
                        prob: 0.1,
                        logprob: -3.0,
                    });
                }
                DepthCandidateSet { candidates }
            })
            .collect();
        let tree = build_ddtree(7, &sets, |_, _, _| 0.0, MAX_TREE_NODES);
        assert!(tree.validate());
        assert_eq!(tree.nodes.len(), MAX_TREE_NODES);
        // 깊이 1..15 척추가 정확히 Top-1 토큰으로 연결되어야 한다.
        let mut parent = 0usize;
        for depth in 1..=15u32 {
            let idx = tree
                .nodes
                .iter()
                .enumerate()
                .find(|(_, n)| n.parent_idx == parent && n.depth == depth)
                .map(|(i, _)| i)
                .unwrap_or_else(|| panic!("척추 깊이 {depth} 누락"));
            assert_eq!(tree.nodes[idx].token_id, 10_000 + (depth - 1));
            // 척추 자식은 부모 인덱스보다 뒤이며 조상 비트마스크가 체인을 포함한다.
            assert!(tree.nodes[idx].ancestor_mask & (1u32 << parent) != 0);
            assert!(tree.nodes[idx].ancestor_mask & (1u32 << idx) != 0);
            parent = idx;
        }
        // 남은 16개 슬롯은 앞단 분기에 우선 배분된다(깊이 1~4에 추가 분기 존재).
        let branch_front = tree
            .nodes
            .iter()
            .skip(16)
            .filter(|n| n.depth <= 4)
            .count();
        assert!(branch_front >= 4, "앞단 분기 배분 부족: {branch_front}");
        let depth1 = tree.nodes.iter().filter(|n| n.depth == 1).count();
        assert_eq!(depth1, 5, "루트의 상위 5개 후보를 모두 보존해야 한다");

        // 깊은 후보가 점수를 독점해도 루트 분기와 척추는 유지한다.
        let biased = build_ddtree(
            7,
            &sets,
            |_, _, depth| if depth > 1 { 10.0 } else { 0.0 },
            MAX_TREE_NODES,
        );
        assert!(biased.validate());
        assert_eq!(&biased.nodes[..16], &tree.nodes[..16]);
        assert_eq!(biased.nodes.iter().filter(|n| n.depth == 1).count(), 5);
    }

    #[test]
    fn ddtree_noncontiguous_path_rope_and_ancestor_masks_are_exact() {
        // 깊이 1~4 이진 트리로 비연속 경로 [0, 2, 7]을 만든다.
        let sets: Vec<DepthCandidateSet> = (0..4)
            .map(|d| DepthCandidateSet {
                candidates: vec![
                    TreeCandidate {
                        token_id: 100 + d,
                        prob: 0.5,
                        logprob: 0.0,
                    },
                    TreeCandidate {
                        token_id: 200 + d,
                        prob: 0.5,
                        logprob: 0.0,
                    },
                ],
            })
            .collect();
        let tree = build_ddtree(7, &sets, |_, _, _| 0.0, MAX_TREE_NODES);
        assert!(tree.validate());
        assert!(tree.nodes.len() > 7);
        let p0 = 4096u32;
        let positions = tree.positions(p0);
        let masks = tree.ancestor_masks();
        let meta = ds_cuda::StepMeta::tree_nodes(
            p0,
            &tree.nodes.iter().map(|n| n.depth).collect::<Vec<_>>(),
            &masks,
        )
        .expect("비연속 트리 메타");
        for (i, node) in tree.nodes.iter().enumerate() {
            assert_eq!(positions[i], p0 + node.depth, "노드 {i} RoPE 위치");
            assert_eq!(meta.pos[i], p0 + node.depth);
            assert_eq!(meta.tree_mask[i], node.ancestor_mask);
        }
        // 비연속 수락 경로 노드 인덱스 [0, 2, 7]의 위치/마스크를 잠근다.
        let path = [0usize, 2, 7];
        for (step, &node_idx) in path.iter().enumerate() {
            assert_eq!(positions[node_idx], p0 + tree.nodes[node_idx].depth);
            assert_eq!(meta.pos[node_idx], p0 + tree.nodes[node_idx].depth);
            assert_eq!(meta.tree_mask[node_idx], tree.nodes[node_idx].ancestor_mask);
            if step > 0 {
                assert_ne!(node_idx, step, "경로 [{step}]가 직선 체인과 달라야 함");
            }
        }
        // 형제 노드는 서로의 마스크에 포함되지 않아야 한다(형제 오염 차단).
        let mut sibling_pair = None;
        for i in 1..tree.nodes.len() {
            for j in (i + 1)..tree.nodes.len() {
                if tree.nodes[i].parent_idx == tree.nodes[j].parent_idx {
                    sibling_pair = Some((i, j));
                    break;
                }
            }
            if sibling_pair.is_some() {
                break;
            }
        }
        let (sib_a, sib_b) = sibling_pair.expect("형제 노드 쌍");
        assert_eq!(masks[sib_a] & (1u32 << sib_b), 0);
        assert_eq!(masks[sib_b] & (1u32 << sib_a), 0);
        // 각 노드의 조상 마스크는 자기와 모든 실제 조상만 포함한다.
        for (idx, node) in tree.nodes.iter().enumerate().skip(1) {
            let parent_mask = masks[node.parent_idx];
            assert_eq!(masks[idx], parent_mask | (1u32 << idx));
            assert_eq!(masks[idx] & 1, 1);
        }
    }

    #[test]
    fn greedy_tree_result_accepts_matching_path_and_returns_bonus() {
        let sets = vec![
            DepthCandidateSet {
                candidates: vec![
                    TreeCandidate {
                        token_id: 5,
                        prob: 0.6,
                        logprob: -0.5,
                    },
                    TreeCandidate {
                        token_id: 6,
                        prob: 0.4,
                        logprob: -0.9,
                    },
                ],
            },
            DepthCandidateSet {
                candidates: vec![TreeCandidate {
                    token_id: 9,
                    prob: 1.0,
                    logprob: 0.0,
                }],
            },
        ];
        let tree = build_ddtree(3, &sets, |_, _, _| 0.0, MAX_TREE_NODES);
        assert!(tree.validate());
        // 각 노드 행의 타깃 argmax: 루트는 5, 노드5는 9, 노드9는 11.
        let mut ids = vec![0u32; tree.nodes.len()];
        let idx5 = tree
            .nodes
            .iter()
            .position(|n| n.depth == 1 && n.token_id == 5)
            .unwrap();
        let idx9 = tree
            .nodes
            .iter()
            .position(|n| n.parent_idx == idx5 && n.token_id == 9)
            .unwrap();
        ids[0] = 5;
        ids[idx5] = 9;
        ids[idx9] = 11;
        let (path, result) = greedy_tree_result(&tree, &ids).expect("greedy 트리 검증");
        assert_eq!(path[0], 0);
        assert_eq!(path.len(), 3);
        assert_eq!(result.accepted_tokens, vec![5, 9]);
        assert_eq!(result.accepted_len, 2);
        assert_eq!(result.bonus_token, 11);
    }

}
