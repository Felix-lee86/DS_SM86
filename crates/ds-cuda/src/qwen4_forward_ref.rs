//! Qwen4-35B-A3B(`qwen4_moe`) CPU FP32 참조 순전파.
//!
//! Muse-Glimmer 경로와 완전히 격리된 신규 모듈이다. [`crate::qwen4_fitq_ref::FitqFileRef`]로 `.fitq`의
//! 텐서를 필요한 순간에만 복원(on-demand)하고, 40층 전체를 아래 블록 단위 함수로 실행한다.
//!
//! # 1차 확정 수식(서버 참조 코드 판독: llama.cpp `qwen4exp.cpp`/`conversion/qwen4exp.py`, fitq `qwen4x.py`,
//! TensorFold `forward_graph.zig`/`qwen4_hc.cu`)
//!
//! - 임베딩: `embed_tokens[id]`를 HC=4 스트림에 **그대로 복제**(스케일 없음) → 잔차 `[4×2048]`.
//! - 모든 RMSNorm 감마는 `(1 + w)`(HC·PLE·Q/K·인덱서 포함). 예외: `linear_attn.norm`은 `w` 그대로. `eps = 1e-6`.
//! - 층 `i` 실행 순서: `[PLE(i)]` → `HC(attn)` → 토큰믹서(GDN/FullAttn) → `combine` → `HC(mlp)` → MoE → `combine`.
//! - PLE는 `layers.1.ple.*`(HF `ple_layer_ids=[2]`는 **1-기반**)이며 **층 1의 HC(attn) 이전**에 잔차에 가산된다.
//! - HC mix: 스트림별 그룹 RMSNorm(`xn`) → `lo = silu(down·xn / hc)` → `gate = up·lo`
//!   → `mixed = mean_s(sigmoid(gate_s) ⊙ xn_s)`, `inject = block_inject · xn`(`[hc]`).
//! - HC combine: `res_s += block_out · 2·sigmoid(inject_s / hc)`.
//! - 최종 `hyper_connection_mixer`는 같은 mix(inject 없음)이며 **별도 final norm 없이** 곧바로 `lm_head`.
//! - GDN: `in_proj_qkv`(8192 = Q2048|K2048|V4096) → 깊이별 인과 conv(k=4)+SiLU → Q/K L2norm, `q *= 1/√128`,
//!   `g = -exp(A_log)·softplus(a+dt_bias)`, `β = sigmoid(b)`; V헤드 `h`는 K헤드 `h/2`(grouped);
//!   상태 `S[v][k]`: `S *= e^g; d=(v - S·k)·β; S += d⊗k; o = S·q`; 출력 `rms(o)·w · sigmoid(z)` → `out_proj`.
//! - FullAttn: `q_proj`는 헤드별 인터리브 `[q(256)|gate(256)]`, `q_norm/k_norm`(`1+w`), 부분 RoPE 64
//!   (neox half-split, θ=1e7; 텍스트는 3축 위치 동일), GQA(16:2), `o = softmax(qk/16)v · sigmoid(gate)` → `o_proj`.
//!   QSA: `n_kv ≤ 예산+비율−1(=2051)`이면 dense와 동일, 초과 시 인덱서 블록 top-k + tail 마스크.
//! - MoE: `softmax(router)` → top-8 → 선택 가중치 합 1 재정규화, `gate_up`=`[gate(512)|up(512)]`,
//!   `silu(gate)·up → down`, 공유전문가는 `sigmoid(shared_expert_gate·x)`로 게이트되어 가산.
//! - KO-Gate: `logits_i += α·U[r,i]·⟨V[r,:], h_final⟩`.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::qwen4_fitq_ref::FitqFileRef;

/// RMSNorm epsilon.
pub const EPS: f32 = 1e-6;

// ───────────────────────────── 기초 수학 ─────────────────────────────

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let n8 = a.len() / 8 * 8;
    let mut i = 0;
    while i < n8 {
        for l in 0..8 {
            acc[l] += a[i + l] * b[i + l];
        }
        i += 8;
    }
    let mut s: f32 = acc.iter().sum();
    while i < a.len() {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

fn n_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(24)
}

/// `y = W·x`, `W`는 `[rows, cols]` 행 우선. 큰 행렬은 스레드로 행을 나눠 계산한다.
pub fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(w.len(), rows * cols, "matvec: W 길이");
    assert_eq!(x.len(), cols, "matvec: x 길이");
    let mut out = vec![0f32; rows];
    let nt = if rows * cols < (1 << 18) { 1 } else { n_threads().min(rows) };
    if nt <= 1 {
        for r in 0..rows {
            out[r] = dot(&w[r * cols..(r + 1) * cols], x);
        }
        return out;
    }
    let chunk = rows.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, oc) in out.chunks_mut(chunk).enumerate() {
            let r0 = ci * chunk;
            s.spawn(move || {
                for (j, o) in oc.iter_mut().enumerate() {
                    let r = r0 + j;
                    *o = dot(&w[r * cols..(r + 1) * cols], x);
                }
            });
        }
    });
    out
}

/// 그룹 RMSNorm: `x`를 `group` 길이 조각으로 나눠 각각 정규화하고 `(1 + gamma)`를 곱한다.
pub fn rms_group_one_plus(x: &[f32], gamma: &[f32], group: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), gamma.len());
    assert_eq!(x.len() % group, 0);
    let mut out = vec![0f32; x.len()];
    for g in 0..x.len() / group {
        let xs = &x[g * group..(g + 1) * group];
        let ss: f32 = xs.iter().map(|v| v * v).sum::<f32>() / group as f32;
        let inv = 1.0 / (ss + eps).sqrt();
        for j in 0..group {
            out[g * group + j] = xs[j] * inv * (1.0 + gamma[g * group + j]);
        }
    }
    out
}

/// 단일 벡터 RMSNorm(`gamma` 길이 = `x` 길이 또는 헤드 길이 반복): `x·rsqrt(mean(x²)+eps)·(1+gamma)`.
pub fn rms_one_plus(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    rms_group_one_plus(x, gamma, x.len(), eps)
}

/// neox half-split 부분 RoPE: 앞 `rot` 차원을 `(i, i+rot/2)` 쌍으로 회전한다.
pub fn rope_neox(x: &mut [f32], rot: usize, pos: usize, theta: f64) {
    let half = rot / 2;
    for i in 0..half {
        let inv = theta.powf(-(2.0 * i as f64) / rot as f64);
        let ang = pos as f64 * inv;
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

// ───────────────────────────── Hyper-Connection ─────────────────────────────

/// HC 모듈 차원.
#[derive(Clone, Copy, Debug)]
pub struct HcDims {
    pub d: usize,
    pub hc: usize,
    pub lr: usize,
}

impl HcDims {
    pub const QWEN4: HcDims = HcDims { d: 2048, hc: 4, lr: 256 };
    pub fn wide(&self) -> usize {
        self.d * self.hc
    }
}

/// HC 모듈 가중치(원본 기저 fp32).
pub struct HcWeights {
    /// `hc_norm.weight` 원본 감마(`[hc·d]`, 실제 곱은 `1+w`).
    pub norm: Arc<Vec<f32>>,
    /// `input_mix_weight_down` `[lr, hc·d]`.
    pub down: Arc<Vec<f32>>,
    /// `input_mix_weight_up` `[hc·d, lr]`.
    pub up: Arc<Vec<f32>>,
    /// `block_inject_weight` `[hc, hc·d]`(최종 믹서는 `None`).
    pub inject: Option<Arc<Vec<f32>>>,
}

/// HC mix 결과.
pub struct HcMixOut {
    /// 토큰믹서/FFN 입력 `[d]`.
    pub mixed: Vec<f32>,
    /// `block_inject · xn` `[hc]`(최종 믹서는 빈 벡터).
    pub inject: Vec<f32>,
}

/// HC 입력 믹스: 그룹 RMSNorm → 저랭크 게이트 → 스트림 평균.
pub fn qwen4_hc_mix(dims: &HcDims, res: &[f32], w: &HcWeights) -> HcMixOut {
    let (d, hc, lr) = (dims.d, dims.hc, dims.lr);
    let wide = dims.wide();
    assert_eq!(res.len(), wide);
    let xn = rms_group_one_plus(res, &w.norm, d, EPS);
    let mut lo = matvec(&w.down, lr, wide, &xn);
    for v in lo.iter_mut() {
        *v = silu(*v / hc as f32);
    }
    let gate = matvec(&w.up, wide, lr, &lo);
    let mut mixed = vec![0f32; d];
    for s in 0..hc {
        for j in 0..d {
            mixed[j] += sigmoid(gate[s * d + j]) * xn[s * d + j];
        }
    }
    for v in mixed.iter_mut() {
        *v /= hc as f32;
    }
    let inject = match &w.inject {
        Some(inj) => matvec(inj, hc, wide, &xn),
        None => Vec::new(),
    };
    HcMixOut { mixed, inject }
}

/// HC 합류: 모든 스트림에 블록 출력을 스트림별 가중 `2·sigmoid(inject/hc)`로 더한다.
pub fn qwen4_hc_combine(dims: &HcDims, res: &mut [f32], block_out: &[f32], inject: &[f32]) {
    let (d, hc) = (dims.d, dims.hc);
    assert_eq!(res.len(), dims.wide());
    assert_eq!(block_out.len(), d);
    assert_eq!(inject.len(), hc);
    for s in 0..hc {
        let w = 2.0 * sigmoid(inject[s] / hc as f32);
        for j in 0..d {
            res[s * d + j] += block_out[j] * w;
        }
    }
}

// ───────────────────────────── PLE ─────────────────────────────

/// PLE 모듈 차원.
#[derive(Clone, Copy, Debug)]
pub struct PleDims {
    pub d: usize,
    pub hc: usize,
    /// n-gram 임베딩 한 행의 차원(헤드 수 × 이 값 = key/value 입력 차원).
    pub row_dim: usize,
    pub heads: usize,
    pub conv_k: usize,
    pub dilation: usize,
}

impl PleDims {
    pub const QWEN4: PleDims = PleDims { d: 2048, hc: 4, row_dim: 128, heads: 16, conv_k: 4, dilation: 3 };
}

/// PLE 가중치(원본 기저 fp32).
pub struct PleWeights {
    pub key: Arc<Vec<f32>>,   // [hc·d, heads·row_dim]
    pub value: Arc<Vec<f32>>, // [d, heads·row_dim]
    pub norm_key: Arc<Vec<f32>>,
    pub norm_query: Arc<Vec<f32>>,
    pub norm_conv: Arc<Vec<f32>>,
    pub conv: Arc<Vec<f32>>, // [hc·d, conv_k]
}

/// PLE 순전파 1토큰. `res`(잔차 `[hc·d]`)에 `gated + silu(conv)`를 가산하고, 정규화된 게이트값을
/// `norm_hist`에 누적한다(깊이별 확장 conv의 과거 입력).
pub fn qwen4_ple_forward(
    dims: &PleDims,
    res: &mut [f32],
    emb: &[f32],
    w: &PleWeights,
    norm_hist: &mut Vec<Vec<f32>>,
) {
    let (d, hc) = (dims.d, dims.hc);
    let wide = d * hc;
    let in_dim = dims.heads * dims.row_dim;
    assert_eq!(res.len(), wide);
    assert_eq!(emb.len(), in_dim);
    let key = matvec(&w.key, wide, in_dim, emb);
    let value = matvec(&w.value, d, in_dim, emb);
    let key = rms_group_one_plus(&key, &w.norm_key, d, EPS);
    let query = rms_group_one_plus(res, &w.norm_query, d, EPS);

    let mut gated = vec![0f32; wide];
    for s in 0..hc {
        let sc: f32 = dot(&key[s * d..(s + 1) * d], &query[s * d..(s + 1) * d]) / (d as f32).sqrt();
        let mag = sc.abs().max(1e-6).sqrt();
        let signed = if sc > 0.0 {
            mag
        } else if sc < 0.0 {
            -mag
        } else {
            0.0
        };
        let gate = sigmoid(signed);
        for j in 0..d {
            gated[s * d + j] = value[j] * gate;
        }
    }
    let normed = rms_group_one_plus(&gated, &w.norm_conv, d, EPS);
    norm_hist.push(normed);
    let t = norm_hist.len() - 1;
    for c in 0..wide {
        let mut acc = 0f32;
        for k in 0..dims.conv_k {
            let back = (dims.conv_k - 1 - k) * dims.dilation;
            if t >= back {
                acc += w.conv[c * dims.conv_k + k] * norm_hist[t - back][c];
            }
        }
        res[c] += gated[c] + silu(acc);
    }
}

/// PLE n-gram 해시 상수.
#[derive(Clone, Debug)]
pub struct PleHash {
    pub eos: i64,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub multipliers: Vec<i64>,
    pub offsets: Vec<i64>,
    pub vocab_sizes: Vec<i64>,
}

/// 위치 `p`의 n-gram 해시 행 번호 `[(ngram-1)·heads_per_ngram]`개를 계산한다.
///
/// 시퀀스 앞 이전 토큰과 EOS 이전 토큰은 EOS로 취급한다(자기 자신의 EOS는 자르지 않음).
pub fn qwen4_ple_rows(h: &PleHash, tokens: &[u32], p: usize) -> Vec<usize> {
    let n = h.ngram;
    let mut ctx = vec![h.eos; n];
    ctx[0] = tokens[p] as i64;
    let mut cut = false;
    for s in 1..n {
        let t: i64 = if cut || p < s { -1 } else { tokens[p - s] as i64 };
        cut = cut || t < 0 || t == h.eos;
        ctx[s] = if cut { h.eos } else { t };
    }
    let mut rows = Vec::with_capacity((n - 1) * h.heads_per_ngram);
    for g in 2..=n {
        let mut mixed = (ctx[0] as u64).wrapping_mul(h.multipliers[0] as u64);
        for j in 1..g {
            mixed ^= (ctx[j] as u64).wrapping_mul(h.multipliers[j] as u64);
        }
        let base = (g - 2) * h.heads_per_ngram;
        for k in 0..h.heads_per_ngram {
            let hi = base + k;
            rows.push((mixed % h.vocab_sizes[hi] as u64 + h.offsets[hi] as u64) as usize);
        }
    }
    rows
}

// ───────────────────────────── GDN (Gated DeltaNet) ─────────────────────────────

/// GDN 차원.
#[derive(Clone, Copy, Debug)]
pub struct GdnDims {
    pub d: usize,
    pub nk: usize,
    pub nv: usize,
    pub dk: usize,
    pub dv: usize,
    pub conv_k: usize,
}

impl GdnDims {
    pub const QWEN4: GdnDims = GdnDims { d: 2048, nk: 16, nv: 32, dk: 128, dv: 128, conv_k: 4 };
    pub fn qkv_dim(&self) -> usize {
        2 * self.nk * self.dk + self.nv * self.dv
    }
}

pub struct GdnWeights {
    pub qkv: Arc<Vec<f32>>,
    pub z: Arc<Vec<f32>>,
    pub a: Arc<Vec<f32>>,
    pub b: Arc<Vec<f32>>,
    pub conv: Arc<Vec<f32>>, // [qkv_dim, conv_k]
    pub a_log: Arc<Vec<f32>>,
    pub dt_bias: Arc<Vec<f32>>,
    pub norm: Arc<Vec<f32>>, // [dv] (plain, not 1+w)
    pub out: Arc<Vec<f32>>,
}

/// GDN 재귀 상태.
#[derive(Clone)]
pub struct GdnState {
    /// 최근 `conv_k-1`개 conv 입력(오래된 것 먼저), 각 `[qkv_dim]`.
    pub conv: VecDeque<Vec<f32>>,
    /// `S[h][v][k]`.
    pub s: Vec<f32>,
}

impl GdnState {
    pub fn new(dims: &GdnDims) -> Self {
        Self { conv: VecDeque::new(), s: vec![0f32; dims.nv * dims.dv * dims.dk] }
    }
}

fn l2_norm_head(x: &mut [f32]) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss + EPS).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// GDN 1토큰 스텝. 반환은 `out_proj` 출력 `[d]`.
pub fn qwen4_gdn_step(dims: &GdnDims, x: &[f32], w: &GdnWeights, st: &mut GdnState) -> Vec<f32> {
    let (nk, nv, dk, dv, kk) = (dims.nk, dims.nv, dims.dk, dims.dv, dims.conv_k);
    let qkv_dim = dims.qkv_dim();
    let qkv = matvec(&w.qkv, qkv_dim, dims.d, x);
    let z = matvec(&w.z, nv * dv, dims.d, x);
    let a = matvec(&w.a, nv, dims.d, x);
    let b = matvec(&w.b, nv, dims.d, x);

    // 깊이별 인과 conv + SiLU: 탭 k는 (kk-1-k) 토큰 전 입력.
    let mut conv_out = vec![0f32; qkv_dim];
    for c in 0..qkv_dim {
        let mut acc = 0f32;
        for k in 0..kk {
            let back = kk - 1 - k;
            let v = if back == 0 {
                qkv[c]
            } else if back <= st.conv.len() {
                st.conv[st.conv.len() - back][c]
            } else {
                0.0
            };
            acc += w.conv[c * kk + k] * v;
        }
        conv_out[c] = silu(acc);
    }
    st.conv.push_back(qkv);
    while st.conv.len() > kk - 1 {
        st.conv.pop_front();
    }

    let (q_all, rest) = conv_out.split_at_mut(nk * dk);
    let (k_all, v_all) = rest.split_at_mut(nk * dk);
    for h in 0..nk {
        l2_norm_head(&mut q_all[h * dk..(h + 1) * dk]);
        l2_norm_head(&mut k_all[h * dk..(h + 1) * dk]);
    }
    let qscale = 1.0 / (dk as f32).sqrt();
    for v in q_all.iter_mut() {
        *v *= qscale;
    }

    let rep = nv / nk;
    let mut o = vec![0f32; nv * dv];
    for h in 0..nv {
        let kh = h / rep; // grouped(repeat_interleave)
        let qh = &q_all[kh * dk..(kh + 1) * dk];
        let kh_v = &k_all[kh * dk..(kh + 1) * dk];
        let vh = &v_all[h * dv..(h + 1) * dv];
        let beta = sigmoid(b[h]);
        let g = -(w.a_log[h].exp()) * softplus(a[h] + w.dt_bias[h]);
        let decay = g.exp();
        let s = &mut st.s[h * dv * dk..(h + 1) * dv * dk];
        for vi in 0..dv {
            let row = &mut s[vi * dk..(vi + 1) * dk];
            for r in row.iter_mut() {
                *r *= decay;
            }
            let kv = dot(row, kh_v);
            let d = (vh[vi] - kv) * beta;
            for (r, kj) in row.iter_mut().zip(kh_v) {
                *r += d * kj;
            }
            o[h * dv + vi] = dot(row, qh);
        }
    }

    // 게이트 RMSNorm(감마 plain) × sigmoid(z)
    let mut gated = vec![0f32; nv * dv];
    for h in 0..nv {
        let os = &o[h * dv..(h + 1) * dv];
        let ss: f32 = os.iter().map(|v| v * v).sum::<f32>() / dv as f32;
        let inv = 1.0 / (ss + EPS).sqrt();
        for j in 0..dv {
            gated[h * dv + j] = os[j] * inv * w.norm[j] * sigmoid(z[h * dv + j]);
        }
    }
    matvec(&w.out, dims.d, nv * dv, &gated)
}

// ───────────────────────────── Full Attention + QSA ─────────────────────────────

/// 인덱서(QSA) 차원.
#[derive(Clone, Copy, Debug)]
pub struct IdxDims {
    pub heads: usize,
    pub hd: usize,
    pub ratio: usize,
    /// 토큰 예산(블록 top-k = `budget / ratio`).
    pub budget: usize,
}

/// FullAttn 차원.
#[derive(Clone, Copy, Debug)]
pub struct AttnDims {
    pub d: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hd: usize,
    pub rot: usize,
    pub theta: f64,
    pub idx: IdxDims,
}

impl AttnDims {
    pub const QWEN4: AttnDims = AttnDims {
        d: 2048,
        heads: 16,
        kv_heads: 2,
        hd: 256,
        rot: 64,
        theta: 1.0e7,
        idx: IdxDims { heads: 4, hd: 128, ratio: 4, budget: 2048 },
    };
}

pub struct AttnWeights {
    pub q: Arc<Vec<f32>>, // [heads·hd·2, d]
    pub k: Arc<Vec<f32>>, // [kv·hd, d]
    pub v: Arc<Vec<f32>>,
    pub o: Arc<Vec<f32>>, // [d, heads·hd]
    pub q_norm: Arc<Vec<f32>>,
    pub k_norm: Arc<Vec<f32>>,
    /// 인덱서 `index_qk_proj [(heads+1)·hd, d]`, `q_layernorm`, `k_layernorm`.
    pub idx_qk: Arc<Vec<f32>>,
    pub idx_qn: Arc<Vec<f32>>,
    pub idx_kn: Arc<Vec<f32>>,
}

/// 층별 KV 캐시.
#[derive(Default, Clone)]
pub struct KvLayer {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    /// 인덱서 원시 키(풀링 전) `[hd]`.
    pub idx_k: Vec<Vec<f32>>,
}

/// QSA 블록 점수: `Σ_h relu(q_h · k_blk) / √hd`.
pub fn qwen4_qsa_score_blocks(q_heads: &[f32], heads: usize, hd: usize, blocks: &[Vec<f32>]) -> Vec<f32> {
    assert_eq!(q_heads.len(), heads * hd);
    let inv = 1.0 / (hd as f32).sqrt();
    blocks
        .iter()
        .map(|kb| {
            let mut s = 0f32;
            for h in 0..heads {
                s += dot(&q_heads[h * hd..(h + 1) * hd], kb).max(0.0);
            }
            s * inv
        })
        .collect()
}

/// QSA 토큰 선택 마스크: 가시 블록(`< (qi+1)/ratio`) 중 점수 상위 `topk` 블록 + 불완전 꼬리 토큰.
/// 반환 길이는 `qi+1`(키 개수)이며 `true`인 키만 어텐션에 참여한다.
pub fn qwen4_qsa_select(scores: &[f32], qi: usize, ratio: usize, topk: usize) -> Vec<bool> {
    let nvis = ((qi + 1) / ratio).min(scores.len());
    let mut order: Vec<usize> = (0..nvis).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    order.truncate(topk);
    let mut mask = vec![false; qi + 1];
    for b in order {
        for t in b * ratio..(b + 1) * ratio {
            mask[t] = true;
        }
    }
    for t in nvis * ratio..=qi {
        mask[t] = true;
    }
    mask
}

/// FullAttn 1토큰 스텝(KV 캐시 갱신 포함). 반환은 `o_proj` 출력 `[d]`.
pub fn qwen4_full_attn_step(
    dims: &AttnDims,
    x: &[f32],
    w: &AttnWeights,
    pos: usize,
    kv: &mut KvLayer,
) -> Vec<f32> {
    let attn = qwen4_full_attn_core(dims, x, w, pos, kv);
    matvec(&w.o, dims.d, dims.heads * dims.hd, &attn)
}

/// FullAttn 1토큰 스텝에서 `o_proj` 직전 값(`softmax(qk)v · sigmoid(gate)`, `[heads·hd]`)을 돌려준다(GPU 대조용).
pub fn qwen4_full_attn_core(
    dims: &AttnDims,
    x: &[f32],
    w: &AttnWeights,
    pos: usize,
    kv: &mut KvLayer,
) -> Vec<f32> {
    let (heads, kvh, hd) = (dims.heads, dims.kv_heads, dims.hd);
    let qfull = matvec(&w.q, heads * hd * 2, dims.d, x);
    let mut kcur = matvec(&w.k, kvh * hd, dims.d, x);
    let vcur = matvec(&w.v, kvh * hd, dims.d, x);

    let mut q = vec![0f32; heads * hd];
    let mut gate = vec![0f32; heads * hd];
    for h in 0..heads {
        let src = &qfull[h * hd * 2..(h + 1) * hd * 2];
        let qn = rms_one_plus(&src[..hd], &w.q_norm, EPS);
        q[h * hd..(h + 1) * hd].copy_from_slice(&qn);
        gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
        rope_neox(&mut q[h * hd..(h + 1) * hd], dims.rot, pos, dims.theta);
    }
    for h in 0..kvh {
        let kn = rms_one_plus(&kcur[h * hd..(h + 1) * hd], &w.k_norm, EPS);
        kcur[h * hd..(h + 1) * hd].copy_from_slice(&kn);
        rope_neox(&mut kcur[h * hd..(h + 1) * hd], dims.rot, pos, dims.theta);
    }

    // 인덱서 원시 키 저장(QSA용) + 필요 시 마스크 계산.
    let ix = dims.idx;
    let idx_proj = matvec(&w.idx_qk, (ix.heads + 1) * ix.hd, dims.d, x);
    kv.idx_k.push(idx_proj[ix.heads * ix.hd..].to_vec());
    kv.k.push(kcur);
    kv.v.push(vcur);
    let n_kv = kv.k.len();
    let qi = n_kv - 1;

    let mask: Option<Vec<bool>> = if n_kv > ix.budget + ix.ratio - 1 {
        let nvis = (qi + 1) / ix.ratio;
        let mut q_idx = vec![0f32; ix.heads * ix.hd];
        for h in 0..ix.heads {
            let qn = rms_one_plus(&idx_proj[h * ix.hd..(h + 1) * ix.hd], &w.idx_qn, EPS);
            q_idx[h * ix.hd..(h + 1) * ix.hd].copy_from_slice(&qn);
            rope_neox(&mut q_idx[h * ix.hd..(h + 1) * ix.hd], dims.rot, pos, dims.theta);
        }
        let mut blocks = Vec::with_capacity(nvis);
        for b in 0..nvis {
            let mut mean = vec![0f32; ix.hd];
            for t in b * ix.ratio..(b + 1) * ix.ratio {
                for (m, v) in mean.iter_mut().zip(&kv.idx_k[t]) {
                    *m += v;
                }
            }
            for m in mean.iter_mut() {
                *m /= ix.ratio as f32;
            }
            let mut kn = rms_one_plus(&mean, &w.idx_kn, EPS);
            rope_neox(&mut kn, dims.rot, b * ix.ratio, dims.theta);
            blocks.push(kn);
        }
        let scores = qwen4_qsa_score_blocks(&q_idx, ix.heads, ix.hd, &blocks);
        Some(qwen4_qsa_select(&scores, qi, ix.ratio, ix.budget / ix.ratio))
    } else {
        None
    };

    let scale = 1.0 / (hd as f32).sqrt();
    let rep = heads / kvh;
    let mut attn = vec![0f32; heads * hd];
    for h in 0..heads {
        let kh = h / rep;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![f32::NEG_INFINITY; n_kv];
        for t in 0..n_kv {
            if mask.as_ref().map_or(true, |m| m[t]) {
                scores[t] = dot(qh, &kv.k[t][kh * hd..(kh + 1) * hd]) * scale;
            }
        }
        let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for s in scores.iter_mut() {
            *s = if s.is_finite() { (*s - mx).exp() } else { 0.0 };
            sum += *s;
        }
        let out = &mut attn[h * hd..(h + 1) * hd];
        for t in 0..n_kv {
            let p = scores[t] / sum;
            if p != 0.0 {
                for (o, v) in out.iter_mut().zip(&kv.v[t][kh * hd..(kh + 1) * hd]) {
                    *o += p * v;
                }
            }
        }
    }
    for i in 0..heads * hd {
        attn[i] *= sigmoid(gate[i]);
    }
    attn
}

// ───────────────────────────── MoE ─────────────────────────────

/// 라우터: `softmax(logits)` → top-k → 선택 가중치 합 1 재정규화. 반환 `(전문가 인덱스, 가중치)`.
pub fn qwen4_route_topk(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
    let sum: f32 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= sum;
    }
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(k);
    let s: f32 = idx.iter().map(|&i| p[i]).sum::<f32>().max(6.103_515_6e-5);
    let w = idx.iter().map(|&i| p[i] / s).collect();
    (idx, w)
}

/// 전문가 1개 가중치(원본 기저).
pub struct ExpertW {
    pub gate_up: Arc<Vec<f32>>, // [2·inter, d]
    pub down: Arc<Vec<f32>>,    // [d, inter]
}

/// SwiGLU FFN 1개: `down(silu(gate)·up)`; `gate_up`은 `[gate(inter)|up(inter)]` 연결.
pub fn swiglu_gate_up(gate_up: &[f32], down: &[f32], d: usize, inter: usize, x: &[f32]) -> Vec<f32> {
    let gu = matvec(gate_up, 2 * inter, d, x);
    let h: Vec<f32> = (0..inter).map(|i| silu(gu[i]) * gu[inter + i]).collect();
    matvec(down, d, inter, &h)
}

/// 공유 전문가(분리형 gate/up/down)와 게이트 가중치.
pub struct SharedW {
    pub gate: Arc<Vec<f32>>, // [inter, d]
    pub up: Arc<Vec<f32>>,
    pub down: Arc<Vec<f32>>, // [d, inter]
    pub gate_w: Arc<Vec<f32>>, // [1, d]
}

/// MoE 1토큰 스텝(라우팅된 전문가 가중합 + 게이트된 공유 전문가).
pub fn qwen4_moe_step(
    d: usize,
    inter: usize,
    x: &[f32],
    router: &[f32],
    n_experts: usize,
    topk: usize,
    shared: &SharedW,
    expert: &mut dyn FnMut(usize) -> ExpertW,
) -> Vec<f32> {
    let logits = matvec(router, n_experts, d, x);
    let (ids, wts) = qwen4_route_topk(&logits, topk);
    let mut out = vec![0f32; d];
    for (e, wt) in ids.iter().zip(&wts) {
        let ew = expert(*e);
        let y = swiglu_gate_up(&ew.gate_up, &ew.down, d, inter, x);
        for (o, v) in out.iter_mut().zip(&y) {
            *o += wt * v;
        }
    }
    let g = matvec(&shared.gate, inter, d, x);
    let u = matvec(&shared.up, inter, d, x);
    let h: Vec<f32> = (0..inter).map(|i| silu(g[i]) * u[i]).collect();
    let sy = matvec(&shared.down, d, inter, &h);
    let sg = sigmoid(dot(&shared.gate_w, x));
    for (o, v) in out.iter_mut().zip(&sy) {
        *o += sg * v;
    }
    out
}

// ───────────────────────────── KO-Gate ─────────────────────────────

/// KO-Gate rank-r 차분(`DSKG0001`).
pub struct KoGate {
    pub rank: usize,
    pub vocab: usize,
    pub hidden: usize,
    pub alpha_default: f32,
    pub v: Vec<f32>, // [rank·hidden]
    pub u: Vec<f32>, // [rank·vocab]
}

impl KoGate {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 24 || &bytes[..8] != b"DSKG0001" {
            return Err("KO-Gate 매직 불일치".to_string());
        }
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let (rank, vocab, hidden) = (rd(8), rd(12), rd(16));
        let alpha_default = f32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let nv = rank * hidden;
        let nu = rank * vocab;
        if bytes.len() != 24 + 4 * (nv + nu) {
            return Err(format!("KO-Gate 길이 {} != {}", bytes.len(), 24 + 4 * (nv + nu)));
        }
        let f = |o: usize, n: usize| -> Vec<f32> {
            bytes[o..o + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        Ok(Self { rank, vocab, hidden, alpha_default, v: f(24, nv), u: f(24 + 4 * nv, nu) })
    }

    /// `logits_i += alpha · Σ_r U[r,i] · ⟨V[r,:], h⟩`.
    pub fn apply(&self, logits: &mut [f32], h: &[f32], alpha: f32) {
        assert_eq!(logits.len(), self.vocab);
        assert_eq!(h.len(), self.hidden);
        for r in 0..self.rank {
            let c = alpha * dot(&self.v[r * self.hidden..(r + 1) * self.hidden], h);
            let u = &self.u[r * self.vocab..(r + 1) * self.vocab];
            for (l, uu) in logits.iter_mut().zip(u) {
                *l += c * uu;
            }
        }
    }
}

// ───────────────────────────── 모델(on-demand 가중치) ─────────────────────────────

struct WeightCache {
    map: HashMap<String, Arc<Vec<f32>>>,
    order: VecDeque<String>,
    bytes: usize,
    budget: usize,
}

/// Qwen4 40층 참조 모델. `.fitq` 텐서를 이름 단위로 복원하고 예산 내에서 캐시한다.
pub struct Qwen4Ref {
    file: FitqFileRef,
    cache: Mutex<WeightCache>,
    ple_hash: PleHash,
    ple_rows_per_shard: usize,
    pub n_layers: usize,
    pub ple_layer: usize,
    pub layer_is_full: Vec<bool>,
}

/// 층별 상태 묶음.
#[derive(Clone)]
pub struct Qwen4State {
    pub tokens: Vec<u32>,
    pub gdn: Vec<Option<GdnState>>,
    pub kv: Vec<KvLayer>,
    pub ple_hist: Vec<Vec<f32>>,
}

impl Qwen4State {
    pub fn new(n_layers: usize) -> Self {
        Self {
            tokens: Vec::new(),
            gdn: (0..n_layers).map(|_| None).collect(),
            kv: vec![KvLayer::default(); n_layers],
            ple_hist: Vec::new(),
        }
    }
}

const P: &str = "model.language_model.";

impl Qwen4Ref {
    /// `.fitq`를 열고 PLE 해시 상수를 읽는다. `cache_gib`는 복원 가중치 캐시 예산(GiB).
    pub fn open(path: &str, cache_gib: f64) -> Result<Self, String> {
        let file = FitqFileRef::open(path)?;
        let n_layers = 40usize;
        let ple_layer = 1usize;
        let base = format!("{P}layers.{ple_layer}.ple.ple_embedding.");
        let multipliers = file.read_exact_i64(&format!("{base}layer_multipliers"))?;
        let offsets = file.read_exact_i64(&format!("{base}ngram_heads_offsets"))?;
        let vocab_sizes = file.read_exact_i64(&format!("{base}ngram_heads_vocab_sizes"))?;
        let shard0 = file.tensor(&format!("{base}ngram_embedding.shard_0.weight"))?;
        let rows = shard0
            .get("shape")
            .and_then(|s| s.get(0))
            .and_then(|v| v.as_u64())
            .ok_or("PLE shard_0 shape 오류")? as usize;
        let ple_hash = PleHash {
            eos: 248044,
            ngram: 3,
            heads_per_ngram: 8,
            multipliers,
            offsets,
            vocab_sizes,
        };
        let layer_is_full = (0..n_layers).map(|i| (i + 1) % 4 == 0).collect();
        Ok(Self {
            file,
            cache: Mutex::new(WeightCache {
                map: HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
                budget: (cache_gib * (1u64 << 30) as f64) as usize,
            }),
            ple_hash,
            ple_rows_per_shard: rows,
            n_layers,
            ple_layer,
            layer_is_full,
        })
    }

    pub fn file(&self) -> &FitqFileRef {
        &self.file
    }

    /// 텐서를 복원(캐시 우선). 이름은 전체 이름.
    pub fn w(&self, name: &str) -> Result<Arc<Vec<f32>>, String> {
        if let Some(v) = self.cache.lock().unwrap().map.get(name) {
            return Ok(v.clone());
        }
        let (_, data) = self.file.decode_tensor_weight(name)?;
        let arc = Arc::new(data);
        let mut c = self.cache.lock().unwrap();
        if !c.map.contains_key(name) {
            let sz = arc.len() * 4;
            while c.bytes + sz > c.budget {
                match c.order.pop_front() {
                    Some(old) => {
                        if let Some(v) = c.map.remove(&old) {
                            c.bytes -= v.len() * 4;
                        }
                    }
                    None => break,
                }
            }
            c.bytes += sz;
            c.order.push_back(name.to_string());
            c.map.insert(name.to_string(), arc.clone());
        }
        Ok(arc)
    }

    /// 여러 텐서를 스레드로 병렬 복원해 캐시에 채운다.
    pub fn prefetch(&self, names: &[String]) -> Result<(), String> {
        let missing: Vec<&String> = {
            let c = self.cache.lock().unwrap();
            names.iter().filter(|n| !c.map.contains_key(n.as_str())).collect()
        };
        if missing.is_empty() {
            return Ok(());
        }
        let nt = n_threads().min(missing.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let err: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            for _ in 0..nt {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if i >= missing.len() {
                        break;
                    }
                    if let Err(e) = self.w(missing[i]) {
                        *err.lock().unwrap() = Some(e);
                    }
                });
            }
        });
        match err.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn lp(l: usize) -> String {
        format!("{P}layers.{l}.")
    }

    fn hc_weights(&self, l: usize, kind: &str) -> Result<HcWeights, String> {
        let p = format!("{}{kind}_hyper_connection.", Self::lp(l));
        Ok(HcWeights {
            norm: self.w(&format!("{p}hc_norm.weight"))?,
            down: self.w(&format!("{p}input_mix_weight_down.weight"))?,
            up: self.w(&format!("{p}input_mix_weight_up.weight"))?,
            inject: Some(self.w(&format!("{p}block_inject_weight.weight"))?),
        })
    }

    fn final_mixer(&self) -> Result<HcWeights, String> {
        let p = format!("{P}hyper_connection_mixer.");
        Ok(HcWeights {
            norm: self.w(&format!("{p}hc_norm.weight"))?,
            down: self.w(&format!("{p}input_mix_weight_down.weight"))?,
            up: self.w(&format!("{p}input_mix_weight_up.weight"))?,
            inject: None,
        })
    }

    fn ple_weights(&self, l: usize) -> Result<PleWeights, String> {
        let p = format!("{}ple.", Self::lp(l));
        Ok(PleWeights {
            key: self.w(&format!("{p}key_proj.weight"))?,
            value: self.w(&format!("{p}value_proj.weight"))?,
            norm_key: self.w(&format!("{p}norm_key.weight"))?,
            norm_query: self.w(&format!("{p}norm_query.weight"))?,
            norm_conv: self.w(&format!("{p}norm_conv.weight"))?,
            conv: self.w(&format!("{p}conv1d.weight"))?,
        })
    }

    fn gdn_weights(&self, l: usize) -> Result<GdnWeights, String> {
        let p = format!("{}linear_attn.", Self::lp(l));
        Ok(GdnWeights {
            qkv: self.w(&format!("{p}in_proj_qkv.weight"))?,
            z: self.w(&format!("{p}in_proj_z.weight"))?,
            a: self.w(&format!("{p}in_proj_a.weight"))?,
            b: self.w(&format!("{p}in_proj_b.weight"))?,
            conv: self.w(&format!("{p}conv1d.weight"))?,
            a_log: self.w(&format!("{p}A_log"))?,
            dt_bias: self.w(&format!("{p}dt_bias"))?,
            norm: self.w(&format!("{p}norm.weight"))?,
            out: self.w(&format!("{p}out_proj.weight"))?,
        })
    }

    pub fn attn_weights(&self, l: usize) -> Result<AttnWeights, String> {
        let p = format!("{}self_attn.", Self::lp(l));
        Ok(AttnWeights {
            q: self.w(&format!("{p}q_proj.weight"))?,
            k: self.w(&format!("{p}k_proj.weight"))?,
            v: self.w(&format!("{p}v_proj.weight"))?,
            o: self.w(&format!("{p}o_proj.weight"))?,
            q_norm: self.w(&format!("{p}q_norm.weight"))?,
            k_norm: self.w(&format!("{p}k_norm.weight"))?,
            idx_qk: self.w(&format!("{p}indexer.index_qk_proj.weight"))?,
            idx_qn: self.w(&format!("{p}indexer.q_layernorm.weight"))?,
            idx_kn: self.w(&format!("{p}indexer.k_layernorm.weight"))?,
        })
    }

    fn expert_w(&self, l: usize, e: usize) -> Result<ExpertW, String> {
        let p = format!("{}mlp.experts.{e}.", Self::lp(l));
        Ok(ExpertW { gate_up: self.w(&format!("{p}gate_up"))?, down: self.w(&format!("{p}down"))? })
    }

    fn shared_w(&self, l: usize) -> Result<SharedW, String> {
        let p = format!("{}mlp.", Self::lp(l));
        Ok(SharedW {
            gate: self.w(&format!("{p}shared_expert.gate_proj.weight"))?,
            up: self.w(&format!("{p}shared_expert.up_proj.weight"))?,
            down: self.w(&format!("{p}shared_expert.down_proj.weight"))?,
            gate_w: self.w(&format!("{p}shared_expert_gate.weight"))?,
        })
    }

    /// 토큰 임베딩 행(`int8row`, 시크 읽기).
    pub fn embed(&self, tok: u32) -> Result<Vec<f32>, String> {
        let (_, v) = self.file.decode_int8row_rows_seek(&format!("{P}embed_tokens.weight"), &[tok as usize])?;
        Ok(v)
    }

    /// 위치 `p`의 PLE n-gram 임베딩(`heads·row_dim`).
    fn ple_embedding(&self, tokens: &[u32], p: usize) -> Result<Vec<f32>, String> {
        let rows = qwen4_ple_rows(&self.ple_hash, tokens, p);
        let mut out = Vec::with_capacity(rows.len() * 128);
        for r in rows {
            let (shard, lo) = (r / self.ple_rows_per_shard, r % self.ple_rows_per_shard);
            let name = format!(
                "{P}layers.{}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight",
                self.ple_layer
            );
            let (_, v) = self.file.decode_int8row_rows_seek(&name, &[lo])?;
            out.extend_from_slice(&v);
        }
        Ok(out)
    }

    /// `lm_head` 원본 기저 가중치 전체(`[vocab, d]`)를 행 구간 병렬 복원해 캐시한다.
    fn lm_head(&self) -> Result<Arc<Vec<f32>>, String> {
        let name = "lm_head.weight";
        if let Some(v) = self.cache.lock().unwrap().map.get(name) {
            return Ok(v.clone());
        }
        let (n, k) = (248320usize, 2048usize);
        let mut all = vec![0f32; n * k];
        let nt = n_threads();
        let chunk_rows = 4096usize;
        let nchunks = n.div_ceil(chunk_rows);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<Vec<f32>>>> = (0..nchunks).map(|_| Mutex::new(None)).collect();
        let err: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            for _ in 0..nt {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if i >= nchunks {
                        break;
                    }
                    let (lo, hi) = (i * chunk_rows, ((i + 1) * chunk_rows).min(n));
                    match self.file.decode_plain8_rows(name, lo, hi) {
                        Ok(v) => *slots[i].lock().unwrap() = Some(v),
                        Err(e) => *err.lock().unwrap() = Some(e),
                    }
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            return Err(e);
        }
        for (i, sl) in slots.into_iter().enumerate() {
            let v = sl.into_inner().unwrap().ok_or("lm_head 청크 누락")?;
            all[i * chunk_rows * k..i * chunk_rows * k + v.len()].copy_from_slice(&v);
        }
        let arc = Arc::new(all);
        let mut c = self.cache.lock().unwrap();
        c.map.insert(name.to_string(), arc.clone());
        c.bytes += arc.len() * 4;
        Ok(arc)
    }

    /// 최종 믹서 + `lm_head`: 최종 은닉 `h_final`(`[d]`)과 로짓(`[vocab]`)을 반환한다.
    pub fn final_mixer_lm_head(&self, res: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mix = qwen4_hc_mix(&HcDims::QWEN4, res, &self.final_mixer()?);
        let head = self.lm_head()?;
        let logits = matvec(&head, 248320, 2048, &mix.mixed);
        Ok((mix.mixed, logits))
    }

    /// 토큰 청크를 **층-우선**으로 순전파한다. 반환은 마지막 토큰의 최종 은닉(`h_final`)과 로짓이며,
    /// `cap`에는 마지막 토큰의 체크포인트(`emb`, `ple`, `L{i}`)를 순서대로 담는다.
    pub fn forward(
        &self,
        st: &mut Qwen4State,
        toks: &[u32],
        cap: &mut Vec<(String, Vec<f32>)>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let hcd = HcDims::QWEN4;
        let pos0 = st.tokens.len();
        st.tokens.extend_from_slice(toks);
        let t_n = toks.len();
        let mut res: Vec<Vec<f32>> = Vec::with_capacity(t_n);
        for &t in toks {
            let e = self.embed(t)?;
            let mut r = Vec::with_capacity(hcd.wide());
            for _ in 0..hcd.hc {
                r.extend_from_slice(&e);
            }
            res.push(r);
        }
        cap.push(("emb".to_string(), res[t_n - 1].clone()));

        for l in 0..self.n_layers {
            if l == self.ple_layer {
                let pw = self.ple_weights(l)?;
                for (i, r) in res.iter_mut().enumerate() {
                    let emb = self.ple_embedding(&st.tokens, pos0 + i)?;
                    qwen4_ple_forward(&PleDims::QWEN4, r, &emb, &pw, &mut st.ple_hist);
                }
                cap.push(("ple".to_string(), res[t_n - 1].clone()));
            }
            let hc_attn = self.hc_weights(l, "attn")?;
            let hc_mlp = self.hc_weights(l, "mlp")?;
            let full = self.layer_is_full[l];
            let gw = if full { None } else { Some(self.gdn_weights(l)?) };
            let aw = if full { Some(self.attn_weights(l)?) } else { None };
            if !full && st.gdn[l].is_none() {
                st.gdn[l] = Some(GdnState::new(&GdnDims::QWEN4));
            }
            let router = self.w(&format!("{}mlp.gate.weight", Self::lp(l)))?;
            let shared = self.shared_w(l)?;

            for (i, r) in res.iter_mut().enumerate() {
                let m = qwen4_hc_mix(&hcd, r, &hc_attn);
                let blk = if full {
                    qwen4_full_attn_step(&AttnDims::QWEN4, &m.mixed, aw.as_ref().unwrap(), pos0 + i, &mut st.kv[l])
                } else {
                    qwen4_gdn_step(&GdnDims::QWEN4, &m.mixed, gw.as_ref().unwrap(), st.gdn[l].as_mut().unwrap())
                };
                qwen4_hc_combine(&hcd, r, &blk, &m.inject);

                let m2 = qwen4_hc_mix(&hcd, r, &hc_mlp);
                // 선택 전문가 병렬 프리페치(라우터 로짓은 moe_step에서 재계산되며 결정적).
                let logits = matvec(&router, 256, 2048, &m2.mixed);
                let (ids, _) = qwen4_route_topk(&logits, 8);
                let names: Vec<String> = ids
                    .iter()
                    .flat_map(|e| {
                        let p = format!("{}mlp.experts.{e}.", Self::lp(l));
                        [format!("{p}gate_up"), format!("{p}down")]
                    })
                    .collect();
                self.prefetch(&names)?;
                let mut fetch = |e: usize| self.expert_w(l, e).expect("전문가 복원");
                let y = qwen4_moe_step(2048, 512, &m2.mixed, &router, 256, 8, &shared, &mut fetch);
                qwen4_hc_combine(&hcd, r, &y, &m2.inject);
            }
            cap.push((format!("L{l}"), res[t_n - 1].clone()));
        }
        self.final_mixer_lm_head(&res[t_n - 1])
    }
}

/// `[(인덱스, 로짓)]` 상위 `k`개(내림차순, 동률은 작은 인덱스 우선).
pub fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(k);
    idx.into_iter().map(|i| (i, logits[i])).collect()
}

/// 코사인 유사도와 최대 절대 오차.
pub fn cosine_max_abs(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut ab, mut aa, mut bb, mut mx) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
        mx = mx.max((x - y).abs());
    }
    (ab / (aa.sqrt() * bb.sqrt()).max(1e-30), mx)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arc(v: Vec<f32>) -> Arc<Vec<f32>> {
        Arc::new(v)
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((*seed >> 33) as u32) as f32 / (1u64 << 31) as f32) - 0.5
    }

    fn rnd(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| lcg(&mut s) * scale).collect()
    }

    #[test]
    fn matvec_threaded_equals_serial() {
        let (rows, cols) = (700, 513);
        let w = rnd(rows * cols, 1, 1.0);
        let x = rnd(cols, 2, 1.0);
        let y = matvec(&w, rows, cols, &x);
        for r in [0, 1, 349, 699] {
            let want: f64 = (0..cols).map(|c| w[r * cols + c] as f64 * x[c] as f64).sum();
            assert!((y[r] as f64 - want).abs() < 1e-3, "행 {r}");
        }
    }

    #[test]
    fn rms_group_uses_one_plus_gamma() {
        // gamma=0 → 단순 RMSNorm. gamma=1 → 2배.
        let x = vec![3.0, 4.0, 0.0, 0.0];
        let n0 = rms_group_one_plus(&x, &[0.0; 4], 2, 0.0);
        // 그룹0: rms = sqrt((9+16)/2)=3.5355, 그룹1: 0/0 방지 위해 eps=0이면 NaN → 별도 eps
        assert!((n0[0] - 3.0 / 12.5f32.sqrt()).abs() < 1e-6);
        let n1 = rms_group_one_plus(&x[..2], &[1.0, 1.0], 2, 0.0);
        assert!((n1[1] - 2.0 * 4.0 / 12.5f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn rope_pos0_is_identity_and_preserves_norm() {
        let mut x = rnd(16, 3, 1.0);
        let orig = x.clone();
        rope_neox(&mut x, 8, 0, 1e7);
        assert_eq!(x, orig);
        rope_neox(&mut x, 8, 5, 1e7);
        let n0: f32 = orig.iter().map(|v| v * v).sum();
        let n1: f32 = x.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-4);
        assert_eq!(&x[8..], &orig[8..], "회전 밖 차원은 불변");
    }

    #[test]
    fn rope_neox_pairs_half_split() {
        // rot=4, 위치 1, θ=1: 쌍 (0,2) 주파수 1, (1,3) 주파수 θ^(-1/2)=1.
        let mut x = vec![1.0, 0.0, 0.0, 1.0];
        rope_neox(&mut x, 4, 1, 1.0);
        let (s, c) = (1f32.sin(), 1f32.cos());
        assert!((x[0] - c).abs() < 1e-6 && (x[2] - s).abs() < 1e-6);
        assert!((x[1] - (-s)).abs() < 1e-6 && (x[3] - c).abs() < 1e-6);
    }

    fn tiny_hc(d: usize, hc: usize, lr: usize, zero_mix: bool) -> (HcDims, HcWeights) {
        let wide = d * hc;
        let (down, up) = if zero_mix {
            (vec![0.0; lr * wide], vec![0.0; wide * lr])
        } else {
            (rnd(lr * wide, 11, 0.3), rnd(wide * lr, 12, 0.3))
        };
        (
            HcDims { d, hc, lr },
            HcWeights {
                norm: arc(vec![0.0; wide]),
                down: arc(down),
                up: arc(up),
                inject: Some(arc(rnd(hc * wide, 13, 0.3))),
            },
        )
    }

    #[test]
    fn hc_mix_zero_gate_is_half_mean_of_normed_streams() {
        let (d, hc) = (8usize, 4usize);
        let (dims, w) = tiny_hc(d, hc, 4, true);
        let res = rnd(d * hc, 21, 2.0);
        let out = qwen4_hc_mix(&dims, &res, &w);
        let xn = rms_group_one_plus(&res, &vec![0.0; d * hc], d, EPS);
        for j in 0..d {
            let mean: f32 = (0..hc).map(|s| xn[s * d + j]).sum::<f32>() / hc as f32;
            assert!((out.mixed[j] - 0.5 * mean).abs() < 1e-6, "j={j}");
        }
        assert_eq!(out.inject.len(), hc);
    }

    #[test]
    fn hc_combine_zero_inject_is_plain_residual_add() {
        let (d, hc) = (4usize, 4usize);
        let dims = HcDims { d, hc, lr: 2 };
        let mut res = vec![1.0f32; d * hc];
        let blk = vec![0.5f32; d];
        qwen4_hc_combine(&dims, &mut res, &blk, &vec![0.0; hc]);
        assert!(res.iter().all(|v| (*v - 1.5).abs() < 1e-6), "2·sigmoid(0)=1");
        let mut res2 = vec![0.0f32; d * hc];
        qwen4_hc_combine(&dims, &mut res2, &blk, &[100.0 * 4.0, -100.0 * 4.0, 0.0, 0.0]);
        assert!((res2[0] - 1.0).abs() < 1e-5, "큰 양수 → 2배");
        assert!(res2[d].abs() < 1e-5, "큰 음수 → 0");
    }

    #[test]
    fn ple_hash_eos_cut_and_sequence_start() {
        let h = PleHash {
            eos: 9,
            ngram: 3,
            heads_per_ngram: 1,
            multipliers: vec![3, 5, 7],
            offsets: vec![0, 100],
            vocab_sizes: vec![1000, 1000],
        };
        // p=0: 이전 토큰 없음 → ctx=[t0, eos, eos]
        let r = qwen4_ple_rows(&h, &[4], 0);
        assert_eq!(r[0], ((4 * 3) ^ (9 * 5)) as usize % 1000);
        assert_eq!(r[1], 100 + (((4 * 3) ^ (9 * 5)) ^ (9 * 7)) as usize % 1000);
        // p=2, 토큰 [1,9,4]: 직전이 EOS(9) → 그 이전은 모두 EOS 처리. ctx=[4, 9, 9]
        let r2 = qwen4_ple_rows(&h, &[1, 9, 4], 2);
        assert_eq!(r2[0], ((4 * 3) ^ (9 * 5)) as usize % 1000);
        // 자기 자신이 EOS여도 자르지 않는다: ctx0=9, ctx1=1
        let r3 = qwen4_ple_rows(&h, &[1, 9], 1);
        assert_eq!(r3[0], ((9 * 3) ^ (1 * 5)) as usize % 1000);
        // 헤드 수·오프셋: (ngram-1)·heads_per_ngram = 2행
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn ple_forward_zero_value_adds_nothing() {
        let (d, hc, row, heads) = (4usize, 2usize, 3usize, 2usize);
        let dims = PleDims { d, hc, row_dim: row, heads, conv_k: 2, dilation: 1 };
        let in_dim = row * heads;
        let w = PleWeights {
            key: arc(rnd(d * hc * in_dim, 1, 1.0)),
            value: arc(vec![0.0; d * in_dim]),
            norm_key: arc(vec![0.0; d * hc]),
            norm_query: arc(vec![0.0; d * hc]),
            norm_conv: arc(vec![0.0; d * hc]),
            conv: arc(rnd(d * hc * 2, 2, 1.0)),
        };
        let mut res = rnd(d * hc, 5, 1.0);
        let orig = res.clone();
        let mut hist = Vec::new();
        qwen4_ple_forward(&dims, &mut res, &rnd(in_dim, 6, 1.0), &w, &mut hist);
        assert_eq!(res, orig, "value=0 이면 gated=0, conv 입력 0 → silu(0)=0");
        assert_eq!(hist.len(), 1);
    }

    #[test]
    fn ple_forward_gate_is_signed_sqrt_sigmoid() {
        // d=1,hc=1: key=Σ ke·emb, 정규화 후 ±1 → 스코어 = key_n·query_n/√1.
        let dims = PleDims { d: 1, hc: 1, row_dim: 1, heads: 1, conv_k: 1, dilation: 1 };
        let w = PleWeights {
            key: arc(vec![1.0]),
            value: arc(vec![2.0]),
            norm_key: arc(vec![0.0]),
            norm_query: arc(vec![0.0]),
            norm_conv: arc(vec![0.0]),
            conv: arc(vec![0.0]),
        };
        let mut res = vec![5.0f32];
        let mut hist = Vec::new();
        qwen4_ple_forward(&dims, &mut res, &[3.0], &w, &mut hist);
        // d=1 정규화: x/sqrt(x²+eps) ≈ ±1 → 스코어≈1 → sigmoid(sqrt(1))
        let gate = sigmoid(1.0);
        // value = value_proj(2.0)·emb(3.0) = 6.0
        assert!((res[0] - (5.0 + 6.0 * gate)).abs() < 1e-3, "res={}", res[0]);
    }

    fn tiny_gdn(d: usize) -> (GdnDims, GdnWeights) {
        let dims = GdnDims { d, nk: 1, nv: 2, dk: 4, dv: 4, conv_k: 2 };
        let qd = dims.qkv_dim();
        let w = GdnWeights {
            qkv: arc(rnd(qd * d, 31, 1.0)),
            z: arc(rnd(8 * d, 32, 1.0)),
            a: arc(rnd(2 * d, 33, 1.0)),
            b: arc(vec![0.0; 2 * d]),
            conv: arc(rnd(qd * 2, 34, 1.0)),
            a_log: arc(vec![0.0, 0.0]),
            dt_bias: arc(vec![0.0, 0.0]),
            norm: arc(vec![1.0; 4]),
            out: arc(rnd(d * 8, 35, 1.0)),
        };
        (dims, w)
    }

    #[test]
    fn gdn_first_token_matches_closed_form() {
        // S0=0 이면 한 토큰 후 S = k⊗(β·v) 이므로 o[v] = (q·k)·β·v[v].
        let d = 6usize;
        let (dims, w) = tiny_gdn(d);
        let x = rnd(d, 41, 1.0);
        let mut st = GdnState::new(&dims);
        let out = qwen4_gdn_step(&dims, &x, &w, &mut st);

        let qkv = matvec(&w.qkv, dims.qkv_dim(), d, &x);
        let z = matvec(&w.z, 8, d, &x);
        let kk = 2usize;
        let mut c = vec![0f32; dims.qkv_dim()];
        for i in 0..c.len() {
            c[i] = silu(w.conv[i * kk + (kk - 1)] * qkv[i]); // 과거 입력 0
        }
        let (mut q, mut k) = (c[..4].to_vec(), c[4..8].to_vec());
        l2_norm_head(&mut q);
        l2_norm_head(&mut k);
        for v in q.iter_mut() {
            *v *= 0.5; // 1/sqrt(4)
        }
        let qk = dot(&q, &k);
        let beta = 0.5f32; // sigmoid(0)
        let mut gated = vec![0f32; 8];
        for h in 0..2 {
            let v = &c[8 + h * 4..8 + (h + 1) * 4];
            let o: Vec<f32> = v.iter().map(|vv| qk * beta * vv).collect();
            let ss: f32 = o.iter().map(|x| x * x).sum::<f32>() / 4.0;
            let inv = 1.0 / (ss + EPS).sqrt();
            for j in 0..4 {
                gated[h * 4 + j] = o[j] * inv * sigmoid(z[h * 4 + j]);
            }
        }
        let want = matvec(&w.out, d, 8, &gated);
        for (a, b) in out.iter().zip(&want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        assert_eq!(st.conv.len(), 1);
    }

    #[test]
    fn gdn_zero_beta_keeps_state_zero_after_many_tokens() {
        let d = 6usize;
        let (dims, mut w) = tiny_gdn(d);
        // beta = sigmoid(b·x); b 가중치를 큰 음수 행으로 → β≈0.
        w.b = arc(vec![-1000.0; 2 * d]);
        let mut st = GdnState::new(&dims);
        for t in 0..3 {
            let x = vec![1.0f32; d];
            let _ = qwen4_gdn_step(&dims, &x, &w, &mut st);
            let _ = t;
        }
        // β=sigmoid(-6000)=0 → S 불변(0)
        assert!(st.s.iter().all(|v| v.abs() < 1e-30));
    }

    #[test]
    fn gdn_decay_exponent_sign() {
        // a_log=0 → -exp(0)=-1, a=0,dt_bias=0 → g=-softplus(0)=-ln2 → decay=0.5.
        assert!(((-(0f32.exp()) * softplus(0.0)).exp() - 0.5).abs() < 1e-6);
    }

    fn tiny_attn(d: usize) -> (AttnDims, AttnWeights) {
        let ix = IdxDims { heads: 2, hd: 4, ratio: 2, budget: 4 };
        let dims = AttnDims { d, heads: 2, kv_heads: 1, hd: 4, rot: 2, theta: 1e4, idx: ix };
        let w = AttnWeights {
            q: arc(rnd(2 * 4 * 2 * d, 51, 1.0)),
            k: arc(rnd(4 * d, 52, 1.0)),
            v: arc(rnd(4 * d, 53, 1.0)),
            o: arc(rnd(d * 8, 54, 1.0)),
            q_norm: arc(vec![0.0; 4]),
            k_norm: arc(vec![0.0; 4]),
            idx_qk: arc(rnd((2 + 1) * 4 * d, 55, 1.0)),
            idx_qn: arc(vec![0.0; 4]),
            idx_kn: arc(vec![0.0; 4]),
        };
        (dims, w)
    }

    #[test]
    fn attn_single_token_returns_gated_v() {
        // 키가 1개면 softmax=1 → attn = v, 이후 sigmoid(gate)·o_proj.
        let d = 5usize;
        let (dims, w) = tiny_attn(d);
        let x = rnd(d, 61, 1.0);
        let mut kv = KvLayer::default();
        let out = qwen4_full_attn_step(&dims, &x, &w, 0, &mut kv);
        let qfull = matvec(&w.q, 16, d, &x);
        let v = matvec(&w.v, 4, d, &x);
        let mut attn = vec![0f32; 8];
        for h in 0..2 {
            let gate = &qfull[h * 8 + 4..h * 8 + 8];
            for j in 0..4 {
                attn[h * 4 + j] = v[j] * sigmoid(gate[j]);
            }
        }
        let want = matvec(&w.o, d, 8, &attn);
        for (a, b) in out.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5);
        }
        assert_eq!(kv.k.len(), 1);
        assert_eq!(kv.idx_k.len(), 1);
    }

    #[test]
    fn attn_qk_gate_split_is_interleaved_per_head() {
        // q_proj 출력의 head1 gate 위치 = [8+4..8+8]; head0 의 gate와 달라야 한다(인터리브 확인).
        let d = 3usize;
        let (dims, w) = tiny_attn(d);
        let x = rnd(d, 62, 1.0);
        let qfull = matvec(&w.q, 16, d, &x);
        assert_ne!(&qfull[4..8], &qfull[12..16]);
        let mut kv = KvLayer::default();
        let _ = qwen4_full_attn_step(&dims, &x, &w, 0, &mut kv);
    }

    #[test]
    fn qsa_select_topk_blocks_plus_tail() {
        // ratio=2, qi=6 → 가시 블록 (6+1)/2=3 → 블록 0,1,2, 꼬리 토큰 6.
        let scores = [0.1, 0.9, 0.5];
        let m = qwen4_qsa_select(&scores, 6, 2, 1);
        assert_eq!(m, vec![false, false, true, true, false, false, true], "top-1 블록=1(토큰 2,3) + 꼬리");
        let m2 = qwen4_qsa_select(&scores, 6, 2, 2);
        assert!(m2[4] && m2[5] && m2[2] && m2[3] && !m2[0] && !m2[1] && m2[6]);
        // 가시 블록 수 이하로 상한
        let m3 = qwen4_qsa_select(&scores, 6, 2, 99);
        assert!(m3.iter().all(|b| *b));
    }

    #[test]
    fn qsa_scores_are_relu_head_sum_over_sqrt_d() {
        let q = vec![1.0, 0.0, -1.0, 0.0]; // heads=2, hd=2
        let blocks = vec![vec![2.0, 0.0], vec![-1.0, 0.0]];
        let s = qwen4_qsa_score_blocks(&q, 2, 2, &blocks);
        let inv = 1.0 / 2f32.sqrt();
        assert!((s[0] - (2.0 + 0.0) * inv).abs() < 1e-6);
        assert!((s[1] - (0.0 + 1.0) * inv).abs() < 1e-6);
    }

    #[test]
    fn attn_uses_qsa_mask_beyond_budget() {
        // 예산 4 + 비율 2 - 1 = 5 초과(n_kv=6)부터 QSA. 결과가 유한하고 KV가 쌓인다.
        let d = 5usize;
        let (dims, w) = tiny_attn(d);
        let mut kv = KvLayer::default();
        let mut last = Vec::new();
        for p in 0..8 {
            let x = rnd(d, 70 + p as u64, 1.0);
            last = qwen4_full_attn_step(&dims, &x, &w, p, &mut kv);
        }
        assert_eq!(kv.k.len(), 8);
        assert!(last.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn route_topk_renormalizes_to_one() {
        let logits = vec![0.1, 2.0, -1.0, 1.5, 0.3];
        let (ids, w) = qwen4_route_topk(&logits, 2);
        assert_eq!(ids, vec![1, 3]);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let e1 = 2.0f32.exp();
        let e3 = 1.5f32.exp();
        assert!((w[0] - e1 / (e1 + e3)).abs() < 1e-6);
    }

    #[test]
    fn moe_step_matches_manual_sum() {
        let (d, inter, ne) = (4usize, 3usize, 3usize);
        let router = rnd(ne * d, 81, 1.0);
        let experts: Vec<(Arc<Vec<f32>>, Arc<Vec<f32>>)> =
            (0..ne).map(|e| (arc(rnd(2 * inter * d, 90 + e as u64, 1.0)), arc(rnd(d * inter, 95 + e as u64, 1.0)))).collect();
        let shared = SharedW {
            gate: arc(rnd(inter * d, 101, 1.0)),
            up: arc(rnd(inter * d, 102, 1.0)),
            down: arc(rnd(d * inter, 103, 1.0)),
            gate_w: arc(rnd(d, 104, 1.0)),
        };
        let x = rnd(d, 105, 1.0);
        let mut fetch = |e: usize| ExpertW { gate_up: experts[e].0.clone(), down: experts[e].1.clone() };
        let y = qwen4_moe_step(d, inter, &x, &router, ne, 2, &shared, &mut fetch);

        let logits = matvec(&router, ne, d, &x);
        let (ids, wts) = qwen4_route_topk(&logits, 2);
        let mut want = vec![0f32; d];
        for (e, wt) in ids.iter().zip(&wts) {
            let o = swiglu_gate_up(&experts[*e].0, &experts[*e].1, d, inter, &x);
            for i in 0..d {
                want[i] += wt * o[i];
            }
        }
        let g = matvec(&shared.gate, inter, d, &x);
        let u = matvec(&shared.up, inter, d, &x);
        let h: Vec<f32> = (0..inter).map(|i| silu(g[i]) * u[i]).collect();
        let so = matvec(&shared.down, d, inter, &h);
        let sg = sigmoid(dot(&shared.gate_w, &x));
        for i in 0..d {
            want[i] += sg * so[i];
        }
        for (a, b) in y.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn swiglu_gate_is_first_half() {
        // gate=silu(첫 inter 행), up=둘째 inter 행.
        let (d, inter) = (2usize, 1usize);
        let gate_up = vec![1.0, 0.0, 0.0, 1.0]; // gate=x0, up=x1
        let down = vec![1.0, 0.0]; // [d=2, inter=1]
        let x = vec![2.0, 3.0];
        let y = swiglu_gate_up(&gate_up, &down, d, inter, &x);
        assert!((y[0] - silu(2.0) * 3.0).abs() < 1e-6);
        assert_eq!(y[1], 0.0);
    }

    #[test]
    fn ko_gate_parse_and_apply() {
        let mut b = Vec::new();
        b.extend_from_slice(b"DSKG0001");
        for v in [1u32, 3, 2] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&0.5f32.to_le_bytes());
        for v in [1.0f32, 2.0] {
            b.extend_from_slice(&v.to_le_bytes()); // V[1×2]
        }
        for v in [0.0f32, 1.0, -1.0] {
            b.extend_from_slice(&v.to_le_bytes()); // U[1×3]
        }
        let ko = KoGate::parse(&b).unwrap();
        assert_eq!((ko.rank, ko.vocab, ko.hidden), (1, 3, 2));
        let mut logits = vec![0.0f32, 0.0, 0.0];
        ko.apply(&mut logits, &[1.0, 1.0], 2.0); // c = 2·(1+2)=6
        assert_eq!(logits, vec![0.0, 6.0, -6.0]);
        assert!(KoGate::parse(&b[..10]).is_err());
    }

    #[test]
    fn top_k_ties_prefer_lower_index_and_cosine_identity() {
        let t = top_k(&[1.0, 3.0, 3.0, 2.0], 3);
        assert_eq!(t.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2, 3]);
        let (c, m) = cosine_max_abs(&[1.0, 2.0], &[1.0, 2.0]);
        assert!((c - 1.0).abs() < 1e-12 && m == 0.0);
    }

    /// 실제 Unbound v1.2 `model.fitq` 전 40층 정합(서버 전용). HF `modeling_qwen4_exp`(fp32) 기준선 Top-5 로짓.
    /// 실행: `QWEN4_FITQ_DIR=<모델 폴더> cargo test --release -p ds-cuda qwen4_real_model -- --ignored`
    #[test]
    #[ignore]
    fn qwen4_real_model_matches_hf_baseline_top5() {
        let Ok(dir) = std::env::var("QWEN4_FITQ_DIR") else { return };
        let m = Qwen4Ref::open(&format!("{dir}/model.fitq"), 24.0).unwrap();
        let mut st = Qwen4State::new(m.n_layers);
        let mut cap = Vec::new();
        let (_, logits) = m.forward(&mut st, &[178031, 148928, 154735, 159951, 16072], &mut cap).unwrap();
        let want = [(159301usize, 17.4219f32), (162634, 17.3764), (59228, 13.8309), (190976, 12.377), (175665, 12.2884)];
        for (got, w) in top_k(&logits, 5).iter().zip(want) {
            assert_eq!(got.0, w.0);
            assert!((got.1 - w.1).abs() < 1e-2, "{} vs {}", got.1, w.1);
        }
    }
}
