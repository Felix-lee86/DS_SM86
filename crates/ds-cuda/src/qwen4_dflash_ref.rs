//! Qwen4 DFlash2 5층 드래프터 **CPU 참조 구현**(GPU 커널과 독립 코드·독립 정밀도).
//!
//! 공식 수식 출처(전부 1차 판독): Basalt `qwen4exp/decode/dflash2.cpp`(런타임), `dense_ops_attn_prep.cuh`(동적 컨볼루션),
//! `gqa_decode.cuh`(윈도·인과 가시 범위), `dense_ops_candidates.cuh`(선택기 경로) + Strata `dflash2_ref.py`(z-lab `DFlash2DraftModel` 포트).
//! 이 드래프터는 `is_causal = true`라서 **블록 내부 어텐션이 인과**다(행 t는 블록 행 0..t만 본다). Python 참조(Qwen3.8용 `block` 모드)의
//! 양방향 마스크와 다르다 — [`key_visible`]이 그 규칙이다.
//!
//! 모든 합산은 f64로 누산한다(참조 등급). 가중치는 `.fitq`의 plain8(`(u-128)·s_row`)과 exact BF16을 그대로 복원한다.

use std::collections::HashMap;

use crate::ops_ref::f16_to_f32;
use crate::qwen4_fitq_ref::FitqFileRef;

pub const DF_H: usize = 2048;
pub const DF_LAYERS: usize = 5;
pub const DF_NH: usize = 16;
pub const DF_NKV: usize = 2;
pub const DF_HD: usize = 128;
pub const DF_FF: usize = 6144;
pub const DF_BLOCK: usize = 8;
pub const DF_WINDOW: usize = 2048;
pub const DF_RANK: usize = 256;
pub const DF_TOPK: usize = 16;
pub const DF_TAPS: usize = 5 * DF_H;
pub const DF_GROUPS: usize = DF_H / 16;
pub const DF_EPS: f64 = 1e-6;
pub const DF_THETA: f64 = 1.0e7;
pub const DF_MASK_ID: u32 = 248_077;

/// 블록 행 `t`(앵커 위치 `s`, 위치 `s+t`)가 키 위치 `p`를 보는가(인과 + 슬라이딩 윈도 2048).
pub fn key_visible(s: usize, t: usize, p: usize) -> bool {
    let q = s + t;
    p <= q && p + (DF_WINDOW - 1) >= q
}

/// 검증 결과로 수락 길이 `k ∈ 1..=8`을 구한다: 창 `[root, d1..d7]`, 타깃 argmax `g[0..8]`(행 i = 위치 `pos+i`의 다음 토큰).
/// `d_{i+1} == g[i]`가 연속 성립하는 만큼 수락하며 `k = (수락된 드래프트 수) + 1`(root 포함). 보너스 토큰 = `g[k-1]`.
pub fn accept_len(window: &[u32], g: &[u32]) -> usize {
    let mut a = 0usize;
    while a + 1 < window.len() && a < g.len() && g[a] == window[a + 1] {
        a += 1;
    }
    a + 1
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// plain8 선형(원본 u8 + 행 스케일).
pub struct RefLinear {
    pub n: usize,
    pub k: usize,
    u8: Vec<u8>,
    s: Vec<f32>,
}

impl RefLinear {
    /// `x`: `[m][k]` → `[m][n]`. 출력 행 `n`을 스레드로 나눠 계산한다(합산은 f64, 결과는 스레드 수와 무관).
    pub fn apply(&self, x: &[f32], m: usize) -> Vec<f32> {
        let x64: Vec<f64> = x[..m * self.k].iter().map(|&v| v as f64).collect();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(32).min(self.n.max(1));
        let per = self.n.div_ceil(threads);
        let mut y = vec![0f32; m * self.n];
        let parts: Vec<(usize, Vec<f32>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    let x64 = &x64;
                    sc.spawn(move || {
                        let (lo, hi) = (t * per, ((t + 1) * per).min(self.n));
                        let mut out = vec![0f32; m * hi.saturating_sub(lo)];
                        let mut w64 = vec![0f64; self.k];
                        for n in lo..hi {
                            for (d, &u) in w64.iter_mut().zip(&self.u8[n * self.k..(n + 1) * self.k]) {
                                *d = (u as i32 - 128) as f64;
                            }
                            for r in 0..m {
                                let xr = &x64[r * self.k..(r + 1) * self.k];
                                let a: f64 = w64.iter().zip(xr).map(|(a, b)| a * b).sum();
                                out[r * (hi - lo) + (n - lo)] = (a * self.s[n] as f64) as f32;
                            }
                        }
                        (lo, out)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (lo, out) in parts {
            let w = out.len() / m.max(1);
            for r in 0..m {
                y[r * self.n + lo..r * self.n + lo + w].copy_from_slice(&out[r * w..(r + 1) * w]);
            }
        }
        y
    }
}

pub fn rms_row(x: &[f32], w: &[f32]) -> Vec<f32> {
    let n = x.len();
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = 1.0 / (ss / n as f64 + DF_EPS).sqrt();
    x.iter().zip(w).map(|(&v, &g)| (v as f64 * inv * g as f64) as f32).collect()
}

/// neox RoPE(전 128차원, θ=1e7): `v[j]' = v[j]·cos − v[j+64]·sin`, `v[j+64]' = v[j+64]·cos + v[j]·sin`.
pub fn rope128(v: &mut [f32], pos: usize) {
    for j in 0..64 {
        let inv = DF_THETA.powf(-(2.0 * j as f64) / 128.0);
        let ang = pos as f64 * inv;
        let (s, c) = ang.sin_cos();
        let (a, b) = (v[j] as f64, v[j + 64] as f64);
        v[j] = (a * c - b * s) as f32;
        v[j + 64] = (b * c + a * s) as f32;
    }
}

/// 층 가중치.
struct RefLayer {
    input_ln: Vec<f32>,
    post_ln: Vec<f32>,
    attn_base: Vec<f32>,
    mlp_base: Vec<f32>,
    attn_kproj: RefLinear,
    mlp_kproj: RefLinear,
    q: RefLinear,
    k: RefLinear,
    v: RefLinear,
    o: RefLinear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate: RefLinear,
    up: RefLinear,
    down: RefLinear,
}

/// 컨텍스트 K/V(위치별 `[2][128]`).
#[derive(Default, Clone)]
struct RefRing {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// 드래프터 CPU 참조.
pub struct DrafterRef {
    fc: RefLinear,
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    hproj: RefLinear,
    pred: Vec<u16>,
    succ: Vec<u16>,
    layers: Vec<RefLayer>,
    ring: Vec<RefRing>,
    pub vocab: usize,
}

fn exact(fq: &FitqFileRef, name: &str) -> Result<Vec<f32>, String> {
    let b = fq.part_bytes(name, "data")?;
    Ok(b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
}

fn lin(fq: &FitqFileRef, name: &str, n: usize, k: usize) -> Result<RefLinear, String> {
    let rec = fq.tensor(name)?;
    if rec.get("kind").and_then(|v| v.as_str()) != Some("plain8") {
        return Err(format!("{name}: plain8이 아니다"));
    }
    let shape: Vec<usize> = rec["shape"].as_array().ok_or("shape")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
    if shape != [n, k] || rec["rot_in"].as_u64() != Some(1) || rec["rot_out"].as_u64() != Some(1) {
        return Err(format!("{name}: shape {shape:?} / 회전이 계약(plain8 [{n},{k}], rot 1)과 다르다"));
    }
    let s = fq.part_bytes(name, "s_row")?;
    Ok(RefLinear {
        n,
        k,
        u8: fq.part_bytes(name, "u8")?,
        s: s.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
    })
}

impl DrafterRef {
    /// `drafter.fitq`를 열어 전부 호스트에 복원한다(약 0.5 GiB).
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let fq = FitqFileRef::open(path)?;
        let mut layers = Vec::new();
        for l in 0..DF_LAYERS {
            let p = format!("layers.{l}.");
            layers.push(RefLayer {
                input_ln: exact(&fq, &format!("{p}input_layernorm.weight"))?,
                post_ln: exact(&fq, &format!("{p}post_attention_layernorm.weight"))?,
                attn_base: exact(&fq, &format!("{p}attention_conv.base_kernel"))?,
                mlp_base: exact(&fq, &format!("{p}mlp_conv.base_kernel"))?,
                attn_kproj: lin(&fq, &format!("{p}attention_conv.kernel_projection.weight"), 512, DF_H)?,
                mlp_kproj: lin(&fq, &format!("{p}mlp_conv.kernel_projection.weight"), 512, DF_H)?,
                q: lin(&fq, &format!("{p}self_attn.q_proj.weight"), DF_NH * DF_HD, DF_H)?,
                k: lin(&fq, &format!("{p}self_attn.k_proj.weight"), DF_NKV * DF_HD, DF_H)?,
                v: lin(&fq, &format!("{p}self_attn.v_proj.weight"), DF_NKV * DF_HD, DF_H)?,
                o: lin(&fq, &format!("{p}self_attn.o_proj.weight"), DF_H, DF_NH * DF_HD)?,
                q_norm: exact(&fq, &format!("{p}self_attn.q_norm.weight"))?,
                k_norm: exact(&fq, &format!("{p}self_attn.k_norm.weight"))?,
                gate: lin(&fq, &format!("{p}mlp.gate_proj.weight"), DF_FF, DF_H)?,
                up: lin(&fq, &format!("{p}mlp.up_proj.weight"), DF_FF, DF_H)?,
                down: lin(&fq, &format!("{p}mlp.down_proj.weight"), DF_H, DF_FF)?,
            });
        }
        let cb = |name: &str| -> Result<Vec<u16>, String> {
            Ok(fq.part_bytes(name, "data")?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        };
        let pred = cb("candidate_selector.predecessor_codebook")?;
        let succ = cb("candidate_selector.successor_codebook")?;
        let vocab = pred.len() / DF_RANK;
        Ok(Self {
            fc: lin(&fq, "fc.weight", DF_H, DF_TAPS)?,
            hidden_norm: exact(&fq, "hidden_norm.weight")?,
            norm: exact(&fq, "norm.weight")?,
            hproj: lin(&fq, "candidate_selector.hidden_projection.weight", DF_RANK, DF_H)?,
            pred,
            succ,
            layers,
            ring: vec![RefRing::default(); DF_LAYERS],
            vocab,
        })
    }

    pub fn reset(&mut self) {
        for r in &mut self.ring {
            r.k.clear();
            r.v.clear();
        }
    }

    /// 컨텍스트 행 `rows`개(`taps`: `[rows][10240]`)를 위치 `pos0..`에 기록한다. 위치는 연속이어야 하며 이미 있는 위치는 덮어쓴다.
    pub fn ctx_update(&mut self, taps: &[f32], rows: usize, pos0: usize) {
        let h0 = self.fc.apply(taps, rows);
        for r in 0..rows {
            let h = rms_row(&h0[r * DF_H..(r + 1) * DF_H], &self.hidden_norm);
            let pos = pos0 + r;
            for l in 0..DF_LAYERS {
                let ly = &self.layers[l];
                let kk = ly.k.apply(&h, 1);
                let vv = ly.v.apply(&h, 1);
                let ring = &mut self.ring[l];
                if ring.k.len() < (pos + 1) * 256 {
                    ring.k.resize((pos + 1) * 256, 0.0);
                    ring.v.resize((pos + 1) * 256, 0.0);
                }
                for kh in 0..DF_NKV {
                    let mut kv = rms_row(&kk[kh * DF_HD..(kh + 1) * DF_HD], &ly.k_norm);
                    rope128(&mut kv, pos);
                    ring.k[pos * 256 + kh * DF_HD..pos * 256 + (kh + 1) * DF_HD].copy_from_slice(&kv);
                }
                ring.v[pos * 256..(pos + 1) * 256].copy_from_slice(&vv);
            }
        }
    }

    fn conv(x: &[f32], dyn_: &[f32], s: usize, base: &[f32]) -> Vec<f32> {
        // dyn_: [8][512] = [s][o][group]; base: [s][o][2048]
        let rows = x.len() / DF_H;
        let mut out = vec![0f32; x.len()];
        for t in 0..rows {
            for c in 0..DF_H {
                let g = c / 16;
                let d0 = dyn_[t * 512 + s * 256 + g] as f64;
                let b0 = base[(s * 2) * DF_H + c] as f64;
                let mut a = (b0 + d0) * x[t * DF_H + c] as f64;
                if t > 0 {
                    let d1 = dyn_[t * 512 + s * 256 + 128 + g] as f64;
                    let b1 = base[(s * 2 + 1) * DF_H + c] as f64;
                    a += (b1 + d1) * x[(t - 1) * DF_H + c] as f64;
                }
                out[t * DF_H + c] = a as f32;
            }
        }
        out
    }

    /// 블록 8행의 마지막 RMSNorm 결과 `[8][2048]`과 층별 잔차 `h` 덤프(`dump`가 `Some`이면 5개 `[8][2048]`을 채운다).
    pub fn block_hidden(
        &self,
        s: usize,
        anchor_emb: &[f32],
        mask_emb: &[f32],
        mut dump: Option<&mut Vec<Vec<f32>>>,
    ) -> Vec<f32> {
        let b = DF_BLOCK;
        let mut h = vec![0f32; b * DF_H];
        h[..DF_H].copy_from_slice(anchor_emb);
        for r in 1..b {
            h[r * DF_H..(r + 1) * DF_H].copy_from_slice(mask_emb);
        }
        for l in 0..DF_LAYERS {
            let ly = &self.layers[l];
            // ── 어텐션 절반
            let mut xn = Vec::with_capacity(b * DF_H);
            for r in 0..b {
                xn.extend(rms_row(&h[r * DF_H..(r + 1) * DF_H], &ly.input_ln));
            }
            let dyn_a = ly.attn_kproj.apply(&xn, b);
            let x2 = Self::conv(&xn, &dyn_a, 0, &ly.attn_base);
            let qb = ly.q.apply(&x2, b);
            let kb = ly.k.apply(&x2, b);
            let vb = ly.v.apply(&x2, b);
            // 블록 K/V(정규화+RoPE)
            let mut bk = vec![0f32; b * 256];
            let mut bq = vec![0f32; b * DF_NH * DF_HD];
            for r in 0..b {
                for kh in 0..DF_NKV {
                    let mut kv = rms_row(&kb[r * 256 + kh * DF_HD..r * 256 + (kh + 1) * DF_HD], &ly.k_norm);
                    rope128(&mut kv, s + r);
                    bk[r * 256 + kh * DF_HD..r * 256 + (kh + 1) * DF_HD].copy_from_slice(&kv);
                }
                for hd in 0..DF_NH {
                    let mut qv = rms_row(&qb[r * 2048 + hd * DF_HD..r * 2048 + (hd + 1) * DF_HD], &ly.q_norm);
                    rope128(&mut qv, s + r);
                    bq[r * 2048 + hd * DF_HD..r * 2048 + (hd + 1) * DF_HD].copy_from_slice(&qv);
                }
            }
            let ring = &self.ring[l];
            let ctx_len = ring.k.len() / 256;
            let mut ao = vec![0f32; b * 2048];
            let scale = 1.0 / (DF_HD as f64).sqrt();
            for t in 0..b {
                for hd in 0..DF_NH {
                    let kh = hd / (DF_NH / DF_NKV);
                    let qv = &bq[t * 2048 + hd * DF_HD..t * 2048 + (hd + 1) * DF_HD];
                    // 가시 키: 컨텍스트 p < s(링에 있는 것) + 블록 행 j ≤ t
                    let mut keys: Vec<(f64, &[f32])> = Vec::new();
                    let lo = (s + t).saturating_sub(DF_WINDOW - 1);
                    for p in lo..s.min(ctx_len) {
                        let kk = &ring.k[p * 256 + kh * DF_HD..p * 256 + (kh + 1) * DF_HD];
                        let sc: f64 = qv.iter().zip(kk).map(|(&a, &c)| a as f64 * c as f64).sum::<f64>() * scale;
                        keys.push((sc, &ring.v[p * 256 + kh * DF_HD..p * 256 + (kh + 1) * DF_HD]));
                    }
                    for j in 0..=t {
                        if !key_visible(s, t, s + j) {
                            continue;
                        }
                        let kk = &bk[j * 256 + kh * DF_HD..j * 256 + (kh + 1) * DF_HD];
                        let sc: f64 = qv.iter().zip(kk).map(|(&a, &c)| a as f64 * c as f64).sum::<f64>() * scale;
                        keys.push((sc, &vb[j * 256 + kh * DF_HD..j * 256 + (kh + 1) * DF_HD]));
                    }
                    let mx = keys.iter().map(|k| k.0).fold(f64::NEG_INFINITY, f64::max);
                    let den: f64 = keys.iter().map(|k| (k.0 - mx).exp()).sum();
                    for d in 0..DF_HD {
                        let o: f64 = keys.iter().map(|k| (k.0 - mx).exp() * k.1[d] as f64).sum::<f64>() / den;
                        ao[t * 2048 + hd * DF_HD + d] = o as f32;
                    }
                }
            }
            let o = ly.o.apply(&ao, b);
            let oc = Self::conv(&o, &dyn_a, 1, &ly.attn_base);
            for i in 0..h.len() {
                h[i] += oc[i];
            }
            // ── MLP 절반
            let mut xn = Vec::with_capacity(b * DF_H);
            for r in 0..b {
                xn.extend(rms_row(&h[r * DF_H..(r + 1) * DF_H], &ly.post_ln));
            }
            let dyn_m = ly.mlp_kproj.apply(&xn, b);
            let x2 = Self::conv(&xn, &dyn_m, 0, &ly.mlp_base);
            let g = ly.gate.apply(&x2, b);
            let u = ly.up.apply(&x2, b);
            let act: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(&a, &c)| {
                    let a = a as f64;
                    (a / (1.0 + (-a).exp()) * c as f64) as f32
                })
                .collect();
            let m = ly.down.apply(&act, b);
            let mc = Self::conv(&m, &dyn_m, 1, &ly.mlp_base);
            for i in 0..h.len() {
                h[i] += mc[i];
            }
            if let Some(d) = dump.as_deref_mut() {
                d.push(h.clone());
            }
        }
        let mut out = Vec::with_capacity(b * DF_H);
        for r in 0..b {
            out.extend(rms_row(&h[r * DF_H..(r + 1) * DF_H], &self.norm));
        }
        out
    }

    /// 후보 선택기 경로: `hn`(블록 마지막 norm 결과 `[8][2048]`)의 행 1..7과 그 로짓 `[7][vocab]`에서 드래프트 7개를 고른다.
    /// 반환: (토큰 7개, 행별 후보 16개 `(id, logit)`).
    pub fn select_path(&self, hn: &[f32], logits: &[f32], anchor: u32) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let v = self.vocab;
        let hp = self.hproj.apply(&hn[DF_H..], 7);
        let mut cands = Vec::new();
        for p in 0..7 {
            let lg = &logits[p * v..(p + 1) * v];
            let mut idx: Vec<u32> = (0..v as u32).collect();
            idx.select_nth_unstable_by(DF_TOPK - 1, |&a, &b| {
                lg[b as usize].partial_cmp(&lg[a as usize]).unwrap().then(a.cmp(&b))
            });
            let mut top: Vec<(u32, f32)> = idx[..DF_TOPK].iter().map(|&i| (i, lg[i as usize])).collect();
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            cands.push(top);
        }
        let mut prev = anchor;
        let mut path = Vec::new();
        for p in 0..7 {
            let mut best = (f64::NEG_INFINITY, 0u32);
            for &(id, lg) in &cands[p] {
                let (pr, sr) = (
                    &self.pred[prev as usize * DF_RANK..(prev as usize + 1) * DF_RANK],
                    &self.succ[id as usize * DF_RANK..(id as usize + 1) * DF_RANK],
                );
                let mut dot = 0f64;
                for r in 0..DF_RANK {
                    dot += (bf16_to_f32(pr[r]) as f64 * hp[p * DF_RANK + r] as f64) * bf16_to_f32(sr[r]) as f64;
                }
                let sc = lg as f64 + dot;
                if sc > best.0 {
                    best = (sc, id);
                }
            }
            path.push(best.1);
            prev = best.1;
        }
        (path, cands)
    }

    /// 타깃 `lm_head`(원본 기저 복원)로 행 1..7의 로짓 `[7][vocab]`을 계산한다(회전 없는 독립 경로).
    pub fn logits_ref(model_fq: &FitqFileRef, hn: &[f32], vocab: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0f32; 7 * vocab];
        const CH: usize = 4096;
        let mut lo = 0;
        while lo < vocab {
            let hi = (lo + CH).min(vocab);
            let w = model_fq.decode_plain8_rows("lm_head.weight", lo, hi)?;
            for r in 0..7 {
                let x = &hn[(r + 1) * DF_H..(r + 2) * DF_H];
                for (i, row) in w.chunks_exact(DF_H).enumerate() {
                    let mut a = 0f64;
                    for c in 0..DF_H {
                        a += row[c] as f64 * x[c] as f64;
                    }
                    out[r * vocab + lo + i] = a as f32;
                }
            }
            lo = hi;
        }
        Ok(out)
    }

    pub fn tensor_names_ok(&self) -> HashMap<&'static str, usize> {
        HashMap::from([("layers", self.layers.len()), ("vocab", self.vocab)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visibility_is_causal_with_2048_window() {
        // 앵커 s=100: 행 0은 자기 위치(100)와 과거만, 행 3은 위치 103까지
        assert!(key_visible(100, 0, 100));
        assert!(!key_visible(100, 0, 101));
        assert!(key_visible(100, 3, 103));
        assert!(!key_visible(100, 3, 104));
        // 윈도 경계: 행 t의 가장 오래된 가시 키는 s+t-2047
        assert!(key_visible(5000, 0, 5000 - 2047));
        assert!(!key_visible(5000, 0, 5000 - 2048));
        assert!(key_visible(5000, 7, 5007 - 2047));
        assert!(!key_visible(5000, 7, 5007 - 2048));
        // 짧은 컨텍스트(윈도 미도달): 위치 0부터 전부
        assert!(key_visible(10, 0, 0));
    }

    #[test]
    fn accept_len_covers_k1_to_k8() {
        let w = [10u32, 11, 12, 13, 14, 15, 16, 17];
        // 전부 거절 → k=1
        assert_eq!(accept_len(&w, &[99, 0, 0, 0, 0, 0, 0, 0]), 1);
        // 부분 수락: g[0]=w[1], g[1]=w[2], g[2]≠w[3] → a=2 → k=3
        assert_eq!(accept_len(&w, &[11, 12, 99, 0, 0, 0, 0, 0]), 3);
        // 전부 수락 → k=8, 보너스 = g[7]
        assert_eq!(accept_len(&w, &[11, 12, 13, 14, 15, 16, 17, 55]), 8);
        // 가운데 어긋나면 이후 일치는 무시
        assert_eq!(accept_len(&w, &[11, 99, 13, 14, 15, 16, 17, 55]), 2);
        for k in 1..=8usize {
            let mut g = vec![0u32; 8];
            for i in 0..k - 1 {
                g[i] = w[i + 1];
            }
            g[k - 1] = 7777;
            assert_eq!(accept_len(&w, &g), k);
        }
    }

    #[test]
    fn rope_preserves_norm_and_pos0_is_identity() {
        let mut v: Vec<f32> = (0..128).map(|i| (i as f32 * 0.37).sin()).collect();
        let orig = v.clone();
        rope128(&mut v, 0);
        for (a, b) in v.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-7);
        }
        rope128(&mut v, 1234);
        let n0: f64 = orig.iter().map(|&x| (x as f64).powi(2)).sum();
        let n1: f64 = v.iter().map(|&x| (x as f64).powi(2)).sum();
        assert!((n0 - n1).abs() / n0 < 1e-6);
    }

    #[test]
    fn rms_uses_plain_weight_not_one_plus() {
        let x = vec![3.0f32, 4.0];
        let w = vec![1.0f32, 2.0];
        let y = rms_row(&x, &w);
        let inv = 1.0 / ((9.0 + 16.0) / 2.0 + DF_EPS).sqrt();
        assert!((y[0] as f64 - 3.0 * inv).abs() < 1e-6);
        assert!((y[1] as f64 - 8.0 * inv).abs() < 1e-6);
    }

    #[test]
    fn dynamic_conv_matches_definition() {
        // 행 t의 o=0 탭은 자기 행, o=1 탭은 직전 행(첫 행 제외). base/dyn 값을 구분 가능하게 둔다.
        let mut x = vec![0f32; 2 * DF_H];
        for (i, v) in x.iter_mut().enumerate() {
            *v = 1.0 + (i % 7) as f32;
        }
        let mut dyn_ = vec![0f32; 8 * 512];
        for (i, v) in dyn_.iter_mut().enumerate() {
            *v = 0.01 * ((i % 13) as f32);
        }
        let base: Vec<f32> = (0..2 * 2 * DF_H).map(|i| 0.5 + 0.001 * (i % 31) as f32).collect();
        let out = DrafterRef::conv(&x, &dyn_, 1, &base);
        let c = 37usize;
        let g = c / 16;
        let want0 = (base[2 * DF_H + c] as f64 + dyn_[256 + g] as f64) * x[c] as f64;
        assert!((out[c] as f64 - want0).abs() < 1e-5);
        let t = 1usize;
        let want1 = (base[2 * DF_H + c] as f64 + dyn_[t * 512 + 256 + g] as f64) * x[DF_H + c] as f64
            + (base[3 * DF_H + c] as f64 + dyn_[t * 512 + 256 + 128 + g] as f64) * x[c] as f64;
        assert!((out[DF_H + c] as f64 - want1).abs() < 1e-4);
    }
}
