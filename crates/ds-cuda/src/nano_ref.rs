//! Phase 1-4 Nano 95B 핵심 커널 CPU 참조 구현과 런치 계산기.
//!
//! `kernels/sm86/sdsa_gdp.cu`의 3개 커널과 동일한 수치 규칙을 CPU에서
//! 검증한다.
//!
//! - [`sdsa_blockmax_topk_ref`]: 64키 타일 block-max 기반 2단계 무손실
//!   Top-2048 선별(동점 다발 시 전체 스캔 폴백, 점수 내림차순/인덱스
//!   오름차순의 결정적 정렬).
//! - [`relu2_clamped_q8_1_ref`]: `ReLU²(clamp)` → Q8_1(32원소 블록)
//!   동적 대칭 INT8 양자화 단일 패스 융합.
//! - [`gdp_scan_prompt_sm86_ref`]: 8레인/행 GDP 선형 재귀 스캔
//!   (`state[c] = gate * state[c] + k * v[c]`, `out = state`).

use std::cmp::Ordering;

use crate::ops_ref::{KernelError, KernelLaunch};

/// SDSA block-max 타일 크기(키 수).
pub const SDSA_TILE_KEYS: usize = 64;
/// SDSA Top-K 최대 크기.
pub const SDSA_MAX_TOPK: usize = 2048;
/// 후보 타일 폴백 배수: 후보 타일 수가 `4 * K`를 넘으면 전체 스캔.
pub const SDSA_CAND_TILE_MULT: usize = 4;
/// SDSA Top-K 커널 블록 스레드 수.
pub const SDSA_TOPK_BLOCK_THREADS: u32 = 256;

/// Q8_1 1블록 원소 수.
pub const RELU2_Q8_1_BLOCK: usize = 32;
/// ReLU² Q8_1 커널 블록당 워프 수.
pub const RELU2_Q8_1_WARPS_PER_BLOCK: u32 = 8;
/// ReLU² Q8_1 커널 블록 스레드 수.
pub const RELU2_Q8_1_BLOCK_THREADS: u32 = 256;

/// GDP 스캔 행당 레인 수.
pub const GDP_LANES_PER_ROW: usize = 8;
/// GDP 스캔 블록당 처리 행 수.
pub const GDP_ROWS_PER_BLOCK: usize = 32;
/// GDP 스캔 블록 스레드 수(32행 * 8레인).
pub const GDP_BLOCK_THREADS: u32 = 256;
/// GDP 스캔 레인당 최대 열 수(이중 버퍼 48 KiB 한도).
pub const GDP_MAX_COLS_PER_LANE: usize = 24;
/// GDP 스캔 최대 행 폭(8레인 * 24열).
pub const GDP_MAX_WIDTH: usize = GDP_LANES_PER_ROW * GDP_MAX_COLS_PER_LANE;
/// GDP 스캔 동적 공유 메모리 기본 상한(48 KiB).
pub const GDP_MAX_SHARED_BYTES: u32 = 48 * 1024;

/// SDSA block-max Top-K CPU 참조 출력.
#[derive(Debug, Clone, PartialEq)]
pub struct TopKOutput {
    /// `[rows, topk]` 선택 인덱스(부족분은 -1).
    pub indices: Vec<i32>,
    /// `[rows, topk]` 선택 점수(부족분은 `-∞`).
    pub scores: Vec<f32>,
    /// 임의의 행이 동점 다발 등으로 전체 스캔 폴백을 사용했는지 여부.
    pub fallback_full_scan: bool,
}

/// ReLU² clamp + Q8_1 CPU 참조 출력.
#[derive(Debug, Clone, PartialEq)]
pub struct Q8_1Output {
    /// `[rows, cols]` 양자화 INT8 값.
    pub q: Vec<i8>,
    /// `[rows, ceil(cols/32)]` 블록 스케일 `d = absmax / 127`.
    pub d: Vec<f32>,
    /// `[rows, ceil(cols/32)]` 블록 합 `s = d * sum(q)`.
    pub s: Vec<f32>,
}

/// GDP 스캔 CPU 참조 출력.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpScanOutput {
    /// `[rows, steps, width]` 각 스텝 갱신 직후 상태.
    pub out: Vec<f32>,
    /// `[rows, width]` 마지막 스텝 이후 상태.
    pub state_out: Vec<f32>,
}

fn err(message: impl Into<String>) -> KernelError {
    KernelError {
        message: message.into(),
    }
}

fn round_ties_even_f32(value: f32) -> f32 {
    if !value.is_finite() {
        return value;
    }
    let floor = value.floor();
    let diff = value - floor;
    if diff > 0.5 {
        floor + 1.0
    } else if diff < 0.5 {
        floor
    } else if (floor % 2.0) == 0.0 {
        floor
    } else {
        floor + 1.0
    }
}

/// `ReLU²(clamp(x, [-clamp, clamp]))` 스칼라 참조.
pub fn relu2_clamped_scalar(x: f32, clamp: f32) -> f32 {
    let c = if clamp > 0.0 { clamp } else { 0.0 };
    let v = x.clamp(-c, c).max(0.0);
    v * v
}

/// `sdsa_blockmax_topk_kernel` CPU 참조.
///
/// 1단계: 64키 타일별 최대값 계산.
/// 2단계: 타일 최대값의 K번째 값(`tau`) 이상인 타일만 후보로 남기고,
/// 후보 타일 수가 `4*K`를 넘거나 타일 수가 K보다 작으면 전체 키를
/// 스캔한다(동점 다발 폴백). 최종 결과는 점수 내림차순, 동점 시 인덱스
/// 오름차순으로 정렬하며 `n_keys < topk`인 경우 나머지를 `-1`/`-∞`로
/// 채운다.
pub fn sdsa_blockmax_topk_ref(
    scores: &[f32],
    rows: usize,
    n_keys: usize,
    topk: usize,
) -> Result<TopKOutput, KernelError> {
    if rows == 0 {
        return Err(err("rows는 1 이상이어야 합니다"));
    }
    if n_keys == 0 {
        return Err(err("n_keys는 1 이상이어야 합니다"));
    }
    if topk == 0 || topk > SDSA_MAX_TOPK {
        return Err(err(format!(
            "topk({topk})는 1..={SDSA_MAX_TOPK} 범위여야 합니다"
        )));
    }
    let expected = rows
        .checked_mul(n_keys)
        .ok_or_else(|| err("rows * n_keys 오버플로"))?;
    if scores.len() != expected {
        return Err(err(format!(
            "scores 길이({})가 rows*n_keys({expected})와 다릅니다",
            scores.len()
        )));
    }

    let out_len = rows
        .checked_mul(topk)
        .ok_or_else(|| err("rows * topk 오버플로"))?;
    let mut out_indices = vec![-1i32; out_len];
    let mut out_scores = vec![f32::NEG_INFINITY; out_len];
    let mut any_fallback = false;
    let num_tiles = n_keys.div_ceil(SDSA_TILE_KEYS);
    let k_eff = topk.min(n_keys);

    for row in 0..rows {
        let base = row * n_keys;
        let row_scores = &scores[base..base + n_keys];

        let mut tile_max = vec![f32::NEG_INFINITY; num_tiles];
        for (t, slot) in tile_max.iter_mut().enumerate() {
            let start = t * SDSA_TILE_KEYS;
            let end = (start + SDSA_TILE_KEYS).min(n_keys);
            let mut m = f32::NEG_INFINITY;
            for &v in &row_scores[start..end] {
                if v.total_cmp(&m) == Ordering::Greater {
                    m = v;
                }
            }
            *slot = m;
        }

        let mut fallback = num_tiles < k_eff;
        let mut live_tile = vec![true; num_tiles];
        if !fallback {
            let mut tm = tile_max.clone();
            tm.sort_by(|a, b| b.total_cmp(a));
            let tau = tm[k_eff - 1];
            let cand_tiles = tile_max
                .iter()
                .filter(|m| m.total_cmp(&tau) != Ordering::Less)
                .count();
            if cand_tiles > k_eff * SDSA_CAND_TILE_MULT {
                fallback = true;
            } else {
                for (t, &m) in tile_max.iter().enumerate() {
                    live_tile[t] = m.total_cmp(&tau) != Ordering::Less;
                }
            }
        }
        any_fallback |= fallback;

        let mut cand: Vec<(usize, f32)> = (0..n_keys)
            .filter(|&i| live_tile[i / SDSA_TILE_KEYS])
            .map(|i| (i, row_scores[i]))
            .collect();
        cand.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.cmp(&b.0))
        });

        let out_base = row * topk;
        for (j, &(idx, val)) in cand.iter().take(k_eff).enumerate() {
            out_indices[out_base + j] = idx as i32;
            out_scores[out_base + j] = val;
        }
    }

    Ok(TopKOutput {
        indices: out_indices,
        scores: out_scores,
        fallback_full_scan: any_fallback,
    })
}

/// `relu2_clamped_q8_1_kernel` CPU 참조.
///
/// 각 32원소 블록(마지막 블록은 0 패딩)에서
/// `y = ReLU(clamp(x, -clamp, clamp))²`를 계산한 뒤
/// `d = max|y| / 127`, `q = RNE(y / d)`(`[-127, 127]` 클램프),
/// `s = d * sum(q)`를 반환한다. 블록 최대값이 0이면 `d=s=0`, `q=0`이다.
pub fn relu2_clamped_q8_1_ref(
    x: &[f32],
    rows: usize,
    cols: usize,
    clamp: f32,
) -> Result<Q8_1Output, KernelError> {
    if rows == 0 || cols == 0 {
        return Err(err("rows와 cols는 1 이상이어야 합니다"));
    }
    if !clamp.is_finite() || clamp < 0.0 {
        return Err(err("clamp는 0 이상의 유한값이어야 합니다"));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| err("rows * cols 오버플로"))?;
    if x.len() != expected {
        return Err(err(format!(
            "x 길이({})가 rows*cols({expected})와 다릅니다",
            x.len()
        )));
    }

    let blocks_per_row = cols.div_ceil(RELU2_Q8_1_BLOCK);
    let total_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| err("rows * blocks_per_row 오버플로"))?;
    let mut q_out = vec![0i8; expected];
    let mut d_out = vec![0.0f32; total_blocks];
    let mut s_out = vec![0.0f32; total_blocks];

    for row in 0..rows {
        for b in 0..blocks_per_row {
            let col_base = b * RELU2_Q8_1_BLOCK;
            let mut vals = [0.0f32; RELU2_Q8_1_BLOCK];
            let mut absmax = 0.0f32;
            for lane in 0..RELU2_Q8_1_BLOCK {
                let col = col_base + lane;
                if col < cols {
                    let y = relu2_clamped_scalar(x[row * cols + col], clamp);
                    vals[lane] = y;
                    absmax = absmax.max(y.abs());
                }
            }
            let d = absmax / 127.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut qsum = 0i32;
            for lane in 0..RELU2_Q8_1_BLOCK {
                let col = col_base + lane;
                if col >= cols {
                    continue;
                }
                let q = if d > 0.0 {
                    let r = round_ties_even_f32(vals[lane] * inv_d);
                    r.clamp(-127.0, 127.0) as i32
                } else {
                    0
                };
                q_out[row * cols + col] = q as i8;
                qsum += q;
            }
            let bidx = row * blocks_per_row + b;
            d_out[bidx] = d;
            s_out[bidx] = d * qsum as f32;
        }
    }

    Ok(Q8_1Output {
        q: q_out,
        d: d_out,
        s: s_out,
    })
}

/// `gdp_scan_prompt_sm86_kernel` CPU 참조.
///
/// 입력 레이아웃은 `k: [rows, steps]`, `gate: [rows, steps]`,
/// `v: [rows, steps, width]`, `state_in: [rows, width]`이다.
/// 각 행/열에 대해 `state = gate * state + k * v`, `out = state`를
/// 스텝 순서대로 반복한다.
pub fn gdp_scan_prompt_sm86_ref(
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    state_in: &[f32],
    rows: usize,
    steps: usize,
    width: usize,
) -> Result<GdpScanOutput, KernelError> {
    if rows == 0 || steps == 0 || width == 0 {
        return Err(err("rows, steps, width는 1 이상이어야 합니다"));
    }
    if width > GDP_MAX_WIDTH {
        return Err(err(format!(
            "width({width})가 최대 지원 폭({GDP_MAX_WIDTH})을 초과합니다"
        )));
    }
    let ks_len = rows
        .checked_mul(steps)
        .ok_or_else(|| err("rows * steps 오버플로"))?;
    let vs_len = ks_len
        .checked_mul(width)
        .ok_or_else(|| err("rows * steps * width 오버플로"))?;
    let state_len = rows
        .checked_mul(width)
        .ok_or_else(|| err("rows * width 오버플로"))?;
    if k.len() != ks_len {
        return Err(err(format!(
            "k 길이({})가 rows*steps({ks_len})와 다릅니다",
            k.len()
        )));
    }
    if gate.len() != ks_len {
        return Err(err(format!(
            "gate 길이({})가 rows*steps({ks_len})와 다릅니다",
            gate.len()
        )));
    }
    if v.len() != vs_len {
        return Err(err(format!(
            "v 길이({})가 rows*steps*width({vs_len})와 다릅니다",
            v.len()
        )));
    }
    if state_in.len() != state_len {
        return Err(err(format!(
            "state_in 길이({})가 rows*width({state_len})와 다릅니다",
            state_in.len()
        )));
    }

    let mut out = vec![0.0f32; vs_len];
    let mut state_out = vec![0.0f32; state_len];
    for row in 0..rows {
        let row_state = row * width;
        let mut state = state_in[row_state..row_state + width].to_vec();
        let row_ks = row * steps;
        for t in 0..steps {
            let idx = row_ks + t;
            let g = gate[idx];
            let kk = k[idx];
            let v_base = idx * width;
            let out_base = idx * width;
            for c in 0..width {
                let val = g * state[c] + kk * v[v_base + c];
                state[c] = val;
                out[out_base + c] = val;
            }
        }
        state_out[row_state..row_state + width].copy_from_slice(&state);
    }

    Ok(GdpScanOutput { out, state_out })
}

/// `sdsa_blockmax_topk_kernel` 런치 계산기(블록 1개 = 행 1개).
pub fn sdsa_blockmax_topk_launch(
    rows: usize,
    n_keys: usize,
    topk: usize,
) -> Result<KernelLaunch, KernelError> {
    if rows == 0 {
        return Err(err("rows는 1 이상이어야 합니다"));
    }
    if n_keys == 0 {
        return Err(err("n_keys는 1 이상이어야 합니다"));
    }
    if topk == 0 || topk > SDSA_MAX_TOPK {
        return Err(err(format!(
            "topk({topk})는 1..={SDSA_MAX_TOPK} 범위여야 합니다"
        )));
    }
    if rows > i32::MAX as usize {
        return Err(err("그리드 크기가 CUDA 한도를 초과했습니다"));
    }
    Ok(KernelLaunch {
        grid_x: rows as u32,
        block_x: SDSA_TOPK_BLOCK_THREADS,
        shared_mem_bytes: 0,
    })
}

/// `relu2_clamped_q8_1_kernel` 런치 계산기(워프 1개 = 32원소 블록 1개).
pub fn relu2_clamped_q8_1_launch(
    rows: usize,
    cols: usize,
    clamp: f32,
) -> Result<KernelLaunch, KernelError> {
    if rows == 0 || cols == 0 {
        return Err(err("rows와 cols는 1 이상이어야 합니다"));
    }
    if !clamp.is_finite() || clamp < 0.0 {
        return Err(err("clamp는 0 이상의 유한값이어야 합니다"));
    }
    let blocks_per_row = cols.div_ceil(RELU2_Q8_1_BLOCK);
    let total_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| err("총 블록 수 오버플로"))?;
    let grid = total_blocks.div_ceil(RELU2_Q8_1_WARPS_PER_BLOCK as usize);
    if grid > i32::MAX as usize {
        return Err(err("그리드 크기가 CUDA 한도를 초과했습니다"));
    }
    Ok(KernelLaunch {
        grid_x: grid as u32,
        block_x: RELU2_Q8_1_BLOCK_THREADS,
        shared_mem_bytes: 0,
    })
}

/// `gdp_scan_prompt_sm86_kernel` 런치 계산기.
pub fn gdp_scan_prompt_sm86_launch(
    rows: usize,
    steps: usize,
    width: usize,
) -> Result<KernelLaunch, KernelError> {
    if rows == 0 || steps == 0 || width == 0 {
        return Err(err("rows, steps, width는 1 이상이어야 합니다"));
    }
    if width > GDP_MAX_WIDTH {
        return Err(err(format!(
            "width({width})가 최대 지원 폭({GDP_MAX_WIDTH})을 초과합니다"
        )));
    }
    let grid = rows.div_ceil(GDP_ROWS_PER_BLOCK);
    if grid > i32::MAX as usize {
        return Err(err("그리드 크기가 CUDA 한도를 초과했습니다"));
    }
    let shared = (2usize)
        .checked_mul(GDP_ROWS_PER_BLOCK)
        .and_then(|v| v.checked_mul(width))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| err("공유 메모리 크기 오버플로"))?;
    if shared > GDP_MAX_SHARED_BYTES as usize {
        return Err(err(format!(
            "동적 공유 메모리({shared} B)가 한도({GDP_MAX_SHARED_BYTES} B)를 초과합니다"
        )));
    }
    Ok(KernelLaunch {
        grid_x: grid as u32,
        block_x: GDP_BLOCK_THREADS,
        shared_mem_bytes: shared as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_topk(row_scores: &[f32], topk: usize) -> (Vec<i32>, Vec<f32>) {
        let mut idx: Vec<usize> = (0..row_scores.len()).collect();
        idx.sort_by(|&a, &b| {
            row_scores[b]
                .total_cmp(&row_scores[a])
                .then_with(|| a.cmp(&b))
        });
        let mut out_idx = vec![-1i32; topk];
        let mut out_val = vec![f32::NEG_INFINITY; topk];
        for (j, &i) in idx.iter().take(topk).enumerate() {
            out_idx[j] = i as i32;
            out_val[j] = row_scores[i];
        }
        (out_idx, out_val)
    }

    #[test]
    fn sdsa_blockmax_topk_small_ties_match_bruteforce() {
        let rows = 2usize;
        let n_keys = 300usize;
        let topk = 64usize;
        let mut scores = vec![0.0f32; rows * n_keys];
        for r in 0..rows {
            for i in 0..n_keys {
                let base = (i % 17) as f32;
                scores[r * n_keys + i] = if r == 0 { base } else { -base };
            }
        }
        let out = sdsa_blockmax_topk_ref(&scores, rows, n_keys, topk).unwrap();
        assert_eq!(out.indices.len(), rows * topk);
        assert_eq!(out.scores.len(), rows * topk);
        // 짧은 문맥(num_tiles=5 < 64)은 전체 스캔 폴백.
        assert!(out.fallback_full_scan);
        for r in 0..rows {
            let (ei, ev) = brute_topk(&scores[r * n_keys..(r + 1) * n_keys], topk);
            let got_i = &out.indices[r * topk..(r + 1) * topk];
            let got_v = &out.scores[r * topk..(r + 1) * topk];
            assert_eq!(got_i, &ei[..], "row {r} 인덱스 불일치");
            assert_eq!(got_v, &ev[..], "row {r} 점수 불일치");
            // 동점 구간은 인덱스 오름차순이어야 한다.
            for j in 1..topk {
                if got_v[j - 1] == got_v[j] {
                    assert!(
                        got_i[j - 1] < got_i[j],
                        "row {r} 동점 인덱스 순서 오류: {j}"
                    );
                }
            }
        }
    }

    #[test]
    fn sdsa_blockmax_topk_prunes_long_context_losslessly() {
        let rows = 1usize;
        let n_keys = 64 * 1024; // 1024 타일
        let topk = 256usize;
        let mut scores = vec![0.0f32; n_keys];
        let mut x = 0x1234_5678u32;
        for v in scores.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = ((x >> 8) as f32) / 16_777_216.0;
        }
        let out = sdsa_blockmax_topk_ref(&scores, rows, n_keys, topk).unwrap();
        assert!(!out.fallback_full_scan, "블록 사전 탈락 경로여야 한다");
        let (ei, ev) = brute_topk(&scores, topk);
        assert_eq!(out.indices, ei);
        assert_eq!(out.scores, ev);
    }

    #[test]
    fn sdsa_blockmax_topk_tie_flood_falls_back_and_short_input_pads() {
        // 동점 다발: 모든 점수가 같고 타일 수(600) > 4*128(512) → 폴백.
        let n_keys = 64 * 600;
        let topk = 128usize;
        let scores = vec![7.0f32; n_keys];
        let out = sdsa_blockmax_topk_ref(&scores, 1, n_keys, topk).unwrap();
        assert!(out.fallback_full_scan);
        for j in 0..topk {
            assert_eq!(out.indices[j], j as i32);
            assert_eq!(out.scores[j], 7.0);
        }

        // n_keys < topk: 부족분은 -1 / -∞로 채운다.
        let short = [3.0f32, 9.0, 1.0, 9.0, -2.0];
        let out_short = sdsa_blockmax_topk_ref(&short, 1, 5, 8).unwrap();
        assert!(out_short.fallback_full_scan);
        let (ei, ev) = brute_topk(&short, 8);
        assert_eq!(out_short.indices, ei);
        assert_eq!(out_short.scores, ev);
        assert_eq!(out_short.indices[5..], [-1, -1, -1]);
        assert!(out_short.scores[5..]
            .iter()
            .all(|v| *v == f32::NEG_INFINITY));
    }

    #[test]
    fn sdsa_blockmax_topk_validation() {
        let scores = vec![1.0f32; 8];
        assert!(sdsa_blockmax_topk_ref(&scores, 0, 8, 4).is_err());
        assert!(sdsa_blockmax_topk_ref(&scores, 1, 0, 4).is_err());
        assert!(sdsa_blockmax_topk_ref(&scores, 1, 8, 0).is_err());
        assert!(sdsa_blockmax_topk_ref(&scores, 1, 8, SDSA_MAX_TOPK + 1).is_err());
        assert!(sdsa_blockmax_topk_ref(&scores, 1, 7, 4).is_err());
        assert!(sdsa_blockmax_topk_ref(&scores, 2, 8, 4).is_err());
    }

    #[test]
    fn relu2_clamped_q8_1_known_vector() {
        // clamp=4: [3,-2,0,1,4,5] → ReLU² → [9,0,0,1,16,16]
        // absmax=16, d=16/127, q=[71,0,0,8,127,127]
        let x = [3.0f32, -2.0, 0.0, 1.0, 4.0, 5.0];
        let out = relu2_clamped_q8_1_ref(&x, 1, 6, 4.0).unwrap();
        assert_eq!(out.q, vec![71, 0, 0, 8, 127, 127]);
        assert_eq!(out.d.len(), 1);
        assert_eq!(out.s.len(), 1);
        assert!((out.d[0] - 16.0 / 127.0).abs() < 1e-7);
        let qsum: i32 = out.q.iter().map(|&q| q as i32).sum();
        assert!((out.s[0] - out.d[0] * qsum as f32).abs() < 1e-7);
    }

    #[test]
    fn relu2_clamped_q8_1_error_bounds_and_padding() {
        let rows = 3usize;
        let cols = 37usize;
        let clamp = 4.0f32;
        let mut x = vec![0.0f32; rows * cols];
        let pattern = [-9.0f32, -1.0, -0.25, 0.0, 0.5, 1.0, 2.5, 3.75, 4.0, 9.0];
        for r in 0..rows {
            for c in 0..cols {
                x[r * cols + c] = if r == 1 {
                    0.0
                } else {
                    pattern[(r * 7 + c) % pattern.len()] * if r == 2 { 0.25 } else { 1.0 }
                };
            }
        }
        let out = relu2_clamped_q8_1_ref(&x, rows, cols, clamp).unwrap();
        let blocks_per_row = cols.div_ceil(RELU2_Q8_1_BLOCK);
        assert_eq!(out.q.len(), rows * cols);
        assert_eq!(out.d.len(), rows * blocks_per_row);
        assert_eq!(out.s.len(), rows * blocks_per_row);

        // clamp/ReLU² 단조성 및 음수 0.
        assert_eq!(out.q[0], 0);
        assert_eq!(out.q[1], 0);

        for r in 0..rows {
            for b in 0..blocks_per_row {
                let bidx = r * blocks_per_row + b;
                let d = out.d[bidx];
                let col_start = b * RELU2_Q8_1_BLOCK;
                let col_end = (col_start + RELU2_Q8_1_BLOCK).min(cols);
                let mut sum_q = 0i32;
                let mut max_y = 0.0f32;
                for c in col_start..col_end {
                    let y = relu2_clamped_scalar(x[r * cols + c], clamp);
                    max_y = max_y.max(y);
                    let q = out.q[r * cols + c] as i32;
                    assert!((-127..=127).contains(&q));
                    sum_q += q;
                }
                if max_y == 0.0 {
                    assert_eq!(d, 0.0);
                    assert_eq!(out.s[bidx], 0.0);
                } else {
                    assert!(d > 0.0);
                    assert!((d - max_y / 127.0).abs() <= 1e-6);
                    // 양자화 오차는 스텝의 절반 이하(RNE).
                    let half_step = d * 0.5 + 1e-4;
                    for c in col_start..col_end {
                        let y = relu2_clamped_scalar(x[r * cols + c], clamp);
                        let q = out.q[r * cols + c] as f32;
                        assert!(
                            (q * d - y).abs() <= half_step,
                            "r={r} c={c} y={y} deq={} d={d}",
                            q * d
                        );
                    }
                }
                assert!((out.s[bidx] - d * sum_q as f32).abs() <= 1e-5);
            }
        }
    }

    #[test]
    fn relu2_clamped_q8_1_zero_and_validation() {
        let out = relu2_clamped_q8_1_ref(&[-1.0, -2.0, 0.0, 1.0], 1, 4, 2.0).unwrap();
        assert_eq!(out.q[0], 0);
        assert_eq!(out.q[1], 0);
        assert_eq!(out.q[2], 0);
        assert!(out.q[3] > 0);
        assert!(out.d[0] > 0.0);

        let zeros = relu2_clamped_q8_1_ref(&[0.0; 32], 1, 32, 1.0).unwrap();
        assert!(zeros.q.iter().all(|&q| q == 0));
        assert_eq!(zeros.d, vec![0.0]);
        assert_eq!(zeros.s, vec![0.0]);

        assert!(relu2_clamped_q8_1_ref(&[0.0; 4], 0, 4, 1.0).is_err());
        assert!(relu2_clamped_q8_1_ref(&[0.0; 4], 1, 0, 1.0).is_err());
        assert!(relu2_clamped_q8_1_ref(&[0.0; 4], 1, 4, -1.0).is_err());
        assert!(relu2_clamped_q8_1_ref(&[0.0; 4], 1, 4, f32::NAN).is_err());
        assert!(relu2_clamped_q8_1_ref(&[0.0; 3], 1, 4, 1.0).is_err());
    }

    #[test]
    fn gdp_scan_recurrence_matches_manual_and_closed_form() {
        let rows = 2usize;
        let steps = 4usize;
        let width = 5usize;
        let k: Vec<f32> = (0..rows * steps)
            .map(|i| 0.1 + (i as f32) * 0.05)
            .collect();
        let gate: Vec<f32> = (0..rows * steps)
            .map(|i| 0.5 + ((i % 3) as f32) * 0.1)
            .collect();
        let v: Vec<f32> = (0..rows * steps * width)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.25)
            .collect();
        let state_in: Vec<f32> = (0..rows * width)
            .map(|i| (i as f32) * 0.5 - 1.0)
            .collect();
        let state_snapshot = state_in.clone();

        let out = gdp_scan_prompt_sm86_ref(
            &k, &v, &gate, &state_in, rows, steps, width,
        )
        .unwrap();

        let mut expected_state = state_in.clone();
        let mut expected_out = vec![0.0f32; rows * steps * width];
        for r in 0..rows {
            for t in 0..steps {
                let idx = r * steps + t;
                for c in 0..width {
                    let s = &mut expected_state[r * width + c];
                    *s = gate[idx] * *s + k[idx] * v[idx * width + c];
                    expected_out[idx * width + c] = *s;
                }
            }
        }
        assert_eq!(out.state_out, expected_state);
        for (a, b) in out.out.iter().zip(expected_out.iter()) {
            assert!((a - b).abs() <= 1e-6, "GDP 재귀 불일치: {a} vs {b}");
        }
        // state_in 입력은 변조되지 않는다.
        assert_eq!(state_in, state_snapshot);

        // 닫힌 형식: gate=1, k=1, v=1 → 각 스텝마다 +1 누적.
        let ones_k = vec![1.0f32; 6]; // rows=2, steps=3
        let ones_g = vec![1.0f32; 6];
        let ones_v = vec![1.0f32; 6]; // rows=2, steps=3, width=1
        let st0 = vec![0.0f32, 10.0];
        let closed =
            gdp_scan_prompt_sm86_ref(&ones_k, &ones_v, &ones_g, &st0, 2, 3, 1).unwrap();
        assert_eq!(closed.state_out, vec![3.0, 13.0]);
        assert_eq!(closed.out, vec![1.0, 2.0, 3.0, 11.0, 12.0, 13.0]);

        // gate=0 → 이전 상태 소거, k*v만 남는다.
        let zero_g = vec![0.0f32; 2];
        let gdp_zero = gdp_scan_prompt_sm86_ref(
            &[2.0, 3.0],
            &[4.0, 5.0],
            &zero_g,
            &[99.0],
            1,
            2,
            1,
        )
        .unwrap();
        assert_eq!(gdp_zero.out, vec![8.0, 15.0]);
        assert_eq!(gdp_zero.state_out, vec![15.0]);
    }

    #[test]
    fn gdp_scan_validation() {
        let k = vec![0.0f32; 4];
        let v = vec![0.0f32; 4];
        let g = vec![1.0f32; 4];
        let s = vec![0.0f32; 2];
        assert!(gdp_scan_prompt_sm86_ref(&k, &v, &g, &s, 2, 2, 1).is_ok());
        assert!(gdp_scan_prompt_sm86_ref(&k, &v, &g, &s, 0, 2, 1).is_err());
        assert!(gdp_scan_prompt_sm86_ref(&k, &v, &g, &s, 2, 0, 1).is_err());
        assert!(gdp_scan_prompt_sm86_ref(&k, &v, &g, &s, 2, 2, 0).is_err());
        assert!(gdp_scan_prompt_sm86_ref(&k, &v, &g, &s, 2, 2, 193).is_err());
        assert!(gdp_scan_prompt_sm86_ref(&k[..3], &v, &g, &s, 2, 2, 1).is_err());
        assert!(gdp_scan_prompt_sm86_ref(&k, &v[..3], &g, &s, 2, 2, 1).is_err());
        assert!(gdp_scan_prompt_sm86_ref(&k, &v, &g[..3], &s, 2, 2, 1).is_err());
        assert!(gdp_scan_prompt_sm86_ref(&k, &v, &g, &s[..1], 2, 2, 1).is_err());
    }

    #[test]
    fn launch_calculators_cover_boundaries() {
        let s = sdsa_blockmax_topk_launch(4, 1000, 64).unwrap();
        assert_eq!(s.grid_x, 4);
        assert_eq!(s.block_x, SDSA_TOPK_BLOCK_THREADS);
        assert_eq!(s.shared_mem_bytes, 0);
        assert!(sdsa_blockmax_topk_launch(0, 1000, 64).is_err());
        assert!(sdsa_blockmax_topk_launch(4, 0, 64).is_err());
        assert!(sdsa_blockmax_topk_launch(4, 1000, 0).is_err());
        assert!(sdsa_blockmax_topk_launch(4, 1000, SDSA_MAX_TOPK + 1).is_err());

        // cols=37 → 행당 2블록, 2행 → 총 4블록 → 8워프/블록이므로 1블록.
        let r1 = relu2_clamped_q8_1_launch(2, 37, 4.0).unwrap();
        assert_eq!(r1.grid_x, 1);
        assert_eq!(r1.block_x, RELU2_Q8_1_BLOCK_THREADS);
        // cols=33 → 행당 2블록, 9행 → 18블록 → ceil(18/8)=3.
        let r2 = relu2_clamped_q8_1_launch(9, 33, 4.0).unwrap();
        assert_eq!(r2.grid_x, 3);
        assert!(relu2_clamped_q8_1_launch(0, 32, 1.0).is_err());
        assert!(relu2_clamped_q8_1_launch(1, 0, 1.0).is_err());
        assert!(relu2_clamped_q8_1_launch(1, 32, -1.0).is_err());
        assert!(relu2_clamped_q8_1_launch(1, 32, f32::INFINITY).is_err());

        let g1 = gdp_scan_prompt_sm86_launch(33, 8, 16).unwrap();
        assert_eq!(g1.grid_x, 2);
        assert_eq!(g1.block_x, GDP_BLOCK_THREADS);
        assert_eq!(g1.shared_mem_bytes, (2 * 32 * 16 * 4) as u32);
        let g2 = gdp_scan_prompt_sm86_launch(1, 1, GDP_MAX_WIDTH).unwrap();
        assert_eq!(g2.shared_mem_bytes, GDP_MAX_SHARED_BYTES);
        assert!(gdp_scan_prompt_sm86_launch(1, 1, GDP_MAX_WIDTH + 1).is_err());
        assert!(gdp_scan_prompt_sm86_launch(0, 1, 16).is_err());
        assert!(gdp_scan_prompt_sm86_launch(1, 0, 16).is_err());
        assert!(gdp_scan_prompt_sm86_launch(1, 1, 0).is_err());
    }

    #[test]
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/sdsa_gdp.cu");
        assert!(src.contains("sdsa_blockmax_topk_kernel"));
        assert!(src.contains("relu2_clamped_q8_1_kernel"));
        assert!(src.contains("gdp_scan_prompt_sm86_kernel"));
        assert!(src.contains("#define SDSA_TILE_KEYS 64"));
        assert!(src.contains("#define SDSA_MAX_TOPK 2048"));
        assert!(src.contains("#define SDSA_CAND_TILE_MULT 4"));
        assert!(src.contains("#define GDP_LANES_PER_ROW 8"));
        assert!(src.contains("block_radix_select_kth"));
        assert!(src.contains("atomicAdd(&hist"));
        assert!(src.contains("__shfl_xor_sync"));
        assert!(src.contains("__float2int_rn"));
        assert!(src.contains("cp.async.ca.shared.global"));
        assert!(src.contains("cp.async.commit_group"));
        assert!(src.contains("cp.async.wait_group 0"));
        assert!(src.contains("tile_max_workspace"));
    }
}
