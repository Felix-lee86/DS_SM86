//! `kernels/sm86/embed_lmhead.cu` 커널 2종의 CPU 참조 구현과
//! 런치 파라미터 계산기.
//!
//! - [`token_embd_lookup_bf16_ref`]: `token_ids[rows]` → BF16 임베딩 테이블
//!   `[vocab, hidden]` 행 복사 → `hidden_out[rows, hidden]`(BF16 비트).
//! - [`lm_head_gemv_bf16_f32_ref`]: BF16 `hidden[K]` × BF16
//!   `output_weight[N, K]` → FP32 `logits[N]`.
//! - [`token_embd_lookup_nvfp4_ref`]: NVFP4 임베딩 테이블에서 행을 디코드해
//!   BF16 hidden을 만든다.
//! - [`lm_head_gemv_nvfp4_f32_ref`]: BF16 hidden × NVFP4 LM-head → FP32 logits.
//!
//! CUDA 커널과 동일하게 BF16 경로의 `hidden_dim`은 8의 배수(uint4 16B 정렬),
//! NVFP4 임베딩은 16의 배수, NVFP4 LM-head GEMV는 32의 배수여야 한다.

use crate::gemv_ref::nvfp4_gemv_m1_lut_f32_ref;
use crate::ops_ref::{KernelError, KernelLaunch};
use crate::swiglu_ref::{f32_to_bf16_bits, nvfp4_dequant_ref};

/// 임베딩 룩업 커널의 블록 스레드 수.
pub const EMBED_LOOKUP_BLOCK_THREADS: u32 = 256;
/// 임베딩 룩업 커널의 정적 공유 메모리(사용 없음).
pub const EMBED_LOOKUP_SHARED_BYTES: u32 = 0;
/// LM-Head GEMV 커널의 블록 스레드 수.
pub const LM_HEAD_BLOCK_THREADS: u32 = 256;
/// LM-Head GEMV 커널의 워프 수(블록 스레드 / 32).
pub const LM_HEAD_WARPS: u32 = LM_HEAD_BLOCK_THREADS / 32;
/// LM-Head GEMV 커널의 정적 공유 메모리(워프 합산 슬롯 8개 × f32).
pub const LM_HEAD_SHARED_BYTES: u32 = LM_HEAD_WARPS * 4;
/// LM-Head GEMV의 uint4 16B 정렬을 위한 `hidden_dim` 배수.
pub const LM_HEAD_VECTOR_WIDTH: usize = 8;
/// FP32 argmax 커널의 블록 스레드 수.
pub const ARGMAX_BLOCK_THREADS: u32 = 256;
/// FP32 argmax 커널의 워프 수.
pub const ARGMAX_WARPS_PER_BLOCK: u32 = ARGMAX_BLOCK_THREADS / 32;
/// FP32 argmax 커널의 공유 메모리 바이트(워프별 max f32 + idx u32).
pub const ARGMAX_SHARED_BYTES: u32 = ARGMAX_WARPS_PER_BLOCK * 8;

fn validate_lookup_shape(
    rows: usize,
    vocab: usize,
    hidden: usize,
) -> Result<(), KernelError> {
    if rows == 0 {
        return Err(KernelError {
            message: "rows는 1 이상이어야 합니다".to_string(),
        });
    }
    if vocab == 0 {
        return Err(KernelError {
            message: "vocab은 1 이상이어야 합니다".to_string(),
        });
    }
    if hidden == 0 {
        return Err(KernelError {
            message: "hidden은 1 이상이어야 합니다".to_string(),
        });
    }
    if rows > i32::MAX as usize || vocab > i32::MAX as usize || hidden > i32::MAX as usize {
        return Err(KernelError {
            message: "형상이 int32 범위를 초과했습니다".to_string(),
        });
    }
    Ok(())
}

fn validate_lm_head_shape(vocab: usize, hidden_dim: usize) -> Result<(), KernelError> {
    if vocab == 0 {
        return Err(KernelError {
            message: "vocab은 1 이상이어야 합니다".to_string(),
        });
    }
    if hidden_dim == 0 {
        return Err(KernelError {
            message: "hidden_dim은 1 이상이어야 합니다".to_string(),
        });
    }
    if hidden_dim % LM_HEAD_VECTOR_WIDTH != 0 {
        return Err(KernelError {
            message: "hidden_dim은 8의 배수여야 합니다(uint4 16B 정렬)".to_string(),
        });
    }
    if vocab > u32::MAX as usize || hidden_dim > i32::MAX as usize {
        return Err(KernelError {
            message: "형상이 CUDA 인덱스 범위를 초과했습니다".to_string(),
        });
    }
    Ok(())
}

/// `token_embd_lookup_bf16_kernel`의 BF16 비트 출력 참조.
///
/// `embed_table`은 `[vocab, hidden]` BF16 비트(`u16`), `token_ids`는 길이
/// `rows`의 토큰 ID다. 범위를 벗어난 토큰 ID는 0으로 채운다.
pub fn token_embd_lookup_bf16_ref(
    token_ids: &[i32],
    embed_table: &[u16],
    vocab: usize,
    hidden: usize,
) -> Result<Vec<u16>, KernelError> {
    let rows = token_ids.len();
    validate_lookup_shape(rows, vocab, hidden)?;
    let table_len = vocab
        .checked_mul(hidden)
        .ok_or_else(|| KernelError {
            message: "vocab * hidden 오버플로".to_string(),
        })?;
    if embed_table.len() != table_len {
        return Err(KernelError {
            message: format!(
                "embed_table 길이({})가 vocab*hidden({table_len})와 다릅니다",
                embed_table.len()
            ),
        });
    }

    let mut out = vec![0u16; rows * hidden];
    for (row, &token) in token_ids.iter().enumerate() {
        if token < 0 || token as usize >= vocab {
            continue; // 0으로 채움
        }
        let src = (token as usize) * hidden;
        let dst = row * hidden;
        out[dst..dst + hidden].copy_from_slice(&embed_table[src..src + hidden]);
    }
    Ok(out)
}

/// `lm_head_gemv_bf16_kernel`의 FP32 출력 참조(`output_weight[N, K]` 행 우선).
pub fn lm_head_gemv_bf16_f32_ref(
    hidden: &[u16],
    output_weight: &[u16],
    vocab: usize,
    hidden_dim: usize,
) -> Result<Vec<f32>, KernelError> {
    validate_lm_head_shape(vocab, hidden_dim)?;
    if hidden.len() != hidden_dim {
        return Err(KernelError {
            message: format!(
                "hidden 길이({})가 hidden_dim({hidden_dim})와 다릅니다",
                hidden.len()
            ),
        });
    }
    let weight_len = vocab.checked_mul(hidden_dim).ok_or_else(|| KernelError {
        message: "vocab * hidden_dim 오버플로".to_string(),
    })?;
    if output_weight.len() != weight_len {
        return Err(KernelError {
            message: format!(
                "output_weight 길이({})가 vocab*hidden_dim({weight_len})와 다릅니다",
                output_weight.len()
            ),
        });
    }

    let h: Vec<f32> = hidden
        .iter()
        .map(|&b| f32::from_bits((b as u32) << 16))
        .collect();
    let mut logits = vec![0.0_f32; vocab];
    for (n, slot) in logits.iter_mut().enumerate() {
        let wrow = &output_weight[n * hidden_dim..(n + 1) * hidden_dim];
        let mut acc = 0.0_f32;
        for k in 0..hidden_dim {
            let w = f32::from_bits((wrow[k] as u32) << 16);
            acc = w.mul_add(h[k], acc);
        }
        *slot = acc;
    }
    Ok(logits)
}

/// `token_embd_lookup_bf16_kernel` 런치 파라미터 계산기(행당 1블록).
pub fn token_embd_lookup_bf16_launch(
    rows: usize,
    vocab: usize,
    hidden: usize,
) -> Result<KernelLaunch, KernelError> {
    validate_lookup_shape(rows, vocab, hidden)?;
    Ok(KernelLaunch {
        grid_x: rows as u32,
        block_x: EMBED_LOOKUP_BLOCK_THREADS,
        shared_mem_bytes: EMBED_LOOKUP_SHARED_BYTES,
    })
}

/// `lm_head_gemv_bf16_kernel` 런치 파라미터 계산기(출력 채널당 1블록).
pub fn lm_head_gemv_bf16_launch(
    vocab: usize,
    hidden_dim: usize,
) -> Result<KernelLaunch, KernelError> {
    validate_lm_head_shape(vocab, hidden_dim)?;
    Ok(KernelLaunch {
        grid_x: vocab as u32,
        block_x: LM_HEAD_BLOCK_THREADS,
        shared_mem_bytes: LM_HEAD_SHARED_BYTES,
    })
}

/// NVFP4 임베딩 룩업 커널의 블록 스레드 수.
pub const NVFP4_EMBED_BLOCK_THREADS: u32 = 256;
/// NVFP4 LM-Head GEMV 커널의 블록당 워프 수(워프당 출력 채널 1행).
pub const NVFP4_LM_HEAD_WARPS_PER_BLOCK: u32 = 8;
/// NVFP4 LM-Head GEMV 커널의 블록 스레드 수(256스레드).
pub const NVFP4_LM_HEAD_BLOCK_THREADS: u32 = NVFP4_LM_HEAD_WARPS_PER_BLOCK * 32;
/// NVFP4 임베딩 룩업 커널의 동적 공유 메모리(정적 LUT 없음).
pub const NVFP4_EMBED_SHARED_BYTES: u32 = 0;
/// NVFP4 LM-Head GEMV 커널이 공유메모리에 캐시하는 BF16 x 타일 원소 수.
pub const NVFP4_LM_HEAD_X_TILE_ELEMS: u32 = 4096;
/// NVFP4 LM-Head GEMV 커널의 동적 공유 메모리(x 타일 BF16 4096원소 = 8KB).
pub const NVFP4_LM_HEAD_SHARED_BYTES: u32 = NVFP4_LM_HEAD_X_TILE_ELEMS * 2;

fn validate_lookup_nvfp4_shape(
    rows: usize,
    vocab: usize,
    hidden: usize,
) -> Result<(), KernelError> {
    validate_lookup_shape(rows, vocab, hidden)?;
    if hidden % 16 != 0 {
        return Err(KernelError {
            message: "hidden은 16의 배수여야 합니다(NVFP4 16원소 그룹)".to_string(),
        });
    }
    Ok(())
}

fn validate_lm_head_nvfp4_shape(vocab: usize, hidden_dim: usize) -> Result<(), KernelError> {
    if vocab == 0 || hidden_dim == 0 {
        return Err(KernelError {
            message: "vocab/hidden_dim은 1 이상이어야 합니다".to_string(),
        });
    }
    if hidden_dim % 32 != 0 {
        return Err(KernelError {
            message: "hidden_dim은 32의 배수여야 합니다(uint4 16B = E2M1 32원소)".to_string(),
        });
    }
    if vocab > i32::MAX as usize || hidden_dim > i32::MAX as usize {
        return Err(KernelError {
            message: "형상이 int32 범위를 초과했습니다".to_string(),
        });
    }
    Ok(())
}

/// `token_embd_lookup_nvfp4_kernel`의 BF16 비트 출력 참조.
///
/// `packed`는 `[vocab, hidden/2]`, `scales`는 `[vocab, hidden/16]` UE4M3 바이트다.
/// 범위를 벗어난 토큰 ID는 0으로 채운다.
pub fn token_embd_lookup_nvfp4_ref(
    token_ids: &[i32],
    packed: &[u8],
    scales: &[u8],
    vocab: usize,
    hidden: usize,
    tensor_scale: f32,
) -> Result<Vec<u16>, KernelError> {
    let rows = token_ids.len();
    validate_lookup_nvfp4_shape(rows, vocab, hidden)?;
    let packed_row = hidden / 2;
    let scale_row = hidden / 16;
    let packed_len = vocab.checked_mul(packed_row).ok_or_else(|| KernelError {
        message: "vocab * (hidden/2) 오버플로".to_string(),
    })?;
    let scale_len = vocab.checked_mul(scale_row).ok_or_else(|| KernelError {
        message: "vocab * (hidden/16) 오버플로".to_string(),
    })?;
    if packed.len() != packed_len {
        return Err(KernelError {
            message: format!(
                "packed 길이({})가 vocab*(hidden/2)({packed_len})와 다릅니다",
                packed.len()
            ),
        });
    }
    if scales.len() != scale_len {
        return Err(KernelError {
            message: format!(
                "scales 길이({})가 vocab*(hidden/16)({scale_len})와 다릅니다",
                scales.len()
            ),
        });
    }

    let mut out = vec![0u16; rows * hidden];
    for (row, &token) in token_ids.iter().enumerate() {
        if token < 0 || token as usize >= vocab {
            continue;
        }
        let t = token as usize;
        let deq = nvfp4_dequant_ref(
            &packed[t * packed_row..(t + 1) * packed_row],
            &scales[t * scale_row..(t + 1) * scale_row],
            1,
            hidden,
        );
        let dst = &mut out[row * hidden..(row + 1) * hidden];
        for (slot, v) in dst.iter_mut().zip(deq.iter()) {
            *slot = f32_to_bf16_bits(*v * tensor_scale);
        }
    }
    Ok(out)
}

/// `lm_head_gemv_nvfp4_f32_kernel`의 FP32 출력 참조(`[N, K]` NVFP4 행 우선).
pub fn lm_head_gemv_nvfp4_f32_ref(
    hidden: &[u16],
    packed: &[u8],
    scales: &[u8],
    vocab: usize,
    hidden_dim: usize,
    tensor_scale: f32,
) -> Result<Vec<f32>, KernelError> {
    validate_lm_head_nvfp4_shape(vocab, hidden_dim)?;
    if hidden.len() != hidden_dim {
        return Err(KernelError {
            message: format!(
                "hidden 길이({})가 hidden_dim({hidden_dim})와 다릅니다",
                hidden.len()
            ),
        });
    }
    let packed_len = vocab
        .checked_mul(hidden_dim / 2)
        .ok_or_else(|| KernelError {
            message: "vocab * (hidden_dim/2) 오버플로".to_string(),
        })?;
    let scale_len = vocab
        .checked_mul(hidden_dim / 16)
        .ok_or_else(|| KernelError {
            message: "vocab * (hidden_dim/16) 오버플로".to_string(),
        })?;
    if packed.len() != packed_len {
        return Err(KernelError {
            message: format!(
                "packed 길이({})가 vocab*(hidden_dim/2)({packed_len})와 다릅니다",
                packed.len()
            ),
        });
    }
    if scales.len() != scale_len {
        return Err(KernelError {
            message: format!(
                "scales 길이({})가 vocab*(hidden_dim/16)({scale_len})와 다릅니다",
                scales.len()
            ),
        });
    }
    Ok(nvfp4_gemv_m1_lut_f32_ref(
        packed,
        scales,
        hidden,
        vocab,
        hidden_dim,
        tensor_scale,
    ))
}

/// `token_embd_lookup_nvfp4_kernel` 런치 파라미터 계산기(행당 1블록).
pub fn token_embd_lookup_nvfp4_launch(
    rows: usize,
    vocab: usize,
    hidden: usize,
) -> Result<KernelLaunch, KernelError> {
    validate_lookup_nvfp4_shape(rows, vocab, hidden)?;
    Ok(KernelLaunch {
        grid_x: rows as u32,
        block_x: NVFP4_EMBED_BLOCK_THREADS,
        shared_mem_bytes: NVFP4_EMBED_SHARED_BYTES,
    })
}

/// `lm_head_gemv_nvfp4_f32_kernel` 런치 파라미터 계산기(블록당 4행).
pub fn lm_head_gemv_nvfp4_f32_launch(
    vocab: usize,
    hidden_dim: usize,
) -> Result<KernelLaunch, KernelError> {
    validate_lm_head_nvfp4_shape(vocab, hidden_dim)?;
    let warps = NVFP4_LM_HEAD_WARPS_PER_BLOCK;
    Ok(KernelLaunch {
        grid_x: (vocab as u32 + warps - 1) / warps,
        block_x: NVFP4_LM_HEAD_BLOCK_THREADS,
        shared_mem_bytes: NVFP4_LM_HEAD_SHARED_BYTES,
    })
}

/// `argmax_f32_kernel`의 단일 행 CPU 참조 구현.
///
/// CPU greedy 계약과 동일하게 NaN은 `-inf`로 취급하고, 동점은 더 작은
/// 토큰 ID를 유지한다. 빈 슬라이스 또는 유효한 최대값이 없으면 0을 돌려준다.
pub fn argmax_f32_ref(logits: &[f32]) -> u32 {
    let mut best_idx = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &raw) in logits.iter().enumerate() {
        let val = if raw.is_nan() {
            f32::NEG_INFINITY
        } else {
            raw
        };
        if val > best_val {
            best_val = val;
            best_idx = idx as u32;
        }
    }
    best_idx
}

/// `argmax_f32_kernel`의 배치 CPU 참조 구현(`logits[rows, vocab]` 행 우선).
///
/// 각 행에서 [`argmax_f32_ref`]와 동일한 규칙으로 토큰 ID를 선택한다.
pub fn argmax_f32_batch_ref(
    logits: &[f32],
    rows: usize,
    vocab: usize,
) -> Result<Vec<u32>, KernelError> {
    if rows == 0 {
        return Err(KernelError {
            message: "rows는 1 이상이어야 합니다".to_string(),
        });
    }
    if vocab == 0 {
        return Err(KernelError {
            message: "vocab은 1 이상이어야 합니다".to_string(),
        });
    }
    let total = rows.checked_mul(vocab).ok_or_else(|| KernelError {
        message: "rows * vocab 오버플로".to_string(),
    })?;
    if logits.len() != total {
        return Err(KernelError {
            message: format!(
                "logits 길이({})가 rows*vocab({total})와 다릅니다",
                logits.len()
            ),
        });
    }
    Ok(logits
        .chunks_exact(vocab)
        .map(argmax_f32_ref)
        .collect())
}

/// `argmax_f32_kernel` 단일 행 런치 파라미터 계산기(그리드 1블록, 256스레드).
pub fn argmax_f32_launch(vocab: usize) -> Result<KernelLaunch, KernelError> {
    argmax_f32_batch_launch(1, vocab)
}

/// `argmax_f32_kernel` 배치 런치 파라미터 계산기(행당 1블록, 256스레드).
pub fn argmax_f32_batch_launch(
    rows: usize,
    vocab: usize,
) -> Result<KernelLaunch, KernelError> {
    if rows == 0 {
        return Err(KernelError {
            message: "rows는 1 이상이어야 합니다".to_string(),
        });
    }
    if rows > u32::MAX as usize {
        return Err(KernelError {
            message: "rows가 uint32 범위를 초과했습니다".to_string(),
        });
    }
    if vocab == 0 {
        return Err(KernelError {
            message: "vocab은 1 이상이어야 합니다".to_string(),
        });
    }
    if vocab > u32::MAX as usize {
        return Err(KernelError {
            message: "vocab이 uint32 범위를 초과했습니다".to_string(),
        });
    }
    Ok(KernelLaunch {
        grid_x: rows as u32,
        block_x: ARGMAX_BLOCK_THREADS,
        shared_mem_bytes: ARGMAX_SHARED_BYTES,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops_ref::f32_to_bf16_rne;

    /// BF16 비트 패턴을 f32로 확장한다.
    fn bf16_bits_to_f32(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    fn bf16_bits(value: f32) -> u16 {
        f32_to_bf16_rne(value)
    }

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn token_lookup_copies_rows_and_zero_fills_invalid_ids() {
        let vocab = 4usize;
        let hidden = 5usize;
        let table: Vec<u16> = (0..vocab * hidden)
            .map(|i| bf16_bits((i as f32) * 0.25 - 1.0))
            .collect();
        let ids = [2i32, 0, 2, -1, 9];
        let out = token_embd_lookup_bf16_ref(&ids, &table, vocab, hidden).unwrap();
        assert_eq!(out.len(), ids.len() * hidden);

        assert_eq!(&out[0..hidden], &table[2 * hidden..3 * hidden]);
        assert_eq!(&out[hidden..2 * hidden], &table[0..hidden]);
        assert_eq!(&out[2 * hidden..3 * hidden], &table[2 * hidden..3 * hidden]);
        assert!(out[3 * hidden..4 * hidden].iter().all(|&b| b == 0));
        assert!(out[4 * hidden..5 * hidden].iter().all(|&b| b == 0));
    }

    #[test]
    fn token_lookup_validation_errors() {
        let table = vec![0u16; 3 * 4];
        // embed_table 길이 불일치
        assert!(token_embd_lookup_bf16_ref(&[0], &table[..11], 3, 4).is_err());
        // rows=0
        assert!(token_embd_lookup_bf16_ref(&[], &table, 3, 4).is_err());
        // vocab/hidden 0
        assert!(token_embd_lookup_bf16_ref(&[0], &[], 0, 4).is_err());
        assert!(token_embd_lookup_bf16_ref(&[0], &[], 3, 0).is_err());
    }

    #[test]
    fn lm_head_matches_independent_f64_reference() {
        let vocab = 5usize;
        let hidden_dim = 32usize;
        let hidden: Vec<u16> = (0..hidden_dim)
            .map(|k| bf16_bits(((k % 7) as f32) * 0.5 - 1.5))
            .collect();
        let mut weight = vec![0u16; vocab * hidden_dim];
        for n in 0..vocab {
            for k in 0..hidden_dim {
                let v = ((n * 3 + k * 5) % 17) as f32 * 0.125 - 1.0;
                weight[n * hidden_dim + k] = bf16_bits(v);
            }
        }

        let logits = lm_head_gemv_bf16_f32_ref(&hidden, &weight, vocab, hidden_dim).unwrap();
        assert_eq!(logits.len(), vocab);

        for n in 0..vocab {
            let mut acc64 = 0.0_f64;
            for k in 0..hidden_dim {
                let w = f64::from(bf16_bits_to_f32(weight[n * hidden_dim + k]));
                let h = f64::from(bf16_bits_to_f32(hidden[k]));
                acc64 += w * h;
            }
            let expect = acc64 as f32;
            assert!(
                approx(logits[n], expect, expect.abs() * 1e-5 + 1e-5),
                "n={n} got={} expect={expect}",
                logits[n]
            );
        }
    }

    #[test]
    fn lm_head_validation_errors() {
        let hidden = vec![0u16; 16];
        let weight = vec![0u16; 2 * 16];
        // hidden_dim이 8의 배수가 아님
        assert!(lm_head_gemv_bf16_f32_ref(&hidden[..12], &vec![0u16; 2 * 12], 2, 12).is_err());
        // hidden 길이 불일치
        assert!(lm_head_gemv_bf16_f32_ref(&hidden[..15], &weight, 2, 16).is_err());
        // weight 길이 불일치
        assert!(lm_head_gemv_bf16_f32_ref(&hidden, &weight[..31], 2, 16).is_err());
        // vocab=0, hidden_dim=0
        assert!(lm_head_gemv_bf16_f32_ref(&hidden, &[], 0, 16).is_err());
        assert!(lm_head_gemv_bf16_f32_ref(&[], &[], 1, 0).is_err());
    }

    #[test]
    fn launch_parameter_calculators_cover_boundaries() {
        let lookup = token_embd_lookup_bf16_launch(3, 32_000, 5_120).unwrap();
        assert_eq!(
            lookup,
            KernelLaunch {
                grid_x: 3,
                block_x: EMBED_LOOKUP_BLOCK_THREADS,
                shared_mem_bytes: EMBED_LOOKUP_SHARED_BYTES,
            }
        );
        assert!(token_embd_lookup_bf16_launch(0, 32_000, 5_120).is_err());
        assert!(token_embd_lookup_bf16_launch(1, 0, 5_120).is_err());
        assert!(token_embd_lookup_bf16_launch(1, 32_000, 0).is_err());

        let lm = lm_head_gemv_bf16_launch(32_000, 5_120).unwrap();
        assert_eq!(
            lm,
            KernelLaunch {
                grid_x: 32_000,
                block_x: LM_HEAD_BLOCK_THREADS,
                shared_mem_bytes: LM_HEAD_SHARED_BYTES,
            }
        );
        assert_eq!(LM_HEAD_SHARED_BYTES, 32);
        assert!(lm_head_gemv_bf16_launch(32_000, 5_121).is_err());
        assert!(lm_head_gemv_bf16_launch(0, 5_120).is_err());
        assert!(lm_head_gemv_bf16_launch(1, 0).is_err());
    }

    #[test]
    fn nvfp4_lookup_zero_fills_invalid_and_matches_dequant() {
        let vocab = 3usize;
        let hidden = 32usize;
        // 모든 니블 code 2(=1.0), 그룹0 스케일 1.0(0x38), 그룹1 스케일 2.0(0x40).
        let packed = vec![0x22u8; vocab * (hidden / 2)];
        let mut scales = vec![0x38u8; vocab * (hidden / 16)];
        for row in 0..vocab {
            scales[row * 2 + 1] = 0x40;
        }
        let ids = [1i32, -1, vocab as i32, 0];
        let out = token_embd_lookup_nvfp4_ref(&ids, &packed, &scales, vocab, hidden, 0.5)
            .expect("NVFP4 임베딩 룩업 참조");
        assert_eq!(out.len(), ids.len() * hidden);
        // 유효 토큰: 앞 16개 1.0*1.0*0.5, 뒤 16개 1.0*2.0*0.5.
        for row_out in [0usize, 3usize] {
            for i in 0..hidden {
                let expect = if i < 16 { 0.5 } else { 1.0 };
                let got = bf16_bits_to_f32(out[row_out * hidden + i]);
                assert!(approx(got, expect, 1e-3), "row={row_out} i={i} got={got}");
            }
        }
        // 범위 밖 토큰은 0으로 채운다.
        assert!(out[hidden..2 * hidden].iter().all(|&b| b == 0));
        assert!(out[2 * hidden..3 * hidden].iter().all(|&b| b == 0));

        assert!(token_embd_lookup_nvfp4_ref(&[0], &packed[..1], &scales, vocab, hidden, 1.0).is_err());
        assert!(token_embd_lookup_nvfp4_ref(&[0], &packed, &scales[..1], vocab, hidden, 1.0).is_err());
        assert!(token_embd_lookup_nvfp4_ref(&[0], &packed, &scales, 0, hidden, 1.0).is_err());
        assert!(token_embd_lookup_nvfp4_ref(&[0], &packed, &scales, vocab, 24, 1.0).is_err());
    }

    #[test]
    fn nvfp4_lm_head_matches_m1_f32_reference() {
        let vocab = 3usize;
        let hidden_dim = 64usize;
        let packed = vec![0x31u8; vocab * (hidden_dim / 2)];
        let scales: Vec<u8> = (0..vocab * (hidden_dim / 16))
            .map(|i| [0x38u8, 0x3C, 0x40, 0x34][i % 4])
            .collect();
        let hidden: Vec<u16> = (0..hidden_dim)
            .map(|k| f32_to_bf16_bits(k as f32 * 0.125 - 1.0))
            .collect();
        let logits = lm_head_gemv_nvfp4_f32_ref(
            &hidden, &packed, &scales, vocab, hidden_dim, 0.75,
        )
        .expect("NVFP4 LM-head 참조");
        let expect = nvfp4_gemv_m1_lut_f32_ref(
            &packed, &scales, &hidden, vocab, hidden_dim, 0.75,
        );
        assert_eq!(logits, expect);
        assert!(logits.iter().all(|v| v.is_finite()));

        assert!(lm_head_gemv_nvfp4_f32_ref(&hidden[..32], &packed, &scales, vocab, hidden_dim, 1.0).is_err());
        assert!(lm_head_gemv_nvfp4_f32_ref(&hidden, &packed[..1], &scales, vocab, hidden_dim, 1.0).is_err());
        assert!(lm_head_gemv_nvfp4_f32_ref(&hidden, &packed, &scales[..1], vocab, hidden_dim, 1.0).is_err());
        assert!(lm_head_gemv_nvfp4_f32_ref(&hidden, &packed, &scales, vocab, 48, 1.0).is_err());
    }

    #[test]
    fn nvfp4_launch_parameter_calculators_cover_boundaries() {
        let lookup = token_embd_lookup_nvfp4_launch(2, 202_112, 6_656).unwrap();
        assert_eq!(
            lookup,
            KernelLaunch {
                grid_x: 2,
                block_x: NVFP4_EMBED_BLOCK_THREADS,
                shared_mem_bytes: NVFP4_EMBED_SHARED_BYTES,
            }
        );
        assert!(token_embd_lookup_nvfp4_launch(0, 202_112, 6_656).is_err());
        assert!(token_embd_lookup_nvfp4_launch(1, 0, 6_656).is_err());
        assert!(token_embd_lookup_nvfp4_launch(1, 202_112, 6_648).is_err());

        let lm = lm_head_gemv_nvfp4_f32_launch(202_112, 6_656).unwrap();
        assert_eq!(
            lm,
            KernelLaunch {
                grid_x: 25_264,
                block_x: NVFP4_LM_HEAD_BLOCK_THREADS,
                shared_mem_bytes: NVFP4_LM_HEAD_SHARED_BYTES,
            }
        );
        assert_eq!(NVFP4_LM_HEAD_BLOCK_THREADS, 256);
        // 8의 배수가 아닌 vocab은 마지막 블록에서 남는 워프를 경계 검사로 버린다.
        assert_eq!(
            lm_head_gemv_nvfp4_f32_launch(9, 6_656).unwrap().grid_x,
            2
        );
        assert!(lm_head_gemv_nvfp4_f32_launch(0, 6_656).is_err());
        assert!(lm_head_gemv_nvfp4_f32_launch(202_112, 6_640).is_err());
    }

    #[test]
    fn argmax_ref_matches_cpu_greedy_contract_ties_and_boundaries() {
        // 경계값: 빈 입력, 단일 원소, 첫/마지막 위치 최대.
        assert_eq!(argmax_f32_ref(&[]), 0);
        assert_eq!(argmax_f32_ref(&[f32::NAN]), 0);
        assert_eq!(argmax_f32_ref(&[-1.0]), 0);
        assert_eq!(argmax_f32_ref(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
        assert_eq!(argmax_f32_ref(&[f32::NAN, f32::NAN, f32::NEG_INFINITY]), 0);
        assert_eq!(argmax_f32_ref(&[5.0, 1.0, 2.0]), 0);
        assert_eq!(argmax_f32_ref(&[1.0, 2.0, 5.0]), 2);

        // 동점은 낮은 토큰 ID 우선.
        assert_eq!(argmax_f32_ref(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax_f32_ref(&[-0.0, 0.0, 0.0]), 0);

        // NaN은 -inf로 취급하고 유한 최대값을 선택한다.
        assert_eq!(argmax_f32_ref(&[f32::NAN, -2.0, f32::NAN, -1.5]), 3);
        assert_eq!(argmax_f32_ref(&[f32::INFINITY, 1.0]), 0);
        assert_eq!(argmax_f32_ref(&[1.0, f32::INFINITY, f32::INFINITY]), 1);
    }

    #[test]
    fn argmax_launch_covers_vocab_boundaries() {
        let launch = argmax_f32_launch(202_112).unwrap();
        assert_eq!(
            launch,
            KernelLaunch {
                grid_x: 1,
                block_x: ARGMAX_BLOCK_THREADS,
                shared_mem_bytes: ARGMAX_SHARED_BYTES,
            }
        );
        assert_eq!(ARGMAX_BLOCK_THREADS, 256);
        assert!(argmax_f32_launch(1).is_ok());
        assert!(argmax_f32_launch(0).is_err());
    }

    #[test]
    fn argmax_batch_launch_and_ref_cover_ties_nan_and_boundaries() {
        let launch = argmax_f32_batch_launch(16, 202_112).unwrap();
        assert_eq!(
            launch,
            KernelLaunch {
                grid_x: 16,
                block_x: ARGMAX_BLOCK_THREADS,
                shared_mem_bytes: ARGMAX_SHARED_BYTES,
            }
        );
        assert!(argmax_f32_batch_launch(0, 202_112).is_err());
        assert!(argmax_f32_batch_launch(16, 0).is_err());
        // 단일 행 계산기는 기존 그리드 1 계약을 유지한다.
        assert_eq!(argmax_f32_launch(202_112).unwrap().grid_x, 1);

        let rows = 16usize;
        let vocab = 8usize;
        let mut logits = vec![0.0f32; rows * vocab];
        for row in 0..rows {
            let base = row * vocab;
            logits[base + (row % vocab)] = 1.0;
            // 동점은 낮은 토큰 ID가 이긴다.
            logits[base + 2] = 3.0;
            logits[base + 5] = 3.0;
            // NaN은 -inf로 취급된다.
            logits[base + 6] = f32::NAN;
        }
        let got = argmax_f32_batch_ref(&logits, rows, vocab).unwrap();
        assert_eq!(got.len(), rows);
        assert!(got.iter().all(|&id| id == 2));
        for row in 0..rows {
            let slice = &logits[row * vocab..(row + 1) * vocab];
            assert_eq!(got[row], argmax_f32_ref(slice));
        }
        assert!(argmax_f32_batch_ref(&logits[..7], rows, vocab).is_err());
        assert!(argmax_f32_batch_ref(&logits, 0, vocab).is_err());
        assert!(argmax_f32_batch_ref(&logits, rows, 0).is_err());
    }

    #[test]
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/embed_lmhead.cu");
        assert!(src.contains("extern \"C\" __global__ void token_embd_lookup_bf16_kernel"));
        assert!(src.contains("extern \"C\" __global__ void lm_head_gemv_bf16_kernel"));
        assert!(src.contains("extern \"C\" __global__ void token_embd_lookup_nvfp4_kernel"));
        assert!(src.contains("extern \"C\" __global__ void lm_head_gemv_nvfp4_f32_kernel"));
        assert!(src.contains("extern \"C\" __global__ void argmax_f32_kernel"));
        assert!(src.contains("__nv_bfloat16"));
        assert!(src.contains("__float2bfloat16_rn"));
        assert!(src.contains("uint4"));
        assert!(src.contains("uint2"));
        assert!(src.contains("__shfl_down_sync"));
        assert!(src.contains("__syncthreads()"));
        assert!(src.contains("warp_sums[EMBED_LMHEAD_WARPS]"));
        assert!(src.contains("e4m3_decode_f32_branchless"));
        assert!(src.contains("e2m1_decode_f32_branchless"));
        assert!(src.contains("nvfp4_dot<true>"));
        assert!(!src.contains(" % "));
    }
}
