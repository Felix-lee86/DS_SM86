//! `kernels/sm86/embed_lmhead.cu` 커널 2종의 CPU 참조 구현과
//! 런치 파라미터 계산기.
//!
//! - [`token_embd_lookup_bf16_ref`]: `token_ids[rows]` → BF16 임베딩 테이블
//!   `[vocab, hidden]` 행 복사 → `hidden_out[rows, hidden]`(BF16 비트).
//! - [`lm_head_gemv_bf16_f32_ref`]: BF16 `hidden[K]` × BF16
//!   `output_weight[N, K]` → FP32 `logits[N]`.
//!
//! CUDA 커널과 동일하게 `hidden_dim`은 8의 배수(uint4 16B 정렬)여야 한다.

use crate::ops_ref::{KernelError, KernelLaunch};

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
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/embed_lmhead.cu");
        assert!(src.contains("extern \"C\" __global__ void token_embd_lookup_bf16_kernel"));
        assert!(src.contains("extern \"C\" __global__ void lm_head_gemv_bf16_kernel"));
        assert!(src.contains("__nv_bfloat16"));
        assert!(src.contains("__float2bfloat16_rn"));
        assert!(src.contains("uint4"));
        assert!(src.contains("__shfl_down_sync"));
        assert!(src.contains("__syncthreads()"));
        assert!(src.contains("warp_sums[EMBED_LMHEAD_WARPS]"));
        assert!(!src.contains(" % "));
    }
}
