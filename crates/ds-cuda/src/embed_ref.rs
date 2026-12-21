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

/// `argmax_f32_kernel`의 배치 CPU 참조 구현(`logits[rows, ld]` 행 우선).
///
/// 각 행의 앞 `vocab`열만 스캔해 패딩 행(`vocab..ld`)을 무시하고
/// [`argmax_f32_ref`]와 동일한 규칙으로 토큰 ID를 선택한다.
pub fn argmax_f32_batch_strided_ref(
    logits: &[f32],
    rows: usize,
    ld: usize,
    vocab: usize,
) -> Result<Vec<u32>, KernelError> {
    if rows == 0 {
        return Err(KernelError {
            message: "rows는 1 이상이어야 합니다".to_string(),
        });
    }
    if vocab == 0 || ld < vocab {
        return Err(KernelError {
            message: format!("vocab/ld 범위 오류: vocab={vocab}, ld={ld}"),
        });
    }
    let total = rows.checked_mul(ld).ok_or_else(|| KernelError {
        message: "rows * ld 오버플로".to_string(),
    })?;
    if logits.len() != total {
        return Err(KernelError {
            message: format!(
                "logits 길이({})가 rows*ld({total})와 다릅니다",
                logits.len()
            ),
        });
    }
    Ok((0..rows)
        .map(|row| {
            let start = row * ld;
            argmax_f32_ref(&logits[start..start + vocab])
        })
        .collect())
}

/// `argmax_f32_kernel`의 배치 CPU 참조 구현(`logits[rows, vocab]` 행 우선).
///
/// 각 행에서 [`argmax_f32_ref`]와 동일한 규칙으로 토큰 ID를 선택한다.
pub fn argmax_f32_batch_ref(
    logits: &[f32],
    rows: usize,
    vocab: usize,
) -> Result<Vec<u32>, KernelError> {
    argmax_f32_batch_strided_ref(logits, rows, vocab, vocab)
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


/// GPU Top-K/Top-P 샘플링 + 거절 샘플링 커널의 블록 스레드 수.
pub const SAMPLE_TOPK_BLOCK_THREADS: u32 = 256;
/// 커널이 지원하는 최대 Top-K 후보 수.
pub const SAMPLE_TOPK_MAX_K: u32 = 64;
/// 검증창 커널이 지원하는 최대 행 수(동적 DDTree M=32 포함).
pub const SAMPLE_TOPK_MAX_ROWS: u32 = 32;
/// Pinned 출력에서 접두 수락 개수가 위치하는 u32 슬롯 인덱스.
pub const SAMPLE_ACCEPTED_COUNT_SLOT: u32 = 32;
/// Pinned 출력의 u32 단어 수(토큰 최대 32개 + 수락 개수 1개).
pub const SAMPLE_OUTPUT_WORDS: u32 = 33;
/// Pinned 출력 바이트 수(132 B).
pub const SAMPLE_OUTPUT_BYTES: u32 = SAMPLE_OUTPUT_WORDS * 4;
/// 동적 공유 메모리(선택 비트셋)의 최대 허용 바이트 수(sm_86 48KB 한도 내).
pub const SAMPLE_TOPK_MAX_BITSET_BYTES: u32 = 45 * 1024;
/// 드래프터 q(x) Top-K 버퍼의 최대 행 수(초안 최대 15개).
pub const DRAFT_Q_MAX_ROWS: usize = 15;
/// 드래프터 q(x) Top-K 버퍼의 최대 후보 수.
pub const DRAFT_Q_TOPK_MAX_K: usize = SAMPLE_TOPK_MAX_K as usize;
/// `(token_id: u32, prob: f32)` 쌍 1개의 바이트 수.
pub const DRAFT_Q_PAIR_BYTES: usize = 8;
/// 선할당 드래프터 q(x) VRAM 버퍼 크기(15 * 64 * 8 = 7,680 B).
pub const DRAFT_Q_BUFFER_BYTES: usize =
    DRAFT_Q_MAX_ROWS * DRAFT_Q_TOPK_MAX_K * DRAFT_Q_PAIR_BYTES;
/// 드래프터 초안 샘플링 RNG 행 태그(타깃 검증 RNG와 독립).
pub const DRAFT_Q_RNG_ROW_TAG: u32 = 0x10000;

/// 패딩 포함 로짓 행(`ld >= vocab`)에서 앞 `vocab`열만 필터링하는 참조 구현.
///
/// `logits`는 최소 `ld`개 원소(또는 단일 행 버퍼)여야 하며, `vocab..ld`
/// 패딩 영역의 값은 Softmax/Top-K/Min-P/Top-P 어디에도 섞이지 않는다.
pub fn topkp_filtered_row_strided_ref(
    logits: &[f32],
    ld: usize,
    vocab: usize,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) -> Result<TopkpFilteredRow, KernelError> {
    if vocab == 0 || ld < vocab || logits.len() < ld {
        return Err(KernelError {
            message: format!(
                "strided row 범위 오류: len={}, ld={ld}, vocab={vocab}",
                logits.len()
            ),
        });
    }
    topkp_filtered_row_ref(
        &logits[..vocab],
        temperature,
        top_k,
        top_p,
        min_p,
    )
}

/// `lm_head_sample_topkp_f32_kernel`의 Top-K/Top-P 필터 결과(점수 내림차순).
#[derive(Debug, Clone, PartialEq)]
pub struct TopkpFilteredRow {
    /// 점수 내림차순(동점은 낮은 토큰 ID 우선) 후보 토큰 ID.
    pub ids: Vec<u32>,
    /// 후보별 정규화 확률(합계 1).
    pub probs: Vec<f32>,
}

/// `lm_head_sample_topkp_f32_kernel` + finalize 커널의 CPU 참조 출력.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopkpVerifyRefOutput {
    /// 행별 최종 토큰 ID(수락 비트 제거).
    pub tokens: Vec<u32>,
    /// 접두 연속 수락 개수(0..=rows-1).
    pub accepted_count: u32,
}

fn topkp_splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn topkp_row_rng_init(seed: u64, step: u32, row: u32) -> u64 {
    let mut state = seed;
    state ^= u64::from(step).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    state ^= u64::from(row).wrapping_mul(0xD1B5_4A32_D192_ED03);
    if state == 0 {
        state = 0x9E37_79B9_7F4A_7C15;
    }
    state
}

fn topkp_next_f32(state: &mut u64) -> f32 {
    let r = topkp_splitmix64_next(state);
    ((r >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
}

fn topkp_validate_params(
    rows: usize,
    vocab: usize,
    draft_len: usize,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) -> Result<(), KernelError> {
    if rows == 0 || rows > SAMPLE_TOPK_MAX_ROWS as usize {
        return Err(KernelError {
            message: format!("rows는 1..={SAMPLE_TOPK_MAX_ROWS}여야 합니다: {rows}"),
        });
    }
    if vocab == 0 || vocab > i32::MAX as usize {
        return Err(KernelError {
            message: format!("vocab 범위 오류: {vocab}"),
        });
    }
    if draft_len < rows.saturating_sub(1) {
        return Err(KernelError {
            message: format!("draft_ids 길이 부족: {draft_len} < {}", rows - 1),
        });
    }
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(KernelError {
            message: format!("temperature는 0보다 큰 유한값이어야 합니다: {temperature}"),
        });
    }
    if !(1..=SAMPLE_TOPK_MAX_K).contains(&top_k) {
        return Err(KernelError {
            message: format!("top_k는 1..={SAMPLE_TOPK_MAX_K}여야 합니다: {top_k}"),
        });
    }
    if !(top_p.is_finite() && top_p > 0.0 && top_p <= 1.0) {
        return Err(KernelError {
            message: format!("top_p는 (0, 1] 구간이어야 합니다: {top_p}"),
        });
    }
    if !(min_p.is_finite() && min_p >= 0.0 && min_p <= 1.0) {
        return Err(KernelError {
            message: format!("min_p는 [0, 1] 구간이어야 합니다: {min_p}"),
        });
    }
    Ok(())
}

/// 단일 로짓 행에 Temperature + Top-K + Min-P + Top-P를 적용한 후보/확률 참조 구현.
///
/// GPU 커널과 동일하게 NaN 로짓은 `-inf`, 점수 동점은 낮은 토큰 ID를 우선한다.
pub fn topkp_filtered_row_ref(
    logits: &[f32],
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) -> Result<TopkpFilteredRow, KernelError> {
    let vocab = logits.len();
    if vocab == 0 || vocab > i32::MAX as usize {
        return Err(KernelError {
            message: format!("vocab 범위 오류: {vocab}"),
        });
    }
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(KernelError {
            message: format!("temperature는 0보다 큰 유한값이어야 합니다: {temperature}"),
        });
    }
    if !(1..=SAMPLE_TOPK_MAX_K).contains(&top_k) {
        return Err(KernelError {
            message: format!("top_k는 1..={SAMPLE_TOPK_MAX_K}여야 합니다: {top_k}"),
        });
    }
    if !(top_p.is_finite() && top_p > 0.0 && top_p <= 1.0) {
        return Err(KernelError {
            message: format!("top_p는 (0, 1] 구간이어야 합니다: {top_p}"),
        });
    }
    if !(min_p.is_finite() && min_p >= 0.0 && min_p <= 1.0) {
        return Err(KernelError {
            message: format!("min_p는 [0, 1] 구간이어야 합니다: {min_p}"),
        });
    }
    let inv_temp = 1.0_f32 / temperature;
    let k = (top_k as usize).min(vocab);
    let mut selected = vec![false; vocab];
    let mut scores = Vec::with_capacity(k);
    let mut ids = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx = u32::MAX;
        for (idx, &raw) in logits.iter().enumerate() {
            if selected[idx] {
                continue;
            }
            let score = if raw.is_nan() {
                f32::NEG_INFINITY
            } else {
                raw * inv_temp
            };
            if score > best_val || (score == best_val && (idx as u32) < best_idx) {
                best_val = score;
                best_idx = idx as u32;
            }
        }
        if best_idx == u32::MAX {
            break;
        }
        selected[best_idx as usize] = true;
        scores.push(best_val);
        ids.push(best_idx);
    }
    if scores.is_empty() {
        return Ok(TopkpFilteredRow {
            ids: Vec::new(),
            probs: Vec::new(),
        });
    }
    let max_score = scores[0];
    if max_score == f32::NEG_INFINITY {
        return Ok(TopkpFilteredRow {
            ids: Vec::new(),
            probs: Vec::new(),
        });
    }
    let mut probs = Vec::with_capacity(scores.len());
    let mut total = 0.0_f32;
    for &sc in &scores {
        let w = if max_score == f32::INFINITY {
            if sc == f32::INFINITY {
                1.0
            } else {
                0.0
            }
        } else {
            (sc - max_score).exp()
        };
        probs.push(w);
        total += w;
    }
    if !(total > 0.0 && total.is_finite()) {
        return Ok(TopkpFilteredRow {
            ids: Vec::new(),
            probs: Vec::new(),
        });
    }
    if min_p > 0.0 {
        let threshold = probs[0] * min_p;
        let mut cut = 1usize;
        for &p in &probs[1..] {
            if p < threshold {
                break;
            }
            cut += 1;
        }
        probs.truncate(cut);
        ids.truncate(cut);
    }
    let mut keep = probs.len();
    if top_p > 0.0 && top_p < 1.0 {
        let kept_total: f32 = probs.iter().sum();
        if kept_total > 0.0 && kept_total.is_finite() {
            let mut cumulative = 0.0_f32;
            for (pos, &p) in probs.iter().enumerate() {
                cumulative += p;
                if cumulative / kept_total >= top_p {
                    keep = pos + 1;
                    break;
                }
            }
        }
    }
    probs.truncate(keep);
    ids.truncate(keep);
    let included: f32 = probs.iter().sum();
    if !(included > 0.0 && included.is_finite()) {
        return Ok(TopkpFilteredRow {
            ids: Vec::new(),
            probs: Vec::new(),
        });
    }
    for p in &mut probs {
        *p /= included;
    }
    Ok(TopkpFilteredRow { ids, probs })
}

fn topkp_sample_from_kept(
    probs: &[f32],
    ids: &[u32],
    exclude: Option<usize>,
    total_scale: f32,
    u: f32,
) -> u32 {
    let threshold = u * total_scale;
    let mut cumulative = 0.0_f32;
    let mut fallback = 0_u32;
    let mut has_fallback = false;
    for (j, (&p, &id)) in probs.iter().zip(ids.iter()).enumerate() {
        if Some(j) == exclude || p <= 0.0 {
            continue;
        }
        fallback = id;
        has_fallback = true;
        cumulative += p;
        if threshold < cumulative {
            return id;
        }
    }
    if has_fallback {
        fallback
    } else {
        0
    }
}

fn topkp_lookup_prob(q: &TopkpFilteredRow, token: u32) -> f32 {
    q.ids
        .iter()
        .position(|&id| id == token)
        .map(|pos| q.probs[pos])
        .unwrap_or(0.0)
}

/// 드래프터 분포 `q(x)`에서 초안 토큰을 샘플링하는 CPU 참조.
pub fn draft_sample_q_ref(q: &TopkpFilteredRow, seed: u64, step: u32, row: u32) -> u32 {
    if q.ids.is_empty() {
        return 0;
    }
    let mut state =
        topkp_row_rng_init(seed, step, row.wrapping_add(DRAFT_Q_RNG_ROW_TAG));
    let u = topkp_next_f32(&mut state);
    topkp_sample_from_kept(&q.probs, &q.ids, None, 1.0, u)
}

/// `norm(max(0, p-q))` 잔여 분포(타깃 후보 순서 유지, 합계가 0 이하이면 p 폴백).
pub fn rejection_residual_probs_ref(p: &TopkpFilteredRow, q: &TopkpFilteredRow) -> Vec<f32> {
    let mut residual = Vec::with_capacity(p.ids.len());
    let mut sum = 0.0_f32;
    for (&id, &p_prob) in p.ids.iter().zip(p.probs.iter()) {
        let q_prob = topkp_lookup_prob(q, id);
        let diff = (p_prob - q_prob).max(0.0);
        residual.push(diff);
        sum += diff;
    }
    if sum > 0.0 && sum.is_finite() {
        for value in &mut residual {
            *value /= sum;
        }
        residual
    } else {
        p.probs.clone()
    }
}

/// `lm_head_sample_topkp_f32_kernel` + `lm_head_topkp_finalize_kernel` CPU 참조.
///
/// 드래프터 초안은 점질량 제안으로 간주해 `p(draft_id)` 확률로 수락하고,
/// 거절 시 `norm(max(0, p-q))`(draft 토큰을 제외한 타깃 분포)에서 재샘플링한다.
/// 마지막 행(보너스 행)은 타깃 분포에서 샘플링한다.
#[allow(clippy::too_many_arguments)]
pub fn sample_topkp_verify_ref(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    draft_ids: &[u32],
    seed: u64,
    step: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) -> Result<TopkpVerifyRefOutput, KernelError> {
    sample_topkp_verify_strided_ref(
        logits,
        rows,
        vocab,
        vocab,
        draft_ids,
        seed,
        step,
        temperature,
        top_k,
        top_p,
        min_p,
    )
}

/// `lm_head_sample_topkp_f32_kernel` + finalize CPU 참조(패딩 포함 `ld` 행 간격).
///
/// 각 행의 앞 `vocab`열만 스캔하므로 `vocab..ld` 패딩 행 값은 수락/거절
/// 샘플링에 절대 섞이지 않는다.
#[allow(clippy::too_many_arguments)]
pub fn sample_topkp_verify_strided_ref(
    logits: &[f32],
    rows: usize,
    ld: usize,
    vocab: usize,
    draft_ids: &[u32],
    seed: u64,
    step: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) -> Result<TopkpVerifyRefOutput, KernelError> {
    topkp_validate_params(
        rows,
        vocab,
        draft_ids.len(),
        temperature,
        top_k,
        top_p,
        min_p,
    )?;
    if ld < vocab {
        return Err(KernelError {
            message: format!("ld({ld})가 vocab({vocab})보다 작습니다"),
        });
    }
    let total = rows.checked_mul(ld).ok_or_else(|| KernelError {
        message: "rows * ld 오버플로".to_string(),
    })?;
    if logits.len() != total {
        return Err(KernelError {
            message: format!(
                "logits 길이({})가 rows*ld({total})와 다릅니다",
                logits.len()
            ),
        });
    }
    let mut tokens = vec![0_u32; rows];
    let mut flags = vec![false; rows];
    for row in 0..rows {
        let row_logits = &logits[row * ld..row * ld + vocab];
        let filtered = topkp_filtered_row_ref(row_logits, temperature, top_k, top_p, min_p)?;
        let mut state = topkp_row_rng_init(seed, step, row as u32);
        if filtered.ids.is_empty() {
            tokens[row] = 0;
            continue;
        }
        if row + 1 < rows {
            let draft = draft_ids[row];
            let (p_draft, draft_pos) = filtered
                .ids
                .iter()
                .position(|&id| id == draft)
                .map(|pos| (filtered.probs[pos], Some(pos)))
                .unwrap_or((0.0, None));
            let u_accept = topkp_next_f32(&mut state);
            let accepted = p_draft >= 1.0 || (p_draft > 0.0 && u_accept < p_draft);
            if accepted {
                flags[row] = true;
                tokens[row] = draft;
            } else {
                let u_sample = topkp_next_f32(&mut state);
                let total_excl: f32 = filtered
                    .probs
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| Some(j) != draft_pos)
                    .map(|(_, &p)| p)
                    .sum();
                if total_excl > 0.0 && total_excl.is_finite() {
                    tokens[row] = topkp_sample_from_kept(
                        &filtered.probs,
                        &filtered.ids,
                        draft_pos,
                        total_excl,
                        u_sample,
                    );
                } else {
                    tokens[row] = topkp_sample_from_kept(
                        &filtered.probs,
                        &filtered.ids,
                        None,
                        1.0,
                        u_sample,
                    );
                }
            }
        } else {
            let u_sample = topkp_next_f32(&mut state);
            tokens[row] = topkp_sample_from_kept(
                &filtered.probs,
                &filtered.ids,
                None,
                1.0,
                u_sample,
            );
        }
    }
    let mut accepted_count = 0_u32;
    for row in 0..rows.saturating_sub(1) {
        if flags[row] {
            accepted_count = row as u32 + 1;
        } else {
            break;
        }
    }
    Ok(TopkpVerifyRefOutput {
        tokens,
        accepted_count,
    })
}

/// 드래프터 q(x) Top-K 분포를 사용하는 `p/q` 거절 샘플링 CPU 참조.
///
/// `draft_q[row]`는 타깃 검증 행 `row`의 초안 토큰이 뽑힌 드래프터 분포다.
/// 유효한 q 토큰이 있으면 `min(1, p(x_d)/q(x_d))`로 수락하고, 거절 시
/// `norm(max(0, p-q))`에서 재샘플링한다. q가 비었거나 q(x_d)가 0 이하이면
/// 기존 점질량 경로로 안전하게 폴백한다.
#[allow(clippy::too_many_arguments)]
pub fn sample_topkp_verify_pq_ref(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    draft_ids: &[u32],
    draft_q: &[TopkpFilteredRow],
    seed: u64,
    step: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) -> Result<TopkpVerifyRefOutput, KernelError> {
    topkp_validate_params(
        rows,
        vocab,
        draft_ids.len(),
        temperature,
        top_k,
        top_p,
        min_p,
    )?;
    if draft_q.len() < rows.saturating_sub(1) {
        return Err(KernelError {
            message: format!(
                "draft_q 길이 부족: {} < {}",
                draft_q.len(),
                rows - 1
            ),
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
    let mut tokens = vec![0_u32; rows];
    let mut flags = vec![false; rows];
    for row in 0..rows {
        let row_logits = &logits[row * vocab..(row + 1) * vocab];
        let filtered = topkp_filtered_row_ref(row_logits, temperature, top_k, top_p, min_p)?;
        let mut state = topkp_row_rng_init(seed, step, row as u32);
        if filtered.ids.is_empty() {
            tokens[row] = 0;
            continue;
        }
        if row + 1 < rows {
            let draft = draft_ids[row];
            let q_row = &draft_q[row];
            let (p_draft, draft_pos) = filtered
                .ids
                .iter()
                .position(|&id| id == draft)
                .map(|pos| (filtered.probs[pos], Some(pos)))
                .unwrap_or((0.0, None));
            let q_draft = topkp_lookup_prob(q_row, draft);
            let use_pq = q_draft > 0.0 && q_draft.is_finite();
            let u_accept = topkp_next_f32(&mut state);
            let accepted = if use_pq {
                let accept_prob = (p_draft / q_draft).min(1.0).max(0.0);
                accept_prob >= 1.0 || (accept_prob > 0.0 && u_accept < accept_prob)
            } else {
                p_draft >= 1.0 || (p_draft > 0.0 && u_accept < p_draft)
            };
            if accepted {
                flags[row] = true;
                tokens[row] = draft;
            } else {
                let u_sample = topkp_next_f32(&mut state);
                if use_pq {
                    let residual = rejection_residual_probs_ref(&filtered, q_row);
                    let total_residual: f32 = residual.iter().sum();
                    if total_residual > 0.0 && total_residual.is_finite() {
                        tokens[row] = topkp_sample_from_kept(
                            &residual,
                            &filtered.ids,
                            None,
                            total_residual,
                            u_sample,
                        );
                    } else {
                        tokens[row] = topkp_sample_from_kept(
                            &filtered.probs,
                            &filtered.ids,
                            None,
                            1.0,
                            u_sample,
                        );
                    }
                } else {
                    let total_excl: f32 = filtered
                        .probs
                        .iter()
                        .enumerate()
                        .filter(|&(j, _)| Some(j) != draft_pos)
                        .map(|(_, &p)| p)
                        .sum();
                    if total_excl > 0.0 && total_excl.is_finite() {
                        tokens[row] = topkp_sample_from_kept(
                            &filtered.probs,
                            &filtered.ids,
                            draft_pos,
                            total_excl,
                            u_sample,
                        );
                    } else {
                        tokens[row] = topkp_sample_from_kept(
                            &filtered.probs,
                            &filtered.ids,
                            None,
                            1.0,
                            u_sample,
                        );
                    }
                }
            }
        } else {
            let u_sample = topkp_next_f32(&mut state);
            tokens[row] = topkp_sample_from_kept(
                &filtered.probs,
                &filtered.ids,
                None,
                1.0,
                u_sample,
            );
        }
    }
    let mut accepted_count = 0_u32;
    for row in 0..rows.saturating_sub(1) {
        if flags[row] {
            accepted_count = row as u32 + 1;
        } else {
            break;
        }
    }
    Ok(TopkpVerifyRefOutput {
        tokens,
        accepted_count,
    })
}

/// 선택 비트셋 동적 공유 메모리 바이트 계산.
pub fn sample_topkp_bitset_bytes(vocab: usize) -> Result<u32, KernelError> {
    if vocab == 0 || vocab > i32::MAX as usize {
        return Err(KernelError {
            message: format!("vocab 범위 오류: {vocab}"),
        });
    }
    let words = vocab.div_ceil(32);
    let bytes = words.checked_mul(4).ok_or_else(|| KernelError {
        message: "비트셋 바이트 오버플로".to_string(),
    })?;
    if bytes > SAMPLE_TOPK_MAX_BITSET_BYTES as usize {
        return Err(KernelError {
            message: format!(
                "비트셋 공유 메모리 초과: {bytes} > {SAMPLE_TOPK_MAX_BITSET_BYTES}"
            ),
        });
    }
    Ok(bytes as u32)
}

/// `lm_head_sample_topkp_f32_kernel` 런치 파라미터(행당 1블록, 256스레드).
pub fn sample_topkp_verify_launch(
    rows: usize,
    vocab: usize,
) -> Result<KernelLaunch, KernelError> {
    if rows == 0 || rows > SAMPLE_TOPK_MAX_ROWS as usize {
        return Err(KernelError {
            message: format!("rows는 1..={SAMPLE_TOPK_MAX_ROWS}여야 합니다: {rows}"),
        });
    }
    let shared_mem_bytes = sample_topkp_bitset_bytes(vocab)?;
    Ok(KernelLaunch {
        grid_x: rows as u32,
        block_x: SAMPLE_TOPK_BLOCK_THREADS,
        shared_mem_bytes,
    })
}

/// `lm_head_topkp_finalize_kernel` 런치 파라미터(단일 스레드).
pub fn topkp_finalize_launch() -> KernelLaunch {
    KernelLaunch {
        grid_x: 1,
        block_x: 32,
        shared_mem_bytes: 0,
    }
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
    fn vocab_scan_clamp_ignores_padded_rows_with_huge_values() {
        let vocab = 8usize;
        let ld = 16usize;
        let rows = 2usize;
        let mut logits = vec![-20.0f32; rows * ld];
        for row in 0..rows {
            let base = row * ld;
            logits[base + 3] = 0.0;
            for slot in &mut logits[base + vocab..base + ld] {
                *slot = 1.0e6;
            }
        }

        // argmax: 패딩 행의 1e6이 아니라 실제 vocab 안의 토큰 3을 선택해야 한다.
        let got = argmax_f32_batch_strided_ref(&logits, rows, ld, vocab).unwrap();
        assert_eq!(got, vec![3, 3]);

        // 타깃 topkp 검증 샘플링: 패딩 행이 max_logit/Softmax/Top-K/Min-P에
        // 섞이지 않아야 하며 초안 3이 수락되고 토큰 ID는 항상 vocab 미만이다.
        let out = sample_topkp_verify_strided_ref(
            &logits,
            rows,
            ld,
            vocab,
            &[3],
            17,
            5,
            1.0,
            4,
            0.95,
            0.05,
        )
        .unwrap();
        assert_eq!(out.tokens[0], 3);
        assert_eq!(out.accepted_count, 1);
        assert!(out.tokens.iter().all(|&id| (id as usize) < vocab));

        // 드래프터 q(x) 필터/샘플링: 패딩 행의 1e6이 후보에 들지 않아야 한다.
        let q = topkp_filtered_row_strided_ref(
            &logits[..ld],
            ld,
            vocab,
            1.0,
            4,
            0.95,
            0.05,
        )
        .unwrap();
        assert_eq!(q.ids[0], 3);
        assert!(q.ids.iter().all(|&id| (id as usize) < vocab));
        let draft = draft_sample_q_ref(&q, 23, 1, 0);
        assert!((draft as usize) < vocab);
    }

    #[test]
    fn topkp_filtered_row_matches_cpu_sampler_semantics() {
        // 점수 내림차순 + Top-K + Top-P(nucleus) + 정규화.
        let logits = vec![
            (0.5_f32).ln(),
            (0.3_f32).ln(),
            (0.2_f32).ln(),
            (0.05_f32).ln(),
            (0.01_f32).ln(),
        ];
        let full = topkp_filtered_row_ref(&logits, 1.0, 3, 1.0, 0.0).unwrap();
        assert_eq!(full.ids.len(), 3);
        assert_eq!(full.ids[0], 0);
        assert_eq!(full.ids[1], 1);
        assert_eq!(full.ids[2], 2);
        assert!((full.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // top_p=0.75: 상위 0.5+0.3=0.8가 처음으로 0.75를 넘으므로 2개 유지.
        let nucleus = topkp_filtered_row_ref(&logits, 1.0, 5, 0.75, 0.0).unwrap();
        assert_eq!(nucleus.ids.len(), 2);
        assert_eq!(nucleus.ids, vec![0, 1]);
        assert!((nucleus.probs[0] - 0.5 / 0.8).abs() < 1e-5);
        assert!((nucleus.probs[1] - 0.3 / 0.8).abs() < 1e-5);

        // k=1은 항상 argmax, p=1.0은 Top-K 전체 유지.
        let top1 = topkp_filtered_row_ref(&logits, 1.0, 1, 1.0, 0.0).unwrap();
        assert_eq!(top1.ids, vec![0]);
        assert!((top1.probs[0] - 1.0).abs() < 1e-6);
        let all = topkp_filtered_row_ref(&logits, 1.0, 5, 1.0, 0.0).unwrap();
        assert_eq!(all.ids.len(), 5);

        // NaN은 -inf로 취급되어 선택되지 않는다.
        let with_nan = vec![f32::NAN, 1.0, f32::NAN, 2.0];
        let filtered = topkp_filtered_row_ref(&with_nan, 1.0, 2, 1.0, 0.0).unwrap();
        assert_eq!(filtered.ids, vec![3, 1]);

        // 모든 로짓이 NaN이면 후보가 비어 안전 폴백 토큰 0을 반환한다.
        let all_nan = vec![f32::NAN, f32::NAN, f32::NAN];
        let empty = topkp_filtered_row_ref(&all_nan, 1.0, 2, 1.0, 0.0).unwrap();
        assert!(empty.ids.is_empty());
    }

    #[test]
    fn min_p_filtering_matches_gpu_contract_and_ds_core() {
        let logits = vec![
            (0.5_f32).ln(),
            (0.3_f32).ln(),
            (0.15_f32).ln(),
            (0.05_f32).ln(),
        ];
        // min_p=0.5: 임계값 0.5*0.5=0.25 → [0.5, 0.3] 유지 후 재정규화.
        let filtered = topkp_filtered_row_ref(&logits, 1.0, 4, 1.0, 0.5).unwrap();
        assert_eq!(filtered.ids, vec![0, 1]);
        assert!((filtered.probs[0] - 0.625).abs() < 1e-5);
        assert!((filtered.probs[1] - 0.375).abs() < 1e-5);
        // min_p 재정규화 후 Top-P: 0.625 >= 0.6 → 토큰 0만 유지.
        let nucleus = topkp_filtered_row_ref(&logits, 1.0, 4, 0.6, 0.5).unwrap();
        assert_eq!(nucleus.ids, vec![0]);
        assert!((nucleus.probs[0] - 1.0).abs() < 1e-6);
        // min_p=1.0: Top-1 보존, 동점 최대 확률은 함께 유지.
        let top1 = topkp_filtered_row_ref(&logits, 1.0, 4, 1.0, 1.0).unwrap();
        assert_eq!(top1.ids, vec![0]);
        let tied = topkp_filtered_row_ref(&[0.0, 0.0], 1.0, 2, 1.0, 1.0).unwrap();
        assert_eq!(tied.ids, vec![0, 1]);
        assert!((tied.probs[0] - 0.5).abs() < 1e-6);
        // min_p=0.0은 기존 동작과 동일.
        let disabled = topkp_filtered_row_ref(&logits, 1.0, 4, 1.0, 0.0).unwrap();
        assert_eq!(disabled.ids.len(), 4);
        // ds-core 샘플러와 확률 계약 일치.
        let cfg = ds_core::SamplerConfig {
            temperature: 1.0,
            top_k: 4,
            top_p: 1.0,
            min_p: 0.5,
            seed: 0,
        };
        let core = ds_core::filtered_probs_f32(&logits, &cfg);
        for (&id, &p) in filtered.ids.iter().zip(filtered.probs.iter()) {
            assert!((core[id as usize] - p).abs() < 1e-5, "토큰 {id} 확률 불일치");
        }
        // 범위 밖/비유한 min_p는 계약 위반으로 거부한다.
        for bad in [-0.1_f32, 1.01, f32::NAN, f32::INFINITY] {
            assert!(topkp_filtered_row_ref(&logits, 1.0, 4, 1.0, bad).is_err());
            assert!(
                sample_topkp_verify_ref(&logits, 1, 4, &[], 1, 0, 1.0, 4, 1.0, bad).is_err()
            );
        }
        let out = sample_topkp_verify_ref(&logits, 1, 4, &[], 7, 3, 1.0, 4, 1.0, 0.5).unwrap();
        assert!(out.tokens[0] == 0 || out.tokens[0] == 1);
    }

    #[test]
    fn topkp_sampler_distribution_matches_ds_core_sampler() {
        use ds_core::{sample_logits, SamplerConfig, SamplerRng};

        let logits = vec![0.2_f32, 1.7, 1.1, 0.4, -0.3, 2.3, 0.9, -1.0];
        let temperature = 0.6_f32;
        let top_k = 5_u32;
        let top_p = 0.9_f32;
        let trials = 20_000usize;

        // ds-core 호스트 샘플러 경험 분포.
        let cfg = SamplerConfig {
            temperature,
            top_k,
            top_p,
            min_p: 0.0,
            seed: 123,
        };
        let mut rng = SamplerRng::from_seed(123);
        let mut host_counts = vec![0usize; logits.len()];
        for _ in 0..trials {
            let mut row = logits.clone();
            host_counts[sample_logits(&mut row, &cfg, &mut rng) as usize] += 1;
        }

        // GPU 커널 CPU 참조(행 1개, 보너스 행 샘플링) 경험 분포.
        let mut gpu_counts = vec![0usize; logits.len()];
        for step in 0..trials as u32 {
            let out = sample_topkp_verify_ref(
                &logits,
                1,
                logits.len(),
                &[],
                2024,
                step,
                temperature,
                top_k,
                top_p, 0.0)
            .expect("Top-K/Top-P 참조");
            gpu_counts[out.tokens[0] as usize] += 1;
        }

        // 지원 집합 밖 토큰은 0이어야 한다.
        let filtered = topkp_filtered_row_ref(&logits, temperature, top_k, top_p, 0.0).unwrap();
        for (id, &count) in gpu_counts.iter().enumerate() {
            if !filtered.ids.contains(&(id as u32)) {
                assert_eq!(count, 0, "지원 밖 토큰 {id} 샘플링");
            }
        }
        // 두 경험 분포의 최대 편차와 KL 산출(분포 왜곡 없음).
        let mut kl = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for i in 0..logits.len() {
            let p = host_counts[i] as f64 / trials as f64;
            let q = gpu_counts[i] as f64 / trials as f64;
            max_abs = max_abs.max((p - q).abs());
            if p > 0.0 {
                assert!(q > 0.0, "GPU 참조 분포에서 토큰 {i} 누락");
                kl += p * (p / q).ln();
            }
        }
        assert!(
            max_abs < 0.015,
            "호스트/GPU 참조 경험 분포 최대 편차 과다: {max_abs}"
        );
        assert!(kl.abs() < 0.01, "분포 KL 편향 과다: {kl}");
    }

    #[test]
    fn topkp_rejection_sampling_is_distribution_lossless() {
        // 타깃 분포 p = [0.4, 0.3, 0.2, 0.1].
        let p = [0.4_f32, 0.3, 0.2, 0.1];
        let row_logits: Vec<f32> = p.iter().map(|&v| v.ln()).collect();
        let mut logits = row_logits.clone();
        logits.extend_from_slice(&row_logits);
        let draft_id = 3_u32; // p(draft)=0.1, 점질량 초안.
        let trials = 24_000usize;
        let mut counts = [0usize; 4];
        let mut accepted = 0usize;
        for step in 0..trials as u32 {
            let out = sample_topkp_verify_ref(
                &logits,
                2,
                4,
                &[draft_id],
                77,
                step,
                1.0,
                4,
                1.0, 0.0)
            .expect("거절 샘플링 참조");
            counts[out.tokens[0] as usize] += 1;
            if out.accepted_count == 1 {
                assert_eq!(out.tokens[0], draft_id);
                accepted += 1;
            }
        }
        // 수락률 = sum(min(p,q)) = p(draft) = 0.1.
        let accept_rate = accepted as f64 / trials as f64;
        assert!(
            (accept_rate - 0.1).abs() < 0.015,
            "수락률 {accept_rate}가 p(draft)=0.1과 다름"
        );
        // 최종 방출 분포는 p와 일치해야 한다(무손실).
        for (i, &expected) in p.iter().enumerate() {
            let observed = counts[i] as f64 / trials as f64;
            assert!(
                (observed - expected as f64).abs() < 0.015,
                "토큰 {i}: observed={observed}, expected={expected}"
            );
        }

        // 지원 밖 초안(p=0)은 항상 거절되고 잔여 분포는 p 그대로다.
        let top2_only = sample_topkp_verify_ref(
            &logits, 2, 4, &[2], 5, 1, 1.0, 2, 1.0, 0.0)
        .unwrap();
        assert_eq!(top2_only.accepted_count, 0);
        assert_ne!(top2_only.tokens[0], 2);
        assert!(top2_only.tokens[0] == 0 || top2_only.tokens[0] == 1);
    }

    #[test]
    fn topkp_boundaries_nan_k1_p1_and_determinism() {
        // NaN만 있는 행: 안전 폴백 0, 수락 0.
        let nan_logits = vec![f32::NAN; 8];
        let out = sample_topkp_verify_ref(&nan_logits, 2, 4, &[1], 9, 0, 1.0, 4, 1.0, 0.0)
            .unwrap();
        assert_eq!(out.tokens, vec![0, 0]);
        assert_eq!(out.accepted_count, 0);

        // k=1: 최댓값 토큰만 확률 1, 초안이 다르면 반드시 거절.
        let row_logits = vec![0.5_f32, 3.0, 1.0, -2.0];
        let mut logits = row_logits.clone();
        logits.extend_from_slice(&row_logits);
        let out = sample_topkp_verify_ref(&logits, 2, 4, &[2], 11, 5, 1.0, 1, 1.0, 0.0)
            .unwrap();
        assert_eq!(out.tokens[0], 1);
        assert_eq!(out.accepted_count, 0);
        let row = topkp_filtered_row_ref(&row_logits, 1.0, 1, 1.0, 0.0).unwrap();
        assert_eq!(row.ids, vec![1]);
        assert!((row.probs[0] - 1.0).abs() < 1e-6);

        // p=1.0: top_k 후보 전체가 유지되고 정규화 합은 1.
        let full = topkp_filtered_row_ref(&row_logits, 1.0, 3, 1.0, 0.0).unwrap();
        assert_eq!(full.ids.len(), 3);
        assert!((full.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // 동일 seed/step은 결정론적으로 동일하다.
        let a = sample_topkp_verify_ref(&logits, 2, 4, &[2], 42, 7, 0.8, 3, 0.9, 0.0).unwrap();
        let b = sample_topkp_verify_ref(&logits, 2, 4, &[2], 42, 7, 0.8, 3, 0.9, 0.0).unwrap();
        assert_eq!(a, b);

        // 초안 확률이 1이면 항상 수락한다(top_k=1 + draft=argmax).
        let acc = sample_topkp_verify_ref(&logits, 2, 4, &[1], 3, 2, 1.0, 1, 1.0, 0.0)
            .unwrap();
        assert_eq!(acc.tokens[0], 1);
        assert_eq!(acc.accepted_count, 1);
    }

    #[test]
    fn topkp_validation_and_launch_boundaries() {
        let logits = vec![0.0_f32; 4];
        assert!(sample_topkp_verify_ref(&logits, 0, 4, &[], 1, 0, 1.0, 2, 1.0, 0.0).is_err());
        assert!(sample_topkp_verify_ref(&logits, 17, 4, &[0; 16], 1, 0, 1.0, 2, 1.0, 0.0).is_err());
        assert!(sample_topkp_verify_ref(&logits, 2, 4, &[], 1, 0, 1.0, 2, 1.0, 0.0).is_err());
        assert!(sample_topkp_verify_ref(&logits, 1, 4, &[], 1, 0, 0.0, 2, 1.0, 0.0).is_err());
        assert!(sample_topkp_verify_ref(&logits, 1, 4, &[], 1, 0, f32::NAN, 2, 1.0, 0.0).is_err());
        assert!(sample_topkp_verify_ref(&logits, 1, 4, &[], 1, 0, 1.0, 0, 1.0, 0.0).is_err());
        assert!(sample_topkp_verify_ref(&logits, 1, 4, &[], 1, 0, 1.0, 65, 1.0, 0.0).is_err());
        assert!(sample_topkp_verify_ref(&logits, 1, 4, &[], 1, 0, 1.0, 2, 0.0, 0.0).is_err());
        assert!(sample_topkp_verify_ref(&logits, 1, 4, &[], 1, 0, 1.0, 2, 1.01, 0.0).is_err());
        assert!(sample_topkp_verify_ref(&logits[..3], 1, 4, &[], 1, 0, 1.0, 2, 1.0, 0.0).is_err());

        let launch = sample_topkp_verify_launch(16, 202_112).unwrap();
        assert_eq!(launch.grid_x, 16);
        assert_eq!(launch.block_x, 256);
        assert_eq!(launch.shared_mem_bytes, 25_264);
        assert_eq!(SAMPLE_OUTPUT_BYTES, 132);
        assert_eq!(SAMPLE_ACCEPTED_COUNT_SLOT, 32);
        assert_eq!(SAMPLE_OUTPUT_WORDS, 33);
        assert_eq!(topkp_finalize_launch().block_x, 32);
        assert!(sample_topkp_verify_launch(0, 1024).is_err());
        assert!(sample_topkp_verify_launch(33, 1024).is_err());
        assert!(sample_topkp_verify_launch(1, 0).is_err());
        assert!(sample_topkp_verify_launch(1, 400_000).is_err());
    }

    #[test]
    fn rejection_residual_probs_implements_norm_max_zero_p_minus_q() {
        let p = TopkpFilteredRow {
            ids: vec![0, 1, 2, 3],
            probs: vec![0.4, 0.3, 0.2, 0.1],
        };
        let q = TopkpFilteredRow {
            ids: vec![0, 1, 2, 3],
            probs: vec![0.1, 0.5, 0.2, 0.2],
        };
        let residual = rejection_residual_probs_ref(&p, &q);
        assert_eq!(residual.len(), 4);
        assert!(approx(residual[0], 1.0, 1e-5));
        assert!(approx(residual[1], 0.0, 1e-6));
        assert!(approx(residual[2], 0.0, 1e-6));
        assert!(approx(residual[3], 0.0, 1e-6));

        // q 후보 집합에 없는 토큰은 q(x)=0으로 간주한다.
        let q_partial = TopkpFilteredRow {
            ids: vec![2, 1],
            probs: vec![0.6, 0.4],
        };
        let p3 = TopkpFilteredRow {
            ids: vec![0, 1, 2],
            probs: vec![0.5, 0.3, 0.2],
        };
        let residual = rejection_residual_probs_ref(&p3, &q_partial);
        assert!(approx(residual[0], 1.0, 1e-5));
        assert!(approx(residual[1], 0.0, 1e-6));
        assert!(approx(residual[2], 0.0, 1e-6));

        // max(0, p-q) 총합이 0 이하이면 p로 안전 폴백한다.
        let fallback = rejection_residual_probs_ref(&p, &p);
        assert_eq!(fallback, p.probs);
        let empty_q = TopkpFilteredRow {
            ids: Vec::new(),
            probs: Vec::new(),
        };
        let fallback_empty = rejection_residual_probs_ref(&p, &empty_q);
        for (got, expect) in fallback_empty.iter().zip(p.probs.iter()) {
            assert!(approx(*got, *expect, 1e-6));
        }
    }

    #[test]
    fn draft_q_pq_rejection_matches_target_and_raises_acceptance() {
        let p_probs = [0.5_f32, 0.3, 0.15, 0.05];
        let q_probs = [0.45_f32, 0.35, 0.15, 0.05];
        let p_logits: Vec<f32> = p_probs.iter().map(|&v| v.ln()).collect();
        let q_logits: Vec<f32> = q_probs.iter().map(|&v| v.ln()).collect();
        let p_row = topkp_filtered_row_ref(&p_logits, 1.0, 4, 1.0, 0.0).unwrap();
        let q_row = topkp_filtered_row_ref(&q_logits, 1.0, 4, 1.0, 0.0).unwrap();
        let mut logits = p_logits.clone();
        logits.extend_from_slice(&p_logits);
        let trials = 30_000usize;
        let mut counts = [0usize; 4];
        let mut pq_accepted = 0usize;
        let mut pm_accepted = 0usize;
        for step in 0..trials as u32 {
            let draft = draft_sample_q_ref(&q_row, 321, step, 0);
            let out = sample_topkp_verify_pq_ref(
                &logits,
                2,
                4,
                &[draft],
                std::slice::from_ref(&q_row),
                321,
                step,
                1.0,
                4,
                1.0, 0.0)
            .expect("p/q 거절 샘플링 참조");
            counts[out.tokens[0] as usize] += 1;
            if out.accepted_count == 1 {
                assert_eq!(out.tokens[0], draft);
                pq_accepted += 1;
            }
            let pm = sample_topkp_verify_ref(
                &logits, 2, 4, &[draft], 321, step, 1.0, 4, 1.0, 0.0)
            .expect("점질량 거절 샘플링 참조");
            if pm.accepted_count == 1 {
                pm_accepted += 1;
            }
        }
        let expected_accept: f64 = p_row
            .ids
            .iter()
            .zip(p_row.probs.iter())
            .map(|(&id, &p)| {
                let q = q_row
                    .ids
                    .iter()
                    .position(|&x| x == id)
                    .map(|pos| q_row.probs[pos])
                    .unwrap_or(0.0);
                f64::from(p).min(f64::from(q))
            })
            .sum();
        let pq_rate = pq_accepted as f64 / trials as f64;
        let pm_rate = pm_accepted as f64 / trials as f64;
        assert!(
            (pq_rate - expected_accept).abs() < 0.02,
            "p/q 수락률 {pq_rate}가 sum(min(p,q))={expected_accept}와 다름"
        );
        assert!(
            pq_rate > pm_rate + 0.2,
            "p/q 수락률 {pq_rate}가 점질량 {pm_rate} 대비 충분히 높지 않음"
        );
        // 최종 방출 분포는 타깃 p와 일치해야 한다(무손실).
        for (pos, &id) in p_row.ids.iter().enumerate() {
            let observed = counts[id as usize] as f64 / trials as f64;
            let expected = f64::from(p_row.probs[pos]);
            assert!(
                (observed - expected).abs() < 0.02,
                "토큰 {id}: observed={observed}, expected={expected}"
            );
        }
    }

    #[test]
    fn pq_rejection_falls_back_to_point_mass_when_q_missing() {
        let row_logits = vec![0.5_f32, 3.0, 1.0, -2.0];
        let mut logits = row_logits.clone();
        logits.extend_from_slice(&row_logits);
        let q_empty = TopkpFilteredRow {
            ids: Vec::new(),
            probs: Vec::new(),
        };
        for step in 0..24 {
            let pm = sample_topkp_verify_ref(
                &logits, 2, 4, &[1], 9, step, 1.0, 4, 1.0, 0.0)
            .unwrap();
            let pq = sample_topkp_verify_pq_ref(
                &logits,
                2,
                4,
                &[1],
                std::slice::from_ref(&q_empty),
                9,
                step,
                1.0,
                4,
                1.0, 0.0)
            .unwrap();
            assert_eq!(pq, pm);
        }
        // draft_q 길이가 부족하면 오류.
        assert!(sample_topkp_verify_pq_ref(
            &logits, 2, 4, &[1], &[], 9, 0, 1.0, 4, 1.0, 0.0)
        .is_err());
        assert_eq!(DRAFT_Q_BUFFER_BYTES, 15 * 64 * 8);
        assert_eq!(DRAFT_Q_BUFFER_BYTES, 7_680);
    }

    #[test]
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/embed_lmhead.cu");
        assert!(src.contains("extern \"C\" __global__ void token_embd_lookup_bf16_kernel"));
        assert!(src.contains("extern \"C\" __global__ void lm_head_gemv_bf16_kernel"));
        assert!(src.contains("extern \"C\" __global__ void token_embd_lookup_nvfp4_kernel"));
        assert!(src.contains("extern \"C\" __global__ void lm_head_gemv_nvfp4_f32_kernel"));
        assert!(src.contains("extern \"C\" __global__ void argmax_f32_kernel"));
        assert!(src.contains(
            "extern \"C\" __global__ void lm_head_sample_topkp_f32_kernel"
        ));
        assert!(src.contains(
            "extern \"C\" __global__ void lm_head_topkp_finalize_kernel"
        ));
        assert!(src.contains(
            "extern \"C\" __global__ void draft_sample_topkp_f32_kernel"
        ));
        assert!(src.contains("sample_q_lookup"));
        assert!(src.contains("sample_draft_row_rng_init"));
        assert!(src.contains("const uint2* __restrict__ draft_q_pairs"));
        assert!(src.contains("sample_cfg[3]"));
        assert!(src.contains("sample_cfg[4]"));
        assert!(src.contains("sample_filter_probs"));
        assert!(src.contains("residual[SAMPLE_TOPK_MAX_K]"));
        assert!(src.contains("sample_splitmix64_next"));
        assert!(src.contains("0x9E3779B97F4A7C15ULL"));
        assert!(src.contains("SAMPLE_TOPK_MAX_K"));
        assert!(src.contains("SAMPLE_ACCEPTED_COUNT_SLOT"));
        assert!(src.contains("0x80000000u"));
        assert!(src.contains("sel_bits"));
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
