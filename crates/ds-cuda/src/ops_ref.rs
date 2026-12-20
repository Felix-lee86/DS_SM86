//! `kernels/sm86/rmsnorm_rope.cu` 커널 3종의 Rust CPU 참조 구현과
//! 런치 파라미터 계산기.
//!
//! - [`rmsnorm_bf16_ref`]: BF16 RMSNorm(FP32 누산, BF16 RNE 출력)
//! - [`rmsnorm_to_i8_ref`]: RMSNorm + 토큰별 동적 대칭 INT8 양자화
//!   (`scale = absmax / 127.0f`) 단일 패스 융합 참조
//! - [`neox_rope_f16_ref`]: NeoX 절반 분할 RoPE(FP16, 절대 위치 + 오프셋)
//!
//! CUDA 커널과 동일한 반올림 규칙(가장 가까운 짝수, RNE)을 사용해 경계와
//! 정밀도를 로컬 CPU에서 검증한다.

use std::fmt;

/// NeoX RoPE 기본 주파수 기준값(θ).
pub const ROPE_DEFAULT_THETA: f32 = 10_000.0;

/// RMSNorm 계열 커널의 권장 블록 크기(스레드 수).
pub const RMSNORM_BLOCK_THREADS: u32 = 256;

/// RMSNorm 계열 커널이 사용하는 정적 공유 메모리(32개 워프 슬롯).
pub const RMSNORM_SHARED_BYTES: u32 = 32 * 4;

/// RoPE 커널의 권장 블록 크기(스레드 수).
pub const ROPE_BLOCK_THREADS: u32 = 256;

/// 커널 파라미터/참조 검증 오류.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelError {
    pub message: String,
}

impl KernelError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for KernelError {}

/// 커널 런치용 1D 그리드/블록/공유 메모리 계산 결과.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelLaunch {
    pub grid_x: u32,
    pub block_x: u32,
    pub shared_mem_bytes: u32,
}

/// BF16 비트 패턴을 IEEE f32로 확장한다.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// f32를 BF16 비트 패턴으로 RNE(가장 가까운 짝수) 반올림한다.
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff && mant != 0 {
        let sign = ((bits >> 16) & 0x8000) as u16;
        return sign | 0x7fc0 | (((bits >> 16) & 0x003f) as u16);
    }
    let lsb = ((bits >> 16) & 1) as u32;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// FP16 비트 패턴을 IEEE f32로 확장한다.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // 서브노멀: mant * 2^-24
            let value = (mant as f32) * 2.0_f32.powi(-24);
            return if sign == 1 { -value } else { value };
        }
    } else if exp == 31 {
        if mant == 0 {
            (sign << 31) | 0x7f80_0000
        } else {
            (sign << 31) | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

fn round_shift_right(value: u64, shift: u32) -> u64 {
    if shift == 0 {
        return value;
    }
    let q = value >> shift;
    let mask = (1u64 << shift) - 1;
    let rem = value & mask;
    let half = 1u64 << (shift - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    }
}

/// f32를 FP16 비트 패턴으로 RNE 반올림한다(오버플로는 무한대).
pub fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        let payload = ((mant >> 13) & 0x03ff) as u16;
        return sign | 0x7e00 | payload;
    }
    if exp == 0 {
        // f32 서브노멀은 f16 최소 서브노멀(2^-24)보다 훨씬 작아 0으로 반올림된다.
        return sign;
    }

    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        let full = 0x0080_0000u64 | (mant as u64);
        let shift = (14 - half_exp) as u32;
        if shift >= 25 {
            return sign;
        }
        let q = round_shift_right(full, shift) as u16;
        return sign | q.min(0x0400);
    }

    let mut mant10 = round_shift_right(mant as u64, 13) as u32;
    let mut exp_bits = half_exp as u32;
    if mant10 >= 0x400 {
        mant10 = 0;
        exp_bits += 1;
    }
    if exp_bits >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp_bits as u16) << 10) | (mant10 as u16)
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

fn validate_rmsnorm_shape(
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<(), KernelError> {
    if rows == 0 {
        return Err(KernelError::new("rows는 1 이상이어야 합니다"));
    }
    if cols == 0 {
        return Err(KernelError::new("cols는 1 이상이어야 합니다"));
    }
    if rows > i32::MAX as usize {
        return Err(KernelError::new("rows가 int32 범위를 초과했습니다"));
    }
    if cols > i32::MAX as usize {
        return Err(KernelError::new("cols가 int32 범위를 초과했습니다"));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(KernelError::new("eps는 0 이상의 유한값이어야 합니다"));
    }
    Ok(())
}

fn validate_rope_shape(
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    theta: f32,
) -> Result<usize, KernelError> {
    if num_tokens == 0 {
        return Err(KernelError::new("num_tokens는 1 이상이어야 합니다"));
    }
    if num_heads == 0 {
        return Err(KernelError::new("num_heads는 1 이상이어야 합니다"));
    }
    if head_dim == 0 {
        return Err(KernelError::new("head_dim은 1 이상이어야 합니다"));
    }
    if head_dim % 2 != 0 {
        return Err(KernelError::new("head_dim은 절반 분할을 위해 짝수여야 합니다"));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(KernelError::new("theta는 0보다 큰 유한값이어야 합니다"));
    }
    if num_tokens > i32::MAX as usize || num_heads > i32::MAX as usize {
        return Err(KernelError::new("토큰/헤드 수가 int32 범위를 초과했습니다"));
    }
    if head_dim > i32::MAX as usize {
        return Err(KernelError::new("head_dim이 int32 범위를 초과했습니다"));
    }
    Ok(head_dim / 2)
}

/// BF16 RMSNorm CPU 참조 구현.
///
/// 입력/가중치는 BF16 비트 패턴(`u16`)이며, 각 행의 FP32 제곱합으로
/// `inv_rms = 1 / sqrt(mean(x^2) + eps)`를 계산한 뒤
/// `out = bf16_rne(x * inv_rms * weight)`를 반환한다.
pub fn rmsnorm_bf16_ref(
    input: &[u16],
    weight: &[u16],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<Vec<u16>, KernelError> {
    validate_rmsnorm_shape(rows, cols, eps)?;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| KernelError::new("rows * cols 오버플로"))?;
    if input.len() != expected {
        return Err(KernelError::new(format!(
            "input 길이({})가 rows*cols({expected})와 다릅니다",
            input.len()
        )));
    }
    if weight.len() != cols {
        return Err(KernelError::new(format!(
            "weight 길이({})가 cols({cols})와 다릅니다",
            weight.len()
        )));
    }

    let w: Vec<f32> = weight.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0u16; expected];
    for row in 0..rows {
        let base = row * cols;
        let mut sum = 0.0_f32;
        for &bits in &input[base..base + cols] {
            let v = bf16_to_f32(bits);
            sum = v.mul_add(v, sum);
        }
        let mean_sq = sum / cols as f32;
        let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
        for col in 0..cols {
            let x = bf16_to_f32(input[base + col]);
            out[base + col] = f32_to_bf16_rne(x * inv_rms * w[col]);
        }
    }
    Ok(out)
}

/// RMSNorm + 토큰별 동적 대칭 INT8 양자화 융합 CPU 참조 구현.
///
/// 반환값은 `(q, scales)`이며 `q`는 `rows * cols` 길이의 `i8`,
/// `scales[row] = absmax / 127.0f`이다. 행의 absmax가 0이면 scale=0,
/// q는 모두 0이다. 양자화 반올림은 짝수 반올림(RNE), 범위는 `[-127, 127]`.
pub fn rmsnorm_to_i8_ref(
    input: &[u16],
    weight: &[u16],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<(Vec<i8>, Vec<f32>), KernelError> {
    validate_rmsnorm_shape(rows, cols, eps)?;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| KernelError::new("rows * cols 오버플로"))?;
    if input.len() != expected {
        return Err(KernelError::new(format!(
            "input 길이({})가 rows*cols({expected})와 다릅니다",
            input.len()
        )));
    }
    if weight.len() != cols {
        return Err(KernelError::new(format!(
            "weight 길이({})가 cols({cols})와 다릅니다",
            weight.len()
        )));
    }

    let w: Vec<f32> = weight.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut q_out = vec![0i8; expected];
    let mut scales = vec![0.0_f32; rows];

    for row in 0..rows {
        let base = row * cols;
        let mut sum = 0.0_f32;
        for &bits in &input[base..base + cols] {
            let v = bf16_to_f32(bits);
            sum = v.mul_add(v, sum);
        }
        let mean_sq = sum / cols as f32;
        let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();

        let mut absmax = 0.0_f32;
        for col in 0..cols {
            let x = bf16_to_f32(input[base + col]);
            let y = x * inv_rms * w[col];
            absmax = absmax.max(y.abs());
        }
        let scale = absmax / 127.0;
        scales[row] = scale;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for col in 0..cols {
            if scale > 0.0 {
                let x = bf16_to_f32(input[base + col]);
                let y = x * inv_rms * w[col];
                let rounded = round_ties_even_f32(y * inv_scale);
                let clamped = rounded.clamp(-127.0, 127.0);
                q_out[base + col] = clamped as i8;
            } else {
                q_out[base + col] = 0;
            }
        }
    }
    Ok((q_out, scales))
}

/// NeoX 절반 분할 RoPE CPU 참조 구현(FP16 비트 패턴 입출력).
///
/// `input` 형상은 `[num_tokens, num_heads, head_dim]`이며 `positions`는
/// 토큰별 절대 위치(길이 `num_tokens`)다. 실제 회전 각도는
/// `(positions[token] + pos_offset) * theta^(-2*i/head_dim)`이고,
/// 각 쌍 `(i, i + head_dim/2)`을
/// `out0 = x0*cos - x1*sin`, `out1 = x1*cos + x0*sin`으로 회전한다.
pub fn neox_rope_f16_ref(
    input: &[u16],
    positions: &[i32],
    num_heads: usize,
    head_dim: usize,
    theta: f32,
    pos_offset: i32,
) -> Result<Vec<u16>, KernelError> {
    let half_dim = validate_rope_shape(1, num_heads, head_dim, theta)?;
    if input.is_empty() {
        return Err(KernelError::new("input이 비어 있습니다"));
    }
    let token_stride = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| KernelError::new("num_heads * head_dim 오버플로"))?;
    if input.len() % token_stride != 0 {
        return Err(KernelError::new(format!(
            "input 길이({})가 num_heads*head_dim({token_stride})의 배수가 아닙니다",
            input.len()
        )));
    }
    let num_tokens = input.len() / token_stride;
    if positions.len() != num_tokens {
        return Err(KernelError::new(format!(
            "positions 길이({})가 토큰 수({num_tokens})와 다릅니다",
            positions.len()
        )));
    }
    validate_rope_shape(num_tokens, num_heads, head_dim, theta)?;

    let mut out = vec![0u16; input.len()];
    for token in 0..num_tokens {
        let pos = positions[token].wrapping_add(pos_offset);
        let token_base = token * token_stride;
        for head in 0..num_heads {
            let base = token_base + head * head_dim;
            for i in 0..half_dim {
                let exponent = -2.0_f32 * (i as f32) / (head_dim as f32);
                let freq = theta.powf(exponent);
                let angle = (pos as f32) * freq;
                let (sin, cos) = angle.sin_cos();
                let x0 = f16_to_f32(input[base + i]);
                let x1 = f16_to_f32(input[base + i + half_dim]);
                out[base + i] = f32_to_f16_rne(x0 * cos - x1 * sin);
                out[base + i + half_dim] = f32_to_f16_rne(x1 * cos + x0 * sin);
            }
        }
    }
    Ok(out)
}

/// `rmsnorm_bf16_kernel` 런치 파라미터 계산기.
pub fn rmsnorm_bf16_launch(
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<KernelLaunch, KernelError> {
    validate_rmsnorm_shape(rows, cols, eps)?;
    Ok(KernelLaunch {
        grid_x: rows as u32,
        block_x: RMSNORM_BLOCK_THREADS,
        shared_mem_bytes: RMSNORM_SHARED_BYTES,
    })
}

/// `rmsnorm_to_i8_kernel` 런치 파라미터 계산기.
pub fn rmsnorm_to_i8_launch(
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<KernelLaunch, KernelError> {
    validate_rmsnorm_shape(rows, cols, eps)?;
    Ok(KernelLaunch {
        grid_x: rows as u32,
        block_x: RMSNORM_BLOCK_THREADS,
        shared_mem_bytes: RMSNORM_SHARED_BYTES,
    })
}

/// `neox_rope_f16_kernel` 런치 파라미터 계산기.
///
/// 1스레드가 `(token, head, pair)` 1개를 처리하므로 총 작업량은
/// `num_tokens * num_heads * (head_dim / 2)`이다.
pub fn neox_rope_f16_launch(
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    theta: f32,
    _pos_offset: i32,
) -> Result<KernelLaunch, KernelError> {
    let half_dim = validate_rope_shape(num_tokens, num_heads, head_dim, theta)?;
    let pairs_per_token = num_heads
        .checked_mul(half_dim)
        .ok_or_else(|| KernelError::new("num_heads * (head_dim/2) 오버플로"))?;
    let total_pairs = num_tokens
        .checked_mul(pairs_per_token)
        .ok_or_else(|| KernelError::new("총 RoPE 쌍 수 오버플로"))?;
    let block = ROPE_BLOCK_THREADS;
    let grid_usize = total_pairs
        .checked_add(block as usize - 1)
        .ok_or_else(|| KernelError::new("그리드 크기 오버플로"))?
        / block as usize;
    if grid_usize > i32::MAX as usize {
        return Err(KernelError::new("그리드 크기가 CUDA 1D 한도를 초과했습니다"));
    }
    Ok(KernelLaunch {
        grid_x: grid_usize as u32,
        block_x: block,
        shared_mem_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_values(values: &[f32]) -> Vec<u16> {
        values.iter().map(|&v| f32_to_bf16_rne(v)).collect()
    }

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn bf16_conversion_rounds_nearest_even() {
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);
        assert_eq!(f32_to_bf16_rne(1.0), 0x3f80);
        assert_eq!(f32_to_bf16_rne(-2.0), 0xc000);
        // 1.0 + 2^-8 은 BF16 mantissa LSB(2^-7)의 정확히 절반 → 짝수(1.0)로.
        let half_ulp = f32::from_bits(0x3f80_8000);
        assert_eq!(f32_to_bf16_rne(half_ulp), 0x3f80);
        let above_half = f32::from_bits(0x3f80_8001);
        assert_eq!(f32_to_bf16_rne(above_half), 0x3f81);
        // 반올림 오버플로 → 무한대, NaN 유지.
        assert_eq!(f32_to_bf16_rne(f32::MAX), 0x7f80);
        assert_eq!(f32_to_bf16_rne(-f32::INFINITY), 0xff80);
        assert!(bf16_to_f32(f32_to_bf16_rne(f32::NAN)).is_nan());
    }

    #[test]
    fn f16_conversion_handles_normal_subnormal_and_special() {
        assert_eq!(f32_to_f16_rne(0.0), 0x0000);
        assert_eq!(f32_to_f16_rne(-0.0), 0x8000);
        assert_eq!(f32_to_f16_rne(1.0), 0x3c00);
        assert_eq!(f32_to_f16_rne(-2.0), 0xc000);
        assert_eq!(f32_to_f16_rne(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_rne(65520.0), 0x7c00);
        assert_eq!(f32_to_f16_rne(f32::INFINITY), 0x7c00);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2.0_f32.powi(-24));
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        // 0.5는 정확히 표현 가능하고 RNE 반올림도 일치해야 한다.
        assert_eq!(f32_to_f16_rne(0.5), 0x3800);
        assert_eq!(f16_to_f32(f32_to_f16_rne(1.5)), 1.5);
    }

    #[test]
    fn rmsnorm_bf16_matches_manual_formula_and_shape_errors() {
        let input = bf16_values(&[1.0, 2.0, 3.0, 4.0, 1.0, -1.0, 2.0, -2.0]);
        let weight = bf16_values(&[1.0, 1.0, 1.0, 1.0]);
        let out = rmsnorm_bf16_ref(&input, &weight, 2, 4, 1e-6).unwrap();
        assert_eq!(out.len(), 8);

        // 첫 행: mean_sq = (1+4+9+16)/4 = 7.5
        let inv = 1.0 / (7.5_f32 + 1e-6).sqrt();
        for (col, x) in [1.0_f32, 2.0, 3.0, 4.0].iter().enumerate() {
            let expected = f32_to_bf16_rne(*x * inv);
            assert_eq!(out[col], expected, "row0 col{col}");
        }
        // 둘째 행: 대칭 입력은 대칭 출력이어야 한다(부호 비트만 다름).
        assert_eq!(out[4], out[5] ^ 0x8000);
        assert_eq!(bf16_to_f32(out[4]), -bf16_to_f32(out[5]));

        // 가중치 적용 확인.
        let weight2 = bf16_values(&[2.0, 1.0, 1.0, 1.0]);
        let out2 = rmsnorm_bf16_ref(&input, &weight2, 2, 4, 1e-6).unwrap();
        assert!(approx(
            bf16_to_f32(out2[0]),
            bf16_to_f32(out[0]) * 2.0,
            0.02
        ));

        // 0 입력 + eps>0 → 0 출력.
        let zeros = vec![0u16; 4];
        let zout = rmsnorm_bf16_ref(&zeros, &weight, 1, 4, 1e-5).unwrap();
        assert!(zout.iter().all(|&b| b == 0));

        // 경계/오류 검증.
        assert!(rmsnorm_bf16_ref(&input, &weight, 1, 4, 1e-6).is_err());
        assert!(rmsnorm_bf16_ref(&input, &weight, 2, 5, 1e-6).is_err());
        assert!(rmsnorm_bf16_ref(&input, &weight, 0, 4, 1e-6).is_err());
        assert!(rmsnorm_bf16_ref(&input, &weight, 2, 4, -1.0).is_err());
        assert!(rmsnorm_bf16_ref(&input, &weight, 2, 4, f32::NAN).is_err());
    }

    #[test]
    fn rmsnorm_arbitrary_cols_larger_than_block() {
        let cols = 257usize;
        let rows = 2usize;
        let input: Vec<u16> = (0..rows * cols)
            .map(|i| f32_to_bf16_rne(((i % 13) as f32) - 6.0))
            .collect();
        let weight: Vec<u16> = (0..cols)
            .map(|i| f32_to_bf16_rne(0.5 + (i % 5) as f32 * 0.25))
            .collect();
        let out = rmsnorm_bf16_ref(&input, &weight, rows, cols, 1e-5).unwrap();
        assert_eq!(out.len(), rows * cols);
        for (row, chunk) in out.chunks(cols).enumerate() {
            let sum: f32 = chunk
                .iter()
                .map(|&b| {
                    let v = bf16_to_f32(b);
                    v * v
                })
                .sum();
            let rms = (sum / cols as f32).sqrt();
            assert!(rms.is_finite() && rms > 0.0, "row{row} rms={rms}");
        }
    }

    #[test]
    fn rmsnorm_to_i8_quantization_bounds_and_dynamic_scale() {
        let input = bf16_values(&[1.0, -1.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0]);
        let weight = bf16_values(&[1.0, 1.0, 1.0, 1.0]);
        let (q, scales) = rmsnorm_to_i8_ref(&input, &weight, 2, 4, 1e-6).unwrap();
        assert_eq!(q.len(), 8);
        assert_eq!(scales.len(), 2);

        assert!(scales[0] > 0.0);
        assert_eq!(scales[1], 0.0);
        assert!(q.iter().all(|&v| v != i8::MIN));
        assert_eq!(q[2], 127);
        assert_eq!(q[3], -127);
        assert!(q[0] > 0 && q[1] < 0);
        assert!(q[4..8].iter().all(|&v| v == 0));

        // 역양자화 오차가 scale 이하인지 확인.
        let bf = rmsnorm_bf16_ref(&input, &weight, 2, 4, 1e-6).unwrap();
        for i in 0..4 {
            let deq = q[i] as f32 * scales[0];
            let err = (deq - bf16_to_f32(bf[i])).abs();
            assert!(err <= scales[0] * 0.75 + 1e-5, "i={i} err={err}");
        }
    }

    #[test]
    fn rmsnorm_to_i8_rounds_ties_to_even() {
        // scale을 1/127로 만들고 정확한 반값을 만들어 RNE를 확인한다.
        let input = bf16_values(&[127.0, 0.5, 1.5, 2.5]);
        let weight = bf16_values(&[1.0, 1.0, 1.0, 1.0]);
        let eps = 0.0;
        // 직접 정규화 값으로 기대치를 계산해 비교한다.
        let (q, scales) = rmsnorm_to_i8_ref(&input, &weight, 1, 4, eps).unwrap();
        assert!(scales[0] > 0.0);
        let sum: f32 = [127.0_f32, 0.5, 1.5, 2.5]
            .iter()
            .map(|v| v * v)
            .sum();
        let inv = 1.0 / (sum / 4.0).sqrt();
        for (col, x) in [127.0_f32, 0.5, 1.5, 2.5].iter().enumerate() {
            let y = x * inv;
            let expected = round_ties_even_f32(y / scales[0]).clamp(-127.0, 127.0) as i8;
            assert_eq!(q[col], expected, "col={col}");
        }
    }

    #[test]
    fn neox_rope_position_zero_is_identity_and_offset_matches_abs_pos() {
        let input: Vec<u16> = (0..2 * 2 * 8)
            .map(|i| f32_to_f16_rne((i as f32 * 0.125) - 1.0))
            .collect();
        let pos0 = [0i32, 0i32];
        let out = neox_rope_f16_ref(&input, &pos0, 2, 8, ROPE_DEFAULT_THETA, 0).unwrap();
        assert_eq!(out, input, "pos=0 회전은 항등이어야 합니다");

        let pos_a = [0i32, 3i32];
        let pos_b = [5i32, 8i32];
        let out_a = neox_rope_f16_ref(&input, &pos_a, 2, 8, ROPE_DEFAULT_THETA, 5).unwrap();
        let out_b = neox_rope_f16_ref(&input, &pos_b, 2, 8, ROPE_DEFAULT_THETA, 0).unwrap();
        assert_eq!(out_a, out_b, "pos_offset은 절대 위치와 동일해야 합니다");

        // 음수 오프셋도 동일하게 반영된다: [1,4] + (-1) == [0,3].
        let out_neg =
            neox_rope_f16_ref(&input, &[1i32, 4i32], 2, 8, ROPE_DEFAULT_THETA, -1).unwrap();
        let out_zero = neox_rope_f16_ref(&input, &[0i32, 3i32], 2, 8, ROPE_DEFAULT_THETA, 0)
            .unwrap();
        assert_eq!(out_neg, out_zero);
    }

    #[test]
    fn neox_rope_half_split_formula_and_norm_preservation() {
        let head_dim = 2usize;
        let num_heads = 1usize;
        let input = vec![f32_to_f16_rne(1.0), f32_to_f16_rne(0.0)];
        let out =
            neox_rope_f16_ref(&input, &[1], num_heads, head_dim, ROPE_DEFAULT_THETA, 0).unwrap();
        let cos1 = 1.0_f32.cos();
        let sin1 = 1.0_f32.sin();
        assert!(approx(f16_to_f32(out[0]), cos1, 1e-3));
        assert!(approx(f16_to_f32(out[1]), sin1, 1e-3));

        // head_dim=8, 다중 헤드/토큰에서 노름 보존 확인.
        let mut x = vec![0u16; 3 * 2 * 8];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = f32_to_f16_rne(((i as f32 * 0.37).sin()) * 1.5);
        }
        let positions = [-2i32, 0, 17];
        let rotated =
            neox_rope_f16_ref(&x, &positions, 2, 8, 10000.0, 4).unwrap();
        for token in 0..3 {
            for head in 0..2 {
                let base = (token * 2 + head) * 8;
                let norm_before: f32 = x[base..base + 8]
                    .iter()
                    .map(|&b| f16_to_f32(b).powi(2))
                    .sum();
                let norm_after: f32 = rotated[base..base + 8]
                    .iter()
                    .map(|&b| f16_to_f32(b).powi(2))
                    .sum();
                assert!(
                    (norm_before - norm_after).abs() <= norm_before * 0.02 + 1e-3,
                    "token={token} head={head} before={norm_before} after={norm_after}"
                );
            }
        }
    }

    #[test]
    fn neox_rope_validation_errors() {
        let input = vec![0u16; 8];
        // 홀수 head_dim
        assert!(neox_rope_f16_ref(&input, &[0], 1, 3, 10000.0, 0).is_err());
        // positions 길이 불일치
        assert!(neox_rope_f16_ref(&input, &[0], 1, 4, 10000.0, 0).is_err());
        // input 길이가 head_dim 배수가 아님
        assert!(neox_rope_f16_ref(&input[..7], &[0], 1, 4, 10000.0, 0).is_err());
        // 빈 입력
        assert!(neox_rope_f16_ref(&[], &[], 1, 4, 10000.0, 0).is_err());
        // theta 오류
        assert!(neox_rope_f16_ref(&input, &[0, 1], 1, 4, 0.0, 0).is_err());
        assert!(neox_rope_f16_ref(&input, &[0, 1], 1, 4, f32::NAN, 0).is_err());
    }

    #[test]
    fn launch_parameter_calculators_cover_boundaries() {
        let r = rmsnorm_bf16_launch(3, 4096, 1e-5).unwrap();
        assert_eq!(
            r,
            KernelLaunch {
                grid_x: 3,
                block_x: 256,
                shared_mem_bytes: 128
            }
        );
        let q = rmsnorm_to_i8_launch(1, 1, 0.0).unwrap();
        assert_eq!(q.grid_x, 1);
        assert_eq!(q.block_x, RMSNORM_BLOCK_THREADS);
        assert_eq!(q.shared_mem_bytes, RMSNORM_SHARED_BYTES);

        assert!(rmsnorm_bf16_launch(0, 8, 1e-5).is_err());
        assert!(rmsnorm_bf16_launch(1, 0, 1e-5).is_err());
        assert!(rmsnorm_bf16_launch(1, 8, -0.1).is_err());
        assert!(rmsnorm_bf16_launch(i32::MAX as usize + 1, 8, 1e-5).is_err());
        assert!(rmsnorm_to_i8_launch(1, 8, f32::INFINITY).is_err());

        // 2 * 32 * (128/2) = 4096 쌍 → 4096 / 256 = 16 블록
        let rope = neox_rope_f16_launch(2, 32, 128, ROPE_DEFAULT_THETA, 123).unwrap();
        assert_eq!(
            rope,
            KernelLaunch {
                grid_x: 16,
                block_x: 256,
                shared_mem_bytes: 0
            }
        );
        // 1쌍이라도 1블록으로 올림.
        let tiny = neox_rope_f16_launch(1, 1, 2, 10000.0, 0).unwrap();
        assert_eq!(tiny.grid_x, 1);
        assert_eq!(tiny.block_x, ROPE_BLOCK_THREADS);

        assert!(neox_rope_f16_launch(1, 1, 3, 10000.0, 0).is_err());
        assert!(neox_rope_f16_launch(0, 1, 4, 10000.0, 0).is_err());
        assert!(neox_rope_f16_launch(1, 1, 4, -1.0, 0).is_err());
    }

    #[test]
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/rmsnorm_rope.cu");
        assert!(src.contains("rmsnorm_bf16_kernel"));
        assert!(src.contains("rmsnorm_to_i8_kernel"));
        assert!(src.contains("neox_rope_f16_kernel"));
        assert!(src.contains("__shfl_xor_sync"));
        assert!(src.contains("__float2bfloat16_rn"));
        assert!(src.contains("__float2int_rn"));
        assert!(src.contains("127.0f"));
        assert!(src.contains("sincosf"));
        assert!(src.contains("pos_offset"));
    }
}
