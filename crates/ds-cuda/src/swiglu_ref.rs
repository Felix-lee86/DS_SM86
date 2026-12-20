//! Phase 0-9 커널 호스트 참조 구현: Fused SwiGLU 역양자화 + NVFP4→INT8 LUT.
//!
//! `kernels/sm86/swiglu_nvfp4.cu`의 두 커널과 동일한 수치 규칙을 CPU에서
//! 검증한다. NVFP4는 E2M1(4-bit) 가중치와 16원소 그룹당 UE4M3 스케일을
//! 사용하며, 출력 채널별 INT8 양자화 스케일은 호출자가 사전 계산해 넘긴다.
//!
//! - [`swiglu_i8_dequant_ref`]: W8A8 INT32 Gate/Up → FP32 역양자화 → SwiGLU.
//! - [`nvfp4_dequant_ref`]: NVFP4 → FP32 역양자화.
//! - [`nvfp4_to_i8_lut_ref`]: NVFP4 → 출력 채널별 INT8.
//! - [`f32_to_bf16_bits`] / [`bf16_bits_to_f32`]: CUDA RNE BF16 변환 참조.

use crate::e4m3::e4m3_to_f32;

/// E2M1 4-bit 코드 개수.
pub const E2M1_LEN: usize = 16;
/// NVFP4 E2M1 스케일 그룹 크기(원소 수).
pub const NVFP4_GROUP: usize = 16;

/// E2M1(sign 1 + exp 2 bias 1 + man 1) 4-bit 코드를 f32로 변환한다.
///
/// 양수 값은 `{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`이며,
/// 코드 8..15는 부호만 반대다. 코드는 하위 4bit만 사용한다.
pub fn e2m1_to_f32(code: u8) -> f32 {
    let c = code & 0x0F;
    let sign = (c >> 3) & 1;
    let exp = (c >> 1) & 0x03;
    let man = c & 0x01;
    let magnitude = if exp == 0 {
        // 서브노멀: man * 0.5
        f32::from_bits(if man == 0 { 0 } else { 0x3F00_0000 })
    } else {
        // 노멀: (2 + man) * 2^(exp - 2) = 1.man * 2^(exp - 1)
        let bits = (((126 + u32::from(exp)) << 23) | (u32::from(man) << 22)) & 0x7FFF_FFFF;
        f32::from_bits(bits)
    };
    if sign == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// 16-entry E2M1 → f32 LUT을 만든다.
pub fn build_e2m1_lut() -> [f32; E2M1_LEN] {
    let mut lut = [0.0_f32; E2M1_LEN];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = e2m1_to_f32(i as u8);
    }
    lut
}

/// UE4M3(E4M3 layout, sign bit 0) 스케일 바이트를 f32로 변환한다.
///
/// 커널과 동일하게 sign bit를 무시하고 양수 E4M3 규칙을 적용한다.
pub fn ue4m3_to_f32(byte: u8) -> f32 {
    e4m3_to_f32(byte & 0x7F)
}

/// CUDA `__float2bfloat16_rn`과 동일한 round-to-nearest-even BF16 변환.
///
/// 반환값은 BF16 16-bit 비트 패턴이다. NaN은 sign과 payload 상위 비트를
/// 보존하되 quiet bit를 세운다.
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// BF16 16-bit 비트 패턴을 f32로 변환한다(하위 16bit 0 패딩).
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// FP32 SiLU: `x / (1 + exp(-x))`.
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Fused SwiGLU 역양자화 수학 참조(FP32).
///
/// `gate`, `up`는 `rows * cols` 길이의 W8A8 INT32 출력이며,
/// `out[r, c] = SiLU(gate[r, c] * (s_a * s_w)) * (up[r, c] * (s_a * s_w))`.
/// BF16 반올림 전 FP32 값을 반환한다.
pub fn swiglu_i8_dequant_ref(
    gate: &[i32],
    up: &[i32],
    rows: usize,
    cols: usize,
    s_a: f32,
    s_w: f32,
) -> Vec<f32> {
    let len = rows * cols;
    assert_eq!(gate.len(), len, "gate 길이는 rows * cols여야 한다");
    assert_eq!(up.len(), len, "up 길이는 rows * cols여야 한다");
    let deq = s_a * s_w;
    gate.iter()
        .zip(up.iter())
        .map(|(&g_i, &u_i)| {
            let g = g_i as f32 * deq;
            let u = u_i as f32 * deq;
            silu_f32(g) * u
        })
        .collect()
}

/// 커널 출력과 동일한 BF16 비트로 변환한 SwiGLU 역양자화 참조.
pub fn swiglu_i8_dequant_bf16_ref(
    gate: &[i32],
    up: &[i32],
    rows: usize,
    cols: usize,
    s_a: f32,
    s_w: f32,
) -> Vec<u16> {
    swiglu_i8_dequant_ref(gate, up, rows, cols, s_a, s_w)
        .into_iter()
        .map(f32_to_bf16_bits)
        .collect()
}

/// NVFP4 가중치(E2M1 + 16원소 UE4M3 스케일)를 f32로 역양자화한다.
///
/// `packed`는 `[rows, k/2]`(짝수 인덱스 k는 하위 니블, 홀수 k는 상위 니블),
/// `scales`는 `[rows, k/16]` UE4M3 바이트다. `k`는 16의 배수여야 한다.
pub fn nvfp4_dequant_ref(packed: &[u8], scales: &[u8], rows: usize, k: usize) -> Vec<f32> {
    assert!(k % NVFP4_GROUP == 0, "k는 16의 배수여야 한다");
    let packed_row = k / 2;
    let scale_row = k / NVFP4_GROUP;
    assert_eq!(packed.len(), rows * packed_row, "packed 길이 불일치");
    assert_eq!(scales.len(), rows * scale_row, "scales 길이 불일치");

    let e2m1 = build_e2m1_lut();
    let mut out = vec![0.0_f32; rows * k];
    for row in 0..rows {
        for col in 0..k {
            let byte = packed[row * packed_row + (col >> 1)];
            let code = if col & 1 == 0 { byte & 0x0F } else { byte >> 4 };
            let scale = ue4m3_to_f32(scales[row * scale_row + (col >> 4)]);
            out[row * k + col] = e2m1[usize::from(code)] * scale;
        }
    }
    out
}

/// NVFP4 가중치를 출력 채널별 INT8로 변환한다(`nvfp4_to_i8_lut_kernel` 참조).
///
/// `out_inv_scale[row] = 127 / row_max_abs`이며, 0이면 해당 행은 모두 0이 된다.
/// 변환은 분기 없이 `round_ties_even` 후 `[-127, 127]`으로 클램프한다.
pub fn nvfp4_to_i8_lut_ref(
    packed: &[u8],
    scales: &[u8],
    rows: usize,
    k: usize,
    out_inv_scale: &[f32],
) -> Vec<i8> {
    assert_eq!(out_inv_scale.len(), rows, "out_inv_scale 길이는 rows여야 한다");
    let deq = nvfp4_dequant_ref(packed, scales, rows, k);
    let mut out = Vec::with_capacity(deq.len());
    for row in 0..rows {
        let inv = out_inv_scale[row];
        for col in 0..k {
            let q = (deq[row * k + col] * inv).round_ties_even();
            let clamped = q.clamp(-127.0, 127.0) as i8;
            out.push(clamped);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(f: f32) -> u32 {
        f.to_bits()
    }

    #[test]
    fn e2m1_all_16_codes_exhaustive() {
        // 양수 8코드: E2M1 표준 값(0, 0.5, 1, 1.5, 2, 3, 4, 6)
        let expected_pos = [0.0_f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (code, &want) in expected_pos.iter().enumerate() {
            let got = e2m1_to_f32(code as u8);
            assert_eq!(got, want, "positive E2M1 code {code:#x}");
            assert_eq!(bits(got), bits(want), "positive bits code {code:#x}");
        }
        // 음수 8코드: 부호만 반대(-0 포함)
        for code in 8..16usize {
            let pos = e2m1_to_f32((code - 8) as u8);
            let neg = e2m1_to_f32(code as u8);
            assert_eq!(bits(neg), bits(-pos), "negative E2M1 code {code:#x}");
        }
        assert_eq!(bits(e2m1_to_f32(8)), bits(-0.0));

        // 16-entry LUT과 스칼라 함수 일치 + 상위 비트 무시 확인
        let lut = build_e2m1_lut();
        for code in 0..16u8 {
            assert_eq!(bits(lut[usize::from(code)]), bits(e2m1_to_f32(code)));
        }
        assert_eq!(e2m1_to_f32(0x1B), e2m1_to_f32(0x0B));
        assert_eq!(e2m1_to_f32(0xFF), e2m1_to_f32(0x0F));
        assert_eq!(lut.len(), E2M1_LEN);
    }

    #[test]
    fn ue4m3_masks_sign_and_reuses_e4m3_values() {
        assert_eq!(ue4m3_to_f32(0x00), 0.0);
        assert_eq!(ue4m3_to_f32(0x38), 1.0);
        assert_eq!(ue4m3_to_f32(0x7E), 448.0);
        // sign bit가 들어와도 unsigned 규칙으로 양수 값을 반환
        assert_eq!(ue4m3_to_f32(0xB8), 1.0);
        assert_eq!(bits(ue4m3_to_f32(0x39)), bits(1.125));
    }

    #[test]
    fn swiglu_dequant_numerical_precision_and_bf16_rounding() {
        // rows=2, cols=3. gate/up 값과 스케일을 조합해 알려진 값 검증.
        let gate = [0, 16, -16, 32, 8, -64];
        let up = [0, 16, 16, 8, -16, 4];
        let s_a = 0.125_f32;
        let s_w = 2.0_f32; // deq = 0.25
        let out = swiglu_i8_dequant_ref(&gate, &up, 2, 3, s_a, s_w);
        let bf = swiglu_i8_dequant_bf16_ref(&gate, &up, 2, 3, s_a, s_w);

        for i in 0..6usize {
            let g = gate[i] as f32 * 0.25;
            let u = up[i] as f32 * 0.25;
            // 독립적인 f64 수학 참조
            let g64 = f64::from(g);
            let u64 = f64::from(u);
            let ref64 = (g64 / (1.0 + (-g64).exp())) * u64;
            let ref32 = ref64 as f32;

            // FP32 경로는 f64 대비 BF16 반올림 반울 이내의 오차만 허용.
            let rtol = 2.0_f32.powi(-8); // BF16 mantissa 7bit -> half-ulp ~ 2^-8
            let tol = ref32.abs() * rtol + 1e-6;
            assert!(
                (out[i] - ref32).abs() <= tol,
                "i={i} out={} ref32={ref32} ref64={ref64}",
                out[i]
            );

            // BF16 비트 → f32 복원값은 f64 참조에 대해 BF16 half-ulp(≈2^-8) 이내.
            let bf_val = bf16_bits_to_f32(bf[i]);
            let tol_bf = (ref64.abs() as f32) * rtol + 1e-6;
            assert!(
                (bf_val - ref32).abs() <= tol_bf,
                "bf16 i={i} bf={bf_val} ref={ref32}"
            );
        }

        // gate=0이면 SiLU(0)=0이므로 up=0이어도 정확히 +0.
        assert_eq!(bf[0], 0);
        // gate=32*0.25=8, up=8*0.25=2: silu(8)*2
        let expected4 = silu_f32(8.0) * 2.0;
        assert_eq!(bf16_bits_to_f32(bf[3]), bf16_bits_to_f32(f32_to_bf16_bits(expected4)));
        // 큰 음수 gate는 출력이 0에 가깝다.
        assert!(out[5].abs() < 1e-3);
    }

    #[test]
    fn f32_to_bf16_bits_rounds_to_nearest_even() {
        assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
        assert_eq!(f32_to_bf16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-2.5), 0xC020);
        // BF16 정확히 표현되는 값은 손실 없음
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xFF80);
        assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::NAN)).is_nan());
        // 반올림 tie: 0x3F80_8000(1.0 + half ulp)은 even(0x3F80)으로,
        // 0x3F81_8000은 even(0x3F82)으로 라운드된다.
        let tie_even = f32::from_bits(0x3F80_8000);
        let tie_odd = f32::from_bits(0x3F81_8000);
        assert_eq!(f32_to_bf16_bits(tie_even), 0x3F80);
        assert_eq!(f32_to_bf16_bits(tie_odd), 0x3F82);
    }

    #[test]
    fn nvfp4_dequant_and_i8_conversion_match_scalar_reference() {
        // row 0: k=16, packed 8 bytes, scale 0x38(=1.0).
        // packed[0] = 0x21 -> low code=1(0.5), high code=2(1.0)
        // packed[1] = 0x43 -> low code=3(1.5), high code=4(2.0)
        // packed[2] = 0x65 -> low code=5(3.0), high code=6(4.0)
        // packed[3] = 0x87 -> low code=7(6.0), high code=8(-0.0)
        // packed[4] = 0x11 -> code 1(0.5) 두 개, packed[5..8] = 0x00
        let mut packed = vec![0x21u8, 0x43, 0x65, 0x87, 0x00, 0x00, 0x00, 0x00];
        packed[4] = 0x11;
        let scales = vec![0x38u8]; // 그룹 스케일 1.0

        let deq = nvfp4_dequant_ref(&packed, &scales, 1, 16);
        let expected = [
            0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ];
        for i in 0..16usize {
            assert_eq!(deq[i], expected[i], "dequant col {i}");
        }

        let inv = [2.0_f32]; // 0.5*2=1, 1.0*2=2, ... 6.0*2=12
        let q = nvfp4_to_i8_lut_ref(&packed, &scales, 1, 16, &inv);
        let expected_q = [1i8, 2, 3, 4, 6, 8, 12, 0, 1, 1, 0, 0, 0, 0, 0, 0];
        assert_eq!(q, expected_q);

        // 127 클램프 및 0 스케일 행
        let inv_big = [200.0_f32];
        let q_big = nvfp4_to_i8_lut_ref(&packed, &scales, 1, 16, &inv_big);
        assert_eq!(q_big[6], 127);
        assert_eq!(q_big[0], 100);
        let q_zero = nvfp4_to_i8_lut_ref(&packed, &scales, 1, 16, &[0.0]);
        assert!(q_zero.iter().all(|&v| v == 0));
    }

    #[test]
    fn nvfp4_groups_use_independent_scales_per_16_elements() {
        // k=32(그룹 2개), row 2. 모든 니블 = code 2(1.0).
        // 스케일: row0 [0x38=1.0, 0x40=2.0], row1 [0x3C=1.5, 0x00=0.0].
        let rows = 2usize;
        let k = 32usize;
        let packed = vec![0x22u8; rows * (k / 2)];
        let scales = vec![0x38u8, 0x40, 0x3C, 0x00];
        let deq = nvfp4_dequant_ref(&packed, &scales, rows, k);
        for col in 0..k {
            let want0 = if col < 16 { 1.0 } else { 2.0 };
            let want1 = if col < 16 { 1.5 } else { 0.0 };
            assert_eq!(deq[col], want0, "row0 col {col}");
            assert_eq!(deq[k + col], want1, "row1 col {col}");
        }

        // 코드 15(-6.0) * 0x38(1.0) = -6.0, inv=1 -> -6
        let neg_packed = vec![0xFFu8; rows * (k / 2)];
        let neg_scales = vec![0x38u8; rows * (k / NVFP4_GROUP)];
        let q = nvfp4_to_i8_lut_ref(&neg_packed, &neg_scales, rows, k, &[1.0, 1.0]);
        assert!(q.iter().all(|&v| v == -6));
    }

    #[test]
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/swiglu_nvfp4.cu");
        assert!(src.contains("extern \"C\" __global__ void swiglu_i8_dequant_kernel"));
        assert!(src.contains("extern \"C\" __global__ void nvfp4_to_i8_lut_kernel"));
        assert!(src.contains("__shared__ float e4m3_lut[256]"));
        assert!(src.contains("__syncthreads()"));
        assert!(src.contains("__nv_bfloat16"));
        assert!(src.contains("__float2bfloat16_rn"));
        // 2D grid 인덱싱 및 64-bit div/mod 부재 계약
        assert!(src.contains("blockIdx.x"));
        assert!(src.contains("blockIdx.y"));
        assert!(src.contains("e4m3_decode_f32_branchless"));
        assert!(src.contains("e2m1_decode_f32_branchless"));
        assert!(!src.contains("blockIdx.x /"));
        assert!(!src.contains(" / block"));
        assert!(!src.contains(" % "));
    }
}
