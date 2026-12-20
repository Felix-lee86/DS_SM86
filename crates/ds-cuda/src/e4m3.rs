//! OCP FP8 E4M3(FN) 256-entry LUT 호스트 참조 구현.
//!
//! `kernels/sm86/e4m3_lut.cu`의 소프트웨어 디코드와 동일한 규칙
//! (1 sign + 4 exp bias 7 + 3 mantissa, exp=15/man=7은 NaN, no Inf)을
//! 사용한다. 로컬에 `nvcc`가 없어도 LUT 정확성을 CPU에서 검증한다.

/// E4M3 256-entry LUT 길이.
pub const E4M3_LUT_LEN: usize = 256;

/// E4M3 바이트 1개를 IEEE f32로 변환한다.
pub fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = (byte >> 7) & 1;
    let exp = (byte >> 3) & 0x0F;
    let man = byte & 0x07;
    let magnitude = if exp == 0 {
        // 서브노멀: man * 2^-9 (bias 7, mantissa 3bit)
        (man as f32) * 2.0_f32.powi(-9)
    } else if exp == 15 && man == 7 {
        return f32::NAN;
    } else {
        // (8 + man) * 2^(exp - 10)
        ((8 + man) as f32) * 2.0_f32.powi(i32::from(exp) - 10)
    };
    if sign == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// 256-entry E4M3 → f32 LUT을 만든다.
pub fn build_e4m3_lut() -> [f32; E4M3_LUT_LEN] {
    let mut lut = [0.0_f32; E4M3_LUT_LEN];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = e4m3_to_f32(i as u8);
    }
    lut
}

/// `kernels/sm86/e4m3_lut.cu` 커널과 동일한 스케일 적용 참조 변환.
pub fn convert_e4m3_row_lut(src: &[u8], scale: f32) -> Vec<f32> {
    let lut = build_e4m3_lut();
    src.iter().map(|&b| lut[b as usize] * scale).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(f: f32) -> u32 {
        f.to_bits()
    }

    #[test]
    fn known_ocp_e4m3_vectors() {
        assert_eq!(bits(e4m3_to_f32(0x00)), bits(0.0));
        assert_eq!(bits(e4m3_to_f32(0x80)), bits(-0.0));
        // 최소 서브노멀 = 2^-9
        assert_eq!(e4m3_to_f32(0x01), 2.0_f32.powi(-9));
        assert_eq!(e4m3_to_f32(0x07), 7.0 * 2.0_f32.powi(-9));
        // bias 7: exp=7 -> 2^0, 0x38 = 1.0, 0x39 = 1.125
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x39), 1.125);
        assert_eq!(e4m3_to_f32(0xB8), -1.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0xFE), -448.0);
        // exp=15/man=7만 NaN(무한대 없음)
        assert!(e4m3_to_f32(0x7F).is_nan());
        assert!(e4m3_to_f32(0xFF).is_nan());
        assert_eq!(e4m3_to_f32(0x7D), 416.0);
        assert_eq!(e4m3_to_f32(0x7C), 384.0);
        assert!(!e4m3_to_f32(0x7C).is_nan());
    }

    #[test]
    fn lut_is_exhaustive_and_symmetric() {
        let lut = build_e4m3_lut();
        assert_eq!(lut.len(), E4M3_LUT_LEN);

        for i in 0..256usize {
            let expected = e4m3_to_f32(i as u8);
            if expected.is_nan() {
                assert!(lut[i].is_nan(), "index {i:#04x} must be NaN");
            } else {
                assert_eq!(bits(lut[i]), bits(expected), "index {i:#04x}");
            }
        }

        // 부호 대칭: 하위 7비트가 같고 최상위 비트만 다른 쌍은 부호만 반대.
        for i in 0..128usize {
            let pos = lut[i];
            let neg = lut[i | 0x80];
            if pos.is_nan() {
                assert!(neg.is_nan());
            } else {
                assert_eq!(bits(neg), bits(-pos), "signed pair {i:#04x}");
            }
        }

        // 유한값 범위는 [-448, 448]이며 0이 아닌 최소 절대값은 2^-9.
        let finite: Vec<f32> = lut.iter().copied().filter(|v| v.is_finite()).collect();
        assert_eq!(finite.len(), 254);
        let max = finite.iter().copied().fold(f32::MIN, f32::max);
        let min = finite.iter().copied().fold(f32::MAX, f32::min);
        assert_eq!(max, 448.0);
        assert_eq!(min, -448.0);
        let min_nonzero = finite
            .iter()
            .map(|v| v.abs())
            .filter(|v| *v > 0.0)
            .fold(f32::MAX, f32::min);
        assert_eq!(min_nonzero, 2.0_f32.powi(-9));
    }

    #[test]
    fn row_conversion_applies_scale_and_matches_scalar() {
        let src = [0x00u8, 0x38, 0xB8, 0x7E, 0x01];
        let out = convert_e4m3_row_lut(&src, 2.5);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 2.5);
        assert_eq!(out[2], -2.5);
        assert_eq!(out[3], 1120.0);
        assert_eq!(out[4], 2.5 * 2.0_f32.powi(-9));
    }

    #[test]
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/e4m3_lut.cu");
        assert!(src.contains("__shared__ __half lut[256]"));
        assert!(src.contains("extern \"C\" __global__ void e4m3_lut_row_convert"));
        assert!(src.contains("extern \"C\" __global__ void e4m3_lut_build"));
    }
}
