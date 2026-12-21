//! Phase 1-2 커널 호스트 참조 구현: Muse 디코드/검증용 NVFP4 GEMV/GEMM.
//!
//! `kernels/sm86/nvfp4_gemv.cu`의 두 커널과 동일한 수치 규칙을 CPU에서
//! 검증한다. 가중치는 `[N, K/2]` E2M1 니블 + `[N, K/16]` UE4M3 16원소 블록
//! 스케일이며, 텐서 스케일은 누산 종료 후 **1회만** 적용한다.
//!
//! - [`nvfp4_gemv_m1_lut_ref`]: `M=1` (`spec0`) 디코드 NVFP4 GEMV.
//! - [`nvfp4_verify_m17_lut_ref`]: `M=1..17` (DFlash2 `spec16` 검증) NVFP4 GEMM.
//!   가중치는 토큰 수 `M`과 무관하게 1회만 역양자화되어 `M`개 토큰이 공유한다.
//! - [`nvfp4_gemv_m1_lut_f32_ref`] / [`nvfp4_verify_m17_lut_f32_ref`]:
//!   BF16 반올림 전 FP32 출력 참조.

use crate::swiglu_ref::{
    bf16_bits_to_f32, build_e2m1_lut, f32_to_bf16_bits, ue4m3_to_f32,
};

/// `nvfp4_verify_m17_lut_kernel`이 지원하는 최대 토큰 행 수(DFlash2 `spec16` 검증).
pub const NVFP4_GEMV_MAX_ROWS: usize = 17;
/// `nvfp4_verify_m17_lut_kernel` 계약 블록 스레드 수(워프 8개).
pub const NVFP4_GEMV_BLOCK_THREADS: usize = 256;
/// `nvfp4_gemv_m1_lut_kernel` 블록당 워프 수(워프당 출력 채널 1행).
pub const NVFP4_GEMV_M1_WARPS_PER_BLOCK: usize = 4;
/// `nvfp4_gemv_m1_lut_kernel` 계약 블록 스레드 수(128스레드).
pub const NVFP4_GEMV_M1_BLOCK_THREADS: usize =
    NVFP4_GEMV_M1_WARPS_PER_BLOCK * 32;
/// `nvfp4_gemv_m1_lut_kernel`이 공유메모리에 캐시하는 BF16 x 타일 원소 수.
pub const NVFP4_GEMV_M1_X_TILE_ELEMS: u32 = 4096;
/// `nvfp4_gemv_m1_lut_kernel` 동적 공유 메모리 바이트(x 타일 BF16 4096원소).
pub const NVFP4_GEMV_M1_SHARED_BYTES: u32 = NVFP4_GEMV_M1_X_TILE_ELEMS * 2;
/// NVFP4 16원소 블록 스케일 그룹 크기.
pub const NVFP4_GEMV_GROUP: usize = 16;

fn assert_weight_and_input_layout(
    packed: &[u8],
    scales: &[u8],
    x_bf16: &[u16],
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k % 32 == 0, "k는 32의 배수여야 한다(uint4 16B 정렬)");
    assert!(m >= 1, "m은 1 이상이어야 한다");
    assert_eq!(
        packed.len(),
        n * (k / 2),
        "packed 길이는 n * (k / 2)여야 한다"
    );
    assert_eq!(
        scales.len(),
        n * (k / NVFP4_GEMV_GROUP),
        "scales 길이는 n * (k / 16)이어야 한다"
    );
    assert_eq!(x_bf16.len(), m * k, "x_bf16 길이는 m * k여야 한다");
}

/// NVFP4 GEMV/GEMM 공통 FP32 참조(행 우선 `[m, n]`).
///
/// 가중치 역양자화는 `(n, k)`마다 1회만 계산해 `m`개 토큰 누산에 재사용한다.
fn nvfp4_gemv_f32_impl(
    packed: &[u8],
    scales: &[u8],
    x_bf16: &[u16],
    m: usize,
    n: usize,
    k: usize,
    tensor_scale: f32,
) -> Vec<f32> {
    assert_weight_and_input_layout(packed, scales, x_bf16, m, n, k);

    let e2m1 = build_e2m1_lut();
    let packed_row = k / 2;
    let scale_row = k / NVFP4_GEMV_GROUP;

    let x: Vec<f32> = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let mut out = vec![0.0_f32; m * n];

    for row in 0..n {
        // 가중치 행 1회 역양자화(토큰 m과 무관).
        let packed_base = row * packed_row;
        let scale_base = row * scale_row;
        let mut deq = Vec::with_capacity(k);
        for col in 0..k {
            let byte = packed[packed_base + (col >> 1)];
            let code = if col & 1 == 0 { byte & 0x0F } else { byte >> 4 };
            let scale = ue4m3_to_f32(scales[scale_base + (col >> 4)]);
            deq.push(e2m1[usize::from(code)] * scale);
        }
        for token in 0..m {
            let x_row = &x[token * k..(token + 1) * k];
            let mut acc = 0.0_f32;
            for col in 0..k {
                acc = deq[col].mul_add(x_row[col], acc);
            }
            // 텐서 스케일은 누산 종료 후 1회만 적용한다.
            out[token * n + row] = acc * tensor_scale;
        }
    }
    out
}

/// `nvfp4_gemv_m1_lut_kernel`의 FP32 참조(`M=1`, 출력 `[N]`).
pub fn nvfp4_gemv_m1_lut_f32_ref(
    packed: &[u8],
    scales: &[u8],
    x_bf16: &[u16],
    n: usize,
    k: usize,
    tensor_scale: f32,
) -> Vec<f32> {
    assert_weight_and_input_layout(packed, scales, x_bf16, 1, n, k);
    nvfp4_gemv_f32_impl(packed, scales, x_bf16, 1, n, k, tensor_scale)
}

/// `nvfp4_gemv_m1_lut_kernel`의 BF16 비트 출력 참조(`M=1`, 출력 `[N]`).
pub fn nvfp4_gemv_m1_lut_ref(
    packed: &[u8],
    scales: &[u8],
    x_bf16: &[u16],
    n: usize,
    k: usize,
    tensor_scale: f32,
) -> Vec<u16> {
    nvfp4_gemv_m1_lut_f32_ref(packed, scales, x_bf16, n, k, tensor_scale)
        .into_iter()
        .map(f32_to_bf16_bits)
        .collect()
}

/// `nvfp4_verify_m17_lut_kernel`의 FP32 참조(`M=1..17`, 출력 `[M, N]`).
pub fn nvfp4_verify_m17_lut_f32_ref(
    packed: &[u8],
    scales: &[u8],
    x_bf16: &[u16],
    m: usize,
    n: usize,
    k: usize,
    tensor_scale: f32,
) -> Vec<f32> {
    assert!(
        (1..=NVFP4_GEMV_MAX_ROWS).contains(&m),
        "m은 1..={NVFP4_GEMV_MAX_ROWS}여야 한다"
    );
    nvfp4_gemv_f32_impl(packed, scales, x_bf16, m, n, k, tensor_scale)
}

/// `nvfp4_verify_m17_lut_kernel`의 BF16 비트 출력 참조(`M=1..17`, 출력 `[M, N]`).
pub fn nvfp4_verify_m17_lut_ref(
    packed: &[u8],
    scales: &[u8],
    x_bf16: &[u16],
    m: usize,
    n: usize,
    k: usize,
    tensor_scale: f32,
) -> Vec<u16> {
    nvfp4_verify_m17_lut_f32_ref(packed, scales, x_bf16, m, n, k, tensor_scale)
        .into_iter()
        .map(f32_to_bf16_bits)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 테스트 전용 독립 E2M1 표(양수 8코드, 음수는 부호 반전).
    const E2M1_SPEC: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    fn decode_nibble(code: u8) -> f32 {
        let mag = E2M1_SPEC[(code & 0x07) as usize];
        if code & 0x08 != 0 {
            -mag
        } else {
            mag
        }
    }

    fn f32_to_bf16_input(v: f32) -> u16 {
        f32_to_bf16_bits(v)
    }

    #[test]
    fn m1_block_scale_tensor_scale_and_bf16_output() {
        // n=1, k=32(16원소 그룹 2개), 모든 니블 code 2(=1.0).
        let packed = vec![0x22u8; 16];
        // 그룹0 스케일 0x38=1.0, 그룹1 스케일 0x40=2.0.
        let scales = vec![0x38u8, 0x40];
        // x: 앞 16개 1.0, 뒤 16개 2.0.
        let mut x = vec![f32_to_bf16_input(1.0); 32];
        for slot in &mut x[16..] {
            *slot = f32_to_bf16_input(2.0);
        }
        let tensor_scale = 0.5_f32;

        // dot = 16*1*1 + 16*2*2 = 80, tensor_scale 1회 적용 -> 40.
        let f32_out = nvfp4_gemv_m1_lut_f32_ref(&packed, &scales, &x, 1, 32, tensor_scale);
        assert_eq!(f32_out, vec![40.0]);
        let bf16_out = nvfp4_gemv_m1_lut_ref(&packed, &scales, &x, 1, 32, tensor_scale);
        assert_eq!(bf16_out, vec![f32_to_bf16_bits(40.0)]);
        assert_eq!(bf16_out[0], 0x4220);

        // 텐서 스케일은 누산 후 1회만 적용: 스케일 2배 시 출력도 정확히 2배.
        let base = nvfp4_gemv_m1_lut_f32_ref(&packed, &scales, &x, 1, 32, 1.0);
        let doubled = nvfp4_gemv_m1_lut_f32_ref(&packed, &scales, &x, 1, 32, 2.0);
        assert_eq!(base, vec![80.0]);
        assert_eq!(doubled[0], base[0] * 2.0);
    }

    #[test]
    fn sixteen_element_block_scales_are_independent() {
        // k=64(그룹 4개), 모든 니블 code 2(1.0), x 전부 1.0.
        let packed = vec![0x22u8; 32];
        // 1.0, 2.0, 1.5, 0.0
        let scales = vec![0x38u8, 0x40, 0x3C, 0x00];
        let x = vec![f32_to_bf16_input(1.0); 64];
        // dot = 16*(1.0 + 2.0 + 1.5 + 0.0) = 72.
        let out = nvfp4_gemv_m1_lut_f32_ref(&packed, &scales, &x, 1, 64, 1.0);
        assert_eq!(out, vec![72.0]);

        // 그룹1 스케일만 2.0 -> 0.5로 바꾸면 해당 16원소 기여가 16*(0.5-2.0)=-24 감소.
        let scales_mod = vec![0x38u8, 0x30, 0x3C, 0x00]; // 0x30 = 0.5
        let out_mod = nvfp4_gemv_m1_lut_f32_ref(&packed, &scales_mod, &x, 1, 64, 1.0);
        assert_eq!(out_mod, vec![48.0]);
    }

    #[test]
    fn m17_verify_matches_independent_f64_reference() {
        let m = 17usize;
        let n = 3usize;
        let k = 64usize;
        let tensor_scale = 0.75_f32;

        // 가중치: 행/열마다 다른 니블 코드와 16원소 블록 스케일.
        let mut packed = vec![0u8; n * (k / 2)];
        let mut scales = vec![0u8; n * (k / 16)];
        let scale_bytes = [0x38u8, 0x3C, 0x40, 0x34]; // 1.0, 1.5, 2.0, 0.75
        for row in 0..n {
            for col in 0..k {
                let code = ((row * 5 + col * 3 + 1) % 16) as u8;
                let idx = row * (k / 2) + (col >> 1);
                if col & 1 == 0 {
                    packed[idx] |= code;
                } else {
                    packed[idx] |= code << 4;
                }
            }
            for g in 0..(k / 16) {
                scales[row * (k / 16) + g] = scale_bytes[(row + g) % scale_bytes.len()];
            }
        }

        // 활성: 토큰/열마다 다른 BF16 값.
        let mut x = vec![0u16; m * k];
        for token in 0..m {
            for col in 0..k {
                let v = ((token as f32) * 0.25 - 2.0) + ((col % 7) as f32) * 0.5;
                x[token * k + col] = f32_to_bf16_input(v);
            }
        }

        let got_f32 = nvfp4_verify_m17_lut_f32_ref(
            &packed,
            &scales,
            &x,
            m,
            n,
            k,
            tensor_scale,
        );
        let got_bf16 = nvfp4_verify_m17_lut_ref(
            &packed,
            &scales,
            &x,
            m,
            n,
            k,
            tensor_scale,
        );
        assert_eq!(got_f32.len(), m * n);
        assert_eq!(got_bf16.len(), m * n);

        // 독립 f64 스칼라 참조와 대조(BF16 half-ulp 이내).
        for token in 0..m {
            for row in 0..n {
                let mut acc64 = 0.0_f64;
                for col in 0..k {
                    let byte = packed[row * (k / 2) + (col >> 1)];
                    let code = if col & 1 == 0 { byte & 0x0F } else { byte >> 4 };
                    // 테스트 전용 E2M1 표 사용
                    let w = f64::from(decode_nibble(code));
                    // 블록 스케일 byte는 알려진 4개 값 중 하나이므로 독립 표로 디코드.
                    let sb = scales[row * (k / 16) + (col >> 4)];
                    let block_scale = match sb {
                        0x38 => 1.0_f64,
                        0x3C => 1.5_f64,
                        0x40 => 2.0_f64,
                        0x34 => 0.75_f64,
                        other => panic!("예상치 못한 스케일 바이트: {other:#x}"),
                    };
                    let xv = f64::from(bf16_bits_to_f32(x[token * k + col]));
                    acc64 += w * block_scale * xv;
                }
                let expect = (acc64 * f64::from(tensor_scale)) as f32;
                let i = token * n + row;
                let rtol = 2.0_f32.powi(-8);
                let tol = expect.abs() * rtol + 1e-5;
                assert!(
                    (got_f32[i] - expect).abs() <= tol,
                    "token={token} row={row} got={} expect={expect}",
                    got_f32[i]
                );
                let bf_val = bf16_bits_to_f32(got_bf16[i]);
                let tol_bf = expect.abs() * rtol + 1e-5;
                assert!(
                    (bf_val - expect).abs() <= tol_bf,
                    "token={token} row={row} bf={bf_val} expect={expect}"
                );
            }
        }
    }

    #[test]
    fn m17_single_row_matches_m1_kernel_reference() {
        let n = 2usize;
        let k = 32usize;
        let packed = vec![0x31u8; n * (k / 2)];
        let scales = vec![0x38u8, 0x3C, 0x40, 0x34];
        let x: Vec<u16> = (0..k)
            .map(|col| f32_to_bf16_input((col as f32) * 0.125 - 1.0))
            .collect();

        let m1 = nvfp4_gemv_m1_lut_ref(&packed, &scales, &x, n, k, 0.5);
        let m17_row0 = nvfp4_verify_m17_lut_ref(&packed, &scales, &x, 1, n, k, 0.5);
        assert_eq!(m1, m17_row0);

        // M=17에서도 각 토큰 행이 개별 M=1 계산과 비트 일치한다.
        let mut x17 = Vec::with_capacity(17 * k);
        for token in 0..17usize {
            for col in 0..k {
                let v = (col as f32) * 0.125 - 1.0 + (token as f32) * 0.25;
                x17.push(f32_to_bf16_input(v));
            }
        }
        let m17 = nvfp4_verify_m17_lut_ref(&packed, &scales, &x17, 17, n, k, 0.5);
        assert_eq!(m17.len(), 17 * n);
        for token in 0..17usize {
            let x_row = &x17[token * k..(token + 1) * k];
            let expected = nvfp4_gemv_m1_lut_ref(&packed, &scales, x_row, n, k, 0.5);
            assert_eq!(
                &m17[token * n..(token + 1) * n],
                &expected[..],
                "token {token} 행이 M=1 참조와 달라짐"
            );
        }
        assert_eq!(m1, m17[..n]);
    }

    #[test]
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/nvfp4_gemv.cu");
        assert!(src.contains("extern \"C\" __global__ void nvfp4_gemv_m1_lut_kernel"));
        assert!(src.contains("extern \"C\" __global__ void nvfp4_verify_m17_lut_kernel"));
        assert!(src.contains("__shared__ float e4m3_lut[256]"));
        assert!(src.contains("init_e4m3_lut(e4m3_lut)"));
        assert!(src.contains("e4m3_decode_f32_branchless"));
        assert!(src.contains("e2m1_decode_f32_branchless"));
        assert!(src.contains("const uint4 v = *reinterpret_cast<const uint4*>"));
        assert!(src.contains("__nv_bfloat16"));
        // 두 경로 모두 곱의 출력을 FP32로 유지하고 다음 GEMV의 입력에서만 반올림한다.
        assert_eq!(src.matches("float* __restrict__ out,").count(), 2);
        assert!(!src.contains("__float2bfloat16_rn"));
        assert!(src.contains("__shfl_down_sync"));
        assert!(src.contains("__syncthreads()"));
        // M=1 커널: 워프당 1행, 128스레드 블록, 공유 메모리/장벽 없이 워프 환원.
        assert!(src.contains("NVFP4_GEMV_M1_WARPS_PER_BLOCK 4"));
        assert!(src.contains("dot_word8_m1_vec"));
        // M=17 커널: 가중치 청크 로드/디코드는 k 루프 안에서 1회, M 루프는 누산에만 사용.
        assert!(src.contains("NVFP4_GEMV_MAX_ROWS 17"));
        assert!(src.contains("accumulate_word8_multi"));
        // 텐서 스케일은 각 커널에서 워프 합산 후 정확히 1회만 곱한다.
        assert_eq!(src.matches("total *= tensor_scale;").count(), 2);
        assert!(!src.contains(" % "));
        assert!(!src.contains(" / block"));
    }
}
