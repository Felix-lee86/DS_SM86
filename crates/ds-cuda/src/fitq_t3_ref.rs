//! FITQ-t3 규범 디코더 CPU 참조 구현(`FORMAT.md` §6.2/§6.6/§6.8).
//!
//! `fitq_sm86.cu`의 `fitq_t3_window` + `fitq_dec_t2_chunk`와 같은 수식을 호스트에서 재현해
//! 규범 테스트 벡터로 커널 수식의 정합성을 단위 시험한다.

/// SyAv 곱셈 상수(`FITQ_SYAV_K`, t2/t3 공용).
const SYAV_K: [u32; 4] = [0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED];

/// 타일(24 u32 = 768비트)의 스텝 `t`(0..64) 32비트 창: 비트 `(12t - 20) mod 768`부터.
pub fn t3_window(tile: &[u32; 24], t: usize) -> u32 {
    let start = (12 * t + 768 - 20) % 768;
    let wi = start >> 5;
    let bo = (start & 31) as u32;
    let a = tile[wi];
    let b = tile[(wi + 1) % 24];
    if bo == 0 {
        a
    } else {
        (a << bo) | (b >> (32 - bo))
    }
}

/// t2/t3 공용 청크 디코드: 반환 바이트 = `q ^ 0x80`(부호 있는 int8 = q - 128).
pub fn dec_t2_chunk(x: u32, c: usize) -> u32 {
    let r1 = x.wrapping_mul(SYAV_K[c]);
    ((r1 & 0x8787_8787).wrapping_mul(0x11)).wrapping_add(r1) ^ 0x8080_8080
}

/// 타일 1개를 256개 `q`(u8, 행 우선 16x16)로 디코드한다.
pub fn t3_decode_tile(tile: &[u32; 24]) -> [u8; 256] {
    let mut q = [0u8; 256];
    for t in 0..64 {
        let s8 = dec_t2_chunk(t3_window(tile, t), t & 3);
        for j in 0..4 {
            q[4 * t + j] = (((s8 >> (8 * j)) & 0xFF) as u8) ^ 0x80;
        }
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `FORMAT.md §6.8` 규범 벡터.
    const TILE: [u32; 24] = [
        0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D,
        0xC5186E29, 0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15,
        0x8CC6CEC6, 0xF6DAAD69, 0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF,
        0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
    ];

    #[test]
    fn t3_normative_vector() {
        let q = t3_decode_tile(&TILE);
        assert_eq!(
            &q[..16],
            &[246, 172, 230, 149, 124, 140, 148, 104, 18, 62, 26, 238, 182, 120, 57, 90]
        );
        let sum: u32 = q.iter().map(|&v| v as u32).sum();
        assert_eq!(sum, 33981);
    }

    #[test]
    fn t3_window_wraps_circularly() {
        // t=0: start = 748 -> 워드 23의 비트 12부터 + 워드 0 상위 20비트
        let w = t3_window(&TILE, 0);
        assert_eq!(w, (TILE[23] << 12) | (TILE[0] >> 20));
        // t=2: start = 4 (4의 배수), 워드 0 내부
        assert_eq!(t3_window(&TILE, 2), (TILE[0] << 4) | (TILE[1] >> 28));
    }
}
