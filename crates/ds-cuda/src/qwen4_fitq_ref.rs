//! Qwen4 FITQ 1.0 CPU 참조 디코더(`FORMAT.md` §5–§7).
//!
//! Muse-Glimmer 경로와 완전히 격리된 신규 모듈로, Qwen4 `.fitq` 모델에 등장하는 모든 양자화 포맷을
//! 순수 Rust CPU만으로 복원한다.
//!
//! - 코덱 7종: `t2`, `t2p5`, `t3`(SyAv) + `t3p5`, `t4`, `t5`, `t6`(split-trellis) — [`decode_fitq_packed_tier`]
//! - 저장 종류: `packed`, `plain8`, `int8row`, `packedrow`, `signs`(회전용)
//! - 회전 복원: 전력 2 FWHT(`had_block_in`, `had_block_out`) + `signs`/`out_signs` 적용
//! - `.fitq` 파일 참조 리더([`FitqFileRef`]): 헤더 JSON 파싱, 텐서별 원본/회전 기저 fp32 복원, `int8row` 행 조회
//!
//! 수치는 `FORMAT.md §6.8` 공식 테스트 벡터 19개로 상시 회귀 검증한다.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde_json::Value;

/// SyAv 계열(`t2`/`t2p5`/`t3`) 공용 4상수 테이블.
const SYAV_K: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
/// split-trellis 계열(`t3p5`/`t4`/`t5`/`t6`) 공용 Q2/Q3 coarse 상수.
const FITQ_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const FITQ_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

/// FITQ 1.0 코덱 7종.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitqTier {
    T2,
    T2p5,
    T3,
    T3p5,
    T4,
    T5,
    T6,
}

impl FitqTier {
    pub const ALL: [FitqTier; 7] = [
        FitqTier::T2,
        FitqTier::T2p5,
        FitqTier::T3,
        FitqTier::T3p5,
        FitqTier::T4,
        FitqTier::T5,
        FitqTier::T6,
    ];

    /// 문자열 코드(`"t2"`, `"t3p5"`, …)를 코덱으로 변환한다.
    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "t2" => Some(FitqTier::T2),
            "t2p5" => Some(FitqTier::T2p5),
            "t3" => Some(FitqTier::T3),
            "t3p5" => Some(FitqTier::T3p5),
            "t4" => Some(FitqTier::T4),
            "t5" => Some(FitqTier::T5),
            "t6" => Some(FitqTier::T6),
            _ => None,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            FitqTier::T2 => "t2",
            FitqTier::T2p5 => "t2p5",
            FitqTier::T3 => "t3",
            FitqTier::T3p5 => "t3p5",
            FitqTier::T4 => "t4",
            FitqTier::T5 => "t5",
            FitqTier::T6 => "t6",
        }
    }

    /// 스텝당 값 개수 V=4(전 코덱 공통).
    pub fn v(self) -> usize {
        4
    }

    /// 상태 창 길이 L.
    pub fn l(self) -> usize {
        match self {
            FitqTier::T3p5 => 24,
            _ => 32,
        }
    }

    /// coarse(또는 monolithic) 스텝당 비트 수 `kS_c`/`kS`.
    pub fn ks_c(self) -> usize {
        match self {
            FitqTier::T2 => 8,
            FitqTier::T2p5 => 10,
            FitqTier::T3 => 12,
            FitqTier::T3p5 => 6,
            FitqTier::T4 | FitqTier::T5 | FitqTier::T6 => 8,
        }
    }

    /// 무부호 planar fine 비트 수(`f_bits`). SyAv 계열은 0.
    pub fn f_bits(self) -> usize {
        match self {
            FitqTier::T3p5 | FitqTier::T4 => 2,
            FitqTier::T5 => 3,
            FitqTier::T6 => 4,
            _ => 0,
        }
    }

    /// 스텝당 총 비트 수(`kS = kS_c + 4·f_bits`).
    pub fn ks(self) -> usize {
        self.ks_c() + 4 * self.f_bits()
    }

    pub fn is_split(self) -> bool {
        self.f_bits() != 0
    }

    pub fn is_q2(self) -> bool {
        matches!(self, FitqTier::T3p5)
    }

    /// split-trellis 값 합산 계수 `sc`.
    pub fn sc(self) -> u32 {
        match self {
            FitqTier::T5 | FitqTier::T6 => 4,
            _ => 1,
        }
    }

    /// split-trellis fine 계수 `delta`.
    pub fn delta(self) -> u32 {
        match self {
            FitqTier::T3p5 | FitqTier::T4 => 4,
            FitqTier::T5 => 7,
            FitqTier::T6 => 3,
            _ => 0,
        }
    }

    /// 역양자화 중심값(정확히 fp32로 표현되는 값).
    pub fn centre(self) -> f32 {
        match self {
            FitqTier::T2 | FitqTier::T2p5 | FitqTier::T3 => 32347.0 / 256.0,
            FitqTier::T3p5 => 21.0,
            FitqTier::T4 => 28.5,
            FitqTier::T5 => 114.5,
            FitqTier::T6 => 112.5,
        }
    }

    /// 256값 타일 1개당 u32 워드 수 W.
    pub fn words(self) -> usize {
        (256 / self.v()) * self.ks() / 32
    }

    /// split-trellis coarse 서브스트림 워드 수 `W_c = ceil(n_steps · kS_c / 32)`.
    pub fn coarse_words(self, n_steps: usize) -> usize {
        (n_steps * self.ks_c() + 31) / 32
    }

    /// split-trellis fine 서브스트림 워드 수 `W_f`.
    pub fn fine_words(self, n_steps: usize) -> usize {
        match self.f_bits() {
            0 => 0,
            2 => n_steps / 4,
            3 => (3 * n_steps + 7) / 8,
            4 => n_steps / 2,
            _ => 0,
        }
    }

    /// 한 링(타일 또는 `packedrow` 조각)의 워드 수. `n_values`는 4의 배수.
    pub fn ring_words(self, n_values: usize) -> usize {
        let ns = n_values / self.v();
        if self.is_split() {
            self.coarse_words(ns) + self.fine_words(ns)
        } else {
            (ns * self.ks() + 31) / 32
        }
    }

    /// `packedrow` 행 1개(`d`값)의 u32 워드 수 S.
    pub fn row_words(self, d: usize) -> usize {
        let nfull = d / 256;
        let r = d % 256;
        nfull * self.words() + if r > 0 { self.ring_words(r) } else { 0 }
    }
}

/// 공식 테스트 벡터/공배치용 공통 디스패처: `tier_code`와 링 워드를 받아 `out_q`(길이=값 개수)에 `q`를 채운다.
pub fn decode_fitq_packed_tier(
    tier_code: &str,
    words: &[u32],
    out_q: &mut [u8],
) -> Result<(), String> {
    let tier = FitqTier::from_code(tier_code)
        .ok_or_else(|| format!("알 수 없는 FITQ 코덱: {tier_code:?}"))?;
    decode_fitq_ring_q(tier, words, out_q.len(), out_q)
}

/// 링(`n_values`값) 하나를 `q`(u8, 0..255)로 언팩한다.
///
/// - `words` 길이는 [`FitqTier::ring_words`]와 정확히 같아야 하며, 패드 비트는 무시한다(별도 검증은 리더 몫).
/// - split-trellis는 `n_values`가 32의 배수여야 한다(§6.3).
pub fn decode_fitq_ring_q(
    tier: FitqTier,
    words: &[u32],
    n_values: usize,
    out_q: &mut [u8],
) -> Result<(), String> {
    if out_q.len() != n_values {
        return Err(format!(
            "{}: out_q 길이 {} != n_values {}",
            tier.code(),
            out_q.len(),
            n_values
        ));
    }
    if n_values == 0 || n_values % tier.v() != 0 {
        return Err(format!(
            "{}: n_values {n_values}는 0이 아니고 {}의 배수여야 한다",
            tier.code(),
            tier.v()
        ));
    }
    if tier.is_split() && n_values % 32 != 0 {
        return Err(format!(
            "{}: split-trellis 링은 n_values가 32의 배수여야 한다(받음 {n_values})",
            tier.code()
        ));
    }
    let ns = n_values / tier.v();
    let expected = tier.ring_words(n_values);
    if words.len() != expected {
        return Err(format!(
            "{}: 링 {n_values}값은 {expected}워드인데 {}워드를 받았다",
            tier.code(),
            words.len()
        ));
    }

    if !tier.is_split() {
        let total_bits = ns * tier.ks();
        let l = tier.l();
        for t in 0..ns {
            let end = (t + 1) * tier.ks();
            let start = ((end % total_bits) + total_bits - (l % total_bits)) % total_bits;
            let x = read_window_msb(words, total_bits, start, l);
            let r1 = x.wrapping_mul(SYAV_K[t & 3]);
            let r = (r1 & 0x8787_8787)
                .wrapping_mul(0x11)
                .wrapping_add(r1);
            for v in 0..4 {
                out_q[4 * t + v] = ((r >> (8 * v)) & 0xFF) as u8;
            }
        }
        return Ok(());
    }

    let w_c = tier.coarse_words(ns);
    let w_f = tier.fine_words(ns);
    if w_c + w_f != words.len() {
        return Err(format!(
            "{}: split 링 워드 배분 {w_c}+{w_f} != {}",
            tier.code(),
            words.len()
        ));
    }
    let coarse = &words[..w_c];
    let fine = &words[w_c..w_c + w_f];
    let total_c_bits = ns * tier.ks_c();
    let l = tier.l();
    for t in 0..ns {
        let end = (t + 1) * tier.ks_c();
        let start = ((end % total_c_bits) + total_c_bits - (l % total_c_bits)) % total_c_bits;
        let x = read_window_msb(coarse, total_c_bits, start, l);
        let a = x.wrapping_mul(FITQ_K0[t & 3]);
        let mut c = (a & 0x0F0F_0F0F).wrapping_add((a >> 4) & 0x0F0F_0F0F);
        if !tier.is_q2() {
            let b = x.wrapping_mul(FITQ_K1[t & 3]);
            c = c.wrapping_add(b & 0x0F0F_0F0F);
        }
        let f = extract_fine(fine, t, tier.f_bits())?;
        let r = tier
            .sc()
            .wrapping_mul(c)
            .wrapping_add(tier.delta().wrapping_mul(f));
        for v in 0..4 {
            out_q[4 * t + v] = ((r >> (8 * v)) & 0xFF) as u8;
        }
    }
    Ok(())
}

/// 원형 MSB-우선 비트 스트림에서 `l`비트 창을 읽는다(가장 오래된 비트가 MSB).
fn read_window_msb(words: &[u32], total_bits: usize, start_bit: usize, l: usize) -> u32 {
    let mut out = 0u32;
    let mut pos = start_bit % total_bits;
    for _ in 0..l {
        let bit = (words[pos >> 5] >> (31 - (pos & 31))) & 1;
        out = (out << 1) | bit;
        pos += 1;
        if pos == total_bits {
            pos = 0;
        }
    }
    out
}

/// planar fine 서브스트림에서 스텝 `t`의 4-레인 fine 비트를 추출한다(§6.3).
fn extract_fine(fine_words: &[u32], t: usize, f_bits: usize) -> Result<u32, String> {
    if f_bits == 2 {
        return Ok((fine_words[t >> 2] >> (2 * (t & 3))) & 0x0303_0303);
    }
    if f_bits == 4 {
        return Ok((fine_words[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F);
    }
    if f_bits == 3 {
        let g = t >> 3;
        let s = t & 7;
        let u0 = fine_words[3 * g];
        let u1 = fine_words[3 * g + 1];
        let u2 = fine_words[3 * g + 2];
        let v = match s {
            0 => u0 & 0x0707_0707,
            1 => (u0 >> 3) & 0x0707_0707,
            2 => u1 & 0x0707_0707,
            3 => (u1 >> 3) & 0x0707_0707,
            4 => u2 & 0x0707_0707,
            5 => (u2 >> 3) & 0x0707_0707,
            6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
            7 => ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606),
            _ => unreachable!(),
        };
        return Ok(v);
    }
    Err(format!("지원하지 않는 f_bits={f_bits}"))
}

/// 16×16 타일 1개(워드 `tier.words()`개)를 256개 `q`(타일 순서 `p = 4t + v`)로 디코드한다.
pub fn decode_fitq_tile_q(tier: FitqTier, words: &[u32]) -> Result<[u8; 256], String> {
    if words.len() != tier.words() {
        return Err(format!(
            "{}: 타일은 {}워드인데 {}워드를 받았다",
            tier.code(),
            tier.words(),
            words.len()
        ));
    }
    let mut q = [0u8; 256];
    decode_fitq_ring_q(tier, words, 256, &mut q)?;
    Ok(q)
}

/// `packed` 행렬의 타일 스트림 전체를 `q`[N×K]로 언팩한다.
///
/// 타일은 행 우선 타일 순서(`i·(K/16)+j`)로 저장되며, 타일 내부 `p=4t+v`는
/// 행 `16i + p/16`, 열 `16j + p%16` 위치다.
pub fn decode_packed_matrix_q(
    tier: FitqTier,
    streams: &[u32],
    n_rows: usize,
    k_cols: usize,
    out_q: &mut [u8],
) -> Result<(), String> {
    if n_rows == 0 || k_cols == 0 || n_rows % 16 != 0 || k_cols % 16 != 0 {
        return Err(format!(
            "{}: packed shape [{n_rows}, {k_cols}]는 16의 배수여야 한다",
            tier.code()
        ));
    }
    let tile_rows = n_rows / 16;
    let tile_cols = k_cols / 16;
    let w = tier.words();
    let want = tile_rows * tile_cols * w;
    if streams.len() != want {
        return Err(format!(
            "{}: streams {}워드 != 기대 {}워드",
            tier.code(),
            streams.len(),
            want
        ));
    }
    if out_q.len() != n_rows * k_cols {
        return Err(format!(
            "{}: out_q {} != {}",
            tier.code(),
            out_q.len(),
            n_rows * k_cols
        ));
    }
    let mut tile = [0u8; 256];
    for i in 0..tile_rows {
        for j in 0..tile_cols {
            let idx = i * tile_cols + j;
            let tw = &streams[idx * w..(idx + 1) * w];
            decode_fitq_ring_q(tier, tw, 256, &mut tile)?;
            for p in 0..256 {
                let r = 16 * i + p / 16;
                let c = 16 * j + p % 16;
                out_q[r * k_cols + c] = tile[p];
            }
        }
    }
    Ok(())
}

/// `packedrow` 행렬(테이블)의 스트림 전체를 `q`[R×d]로 언팩한다.
pub fn decode_packedrow_matrix_q(
    tier: FitqTier,
    streams: &[u32],
    rows: usize,
    d: usize,
    out_q: &mut [u8],
) -> Result<(), String> {
    if rows == 0 || d == 0 || d % 32 != 0 {
        return Err(format!(
            "{}: packedrow shape [{rows}, {d}]는 rows>0, d가 32의 배수여야 한다",
            tier.code()
        ));
    }
    let stride = tier.row_words(d);
    if streams.len() != rows * stride {
        return Err(format!(
            "{}: packedrow streams {}워드 != 기대 {}워드",
            tier.code(),
            streams.len(),
            rows * stride
        ));
    }
    if out_q.len() != rows * d {
        return Err(format!(
            "{}: out_q {} != {}",
            tier.code(),
            out_q.len(),
            rows * d
        ));
    }
    let nfull = d / 256;
    let r = d % 256;
    let w = tier.words();
    for row in 0..rows {
        let base = row * stride;
        let out_base = row * d;
        for p in 0..nfull {
            let off = base + p * w;
            decode_fitq_ring_q(
                tier,
                &streams[off..off + w],
                256,
                &mut out_q[out_base + p * 256..out_base + (p + 1) * 256],
            )?;
        }
        if r > 0 {
            let off = base + nfull * w;
            let tw = tier.ring_words(r);
            decode_fitq_ring_q(
                tier,
                &streams[off..off + tw],
                r,
                &mut out_q[out_base + nfull * 256..out_base + nfull * 256 + r],
            )?;
        }
    }
    Ok(())
}

/// `packed`/`packedrow` 값 `q` 한 행을 회전 기저 fp32로 역양자화한다(§6.7).
///
/// `w̃ = fl32(fl32(fl32(q) − c) · unit) · s_row` 좌→우 fp32 연산 순서를 그대로 따른다.
pub fn dequant_packed_row(
    q: &[u8],
    tier: FitqTier,
    unit: f32,
    s_row: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(q.len(), out.len());
    let c = tier.centre();
    for i in 0..q.len() {
        let v = ((q[i] as f32) - c) * unit;
        out[i] = v * s_row;
    }
}

/// `plain8` 행 하나(`u ∈ 0..255`)를 회전 기저 fp32로 복원한다(§5.2).
pub fn decode_plain8_row(u_row: &[u8], s_row: f32, out: &mut [f32]) {
    debug_assert_eq!(u_row.len(), out.len());
    for i in 0..u_row.len() {
        let q = (u_row[i] as i32 - 128) as f32;
        out[i] = s_row * q;
    }
}

/// `int8row` 행 하나를 원본 기저 fp32로 복원한다(§5.3): `out[c] = scale · (q_row[c] − 128)`.
///
/// `q_row`는 저장된 `u8`(0..255)이며, 128이 0값이다. 회전은 없다.
pub fn decode_int8row_row(q_row: &[u8], scale: f32, out: &mut [f32]) {
    debug_assert_eq!(q_row.len(), out.len());
    for i in 0..q_row.len() {
        let q = (q_row[i] as i32 - 128) as f32;
        out[i] = scale * q;
    }
}

/// 전력 2 길이 블록을 정규화된 Sylvester FWHT로 제자리 변환한다(직교, `H² = I`).
pub fn fwht_block_in_place(x: &mut [f32]) -> Result<(), String> {
    let n = x.len();
    if n == 0 || (n & (n - 1)) != 0 {
        return Err(format!("FWHT 블록 길이 {n}는 0이 아닌 2의 거듭제곱이어야 한다"));
    }
    if n == 1 {
        return Ok(());
    }
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in 0..h {
                let a = x[i + j];
                let b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
        h *= 2;
    }
    let scale = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
    Ok(())
}

/// 입력측 회전의 Hadamard 부분: 각 행의 연속 `block`열 구간에 `H_block`을 적용한다(우측 곱 `W̃ · had_in`).
pub fn had_block_in(
    matrix: &mut [f32],
    rows: usize,
    cols: usize,
    block: usize,
) -> Result<(), String> {
    if block == 0 || (block & (block - 1)) != 0 {
        return Err(format!("had_block_in: block {block}은 2의 거듭제곱이어야 한다"));
    }
    if matrix.len() != rows * cols {
        return Err(format!(
            "had_block_in: 행렬 길이 {} != {rows}×{cols}",
            matrix.len()
        ));
    }
    if block == 1 {
        return Ok(());
    }
    if cols % block != 0 {
        return Err(format!(
            "had_block_in: rot_in {block}이 K {cols}를 나누지 않는다"
        ));
    }
    for r in 0..rows {
        let base = r * cols;
        for s in (0..cols).step_by(block) {
            fwht_block_in_place(&mut matrix[base + s..base + s + block])?;
        }
    }
    Ok(())
}

/// 출력측 회전의 Hadamard 부분: 각 열의 연속 `block`행 구간에 `H_block`을 적용한다(좌측 곱 `had_out · W̃`).
pub fn had_block_out(
    matrix: &mut [f32],
    rows: usize,
    cols: usize,
    block: usize,
) -> Result<(), String> {
    if block == 0 || (block & (block - 1)) != 0 {
        return Err(format!("had_block_out: block {block}은 2의 거듭제곱이어야 한다"));
    }
    if matrix.len() != rows * cols {
        return Err(format!(
            "had_block_out: 행렬 길이 {} != {rows}×{cols}",
            matrix.len()
        ));
    }
    if block == 1 {
        return Ok(());
    }
    if rows % block != 0 {
        return Err(format!(
            "had_block_out: rot_out {block}이 N {rows}를 나누지 않는다"
        ));
    }
    let mut h = 1;
    while h < block {
        let mut rb = 0;
        while rb < rows {
            for i in (0..block).step_by(2 * h) {
                for j in 0..h {
                    let r0 = rb + i + j;
                    let r1 = r0 + h;
                    for c in 0..cols {
                        let a = matrix[r0 * cols + c];
                        let b = matrix[r1 * cols + c];
                        matrix[r0 * cols + c] = a + b;
                        matrix[r1 * cols + c] = a - b;
                    }
                }
            }
            rb += block;
        }
        h *= 2;
    }
    let scale = 1.0 / (block as f32).sqrt();
    for v in matrix.iter_mut() {
        *v *= scale;
    }
    Ok(())
}

/// 부호 벡터 비트(LSB-first u32 워드): 1이면 −1.
#[inline]
fn sign_bit(words: &[u32], i: usize) -> bool {
    ((words[i >> 5] >> (i & 31)) & 1) != 0
}

fn check_sign_words(words: &[u32], len: usize, what: &str) -> Result<(), String> {
    let need = (len + 31) / 32;
    if words.len() < need {
        return Err(format!(
            "{what}: 부호 워드 {}개 < 필요한 {need}개(n={len})",
            words.len()
        ));
    }
    Ok(())
}

/// 회전 기저 행렬 `W̃`를 원본 기저 `W = diag(σ_out)·had_out·W̃·had_in·diag(σ_in)`로 복원한다(§7.2).
///
/// - `rot_in`/`rot_out`은 K/N을 나누는 2의 거듭제곱.
/// - `sign_in`은 길이 `ceil(cols/32)` u32 워드(또는 `rot_in == 1`이면 `None`), `sign_out`은 `rot_out > 1`일 때 필요.
/// - 계산 순서는 `FORMAT.md`/공식 `unrotate_weight`와 동일: had_in → sign_in → had_out → sign_out.
pub fn unrotate_matrix(
    matrix: &mut [f32],
    rows: usize,
    cols: usize,
    rot_in: usize,
    sign_in: Option<&[u32]>,
    rot_out: usize,
    sign_out: Option<&[u32]>,
) -> Result<(), String> {
    if matrix.len() != rows * cols {
        return Err(format!(
            "unrotate_matrix: 행렬 길이 {} != {rows}×{cols}",
            matrix.len()
        ));
    }
    if rot_in > 1 {
        let sw = sign_in.ok_or_else(|| "unrotate_matrix: rot_in > 1인데 sign_in이 없다".to_string())?;
        check_sign_words(sw, cols, "sign_in")?;
        had_block_in(matrix, rows, cols, rot_in)?;
        for r in 0..rows {
            let base = r * cols;
            for c in 0..cols {
                if sign_bit(sw, c) {
                    matrix[base + c] = -matrix[base + c];
                }
            }
        }
    }
    if rot_out > 1 {
        let sw = sign_out.ok_or_else(|| "unrotate_matrix: rot_out > 1인데 sign_out이 없다".to_string())?;
        check_sign_words(sw, rows, "out_signs")?;
        had_block_out(matrix, rows, cols, rot_out)?;
        for r in 0..rows {
            if sign_bit(sw, r) {
                let base = r * cols;
                for c in 0..cols {
                    matrix[base + c] = -matrix[base + c];
                }
            }
        }
    }
    Ok(())
}

/// `.fitq` 파일의 헤더를 읽어 텐서/파트를 참조하는 최소 CPU 리더.
///
/// 무결성 해시·서명 검증은 공식 Python 리더가 담당하며, 이 참조 리더는 디코드 정합 검증용으로
/// 헤더 레이아웃과 파트 바이트를 직접 읽는다.
#[derive(Debug)]
pub struct FitqFileRef {
    path: PathBuf,
    payload_base: u64,
    file_len: u64,
    header: Value,
}

/// 텐서 1개의 복원 결과.
#[derive(Debug)]
pub struct DecodedTensor {
    pub shape: Vec<usize>,
    /// `packed`/`plain8`의 회전 기저 `W̃`(정수 언팩·역양자화 결과). 테이블/`exact`는 `None`.
    pub rotated: Option<Vec<f32>>,
    /// 원본 기저 `W`(테이블은 값 자체, `packed`/`plain8`은 회전 복원 결과).
    pub weight: Vec<f32>,
}

impl FitqFileRef {
    /// `.fitq` 컨테이너를 열고 헤더 JSON을 파싱한다.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path)
            .map_err(|e| format!("{} 열기 실패: {e}", path.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("{} 메타데이터 실패: {e}", path.display()))?
            .len();
        if file_len < 16 {
            return Err("파일이 16바이트보다 짧다".to_string());
        }
        let mut pre = [0u8; 16];
        f.read_exact(&mut pre).map_err(|e| e.to_string())?;
        if &pre[..4] != b"FITQ" {
            return Err(format!("매직 {0:?} != b\"FITQ\"", &pre[..4]));
        }
        let cver = u32::from_le_bytes(pre[4..8].try_into().unwrap());
        if cver != 1 {
            return Err(format!("컨테이너 버전 {cver} != 1"));
        }
        let h = u64::from_le_bytes(pre[8..16].try_into().unwrap());
        if 16u64.checked_add(h).map_or(true, |v| v > file_len) {
            return Err(format!("헤더 길이 H={h}가 파일 크기 {file_len}를 넘는다"));
        }
        let mut buf = vec![0u8; h as usize];
        f.read_exact(&mut buf).map_err(|e| e.to_string())?;
        while buf.last() == Some(&b' ') {
            buf.pop();
        }
        let header: Value = serde_json::from_slice(&buf)
            .map_err(|e| format!("헤더 JSON 파싱 실패: {e}"))?;
        Ok(Self {
            path,
            payload_base: 16 + h,
            file_len,
            header,
        })
    }

    pub fn header(&self) -> &Value {
        &self.header
    }

    pub fn payload_base(&self) -> u64 {
        self.payload_base
    }

    pub fn tensor_names(&self) -> Vec<String> {
        self.header
            .get("tensors")
            .and_then(|v| v.as_object())
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// 텐서 레코드(헤더 엔트리)를 반환한다.
    pub fn tensor(&self, name: &str) -> Result<&Value, String> {
        self.header
            .get("tensors")
            .and_then(|v| v.get(name))
            .ok_or_else(|| format!("텐서 {name:?}가 헤더에 없다"))
    }

    /// 파트 1개의 원시 바이트를 읽는다.
    pub fn part_bytes(&self, name: &str, part: &str) -> Result<Vec<u8>, String> {
        let rec = self.tensor(name)?;
        let arr = rec
            .get("parts")
            .and_then(|v| v.get(part))
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("{name}.{part} 파트가 없다"))?;
        if arr.len() != 2 {
            return Err(format!("{name}.{part}: [offset, nbytes] 형식이 아니다"));
        }
        let off = arr[0]
            .as_u64()
            .ok_or_else(|| format!("{name}.{part}: offset이 정수가 아니다"))?;
        let len = arr[1]
            .as_u64()
            .ok_or_else(|| format!("{name}.{part}: nbytes가 정수가 아니다"))?;
        let abs = self
            .payload_base
            .checked_add(off)
            .ok_or_else(|| format!("{name}.{part}: offset 오버플로"))?;
        let end = abs
            .checked_add(len)
            .ok_or_else(|| format!("{name}.{part}: nbytes 오버플로"))?;
        if end > self.file_len {
            return Err(format!(
                "{name}.{part}: [{abs}, {end})가 파일 크기 {}를 넘는다",
                self.file_len
            ));
        }
        let mut f = File::open(&self.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(abs)).map_err(|e| e.to_string())?;
        let mut bytes = vec![0u8; len as usize];
        f.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        Ok(bytes)
    }

    /// 파트 내부 `[rel_off, rel_off+len)` 구간만 읽는다(파트 전체를 읽지 않는 시크 읽기).
    pub fn read_part_at(
        &self,
        name: &str,
        part: &str,
        rel_off: u64,
        len: usize,
    ) -> Result<Vec<u8>, String> {
        let rec = self.tensor(name)?;
        let arr = rec
            .get("parts")
            .and_then(|v| v.get(part))
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("{name}.{part} 파트가 없다"))?;
        let off = arr.first().and_then(|v| v.as_u64()).ok_or_else(|| format!("{name}.{part}: offset 오류"))?;
        let plen = arr.get(1).and_then(|v| v.as_u64()).ok_or_else(|| format!("{name}.{part}: nbytes 오류"))?;
        if rel_off.checked_add(len as u64).map_or(true, |e| e > plen) {
            return Err(format!("{name}.{part}: 구간 [{rel_off}+{len}]이 파트 길이 {plen}를 넘는다"));
        }
        let abs = self.payload_base + off + rel_off;
        let mut f = File::open(&self.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(abs)).map_err(|e| e.to_string())?;
        let mut bytes = vec![0u8; len];
        f.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        Ok(bytes)
    }

    /// `int8row` 테이블의 행들을 시크 읽기로만 복원한다(원본 기저, 수 GiB 파트 전체를 읽지 않음).
    ///
    /// 반환: `(d, rows.len() × d 값)` — 행 순서는 요청 순서.
    pub fn decode_int8row_rows_seek(
        &self,
        name: &str,
        rows: &[usize],
    ) -> Result<(usize, Vec<f32>), String> {
        let rec = self.tensor(name)?;
        let kind = rec_str(rec, "kind")?;
        if kind != "int8row" {
            return Err(format!("{name}: kind {kind:?} != \"int8row\""));
        }
        let shape = rec_shape(rec)?;
        if shape.len() != 2 {
            return Err(format!("{name}: int8row shape는 2차원이어야 한다"));
        }
        let (r, d) = (shape[0], shape[1]);
        let mut out = vec![0f32; rows.len() * d];
        for (i, &row) in rows.iter().enumerate() {
            if row >= r {
                return Err(format!("{name}: 행 인덱스 {row} >= R {r}"));
            }
            let sb = self.read_part_at(name, "scale", (row * 2) as u64, 2)?;
            let scale = crate::ops_ref::f16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
            let q = self.read_part_at(name, "u8", (row * d) as u64, d)?;
            decode_int8row_row(&q, scale, &mut out[i * d..(i + 1) * d]);
        }
        Ok((d, out))
    }

    /// `plain8` 행 구간 `[lo, hi)`를 원본 기저 fp32로 복원한다(`rot_out <= 1`인 텐서 한정, 예: `lm_head`).
    pub fn decode_plain8_rows(&self, name: &str, lo: usize, hi: usize) -> Result<Vec<f32>, String> {
        let rec = self.tensor(name)?;
        let kind = rec_str(rec, "kind")?;
        if kind != "plain8" {
            return Err(format!("{name}: kind {kind:?} != \"plain8\""));
        }
        let shape = rec_shape(rec)?;
        let (n, k) = (shape[0], shape[1]);
        if lo > hi || hi > n {
            return Err(format!("{name}: 행 구간 [{lo},{hi}) 이 N={n} 범위를 넘는다"));
        }
        let rot_in = rec_usize(rec, "rot_in")?;
        let rot_out = rec_usize(rec, "rot_out")?;
        if rot_out > 1 {
            return Err(format!("{name}: rot_out {rot_out} > 1 은 행 구간 복원을 지원하지 않는다"));
        }
        let rows = hi - lo;
        let sb = self.read_part_at(name, "s_row", (lo * 2) as u64, rows * 2)?;
        let u8b = self.read_part_at(name, "u8", (lo * k) as u64, rows * k)?;
        let mut w = vec![0f32; rows * k];
        for r in 0..rows {
            let s = crate::ops_ref::f16_to_f32(u16::from_le_bytes([sb[2 * r], sb[2 * r + 1]]));
            decode_plain8_row(&u8b[r * k..(r + 1) * k], s, &mut w[r * k..(r + 1) * k]);
        }
        let sign_in = if rot_in > 1 {
            Some(self.read_u32_part(rec_str(rec, "sign_in")?, "bits")?)
        } else {
            None
        };
        unrotate_matrix(&mut w, rows, k, rot_in, sign_in.as_deref(), 1, None)?;
        Ok(w)
    }

    /// 정수형(`I64`) `exact` 텐서를 정확한 값으로 읽는다(해시 상수용; fp32 변환 손실 없음).
    pub fn read_exact_i64(&self, name: &str) -> Result<Vec<i64>, String> {
        let rec = self.tensor(name)?;
        let dtype = rec_str(rec, "dtype")?;
        if dtype != "I64" {
            return Err(format!("{name}: dtype {dtype:?} != \"I64\""));
        }
        let data = self.part_bytes(name, "data")?;
        if data.len() % 8 != 0 {
            return Err(format!("{name}: I64 데이터 길이 {}가 8의 배수가 아니다", data.len()));
        }
        Ok(data
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    /// `int8row` 테이블에서 지정한 행들만 복원한다(원본 기저, 회전 없음).
    ///
    /// 반환: `(d, rows.len() × d 값)` — 행 순서는 요청 순서.
    pub fn decode_int8row_rows(
        &self,
        name: &str,
        rows: &[usize],
    ) -> Result<(usize, Vec<f32>), String> {
        let rec = self.tensor(name)?;
        let kind = rec_str(rec, "kind")?;
        if kind != "int8row" {
            return Err(format!("{name}: kind {kind:?} != \"int8row\""));
        }
        let shape = rec_shape(rec)?;
        if shape.len() != 2 {
            return Err(format!("{name}: int8row shape는 2차원이어야 한다"));
        }
        let (r, d) = (shape[0], shape[1]);
        let scale = self.read_fp16_f32(name, "scale")?;
        if scale.len() != r {
            return Err(format!(
                "{name}: scale {}개 != 행 수 {r}",
                scale.len()
            ));
        }
        let u8_bytes = self.part_bytes(name, "u8")?;
        if u8_bytes.len() != r * d {
            return Err(format!(
                "{name}: u8 {}바이트 != {r}×{d}",
                u8_bytes.len()
            ));
        }
        let mut out = vec![0f32; rows.len() * d];
        for (i, &row) in rows.iter().enumerate() {
            if row >= r {
                return Err(format!("{name}: 행 인덱스 {row} >= R {r}"));
            }
            let row_bytes = &u8_bytes[row * d..(row + 1) * d];
            decode_int8row_row(row_bytes, scale[row], &mut out[i * d..(i + 1) * d]);
        }
        Ok((d, out))
    }

    /// 텐서 하나를 복원한다: `packed`/`plain8`은 회전 기저와 원본 기저, 테이블/`exact`는 값.
    pub fn decode_tensor(&self, name: &str) -> Result<DecodedTensor, String> {
        let rec = self.tensor(name)?;
        let kind = rec_str(rec, "kind")?;
        match kind {
            "packed" | "plain8" => {
                let shape = rec_shape(rec)?;
                if shape.len() != 2 {
                    return Err(format!("{name}: {kind} shape는 2차원이어야 한다"));
                }
                let (n, k) = (shape[0], shape[1]);
                let rotated = self.decode_matrix_rotated(name, rec, kind, n, k)?;
                let mut weight = rotated.clone();
                let rot_in = rec_usize(rec, "rot_in")?;
                let rot_out = rec_usize(rec, "rot_out")?;
                let sign_in = if rot_in > 1 {
                    let sname = rec_str(rec, "sign_in")?;
                    Some(self.read_u32_part(sname, "bits")?)
                } else {
                    None
                };
                let sign_out = if rot_out > 1 {
                    Some(self.read_u32_part(name, "out_signs")?)
                } else {
                    None
                };
                unrotate_matrix(
                    &mut weight,
                    n,
                    k,
                    rot_in,
                    sign_in.as_deref(),
                    rot_out,
                    sign_out.as_deref(),
                )?;
                Ok(DecodedTensor {
                    shape,
                    rotated: Some(rotated),
                    weight,
                })
            }
            "packedrow" => {
                let shape = rec_shape(rec)?;
                if shape.len() != 2 {
                    return Err(format!("{name}: packedrow shape는 2차원이어야 한다"));
                }
                let (rows, d) = (shape[0], shape[1]);
                let code = rec_str(rec, "code")?;
                let tier = FitqTier::from_code(code)
                    .ok_or_else(|| format!("{name}: 알 수 없는 코덱 {code:?}"))?;
                let unit = rec_f32(rec, "unit")?;
                let scale = self.read_fp16_f32(name, "scale")?;
                if scale.len() != rows {
                    return Err(format!(
                        "{name}: scale {}개 != 행 수 {rows}",
                        scale.len()
                    ));
                }
                let streams = self.read_u32_part(name, "streams")?;
                let mut q = vec![0u8; rows * d];
                decode_packedrow_matrix_q(tier, &streams, rows, d, &mut q)?;
                let mut weight = vec![0f32; rows * d];
                for row in 0..rows {
                    dequant_packed_row(
                        &q[row * d..(row + 1) * d],
                        tier,
                        unit,
                        scale[row],
                        &mut weight[row * d..(row + 1) * d],
                    );
                }
                Ok(DecodedTensor {
                    shape,
                    rotated: None,
                    weight,
                })
            }
            "int8row" => {
                let shape = rec_shape(rec)?;
                if shape.len() != 2 {
                    return Err(format!("{name}: int8row shape는 2차원이어야 한다"));
                }
                let r = shape[0];
                let idx: Vec<usize> = (0..r).collect();
                let (d, weight) = self.decode_int8row_rows(name, &idx)?;
                let mut full_shape = shape;
                if full_shape[1] != d {
                    full_shape[1] = d;
                }
                Ok(DecodedTensor {
                    shape: full_shape,
                    rotated: None,
                    weight,
                })
            }
            "exact" => {
                let shape = rec_shape(rec)?;
                let numel: usize = shape.iter().product();
                let dtype = rec_str(rec, "dtype")?;
                let data = self.part_bytes(name, "data")?;
                let weight = decode_exact_f32(dtype, &data, numel)?;
                Ok(DecodedTensor {
                    shape,
                    rotated: None,
                    weight,
                })
            }
            "signs" => {
                let shape = rec_shape(rec)?;
                let words = self.read_u32_part(name, "bits")?;
                let n = shape
                    .first()
                    .copied()
                    .ok_or_else(|| format!("{name}: signs shape가 비었다"))?;
                let weight: Vec<f32> = (0..n)
                    .map(|i| if sign_bit(&words, i) { -1.0 } else { 1.0 })
                    .collect();
                Ok(DecodedTensor {
                    shape,
                    rotated: None,
                    weight,
                })
            }
            other => Err(format!("{name}: 지원하지 않는 kind {other:?}")),
        }
    }

    /// 텐서의 (모양, 원본 기저 fp32)를 반환하는 편의 함수.
    pub fn decode_tensor_weight(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let d = self.decode_tensor(name)?;
        Ok((d.shape, d.weight))
    }

    fn decode_matrix_rotated(
        &self,
        name: &str,
        rec: &Value,
        kind: &str,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, String> {
        let s_row = self.read_fp16_f32(name, "s_row")?;
        if s_row.len() != n {
            return Err(format!(
                "{name}: s_row {}개 != 행 수 {n}",
                s_row.len()
            ));
        }
        let mut out = vec![0f32; n * k];
        match kind {
            "packed" => {
                let code = rec_str(rec, "code")?;
                let tier = FitqTier::from_code(code)
                    .ok_or_else(|| format!("{name}: 알 수 없는 코덱 {code:?}"))?;
                let unit = rec_f32(rec, "unit")?;
                let streams = self.read_u32_part(name, "streams")?;
                let mut q = vec![0u8; n * k];
                decode_packed_matrix_q(tier, &streams, n, k, &mut q)?;
                for r in 0..n {
                    dequant_packed_row(
                        &q[r * k..(r + 1) * k],
                        tier,
                        unit,
                        s_row[r],
                        &mut out[r * k..(r + 1) * k],
                    );
                }
            }
            "plain8" => {
                let u8_bytes = self.part_bytes(name, "u8")?;
                if u8_bytes.len() != n * k {
                    return Err(format!(
                        "{name}: u8 {}바이트 != {n}×{k}",
                        u8_bytes.len()
                    ));
                }
                for r in 0..n {
                    decode_plain8_row(
                        &u8_bytes[r * k..(r + 1) * k],
                        s_row[r],
                        &mut out[r * k..(r + 1) * k],
                    );
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    }

    fn read_u32_part(&self, name: &str, part: &str) -> Result<Vec<u32>, String> {
        let bytes = self.part_bytes(name, part)?;
        bytes_to_u32_le(&bytes, &format!("{name}.{part}"))
    }

    fn read_fp16_f32(&self, name: &str, part: &str) -> Result<Vec<f32>, String> {
        let bytes = self.part_bytes(name, part)?;
        if bytes.len() % 2 != 0 {
            return Err(format!("{name}.{part}: fp16 바이트 수 홀수"));
        }
        Ok(bytes
            .chunks_exact(2)
            .map(|c| crate::ops_ref::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }
}

fn rec_str<'a>(rec: &'a Value, key: &str) -> Result<&'a str, String> {
    rec.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("레코드 키 {key:?}가 문자열이 아니다"))
}

fn rec_usize(rec: &Value, key: &str) -> Result<usize, String> {
    rec.get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| format!("레코드 키 {key:?}가 정수가 아니다"))
}

fn rec_f32(rec: &Value, key: &str) -> Result<f32, String> {
    rec.get(key)
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .ok_or_else(|| format!("레코드 키 {key:?}가 실수가 아니다"))
}

fn rec_shape(rec: &Value) -> Result<Vec<usize>, String> {
    let arr = rec
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "레코드 shape가 배열이 아니다".to_string())?;
    arr.iter()
        .map(|v| {
            v.as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| "shape 원소가 정수가 아니다".to_string())
        })
        .collect()
}

fn bytes_to_u32_le(bytes: &[u8], what: &str) -> Result<Vec<u32>, String> {
    if bytes.len() % 4 != 0 {
        return Err(format!("{what}: 바이트 수 {}가 4의 배수가 아니다", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn decode_exact_f32(dtype: &str, data: &[u8], numel: usize) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => {
            if data.len() != numel * 4 {
                return Err(format!("F32 data {}바이트 != {}", data.len(), numel * 4));
            }
            Ok(data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "BF16" => {
            if data.len() != numel * 2 {
                return Err(format!("BF16 data {}바이트 != {}", data.len(), numel * 2));
            }
            Ok(data
                .chunks_exact(2)
                .map(|c| {
                    let b = u16::from_le_bytes([c[0], c[1]]) as u32;
                    f32::from_bits(b << 16)
                })
                .collect())
        }
        "F16" => {
            if data.len() != numel * 2 {
                return Err(format!("F16 data {}바이트 != {}", data.len(), numel * 2));
            }
            Ok(data
                .chunks_exact(2)
                .map(|c| crate::ops_ref::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        other => Err(format!("지원하지 않는 exact dtype {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct VecItem {
        name: &'static str,
        code: &'static str,
        nvals: usize,
        words: &'static [u32],
        q64: &'static [u8],
        sum: u32,
        check: u32,
        unit_bits: Option<u32>,
        srow_bits: Option<u16>,
        w: &'static [u32],
    }

    // __VECTORS_BEGIN__
const VECTORS: &[VecItem] = &[
    VecItem { name: "code t2", code: "t2", nvals: 256, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69], q64: &[18,167,117,147,24,207,108,84,92,96,125,129,82,183,223,66,54,76,73,41,142,204,104,135,168,135,16,89,222,27,166,134,120,120,85,160,32,40,111,57,120,105,44,59,184,162,184,105,174,0,65,115,102,133,77,121,176,99,91,170,56,9,66,40], sum: 32953, check: 0x0043D88E, unit_bits: Some(0x3C99E99B), srow_bits: Some(0x3555), w: &[0xBF2DADD8,0x3E824B99,0xBD6FEDC0,0x3E045C8C,0xBF240FD8,0x3F014321,0xBDEB5EDD,0xBE87C7B6] },
    VecItem { name: "code t2p5", code: "t2p5", nvals: 256, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D,0xE7C283C9,0x40C4FA94], q64: &[148,86,115,106,90,81,219,165,106,71,83,228,130,106,159,126,120,112,72,65,108,16,148,83,84,174,128,106,32,195,98,79,170,143,121,73,72,104,148,220,112,229,148,222,128,116,104,124,206,62,121,104,54,80,63,122,66,0,246,183,104,105,100,44], sum: 31815, check: 0x003F11F1, unit_bits: Some(0x3CA84241), srow_bits: Some(0x3555), w: &[0x3E17B545,0xBE8D6D5D,0xBD9F2EBE,0xBE0EAC46,0xBE7ED16F,0xBE9EF32B,0x3F22568A,0x3E876E60] },
    VecItem { name: "code t2p5 ring 160", code: "t2p5", nvals: 160, words: &[0xF41BFF65,0xF514495E,0xFBC95F61,0xD487F913,0x5F1414E1,0x6C831E85,0xE5249CAC,0xA095D974,0x6CD1C189,0xC8F9B4D9,0x323F96E8,0xDCBC25B9,0x596E0000], q64: &[48,91,215,128,182,173,77,129,26,220,116,159,98,81,159,51,222,171,126,67,106,127,127,9,196,120,94,152,106,164,175,126,142,120,135,54,114,98,126,135,98,97,63,133,90,229,123,158,62,78,133,89,130,81,65,165,202,106,81,142,162,66,185,140], sum: 20388, check: 0x00199276, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t2p5 ring 32", code: "t2p5", nvals: 32, words: &[0x87985AA5,0x155B24A3,0x48200000], q64: &[148,166,115,121,90,81,155,79,106,71,83,228,130,106,159,126,120,112,72,65,108,16,148,83,84,174,128,106,32,195,98,79], sum: 3584, check: 0x0000DE96, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t3", code: "t3", nvals: 256, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D,0xE7C283C9,0x40C4FA94,0x2D54BEBF,0xEAE37C3E,0x29FB2F0C,0xCF4BA921], q64: &[246,172,230,149,124,140,148,104,18,62,26,238,182,120,57,90,204,109,185,117,72,174,144,199,214,54,122,117,184,162,184,105,162,150,128,88,112,183,35,139,206,122,24,166,84,183,206,126,72,211,110,115,58,118,135,102,148,156,155,117,90,60,165,180], sum: 33981, check: 0x0040FF36, unit_bits: Some(0x3CAB35F1), srow_bits: Some(0x3555), w: &[0x3F5553CD,0x3EA2C4EE,0x3F38CC96,0x3E21806D,0xBC8664F3,0x3DC2A06B,0x3E1A5E9F,0xBE1F70A7] },
    VecItem { name: "code t3 ring 160", code: "t3", nvals: 160, words: &[0xECDB3505,0xC501D738,0x0333B1AB,0xD5DB8E28,0x27C558C7,0x17622B89,0x10777280,0x3AC6BFF3,0x4A2D848F,0xAD3F23F1,0x6165CD71,0xC1BBA394,0x0CE65770,0x070EBAF4,0xDA5A095C], q64: &[62,137,138,56,138,92,110,153,96,71,164,148,194,205,96,97,138,122,145,156,54,18,177,221,126,189,104,203,198,156,68,183,174,154,120,161,116,99,114,50,132,107,96,72,114,36,51,71,88,126,187,141,142,144,220,159,36,191,81,41,170,93,79,43], sum: 20040, check: 0x0018BCCD, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t3 ring 32", code: "t3", nvals: 32, words: &[0x87985AA5,0x155B24A3,0x4820F4C4], q64: &[246,124,135,107,124,140,148,190,18,62,26,238,182,120,57,90,204,109,185,117,72,174,144,199,214,54,122,117,184,162,184,105], sum: 4353, check: 0x00011CC9, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t3p5", code: "t3p5", nvals: 256, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D,0xE7C283C9,0x40C4FA94,0x2D54BEBF,0xEAE37C3E,0x29FB2F0C,0xCF4BA921,0xF79556D6,0xF4B8B651,0xAC2E0A68,0xC104A7F9], q64: &[6,14,24,21,13,13,39,31,21,26,26,18,26,27,29,20,19,25,33,13,21,31,15,29,20,23,26,20,8,20,21,25,29,17,21,28,26,39,20,27,21,17,13,9,33,21,13,19,21,17,24,20,24,31,24,27,16,15,25,27,28,22,22,16], sum: 5395, check: 0x000A6906, unit_bits: Some(0x3E14F4B8), srow_bits: Some(0x3555), w: &[0xBF3A2642,0xBEADBD4F,0x3E14EB69,0x00000000,0xBEC68F36,0xBEC68F36,0x3F5F611D,0x3EF83304] },
    VecItem { name: "code t3p5 ring 160", code: "t3p5", nvals: 160, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5180000,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D], q64: &[18,27,15,23,17,9,14,2,21,26,34,17,26,27,25,20,19,29,33,17,17,31,11,33,20,15,30,20,8,12,25,25,21,13,25,32,30,39,28,23,33,29,25,17,33,9,9,15,17,17,28,20,24,23,28,35,20,15,21,15,36,14,10,8], sum: 3394, check: 0x00042672, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t3p5 ring 32", code: "t3p5", nvals: 32, words: &[0x87985AA5,0x155B0000,0x4820F4C4,0x81B3AC98], q64: &[10,14,5,20,17,14,4,33,13,30,12,10,30,35,21,12,15,17,41,13,25,35,11,25,20,23,30,8,16,16,25,33], sum: 633, check: 0x00002C29, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t4", code: "t4", nvals: 256, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D,0xE7C283C9,0x40C4FA94,0x2D54BEBF,0xEAE37C3E,0x29FB2F0C,0xCF4BA921,0xF79556D6,0xF4B8B651,0xAC2E0A68,0xC104A7F9,0xEA8E0D84,0x4CED9B7B,0x0FD213FA,0xF803D0AC], q64: &[32,31,20,36,16,31,45,43,21,28,22,14,34,26,31,39,36,29,31,33,37,17,30,40,17,39,31,23,26,39,26,25,25,39,42,34,14,12,24,22,22,26,25,23,48,36,36,47,17,25,20,27,18,30,11,20,31,52,29,33,36,39,31,13], sum: 7444, check: 0x000E8E63, unit_bits: Some(0x3DF62ACF), srow_bits: Some(0x3555), w: &[0x3E0F8FFF,0x3DCD16DA,0xBEAE536D,0x3E99D124,0xBF002E49,0x3DCD16DA,0x3F2932DA,0x3F14B092] },
    VecItem { name: "code t4 ring 160", code: "t4", nvals: 160, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D,0xE7C283C9,0x40C4FA94], q64: &[24,19,34,17,24,39,41,35,29,40,34,30,38,22,31,31,32,21,35,33,33,21,34,40,25,39,27,15,30,31,18,17,21,27,42,22,6,16,36,30,30,34,37,27,44,32,32,47,21,25,24,31,18,30,11,24,31,48,37,45,28,39,23,9], sum: 4656, check: 0x0005B47D, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t4 ring 32", code: "t4", nvals: 32, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98], q64: &[24,12,13,37,20,31,35,26,17,40,30,21,38,34,23,31,32,17,35,29,33,29,22,28,17,39,39,15,26,39,26,21], sum: 879, check: 0x000039F6, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t5", code: "t5", nvals: 256, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D,0xE7C283C9,0x40C4FA94,0x2D54BEBF,0xEAE37C3E,0x29FB2F0C,0xCF4BA921,0xF79556D6,0xF4B8B651,0xAC2E0A68,0xC104A7F9,0xEA8E0D84,0x4CED9B7B,0x0FD213FA,0xF803D0AC,0xC0D42547,0xCBE00859,0x9782E8AC,0x9876B107,0x8498B3AC,0xCF42219A,0xE555A062,0x7A60D10E], q64: &[110,134,108,163,78,108,139,131,103,133,102,98,125,116,113,143,135,89,106,149,107,68,88,140,66,131,122,109,121,159,121,101,112,122,164,88,38,97,96,72,137,146,128,95,193,161,110,175,110,96,101,122,105,137,56,115,122,181,165,139,119,129,118,78], sum: 29464, check: 0x00395CEA, unit_bits: Some(0x3D073D59), srow_bits: Some(0x3555), w: &[0xBD4ACF58,0x3E5BB5F4,0xBD92794E,0x3F089D72,0xBECDA073,0xBD92794E,0x3E8A05FF,0x3E39E8BB] },
    VecItem { name: "code t5 ring 160", code: "t5", nvals: 160, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D,0xE7C283C9,0x40C4FA94,0x2D54BEBF,0xEAE37C3E,0x29FB2F0C,0xCF4BA921,0xF79556D6], q64: &[96,95,137,59,113,157,165,143,68,147,137,130,153,116,99,115,128,96,134,128,128,96,137,161,101,124,122,95,107,138,100,94,119,122,171,123,38,83,124,114,130,146,142,88,144,119,96,147,75,103,94,150,91,123,49,122,136,209,151,132,133,143,125,85], sum: 18894, check: 0x00173B1B, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t5 ring 32", code: "t5", nvals: 32, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788], q64: &[124,76,52,148,64,150,168,79,68,140,109,91,125,123,134,108,128,117,106,100,107,68,137,154,73,145,108,67,107,131,79,73], sum: 3459, check: 0x0000DCD3, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t6", code: "t6", nvals: 256, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D,0xE7C283C9,0x40C4FA94,0x2D54BEBF,0xEAE37C3E,0x29FB2F0C,0xCF4BA921,0xF79556D6,0xF4B8B651,0xAC2E0A68,0xC104A7F9,0xEA8E0D84,0x4CED9B7B,0x0FD213FA,0xF803D0AC,0xC0D42547,0xCBE00859,0x9782E8AC,0x9876B107,0x8498B3AC,0xCF42219A,0xE555A062,0x7A60D10E,0x686504EE,0xD7ECB2D2,0x776C9329,0x4431F40D,0x2CBD43F5,0x1CB79314,0x3479EBBE,0x28CBC819], q64: &[102,110,116,167,91,120,156,160,107,121,118,98,131,118,119,150,155,77,98,121,136,92,124,154,64,154,120,60,99,169,108,64,129,150,148,127,57,81,111,78,130,140,109,90,153,133,138,182,104,113,113,135,56,94,73,86,111,187,149,177,118,138,88,72], sum: 29236, check: 0x0038D490, unit_bits: Some(0x3D16A4F8), srow_bits: Some(0x3555), w: &[0xBE03C81C,0xBCFB0341,0x3D2FB57B,0x3F2B009E,0xBE86EB59,0x3DBC4270,0x3F087CF8,0x3F1509EF] },
    VecItem { name: "code t6 ring 160", code: "t6", nvals: 160, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D,0x89CA4F1D,0xC5186E29,0xD37862A7,0x3AB14B11,0x69BF3DF8,0x4E0F25F8,0xFCBE64A0,0x3565EA15,0x8CC6CEC6,0xF6DAAD69,0xCD8C4692,0xEE9AA39D,0xE7C283C9,0x40C4FA94,0x2D54BEBF,0xEAE37C3E,0x29FB2F0C,0xCF4BA921,0xF79556D6,0xF4B8B651,0xAC2E0A68,0xC104A7F9,0xEA8E0D84,0x4CED9B7B], q64: &[120,99,133,79,109,117,149,126,92,127,133,130,149,94,92,120,128,80,134,136,130,86,121,157,67,154,123,75,75,166,90,61,102,150,154,124,60,84,132,96,115,143,130,78,162,142,135,185,74,86,116,147,83,100,52,116,147,169,146,174,139,138,103,78], sum: 18658, check: 0x0016F249, unit_bits: None, srow_bits: None, w: &[] },
    VecItem { name: "code t6 ring 32", code: "t6", nvals: 32, words: &[0x87985AA5,0x155B24A3,0x4820F4C4,0x81B3AC98,0x703A0788,0x29A8E24D], q64: &[108,60,52,172,100,153,146,84,92,148,97,87,131,118,125,132,152,89,122,100,124,68,97,133,91,130,132,87,84,166,102,58], sum: 3540, check: 0x0000E2CD, unit_bits: None, srow_bits: None, w: &[] },
];
    // __VECTORS_END__

    /// `FORMAT.md §6.8` 공식 테스트 벡터 19개(7 코덱 타일 + ring 160/32 + w[0:8]).
    #[test]
    fn official_vectors_19() {
        assert_eq!(VECTORS.len(), 19);
        for it in VECTORS {
            let mut q = vec![0u8; it.nvals];
            decode_fitq_packed_tier(it.code, it.words, &mut q)
                .unwrap_or_else(|e| panic!("{}: {e}", it.name));
            assert_eq!(
                &q[..it.q64.len()],
                it.q64,
                "{}: q 선두 불일치",
                it.name
            );
            let sum: u32 = q.iter().map(|&v| v as u32).sum();
            assert_eq!(sum, it.sum, "{}: sum 불일치", it.name);
            let check = q
                .iter()
                .enumerate()
                .fold(0u64, |acc, (p, &v)| {
                    (acc + (p as u64 + 1) * v as u64) & 0xFFFF_FFFF
                }) as u32;
            assert_eq!(check, it.check, "{}: check 불일치", it.name);

            if let (Some(unit_bits), Some(srow_bits)) = (it.unit_bits, it.srow_bits) {
                let tier = FitqTier::from_code(it.code).unwrap();
                let unit = f32::from_bits(unit_bits);
                let s_row = crate::ops_ref::f16_to_f32(srow_bits);
                let mut w = [0f32; 8];
                dequant_packed_row(&q[..8], tier, unit, s_row, &mut w);
                for (i, want) in it.w.iter().enumerate() {
                    assert_eq!(
                        w[i].to_bits(),
                        *want,
                        "{}: w[{i}] fp32 비트 불일치 (ours={:08X}, want={want:08X})",
                        it.name,
                        w[i].to_bits()
                    );
                }
            }
        }
    }

    /// 전 코덱 all-zero 스트림 불변성: 모든 q가 0이어야 한다.
    #[test]
    fn all_zero_invariant_all_tiers() {
        for tier in FitqTier::ALL {
            let words = vec![0u32; tier.words()];
            let q = decode_fitq_tile_q(tier, &words).unwrap();
            assert!(q.iter().all(|&v| v == 0), "{}: all-zero 불변 위반", tier.code());
        }
    }

    #[test]
    fn int8row_row_decode_exact() {
        let q_row = [128u8, 255, 0, 129, 127, 200, 56];
        let scale = crate::ops_ref::f16_to_f32(0x3800); // 0.5
        let mut out = [0f32; 7];
        decode_int8row_row(&q_row, scale, &mut out);
        let want = [0.0, 63.5, -64.0, 0.5, -0.5, 36.0, -36.0];
        assert_eq!(out, want);
    }

    #[test]
    fn plain8_row_decode_exact() {
        let u_row = [128u8, 129, 127, 255, 0];
        let scale = crate::ops_ref::f16_to_f32(0x3C00); // 1.0
        let mut out = [0f32; 5];
        decode_plain8_row(&u_row, scale, &mut out);
        assert_eq!(out, [0.0, 1.0, -1.0, 127.0, -128.0]);
    }

    /// FWHT는 직교(`H² = I`)이며 8192/2048/256/128/2/1 블록 모두 동작해야 한다.
    #[test]
    fn fwht_blocks_involution() {
        for &block in &[1usize, 2, 4, 128, 256, 2048, 8192] {
            let x0: Vec<f32> = (0..block)
                .map(|i| ((i as f32) * 0.03125).sin() + 0.1 * ((i * 7) as f32).cos())
                .collect();
            let mut x = x0.clone();
            fwht_block_in_place(&mut x).unwrap();
            fwht_block_in_place(&mut x).unwrap();
            let max_err = x
                .iter()
                .zip(&x0)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(max_err < 1e-4, "block {block}: H² 오차 {max_err}");
        }
    }

    /// 합성 회전 왕복: `W̃ = V W Uᵀ`를 만든 뒤 `unrotate_matrix`가 `W`를 복원해야 한다.
    #[test]
    fn unrotate_matrix_roundtrip_all_blocks() {
        // (rows, cols, rot_in, rot_out) — Qwen4 실제 조합(256/2048/8192, 128)과 소형 조합
        let cases = [
            (128usize, 256usize, 256usize, 128usize),
            (128, 2048, 2048, 128),
            (256, 8192, 8192, 128),
            (8, 8, 8, 4),
            (16, 32, 4, 1),
        ];
        for &(rows, cols, rot_in, rot_out) in &cases {
            let w0: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    let x = (i as f32) * 0.0017 + 0.3;
                    x.sin() * 0.05 + ((i * 13) as f32).cos() * 0.02
                })
                .collect();
            let sin_words: Vec<u32> = (0..(cols + 31) / 32)
                .map(|wi| {
                    (0..32)
                        .fold(0u32, |acc, b| {
                            let idx = wi * 32 + b;
                            let neg = idx < cols && ((idx * 17 + 3) % 5 < 2);
                            acc | ((neg as u32) << b)
                        })
                })
                .collect();
            let sout_words: Vec<u32> = (0..(rows + 31) / 32)
                .map(|wi| {
                    (0..32).fold(0u32, |acc, b| {
                        let idx = wi * 32 + b;
                        let neg = idx < rows && ((idx * 11 + 1) % 3 == 0);
                        acc | ((neg as u32) << b)
                    })
                })
                .collect();
            let sin_opt = if rot_in > 1 {
                Some(sin_words.as_slice())
            } else {
                None
            };
            let sout_opt = if rot_out > 1 {
                Some(sout_words.as_slice())
            } else {
                None
            };

            // W̃ = V W Uᵀ = had_out · diag(σ_out) · W · diag(σ_in) · had_in
            let mut wr = w0.clone();
            if rot_in > 1 {
                // 우측 곱 diag(σ_in) → had_in 순서 (W · diag · had: diag 먼저)
                for r in 0..rows {
                    for c in 0..cols {
                        if sign_bit(sin_opt.unwrap(), c) {
                            wr[r * cols + c] = -wr[r * cols + c];
                        }
                    }
                }
                had_block_in(&mut wr, rows, cols, rot_in).unwrap();
            }
            if rot_out > 1 {
                for r in 0..rows {
                    if sign_bit(sout_opt.unwrap(), r) {
                        for c in 0..cols {
                            wr[r * cols + c] = -wr[r * cols + c];
                        }
                    }
                }
                had_block_out(&mut wr, rows, cols, rot_out).unwrap();
            }

            let mut got = wr.clone();
            unrotate_matrix(
                &mut got, rows, cols, rot_in, sin_opt, rot_out, sout_opt,
            )
            .unwrap();
            let max_err = got
                .iter()
                .zip(&w0)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "회전 왕복 shape=({rows},{cols}) rot=({rot_in},{rot_out}) 최대오차 {max_err}"
            );
        }
    }

    /// 합성 `.fitq` 파일로 파일 참조 리더의 `int8row` 행 조회/packed 디코드 경로를 상시 검증한다.
    #[test]
    fn fitq_file_ref_synthetic() {
        let t2p5_vec = VECTORS
            .iter()
            .find(|v| v.name == "code t2p5")
            .expect("t2p5 공식 벡터");
        let tier = FitqTier::T2p5;
        let mut q_tile = vec![0u8; 256];
        decode_fitq_packed_tier("t2p5", t2p5_vec.words, &mut q_tile).unwrap();

        // 파트 배치(페이로드 상대 오프셋, 64바이트 정렬, 서로 겹치지 않음):
        // pack.packed  : streams 20 u32 @0 (80B), s_row [16] fp16 @128 (32B)
        // embed.int8row: scale [2] fp16 @512 (4B), u8 [2,4] @576 (8B)
        let mut payload = vec![0u8; 4096];
        let pack_u16 = |p: &mut [u8], off: usize, v: u16| {
            p[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };
        pack_u16(&mut payload, 512, 0x3C00); // 1.0
        pack_u16(&mut payload, 514, 0x3800); // 0.5
        let u8_rows: [u8; 8] = [128, 129, 127, 255, 128, 0, 200, 128];
        payload[576..576 + 8].copy_from_slice(&u8_rows);
        for (i, &w) in t2p5_vec.words.iter().enumerate() {
            payload[0 + 4 * i..0 + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        for r in 0..16 {
            pack_u16(&mut payload, 128 + 2 * r, 0x3C00); // s_row = 1.0
        }

        let header = serde_json::json!({
            "format": "FITQ",
            "version": 1,
            "meta": {},
            "tensors": {
                "embed": {
                    "kind": "int8row",
                    "shape": [2, 4],
                    "layer": -1,
                    "role": "embedding",
                    "parts": { "scale": [512, 4], "u8": [576, 8] }
                },
                "pack": {
                    "kind": "packed",
                    "shape": [16, 16],
                    "layer": 0,
                    "role": "mlp",
                    "code": "t2p5",
                    "effort": "1x",
                    "unit": f32::from_bits(0x3CA84241) as f64,
                    "centre": 32347.0 / 256.0,
                    "L": 32,
                    "kS": 10,
                    "V": 4,
                    "rot_in": 1,
                    "rot_out": 1,
                    "sign_in": null,
                    "parts": { "streams": [0, 80], "s_row": [128, 32] }
                }
            }
        });
        let mut hbytes = serde_json::to_vec(&header).unwrap();
        let target = (16 + hbytes.len() + 63) / 64 * 64 - 16;
        while hbytes.len() < target {
            hbytes.push(b' ');
        }
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(b"FITQ");
        file_bytes.extend_from_slice(&1u32.to_le_bytes());
        file_bytes.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hbytes);
        file_bytes.extend_from_slice(&payload);

        let path = std::env::temp_dir().join(format!(
            "qwen4_fitq_ref_synth_{}.fitq",
            std::process::id()
        ));
        std::fs::write(&path, &file_bytes).unwrap();
        let fq = FitqFileRef::open(&path).unwrap();

        let (d, vals) = fq.decode_int8row_rows("embed", &[1, 0]).unwrap();
        assert_eq!(d, 4);
        assert_eq!(
            vals,
            vec![
                0.0,
                -64.0,
                36.0,
                0.0, // row1: [128,0,200,128] 결과 * 0.5
                0.0,
                1.0,
                -1.0,
                127.0 // row0: [128,129,127,255] 결과 * 1.0
            ]
        );

        let dec = fq.decode_tensor("pack").unwrap();
        assert_eq!(dec.shape, vec![16, 16]);
        let rot = dec.rotated.as_ref().unwrap();
        let unit = f32::from_bits(0x3CA84241);
        let mut expect = vec![0f32; 256];
        dequant_packed_row(&q_tile, tier, unit, 1.0, &mut expect);
        assert_eq!(rot, &expect);
        assert_eq!(dec.weight, expect, "rot_in/out=1이면 원본=회전 기저와 동일");

        let _ = std::fs::remove_file(&path);
    }

    /// 실제 NVMe Qwen4 `model.fitq` 교차 검증(서버 전용, 기본 실행은 `#[ignore]`).
    ///
    /// 환경변수:
    /// - `QWEN4_FITQ_MODEL`: `.../model.fitq`
    /// - `QWEN4_FITQ_REF_DIR`: 공식 Python 리더 `weight()`/`rotated()` 덤프 디렉터리
    ///   (`manifest.json` + 각 항목 raw little-endian f32 파일)
    #[test]
    #[ignore = "requires QWEN4_FITQ_MODEL and QWEN4_FITQ_REF_DIR"]
    fn live_qwen4_model_cross_check() {
        let model_path = std::env::var("QWEN4_FITQ_MODEL")
            .expect("QWEN4_FITQ_MODEL 환경변수가 없다");
        let ref_dir = std::env::var("QWEN4_FITQ_REF_DIR")
            .expect("QWEN4_FITQ_REF_DIR 환경변수가 없다");
        let fq = FitqFileRef::open(&model_path).unwrap();
        let manifest_bytes =
            std::fs::read(Path::new(&ref_dir).join("manifest.json")).unwrap();
        let manifest: Value = serde_json::from_slice(&manifest_bytes).unwrap();
        let items = manifest.as_array().unwrap();
        println!(
            "\n{:<28} {:<9} {:<24} {:<8} {:<10} {:<10}",
            "tensor", "kind/code", "shape", "basis", "max_abs", "rel_l2"
        );
        for item in items {
            let name = item["name"].as_str().unwrap();
            let shape: Vec<usize> = item["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let rows: Option<Vec<usize>> = item.get("rows").and_then(|r| {
                r.as_array().map(|a| {
                    a.iter().map(|v| v.as_u64().unwrap() as usize).collect()
                })
            });
            let kind_code = item["kind_code"].as_str().unwrap_or("?");

            let read_ref = |fname: &str| -> Vec<f32> {
                let b = std::fs::read(Path::new(&ref_dir).join(fname)).unwrap();
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };

            if let Some(rows) = rows {
                let ref_w = read_ref(item["weight"].as_str().unwrap());
                let (d, ours) = fq.decode_int8row_rows(name, &rows).unwrap();
                assert_eq!(d, shape[1]);
                assert_eq!(ours.len(), ref_w.len());
                let (max_abs, rel_l2) = compare(&ours, &ref_w);
                println!(
                    "{:<28} {:<9} {:<24} {:<8} {:<10.3e} {:<10.3e}",
                    truncate(name, 28),
                    kind_code,
                    format!("{:?}x{}rows", shape, rows.len()),
                    "orig",
                    max_abs,
                    rel_l2
                );
                assert_eq!(
                    max_abs, 0.0,
                    "{name}: int8row 행 복원이 비트 단위로 일치하지 않는다"
                );
                continue;
            }

            let dec = fq.decode_tensor(name).unwrap();
            assert_eq!(dec.shape, shape);
            let ref_w = read_ref(item["weight"].as_str().unwrap());
            assert_eq!(dec.weight.len(), ref_w.len());
            let (max_abs, rel_l2) = compare(&dec.weight, &ref_w);
            println!(
                "{:<28} {:<9} {:<24} {:<8} {:<10.3e} {:<10.3e}",
                truncate(name, 28),
                kind_code,
                format!("{:?}", shape),
                "orig",
                max_abs,
                rel_l2
            );
            assert!(
                max_abs <= 1e-4,
                "{name}: 원본 기저 최대 오차 {max_abs:.6e} > 1e-4"
            );
            assert!(rel_l2 <= 1e-4, "{name}: rel_l2 {rel_l2:.3e} > 1e-4");

            if let Some(ref_fname) = item.get("rotated").and_then(|v| v.as_str()) {
                let ref_rot = read_ref(ref_fname);
                let ours_rot = dec.rotated.as_ref().expect("packed/plain8 rotated");
                assert_eq!(ours_rot.len(), ref_rot.len());
                let (rmax, rrel) = compare(ours_rot, &ref_rot);
                println!(
                    "{:<28} {:<9} {:<24} {:<8} {:<10.3e} {:<10.3e}",
                    "",
                    "",
                    "",
                    "rot",
                    rmax,
                    rrel
                );
                assert_eq!(
                    rmax, 0.0,
                    "{name}: 회전 기저(정수 언팩+역양자화)가 비트 단위로 일치하지 않는다"
                );
            }
        }
    }

    fn truncate(s: &str, n: usize) -> String {
        if s.len() <= n {
            s.to_string()
        } else {
            format!("…{}", &s[s.len() + 1 - n..])
        }
    }

    fn compare(ours: &[f32], refv: &[f32]) -> (f32, f32) {
        let mut max_abs = 0f32;
        let mut err_sq = 0f64;
        let mut ref_sq = 0f64;
        for (&a, &b) in ours.iter().zip(refv.iter()) {
            if !a.is_finite() || !b.is_finite() {
                panic!("비유한 값: ours={a}, ref={b}");
            }
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            err_sq += (d as f64) * (d as f64);
            ref_sq += (b as f64) * (b as f64);
        }
        let rel_l2 = if ref_sq > 0.0 {
            (err_sq / ref_sq).sqrt()
        } else {
            err_sq.sqrt()
        };
        (max_abs, rel_l2 as f32)
    }
}
