//! FITQ 2.0(`version = 2`) 규범 로더 · 15종 `fq` 참조 디코더 · `block-128` A8 참조 구현.
//!
//! 이 모듈은 기존 FITQ 1.0(`fitq_pack.rs`) 경로와 완전히 격리된 신규 모듈이다.
//! `fitq2_FORMAT.md`의 상수·수식·알고리즘을 1비트 오차 없이 그대로 구현하며,
//! Phase 0에서는 CPU 규범 참조 경로와 스펙 적합성 테스트만 제공한다.
//! CUDA 커널(`qwen4_fitq2_sm86.cu`)과 런타임 연동은 Phase 1/2에서 이 모듈을 계약으로 사용한다.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapOptions};
use serde_json::{Map, Value};

use crate::error::{EngineError, Result};

/// FITQ 2.0 컨테이너 버전.
pub const CONTAINER_VERSION: u32 = 2;
/// 기본 활성화 블록 크기(`meta.a8_block_size` 생략 시).
pub const DEFAULT_A8_BLOCK_SIZE: u64 = 128;
/// 허용 스냅샷 버전.
pub const SNAPSHOT_V2: &str = "2.0";
/// 개발 스냅샷 버전.
pub const SNAPSHOT_V2_DEV: &str = "2.0-dev";
/// FITQ 2.0 네이티브 기능 집합(현재 미지원 기능 없음).
pub const KNOWN_REQUIRED_FEATURES_V2: &[&str] = &[];
/// `plain8`의 비부호 코드 중심값(`u - 128`).
pub const PLAIN8_CENTRE: f32 = 128.0;

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidPack(msg.into())
}

// ---------------------------------------------------------------------------
// SHA-256 (외부 크레이트 없이 순수 Rust 구현)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
    0x5be0cd19,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = need.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().expect("64바이트 블록");
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buf_len != 56 {
            self.update(&[0x00]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex_encode(&h.finalize())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_power_of_two_u64(v: u64) -> bool {
    v != 0 && (v & (v - 1)) == 0
}

// ---------------------------------------------------------------------------
// 15종 `fq` 코드 스펙
// ---------------------------------------------------------------------------

/// FITQ 2.0 통합 15종 trellis 코드(`fq0p5`..`fq6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FqCode {
    Fq0p5,
    Fq0p75,
    Fq1,
    Fq1p25,
    Fq1p5,
    Fq1p75,
    Fq2,
    Fq2p5,
    Fq3,
    Fq3p5,
    Fq4,
    Fq4p5,
    Fq5,
    Fq5p5,
    Fq6,
}

impl FqCode {
    /// 15종 전 코드(오름차순).
    pub const ALL: [FqCode; 15] = [
        FqCode::Fq0p5,
        FqCode::Fq0p75,
        FqCode::Fq1,
        FqCode::Fq1p25,
        FqCode::Fq1p5,
        FqCode::Fq1p75,
        FqCode::Fq2,
        FqCode::Fq2p5,
        FqCode::Fq3,
        FqCode::Fq3p5,
        FqCode::Fq4,
        FqCode::Fq4p5,
        FqCode::Fq5,
        FqCode::Fq5p5,
        FqCode::Fq6,
    ];

    /// 코드 이름 → enum.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "fq0p5" => Some(Self::Fq0p5),
            "fq0p75" => Some(Self::Fq0p75),
            "fq1" => Some(Self::Fq1),
            "fq1p25" => Some(Self::Fq1p25),
            "fq1p5" => Some(Self::Fq1p5),
            "fq1p75" => Some(Self::Fq1p75),
            "fq2" => Some(Self::Fq2),
            "fq2p5" => Some(Self::Fq2p5),
            "fq3" => Some(Self::Fq3),
            "fq3p5" => Some(Self::Fq3p5),
            "fq4" => Some(Self::Fq4),
            "fq4p5" => Some(Self::Fq4p5),
            "fq5" => Some(Self::Fq5),
            "fq5p5" => Some(Self::Fq5p5),
            "fq6" => Some(Self::Fq6),
            _ => None,
        }
    }

    /// enum → 코드 이름.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fq0p5 => "fq0p5",
            Self::Fq0p75 => "fq0p75",
            Self::Fq1 => "fq1",
            Self::Fq1p25 => "fq1p25",
            Self::Fq1p5 => "fq1p5",
            Self::Fq1p75 => "fq1p75",
            Self::Fq2 => "fq2",
            Self::Fq2p5 => "fq2p5",
            Self::Fq3 => "fq3",
            Self::Fq3p5 => "fq3p5",
            Self::Fq4 => "fq4",
            Self::Fq4p5 => "fq4p5",
            Self::Fq5 => "fq5",
            Self::Fq5p5 => "fq5p5",
            Self::Fq6 => "fq6",
        }
    }

    /// 스텝당 값 수 `V`.
    pub fn v(self) -> usize {
        match self {
            Self::Fq0p5 | Self::Fq0p75 => 16,
            Self::Fq1 | Self::Fq1p25 | Self::Fq1p5 => 8,
            _ => 4,
        }
    }

    /// coarse 상태 창 길이 `L`.
    pub fn l(self) -> usize {
        match self {
            Self::Fq3p5 | Self::Fq5p5 => 24,
            _ => 32,
        }
    }

    /// coarse 스텝당 비트 수 `kS_c`.
    pub fn ks_c(self) -> usize {
        match self {
            Self::Fq0p5 | Self::Fq1 | Self::Fq2 | Self::Fq3 | Self::Fq4 | Self::Fq5
            | Self::Fq6 => 8,
            Self::Fq0p75 | Self::Fq1p5 => 12,
            Self::Fq1p25 | Self::Fq2p5 | Self::Fq4p5 => 10,
            Self::Fq1p75 => 7,
            Self::Fq3p5 | Self::Fq5p5 => 6,
        }
    }

    /// planal fine 비트 수 `f_bits`.
    pub fn f_bits(self) -> usize {
        match self {
            Self::Fq3 => 1,
            Self::Fq3p5 | Self::Fq4 | Self::Fq4p5 => 2,
            Self::Fq5 => 3,
            Self::Fq5p5 | Self::Fq6 => 4,
            _ => 0,
        }
    }

    /// 스텝당 총 비트 수 `kS = kS_c + V * f_bits`.
    pub fn ks(self) -> usize {
        self.ks_c() + self.v() * self.f_bits()
    }

    /// coarse 합산 계수 `sc`.
    pub fn sc(self) -> u32 {
        match self {
            Self::Fq5 => 4,
            Self::Fq5p5 | Self::Fq6 => 3,
            _ => 1,
        }
    }

    /// fine 합산 계수 `delta`.
    pub fn delta(self) -> u32 {
        match self {
            Self::Fq3 => 8,
            Self::Fq4 | Self::Fq4p5 | Self::Fq5p5 | Self::Fq6 => 4,
            Self::Fq5 => 7,
            _ => 0,
        }
    }

    /// 역양자화 중심값 `centre`(FP32).
    pub fn centre(self) -> f32 {
        match self {
            Self::Fq0p5 => 1.5,
            Self::Fq0p75 => 1.0,
            Self::Fq1 => 7.5,
            Self::Fq1p25 | Self::Fq1p5 | Self::Fq1p75 => 15.0,
            Self::Fq2 | Self::Fq2p5 => 22.5,
            Self::Fq3 => 19.0,
            Self::Fq3p5 => 21.0,
            Self::Fq4 | Self::Fq4p5 => 28.5,
            Self::Fq5 => 114.5,
            Self::Fq5p5 => 97.5,
            Self::Fq6 => 120.0,
        }
    }

    /// 코드가 산출하는 `q` 최댓값(`q` 최솟값은 전 코드 0).
    pub fn q_max(self) -> u8 {
        match self {
            Self::Fq0p5 => 3,
            Self::Fq0p75 => 2,
            Self::Fq1 => 15,
            Self::Fq1p25 | Self::Fq1p5 | Self::Fq1p75 => 30,
            Self::Fq2 | Self::Fq2p5 => 45,
            Self::Fq3 => 38,
            Self::Fq3p5 => 42,
            Self::Fq4 | Self::Fq4p5 => 57,
            Self::Fq5 => 229,
            Self::Fq5p5 => 195,
            Self::Fq6 => 240,
        }
    }

    /// 256값 타일 1개당 u32 단어 수 `W`.
    pub fn words_per_tile(self) -> usize {
        let n_steps = 256 / self.v();
        self.coarse_words(n_steps) + self.fine_words(n_steps)
    }

    /// coarse 서브스트림 워드 수 `W_c = ceil(n_steps * kS_c / 32)`.
    pub fn coarse_words(self, n_steps: usize) -> usize {
        (n_steps * self.ks_c() + 31) / 32
    }

    /// planar fine 서브스트림 워드 수 `W_f`.
    pub fn fine_words(self, n_steps: usize) -> usize {
        match self.f_bits() {
            0 => 0,
            1 => (n_steps + 7) / 8,
            2 => n_steps / 4,
            3 => (3 * n_steps + 7) / 8,
            4 => n_steps / 2,
            _ => unreachable!(),
        }
    }

    /// 한 링(`n_values`값, `n_steps = n_values / V`)의 전체 워드 수.
    pub fn ring_words(self, n_values: usize) -> usize {
        debug_assert_eq!(n_values % self.v(), 0);
        let n_steps = n_values / self.v();
        self.coarse_words(n_steps) + self.fine_words(n_steps)
    }

    /// `packedrow` 행 1개(`d`값)의 u32 워드 수.
    pub fn row_words(self, d: usize) -> usize {
        let nfull = d / 256;
        let r = d % 256;
        nfull * self.words_per_tile()
            + if r > 0 {
                let n_steps = r / self.v();
                self.coarse_words(n_steps) + self.fine_words(n_steps)
            } else {
                0
            }
    }

    /// 부호 있는 `i8` 오프셋(`q ^ 0x80`)이 필요한 코드인지 여부.
    pub fn needs_signed_offset(self) -> bool {
        self.q_max() > 127
    }
}

const FQ_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const FQ_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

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

/// 링 레이아웃의 패드 비트가 모두 0인지 검증한다.
fn validate_ring_pad(code: FqCode, words: &[u32], n_steps: usize) -> Result<()> {
    let w_c = code.coarse_words(n_steps);
    let coarse_bits = n_steps * code.ks_c();
    let rem = coarse_bits % 32;
    if rem != 0 {
        let pad_bits = 32 - rem;
        let mask = (1u32 << pad_bits) - 1;
        if words[w_c - 1] & mask != 0 {
            return Err(invalid(format!(
                "{}: coarse 패드 비트가 0이 아님(필드: streams)",
                code.name()
            )));
        }
    }
    let fine = &words[w_c..];
    match code.f_bits() {
        0 => {}
        1 => {
            if n_steps % 8 == 4 {
                if let Some(&last) = fine.last() {
                    if last & 0xF0F0_F0F0 != 0 {
                        return Err(invalid(format!(
                            "{}: fine half-group 패드 비트가 0이 아님(필드: streams)",
                            code.name()
                        )));
                    }
                }
            }
        }
        2 | 4 => {}
        3 => {
            if n_steps % 8 == 4 {
                let tail_start = fine.len().saturating_sub(2);
                if fine.len() < 2
                    || fine[tail_start..]
                        .iter()
                        .any(|w| w & 0xC0C0_C0C0 != 0)
                {
                    return Err(invalid(format!(
                        "{}: fine half-group 패드 비트가 0이 아님(필드: streams)",
                        code.name()
                    )));
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// planar fine 서브스트림에서 스텝 `t`의 4-레인 fine 워드를 추출한다.
fn extract_fine_word(fine_words: &[u32], t: usize, f_bits: usize) -> Result<u32> {
    match f_bits {
        1 => Ok((fine_words[t >> 3] >> (t & 7)) & 0x0101_0101),
        2 => Ok((fine_words[t >> 2] >> (2 * (t & 3))) & 0x0303_0303),
        3 => {
            let g = t >> 3;
            let s = t & 7;
            let u0 = fine_words[3 * g];
            let u1 = fine_words[3 * g + 1];
            let v = match s {
                0 => u0 & 0x0707_0707,
                1 => (u0 >> 3) & 0x0707_0707,
                2 => u1 & 0x0707_0707,
                3 => (u1 >> 3) & 0x0707_0707,
                4 => {
                    let u2 = fine_words[3 * g + 2];
                    u2 & 0x0707_0707
                }
                5 => {
                    let u2 = fine_words[3 * g + 2];
                    (u2 >> 3) & 0x0707_0707
                }
                6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                7 => {
                    let u2 = fine_words[3 * g + 2];
                    ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606)
                }
                _ => unreachable!(),
            };
            Ok(v)
        }
        4 => Ok((fine_words[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F),
        _ => Err(invalid(format!(
            "지원하지 않는 fine 비트 수: f_bits={f_bits}"
        ))),
    }
}

/// 링(`n_values`값) 하나를 `q`(u8)로 언팩한다.
///
/// 링은 `V=4/8/16`의 정수배이고 `n_steps % 4 == 0`이어야 하며,
/// 모든 coarse/fine 패드 비트가 0인지 검증한다.
pub fn decode_fq_ring(code: FqCode, words: &[u32], n_values: usize) -> Result<Vec<u8>> {
    if n_values == 0 || n_values % code.v() != 0 {
        return Err(invalid(format!(
            "{}: 링 값 개수 {n_values}가 V={}의 양의 배수가 아님",
            code.name(),
            code.v()
        )));
    }
    let n_steps = n_values / code.v();
    if n_steps % 4 != 0 {
        return Err(invalid(format!(
            "{}: 링 n_steps={n_steps}가 4의 배수가 아님",
            code.name()
        )));
    }
    let expected = code.ring_words(n_values);
    if words.len() != expected {
        return Err(invalid(format!(
            "{}: 링 워드 수 {} != 기대 {}",
            code.name(),
            words.len(),
            expected
        )));
    }
    let total_c_bits = n_steps * code.ks_c();
    if total_c_bits < code.l() {
        return Err(invalid(format!(
            "{}: 링 coarse 비트 수 {total_c_bits} < L={}",
            code.name(),
            code.l()
        )));
    }
    validate_ring_pad(code, words, n_steps)?;

    let w_c = code.coarse_words(n_steps);
    let coarse = &words[..w_c];
    let fine = &words[w_c..];
    let l = code.l();
    let mut out = vec![0u8; n_values];
    let v = code.v();

    for t in 0..n_steps {
        let end = (t + 1) * code.ks_c();
        let start = (end + total_c_bits - (l % total_c_bits)) % total_c_bits;
        let s = read_window_msb(coarse, total_c_bits, start, l);
        let ph = t & 3;
        let a = s.wrapping_mul(FQ_K0[ph]);
        let b = s.wrapping_mul(FQ_K1[ph]);

        let fine_word = if code.f_bits() > 0 {
            extract_fine_word(fine, t, code.f_bits())?
        } else {
            0
        };

        let n_quads = v / 4;
        for q in 0..n_quads {
            let cw = match code {
                FqCode::Fq0p5 => (a >> (2 * q)) & 0x0303_0303,
                FqCode::Fq0p75 => {
                    let s_tern = a.wrapping_sub((a >> 1) & 0x5555_5555);
                    (s_tern >> (2 * q)) & 0x0303_0303
                }
                FqCode::Fq1 => {
                    if q == 0 {
                        a & 0x0F0F_0F0F
                    } else {
                        (a >> 4) & 0x0F0F_0F0F
                    }
                }
                FqCode::Fq1p25
                | FqCode::Fq1p5
                | FqCode::Fq1p75
                | FqCode::Fq3
                | FqCode::Fq3p5 => {
                    let x = if q == 0 { a } else { b };
                    x.wrapping_sub(15u32.wrapping_mul((x >> 4) & 0x0F0F_0F0F))
                }
                FqCode::Fq2
                | FqCode::Fq2p5
                | FqCode::Fq4
                | FqCode::Fq4p5
                | FqCode::Fq5
                | FqCode::Fq5p5 => a
                    .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                    .wrapping_add(b & 0x0F0F_0F0F),
                FqCode::Fq6 => a
                    .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                    .wrapping_add(
                        b.wrapping_sub(15u32.wrapping_mul((b >> 4) & 0x0F0F_0F0F)),
                    ),
            };

            for e in 0..4 {
                let c = (cw >> (8 * e)) & 0xFF;
                let f = if code.f_bits() > 0 {
                    (fine_word >> (8 * e)) & 0xFF
                } else {
                    0
                };
                let q_val = code.sc().wrapping_mul(c).wrapping_add(code.delta().wrapping_mul(f));
                if q_val > 255 {
                    return Err(invalid(format!(
                        "{}: 디코드 q가 255를 초과: {q_val}",
                        code.name()
                    )));
                }
                out[t * v + 4 * q + e] = q_val as u8;
            }
        }
    }
    Ok(out)
}

/// 16×16 타일 1개(`W`워드)를 256개 `q`로 디코드한다.
pub fn decode_fq_tile(code: FqCode, words: &[u32]) -> Result<[u8; 256]> {
    if words.len() != code.words_per_tile() {
        return Err(invalid(format!(
            "{}: 타일 워드 수 {} != 기대 {}",
            code.name(),
            words.len(),
            code.words_per_tile()
        )));
    }
    let q = decode_fq_ring(code, words, 256)?;
    let mut tile = [0u8; 256];
    tile.copy_from_slice(&q);
    Ok(tile)
}

/// `input_major` `[K/16, N/16, W]` 스트림을 `[N, K]` `q` 행렬로 복원한다.
pub fn decode_fq_matrix(
    code: FqCode,
    streams: &[u32],
    n_rows: usize,
    k_cols: usize,
) -> Result<Vec<u8>> {
    if n_rows == 0 || k_cols == 0 || n_rows % 16 != 0 || k_cols % 16 != 0 {
        return Err(invalid(format!(
            "{}: packed shape [{n_rows}, {k_cols}]는 16의 양의 배수여야 함",
            code.name()
        )));
    }
    let tile_rows = n_rows / 16;
    let tile_cols = k_cols / 16;
    let w = code.words_per_tile();
    let expected = tile_rows
        .checked_mul(tile_cols)
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| invalid("packed 스트림 크기 오버플로"))?;
    if streams.len() != expected {
        return Err(invalid(format!(
            "{}: streams 워드 수 {} != 기대 {}",
            code.name(),
            streams.len(),
            expected
        )));
    }
    let total = n_rows
        .checked_mul(k_cols)
        .ok_or_else(|| invalid("packed 행렬 크기 오버플로"))?;
    let mut out = vec![0u8; total];
    for ki in 0..tile_cols {
        for ni in 0..tile_rows {
            let tile_idx = ki * tile_rows + ni;
            let tw = &streams[tile_idx * w..(tile_idx + 1) * w];
            let tile = decode_fq_tile(code, tw)?;
            for p in 0..256 {
                let r = ni * 16 + p / 16;
                let c = ki * 16 + p % 16;
                out[r * k_cols + c] = tile[p];
            }
        }
    }
    Ok(out)
}

/// `packedrow`의 각 행을 링 단위로 디코드해 `[R, d]` `q` 행렬로 복원한다.
pub fn decode_fq_packedrow_matrix(
    code: FqCode,
    streams: &[u32],
    rows: usize,
    d: usize,
) -> Result<Vec<u8>> {
    if rows == 0 || d == 0 || d % 32 != 0 {
        return Err(invalid(format!(
            "{}: packedrow shape [{rows}, {d}]는 rows>0, d가 32의 배수여야 함",
            code.name()
        )));
    }
    if code.v() == 16 && d % 64 != 0 {
        return Err(invalid(format!(
            "{}: V=16 packedrow는 d가 64의 배수여야 함(받음 {d})",
            code.name()
        )));
    }
    let stride = code.row_words(d);
    let expected = rows
        .checked_mul(stride)
        .ok_or_else(|| invalid("packedrow 스트림 크기 오버플로"))?;
    if streams.len() != expected {
        return Err(invalid(format!(
            "{}: packedrow streams 워드 수 {} != 기대 {}",
            code.name(),
            streams.len(),
            expected
        )));
    }
    let total = rows
        .checked_mul(d)
        .ok_or_else(|| invalid("packedrow 행렬 크기 오버플로"))?;
    let mut out = vec![0u8; total];
    let nfull = d / 256;
    let r = d % 256;
    let w = code.words_per_tile();
    for row in 0..rows {
        let base = row * stride;
        let out_base = row * d;
        for piece in 0..nfull {
            let off = base + piece * w;
            let q = decode_fq_ring(code, &streams[off..off + w], 256)?;
            out[out_base + piece * 256..out_base + (piece + 1) * 256].copy_from_slice(&q);
        }
        if r > 0 {
            let off = base + nfull * w;
            let tw = code.ring_words(r);
            let q = decode_fq_ring(code, &streams[off..off + tw], r)?;
            out[out_base + nfull * 256..out_base + nfull * 256 + r].copy_from_slice(&q);
        }
    }
    Ok(out)
}

/// `q` 하나를 규범 FP32 순서로 역양자화한다: `((q - centre) * unit) * s_row`.
pub fn dequant_fq_value(code: FqCode, q: u8, unit: f32, s_row: f32) -> f32 {
    (((q as f32) - code.centre()) * unit) * s_row
}

/// `[N, K]` `q` 행렬을 `[N, K]` `w_tilde` FP32 행렬로 역양자화한다(행별 FP32 `s_row`).
pub fn dequant_fq_matrix(
    code: FqCode,
    q: &[u8],
    n_rows: usize,
    k_cols: usize,
    unit: f32,
    s_row: &[f32],
) -> Result<Vec<f32>> {
    let total = n_rows
        .checked_mul(k_cols)
        .ok_or_else(|| invalid("packed 행렬 크기 오버플로"))?;
    if q.len() != total {
        return Err(invalid(format!(
            "{}: q 길이 {} != N*K {}",
            code.name(),
            q.len(),
            total
        )));
    }
    if s_row.len() != n_rows {
        return Err(invalid(format!(
            "{}: s_row 길이 {} != N {}",
            code.name(),
            s_row.len(),
            n_rows
        )));
    }
    let mut out = vec![0.0f32; total];
    for r in 0..n_rows {
        let sr = s_row[r];
        for k in 0..k_cols {
            let idx = r * k_cols + k;
            out[idx] = dequant_fq_value(code, q[idx], unit, sr);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Signed-i8 lowering & factored-centre epilogue
// ---------------------------------------------------------------------------

/// `q`를 signed `i8` 표현으로 변환한다(`fq0p5..fq4p5`는 무변환, `fq5..fq6`은 `q ^ 0x80`).
pub fn signed_i8_q(code: FqCode, q: u8) -> i8 {
    if code.needs_signed_offset() {
        (q ^ 0x80) as i8
    } else {
        q as i8
    }
}

/// `factored-centre` epilogue에 사용하는 보정 중심값(`centre` 또는 `centre - 128.0`).
pub fn factored_centre(code: FqCode) -> f32 {
    if code.needs_signed_offset() {
        code.centre() - 128.0
    } else {
        code.centre()
    }
}

/// `plain8` 저장 바이트 `u`를 signed `i8` 값으로 변환한다(`u ^ 0x80`, 즉 `u - 128`).
pub fn signed_i8_plain8(u: u8) -> i8 {
    (u ^ 0x80) as i8
}

/// `plain8`의 factored-centre 보정 중심값(`128.0 - 128.0 = 0.0`).
pub fn factored_centre_plain8() -> f32 {
    PLAIN8_CENTRE - 128.0
}

/// `factored-centre` epilogue:
/// `y = s_row * unit * (sum_b scale[b]*acc[b] - centre*(sum_b scale[b]*sum_a[b]))`.
pub fn factored_epilogue(
    s_row: f32,
    unit: f32,
    scale: &[f32],
    acc: &[i64],
    sum_a: &[i32],
    centre: f32,
) -> Result<f32> {
    if scale.len() != acc.len() || scale.len() != sum_a.len() {
        return Err(invalid("factored_epilogue 블록 배열 길이 불일치"));
    }
    let mut dot = 0.0f32;
    let mut scaled_sum_a = 0.0f32;
    for b in 0..scale.len() {
        let sc = scale[b];
        dot += sc * (acc[b] as f32);
        scaled_sum_a += sc * (sum_a[b] as f32);
    }
    let inner = dot - centre * scaled_sum_a;
    Ok((s_row * unit) * inner)
}

// ---------------------------------------------------------------------------
// Block-128 dynamic A8 참조 양자화
// ---------------------------------------------------------------------------

/// 블록별 동적 `A8` 양자화 결과.
#[derive(Debug, Clone, PartialEq)]
pub struct A8Blocks {
    /// 블록 폭(`b_a8`).
    pub block_size: usize,
    /// 블록별 `amax`(최소 `1e-8` FP32).
    pub amax: Vec<f32>,
    /// 블록별 `scale = amax / 127.0`(FP32).
    pub scale: Vec<f32>,
    /// 양자화된 `int8` 활성(`[-127, 127]`), 입력 순서 유지.
    pub a: Vec<i8>,
    /// 블록별 양자화 활성 합 `sum_a[b] = sum_i a[i]`.
    pub sum_a: Vec<i32>,
}

/// `FORMAT.md §4` 규범 FP32 순서로 블록 동적 `A8` 양자화를 수행한다.
///
/// 각 블록에서 `amax = max(max_i |x|, 1e-8)`, `s_inv = 127.0 / amax`,
/// `a = clamp(round_ties_even(x * s_inv), -127, 127)`, `scale = amax / 127.0`.
pub fn quantize_a8_blocks(x: &[f32], block_size: usize) -> Result<A8Blocks> {
    if block_size == 0 {
        return Err(invalid("A8 block_size는 0일 수 없음"));
    }
    if x.is_empty() || x.len() % block_size != 0 {
        return Err(invalid(format!(
            "A8 입력 길이 {}가 block_size {}의 양의 배수가 아님",
            x.len(),
            block_size
        )));
    }
    let n_blocks = x.len() / block_size;
    let mut amax_vec = Vec::with_capacity(n_blocks);
    let mut scale_vec = Vec::with_capacity(n_blocks);
    let mut a_out = Vec::with_capacity(x.len());
    let mut sum_a = Vec::with_capacity(n_blocks);

    for blk in x.chunks_exact(block_size) {
        let mut max_abs = 0.0f32;
        for &v in blk {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let amax = max_abs.max(1e-8f32);
        let s_inv = 127.0f32 / amax;
        let mut sum = 0i32;
        for &v in blk {
            let rounded = (v * s_inv).round_ties_even();
            let clamped = rounded.clamp(-127.0f32, 127.0f32);
            let qi = clamped as i8;
            a_out.push(qi);
            sum += qi as i32;
        }
        amax_vec.push(amax);
        scale_vec.push(amax / 127.0f32);
        sum_a.push(sum);
    }
    Ok(A8Blocks {
        block_size,
        amax: amax_vec,
        scale: scale_vec,
        a: a_out,
        sum_a,
    })
}

// ---------------------------------------------------------------------------
// FITQ 2.0 manifest & sharded safetensors 로더
// ---------------------------------------------------------------------------

const LEGACY_CODES: &[&str] = &["t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"];
const RETIRED_KINDS: &[&str] = &["plain6", "int6row", "packed4row", "nvfp4", "mxfp8"];
const FORBIDDEN_COMPACT_KEYS: &[&str] = &["L", "kS", "V", "centre", "s_row_dtype"];
const ALLOWED_EXACT_DTYPES: &[&str] = &[
    "BOOL", "U8", "I8", "U16", "I16", "U32", "I32", "U64", "I64", "F16", "BF16",
    "F32", "F64", "F8_E4M3", "F8_E5M2",
];

/// `meta.names`(명시적 모델 이름 키).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2Names {
    pub embedding: String,
    pub experts: String,
    pub head: String,
    pub layers: String,
}

/// `meta.shards[i]` 샤드 기술자.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2ShardMeta {
    pub file: String,
    pub bytes: u64,
    pub data_offset: u64,
    pub sha256: String,
    pub group: Option<String>,
}

/// 6종 스토리지 종류별 파싱 결과.
#[derive(Debug, Clone, PartialEq)]
pub enum Fitq2Storage {
    Packed {
        code: FqCode,
        effort: String,
        rot_in: u64,
        rot_out: u64,
        sign_in: Option<String>,
        tile_order: String,
        unit: f32,
    },
    Plain8 {
        rot_in: u64,
        rot_out: u64,
        sign_in: Option<String>,
    },
    Int8Row,
    PackedRow {
        code: FqCode,
        effort: String,
        unit: f32,
    },
    Exact {
        dtype: String,
    },
    Signs {
        block: u64,
        n: u64,
    },
}

/// 텐서 레코드 1개(`tensors[name]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Fitq2TensorRecord {
    pub kind: String,
    pub layer: i64,
    pub role: String,
    pub shape: Vec<u64>,
    pub shard: usize,
    pub parts: BTreeMap<String, String>,
    pub storage: Fitq2Storage,
}

/// `fitq_manifest.json` 파싱 결과.
#[derive(Debug, Clone)]
pub struct Fitq2Manifest {
    pub snapshot: String,
    pub names: Fitq2Names,
    /// `None`은 `null`(전체 토큰 `A8`), `Some(128)`은 생략 시 기본값.
    pub a8_block_size: Option<u64>,
    pub required_features: Vec<String>,
    pub optional_extensions: Option<Value>,
    pub shards: Vec<Fitq2ShardMeta>,
    pub tensors: BTreeMap<String, Fitq2TensorRecord>,
    pub tensor_sha256: BTreeMap<String, String>,
    pub weights_sha256: String,
    pub signature: String,
    raw_tensors: Map<String, Value>,
}

fn req_object<'a>(obj: &'a Map<String, Value>, key: &str, field: &str) -> Result<&'a Map<String, Value>> {
    obj.get(key)
        .and_then(Value::as_object)
        .ok_or_else(|| invalid(format!("FITQ2 필수 오브젝트 누락/타입 오류(필드: {field})")))
}

fn req_str<'a>(obj: &'a Map<String, Value>, key: &str, field: &str) -> Result<&'a str> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| invalid(format!("FITQ2 필수 문자열 누락/타입 오류(필드: {field})")))
}

fn req_u64(obj: &Map<String, Value>, key: &str, field: &str) -> Result<u64> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid(format!("FITQ2 필수 정수 누락/타입 오류(필드: {field})")))
}

fn parse_fq_code(name: &str, field: &str) -> Result<FqCode> {
    if LEGACY_CODES.contains(&name) {
        return Err(invalid(format!(
            "FITQ 1.0 레거시 trellis 코드는 컨테이너 v2에서 불허(필드: {field}): {name}"
        )));
    }
    FqCode::from_name(name).ok_or_else(|| {
        invalid(format!(
            "알 수 없는 FITQ 2.0 코드(필드: {field}): {name}"
        ))
    })
}

fn parse_shape(v: &Value, field: &str) -> Result<Vec<u64>> {
    let arr = v
        .as_array()
        .ok_or_else(|| invalid(format!("shape 배열 누락/타입 오류(필드: {field})")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let d = item.as_u64().ok_or_else(|| {
            invalid(format!("shape[{i}] 정수 오류(필드: {field})"))
        })?;
        if d == 0 {
            return Err(invalid(format!("shape[{i}]가 0(필드: {field})")));
        }
        out.push(d);
    }
    Ok(out)
}

fn parse_parts(v: &Value, field: &str) -> Result<BTreeMap<String, String>> {
    let obj = v
        .as_object()
        .ok_or_else(|| invalid(format!("parts 오브젝트 누락/타입 오류(필드: {field})")))?;
    let mut out = BTreeMap::new();
    for (part, name) in obj {
        if part.is_empty() {
            return Err(invalid(format!("parts 키가 비어 있음(필드: {field})")));
        }
        let st_name = name.as_str().ok_or_else(|| {
            invalid(format!("parts.{part} 문자열 오류(필드: {field})"))
        })?;
        if st_name.is_empty() {
            return Err(invalid(format!("parts.{part} 이름이 비어 있음(필드: {field})")));
        }
        out.insert(part.clone(), st_name.to_string());
    }
    if out.is_empty() {
        return Err(invalid(format!("parts가 비어 있음(필드: {field})")));
    }
    Ok(out)
}

fn expect_part_keys(parts: &BTreeMap<String, String>, expected: &[&str], field: &str) -> Result<()> {
    if parts.len() != expected.len() {
        return Err(invalid(format!(
            "parts 키 집합 불일치(필드: {field}): 기대 {expected:?}, 실제 {:?}",
            parts.keys().collect::<Vec<_>>()
        )));
    }
    for k in expected {
        if !parts.contains_key(*k) {
            return Err(invalid(format!(
                "parts 필수 키 누락(필드: {field}): {k}"
            )));
        }
    }
    Ok(())
}

fn parse_unit(obj: &Map<String, Value>, field: &str) -> Result<f32> {
    let v = obj
        .get("unit")
        .ok_or_else(|| invalid(format!("필수 unit 누락(필드: {field})")))?;
    let f = v
        .as_f64()
        .ok_or_else(|| invalid(format!("unit 숫자 오류(필드: {field})")))?;
    if !f.is_finite() {
        return Err(invalid(format!("unit 비유한 값(필드: {field})")));
    }
    let u = f as f32;
    if !u.is_finite() || u <= 0.0 {
        return Err(invalid(format!("unit이 유한 양수 f32가 아님(필드: {field})")));
    }
    Ok(u)
}

fn parse_sign_in(
    obj: &Map<String, Value>,
    rot_in: u64,
    field: &str,
) -> Result<Option<String>> {
    let v = obj
        .get("sign_in")
        .ok_or_else(|| invalid(format!("필수 sign_in 키 누락(필드: {field})")))?;
    let parsed = match v {
        Value::Null => None,
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::String(_) => {
            return Err(invalid(format!("sign_in 문자열이 비어 있음(필드: {field})")))
        }
        _ => return Err(invalid(format!("sign_in 타입 오류(필드: {field})"))),
    };
    if rot_in > 1 && parsed.is_none() {
        return Err(invalid(format!(
            "rot_in>1인데 sign_in이 null(필드: {field})"
        )));
    }
    if rot_in == 1 && parsed.is_some() {
        return Err(invalid(format!(
            "rot_in=1인데 sign_in이 non-null(필드: {field})"
        )));
    }
    Ok(parsed)
}

fn parse_rotation2(
    obj: &Map<String, Value>,
    shape: &[u64],
    field: &str,
) -> Result<(u64, u64, Option<String>)> {
    let rot_in = req_u64(obj, "rot_in", &format!("{field}.rot_in"))?;
    let rot_out = req_u64(obj, "rot_out", &format!("{field}.rot_out"))?;
    if !is_power_of_two_u64(rot_in) || !is_power_of_two_u64(rot_out) {
        return Err(invalid(format!(
            "rot_in/rot_out이 2의 거듭제곱이 아님(필드: {field})"
        )));
    }
    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        return Err(invalid(format!("shape는 [N,K] 양수 2차원(필드: {field})")));
    }
    let n = shape[0];
    let k = shape[1];
    if n % 16 != 0 || k % 16 != 0 {
        return Err(invalid(format!(
            "shape [N,K]가 16의 배수가 아님(필드: {field}): [{n},{k}]"
        )));
    }
    if k % rot_in != 0 {
        return Err(invalid(format!(
            "rot_in={rot_in}이 K={k}를 나누지 않음(필드: {field})"
        )));
    }
    if n % rot_out != 0 {
        return Err(invalid(format!(
            "rot_out={rot_out}이 N={n}을 나누지 않음(필드: {field})"
        )));
    }
    let sign_in = parse_sign_in(obj, rot_in, field)?;
    Ok((rot_in, rot_out, sign_in))
}

fn numel_u64(shape: &[u64], field: &str) -> Result<u64> {
    let mut prod = 1u64;
    for &d in shape {
        prod = prod
            .checked_mul(d)
            .ok_or_else(|| invalid(format!("shape numel 오버플로(필드: {field})")))?;
    }
    if prod == 0 {
        return Err(invalid(format!("shape numel이 0(필드: {field})")));
    }
    Ok(prod)
}

fn parse_tensor_record(
    name: &str,
    rec_value: &Value,
    n_shards: usize,
) -> Result<Fitq2TensorRecord> {
    let field = format!("tensors.{name}");
    let obj = rec_value
        .as_object()
        .ok_or_else(|| invalid(format!("텐서 레코드 오브젝트 오류(필드: {field})")))?;
    let kind = req_str(obj, "kind", &format!("{field}.kind"))?.to_string();
    if RETIRED_KINDS.contains(&kind.as_str()) {
        return Err(invalid(format!(
            "폐기된 스토리지 kind 거부(필드: {field}.kind): {kind}"
        )));
    }
    for k in FORBIDDEN_COMPACT_KEYS {
        if obj.contains_key(*k) {
            return Err(invalid(format!(
                "컨테이너 v2 금지 키 포함(필드: {field}.{k})"
            )));
        }
    }
    let layer = obj
        .get("layer")
        .and_then(Value::as_i64)
        .ok_or_else(|| invalid(format!("layer 정수 오류(필드: {field}.layer)")))?;
    let role = req_str(obj, "role", &format!("{field}.role"))?.to_string();
    if role.is_empty() {
        return Err(invalid(format!("role이 비어 있음(필드: {field}.role)")));
    }
    let shape_val = obj
        .get("shape")
        .ok_or_else(|| invalid(format!("필수 shape 누락(필드: {field}.shape)")))?;
    let shape = parse_shape(shape_val, &format!("{field}.shape"))?;
    let shard_u64 = req_u64(obj, "shard", &format!("{field}.shard"))?;
    let shard = usize::try_from(shard_u64)
        .map_err(|_| invalid(format!("shard 인덱스 범위 오류(필드: {field}.shard)")))?;
    if shard >= n_shards {
        return Err(invalid(format!(
            "shard 인덱스 {shard} >= shards 수 {n_shards}(필드: {field}.shard)"
        )));
    }
    let parts_val = obj
        .get("parts")
        .ok_or_else(|| invalid(format!("필수 parts 누락(필드: {field}.parts)")))?;
    let parts = parse_parts(parts_val, &format!("{field}.parts"))?;

    let storage = match kind.as_str() {
        "packed" => {
            let code_name = req_str(obj, "code", &format!("{field}.code"))?;
            let code = parse_fq_code(code_name, &format!("{field}.code"))?;
            let effort = req_str(obj, "effort", &format!("{field}.effort"))?.to_string();
            if effort.is_empty() {
                return Err(invalid(format!("effort가 비어 있음(필드: {field}.effort)")));
            }
            let (rot_in, rot_out, sign_in) = parse_rotation2(obj, &shape, &field)?;
            let tile_order = req_str(obj, "tile_order", &format!("{field}.tile_order"))?;
            if tile_order != "input_major" {
                return Err(invalid(format!(
                    "packed tile_order가 input_major가 아님(필드: {field}.tile_order): {tile_order}"
                )));
            }
            let unit = parse_unit(obj, &format!("{field}.unit"))?;
            let mut expected = vec!["streams", "s_row"];
            if rot_out > 1 {
                expected.push("out_signs");
            }
            expect_part_keys(&parts, &expected, &format!("{field}.parts"))?;
            Fitq2Storage::Packed {
                code,
                effort,
                rot_in,
                rot_out,
                sign_in,
                tile_order: tile_order.to_string(),
                unit,
            }
        }
        "plain8" => {
            let (rot_in, rot_out, sign_in) = parse_rotation2(obj, &shape, &field)?;
            let mut expected = vec!["u8", "s_row"];
            if rot_out > 1 {
                expected.push("out_signs");
            }
            expect_part_keys(&parts, &expected, &format!("{field}.parts"))?;
            Fitq2Storage::Plain8 {
                rot_in,
                rot_out,
                sign_in,
            }
        }
        "int8row" => {
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                return Err(invalid(format!(
                    "int8row shape는 [R,d] 양수 2차원(필드: {field}.shape)"
                )));
            }
            expect_part_keys(&parts, &["scale", "u8"], &format!("{field}.parts"))?;
            Fitq2Storage::Int8Row
        }
        "packedrow" => {
            let code_name = req_str(obj, "code", &format!("{field}.code"))?;
            let code = parse_fq_code(code_name, &format!("{field}.code"))?;
            let effort = req_str(obj, "effort", &format!("{field}.effort"))?.to_string();
            if effort.is_empty() {
                return Err(invalid(format!("effort가 비어 있음(필드: {field}.effort)")));
            }
            let unit = parse_unit(obj, &format!("{field}.unit"))?;
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                return Err(invalid(format!(
                    "packedrow shape는 [R,d] 양수 2차원(필드: {field}.shape)"
                )));
            }
            let d = shape[1];
            if d % 32 != 0 {
                return Err(invalid(format!(
                    "packedrow d={d}가 32의 배수가 아님(필드: {field}.shape)"
                )));
            }
            if code.v() == 16 && d % 64 != 0 {
                return Err(invalid(format!(
                    "V=16 packedrow d={d}가 64의 배수가 아님(필드: {field}.shape)"
                )));
            }
            let tail = (d % 256) as usize;
            if tail > 0 {
                let n_steps = tail / code.v();
                if n_steps % 4 != 0 || n_steps * code.ks_c() < code.l() {
                    return Err(invalid(format!(
                        "packedrow tail ring 제약 위반(필드: {field}.shape): tail={tail}, n_steps={n_steps}"
                    )));
                }
            }
            expect_part_keys(&parts, &["scale", "streams"], &format!("{field}.parts"))?;
            Fitq2Storage::PackedRow {
                code,
                effort,
                unit,
            }
        }
        "exact" => {
            let dtype = req_str(obj, "dtype", &format!("{field}.dtype"))?.to_string();
            if !ALLOWED_EXACT_DTYPES.contains(&dtype.as_str()) {
                return Err(invalid(format!(
                    "지원하지 않는 exact dtype(필드: {field}.dtype): {dtype}"
                )));
            }
            let _ = numel_u64(&shape, &format!("{field}.shape"))?;
            expect_part_keys(&parts, &["data"], &format!("{field}.parts"))?;
            Fitq2Storage::Exact { dtype }
        }
        "signs" => {
            let block = req_u64(obj, "block", &format!("{field}.block"))?;
            let n = req_u64(obj, "n", &format!("{field}.n"))?;
            if n == 0 || shape.len() != 1 || shape[0] != n {
                return Err(invalid(format!(
                    "signs shape/n 오류(필드: {field})"
                )));
            }
            if !is_power_of_two_u64(block) || n % block != 0 {
                return Err(invalid(format!(
                    "signs block은 n을 나누는 2의 거듭제곱(필드: {field}.block)"
                )));
            }
            expect_part_keys(&parts, &["bits"], &format!("{field}.parts"))?;
            Fitq2Storage::Signs { block, n }
        }
        other => {
            return Err(invalid(format!(
                "지원하지 않는 FITQ 2.0 스토리지 kind(필드: {field}.kind): {other}"
            )));
        }
    };

    Ok(Fitq2TensorRecord {
        kind,
        layer,
        role,
        shape,
        shard,
        parts,
        storage,
    })
}

fn parse_names(meta: &Map<String, Value>) -> Result<Fitq2Names> {
    let names = req_object(meta, "names", "meta.names")?;
    const KEYS: [&str; 4] = ["embedding", "experts", "head", "layers"];
    if names.len() != KEYS.len() {
        return Err(invalid(format!(
            "meta.names 키 집합 오류: 기대 {KEYS:?}, 실제 {:?}",
            names.keys().collect::<Vec<_>>()
        )));
    }
    let get_nonempty = |k: &str| -> Result<String> {
        let s = names
            .get(k)
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("meta.names.{k} 문자열 누락/타입 오류")))?;
        if s.is_empty() {
            return Err(invalid(format!("meta.names.{k}가 비어 있음")));
        }
        Ok(s.to_string())
    };
    Ok(Fitq2Names {
        embedding: get_nonempty("embedding")?,
        experts: get_nonempty("experts")?,
        head: get_nonempty("head")?,
        layers: get_nonempty("layers")?,
    })
}

fn parse_required_features(meta: &Map<String, Value>) -> Result<Vec<String>> {
    let Some(v) = meta.get("required_features") else {
        return Ok(Vec::new());
    };
    let arr = v
        .as_array()
        .ok_or_else(|| invalid("meta.required_features는 문자열 배열이어야 함"))?;
    let mut out: Vec<String> = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let s = item.as_str().ok_or_else(|| {
            invalid(format!("meta.required_features[{i}] 문자열 타입 오류"))
        })?;
        if s.is_empty() {
            return Err(invalid(format!("meta.required_features[{i}]가 비어 있음")));
        }
        if let Some(prev) = out.last() {
            if prev.as_str() >= s {
                return Err(invalid(
                    "meta.required_features는 정렬된 중복 없는 문자열 목록이어야 함",
                ));
            }
        }
        if !KNOWN_REQUIRED_FEATURES_V2.contains(&s) {
            return Err(invalid(format!(
                "미지원 required_features 거부: {s}"
            )));
        }
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_shard_file_plain(file: &str) -> Result<()> {
    if file.is_empty()
        || file == "."
        || file == ".."
        || file.contains('/')
        || file.contains('\\')
        || file.contains(':')
    {
        return Err(invalid(format!(
            "샤드 파일명이 안전한 단일 파일명이 아님: {file:?}"
        )));
    }
    Ok(())
}

impl Fitq2Manifest {
    /// manifest JSON 값을 검증·파싱한다.
    pub fn parse(raw: &Value) -> Result<Self> {
        let top = raw
            .as_object()
            .ok_or_else(|| invalid("fitq_manifest.json 최상위가 오브젝트가 아님"))?;
        const TOP_KEYS: [&str; 5] = ["format", "meta", "tensors", "tile_order", "version"];
        if top.len() != TOP_KEYS.len() {
            return Err(invalid(format!(
                "fitq_manifest.json 최상위 키 집합 오류: 실제 {:?}",
                top.keys().collect::<Vec<_>>()
            )));
        }
        for k in top.keys() {
            if !TOP_KEYS.contains(&k.as_str()) {
                return Err(invalid(format!("fitq_manifest.json 알 수 없는 최상위 키: {k}")));
            }
        }
        for k in TOP_KEYS {
            if !top.contains_key(k) {
                return Err(invalid(format!("fitq_manifest.json 필수 최상위 키 누락: {k}")));
            }
        }
        let format = req_str(top, "format", "format")?;
        if format != "FITQ" {
            return Err(invalid(format!("format 불일치: {format}")));
        }
        let version = top
            .get("version")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("version 정수 누락/타입 오류"))?;
        if version != CONTAINER_VERSION as u64 {
            return Err(invalid(format!(
                "컨테이너 버전 불일치(기대 2, 실제 {version})"
            )));
        }
        let tile_order = req_str(top, "tile_order", "tile_order")?;
        if tile_order != "input_major" {
            return Err(invalid(format!(
                "tile_order가 input_major가 아님: {tile_order}"
            )));
        }
        let meta = req_object(top, "meta", "meta")?;
        if meta.contains_key("sizes") || meta.contains_key("stats") {
            return Err(invalid("fitq_manifest.json 금지 meta 키(sizes/stats) 포함"));
        }
        let snapshot = req_str(meta, "snapshot", "meta.snapshot")?.to_string();
        if snapshot != SNAPSHOT_V2 && snapshot != SNAPSHOT_V2_DEV {
            return Err(invalid(format!("지원하지 않는 meta.snapshot: {snapshot}")));
        }
        let names = parse_names(meta)?;

        if !meta.contains_key("partial") {
            return Err(invalid("meta.partial 필수 키 누락"));
        }
        let partial = meta.get("partial").unwrap();
        if !partial.is_null() {
            return Err(invalid(
                "meta.partial이 non-null인 부분 체크포인트 거부(기본 동작)",
            ));
        }
        if let Some(trim) = meta.get("trim") {
            if !trim.is_null() {
                return Err(invalid(
                    "meta.trim이 non-null인 트림 체크포인트 거부(기본 동작)",
                ));
            }
        }
        let optional_extensions = match meta.get("optional_extensions") {
            None | Some(Value::Null) => None,
            Some(Value::Object(m)) => Some(Value::Object(m.clone())),
            Some(_) => return Err(invalid("meta.optional_extensions는 오브젝트여야 함")),
        };
        let required_features = parse_required_features(meta)?;
        let a8_block_size = match meta.get("a8_block_size") {
            None => Some(DEFAULT_A8_BLOCK_SIZE),
            Some(Value::Null) => None,
            Some(v) => {
                let b = v.as_u64().ok_or_else(|| {
                    invalid("meta.a8_block_size는 null 또는 >=16 2의 거듭제곱 정수")
                })?;
                if b < 16 || !is_power_of_two_u64(b) {
                    return Err(invalid(format!(
                        "meta.a8_block_size 유효하지 않음: {b}"
                    )));
                }
                Some(b)
            }
        };

        let shards_arr = meta
            .get("shards")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("meta.shards 배열 누락/타입 오류"))?;
        if shards_arr.is_empty() {
            return Err(invalid("meta.shards가 비어 있음"));
        }
        let mut shards = Vec::with_capacity(shards_arr.len());
        let mut seen_files = std::collections::BTreeSet::new();
        for (i, sv) in shards_arr.iter().enumerate() {
            let sf = format!("meta.shards[{i}]");
            let so = sv
                .as_object()
                .ok_or_else(|| invalid(format!("{sf} 오브젝트 오류")))?;
            let file = req_str(so, "file", &format!("{sf}.file"))?.to_string();
            parse_shard_file_plain(&file)?;
            if !seen_files.insert(file.clone()) {
                return Err(invalid(format!("meta.shards 파일명 중복: {file}")));
            }
            let bytes = req_u64(so, "bytes", &format!("{sf}.bytes"))?;
            let data_offset = req_u64(so, "data_offset", &format!("{sf}.data_offset"))?;
            if data_offset % 256 != 0 {
                return Err(invalid(format!(
                    "{sf}.data_offset={data_offset}가 256의 배수가 아님"
                )));
            }
            let sha256 = req_str(so, "sha256", &format!("{sf}.sha256"))?.to_string();
            if !is_lower_hex_64(&sha256) {
                return Err(invalid(format!("{sf}.sha256 형식 오류")));
            }
            let group = match so.get("group") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => return Err(invalid(format!("{sf}.group 타입 오류"))),
            };
            shards.push(Fitq2ShardMeta {
                file,
                bytes,
                data_offset,
                sha256,
                group,
            });
        }

        let tensors_val = top
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("tensors 오브젝트 누락/타입 오류"))?;
        if tensors_val.is_empty() {
            return Err(invalid("tensors가 비어 있음"));
        }
        let mut tensors = BTreeMap::new();
        for (name, rec_val) in tensors_val {
            if name.is_empty() {
                return Err(invalid("tensors 키가 비어 있음"));
            }
            let rec = parse_tensor_record(name, rec_val, shards.len())?;
            tensors.insert(name.clone(), rec);
        }

        let tensor_sha_obj = meta
            .get("tensor_sha256")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("meta.tensor_sha256 오브젝트 누락/타입 오류"))?;
        let mut tensor_sha256 = BTreeMap::new();
        for (name, val) in tensor_sha_obj {
            let hex = val.as_str().ok_or_else(|| {
                invalid(format!("meta.tensor_sha256.{name} 문자열 타입 오류"))
            })?;
            if !is_lower_hex_64(hex) {
                return Err(invalid(format!("meta.tensor_sha256.{name} hex64 오류")));
            }
            tensor_sha256.insert(name.clone(), hex.to_string());
        }
        if tensor_sha256.len() != tensors.len() {
            return Err(invalid(
                "meta.tensor_sha256 키 집합이 tensors와 불일치",
            ));
        }
        for name in tensors.keys() {
            if !tensor_sha256.contains_key(name) {
                return Err(invalid(format!(
                    "meta.tensor_sha256 키 누락: {name}"
                )));
            }
        }

        let weights_sha256 = req_str(meta, "weights_sha256", "meta.weights_sha256")?.to_string();
        if !is_lower_hex_64(&weights_sha256) {
            return Err(invalid("meta.weights_sha256 hex64 형식 오류"));
        }
        let signature = req_str(meta, "signature", "meta.signature")?.to_string();
        if !is_lower_hex_64(&signature) {
            return Err(invalid("meta.signature hex64 형식 오류"));
        }

        Ok(Self {
            snapshot,
            names,
            a8_block_size,
            required_features,
            optional_extensions,
            shards,
            tensors,
            tensor_sha256,
            weights_sha256,
            signature,
            raw_tensors: tensors_val.clone(),
        })
    }

    /// 규범 float-free 알고리즘으로 `meta.weights_sha256`을 다시 계산한다.
    pub fn compute_weights_sha256(&self) -> Result<String> {
        compute_weights_sha256(&self.raw_tensors, &self.tensor_sha256)
    }
}

// ---------------------------------------------------------------------------
// Normative float-free `weights_sha256`
// ---------------------------------------------------------------------------

fn write_ascii_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (' '..='~').contains(&c) => out.push(c),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => {
                let cp = c as u32;
                if cp <= 0xFFFF {
                    out.push_str(&format!("\\u{:04x}", cp));
                } else {
                    let v = cp - 0x10000;
                    let hi = 0xD800 + (v >> 10);
                    let lo = 0xDC00 + (v & 0x3FF);
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", hi, lo));
                }
            }
        }
    }
    out.push('"');
}

/// FITQ 2.0 canonical ASCII JSON 직렬화(정렬 키, 무공백, ASCII 이스케이프, 부동소수 금지).
fn write_canonical_json(v: &Value, out: &mut String) -> Result<()> {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                return Err(invalid(
                    "canonical JSON에 float 리터럴이 잔존함(규범 v2 records 위반)",
                ));
            }
        }
        Value::String(s) => write_ascii_json_string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out)?;
            }
            out.push(']');
        }
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_ascii_json_string(k, out);
                out.push(':');
                write_canonical_json(&m[k], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn logical_tensor_record(rec: &Value) -> Result<Value> {
    let obj = rec
        .as_object()
        .ok_or_else(|| invalid("tensors 레코드가 오브젝트가 아님"))?;
    let mut out = Map::new();
    for (k, v) in obj {
        if k == "parts" || k == "shard" {
            continue;
        }
        if k == "unit" && v.is_number() {
            let f = v
                .as_f64()
                .ok_or_else(|| invalid("unit 숫자 변환 실패"))?;
            let u = f as f32;
            if !u.is_finite() {
                return Err(invalid("unit f32 변환 비유한 값"));
            }
            out.insert(k.clone(), Value::String(format!("{:08x}", u.to_bits())));
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    Ok(Value::Object(out))
}

/// 규범 `v2 weights_sha256` 계산.
///
/// 1. 각 텐서 레코드에서 `parts`/`shard`를 제거한 `logical_tensors` 생성
/// 2. 숫자 `unit`을 8자리 대문자 없는 big-endian IEEE-754 binary32 hex 문자열로 치환
/// 3. `{"tensor_sha256": ..., "tensors": ...}`를 canonical ASCII JSON으로 직렬화
/// 4. SHA-256 소문자 hex64 반환
pub fn compute_weights_sha256(
    tensors: &Map<String, Value>,
    tensor_sha256: &BTreeMap<String, String>,
) -> Result<String> {
    let mut logical = Map::new();
    for (name, rec) in tensors {
        logical.insert(name.clone(), logical_tensor_record(rec)?);
    }
    let mut sha_obj = Map::new();
    for (name, hex) in tensor_sha256 {
        sha_obj.insert(name.clone(), Value::String(hex.clone()));
    }
    let mut root = Map::new();
    root.insert("tensor_sha256".to_string(), Value::Object(sha_obj));
    root.insert("tensors".to_string(), Value::Object(logical));
    let mut canonical = String::new();
    write_canonical_json(&Value::Object(root), &mut canonical)?;
    Ok(sha256_hex(canonical.as_bytes()))
}

// ---------------------------------------------------------------------------
// Standard sharded safetensors 샤드 mmap & zero-copy part 슬라이스
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SafetensorEntry {
    dtype: String,
    shape: Vec<u64>,
    start: u64,
    end: u64,
}

struct Fitq2Shard {
    meta: Fitq2ShardMeta,
    mmap: Mmap,
    header: BTreeMap<String, SafetensorEntry>,
}

fn safetensor_dtype_itemsize(dtype: &str) -> Result<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Ok(1),
        "U16" | "I16" | "F16" | "BF16" => Ok(2),
        "U32" | "I32" | "F32" => Ok(4),
        "U64" | "I64" | "F64" => Ok(8),
        _ => Err(invalid(format!(
            "safetensors 헤더의 미지원 dtype: {dtype}"
        ))),
    }
}

impl Fitq2Shard {
    fn open(dir: &Path, meta: &Fitq2ShardMeta) -> Result<Self> {
        let path = dir.join(&meta.file);
        let file = File::open(&path)
            .map_err(|e| invalid(format!("샤드 열기 실패({}): {e}", path.display())))?;
        let file_len = file
            .metadata()
            .map_err(|e| invalid(format!("샤드 메타 조회 실패({}): {e}", path.display())))?
            .len();
        if file_len != meta.bytes {
            return Err(invalid(format!(
                "샤드 크기 불일치({}): manifest {} B != 실제 {} B",
                path.display(),
                meta.bytes,
                file_len
            )));
        }
        if file_len < 8 {
            return Err(invalid(format!(
                "샤드 파일이 8바이트 프리픽스보다 짧음({}): {file_len} B",
                path.display()
            )));
        }
        // SAFETY: 읽기 전용 매핑이며 수명은 Mmap 객체가 소유한다.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| invalid(format!("샤드 mmap 실패({}): {e}", path.display())))?;
        let header_len = u64::from_le_bytes([
            mmap[0], mmap[1], mmap[2], mmap[3], mmap[4], mmap[5], mmap[6], mmap[7],
        ]);
        if header_len == 0 || header_len > file_len - 8 {
            return Err(invalid(format!(
                "safetensors 헤더 길이 오류({}): H={header_len}",
                path.display()
            )));
        }
        let data_start = 8u64
            .checked_add(header_len)
            .ok_or_else(|| invalid("safetensors data_start 오버플로"))?;
        if data_start % 256 != 0 {
            return Err(invalid(format!(
                "샤드 데이터 시작 256바이트 정렬 위반({}): data_start={data_start}",
                path.display()
            )));
        }
        if data_start != meta.data_offset {
            return Err(invalid(format!(
                "샤드 data_offset 불일치({}): manifest {} != 실제 {}",
                path.display(),
                meta.data_offset,
                data_start
            )));
        }
        let header_bytes = &mmap[8..data_start as usize];
        let header_val: Value = serde_json::from_slice(header_bytes).map_err(|e| {
            invalid(format!(
                "safetensors 헤더 JSON 파싱 실패({}): {e}",
                path.display()
            ))
        })?;
        let header_obj = header_val.as_object().ok_or_else(|| {
            invalid(format!(
                "safetensors 헤더가 오브젝트가 아님({})",
                path.display()
            ))
        })?;
        let data_len = file_len - data_start;
        let mut header = BTreeMap::new();
        for (name, entry_val) in header_obj {
            if name == "__metadata__" {
                continue;
            }
            let eo = entry_val.as_object().ok_or_else(|| {
                invalid(format!("safetensors 텐서 엔트리 오류: {name}"))
            })?;
            let dtype = req_str(eo, "dtype", &format!("safetensors.{name}.dtype"))?.to_string();
            let shape_arr = eo
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| invalid(format!("safetensors.{name}.shape 오류")))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for item in shape_arr {
                shape.push(
                    item.as_u64()
                        .ok_or_else(|| invalid(format!("safetensors.{name}.shape 원소 오류")))?,
                );
            }
            let offsets_arr = eo
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| invalid(format!("safetensors.{name}.data_offsets 오류")))?;
            if offsets_arr.len() != 2 {
                return Err(invalid(format!(
                    "safetensors.{name}.data_offsets 길이 오류"
                )));
            }
            let start = offsets_arr[0]
                .as_u64()
                .ok_or_else(|| invalid(format!("safetensors.{name}.data_offsets[0] 오류")))?;
            let end = offsets_arr[1]
                .as_u64()
                .ok_or_else(|| invalid(format!("safetensors.{name}.data_offsets[1] 오류")))?;
            if start > end || end > data_len {
                return Err(invalid(format!(
                    "safetensors.{name}.data_offsets 범위 오류: [{start},{end}] / data_len={data_len}"
                )));
            }
            let itemsize = safetensor_dtype_itemsize(&dtype)?;
            let mut numel = 1u64;
            for &d in &shape {
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| invalid(format!("safetensors.{name}.shape 오버플로")))?;
            }
            let expect_bytes = numel
                .checked_mul(itemsize)
                .ok_or_else(|| invalid(format!("safetensors.{name} 바이트 오버플로")))?;
            if end - start != expect_bytes {
                return Err(invalid(format!(
                    "safetensors.{name} 바이트 수 불일치: offsets {} B != dtype/shape {} B",
                    end - start,
                    expect_bytes
                )));
            }
            header.insert(
                name.clone(),
                SafetensorEntry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            meta: meta.clone(),
            mmap,
            header,
        })
    }
}

// ---------------------------------------------------------------------------
// Fitq2Pack
// ---------------------------------------------------------------------------

/// FITQ 2.0 sharded safetensors 체크포인트 읽기 전용 로더.
pub struct Fitq2Pack {
    dir: PathBuf,
    manifest: Fitq2Manifest,
    shards: Vec<Fitq2Shard>,
}

fn expected_part_spec(rec: &Fitq2TensorRecord, part: &str) -> Result<(String, Vec<u64>)> {
    match &rec.storage {
        Fitq2Storage::Packed { code, rot_in: _, rot_out, .. } => {
            let n = rec.shape[0];
            let k = rec.shape[1];
            match part {
                "streams" => Ok((
                    "U32".to_string(),
                    vec![k / 16, n / 16, code.words_per_tile() as u64],
                )),
                "s_row" => Ok(("F32".to_string(), vec![n])),
                "out_signs" if *rot_out > 1 => Ok(("U32".to_string(), vec![(n + 31) / 32])),
                _ => Err(invalid(format!(
                    "packed 파트 이름 오류: {part}"
                ))),
            }
        }
        Fitq2Storage::Plain8 { rot_out, .. } => {
            let n = rec.shape[0];
            let k = rec.shape[1];
            match part {
                "u8" => Ok(("U8".to_string(), vec![n, k])),
                "s_row" => Ok(("F32".to_string(), vec![n])),
                "out_signs" if *rot_out > 1 => Ok(("U32".to_string(), vec![(n + 31) / 32])),
                _ => Err(invalid(format!(
                    "plain8 파트 이름 오류: {part}"
                ))),
            }
        }
        Fitq2Storage::Int8Row => {
            let r = rec.shape[0];
            let d = rec.shape[1];
            match part {
                "scale" => Ok(("F16".to_string(), vec![r])),
                "u8" => Ok(("U8".to_string(), vec![r, d])),
                _ => Err(invalid(format!("int8row 파트 이름 오류: {part}"))),
            }
        }
        Fitq2Storage::PackedRow { code, .. } => {
            let r = rec.shape[0];
            let d = rec.shape[1] as usize;
            match part {
                "scale" => Ok(("F16".to_string(), vec![r])),
                "streams" => Ok((
                    "U32".to_string(),
                    vec![r, code.row_words(d) as u64],
                )),
                _ => Err(invalid(format!("packedrow 파트 이름 오류: {part}"))),
            }
        }
        Fitq2Storage::Exact { dtype } => match part {
            "data" => Ok((dtype.clone(), rec.shape.clone())),
            _ => Err(invalid(format!("exact 파트 이름 오류: {part}"))),
        },
        Fitq2Storage::Signs { n, .. } => match part {
            "bits" => Ok(("U32".to_string(), vec![(*n + 31) / 32])),
            _ => Err(invalid(format!("signs 파트 이름 오류: {part}"))),
        },
    }
}

impl Fitq2Pack {
    /// 디렉토리의 `fitq_manifest.json`과 모든 샤드를 열고 레이아웃을 검증한다.
    pub fn open(dir: &Path) -> Result<Self> {
        let manifest_path = dir.join("fitq_manifest.json");
        let raw_bytes = std::fs::read(&manifest_path).map_err(|e| {
            invalid(format!(
                "fitq_manifest.json 읽기 실패({}): {e}",
                manifest_path.display()
            ))
        })?;
        let raw_val: Value = serde_json::from_slice(&raw_bytes).map_err(|e| {
            invalid(format!(
                "fitq_manifest.json JSON 파싱 실패({}): {e}",
                manifest_path.display()
            ))
        })?;
        let manifest = Fitq2Manifest::parse(&raw_val)?;
        let mut shards = Vec::with_capacity(manifest.shards.len());
        for sm in &manifest.shards {
            shards.push(Fitq2Shard::open(dir, sm)?);
        }
        let pack = Self {
            dir: dir.to_path_buf(),
            manifest,
            shards,
        };
        pack.validate_layout()?;
        Ok(pack)
    }

    fn validate_layout(&self) -> Result<()> {
        for (name, rec) in &self.manifest.tensors {
            let shard = self.shards.get(rec.shard).ok_or_else(|| {
                invalid(format!("텐서 {name}의 shard 인덱스 범위 오류"))
            })?;
            for (part, st_name) in &rec.parts {
                let (exp_dtype, exp_shape) = expected_part_spec(rec, part).map_err(|e| {
                    invalid(format!("텐서 {name} 파트 {part}: {e}"))
                })?;
                let entry = shard.header.get(st_name).ok_or_else(|| {
                    invalid(format!(
                        "샤드 {}에 텐서 {name}.{part}의 safetensors 키 {st_name} 누락",
                        shard.meta.file
                    ))
                })?;
                if entry.dtype != exp_dtype || entry.shape != exp_shape {
                    return Err(invalid(format!(
                        "텐서 {name}.{part}({st_name}) dtype/shape 불일치: 실제 {} {:?}, 기대 {} {:?}",
                        entry.dtype, entry.shape, exp_dtype, exp_shape
                    )));
                }
            }
        }
        Ok(())
    }

    /// 체크포인트 디렉토리 경로.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// 파싱된 manifest.
    pub fn manifest(&self) -> &Fitq2Manifest {
        &self.manifest
    }

    /// 텐서 파트 바이트를 mmap에서 복사 없이 슬라이스로 반환한다.
    pub fn part_bytes(&self, tensor: &str, part: &str) -> Result<&[u8]> {
        let rec = self
            .manifest
            .tensors
            .get(tensor)
            .ok_or_else(|| invalid(format!("등록되지 않은 텐서: {tensor}")))?;
        let st_name = rec
            .parts
            .get(part)
            .ok_or_else(|| invalid(format!("텐서 {tensor}에 파트 {part} 누락")))?;
        let shard = self
            .shards
            .get(rec.shard)
            .ok_or_else(|| invalid(format!("텐서 {tensor}의 샤드 인덱스 범위 오류")))?;
        let entry = shard.header.get(st_name).ok_or_else(|| {
            invalid(format!(
                "샤드 {}에 safetensors 키 {st_name} 누락",
                shard.meta.file
            ))
        })?;
        let start = shard
            .meta
            .data_offset
            .checked_add(entry.start)
            .ok_or_else(|| invalid("파트 시작 오프셋 오버플로"))?;
        let end = shard
            .meta
            .data_offset
            .checked_add(entry.end)
            .ok_or_else(|| invalid("파트 종료 오프셋 오버플로"))?;
        let s = usize::try_from(start).map_err(|_| invalid("파트 오프셋 usize 변환 실패"))?;
        let e = usize::try_from(end).map_err(|_| invalid("파트 오프셋 usize 변환 실패"))?;
        shard
            .mmap
            .get(s..e)
            .ok_or_else(|| invalid("파트 바이트 범위가 mmap 범위를 벗어남"))
    }
}

// ---------------------------------------------------------------------------
// 포맷 자동 판별
// ---------------------------------------------------------------------------

/// 디렉토리의 FITQ 컨테이너 포맷 버전.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitqFormatVersion {
    V1,
    V2,
    Unknown,
}

/// 디렉토리의 FITQ 1.0/2.0 포맷을 판별한다.
///
/// `fitq_manifest.json` 존재 시 `V2`, `model.fitq` 또는 `*.fitq` 파일 존재 시 `V1`.
pub fn detect_fitq_format(path: &Path) -> FitqFormatVersion {
    if path.join("fitq_manifest.json").is_file() {
        return FitqFormatVersion::V2;
    }
    if path.join("model.fitq").is_file() {
        return FitqFormatVersion::V1;
    }
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("fitq"))
                    .unwrap_or(false)
            {
                return FitqFormatVersion::V1;
            }
        }
    }
    FitqFormatVersion::Unknown
}

// ---------------------------------------------------------------------------
// 스펙 적합성 단위 테스트
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ds86_fitq2_test_{}_{}_{tag}",
            std::process::id(),
            ns
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn sample_packed_words() -> Vec<u32> {
        vec![0x1234_5678, 0x9abc_def0, 0x0fed_cba9, 0x1357_9bdf]
    }

    fn sample_s_row() -> Vec<f32> {
        (0..16).map(|i| 0.5f32 - 0.03 * i as f32).collect()
    }

    fn sample_exact_bytes() -> Vec<u8> {
        vec![0x00, 0x3f, 0x00, 0x40, 0x00, 0x3f, 0x00, 0x3c]
    }

    fn build_safetensors(
        tensors: &[(&str, &str, Vec<u64>, Vec<u8>)],
        snapshot: &str,
    ) -> (Vec<u8>, u64) {
        let mut header = Map::new();
        header.insert(
            "__metadata__".to_string(),
            json!({
                "format": "fitq",
                "version": snapshot,
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }),
        );
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len() as u64;
            data.extend_from_slice(bytes);
            let end = data.len() as u64;
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let base = serde_json::to_vec(&Value::Object(header)).unwrap();
        let pad = (256 - ((8 + base.len()) % 256)) % 256;
        let mut header_bytes = base;
        header_bytes.extend(std::iter::repeat(b' ').take(pad));
        let header_len = header_bytes.len() as u64;
        let data_offset = 8 + header_len;
        assert_eq!(data_offset % 256, 0);
        let mut file = Vec::new();
        file.extend_from_slice(&header_len.to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&data);
        (file, data_offset)
    }

    fn build_checkpoint(
        dir: &Path,
        snapshot: &str,
        mutate: impl FnOnce(&mut Value),
    ) -> std::result::Result<(), String> {
        let words = sample_packed_words();
        let s_row = sample_s_row();
        let exact_bytes = sample_exact_bytes();

        let shard0_tensors = vec![
            (
                "t.q.streams",
                "U32",
                vec![1, 1, 4],
                u32s_to_bytes(&words),
            ),
            (
                "t.q.s_row",
                "F32",
                vec![16],
                f32s_to_bytes(&s_row),
            ),
            (
                "L0.in.q.signs",
                "U32",
                vec![1],
                u32s_to_bytes(&[0xA5A5_5A5A]),
            ),
        ];
        let (shard0, off0) = build_safetensors(&shard0_tensors, snapshot);

        let shard1_tensors = vec![
            (
                "model.embed_tokens.weight",
                "BF16",
                vec![2, 2],
                exact_bytes.clone(),
            ),
            (
                "t.table.scales",
                "F16",
                vec![2],
                vec![0x00, 0x3c, 0x00, 0x40],
            ),
            (
                "t.table.q",
                "U8",
                vec![2, 3],
                vec![128, 129, 127, 255, 0, 100],
            ),
        ];
        let (shard1, off1) = build_safetensors(&shard1_tensors, snapshot);

        let file0 = "model-00001-of-00002.safetensors";
        let file1 = "model-00002-of-00002.safetensors";
        std::fs::write(dir.join(file0), &shard0).map_err(|e| e.to_string())?;
        std::fs::write(dir.join(file1), &shard1).map_err(|e| e.to_string())?;

        let mut tensors = Map::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            json!({
                "kind": "packed",
                "layer": 0,
                "parts": {"streams": "t.q.streams", "s_row": "t.q.s_row"},
                "role": "attn",
                "shape": [16, 16],
                "shard": 0,
                "code": "fq0p5",
                "effort": "1x",
                "rot_in": 1,
                "rot_out": 1,
                "sign_in": null,
                "tile_order": "input_major",
                "unit": 0.7529288530349731f64
            }),
        );
        tensors.insert(
            "L0.in.q".to_string(),
            json!({
                "kind": "signs",
                "layer": 0,
                "parts": {"bits": "L0.in.q.signs"},
                "role": "signs",
                "shape": [16],
                "shard": 0,
                "block": 16,
                "n": 16
            }),
        );
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            json!({
                "kind": "exact",
                "layer": -1,
                "parts": {"data": "model.embed_tokens.weight"},
                "role": "embedding",
                "shape": [2, 2],
                "shard": 1,
                "dtype": "BF16"
            }),
        );
        tensors.insert(
            "t.table".to_string(),
            json!({
                "kind": "int8row",
                "layer": -1,
                "parts": {"scale": "t.table.scales", "u8": "t.table.q"},
                "role": "table",
                "shape": [2, 3],
                "shard": 1
            }),
        );

        let mut tensor_sha = BTreeMap::new();
        for name in tensors.keys() {
            tensor_sha.insert(name.clone(), "0".repeat(64));
        }
        let weights_sha = compute_weights_sha256(&tensors, &tensor_sha).map_err(|e| e.to_string())?;

        let shard_sha0 = sha256_hex(&shard0);
        let shard_sha1 = sha256_hex(&shard1);
        let manifest = json!({
            "format": "FITQ",
            "meta": {
                "snapshot": snapshot,
                "names": {
                    "embedding": "model.embed_tokens",
                    "experts": "model.layers",
                    "head": "lm_head",
                    "layers": "model.layers"
                },
                "partial": null,
                "trim": null,
                "a8_block_size": 128,
                "required_features": [],
                "shards": [
                    {
                        "file": file0,
                        "bytes": shard0.len() as u64,
                        "data_offset": off0,
                        "sha256": shard_sha0
                    },
                    {
                        "file": file1,
                        "bytes": shard1.len() as u64,
                        "data_offset": off1,
                        "sha256": shard_sha1
                    }
                ],
                "tensor_sha256": Value::Object(
                    tensor_sha.into_iter().map(|(k,v)| (k, Value::String(v))).collect()
                ),
                "weights_sha256": weights_sha,
                "signature": "0".repeat(64)
            },
            "tensors": Value::Object(tensors),
            "tile_order": "input_major",
            "version": 2
        });
        let mut manifest = manifest;
        mutate(&mut manifest);
        let text = serde_json::to_string(&manifest).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("fitq_manifest.json"), text).map_err(|e| e.to_string())?;
        Ok(())
    }

    #[test]
    fn normative_weights_sha256_vector() {
        let unit = 0.7529288530349731f64 as f32;
        assert_eq!(unit.to_bits(), 0x3f40_bff2);
        let tensors = json!({
            "L0.in.q": {
                "kind": "signs",
                "layer": 0,
                "role": "signs",
                "shape": [16],
                "n": 16,
                "block": 16
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "kind": "packed",
                "layer": 0,
                "role": "attn",
                "shape": [16, 16],
                "code": "fq0p5",
                "effort": "1x",
                "rot_in": 16,
                "rot_out": 1,
                "sign_in": "L0.in.q",
                "tile_order": "input_major",
                "unit": 0.7529288530349731
            }
        });
        let tensors_obj = tensors.as_object().unwrap();
        let mut tensor_sha = BTreeMap::new();
        tensor_sha.insert("L0.in.q".to_string(), "11".repeat(32));
        tensor_sha.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            "22".repeat(32),
        );
        let got = compute_weights_sha256(tensors_obj, &tensor_sha).unwrap();
        assert_eq!(
            got,
            "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
        );
    }

    #[test]
    fn all_15_codes_ranges_words_and_signed_dot_equivalence() {
        let expected_words = [4usize, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48];
        for (idx, &code) in FqCode::ALL.iter().enumerate() {
            assert_eq!(FqCode::from_name(code.name()), Some(code));
            assert_eq!(code.words_per_tile(), expected_words[idx], "{}", code.name());
            assert_eq!(code.ring_words(256), expected_words[idx], "{}", code.name());

            let w = code.words_per_tile();
            let mut words = Vec::with_capacity(w);
            for i in 0..w {
                let seed = 0x9E37_79B9u32
                    .wrapping_mul((i as u32 + 1).wrapping_add(17 * idx as u32))
                    ^ 0xA5A5_5A5A;
                words.push(seed);
            }
            let q = decode_fq_tile(code, &words).unwrap();
            let q_min = *q.iter().min().unwrap();
            let q_max = *q.iter().max().unwrap();
            assert!(q_min <= q_max);
            assert!(
                q_max <= code.q_max(),
                "{}: q_max {q_max} > 스펙 {}",
                code.name(),
                code.q_max()
            );

            let zero_words = vec![0u32; w];
            let q_zero = decode_fq_tile(code, &zero_words).unwrap();
            assert!(
                q_zero.iter().all(|&v| v == 0),
                "{}: zero 스트림은 q=0이어야 함",
                code.name()
            );

            // 결정적 활성 벡터 -> block-128 A8 양자화.
            let mut x = vec![0.0f32; 256];
            let mut st = 0x1234_5678u32 ^ (idx as u32).wrapping_mul(0x0101_0101);
            for v in &mut x {
                st ^= st << 13;
                st ^= st >> 17;
                st ^= st << 5;
                let signed = (st as i32 as f32) / (i32::MAX as f32);
                *v = signed * 0.75;
            }
            let a8 = quantize_a8_blocks(&x, 128).unwrap();
            assert_eq!(a8.scale.len(), 2);
            assert_eq!(a8.sum_a.len(), 2);

            let s_row = 0.0005f32;
            let unit = 0.137f32;
            let mut acc_orig = [0i64; 2];
            let mut acc_signed = [0i64; 2];
            for i in 0..256 {
                let b = i / 128;
                let ai = a8.a[i] as i64;
                acc_orig[b] += q[i] as i64 * ai;
                acc_signed[b] += signed_i8_q(code, q[i]) as i64 * ai;
            }
            let y_orig = factored_epilogue(
                s_row,
                unit,
                &a8.scale,
                &acc_orig,
                &a8.sum_a,
                code.centre(),
            )
            .unwrap();
            let y_signed = factored_epilogue(
                s_row,
                unit,
                &a8.scale,
                &acc_signed,
                &a8.sum_a,
                factored_centre(code),
            )
            .unwrap();
            assert!(
                (y_orig - y_signed).abs() < 1e-5,
                "{}: factored-centre signed-i8 등가 오차 {}",
                code.name(),
                (y_orig - y_signed).abs()
            );

            // 직접 FP32 w_tilde · (a * scale) 내적과도 비교.
            let mut y_direct = 0.0f32;
            for i in 0..256 {
                let b = i / 128;
                let w_tilde = dequant_fq_value(code, q[i], unit, s_row);
                let a_val = a8.a[i] as f32 * a8.scale[b];
                y_direct += w_tilde * a_val;
            }
            assert!(
                (y_direct - y_signed).abs() < 1e-5,
                "{}: 직접 FP32 내적 등가 오차 {}",
                code.name(),
                (y_direct - y_signed).abs()
            );
        }
    }

    #[test]
    fn plain8_signed_offset_equivalence() {
        let u: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let mut st = 0xDEAD_BEEFu32;
        let mut x = vec![0.0f32; 256];
        for v in &mut x {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            *v = (st as i32 as f32) / (i32::MAX as f32);
        }
        let a8 = quantize_a8_blocks(&x, 128).unwrap();
        let mut acc_u = [0i64; 2];
        let mut acc_s = [0i64; 2];
        for i in 0..256 {
            let b = i / 128;
            let ai = a8.a[i] as i64;
            acc_u[b] += u[i] as i64 * ai;
            acc_s[b] += signed_i8_plain8(u[i]) as i64 * ai;
        }
        let s_row = 0.0005f32;
        let y_u = factored_epilogue(
            s_row,
            1.0,
            &a8.scale,
            &acc_u,
            &a8.sum_a,
            PLAIN8_CENTRE,
        )
        .unwrap();
        let y_s = factored_epilogue(
            s_row,
            1.0,
            &a8.scale,
            &acc_s,
            &a8.sum_a,
            factored_centre_plain8(),
        )
        .unwrap();
        assert!((y_u - y_s).abs() < 1e-5);
        let mut y_direct = 0.0f32;
        for i in 0..256 {
            let b = i / 128;
            let q = (u[i] as i32 - 128) as f32;
            let w_tilde = s_row * q;
            let a_val = a8.a[i] as f32 * a8.scale[b];
            y_direct += w_tilde * a_val;
        }
        assert!((y_direct - y_s).abs() < 1e-5);
    }

    #[test]
    fn block_a8_ties_to_even_floor_and_scales() {
        let mut x = vec![0.0f32; 16];
        x[0] = 127.0;
        x[1] = 2.5;
        x[2] = 3.5;
        x[3] = -2.5;
        x[4] = -3.5;
        x[5] = 0.5;
        x[6] = -0.5;
        x[7] = 1.5;
        x[8] = -1.5;
        x[9] = 126.5;
        x[10] = -126.5;
        x[11] = -127.0;
        let res = quantize_a8_blocks(&x, 16).unwrap();
        assert_eq!(res.amax[0], 127.0f32);
        assert_eq!(res.scale[0], 1.0f32);
        let expected = [
            127i8, 2, 4, -2, -4, 0, 0, 2, -2, 126, -126, -127, 0, 0, 0, 0,
        ];
        assert_eq!(res.a, expected);
        assert_eq!(res.sum_a[0], expected.iter().map(|&v| v as i32).sum::<i32>());

        // 1e-8 amax 하한.
        let zeros = vec![0.0f32; 256];
        let floor_res = quantize_a8_blocks(&zeros, 128).unwrap();
        assert_eq!(floor_res.amax, vec![1e-8f32, 1e-8f32]);
        let expect_scale = 1e-8f32 / 127.0f32;
        assert_eq!(floor_res.scale, vec![expect_scale, expect_scale]);
        assert!(floor_res.a.iter().all(|&v| v == 0));
        assert_eq!(floor_res.sum_a, vec![0, 0]);

        // 블록별 scale/sum_a 규범 FP32 연산 순서 검증.
        let mut x2 = vec![0.0f32; 256];
        for i in 0..256 {
            x2[i] = ((i as f32) - 64.0) * 0.125;
        }
        x2[200] = -3.0;
        x2[57] = 2.5;
        let res2 = quantize_a8_blocks(&x2, 128).unwrap();
        for b in 0..2 {
            let blk = &x2[b * 128..(b + 1) * 128];
            let mut max_abs = 0.0f32;
            for &v in blk {
                if v.abs() > max_abs {
                    max_abs = v.abs();
                }
            }
            let amax = max_abs.max(1e-8f32);
            let s_inv = 127.0f32 / amax;
            let mut sum = 0i32;
            for (j, &v) in blk.iter().enumerate() {
                let rounded = (v * s_inv).round_ties_even();
                let clamped = rounded.clamp(-127.0f32, 127.0f32);
                let qi = clamped as i8;
                assert_eq!(res2.a[b * 128 + j], qi);
                sum += qi as i32;
            }
            assert_eq!(res2.amax[b], amax);
            assert_eq!(res2.scale[b], amax / 127.0f32);
            assert_eq!(res2.sum_a[b], sum);
        }
    }

    #[test]
    fn sharded_checkpoint_open_zero_copy_decode_exact_and_refusals() {
        let dir = temp_dir("base");
        build_checkpoint(&dir, "2.0-dev", |_| {}).unwrap();
        assert_eq!(detect_fitq_format(&dir), FitqFormatVersion::V2);

        let pack = Fitq2Pack::open(&dir).unwrap();
        assert_eq!(pack.manifest().snapshot, "2.0-dev");
        assert_eq!(pack.manifest().a8_block_size, Some(128));
        assert_eq!(pack.manifest().shards.len(), 2);
        for shard in &pack.manifest().shards {
            assert_eq!(shard.data_offset % 256, 0);
        }

        let tensor = "model.layers.0.self_attn.q_proj.weight";
        let words = sample_packed_words();
        let streams = pack.part_bytes(tensor, "streams").unwrap();
        assert_eq!(streams.len(), 16);
        assert_eq!(streams, u32s_to_bytes(&words).as_slice());
        let streams2 = pack.part_bytes(tensor, "streams").unwrap();
        assert_eq!(streams.as_ptr(), streams2.as_ptr());

        let s_row_bytes = pack.part_bytes(tensor, "s_row").unwrap();
        assert_eq!(s_row_bytes.len(), 64);
        let s_row = sample_s_row();
        assert_eq!(s_row_bytes, f32s_to_bytes(&s_row).as_slice());

        let decoded_words: Vec<u32> = streams
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let q = decode_fq_matrix(FqCode::Fq0p5, &decoded_words, 16, 16).unwrap();
        let tile = decode_fq_tile(FqCode::Fq0p5, &decoded_words).unwrap();
        assert_eq!(q, tile.to_vec());
        let deq = dequant_fq_matrix(
            FqCode::Fq0p5,
            &q,
            16,
            16,
            0.7529288530349731f32,
            &s_row,
        )
        .unwrap();
        assert_eq!(
            deq[0],
            dequant_fq_value(FqCode::Fq0p5, q[0], 0.7529288530349731f32, s_row[0])
        );

        let exact = pack.part_bytes("model.embed_tokens.weight", "data").unwrap();
        assert_eq!(exact, sample_exact_bytes().as_slice());
        let scale_part = pack.part_bytes("t.table", "scale").unwrap();
        assert_eq!(scale_part, &[0x00, 0x3c, 0x00, 0x40]);
        let u8_part = pack.part_bytes("t.table", "u8").unwrap();
        assert_eq!(u8_part, &[128, 129, 127, 255, 0, 100]);

        assert_eq!(
            pack.manifest().compute_weights_sha256().unwrap(),
            pack.manifest().weights_sha256
        );

        // 레거시 t4 코드 거부.
        let d_t4 = temp_dir("legacy_t4");
        build_checkpoint(&d_t4, "2.0", |v| {
            v["tensors"]["model.layers.0.self_attn.q_proj.weight"]["code"] = json!("t4");
        })
        .unwrap();
        assert!(Fitq2Pack::open(&d_t4).is_err());

        // partial != null 거부.
        let d_partial = temp_dir("partial");
        build_checkpoint(&d_partial, "2.0", |v| {
            v["meta"]["partial"] = json!({"layers": [0]});
        })
        .unwrap();
        assert!(Fitq2Pack::open(&d_partial).is_err());

        // 미지원 required_features 거부.
        let d_feat = temp_dir("features");
        build_checkpoint(&d_feat, "2.0", |v| {
            v["meta"]["required_features"] = json!(["future_feature"]);
        })
        .unwrap();
        assert!(Fitq2Pack::open(&d_feat).is_err());
    }
}
