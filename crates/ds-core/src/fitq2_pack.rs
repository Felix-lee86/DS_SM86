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

/// SM86 CUDA 커널(`fitq2_sm86`)과 공유하는 코드 ID ABI 상수(`0..=15`).
pub const FQ2_CODE_FQ0P5: u32 = 0;
pub const FQ2_CODE_FQ0P75: u32 = 1;
pub const FQ2_CODE_FQ1: u32 = 2;
pub const FQ2_CODE_FQ1P25: u32 = 3;
pub const FQ2_CODE_FQ1P5: u32 = 4;
pub const FQ2_CODE_FQ1P75: u32 = 5;
pub const FQ2_CODE_FQ2: u32 = 6;
pub const FQ2_CODE_FQ2P5: u32 = 7;
pub const FQ2_CODE_FQ3: u32 = 8;
pub const FQ2_CODE_FQ3P5: u32 = 9;
pub const FQ2_CODE_FQ4: u32 = 10;
pub const FQ2_CODE_FQ4P5: u32 = 11;
pub const FQ2_CODE_FQ5: u32 = 12;
pub const FQ2_CODE_FQ5P5: u32 = 13;
pub const FQ2_CODE_FQ6: u32 = 14;
pub const FQ2_CODE_PLAIN8: u32 = 15;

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
            Self::Fq3p5 | Self::Fq4 | Self::Fq4p5 | Self::Fq5p5 | Self::Fq6 => 4,
            Self::Fq5 => 7,
            _ => 0,
        }
    }

    /// SM86 CUDA 커널과 공유하는 코드 ID (`0..=14`, `15`는 `plain8`).
    pub fn code_id(&self) -> u32 {
        match self {
            Self::Fq0p5 => FQ2_CODE_FQ0P5,
            Self::Fq0p75 => FQ2_CODE_FQ0P75,
            Self::Fq1 => FQ2_CODE_FQ1,
            Self::Fq1p25 => FQ2_CODE_FQ1P25,
            Self::Fq1p5 => FQ2_CODE_FQ1P5,
            Self::Fq1p75 => FQ2_CODE_FQ1P75,
            Self::Fq2 => FQ2_CODE_FQ2,
            Self::Fq2p5 => FQ2_CODE_FQ2P5,
            Self::Fq3 => FQ2_CODE_FQ3,
            Self::Fq3p5 => FQ2_CODE_FQ3P5,
            Self::Fq4 => FQ2_CODE_FQ4,
            Self::Fq4p5 => FQ2_CODE_FQ4P5,
            Self::Fq5 => FQ2_CODE_FQ5,
            Self::Fq5p5 => FQ2_CODE_FQ5P5,
            Self::Fq6 => FQ2_CODE_FQ6,
        }
    }

    /// 공유 코드 ID(`0..=14`) → `FqCode` (`15=plain8` 및 범위 초과는 `None`).
    pub fn from_code_id(id: u32) -> Option<Self> {
        Self::ALL.get(id as usize).copied()
    }

    /// signed-`i8` 텐서코어 경로에서 `q ^ 0x80` 변환이 필요한지 여부 (`fq5`, `fq5p5`, `fq6`).
    pub fn needs_xor80(&self) -> bool {
        self.code_id() >= FQ2_CODE_FQ5
    }

    /// signed-`i8` factored-centre epilogue용 실효 중심값 (`centre` 또는 `centre - 128.0`).
    pub fn centre_s8(&self) -> f32 {
        if self.needs_xor80() {
            self.centre() - 128.0
        } else {
            self.centre()
        }
    }

    /// 스펙 표의 정보용 기본 `unit` FP32 비트(디코더는 항상 manifest의 `unit` 사용).
    pub fn default_unit_bits(self) -> u32 {
        match self {
            Self::Fq0p5 => 0x3F40_BFF2,
            Self::Fq0p75 => 0x3FA4_3882,
            Self::Fq1 => 0x3E56_958A,
            Self::Fq1p25 => 0x3E18_AD25,
            Self::Fq1p5 => 0x3E19_EED5,
            Self::Fq1p75 => 0x3E24_ED9B,
            Self::Fq2 => 0x3E00_4030,
            Self::Fq2p5 => 0x3E05_617A,
            Self::Fq3 => 0x3E18_A01C,
            Self::Fq3p5 => 0x3E14_F4B8,
            Self::Fq4 => 0x3DF6_2ACF,
            Self::Fq4p5 => 0x3DFC_E181,
            Self::Fq5 => 0x3D07_3D59,
            Self::Fq5p5 => 0x3D1D_DC2B,
            Self::Fq6 => 0x3D11_6618,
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
        self.needs_xor80()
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
    if n_values == 0 || n_values > 256 || n_values % 32 != 0 {
        return Err(invalid(format!(
            "{}: 링 값 개수 {n_values}는 32의 양의 배수(<=256)여야 함",
            code.name()
        )));
    }
    if code.v() == 16 && n_values % 64 != 0 {
        return Err(invalid(format!(
            "{}: V=16 링 값 개수 {n_values}는 64의 배수여야 함",
            code.name()
        )));
    }
    if n_values % code.v() != 0 {
        return Err(invalid(format!(
            "{}: 링 값 개수 {n_values}가 V={}의 배수가 아님",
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

/// 텐서 메타데이터 별칭(`Fitq2GpuArena` 등 공용 로더 계약용).
pub type Fitq2TensorMeta = Fitq2TensorRecord;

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
    model_type: Option<String>,
    config_sha256: Option<String>,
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
        // 스냅샷 정보가 없는 FITQ v2 배포본은 표준 텐서 경로를 사용한다.
        let snapshot = match meta.get("snapshot") {
            Some(_) => req_str(meta, "snapshot", "meta.snapshot")?.to_string(),
            None => SNAPSHOT_V2.to_string(),
        };
        if snapshot != SNAPSHOT_V2 && snapshot != SNAPSHOT_V2_DEV {
            return Err(invalid(format!("지원하지 않는 meta.snapshot: {snapshot}")));
        }
        let names = if meta.contains_key("names") {
            parse_names(meta)?
        } else {
            Fitq2Names {
                embedding: "model.embed_tokens.weight".into(),
                experts: "mlp.experts".into(),
                head: "lm_head.weight".into(),
                layers: "model.layers.".into(),
            }
        };

        let partial = meta.get("partial").unwrap_or(&Value::Null);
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
            if data_offset % 8 != 0 {
                return Err(invalid(format!(
                    "{sf}.data_offset={data_offset}가 8의 배수가 아님"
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

        let model_obj = meta.get("model").and_then(Value::as_object);
        let model_type = model_obj
            .and_then(|m| m.get("model_type"))
            .and_then(Value::as_str)
            .or_else(|| meta.get("model_type").and_then(Value::as_str))
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let config_sha256 = model_obj
            .and_then(|m| m.get("config_sha256"))
            .and_then(Value::as_str)
            .or_else(|| meta.get("config_sha256").and_then(Value::as_str))
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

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
            model_type,
            config_sha256,
            raw_tensors: tensors_val.clone(),
        })
    }

    /// 체크포인트 모델 타입(`meta.model.model_type` 우선, `meta.model_type` 폴백).
    pub fn model_type(&self) -> Option<&str> {
        self.model_type.as_deref()
    }

    /// 체크포인트 설정 해시(`meta.model.config_sha256` 우선, `meta.config_sha256` 폴백).
    pub fn config_sha256(&self) -> Option<&str> {
        self.config_sha256.as_deref()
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

#[derive(Debug, Clone)]
struct SafetensorEntry {
    // 압축 배포본의 F16 행 스케일만 최초 접근 시 한 번 확장한다.
    rows: std::sync::OnceLock<Vec<f32>>,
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
        // 거대 PLE/전문가 테이블의 무작위 4KB 조회에 커널 기본 순차 readahead(128KB)가
        // 붙으면 I/O가 ~32배 증폭된다 → MADV_RANDOM으로 끈다.
        #[cfg(unix)]
        {
            let _ = mmap.advise(memmap2::Advice::Random);
        }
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
        if data_start % 8 != 0 {
            return Err(invalid(format!(
                "샤드 데이터 시작 8바이트 정렬 위반({}): data_start={data_start}",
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
                    rows: Default::default(),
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
///
/// 기본 `open()`은 모든 샤드를 열고 전체 레이아웃을 검증한다.
/// `open_selected()`는 지정한 샤드만 mmap 오픈하며(부분 체크포인트 반입용),
/// 열지 않은 샤드의 텐서에 접근할 때만 `part_bytes()`가 명시적 에러를 반환한다.
pub struct Fitq2Pack {
    dir: PathBuf,
    manifest: Fitq2Manifest,
    shards: Vec<Option<Fitq2Shard>>,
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
    fn load_manifest(dir: &Path) -> Result<Fitq2Manifest> {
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
        Fitq2Manifest::parse(&raw_val)
    }

    /// 디렉토리의 `fitq_manifest.json`과 모든 샤드를 열고 레이아웃을 검증한다.
    pub fn open(dir: &Path) -> Result<Self> {
        let manifest = Self::load_manifest(dir)?;
        let mut shards = Vec::with_capacity(manifest.shards.len());
        for sm in &manifest.shards {
            shards.push(Some(Fitq2Shard::open(dir, sm)?));
        }
        let pack = Self {
            dir: dir.to_path_buf(),
            manifest,
            shards,
        };
        pack.validate_layout()?;
        Ok(pack)
    }

    /// 지정한 샤드 인덱스만 mmap 오픈하고, 열린 샤드에 속한 텐서 파트만 레이아웃 검증한다.
    ///
    /// 열지 않은 샤드의 파일은 존재할 필요 없으며, 그 샤드의 텐서를 `part_bytes()`로
    /// 조회할 때 명시적 에러를 반환한다. 같은 인덱스 중복은 무시한다.
    pub fn open_selected(dir: &Path, shard_indices: &[usize]) -> Result<Self> {
        Self::open_matching(dir, |_| shard_indices.to_vec())
    }

    /// 매니페스트를 한 번만 읽고 텐서 배치에 따라 열 샤드를 고른다.
    pub fn open_matching(dir: &Path, select: impl FnOnce(&Fitq2Manifest) -> Vec<usize>) -> Result<Self> {
        let manifest = Self::load_manifest(dir)?;
        let shard_indices = select(&manifest);
        let mut shards: Vec<Option<Fitq2Shard>> = (0..manifest.shards.len()).map(|_| None).collect();
        for idx in shard_indices {
            let sm = manifest.shards.get(idx).ok_or_else(|| {
                invalid(format!(
                    "open_selected 샤드 인덱스 범위 오류: {idx} >= {}",
                    manifest.shards.len()
                ))
            })?;
            if shards[idx].is_none() {
                shards[idx] = Some(Fitq2Shard::open(dir, sm)?);
            }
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
            let shard_slot = self.shards.get(rec.shard).ok_or_else(|| {
                invalid(format!("텐서 {name}의 shard 인덱스 범위 오류"))
            })?;
            for (part, st_name) in &rec.parts {
                let (exp_dtype, exp_shape) = expected_part_spec(rec, part).map_err(|e| {
                    invalid(format!("텐서 {name} 파트 {part}: {e}"))
                })?;
                let Some(shard) = shard_slot else {
                    continue;
                };
                let entry = shard.header.get(st_name).ok_or_else(|| {
                    invalid(format!(
                        "샤드 {}에 텐서 {name}.{part}의 safetensors 키 {st_name} 누락",
                        shard.meta.file
                    ))
                })?;
                if matches!(rec.storage, Fitq2Storage::Packed { .. }) {
                    // 표준 U32 타일과 같은 바이트열을 U8 벡터로 저장한 경우다.
                    if part == "streams" && entry.dtype == "U8"
                        && entry.shape == [numel_u64(&exp_shape, "streams")?.checked_mul(4)
                            .ok_or_else(|| invalid("streams 크기 오버플로"))?]
                        && entry.start % 4 == 0
                    {
                        continue;
                    }
                    if part == "s_row" && entry.dtype == "F16" && entry.shape == exp_shape {
                        continue;
                    }
                }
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

    /// 텐서 메타데이터 조회.
    pub fn tensor(&self, name: &str) -> Option<&Fitq2TensorMeta> {
        self.manifest.tensors.get(name)
    }

    /// 샤드 인덱스가 현재 mmap 오픈되어 있는지 여부.
    pub fn shard_open(&self, idx: usize) -> bool {
        self.shards.get(idx).map(Option::is_some).unwrap_or(false)
    }

    /// 오픈된 전 샤드의 페이지 테이블을 미리 채운다(Linux `MADV_POPULATE_READ`, 최대 4스레드).
    ///
    /// 샤드는 `MADV_RANDOM`(readahead·fault-around 없음)이라 첫 접근이 4KB마다 폴트를 낸다.
    /// 무작위 전문가 스트리밍(CPU 디코드·승격 복사) 핫패스에서 폴트를 없애 로드 시점으로 옮긴다.
    /// RANDOM 상태로 전 샤드를 동시에 채우면 4KB 랜덤 읽기 폭격이 된다(실측 rareq 4 KB·96 MB/s, 52.8 GiB 498 s).
    /// 그래서 샤드마다 잠시 `Sequential`(readahead 256 KB)로 채운 뒤 `Random`을 복원한다(실측 콜드 4병렬 1.2 GB/s).
    /// 큰 샤드부터 처리해 꼬리를 줄인다. 반환: 채운 바이트 수. 실패 샤드는 건너뛴다(정확성 영향 없음).
    pub fn populate_read(&self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            let shards = self.shards.iter().flatten().collect();
            Self::populate_parallel(shards, |s| {
                let _ = s.mmap.advise(memmap2::Advice::Sequential);
                let ok = s.mmap.advise(memmap2::Advice::PopulateRead).is_ok();
                let _ = s.mmap.advise(memmap2::Advice::Random);
                ok
            })
        }
        #[cfg(not(target_os = "linux"))]
        { 0 }
    }

    /// 요청 매핑은 MADV_RANDOM을 유지한다. 파일을 앞에서부터 읽은 뒤 원본 매핑에
    /// PTE를 채운다. 반환값은 PopulateRead가 성공한 샤드 바이트 합(상주 보장량은 아님).
    pub fn warm_host_shards(&self, indices: &[usize]) -> u64 {
        #[cfg(target_os = "linux")]
        {
            use std::io::Read;
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            let shards: Vec<_> = self.shards.iter().enumerate()
                .filter(|(i, _)| indices.contains(i))
                .filter_map(|(_, shard)| shard.as_ref()).collect();
            // 큰 선읽기 중 회수된 앞 샤드가 남지 않도록 먼저 파일 캐시를 채운다.
            // 별도 핸들의 선읽기만 끄고 연속 4페이지씩 요청해 큰 연속 메모리 할당을 피한다.
            Self::populate_parallel(shards.clone(), |s| {
                let Ok(mut file) = File::open(self.dir.join(&s.meta.file)) else { return false };
                // SAFETY: 유효한 별도 fd. Linux POSIX_FADV_RANDOM=1. 조언 실패도 정확성에는 영향이 없다.
                unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, 1) };
                let mut buf = [0u8; 16 << 10];
                for off in (0..s.mmap.len()).step_by(buf.len()) {
                    let len = buf.len().min(s.mmap.len() - off);
                    if file.read_exact(&mut buf[..len]).is_err() { return false; }
                }
                true
            });
            // 파일 읽기가 모두 끝난 시점에서 원본 PTE를 설치한다. 그 사이 회수된 페이지도
            // 여기서 요청용 mmap으로 직접 읽으므로 별도 매핑이나 상주 고정(mlock)이 필요 없다.
            Self::populate_parallel(shards, |s| s.mmap.advise(memmap2::Advice::PopulateRead).is_ok())
        }
        #[cfg(not(target_os = "linux"))]
        { let _ = indices; 0 }
    }

    #[cfg(target_os = "linux")]
    fn populate_parallel(mut shards: Vec<&Fitq2Shard>, fill: impl Fn(&Fitq2Shard) -> bool + Sync) -> u64 {
        use std::sync::atomic::{AtomicUsize, Ordering};
        shards.sort_by_key(|s| std::cmp::Reverse(s.mmap.len()));
        let next = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..shards.len().min(4))
                .map(|_| {
                    sc.spawn(|| {
                        let mut done = 0;
                        while let Some(s) = shards.get(next.fetch_add(1, Ordering::Relaxed)) {
                            if fill(s) { done += s.mmap.len() as u64; }
                        }
                        done
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or(0)).sum()
        })
    }

    /// 오픈된 샤드 파일 총 바이트(`populate_read` 대상 = 전량 RAM 상주 시 필요한 페이지캐시).
    pub fn opened_bytes(&self) -> u64 {
        self.shards.iter().flatten().map(|s| s.mmap.len() as u64).sum()
    }

    /// 저-RAM Tier 2용 `O_DIRECT` 리더(오픈된 샤드마다 fd 1개, 페이지캐시 우회).
    pub fn direct_reader(&self) -> Result<Fitq2DirectReader> {
        let mut shards = Vec::new();
        for s in self.shards.iter().flatten() {
            let fd = direct_open(&self.dir.join(&s.meta.file))?;
            shards.push((s.mmap.as_ptr() as usize, s.mmap.len(), fd));
        }
        Ok(Fitq2DirectReader {
            shards,
            reads: std::sync::atomic::AtomicU64::new(0),
            bytes: std::sync::atomic::AtomicU64::new(0),
            ns: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// 오픈된 전 샤드의 매핑 페이지를 놓고(`MADV_DONTNEED`) 파일 페이지캐시를 버린다
    /// (`POSIX_FADV_DONTNEED`). 저-RAM 모드에서 로드 중 만든 캐시를 반납한다. 반환: 처리 샤드 수.
    pub fn release_page_cache(&self) -> usize {
        (0..self.shards.len()).filter(|&i| self.release_shard_cache(i)).count()
    }

    /// 샤드 `idx` 하나의 매핑 페이지·파일 페이지캐시를 반납한다(재접근 시 파일에서 다시 읽힘).
    /// 반환: 처리 여부(미오픈·비 Linux는 false).
    pub fn release_shard_cache(&self, idx: usize) -> bool {
        #[cfg(target_os = "linux")]
        {
            let Some(s) = self.shards.get(idx).and_then(|s| s.as_ref()) else {
                return false;
            };
            // SAFETY: 읽기 전용 공유 파일 매핑이라 DONTNEED 후 재접근 시 파일에서 다시 읽힌다.
            let _ = unsafe { s.mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
            let Ok(f) = File::open(self.dir.join(&s.meta.file)) else {
                return false;
            };
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4) };
            true
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = idx;
            false
        }
    }

    /// 현재 mmap 오픈된 샤드 인덱스 목록(오름차순).
    pub fn opened_shards(&self) -> Vec<usize> {
        self.shards
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|_| i))
            .collect()
    }

    /// mmap 뷰를 반환한다. packed F16 행 스케일은 커널 ABI에 맞춰 FP32로 한 번만 확장한다.
    pub fn part_bytes(&self, tensor: &str, part: &str) -> Result<&[u8]> {
        let (_, shard, entry, s, e) = self.locate(tensor, part)?;
        let bytes = &shard.mmap[s..e];
        if part == "s_row" && entry.dtype == "F16" {
            let rows = entry.rows.get_or_init(|| bytes.chunks_exact(2)
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect());
            // FP32 저장소의 수명은 이 샤드와 동일하다.
            return Ok(unsafe { std::slice::from_raw_parts(rows.as_ptr().cast(), rows.len() * 4) });
        }
        Ok(bytes)
    }

    /// 파트의 `(샤드 인덱스, 시작, 끝)` 절대 바이트 위치(mmap 범위 검증 완료).
    /// 핫패스는 이 위치를 미리 캐시해 [`Self::shard_bytes`]로 자르면 텐서·파트·헤더 이름 조회 3회를 건너뛴다.
    /// F16 `s_row`의 FP32 확장 뷰는 대상이 아니다(원본 바이트 위치만 돌려준다).
    pub fn part_span(&self, tensor: &str, part: &str) -> Result<(usize, usize, usize)> {
        let (i, _, _, s, e) = self.locate(tensor, part)?;
        Ok((i, s, e))
    }

    /// 열린 샤드의 전체 mmap 바이트(미로드·범위 밖이면 `None`).
    pub fn shard_bytes(&self, idx: usize) -> Option<&[u8]> {
        self.shards.get(idx)?.as_ref().map(|s| &s.mmap[..])
    }

    fn locate(&self, tensor: &str, part: &str) -> Result<(usize, &Fitq2Shard, &SafetensorEntry, usize, usize)> {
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
            .ok_or_else(|| invalid(format!("텐서 {tensor}의 샤드 인덱스 범위 오류")))?
            .as_ref()
            .ok_or_else(|| {
                let file = self
                    .manifest
                    .shards
                    .get(rec.shard)
                    .map(|s| s.file.as_str())
                    .unwrap_or("?");
                invalid(format!(
                    "샤드 미로드: 텐서 {tensor}.{part}는 샤드 {} ({file})에 있으며 이 샤드는 열리지 않음",
                    rec.shard
                ))
            })?;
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
        if shard.mmap.get(s..e).is_none() {
            return Err(invalid("파트 바이트 범위가 mmap 범위를 벗어남"));
        }
        Ok((rec.shard, shard, entry, s, e))
    }
}

// ---------------------------------------------------------------------------
// 저-RAM Tier 2: O_DIRECT 리더 + 호스트 메모리 조회
// ---------------------------------------------------------------------------

/// `O_DIRECT` 정렬 단위(바이트). 대상 버퍼 주소·길이·파일 오프셋 모두 이 배수여야 한다.
pub const DIRECT_ALIGN: usize = 4096;

#[cfg(target_os = "linux")]
fn direct_open(path: &Path) -> Result<i32> {
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        fn open(path: *const i8, oflag: i32, ...) -> i32;
    }
    const O_DIRECT: i32 = 0o40000;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes())
        .map_err(|_| invalid("샤드 경로 NUL"))?;
    let fd = unsafe { open(c.as_ptr(), O_DIRECT) };
    if fd < 0 {
        return Err(invalid(format!("O_DIRECT 열기 실패: {}", path.display())));
    }
    Ok(fd)
}

#[cfg(not(target_os = "linux"))]
fn direct_open(path: &Path) -> Result<i32> {
    Err(invalid(format!("O_DIRECT는 Linux 전용: {}", path.display())))
}

/// mmap 슬라이스 주소를 같은 파일 구간의 `O_DIRECT pread`로 바꿔 읽는 리더.
/// 페이지캐시 오염 0 B(커널 버퍼 우회). 통계는 원자 카운터라 여러 스레드에서 공유 가능.
pub struct Fitq2DirectReader {
    /// (mmap 시작 주소, 길이, O_DIRECT fd)
    shards: Vec<(usize, usize, i32)>,
    /// 누적 pread 횟수·바이트·ns.
    pub reads: std::sync::atomic::AtomicU64,
    pub bytes: std::sync::atomic::AtomicU64,
    pub ns: std::sync::atomic::AtomicU64,
}

impl Drop for Fitq2DirectReader {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn close(fd: i32) -> i32;
            }
            for &(_, _, fd) in &self.shards {
                unsafe { close(fd) };
            }
        }
    }
}

impl Fitq2DirectReader {
    /// mmap 내 `[ptr, ptr+len)`의 (fd, 파일 오프셋).
    fn locate(&self, ptr: usize, len: usize) -> Result<(i32, usize)> {
        self.shards
            .iter()
            .find(|&&(b, l, _)| ptr >= b && ptr + len <= b + l)
            .map(|&(b, _, fd)| (fd, ptr - b))
            .ok_or_else(|| invalid("O_DIRECT: 슬라이스가 오픈된 샤드 mmap 밖"))
    }

    /// `[ptr, ptr+len)`을 덮는 4 KiB 정렬 창 길이.
    pub fn window_len(&self, ptr: usize, len: usize) -> usize {
        match self.locate(ptr, len) {
            Ok((_, off)) => {
                let a0 = off & !(DIRECT_ALIGN - 1);
                (off + len).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN - a0
            }
            Err(_) => 0,
        }
    }

    /// mmap 주소 구간 `[ptr, ptr+len)`을 파일에서 `dst`(4 KiB 정렬, 길이 ≥ `window_len`)로 직접 읽는다.
    /// 반환: `dst` 안에서 데이터가 시작하는 오프셋.
    pub fn read_span(&self, ptr: usize, len: usize, dst: &mut [u8]) -> Result<usize> {
        let (fd, off) = self.locate(ptr, len)?;
        let a0 = off & !(DIRECT_ALIGN - 1);
        let win = (off + len).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN - a0;
        if dst.len() < win || dst.as_ptr() as usize % DIRECT_ALIGN != 0 {
            return Err(invalid("O_DIRECT: 대상 버퍼 정렬/길이 부족"));
        }
        let t = std::time::Instant::now();
        let mut done = 0usize;
        // 파일 끝에서는 짧게 읽힐 수 있으므로 데이터 끝(off+len)까지만 확인한다.
        while a0 + done < off + len {
            let n = direct_pread(fd, &mut dst[done..win], (a0 + done) as i64)?;
            if n == 0 {
                return Err(invalid("O_DIRECT: 예기치 않은 EOF"));
            }
            done += n;
        }
        use std::sync::atomic::Ordering::Relaxed;
        self.reads.fetch_add(1, Relaxed);
        self.bytes.fetch_add(done as u64, Relaxed);
        self.ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        Ok(off - a0)
    }
}

#[cfg(target_os = "linux")]
fn direct_pread(fd: i32, dst: &mut [u8], off: i64) -> Result<usize> {
    extern "C" {
        fn pread(fd: i32, buf: *mut std::ffi::c_void, count: usize, offset: i64) -> isize;
    }
    let n = unsafe { pread(fd, dst.as_mut_ptr().cast(), dst.len(), off) };
    usize::try_from(n).map_err(|_| invalid(format!("O_DIRECT pread 실패 off={off}")))
}

#[cfg(not(target_os = "linux"))]
fn direct_pread(_fd: i32, _dst: &mut [u8], _off: i64) -> Result<usize> {
    Err(invalid("O_DIRECT는 Linux 전용"))
}

/// `/proc/meminfo`의 필드(kB 단위)를 바이트로 반환한다(예: `MemAvailable`, `Cached`).
pub fn meminfo_bytes(field: &str) -> Option<u64> {
    proc_kb("/proc/meminfo", field)
}

/// 현재 프로세스 `/proc/self/status` 필드(kB)를 바이트로(예: `RssAnon`, `RssFile`, `VmHWM`).
pub fn proc_status_bytes(field: &str) -> Option<u64> {
    proc_kb("/proc/self/status", field)
}

fn proc_kb(path: &str, field: &str) -> Option<u64> {
    let s = std::fs::read_to_string(path).ok()?;
    s.lines()
        .find_map(|l| l.strip_prefix(field)?.strip_prefix(':'))
        .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
        .map(|kb| kb * 1024)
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

    #[test]
    fn fitq2_compact_manifest_305bpw() {
        let dir = temp_dir("compact_305");
        let (data, offset) = build_safetensors(&[
            ("t.q.streams", "U8", vec![16], u32s_to_bytes(&sample_packed_words())),
            ("t.q.s_row", "F16", vec![16], [0x00, 0x38].repeat(16)),
            ("L0.in.q.signs", "U32", vec![1], u32s_to_bytes(&[0xaaaa_5555])),
        ], "2.0");
        build_checkpoint(&dir, "2.0", |v| {
            let meta = v["meta"].as_object_mut().unwrap();
            for key in ["snapshot", "model", "partial", "names", "a8_block_size"] {
                meta.remove(key);
            }
            meta.insert("required_features".into(), json!([]));
            let shard = &mut meta.get_mut("shards").unwrap()[0];
            shard["data_offset"] = json!(offset);
            shard["bytes"] = json!(data.len());
            shard["sha256"] = json!(sha256_hex(&data));
            std::fs::write(dir.join(shard["file"].as_str().unwrap()), &data).unwrap();
            v["tensors"]["model.layers.0.self_attn.q_proj.weight"]["code_id"] = json!(100);
            v["tensors"]["model.embed_tokens.weight"]["engram_quant"] = json!("int4_group128");
        }).unwrap();
        let pack = Fitq2Pack::open(&dir).unwrap();
        assert_eq!(pack.manifest().names.head, "lm_head.weight");
        assert_eq!(pack.manifest().snapshot, SNAPSHOT_V2);
        let name = "model.layers.0.self_attn.q_proj.weight";
        assert_eq!(pack.part_bytes(name, "streams").unwrap(), u32s_to_bytes(&sample_packed_words()));
        let rows = pack.part_bytes(name, "s_row").unwrap();
        assert_eq!(rows, f32s_to_bytes(&[0.5; 16]));
        assert_eq!(rows.as_ptr(), pack.part_bytes(name, "s_row").unwrap().as_ptr());
    }

    #[test]
    fn open_selected_partial_shards_and_missing_shard_error() {
        let dir = temp_dir("selected");
        build_checkpoint(&dir, "2.0", |_| {}).unwrap();
        // 두 번째 샤드 파일을 지워도 선택 오픈은 성공해야 한다.
        let shard1_file = dir.join("model-00002-of-00002.safetensors");
        let saved = std::fs::read(&shard1_file).unwrap();
        std::fs::remove_file(&shard1_file).unwrap();

        let pack = Fitq2Pack::open_selected(&dir, &[0]).unwrap();
        assert_eq!(pack.opened_shards(), vec![0]);
        assert!(pack.shard_open(0));
        assert!(!pack.shard_open(1));

        // 샤드 0의 텐서는 0-카피 슬라이스로 정상 조회된다.
        let streams = pack
            .part_bytes("model.layers.0.self_attn.q_proj.weight", "streams")
            .unwrap();
        assert_eq!(streams.len(), 16);
        assert_eq!(
            pack.part_bytes("L0.in.q", "bits").unwrap(),
            u32s_to_bytes(&[0xA5A5_5A5A]).as_slice()
        );

        // 누락 샤드(1)의 텐서는 명시적 에러를 반환한다.
        let err = pack
            .part_bytes("model.embed_tokens.weight", "data")
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("샤드 미로드"), "예상치 못한 에러: {msg}");
        assert!(msg.contains("model-00002-of-00002.safetensors"), "{msg}");

        // 기본 open()은 여전히 전체 샤드를 요구한다.
        assert!(Fitq2Pack::open(&dir).is_err());

        // 샤드 1 복구 후에는 두 샤드 모두 선택 오픈 가능(중복 인덱스 허용).
        std::fs::write(&shard1_file, &saved).unwrap();
        let pack_all = Fitq2Pack::open_selected(&dir, &[1, 0, 1]).unwrap();
        assert_eq!(pack_all.opened_shards(), vec![0, 1]);
        assert_eq!(pack_all.warm_host_shards(&[]), 0);
        assert_eq!(pack.warm_host_shards(&[1, 999]), 0);
        assert_eq!(
            pack_all
                .part_bytes("model.embed_tokens.weight", "data")
                .unwrap(),
            sample_exact_bytes().as_slice()
        );
        // 범위 밖 샤드 인덱스는 거부.
        assert!(Fitq2Pack::open_selected(&dir, &[2]).is_err());
    }

    #[test]
    fn open_selected_empty_selection_still_validates_metadata() {
        let dir = temp_dir("selected_empty");
        build_checkpoint(&dir, "2.0", |_| {}).unwrap();
        let pack = Fitq2Pack::open_selected(&dir, &[]).unwrap();
        assert!(pack.opened_shards().is_empty());
        assert!(pack.shard_open(0) == false);
        let err = pack
            .part_bytes("model.layers.0.self_attn.q_proj.weight", "streams")
            .unwrap_err();
        assert!(err.to_string().contains("샤드 미로드"));
    }

    // -----------------------------------------------------------------------
    // check_spec_20.py C99 참조 디코더 0-비트(0 ULP) 교차 검증
    // -----------------------------------------------------------------------

    fn deterministic_words_v2(code: FqCode, ring_vals: usize) -> Vec<u32> {
        let n_steps = ring_vals / code.v();
        let wc = code.coarse_words(n_steps);
        let wf = code.fine_words(n_steps);
        let total = wc + wf;
        let mut words = Vec::with_capacity(total);
        for i in 0..total {
            let tag = format!("fitq20-golden:{}:{}:{}", code.name(), ring_vals, i);
            let mut h = Sha256::new();
            h.update(tag.as_bytes());
            let digest = h.finalize();
            words.push(u32::from_le_bytes([
                digest[0], digest[1], digest[2], digest[3],
            ]));
        }
        let cpad = 32 * wc - n_steps * code.ks_c();
        if cpad > 0 {
            words[wc - 1] &= !((1u32 << cpad) - 1);
        }
        if code.f_bits() == 1 && (n_steps % 8) == 4 {
            words[wc + wf - 1] &= 0x0F0F_0F0F;
        } else if code.f_bits() == 3 && (n_steps % 8) == 4 {
            words[wc + wf - 2] &= 0x3F3F_3F3F;
            words[wc + wf - 1] &= 0x3F3F_3F3F;
        }
        words
    }

    fn decode_hex_bytes(hex: &str) -> Vec<u8> {
        assert_eq!(hex.len() % 2, 0);
        let bytes = hex.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 2);
        let nibble = |b: u8| -> u8 {
            match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => panic!("잘못된 hex 문자: {b}"),
            }
        };
        for pair in bytes.chunks_exact(2) {
            out.push((nibble(pair[0]) << 4) | nibble(pair[1]));
        }
        out
    }

    // C99 참조 디코더(check_spec_20.py)에서 추출한 19개 벡터(15 full tiles + 4 short rings) 골든 값
    // 각 항목: (code_name, ring_vals, q_hex, w8_u32_bits)
    const C99_GOLDEN_VECTORS: [(&str, usize, &str, [u32; 8]); 19] = [
        ("fq0p5", 256, "01000001000101000000030101030200000000030302020301020203020101000200030102000202000303020303020303010302020002020101000300030301020002030200030102030101030000000201010302030300020302030201020301020003000300000303010003000200010302030202010002020100010101030201010000030000010001010002010002010002030101010203030101030001000000020002030000030201020000020302020200020300000102030001000202030100030100020001010102010303000000000003030303010200010102020001020303010102010301000102000002030101030000020201000003030201", [0xBD540657, 0xBE1F04C2, 0xBE1F04C2, 0xBD540657, 0xBE1F04C2, 0xBD540657, 0xBD540657, 0xBE1F04C2]),
        ("fq0p75", 256, "01010100010001010001010101000101020201000102020101010001020002000001010100010100020002020101010101010101000102020102000200000101020102010201010001000101020101010100010001020100020101020001000001010101020201020200010000010101010000010100010002000200010200010200010101010100010001020101010101000100010101000101020201010101010101010201010002020102010101010100010000000002010200020001020101010002020002020201010000020102010200020102020101000200010100000002010002010102010102000201010001010000010200010101020001010201", [0x00000000, 0x00000000, 0x00000000, 0xBE34A48F, 0x00000000, 0xBE34A48F, 0x00000000, 0x00000000]),
        ("fq1", 256, "060402060a090f020a0b0104080d0108060a0b0d01080401040805000c00080e02030a05050e0f0b0d010e0c07090309020e0a000d05060e0406090403040c0301000a060f0e0d0503000f060701020206040905050e080a02070409030206090b020b02000b0404010605040509000501070f0c080f0f0e0407020003000e0a0b000e03020508070e08080c04000e060d0f0e0f06040d090601000b0d030e090b040c00010508080d04060b0009020e0108040a0b0302040200060309080009060f00080f040f04060d07090a09070c070107050608010a0a020b030e0402050403080a00060e020c0f00010808070e090a080a070b030c030c08020a0e0100", [0xBD31082C, 0xBDCE8989, 0xBE22477E, 0xBD31082C, 0x3D9386CF, 0x3D31082C, 0x3E5D4A36, 0xBE22477E]),
        ("fq1p25", 256, "0813040d080e050f0817120e18150f161b070614160c1310170b1b1a0c070e0d160e0e150c080f11110c0d0d160d08081211010e0f130d0f1307110e150e1712120d1009100a0710021813150a16120e0b020e0a191411111114060d141013100f130a0c0f011a1c111a131308110d0f15130c0c09080d130709140e1d1612121110120f1a0712130d0e1011031b16110e19181d1b160d06100e0e0e11060c10070f160d0d1405130d0f0410050b071b110c0c10190406070f0e11090d160e0c0b0d0e100c0a090e0c11030a0f13150b100a131a06170c1b10060f090b061711080f190d1413090d0d0f1a0d1207110a0e0c0c0919110f131904120f040f0b0e", [0xBE12F373, 0x3DA7F1A9, 0xBE66EC48, 0xBD27F1A9, 0xBE12F373, 0xBCA7F1A9, 0xBE51EE13, 0x00000000]),
        ("fq1p5", 256, "0a0e000f160e141614191a0b18160611131205160d171712100711100b010b13191a15120b15110a11071b0a16110b1113050c03110a100d150f01120b0c18111211101a0c111d12150f19110d181a1700090b0f000d09130f000d140d160b0a1016180c1210090b0d11080b131510110c060b1711120c0b0a080e180d1810130c0a140f0c0509130d0e15160411130e1912140c180b02080c0a10190e0614150f001b05030b0e0d010a0e0b050d0d0f070f1313141409150f04090d12130a090d0d0b08111401130e0907060a1a0b0f04090c0b0913191811170811090706121c18151c100c0212061604060e0e10070705130d0f12170f140d0d091010161a", [0xBDD3A865, 0xBCA95384, 0xBE9EBE4C, 0x00000000, 0x3E142913, 0xBCA95384, 0x3DD3A865, 0x3E142913]),
        ("fq1p75", 256, "0f0b0e150c0a0d020812100c0c0718010f040e07131510080a0c0c0a120e090505180d0c0c10060c0b03121d1c080918040c1308120f160b0c0816081a040100031117070d080a060a0b1c13130e050d07000e110c1414110d1007191315090e100904130d09170a07110f070b0b170c0e03130f0f10121214010d180f091115161617110f0f040f1411140210091410110e030b0f0a1116121d19160e1114150a0d1a0a10090407111909070e1a0e181117090c0f06100a140a03110f0e0b0908111209070c0e0a16040c09040a1b1005100f1816081d1b0e13140d07090e10060d150f160a15090c0e0c161b1a0d1c090f051216141208030506150a07110b", [0x00000000, 0xBDB56BC4, 0xBCB56BC4, 0x3E0810D3, 0xBD8810D3, 0xBDE2C6B6, 0xBD356BC4, 0xBE936790]),
        ("fq2", 256, "0f1b1d0b181a270b0118191b0811220a1318201d0d181a1622110e0e23161e210f06150f1a0a0d13181f12211b161c0910171f091313101418171212061c201b210c1f132418201222121b0c04171517251d191a180d1021181a0129141812131f0717160c19141b181b181e0e1a19111b16251e1f261a1717140d1a161707181c1a1c1a0e2214141a1e191b11141a09240f0f0f22171a1e2114271c1f1d14171b141f0d1115151710142618170f180a0f151f202020200c07151c140a10192111161912121f1f2304101b0f140c05160f1012240e1f061d1e0e23261a1e210e231121101916191c161a25191d1814101a1e0c1c1312192921121a0d1c191918", [0xBE044232, 0x3D9EB5D5, 0x3DE53F89, 0xBE4ACBE6, 0x3CD39D1C, 0x3D76E1F6, 0x3E917C04, 0xBE4ACBE6]),
        ("fq2p5", 256, "091f1514021b150e21151e11191a051b1514181f1a08260e1d0e140c151e261110161a1c1c0c03161025120f1f1e0e161c1917250f17111b111f1417111a2212201e131519181716161e1d0f18231909211c1d19211714160c101c101b1f181c1f1f0f010c0f0d2010151a0d0a2317100823101e23071c201217131d1a13211c111225181c0f0f0d10171d1711122015251913220c1c1f10131526191b1c181817231b1a1f0f1412071915171a111e1b15211115210e1611140e1a041416151e1717221b171c140b1f181104161a1d13180e0e1d150e110d211e021b1a0f081b16140f17171413211c0f0a1b1a110e1a101f0d250c10151f0919211920191f1f", [0xBE77968B, 0x3E1BE387, 0xBCDC140A, 0xBD376607, 0xBEBBFBC8, 0x3DA50F07, 0xBCDC140A, 0xBE1BE387]),
        ("fq3", 256, "1c0f130b1b20181d0e08111b250f1d161012150f190c220f0a0a1b0d1311040612121c0c170c140c1020120b1507040e1c0a0f0f140a1c0f140d1917171210191a160d14141d14090f020918180e170a170f091218111e1b1a051f0b02140e151404150a180d0d1314110a110a1a13161f1012100e231916081806221c1a121c15160f1a181a0e151713111a1020131501150e18120d160e120d24130c1a1f151d0f221702160811110f120a130b020d0d171a0e13121508160f15140a190c0d12241015180316070f190f0a21130b131a0a0c241113140d111a0a1913101b0b1114110b0a110e191609100f0d091b101b14121a0e1b1c06110c16190d1a0e11", [0x3E3CDFBD, 0xBDA7E352, 0x00000000, 0xBE27E352, 0x3E27E352, 0x3E8868B3, 0x3DD1DC27, 0x3E51DC27]),
        ("fq3p5", 256, "15170c0d0813081d14130d131f1920181d12121c220b1a2314271305131516151e0c0f1b150e0a21191a1c101f10290f0a1014110e0e0d141219190408141515200e12151623131d1913140c060a19192a1a0f08131710140e1c121823040b121210191a181604210f1f0f1510110e1318160e1103141f170e1a180a060e191608181516070d0f160e211a1f1b19160f161f1c17100d071c162111110c1119180d1815131a1713150619160722180c10170d1e11191813280c21170e1f1315121e1e0e17160e291f151e1f0d1d1b1d0918211e231c11161b050b111c2a1012141021181514151a1b10130e100712180a1b1e1c1d191b0f26180b101411191012", [0x00000000, 0x3D23D9FE, 0xBE38553E, 0xBE23D9FE, 0xBE85211E, 0xBD23D9FE, 0xBE85211E, 0x3E23D9FE]),
        ("fq4", 256, "2e210b07201a25101c1829231e220d151e1627281c1b202816121f101b14150b0d1512222418351816182612212219261f1d1813111b162922231c2e23201014202d12251f1d14140c201d1d1b101e1824182626131d0f1a31202722212a0810091a152a081e1b1b182d29261c2a151327241622231e1f1b2319231823261e211d171c1f1e290d0b19161e150f26182d1b2231151c282b241913121c2b26092514171d250d151e1c1d120b1e121710202b272c2b1e161c23111c181b1705261e08161f1f2318271c28201a2e1b291e0c1322170d162c1c28171d1a1d2d1d160e2422112d231e1a133225081b0e1323231d122f19190d2c201e1e292224241c25", [0x3E9415C1, 0x3D9850E3, 0xBE9415C1, 0xBEB5EED7, 0x3D6CEF9B, 0xBD293D6E, 0x3E0FDA9E, 0xBE538CCB]),
        ("fq4p5", 256, "2a19221619191e1a261a17131b162418142e140e151a0d19202824221d191d0e121f2a191a1b1a1c1e1d2b211728221b162a12200d1c202318281821181618321f2e06140a0b24191f1730191f2c271e271c1d1c2d22211b280e202519122124271a231b180a1115241520182319270d2830170c27261e201625261827261d2a2315102512191b291f25171d23201722241b1a2c2d221717121d29221f1d2b2d2f2819222d0b1811201b11101825181321131c2629250e16202a0e291d2f0e08122427170b101a15131c1c2a27282724111f2426211b222221141f24110e1d2119281e22170b16281210151e25190b262018121f30141d1e25172f2011241925", [0x3E6AB47F, 0xBD7365D9, 0x3DBF3DBD, 0xBDE20325, 0xBD7365D9, 0xBD7365D9, 0x3CD0A071, 0xBD2DDB09]),
        ("fq5", 256, "8c51273c758f594bbe916f71b396b2a2719f976a607b46676e73467f9b69656c52805c17a76a7fc69dae89617641793f6d677d9e84407642847a758b793f8e848f98b96e6da8918da5b7b26d747e34924c8964b29a5357a97a99764894407526816e6e78a4a54c438d6b6b7490897593ce7ab3a9762c7183604e525985897c4c75343086523e859941a729557c729baa702f969a623079a0284c8495772c518064709e5a8b7d5f9955a0917ec685718b6faaa67c447b52944478686c42285f538f63853c7956806d5c3476695c6359607f844b65a9557887a5b0908996755554777a5184738b52996e9075505d6b7b7d9a59724682665a7462716077827f628f", [0x3DED178D, 0xBE1BBCA5, 0xBEAF7E9C, 0xBE7D5CEF, 0x3C39F45A, 0x3E047E1A, 0xBDED178D, 0xBE37A14D]),
        ("fq5p5", 256, "85606147547f5d7757374c8363a255886a626e4e83346f704b5c596a6d81664291344e82527e754d7f6952676a548a5f919d772a938567172c4a61649327835e1c3f405e7f4b5e3d6d2c635878544c973c619a6c7d61716b4250507c3f565e623f66255944704e48ba3f8c74746b254d634b9070573661487d58b85b373f3f5f8a3660416e4a826d4d5c7e7d7e6c246974474b615393518372757f5f62786a397fb76e41304b77749c696a8377496e716b726b3c9d562a577b4f6c576c669f40448a798a3b465074615d833076558854627367ac7f487452637176366978645d31a761537b5363665b526d6c745b49296a726f4d7a7e77764e73783144445877", [0x3E40A37A, 0xBC023C0A, 0xBB2DA563, 0xBE0FCCF6, 0xBD92838B, 0x3E201477, 0xBCC35A0F, 0x3DE9563D]),
        ("fq6", 256, "68a65d41425e608d8495576f8d6491b950ba9c9b4f8994a85f8c369ea5af60a650955f858c507d377575816230a88f487225b756727fb39a835b5e6c795a744a89a765649a9f74a24c8a8a987067848b3f6a95666d7f42a081294f6c674f5446505c7a536040818a9ea16a6577887d7191a87d5aa563ae5a887da7528f68439f6794977493625d964f634572518970966462b9b48a789e365187636d509fa969372d89b46858574c7c367b8a7a69556fb0675aa9848fa95e8c48435b93b5718c5c4f58b83c558975865f7fb97e84a8408e9e695b766e817f866394743a6998892e7a2d8f287480b262485a82832f82783ca98f4a826575329161967570c38e56", [0xBD9FF04E, 0x3E65E96F, 0xBE06F2C1, 0xBE897283, 0xBE86F2C1, 0xBE01F33F, 0xBDEFE875, 0x3DD1EB67]),
        ("fq0p5", 64, "02020302020002010302010201020203030301010300010301000302030300000302000102000100020001010103030201020201010000010000010203020300", [0x3D540657, 0x3D540657, 0x3E1F04C2, 0x3D540657, 0x3D540657, 0xBE1F04C2, 0x3D540657, 0xBD540657]),
        ("fq0p75", 192, "020101020101000201010201020201010000010100020201010101010201010201000001000102020202010102010100010101010101020201010100010101000002000102020101010201020100000002000201010102020102010001000202010002000201010101000102020201020101010201010202010001020100010100000100010001000001010200000002010200000101010002000201000202000101000001010201000101020201000100000201010101000000020001020201", [0x3E34A48F, 0x00000000, 0x00000000, 0x3E34A48F, 0x00000000, 0x00000000, 0xBE34A48F, 0x3E34A48F]),
        ("fq1", 160, "0a0204010b020e02020d010008020d09090e06010d0c0f0e0f00020200010100010d03080e020906060c0700090a0e0c0d040f09090a01060f080509070e030f040407000502010a020a0c0300070a0102010f030d0b0c080201050e0c030f0d030b02010703070b0e000a0c0905040407040d0a0a050906090b0704040a01070109040f0a0607050c06080f060006040f0c08060c0904030a0303040a060f02", [0x3D9386CF, 0xBE22477E, 0xBDCE8989, 0xBE3FC8DA, 0x3DCE8989, 0xBE22477E, 0x3E3FC8DA, 0xBE22477E]),
        ("fq5p5", 128, "657036614f704d2c2a4774573f29695f1d7d245f306f63204e62554c844b7563a19356608951428e5e45847a2f4f6642466f718d9356846d5b926a84883974657670636f307761787a4164a2462c61567269785639673b5a80826b6963853e5b51432a9a5856815b4e817e8d6e5c5681234922937e4371665e7b514c4b817f55", [0x3C97F0B7, 0x3D9D5DE2, 0xBE6C0CD2, 0xBB2DA563, 0xBDC8C73A, 0x3D9D5DE2, 0xBDDE7BE6, 0xBE912841]),
    ];

    const C99_A8_BLK0_X_BITS: [u32; 128] = [
        0x42FE0000, 0x3F000000, 0x3FC00000, 0x40200000, 0xBF000000, 0xBFC00000, 0xC0200000, 0xC2FE0000,
        0xC1F6B13A, 0xC1E31234, 0x417A6B68, 0x4213076E, 0x4080713E, 0xC20A7082, 0xC1B43D7D, 0x41B4736D,
        0x420A63F7, 0xC0817EAD, 0xC2130CE8, 0xC179F069, 0x41E33E0F, 0x41F68B31, 0xC13EAF29, 0xC214C698,
        0xC0FF6397, 0x4203B25A, 0x41CCC319, 0xC199D89D, 0xC20F88E3, 0x3D0782EC, 0x420F9B03, 0x4199647E,
        0xC1CD2578, 0xC203929C, 0x4100BA79, 0x4214CA40, 0x413DAE4E, 0xC1F6D736, 0xC1E2E64D, 0x417AE65A,
        0x421301EC, 0x407EC792, 0xC20A7D05, 0xC1B40783, 0x41B4A954, 0x420A5766, 0xC0828C14, 0xC213125B,
        0xC179755E, 0x41E369DE, 0x41F6651B, 0xC13F2F87, 0xC214C4B9, 0xC0FE5AD6, 0x4203C230, 0x41CC91DA,
        0xC19A12A0, 0xC20F7FC8, 0x3D8782E8, 0x420FA408, 0x41992A63, 0xC1CD5698, 0xC20382B2, 0x41013EC6,
        0x4214CC08, 0x413D2DD2, 0xC1F6FD25, 0xC1E2BA5B, 0x417B613E, 0x4212FC63, 0x407CAC9A, 0xC20A8981,
        0xC1B3D180, 0x41B4DF32, 0x420A4ACD, 0xC0839976, 0xC21317C6, 0xC178FA45, 0x41E395A2, 0x41F63EF9,
        0xC13FAFDC, 0xC214C2D2, 0xC0FD5208, 0x4203D1FE, 0x41CC608F, 0xC19A4C9B, 0xC20F76A5, 0x3DCB4454,
        0x420FAD05, 0x4198F040, 0xC1CD87AD, 0xC20372C2, 0x4101C30C, 0x4214CDC9, 0x413CAD4C, 0xC1F72308,
        0xC1E28E5D, 0x417BDC16, 0x4212F6D2, 0x407A9196, 0xC20A95F6, 0xC1B39B73, 0x41B51506, 0x420A3E2D,
        0xC084A6D0, 0xC2131D29, 0xC1787F20, 0x41E3C15A, 0x41F618CA, 0xC1403027, 0xC214C0E3, 0xC0FC492C,
        0x4203E1C5, 0x41CC2F3B, 0xC19A868E, 0xC20F6D7B, 0x3E0782DA, 0x420FB5FB, 0x4198B616, 0xC1CDB8B8,
        0xC20362CB, 0x4102474B, 0x4214CF82, 0x413C2CBD, 0xC1F748DE, 0xC1E26253, 0x417C56E1, 0x4212F139,
    ];
    const C99_A8_EXPECTED: [i8; 256] = [
        127, 0, 2, 2, 0, -2, -2, -127, -31, -28, 16, 37, 4, -35, -23, 23,
        35, -4, -37, -16, 28, 31, -12, -37, -8, 33, 26, -19, -36, 0, 36, 19,
        -26, -33, 8, 37, 12, -31, -28, 16, 37, 4, -35, -23, 23, 35, -4, -37,
        -16, 28, 31, -12, -37, -8, 33, 26, -19, -36, 0, 36, 19, -26, -33, 8,
        37, 12, -31, -28, 16, 37, 4, -35, -22, 23, 35, -4, -37, -16, 28, 31,
        -12, -37, -8, 33, 26, -19, -36, 0, 36, 19, -26, -33, 8, 37, 12, -31,
        -28, 16, 37, 4, -35, -22, 23, 35, -4, -37, -16, 28, 31, -12, -37, -8,
        33, 26, -19, -36, 0, 36, 19, -26, -33, 8, 37, 12, -31, -28, 16, 37,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    const C99_A8_SCALES_U32: [u32; 2] = [0x3F800000, 0x2EAD26C5];

    #[test]
    fn c99_golden_19_vectors_and_pad_refusals_zero_bit() {
        for &(cname, rvals, q_hex, w8_ref) in &C99_GOLDEN_VECTORS {
            let code = FqCode::from_name(cname).expect("유효한 FITQ 2.0 코드");
            let words = deterministic_words_v2(code, rvals);
            let q = decode_fq_ring(code, &words, rvals)
                .unwrap_or_else(|e| panic!("{cname}/{rvals} 디코드 실패: {e}"));
            let q_ref = decode_hex_bytes(q_hex);
            assert_eq!(
                q, q_ref,
                "C99 0-비트 불일치: {cname}/{rvals}"
            );

            // 첫 8개 역양자화 FP32 값 0-ULP 비트 일치 검증
            let u = f32::from_bits(code.default_unit_bits());
            let sr = 0.1375f32;
            for i in 0..8 {
                let wf = dequant_fq_value(code, q[i], u, sr);
                assert_eq!(
                    wf.to_bits(),
                    w8_ref[i],
                    "C99 0-ULP 불일치: {cname}/{rvals} w[{i}]"
                );
            }

            // signed-i8 factored-centre 정확 등가 검증 (check_spec_20.py 동일 수식)
            let mut dot_u = 0i64;
            let mut dot_s = 0i64;
            let mut sum_a = 0i64;
            for i in 0..rvals {
                let mut av = ((i as i32 * 7 - 31) % 61) as i8;
                if av == 0 {
                    av = 1;
                }
                sum_a += av as i64;
                dot_u += q[i] as i64 * av as i64;
                let qs8 = signed_i8_q(code, q[i]);
                dot_s += qs8 as i64 * av as i64;
            }
            let exact_u = (dot_u as f64) - (code.centre() as f64) * (sum_a as f64);
            let exact_s = (dot_s as f64) - (code.centre_s8() as f64) * (sum_a as f64);
            assert!(
                (exact_u - exact_s).abs() <= 1e-9,
                "{cname}/{rvals} signed-i8 factored-centre 불일치"
            );
        }

        // Planted 1-bit corruption (fq5p5 word 0 bit 0 플립) → 반드시 불일치 감지
        {
            let (cname, rvals, q_hex, _) = C99_GOLDEN_VECTORS[13];
            assert_eq!(cname, "fq5p5");
            let code = FqCode::Fq5p5;
            let mut words = deterministic_words_v2(code, rvals);
            words[0] ^= 1;
            let q = decode_fq_ring(code, &words, rvals).unwrap();
            assert_ne!(q, decode_hex_bytes(q_hex));
        }

        // check_spec_20.py pad-bit & V=16 width 거부 케이스 전수 검증
        assert!(decode_fq_ring(FqCode::Fq0p5, &[0u32; 1], 32).is_err());
        assert!(decode_fq_ring(FqCode::Fq0p5, &[0u32; 3], 96).is_err());
        {
            let mut b = [0u32; 8];
            b[7] = 1; // fq2p5/96: n_steps=24, coarse_bits=240, wc=8, cpad=16
            assert!(decode_fq_ring(FqCode::Fq2p5, &b, 96).is_err());
        }
        {
            let mut b = [0u32; 6];
            b[5] = 1; // fq1p75/96: n_steps=24, coarse_bits=168, wc=6, cpad=24
            assert!(decode_fq_ring(FqCode::Fq1p75, &b, 96).is_err());
        }
        assert!(decode_fq_ring(FqCode::Fq5, &[0u32; 18], 112).is_err());
        // half-group fine pad 거부 (fq3/16 → n_steps=4, 16은 32 배수 아님; fq3/48 → 48%32!=0; fq3/160 → n_steps=40%8==0; fq3/144 → 144%32!=0; fq3/112 → 112%32!=0; fq3/80 → 80%32!=0)
        // n_steps % 8 == 4인 유효 32배수 링: ring_vals=16*4=64(V=4 -> n_steps=16%8==0), ring_vals=48(X), ring_vals=80(X)...
        // V=4에서 ring_vals % 32 == 0이면 n_steps = ring_vals / 4는 항상 8의 배수; V=8은 f_bits=0.
        // 그러나 fine half-group 방어 경로도 직접 단위 검증.
        assert!(validate_ring_pad(FqCode::Fq3, &[0, 0, 0x1000_0000], 4).is_err());
        assert!(validate_ring_pad(FqCode::Fq5, &[0, 0, 0x4000_0000, 0], 4).is_err());
    }

    #[test]
    fn c99_golden_a8_block128_zero_ulp() {
        let mut x = [0.0f32; 256];
        for i in 0..128 {
            x[i] = f32::from_bits(C99_A8_BLK0_X_BITS[i]);
        }
        // Block 1은 전체 0.0f32 (1e-8 zero floor 검증)
        let res = quantize_a8_blocks(&x, 128).unwrap();
        assert_eq!(res.a.as_slice(), C99_A8_EXPECTED.as_slice());
        assert_eq!(res.scale.len(), 2);
        assert_eq!(res.scale[0].to_bits(), C99_A8_SCALES_U32[0]);
        assert_eq!(res.scale[1].to_bits(), C99_A8_SCALES_U32[1]);
        let expected_sum0: i32 = C99_A8_EXPECTED[..128].iter().map(|&v| v as i32).sum();
        assert_eq!(res.sum_a, vec![expected_sum0, 0]);
    }

    #[test]
    fn abi_code_id_xor80_centre_s8_and_manifest_model_meta() {
        for (i, &code) in FqCode::ALL.iter().enumerate() {
            assert_eq!(code.code_id(), i as u32);
            assert_eq!(FqCode::from_code_id(i as u32), Some(code));
            let expected_xor = i >= 12;
            assert_eq!(code.needs_xor80(), expected_xor);
            assert_eq!(code.needs_signed_offset(), expected_xor);
            let expected_c = if expected_xor {
                code.centre() - 128.0
            } else {
                code.centre()
            };
            assert_eq!(code.centre_s8(), expected_c);
            assert_eq!(factored_centre(code), expected_c);
        }
        assert_eq!(FqCode::from_code_id(FQ2_CODE_PLAIN8), None);
        assert_eq!(FqCode::from_code_id(99), None);

        // model_type / config_sha256 헬퍼 검증
        let dir = temp_dir("model_meta");
        build_checkpoint(&dir, "2.0", |v| {
            v["meta"]["model"] = json!({
                "model_type": "qwen3_next",
                "config_sha256": "ab".repeat(32)
            });
        })
        .unwrap();
        let pack = Fitq2Pack::open(&dir).unwrap();
        assert_eq!(pack.manifest().model_type(), Some("qwen3_next"));
        assert_eq!(
            pack.manifest().config_sha256(),
            Some("ab".repeat(32).as_str())
        );
        assert!(pack.tensor("model.layers.0.self_attn.q_proj.weight").is_some());
    }
}
