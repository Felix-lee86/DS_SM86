//! FITQ(`.fitq`) 모델 팩 읽기 전용 로더.
//!
//! ## 컨테이너 레이아웃
//!
//! | 위치 | 크기 | 필드 |
//! |------|------|------|
//! | 0 | 4 | 매직 `FITQ` |
//! | 4 | 4 | `u32` 컨테이너 버전(1) |
//! | 8 | 8 | `u64` 헤더 길이 `H`(`16 + H`는 64바이트 배수) |
//! | 16 | `H` | canonical ASCII JSON 헤더 + `0x20` 패딩 |
//! | 16 + `H` | 나머지 | 텐서 파트 페이로드(오프셋은 페이로드 시작 기준) |
//!
//! 모든 손상 입력은 패닉 없이 [`EngineError::InvalidPack`]으로 반환한다.
//! 큰 파일(15.5 GiB+)은 `mmap`으로 열어 파트 바이트를 복사 없이 잘라 읽는다.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapOptions};
use serde_json::{Map, Value};

use crate::error::{EngineError, Result};

/// FITQ 컨테이너 매직.
pub const MAGIC: [u8; 4] = *b"FITQ";
/// 지원하는 컨테이너 버전.
pub const CONTAINER_VERSION: u32 = 1;
/// 프리픽스(매직 + 버전 + 헤더 길이) 크기.
pub const PREFIX_LEN: u64 = 16;
/// `16 + H` 정렬 단위.
pub const HEADER_ALIGN: u64 = 64;

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidPack(msg.into())
}

// ---------------------------------------------------------------------------
// SHA-256 (의존성 추가 없이 순수 Rust 구현)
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
    total: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0; 64],
            buf_len: 0,
            total: 0,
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
        self.total = self.total.wrapping_add(data.len() as u64);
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
        let bit_len = self.total.wrapping_mul(8);
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let pad_len = if self.buf_len < 56 {
            56 - self.buf_len
        } else {
            120 - self.buf_len
        };
        let total_extra = pad_len + 8;
        self.update(&pad[..pad_len]);
        // update()가 total을 갱신하므로 비트 길이는 미리 보관한 값 사용.
        let mut len_block = [0u8; 64];
        let existing = self.buf_len;
        len_block[..existing].copy_from_slice(&self.buf[..existing]);
        len_block[existing..existing + 8].copy_from_slice(&bit_len.to_be_bytes());
        self.compress(&len_block);
        let _ = total_extra;
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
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

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex_encode(&h.finalize())
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

// ---------------------------------------------------------------------------
// 코드 타입 및 메타데이터
// ---------------------------------------------------------------------------

/// FITQ 7개 코드 타입.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FitqCodeType {
    T2,
    T2p5,
    T3,
    T3p5,
    T4,
    T5,
    T6,
}

impl FitqCodeType {
    /// 코드 타입 문자열 → enum.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "t2" => Some(Self::T2),
            "t2p5" => Some(Self::T2p5),
            "t3" => Some(Self::T3),
            "t3p5" => Some(Self::T3p5),
            "t4" => Some(Self::T4),
            "t5" => Some(Self::T5),
            "t6" => Some(Self::T6),
            _ => None,
        }
    }

    /// enum → 코드 타입 문자열.
    pub fn name(self) -> &'static str {
        match self {
            Self::T2 => "t2",
            Self::T2p5 => "t2p5",
            Self::T3 => "t3",
            Self::T3p5 => "t3p5",
            Self::T4 => "t4",
            Self::T5 => "t5",
            Self::T6 => "t6",
        }
    }

    /// 상태 비트 길이 `L`.
    pub fn l(self) -> u32 {
        match self {
            Self::T3p5 => 24,
            _ => 32,
        }
    }

    /// 스텝당 비트 수 `kS`.
    pub fn k_s(self) -> u32 {
        match self {
            Self::T2 => 8,
            Self::T2p5 => 10,
            Self::T3 => 12,
            Self::T3p5 => 14,
            Self::T4 => 16,
            Self::T5 => 20,
            Self::T6 => 24,
        }
    }

    /// 스텝당 값 수 `V`.
    pub fn v(self) -> u32 {
        4
    }

    /// 중심값 `c = c256 / 256`.
    pub fn centre(self) -> f64 {
        match self {
            Self::T2 | Self::T2p5 | Self::T3 => 32347.0 / 256.0,
            Self::T3p5 => 5376.0 / 256.0,
            Self::T4 => 7296.0 / 256.0,
            Self::T5 => 29312.0 / 256.0,
            Self::T6 => 28800.0 / 256.0,
        }
    }

    /// 256값 타일 1개가 차지하는 u32 단어 수 `W`.
    pub fn words_per_tile(self) -> u32 {
        match self {
            Self::T2 => 16,
            Self::T2p5 => 20,
            Self::T3 => 24,
            Self::T3p5 => 28,
            Self::T4 => 32,
            Self::T5 => 40,
            Self::T6 => 48,
        }
    }
}

/// 저장 kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FitqKind {
    /// 회전 기저 packed 행렬(`tier` = 코드 타입 문자열).
    Packed { tier: FitqCodeType },
    /// 회전 기저 8비트 행렬.
    Plain8,
    /// 비회전 8비트 룩업 테이블.
    Int8Row,
    /// 비회전 FITQ 코드 룩업 테이블.
    PackedRow { tier: FitqCodeType },
    /// 원본 dtype 그대로 저장한 텐서.
    Exact { dtype: String },
    /// 회전용 부호 벡터.
    Signs { n: u64, block: u64 },
}

/// 페이로드 시작 기준 파트 위치.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitqPart {
    pub offset: u64,
    pub nbytes: u64,
}

/// `meta.rotation` 및 `meta.activation_route`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FitqRotation {
    pub had_block_in: Option<u64>,
    pub had_block_out: Option<u64>,
    pub rht: bool,
    pub activation_route: Option<String>,
}

/// `meta.names`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitqNames {
    pub layers: String,
    pub experts: String,
    pub embedding: String,
    pub head: String,
}

/// `meta.drafter.target` 페어링 정보.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitqDrafterTarget {
    pub model_type: String,
    pub config_sha256: String,
    pub weights_sha256: Option<String>,
}

/// `meta.drafter` 정보.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitqDrafter {
    pub target: Option<FitqDrafterTarget>,
    pub linear: Option<String>,
}

/// FITQ 헤더 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitqHeader {
    pub format: String,
    pub version: u64,
    pub snapshot: Option<String>,
    /// 타깃 파일의 `meta.model.model_type`(드래프터 파일에는 없음).
    pub model_type: Option<String>,
    /// 타깃 파일의 `meta.model.config_sha256`.
    pub config_sha256: Option<String>,
    pub weights_sha256: String,
    pub signature: Option<String>,
    pub rotation: FitqRotation,
    pub names: Option<FitqNames>,
    pub drafter: Option<FitqDrafter>,
}

/// 텐서 레코드 메타데이터.
#[derive(Debug, Clone, PartialEq)]
pub struct FitqTensorMeta {
    pub name: String,
    pub kind: FitqKind,
    pub layer: i64,
    pub role: String,
    pub shape: Vec<u64>,
    /// 파트 이름 → 페이로드 기준 오프셋/크기.
    pub parts: BTreeMap<String, FitqPart>,
    /// 주 데이터 파트의 페이로드 기준 오프셋.
    pub offset: u64,
    /// 주 데이터 파트의 크기.
    pub nbytes: u64,
    pub sha256: String,
    pub rot_in: u64,
    pub rot_out: u64,
    /// `sign_in` 레코드 이름.
    pub sign_ref: Option<String>,
    pub unit: Option<f64>,
    pub centre: Option<f64>,
    pub effort: Option<String>,
    pub l: Option<u32>,
    pub ks: Option<u32>,
    pub v: Option<u32>,
}

impl FitqTensorMeta {
    /// 지정한 파트의 레코드 메타.
    pub fn part(&self, name: &str) -> Option<FitqPart> {
        self.parts.get(name).copied()
    }

    /// 주 데이터 파트 이름.
    pub fn primary_part_name(&self) -> &'static str {
        match self.kind {
            FitqKind::Packed { .. } | FitqKind::PackedRow { .. } => "streams",
            FitqKind::Plain8 | FitqKind::Int8Row => "u8",
            FitqKind::Exact { .. } => "data",
            FitqKind::Signs { .. } => "bits",
        }
    }
}

/// 읽기 전용 `mmap` 기반 `.fitq` 팩.
#[derive(Debug)]
pub struct FitqFile {
    path: PathBuf,
    file_len: u64,
    payload_offset: u64,
    /// 패딩을 제거한 헤더 JSON 원문 바이트.
    header_json: Vec<u8>,
    header: FitqHeader,
    tensors: BTreeMap<String, FitqTensorMeta>,
    tensor_sha256: BTreeMap<String, String>,
    mmap: Mmap,
}

impl FitqFile {
    /// `.fitq` 파일을 열고 컨테이너/헤더/텐서 레코드 레이아웃을 검증한다.
    ///
    /// 페이로드 해시 검증은 [`Self::verify_tensor_sha256`],
    /// [`Self::verify_weights_sha256`], [`Self::verify_signature`]로 수행한다.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .map_err(|e| invalid(format!("FITQ 파일 열기 실패({}): {e}", path.display())))?;
        let file_len = file
            .metadata()
            .map_err(|e| invalid(format!("FITQ 메타 조회 실패({}): {e}", path.display())))?
            .len();
        if file_len < PREFIX_LEN {
            return Err(invalid(format!(
                "FITQ 파일이 프리픽스보다 짧음({}): {file_len} B",
                path.display()
            )));
        }
        // SAFETY: 읽기 전용 매핑이며 수명은 Mmap 객체가 소유한다.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| invalid(format!("FITQ mmap 실패({}): {e}", path.display())))?;
        // 거대 PLE/전문가 테이블의 무작위 4KB 조회에 커널 기본 순차 readahead(128KB)가
        // 붙으면 I/O가 ~32배 증폭된다 → MADV_RANDOM으로 끈다.
        #[cfg(unix)]
        {
            let _ = mmap.advise(memmap2::Advice::Random);
        }

        if &mmap[0..4] != MAGIC {
            return Err(invalid("FITQ 매직 불일치(필드: magic)"));
        }
        let version = u32::from_le_bytes([mmap[4], mmap[5], mmap[6], mmap[7]]);
        if version != CONTAINER_VERSION {
            return Err(invalid(format!(
                "FITQ 컨테이너 버전 불일치(필드: version): {version}"
            )));
        }
        let h = u64::from_le_bytes([
            mmap[8], mmap[9], mmap[10], mmap[11], mmap[12], mmap[13], mmap[14], mmap[15],
        ]);
        if h == 0 || (PREFIX_LEN + h) % HEADER_ALIGN != 0 {
            return Err(invalid(format!(
                "FITQ 헤더 길이 정렬 위반(필드: H): H={h}"
            )));
        }
        if h > file_len - PREFIX_LEN {
            return Err(invalid(format!(
                "FITQ 헤더 길이가 파일 범위를 초과(필드: H): H={h}, file={file_len}"
            )));
        }
        let payload_offset = PREFIX_LEN + h;
        let header_bytes = &mmap[PREFIX_LEN as usize..payload_offset as usize];
        let trimmed_len = header_bytes
            .iter()
            .rposition(|&b| b != b' ')
            .map(|i| i + 1)
            .unwrap_or(0);
        let trimmed = &header_bytes[..trimmed_len];
        if trimmed.last() != Some(&b'}') {
            return Err(invalid("FITQ 헤더가 JSON 오브젝트로 끝나지 않음(필드: header)"));
        }
        let needed_pad = (HEADER_ALIGN - ((PREFIX_LEN + trimmed_len as u64) % HEADER_ALIGN))
            % HEADER_ALIGN;
        if header_bytes.len() as u64 != trimmed_len as u64 + needed_pad {
            return Err(invalid("FITQ 헤더 패딩이 최소가 아님(필드: H)"));
        }
        let text = std::str::from_utf8(trimmed)
            .map_err(|_| invalid("FITQ 헤더가 UTF-8이 아님(필드: header)"))?;
        let root: Value = serde_json::from_str(text)
            .map_err(|e| invalid(format!("FITQ 헤더 JSON 파싱 실패(필드: header): {e}")))?;
        let root_obj = root
            .as_object()
            .ok_or_else(|| invalid("FITQ 헤더 최상위가 오브젝트가 아님(필드: header)"))?;
        for key in root_obj.keys() {
            if !matches!(key.as_str(), "format" | "meta" | "tensors" | "version") {
                return Err(invalid(format!(
                    "FITQ 최상위 키 불허(필드: {key})"
                )));
            }
        }

        let format = root_obj
            .get("format")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("FITQ 헤더 format 누락(필드: format)"))?;
        if format != "FITQ" {
            return Err(invalid(format!(
                "FITQ format 불일치(필드: format): {format}"
            )));
        }
        let header_version = root_obj
            .get("version")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("FITQ 헤더 version 누락(필드: version)"))?;
        if header_version != 1 {
            return Err(invalid(format!(
                "FITQ 헤더 version 불일치(필드: version): {header_version}"
            )));
        }

        let meta = root_obj
            .get("meta")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("FITQ meta 오브젝트 누락(필드: meta)"))?;

        let snapshot = opt_string(meta, "snapshot", "meta.snapshot")?;
        let weights_sha256 = req_string(meta, "weights_sha256", "meta.weights_sha256")?;
        if !is_lower_hex_64(&weights_sha256) {
            return Err(invalid(
                "FITQ weights_sha256 형식 오류(필드: meta.weights_sha256)",
            ));
        }
        let signature = opt_string(meta, "signature", "meta.signature")?;
        if let Some(sig) = &signature {
            if !is_lower_hex_64(sig) {
                return Err(invalid(
                    "FITQ signature 형식 오류(필드: meta.signature)",
                ));
            }
        }

        let (model_type, config_sha256) = parse_model(meta)?;
        let rotation = parse_rotation(meta)?;
        let names = parse_names(meta)?;
        let drafter = parse_drafter(meta)?;
        let tensor_sha256 = parse_tensor_sha256(meta)?;

        let tensors_obj = root_obj
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("FITQ tensors 오브젝트 누락(필드: tensors)"))?;
        if tensors_obj.is_empty() {
            return Err(invalid("FITQ tensors가 비어 있음(필드: tensors)"));
        }
        let payload_len = file_len - payload_offset;
        let mut tensors = BTreeMap::new();
        let mut max_end = 0u64;
        for (name, rec) in tensors_obj {
            let sha = tensor_sha256.get(name).ok_or_else(|| {
                invalid(format!(
                    "FITQ meta.tensor_sha256 누락(필드: meta.tensor_sha256.{name})"
                ))
            })?;
            let (meta_t, end) = parse_tensor(name, rec, sha, payload_len)?;
            if end > max_end {
                max_end = end;
            }
            tensors.insert(name.clone(), meta_t);
        }
        if tensor_sha256.len() != tensors.len() {
            return Err(invalid(
                "FITQ meta.tensor_sha256 키 집합이 tensors와 불일치(필드: meta.tensor_sha256)",
            ));
        }
        if max_end != payload_len {
            return Err(invalid(format!(
                "FITQ 페이로드 끝이 마지막 파트와 불일치(필드: parts): file={payload_len}, last={max_end}"
            )));
        }

        let header = FitqHeader {
            format: format.to_string(),
            version: header_version,
            snapshot,
            model_type,
            config_sha256,
            weights_sha256,
            signature,
            rotation,
            names,
            drafter,
        };
        Ok(Self {
            path: path.to_path_buf(),
            file_len,
            payload_offset,
            header_json: trimmed.to_vec(),
            header,
            tensors,
            tensor_sha256,
            mmap,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn payload_offset(&self) -> u64 {
        self.payload_offset
    }

    pub fn header(&self) -> &FitqHeader {
        &self.header
    }

    /// 타깃 파일이면 `meta.model.model_type`, 드래프터면 `meta.drafter.target.model_type`.
    pub fn model_type(&self) -> Option<&str> {
        self.header.model_type.as_deref().or_else(|| {
            self.header
                .drafter
                .as_ref()
                .and_then(|d| d.target.as_ref())
                .map(|t| t.model_type.as_str())
        })
    }

    /// 타깃 파일의 `meta.model.config_sha256`.
    pub fn config_sha256(&self) -> Option<&str> {
        self.header.config_sha256.as_deref()
    }

    pub fn weights_sha256(&self) -> &str {
        &self.header.weights_sha256
    }

    pub fn tensors(&self) -> &BTreeMap<String, FitqTensorMeta> {
        &self.tensors
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor(&self, name: &str) -> Option<&FitqTensorMeta> {
        self.tensors.get(name)
    }

    /// 파트 바이트를 `mmap` 슬라이스로 복사 없이 반환한다.
    pub fn part_bytes(&self, tensor: &str, part: &str) -> Result<&[u8]> {
        let meta = self
            .tensors
            .get(tensor)
            .ok_or_else(|| invalid(format!("FITQ 텐서 없음(필드: tensors.{tensor})")))?;
        let p = meta.part(part).ok_or_else(|| {
            invalid(format!("FITQ 파트 없음(필드: tensors.{tensor}.parts.{part})"))
        })?;
        let start = self
            .payload_offset
            .checked_add(p.offset)
            .ok_or_else(|| invalid("FITQ 파트 오프셋 오버플로"))? as usize;
        let len = p.nbytes as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| invalid("FITQ 파트 길이 오버플로"))?;
        self.mmap
            .get(start..end)
            .ok_or_else(|| invalid("FITQ 파트가 파일 범위를 벗어남"))
    }

    /// 텐서의 주 데이터 파트를 복사 없이 반환한다.
    pub fn primary_bytes(&self, tensor: &str) -> Result<&[u8]> {
        let meta = self
            .tensors
            .get(tensor)
            .ok_or_else(|| invalid(format!("FITQ 텐서 없음(필드: tensors.{tensor})")))?;
        self.part_bytes(tensor, meta.primary_part_name())
    }

    /// 텐서의 모든 파트를 이름 순(code-point 순)으로 복사 없이 반환한다.
    pub fn tensor_parts<'a>(&'a self, tensor: &str) -> Result<Vec<(&'a str, &'a [u8])>> {
        let meta = self
            .tensors
            .get(tensor)
            .ok_or_else(|| invalid(format!("FITQ 텐서 없음(필드: tensors.{tensor})")))?;
        let mut out = Vec::with_capacity(meta.parts.len());
        for part_name in meta.parts.keys() {
            out.push((part_name.as_str(), self.part_bytes(tensor, part_name)?));
        }
        Ok(out)
    }

    /// 텐서의 모든 파트를 이름 순으로 이어 붙여 복사본을 반환한다.
    ///
    /// 수 GiB 텐서에는 복사 없는 [`Self::part_bytes`]/[`Self::tensor_parts`]를 권장한다.
    pub fn read_tensor_bytes(&self, tensor: &str) -> Result<Vec<u8>> {
        let parts = self.tensor_parts(tensor)?;
        let total: usize = parts.iter().map(|(_, b)| b.len()).sum();
        let mut out = Vec::with_capacity(total);
        for (_, bytes) in parts {
            out.extend_from_slice(bytes);
        }
        Ok(out)
    }

    /// 텐서의 모든 파트를 스트리밍으로 해싱해 `meta.tensor_sha256`과 비교한다.
    pub fn verify_tensor_sha256(&self, tensor: &str) -> Result<()> {
        let expected = self.tensor_sha256.get(tensor).ok_or_else(|| {
            invalid(format!("FITQ 텐서 없음(필드: tensor_sha256.{tensor})"))
        })?;
        let parts = self.tensor_parts(tensor)?;
        let mut h = Sha256::new();
        for (_, bytes) in parts {
            h.update(bytes);
        }
        let actual = hex_encode(&h.finalize());
        if actual != *expected {
            return Err(invalid(format!(
                "FITQ tensor_sha256 불일치(필드: meta.tensor_sha256.{tensor}): expected={expected}, actual={actual}"
            )));
        }
        Ok(())
    }

    /// `weights_sha256`을 헤더 원문의 `tensor_sha256`/`tensors` 스팬으로 재계산해 비교한다.
    pub fn verify_weights_sha256(&self) -> Result<()> {
        let h = &self.header_json;
        let (meta_s, meta_e) = json_object_member_span(h, "meta")?
            .ok_or_else(|| invalid("FITQ 헤더 meta 스팬 누락"))?;
        let meta_slice = &h[meta_s..meta_e];
        let (ts_s, ts_e) = json_object_member_span(meta_slice, "tensor_sha256")?
            .ok_or_else(|| invalid("FITQ 헤더 tensor_sha256 스팬 누락"))?;
        let (t_s, t_e) = json_object_member_span(h, "tensors")?
            .ok_or_else(|| invalid("FITQ 헤더 tensors 스팬 누락"))?;
        let mut buf = Vec::with_capacity(24 + (ts_e - ts_s) + (t_e - t_s) + 20);
        buf.extend_from_slice(b"{\"tensor_sha256\":");
        buf.extend_from_slice(&meta_slice[ts_s..ts_e]);
        buf.extend_from_slice(b",\"tensors\":");
        buf.extend_from_slice(&h[t_s..t_e]);
        buf.push(b'}');
        let actual = sha256_hex(&buf);
        if actual != self.header.weights_sha256 {
            return Err(invalid(format!(
                "FITQ weights_sha256 불일치(필드: meta.weights_sha256): expected={}, actual={actual}",
                self.header.weights_sha256
            )));
        }
        Ok(())
    }

    /// 헤더 원문의 `meta.signature`를 제로화해 재계산 비교한다.
    pub fn verify_signature(&self) -> Result<()> {
        let expected = self
            .header
            .signature
            .as_deref()
            .ok_or_else(|| invalid("FITQ meta.signature 누락(필드: meta.signature)"))?;
        let h = &self.header_json;
        let (meta_s, meta_e) = json_object_member_span(h, "meta")?
            .ok_or_else(|| invalid("FITQ 헤더 meta 스팬 누락"))?;
        let meta_slice = &h[meta_s..meta_e];
        let (sig_s, sig_e) = json_object_member_span(meta_slice, "signature")?
            .ok_or_else(|| invalid("FITQ 헤더 signature 스팬 누락"))?;
        let abs_s = meta_s + sig_s;
        let abs_e = meta_s + sig_e;
        let value = &h[abs_s..abs_e];
        if value.len() != 66 || value[0] != b'"' || value[65] != b'"' {
            return Err(invalid("FITQ signature 값 형식 오류(필드: meta.signature)"));
        }
        let mut buf = h.clone();
        for b in &mut buf[abs_s + 1..abs_e - 1] {
            *b = b'0';
        }
        let actual = sha256_hex(&buf);
        if actual != expected {
            return Err(invalid(format!(
                "FITQ signature 불일치(필드: meta.signature): expected={expected}, actual={actual}"
            )));
        }
        Ok(())
    }
}

/// 드래프터-타깃 페어링을 검증한다.
///
/// `(model_type, config_sha256)` 일치 및 드래프터에 고정된 선택적
/// `weights_sha256` 일치를 확인한다. 불일치는 명시적 `Err`로 반환한다.
pub fn verify_drafter_pairing(target: &FitqFile, drafter: &FitqFile) -> Result<()> {
    let d = drafter
        .header
        .drafter
        .as_ref()
        .ok_or_else(|| invalid("FITQ 드래프터가 아님(필드: meta.drafter)"))?;
    let dt = d
        .target
        .as_ref()
        .ok_or_else(|| invalid("FITQ 드래프터 target 누락(필드: meta.drafter.target)"))?;
    let t_model = target.header.model_type.as_deref().ok_or_else(|| {
        invalid("FITQ 타깃 model_type 누락(필드: meta.model.model_type)")
    })?;
    let t_config = target.header.config_sha256.as_deref().ok_or_else(|| {
        invalid("FITQ 타깃 config_sha256 누락(필드: meta.model.config_sha256)")
    })?;
    if dt.model_type != t_model {
        return Err(invalid(format!(
            "FITQ 드래프터 model_type 불일치(필드: meta.drafter.target.model_type): drafter={}, target={t_model}",
            dt.model_type
        )));
    }
    if dt.config_sha256 != t_config {
        return Err(invalid(format!(
            "FITQ 드래프터 config_sha256 불일치(필드: meta.drafter.target.config_sha256): drafter={}, target={t_config}",
            dt.config_sha256
        )));
    }
    if let Some(pinned) = &dt.weights_sha256 {
        if *pinned != target.header.weights_sha256 {
            return Err(invalid(format!(
                "FITQ 드래프터 weights_sha256 불일치(필드: meta.drafter.target.weights_sha256): drafter={pinned}, target={}",
                target.header.weights_sha256
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 헤더 파싱 헬퍼
// ---------------------------------------------------------------------------

fn opt_string(obj: &Map<String, Value>, key: &str, field: &str) -> Result<Option<String>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(invalid(format!("FITQ 필드 타입 오류(필드: {field})"))),
    }
}

fn req_string(obj: &Map<String, Value>, key: &str, field: &str) -> Result<String> {
    match obj.get(key) {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(_) => Err(invalid(format!("FITQ 필드 타입 오류(필드: {field})"))),
        None => Err(invalid(format!("FITQ 필드 누락(필드: {field})"))),
    }
}

fn req_u64(obj: &Map<String, Value>, key: &str, field: &str) -> Result<u64> {
    match obj.get(key) {
        Some(Value::Number(n)) => n
            .as_u64()
            .ok_or_else(|| invalid(format!("FITQ 필드 정수 오류(필드: {field})"))),
        Some(_) => Err(invalid(format!("FITQ 필드 타입 오류(필드: {field})"))),
        None => Err(invalid(format!("FITQ 필드 누락(필드: {field})"))),
    }
}

fn req_f64(obj: &Map<String, Value>, key: &str, field: &str) -> Result<f64> {
    match obj.get(key) {
        Some(Value::Number(n)) => n
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| invalid(format!("FITQ 필드 실수 오류(필드: {field})"))),
        Some(_) => Err(invalid(format!("FITQ 필드 타입 오류(필드: {field})"))),
        None => Err(invalid(format!("FITQ 필드 누락(필드: {field})"))),
    }
}

fn parse_model(meta: &Map<String, Value>) -> Result<(Option<String>, Option<String>)> {
    match meta.get("model") {
        None | Some(Value::Null) => Ok((None, None)),
        Some(Value::Object(m)) => {
            let model_type = req_string(m, "model_type", "meta.model.model_type")?;
            let config_sha256 = req_string(m, "config_sha256", "meta.model.config_sha256")?;
            if !is_lower_hex_64(&config_sha256) {
                return Err(invalid(
                    "FITQ config_sha256 형식 오류(필드: meta.model.config_sha256)",
                ));
            }
            Ok((Some(model_type), Some(config_sha256)))
        }
        Some(_) => Err(invalid("FITQ meta.model 타입 오류(필드: meta.model)")),
    }
}

fn parse_rotation(meta: &Map<String, Value>) -> Result<FitqRotation> {
    let mut rot = FitqRotation::default();
    if let Some(Value::Object(r)) = meta.get("rotation") {
        rot.had_block_in = match r.get("had_block_in") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) => Some(
                n.as_u64()
                    .ok_or_else(|| invalid("FITQ meta.rotation.had_block_in 정수 오류"))?,
            ),
            Some(_) => return Err(invalid("FITQ meta.rotation.had_block_in 타입 오류")),
        };
        rot.had_block_out = match r.get("had_block_out") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) => Some(
                n.as_u64()
                    .ok_or_else(|| invalid("FITQ meta.rotation.had_block_out 정수 오류"))?,
            ),
            Some(_) => return Err(invalid("FITQ meta.rotation.had_block_out 타입 오류")),
        };
        rot.rht = match r.get("rht") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(invalid("FITQ meta.rotation.rht 타입 오류")),
        };
        // 일부 파일은 rotation 안에 activation_route를 둘 수도 있으므로 허용.
        if rot.activation_route.is_none() {
            rot.activation_route = opt_string(r, "activation_route", "meta.rotation.activation_route")?;
        }
    } else if let Some(other) = meta.get("rotation") {
        if !other.is_null() {
            return Err(invalid("FITQ meta.rotation 타입 오류(필드: meta.rotation)"));
        }
    }
    if rot.activation_route.is_none() {
        rot.activation_route = opt_string(meta, "activation_route", "meta.activation_route")?;
    }
    Ok(rot)
}

fn parse_names(meta: &Map<String, Value>) -> Result<Option<FitqNames>> {
    match meta.get("names") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(n)) => {
            let layers = req_string(n, "layers", "meta.names.layers")?;
            let experts = req_string(n, "experts", "meta.names.experts")?;
            let embedding = req_string(n, "embedding", "meta.names.embedding")?;
            let head = req_string(n, "head", "meta.names.head")?;
            if layers.is_empty() || experts.is_empty() || embedding.is_empty() || head.is_empty() {
                return Err(invalid("FITQ meta.names 빈 문자열(필드: meta.names)"));
            }
            Ok(Some(FitqNames {
                layers,
                experts,
                embedding,
                head,
            }))
        }
        Some(_) => Err(invalid("FITQ meta.names 타입 오류(필드: meta.names)")),
    }
}

fn parse_drafter(meta: &Map<String, Value>) -> Result<Option<FitqDrafter>> {
    let d = match meta.get("drafter") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(d)) => d,
        Some(_) => return Err(invalid("FITQ meta.drafter 타입 오류(필드: meta.drafter)")),
    };
    let target = match d.get("target") {
        None | Some(Value::Null) => None,
        Some(Value::Object(t)) => {
            let model_type = req_string(t, "model_type", "meta.drafter.target.model_type")?;
            if model_type.is_empty() {
                return Err(invalid(
                    "FITQ meta.drafter.target.model_type 빈 문자열",
                ));
            }
            let config_sha256 = req_string(t, "config_sha256", "meta.drafter.target.config_sha256")?;
            if !is_lower_hex_64(&config_sha256) {
                return Err(invalid(
                    "FITQ meta.drafter.target.config_sha256 형식 오류",
                ));
            }
            let weights_sha256 = match t.get("weights_sha256") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => {
                    if !is_lower_hex_64(s) {
                        return Err(invalid(
                            "FITQ meta.drafter.target.weights_sha256 형식 오류",
                        ));
                    }
                    Some(s.clone())
                }
                Some(_) => {
                    return Err(invalid(
                        "FITQ meta.drafter.target.weights_sha256 타입 오류",
                    ))
                }
            };
            Some(FitqDrafterTarget {
                model_type,
                config_sha256,
                weights_sha256,
            })
        }
        Some(_) => {
            return Err(invalid(
                "FITQ meta.drafter.target 타입 오류(필드: meta.drafter.target)",
            ))
        }
    };
    let linear = opt_string(d, "linear", "meta.drafter.linear")?;
    Ok(Some(FitqDrafter { target, linear }))
}

fn parse_tensor_sha256(meta: &Map<String, Value>) -> Result<BTreeMap<String, String>> {
    let obj = meta
        .get("tensor_sha256")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            invalid("FITQ meta.tensor_sha256 누락/타입 오류(필드: meta.tensor_sha256)")
        })?;
    let mut out = BTreeMap::new();
    for (name, value) in obj {
        let s = value.as_str().ok_or_else(|| {
            invalid(format!(
                "FITQ meta.tensor_sha256 값 타입 오류(필드: meta.tensor_sha256.{name})"
            ))
        })?;
        if !is_lower_hex_64(s) {
            return Err(invalid(format!(
                "FITQ meta.tensor_sha256 해시 형식 오류(필드: meta.tensor_sha256.{name})"
            )));
        }
        out.insert(name.clone(), s.to_string());
    }
    Ok(out)
}

fn is_power_of_two(v: u64) -> bool {
    v != 0 && (v & (v - 1)) == 0
}

fn parse_rotations(
    obj: &Map<String, Value>,
    name: &str,
    shape: &[u64],
) -> Result<(u64, u64, Option<String>)> {
    let rot_in = req_u64(obj, "rot_in", &format!("tensors.{name}.rot_in"))?;
    let rot_out = req_u64(obj, "rot_out", &format!("tensors.{name}.rot_out"))?;
    let sign_ref = opt_string(obj, "sign_in", &format!("tensors.{name}.sign_in"))?;
    if !is_power_of_two(rot_in) || !is_power_of_two(rot_out) {
        return Err(invalid(format!(
            "FITQ rot_in/rot_out이 2의 거듭제곱이 아님(필드: tensors.{name}.rot_in/rot_out)"
        )));
    }
    if shape.len() != 2 {
        return Err(invalid(format!(
            "FITQ 행렬 shape 랭크 오류(필드: tensors.{name}.shape)"
        )));
    }
    let (n, k) = (shape[0], shape[1]);
    if k == 0 || rot_in > k || k % rot_in != 0 {
        return Err(invalid(format!(
            "FITQ rot_in이 K를 나누지 않음(필드: tensors.{name}.rot_in)"
        )));
    }
    if n == 0 || rot_out > n || n % rot_out != 0 {
        return Err(invalid(format!(
            "FITQ rot_out이 N을 나누지 않음(필드: tensors.{name}.rot_out)"
        )));
    }
    if (rot_in > 1) != sign_ref.is_some() {
        return Err(invalid(format!(
            "FITQ sign_in이 rot_in과 불일치(필드: tensors.{name}.sign_in)"
        )));
    }
    Ok((rot_in, rot_out, sign_ref))
}

struct CodeFields {
    tier: FitqCodeType,
    effort: Option<String>,
    unit: f64,
    centre: f64,
    l: u32,
    ks: u32,
    v: u32,
}

fn parse_code_fields(obj: &Map<String, Value>, name: &str) -> Result<CodeFields> {
    let code = req_string(obj, "code", &format!("tensors.{name}.code"))?;
    let tier = FitqCodeType::from_name(&code).ok_or_else(|| {
        invalid(format!(
            "FITQ 알 수 없는 코드 타입(필드: tensors.{name}.code): {code}"
        ))
    })?;
    let effort = opt_string(obj, "effort", &format!("tensors.{name}.effort"))?;
    let unit = req_f64(obj, "unit", &format!("tensors.{name}.unit"))?;
    if !(unit.is_finite() && unit > 0.0) {
        return Err(invalid(format!(
            "FITQ unit이 유한 양수가 아님(필드: tensors.{name}.unit)"
        )));
    }
    let centre = req_f64(obj, "centre", &format!("tensors.{name}.centre"))?;
    let l = req_u64(obj, "L", &format!("tensors.{name}.L"))? as u32;
    let ks = req_u64(obj, "kS", &format!("tensors.{name}.kS"))? as u32;
    let v = req_u64(obj, "V", &format!("tensors.{name}.V"))? as u32;
    if l != tier.l() || ks != tier.k_s() || v != tier.v() {
        return Err(invalid(format!(
            "FITQ 코드 상수 불일치(필드: tensors.{name}.L/kS/V)"
        )));
    }
    if centre != tier.centre() {
        return Err(invalid(format!(
            "FITQ centre 불일치(필드: tensors.{name}.centre)"
        )));
    }
    Ok(CodeFields {
        tier,
        effort,
        unit,
        centre,
        l,
        ks,
        v,
    })
}

fn parse_tensor(
    name: &str,
    rec: &Value,
    sha: &str,
    payload_len: u64,
) -> Result<(FitqTensorMeta, u64)> {
    let obj = rec.as_object().ok_or_else(|| {
        invalid(format!(
            "FITQ 텐서 레코드 타입 오류(필드: tensors.{name})"
        ))
    })?;
    let kind_s = req_string(obj, "kind", &format!("tensors.{name}.kind"))?;
    let layer = match obj.get("layer") {
        Some(Value::Number(n)) => n
            .as_i64()
            .ok_or_else(|| invalid(format!("FITQ layer 정수 오류(필드: tensors.{name}.layer)")))?,
        Some(_) => {
            return Err(invalid(format!(
                "FITQ layer 타입 오류(필드: tensors.{name}.layer)"
            )))
        }
        None => {
            return Err(invalid(format!(
                "FITQ layer 누락(필드: tensors.{name}.layer)"
            )))
        }
    };
    let role = req_string(obj, "role", &format!("tensors.{name}.role"))?;
    let shape: Vec<u64> = obj
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid(format!("FITQ shape 누락/타입 오류(필드: tensors.{name}.shape)")))?
        .iter()
        .map(|v| {
            v.as_u64().ok_or_else(|| {
                invalid(format!("FITQ shape 원소 오류(필드: tensors.{name}.shape)"))
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let kind: FitqKind;
    let mut rot_in = 1u64;
    let mut rot_out = 1u64;
    let mut sign_ref = None;
    let mut unit = None;
    let mut centre = None;
    let mut effort = None;
    let mut l = None;
    let mut ks = None;
    let mut v = None;

    match kind_s.as_str() {
        "packed" => {
            let cf = parse_code_fields(obj, name)?;
            if shape.len() != 2
                || shape[0] == 0
                || shape[1] == 0
                || shape[0] % 16 != 0
                || shape[1] % 16 != 0
            {
                return Err(invalid(format!(
                    "FITQ packed shape 오류(필드: tensors.{name}.shape)"
                )));
            }
            let (ri, ro, sr) = parse_rotations(obj, name, &shape)?;
            rot_in = ri;
            rot_out = ro;
            sign_ref = sr;
            kind = FitqKind::Packed { tier: cf.tier };
            unit = Some(cf.unit);
            centre = Some(cf.centre);
            effort = cf.effort;
            l = Some(cf.l);
            ks = Some(cf.ks);
            v = Some(cf.v);
        }
        "plain8" => {
            if shape.len() != 2
                || shape[0] == 0
                || shape[1] == 0
                || shape[0] % 16 != 0
                || shape[1] % 16 != 0
            {
                return Err(invalid(format!(
                    "FITQ plain8 shape 오류(필드: tensors.{name}.shape)"
                )));
            }
            let (ri, ro, sr) = parse_rotations(obj, name, &shape)?;
            rot_in = ri;
            rot_out = ro;
            sign_ref = sr;
            kind = FitqKind::Plain8;
        }
        "int8row" => {
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                return Err(invalid(format!(
                    "FITQ int8row shape 오류(필드: tensors.{name}.shape)"
                )));
            }
            kind = FitqKind::Int8Row;
        }
        "packedrow" => {
            let cf = parse_code_fields(obj, name)?;
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || shape[1] % 32 != 0 {
                return Err(invalid(format!(
                    "FITQ packedrow shape 오류(필드: tensors.{name}.shape)"
                )));
            }
            kind = FitqKind::PackedRow { tier: cf.tier };
            unit = Some(cf.unit);
            centre = Some(cf.centre);
            effort = cf.effort;
            l = Some(cf.l);
            ks = Some(cf.ks);
            v = Some(cf.v);
        }
        "exact" => {
            let dtype = req_string(obj, "dtype", &format!("tensors.{name}.dtype"))?;
            kind = FitqKind::Exact { dtype };
        }
        "signs" => {
            let n = req_u64(obj, "n", &format!("tensors.{name}.n"))?;
            let block = req_u64(obj, "block", &format!("tensors.{name}.block"))?;
            if shape.len() != 1 || shape[0] != n || n == 0 || !is_power_of_two(block) || n % block != 0
            {
                return Err(invalid(format!(
                    "FITQ signs shape/n/block 오류(필드: tensors.{name})"
                )));
            }
            kind = FitqKind::Signs { n, block };
        }
        other => {
            return Err(invalid(format!(
                "FITQ 알 수 없는 kind(필드: tensors.{name}.kind): {other}"
            )));
        }
    }

    let parts_obj = obj
        .get("parts")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid(format!("FITQ parts 누락/타입 오류(필드: tensors.{name}.parts)")))?;
    if parts_obj.is_empty() {
        return Err(invalid(format!(
            "FITQ parts 비어 있음(필드: tensors.{name}.parts)"
        )));
    }
    let mut parts = BTreeMap::new();
    let mut max_end = 0u64;
    for (pname, pval) in parts_obj {
        let arr = pval.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
            invalid(format!(
                "FITQ 파트 형식 오류(필드: tensors.{name}.parts.{pname})"
            ))
        })?;
        let offset = arr[0].as_u64().ok_or_else(|| {
            invalid(format!(
                "FITQ 파트 offset 오류(필드: tensors.{name}.parts.{pname})"
            ))
        })?;
        let nbytes = arr[1].as_u64().ok_or_else(|| {
            invalid(format!(
                "FITQ 파트 nbytes 오류(필드: tensors.{name}.parts.{pname})"
            ))
        })?;
        if nbytes == 0 {
            return Err(invalid(format!(
                "FITQ 파트 크기 0(필드: tensors.{name}.parts.{pname})"
            )));
        }
        let end = offset.checked_add(nbytes).ok_or_else(|| {
            invalid(format!(
                "FITQ 파트 범위 오버플로(필드: tensors.{name}.parts.{pname})"
            ))
        })?;
        if end > payload_len {
            return Err(invalid(format!(
                "FITQ 파트가 페이로드 범위 초과(필드: tensors.{name}.parts.{pname})"
            )));
        }
        if end > max_end {
            max_end = end;
        }
        parts.insert(pname.clone(), FitqPart { offset, nbytes });
    }
    let primary = match &kind {
        FitqKind::Packed { .. } | FitqKind::PackedRow { .. } => "streams",
        FitqKind::Plain8 | FitqKind::Int8Row => "u8",
        FitqKind::Exact { .. } => "data",
        FitqKind::Signs { .. } => "bits",
    };
    let primary_part = *parts.get(primary).ok_or_else(|| {
        invalid(format!(
            "FITQ 주 파트 누락(필드: tensors.{name}.parts.{primary})"
        ))
    })?;

    Ok((
        FitqTensorMeta {
            name: name.to_string(),
            kind,
            layer,
            role,
            shape,
            parts,
            offset: primary_part.offset,
            nbytes: primary_part.nbytes,
            sha256: sha.to_string(),
            rot_in,
            rot_out,
            sign_ref,
            unit,
            centre,
            effort,
            l,
            ks,
            v,
        },
        max_end,
    ))
}

// ---------------------------------------------------------------------------
// 헤더 원문 JSON 스팬 스캐너 (weights_sha256 / signature 검증용)
// ---------------------------------------------------------------------------

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\n' | b'\r' | b'\t') {
        i += 1;
    }
    i
}

fn skip_json_string(b: &[u8], mut i: usize) -> Result<usize> {
    if b.get(i) != Some(&b'"') {
        return Err(invalid("FITQ 헤더 JSON 문자열 시작 오류"));
    }
    i += 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'"' => return Ok(i + 1),
            _ => i += 1,
        }
    }
    Err(invalid("FITQ 헤더 JSON 문자열 종료 누락"))
}

fn skip_json_value(b: &[u8], i: usize) -> Result<usize> {
    let i = skip_ws(b, i);
    match b.get(i) {
        Some(b'"') => skip_json_string(b, i),
        Some(b'{') | Some(b'[') => {
            let mut depth = 0i32;
            let mut p = i;
            while p < b.len() {
                match b[p] {
                    b'"' => {
                        p = skip_json_string(b, p)?;
                        continue;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        p += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        p += 1;
                        if depth == 0 {
                            return Ok(p);
                        }
                    }
                    _ => p += 1,
                }
            }
            Err(invalid("FITQ 헤더 JSON 중첩 값 종료 누락"))
        }
        Some(_) => {
            let start = i;
            let mut p = i;
            while p < b.len()
                && !matches!(b[p], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                p += 1;
            }
            if p == start {
                Err(invalid("FITQ 헤더 JSON 원시 값 파싱 실패"))
            } else {
                Ok(p)
            }
        }
        None => Err(invalid("FITQ 헤더 JSON 값 누락")),
    }
}

/// `b`가 오브젝트일 때 멤버 `key` 값의 바이트 스팬을 반환한다.
fn json_object_member_span(b: &[u8], key: &str) -> Result<Option<(usize, usize)>> {
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'{') {
        return Err(invalid("FITQ 헤더 JSON 오브젝트 시작 오류"));
    }
    i += 1;
    loop {
        i = skip_ws(b, i);
        match b.get(i) {
            Some(b'}') => return Ok(None),
            Some(b'"') => {}
            _ => return Err(invalid("FITQ 헤더 JSON 멤버 키 오류")),
        }
        let ks = i;
        let ke = skip_json_string(b, i)?;
        let k: String = serde_json::from_slice(&b[ks..ke])
            .map_err(|_| invalid("FITQ 헤더 JSON 멤버 키 디코드 실패"))?;
        i = skip_ws(b, ke);
        if b.get(i) != Some(&b':') {
            return Err(invalid("FITQ 헤더 JSON 콜론 누락"));
        }
        i = skip_ws(b, i + 1);
        let vs = i;
        let ve = skip_json_value(b, i)?;
        if k == key {
            return Ok(Some((vs, ve)));
        }
        i = skip_ws(b, ve);
        match b.get(i) {
            Some(b',') => i += 1,
            Some(b'}') => return Ok(None),
            _ => return Err(invalid("FITQ 헤더 JSON 멤버 구분자 오류")),
        }
    }
}

// ---------------------------------------------------------------------------
// 테스트
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn hex32(c: char) -> String {
        c.to_string().repeat(64)
    }

    fn temp_path(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "ds86_fitq_test_{}_{}_{tag}.fitq",
            std::process::id(),
            ns
        ))
    }

    /// 테스트용 FITQ 파일 생성(해시/서명 포함).
    fn build_fitq(
        meta_extra: Value,
        tensors: Value,
        payload: &[u8],
    ) -> Vec<u8> {
        let tensors_obj = tensors.as_object().expect("tensors object");
        let mut tensor_sha = Map::new();
        for (name, rec) in tensors_obj {
            let parts = rec
                .get("parts")
                .and_then(Value::as_object)
                .expect("parts object");
            let mut names: Vec<&String> = parts.keys().collect();
            names.sort();
            let mut h = Sha256::new();
            for pname in names {
                let arr = parts[pname].as_array().unwrap();
                let off = arr[0].as_u64().unwrap() as usize;
                let len = arr[1].as_u64().unwrap() as usize;
                h.update(&payload[off..off + len]);
            }
            tensor_sha.insert(name.clone(), Value::String(hex_encode(&h.finalize())));
        }
        let tensors_text = serde_json::to_string(&tensors).unwrap();
        let mut meta = meta_extra.as_object().expect("meta object").clone();
        meta.insert("snapshot".into(), Value::String("1.0".into()));
        meta.insert("tensor_sha256".into(), Value::Object(tensor_sha));
        meta.insert("weights_sha256".into(), Value::String(hex32('0')));
        meta.insert("signature".into(), Value::String(hex32('0')));
        let meta_text = serde_json::to_string(&Value::Object(meta)).unwrap();
        let mut header = format!(
            "{{\"format\":\"FITQ\",\"meta\":{meta_text},\"tensors\":{tensors_text},\"version\":1}}"
        );

        // weights_sha256 스팬 추출 후 치환.
        let hb = header.as_bytes();
        let (ms, me) = json_object_member_span(hb, "meta").unwrap().unwrap();
        let meta_slice = &hb[ms..me];
        let (ts, te) = json_object_member_span(meta_slice, "tensor_sha256")
            .unwrap()
            .unwrap();
        let (t_s, t_e) = json_object_member_span(hb, "tensors").unwrap().unwrap();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"{\"tensor_sha256\":");
        buf.extend_from_slice(&meta_slice[ts..te]);
        buf.extend_from_slice(b",\"tensors\":");
        buf.extend_from_slice(&hb[t_s..t_e]);
        buf.push(b'}');
        let weights_sha = sha256_hex(&buf);
        let (ws, we) = {
            let hb = header.as_bytes();
            let (ms, me) = json_object_member_span(hb, "meta").unwrap().unwrap();
            let m = &hb[ms..me];
            let (a, b) = json_object_member_span(m, "weights_sha256").unwrap().unwrap();
            (ms + a, ms + b)
        };
        header.replace_range(ws..we, &format!("\"{weights_sha}\""));

        // signature = 헤더 원문에서 signature 64hex를 0으로 치환한 해시.
        let sig = sha256_hex(header.as_bytes());
        let (ss, se) = {
            let hb = header.as_bytes();
            let (ms, me) = json_object_member_span(hb, "meta").unwrap().unwrap();
            let m = &hb[ms..me];
            let (a, b) = json_object_member_span(m, "signature").unwrap().unwrap();
            (ms + a, ms + b)
        };
        header.replace_range(ss..se, &format!("\"{sig}\""));

        let mut header_bytes = header.into_bytes();
        while (PREFIX_LEN + header_bytes.len() as u64) % HEADER_ALIGN != 0 {
            header_bytes.push(b' ');
        }
        let h = header_bytes.len() as u64;
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(payload);
        out
    }

    fn sample_tensors() -> (Value, Vec<u8>) {
        // "a.weight" plain8 [16,16]: u8 256B + s_row 32B, "z.signs": bits 4B.
        let payload = vec![0xA5u8; 292];
        let tensors = serde_json::json!({
            "a.weight": {
                "kind": "plain8",
                "layer": -1,
                "parts": {"s_row": [256, 32], "u8": [0, 256]},
                "role": "drafter",
                "rot_in": 1,
                "rot_out": 1,
                "shape": [16, 16],
                "sign_in": null
            },
            "z.signs": {
                "block": 16,
                "kind": "signs",
                "layer": -1,
                "n": 16,
                "parts": {"bits": [288, 4]},
                "role": "signs",
                "shape": [16]
            }
        });
        (tensors, payload)
    }

    fn sample_meta_target() -> Value {
        serde_json::json!({
            "activation_route": "a8",
            "model": {
                "config_sha256": hex32('0').replace('0', "a"),
                "model_type": "muse_glimmer"
            },
            "names": {
                "embedding": "embed_tokens.weight",
                "experts": "mlp.experts",
                "head": "lm_head.weight",
                "layers": "layers."
            },
            "rotation": {"had_block_in": null, "had_block_out": 128, "rht": true}
        })
    }

    fn sample_meta_drafter(config: &str) -> Value {
        serde_json::json!({
            "drafter": {
                "linear": "t4",
                "target": {
                    "config_sha256": config,
                    "model_type": "muse_glimmer"
                }
            },
            "names": {
                "embedding": "embed_tokens.weight",
                "experts": "mlp.experts",
                "head": "lm_head.weight",
                "layers": "layers."
            },
            "rotation": {"had_block_in": null, "had_block_out": null, "rht": true}
        })
    }

    fn write_temp(tag: &str, bytes: &[u8]) -> PathBuf {
        let p = temp_path(tag);
        fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn fitq_sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 스트리밍 분할 입력도 동일해야 한다.
        let mut h = Sha256::new();
        h.update(b"a");
        h.update(b"bc");
        assert_eq!(
            hex_encode(&h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn fitq_parse_synthetic_and_verify() {
        let (tensors, payload) = sample_tensors();
        let meta = sample_meta_target();
        let bytes = build_fitq(meta, tensors, &payload);
        let path = write_temp("parse", &bytes);
        let f = FitqFile::open(&path).unwrap();
        assert_eq!(f.header().format, "FITQ");
        assert_eq!(f.header().version, 1);
        assert_eq!(f.header().snapshot.as_deref(), Some("1.0"));
        assert_eq!(f.header().model_type.as_deref(), Some("muse_glimmer"));
        assert_eq!(
            f.header().config_sha256.as_deref(),
            Some(hex32('a').as_str())
        );
        assert_eq!(f.header().rotation.had_block_out, Some(128));
        assert_eq!(f.header().rotation.rht, true);
        assert_eq!(f.header().rotation.activation_route.as_deref(), Some("a8"));
        assert_eq!(f.tensor_count(), 2);
        let t = f.tensor("a.weight").unwrap();
        assert_eq!(t.kind, FitqKind::Plain8);
        assert_eq!(t.shape, vec![16, 16]);
        assert_eq!(t.part("u8").unwrap(), FitqPart { offset: 0, nbytes: 256 });
        assert_eq!(f.primary_bytes("a.weight").unwrap(), &payload[0..256]);
        assert_eq!(f.part_bytes("a.weight", "s_row").unwrap(), &payload[256..288]);
        assert_eq!(f.read_tensor_bytes("a.weight").unwrap().len(), 288);
        assert_eq!(f.read_tensor_bytes("z.signs").unwrap(), &payload[288..292]);
        f.verify_tensor_sha256("a.weight").unwrap();
        f.verify_tensor_sha256("z.signs").unwrap();
        f.verify_weights_sha256().unwrap();
        f.verify_signature().unwrap();
        let _ = fs::remove_file(path);
    }

    #[test]
    fn fitq_rejects_bad_magic_and_alignment() {
        let (tensors, payload) = sample_tensors();
        let bytes = build_fitq(sample_meta_target(), tensors, &payload);
        let mut bad = bytes.clone();
        bad[0] = b'X';
        let p = write_temp("badmagic", &bad);
        assert!(matches!(
            FitqFile::open(&p),
            Err(EngineError::InvalidPack(_))
        ));
        let _ = fs::remove_file(p);

        let mut bad = bytes.clone();
        let h = u64::from_le_bytes(bad[8..16].try_into().unwrap());
        bad[8..16].copy_from_slice(&(h + 1).to_le_bytes());
        let p = write_temp("badalign", &bad);
        assert!(FitqFile::open(&p).is_err());
        let _ = fs::remove_file(p);
    }

    #[test]
    fn fitq_verify_rejects_tampered_payload_and_header() {
        let (tensors, payload) = sample_tensors();
        let bytes = build_fitq(sample_meta_target(), tensors.clone(), &payload);
        // 페이로드 바이트 변조는 tensor_sha256 검증에서 잡혀야 한다.
        let mut mutated = bytes.clone();
        let h_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        mutated[PREFIX_LEN as usize + h_len + 10] ^= 0xFF;
        let path = write_temp("tamper", &mutated);
        let f = FitqFile::open(&path).unwrap();
        assert!(f.verify_tensor_sha256("a.weight").is_err());
        let _ = fs::remove_file(path);

        // 헤더 텐서 레코드 변조 시 weights_sha256 불일치.
        let mut hdr = bytes.clone();
        let pos = hdr
            .windows(8)
            .position(|w| w == b"\"layer\":")
            .unwrap();
        // "-1" -> "-2"로 동일 길이 변조.
        hdr[pos + 8] = b'-';
        hdr[pos + 9] = b'2';
        let p = write_temp("tamperhdr", &hdr);
        let f = FitqFile::open(&p).unwrap();
        assert!(f.verify_weights_sha256().is_err());
        assert!(f.verify_signature().is_err());
        let _ = fs::remove_file(p);
    }

    #[test]
    fn fitq_drafter_pairing_success_and_mismatch() {
        let (tensors, payload) = sample_tensors();
        let target = build_fitq(sample_meta_target(), tensors.clone(), &payload);
        let ok_drafter = build_fitq(
            sample_meta_drafter(&hex32('a')),
            tensors.clone(),
            &payload,
        );
        let bad_drafter = build_fitq(
            sample_meta_drafter(&hex32('b')),
            tensors,
            &payload,
        );
        let tp = write_temp("target", &target);
        let op = write_temp("drafter_ok", &ok_drafter);
        let bp = write_temp("drafter_bad", &bad_drafter);
        let t = FitqFile::open(&tp).unwrap();
        let d_ok = FitqFile::open(&op).unwrap();
        let d_bad = FitqFile::open(&bp).unwrap();
        assert_eq!(d_ok.model_type(), Some("muse_glimmer"));
        verify_drafter_pairing(&t, &d_ok).unwrap();
        let err = verify_drafter_pairing(&t, &d_bad).unwrap_err();
        match err {
            EngineError::InvalidPack(msg) => {
                assert!(msg.contains("meta.drafter.target.config_sha256"), "{msg}");
            }
            other => panic!("예상치 못한 에러: {other}"),
        }
        // 타깃 파일을 드래프터로, 드래프터를 타깃으로 쓰면 실패.
        assert!(verify_drafter_pairing(&d_ok, &t).is_err());
        for p in [tp, op, bp] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn fitq_real_files_parse_and_pair_when_present() {
        let base = Path::new("/projects/models/fitq");
        let target_path = base.join("Muse-Glimmer-1.5-30B-FITQ-t4/model.fitq");
        if !target_path.exists() {
            return;
        }
        let target = FitqFile::open(&target_path).unwrap();
        assert_eq!(target.header().version, 1);
        assert_eq!(target.header().model_type.as_deref(), Some("muse_glimmer"));
        assert_eq!(
            target.header().config_sha256.as_deref(),
            Some("31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e")
        );
        assert_eq!(target.header().rotation.had_block_out, Some(128));
        assert_eq!(target.header().rotation.rht, true);
        assert_eq!(
            target.header().rotation.activation_route.as_deref(),
            Some("a8")
        );
        assert_eq!(target.tensor_count(), 836);
        assert_eq!(target.header().names.as_ref().unwrap().layers, "model.language_model.layers.");
        target.verify_weights_sha256().unwrap();
        target.verify_signature().unwrap();
        target.verify_tensor_sha256("HEAD.in.lm_head").unwrap();
        assert_eq!(target.read_tensor_bytes("HEAD.in.lm_head").unwrap().len(), 832);

        for rel in [
            "Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2/drafter.fitq",
            "Muse-Glimmer-1.5-30B-DFlash2-FITQ-t4/drafter.fitq",
        ] {
            let dp = base.join(rel);
            let d = FitqFile::open(&dp).unwrap();
            assert_eq!(d.tensor_count(), 117);
            assert_eq!(
                d.header()
                    .drafter
                    .as_ref()
                    .and_then(|x| x.target.as_ref())
                    .map(|t| t.model_type.as_str()),
                Some("muse_glimmer")
            );
            verify_drafter_pairing(&target, &d).unwrap();
            d.verify_weights_sha256().unwrap();
            d.verify_signature().unwrap();
            d.verify_tensor_sha256("DRAFT.in.fc").unwrap();
        }

        // 실물 타깃 헤더의 config_sha256만 다른 값으로 바꾼 희소 임시 파일로 불일치 실패 확인.
        // 16GB 전체를 읽지 않기 위해 프리픽스+헤더만 직접 읽는다.
        use std::io::{Read, Seek, SeekFrom};
        let mut tf = File::open(&target_path).unwrap();
        let mut prefix = [0u8; 16];
        tf.read_exact(&mut prefix).unwrap();
        let h = u64::from_le_bytes(prefix[8..16].try_into().unwrap());
        tf.seek(SeekFrom::Start(16)).unwrap();
        let mut header = vec![0u8; h as usize];
        tf.read_exact(&mut header).unwrap();
        let old_cfg = b"31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e";
        let new_cfg = b"0000000000000000000000000000000000000000000000000000000000000000";
        let pos = header
            .windows(old_cfg.len())
            .position(|w| w == old_cfg)
            .expect("target config_sha256 위치");
        header[pos..pos + 64].copy_from_slice(new_cfg);
        let bad_path = temp_path("real_mismatch");
        {
            let mut out = File::create(&bad_path).unwrap();
            use std::io::Write;
            out.write_all(&prefix).unwrap();
            out.write_all(&header).unwrap();
            // 나머지 페이로드는 희소 영역으로 크기만 맞춘다.
            let total = tf.metadata().unwrap().len();
            out.set_len(total).unwrap();
        }
        let bad_target = FitqFile::open(&bad_path).unwrap();
        let d_t2 = FitqFile::open(
            base.join("Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2/drafter.fitq"),
        )
        .unwrap();
        let err = verify_drafter_pairing(&bad_target, &d_t2).unwrap_err();
        match err {
            EngineError::InvalidPack(msg) => {
                assert!(msg.contains("meta.drafter.target.config_sha256"), "{msg}");
            }
            other => panic!("예상치 못한 에러: {other}"),
        }
        let _ = fs::remove_file(bad_path);
    }
}
