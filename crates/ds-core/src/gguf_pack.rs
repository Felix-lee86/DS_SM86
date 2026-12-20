//! GGUF v2/v3 읽기 전용 `mmap` 로더(Qwen4·Gemma4 통합용).
//!
//! 파일 레이아웃(리틀 엔디언):
//! - 헤더: 매직 `GGUF`(4B), `version` u32(2 또는 3), `tensor_count` u64,
//!   `metadata_kv_count` u64
//! - KV 메타데이터 테이블: 키 문자열, 값 타입 u32, 값(스칼라/문자열/배열)
//! - 텐서 정보 테이블: 이름 문자열, `n_dimensions` u32, `dimensions` u64[..],
//!   `ggml_type` u32, 데이터 섹션 기준 `offset` u64
//! - 텐서 데이터 섹션: 헤더 끝을 `general.alignment`(기본 32) 경계로 정렬한 위치부터
//!
//! 모든 손상 입력은 패닉 없이 [`EngineError::InvalidPack`]으로 반환한다.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::{Mmap, MmapOptions};

use crate::error::{EngineError, Result};

/// GGUF 매직 바이트.
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// 지원하는 최소 포맷 버전.
pub const MIN_VERSION: u32 = 2;
/// 지원하는 최대 포맷 버전.
pub const MAX_VERSION: u32 = 3;
/// 기본 데이터 섹션 정렬(바이트).
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// GGML 최대 텐서 차원 수.
pub const MAX_TENSOR_DIMS: u32 = 4;
/// 메타데이터 배열 중첩 최대 깊이(악성 입력 방어).
const MAX_VALUE_DEPTH: u32 = 16;
/// 정렬 상한(악성 입력 방어).
const MAX_ALIGNMENT: u64 = 1 << 24;

/// GGML 텐서 원소 표현 형식(GGUF `ggml_type` 태그).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
}

impl GgmlType {
    /// GGUF 온디스크 `ggml_type` 태그 → enum.
    pub fn from_tag(tag: u32) -> Option<Self> {
        match tag {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            16 => Some(Self::Iq2Xxs),
            17 => Some(Self::Iq2Xs),
            18 => Some(Self::Iq3Xxs),
            19 => Some(Self::Iq1S),
            20 => Some(Self::Iq4Nl),
            21 => Some(Self::Iq3S),
            22 => Some(Self::Iq2S),
            23 => Some(Self::Iq4Xs),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            27 => Some(Self::I64),
            28 => Some(Self::F64),
            29 => Some(Self::Iq1M),
            30 => Some(Self::Bf16),
            _ => None,
        }
    }

    /// enum → GGUF `ggml_type` 태그.
    pub fn tag(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
        }
    }

    /// 양자화 블록당 원소 수(비양자화 타입은 1).
    pub fn block_size(self) -> u64 {
        match self {
            Self::F32 | Self::F16 | Self::I8 | Self::I16 | Self::I32 | Self::I64
            | Self::F64 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1
            | Self::Iq4Nl => 32,
            _ => 256,
        }
    }

    /// 블록(또는 원소)당 저장 바이트 수.
    pub fn type_size(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq3Xxs => 98,
            Self::Iq1S => 50,
            Self::Iq4Nl => 18,
            Self::Iq3S => 110,
            Self::Iq2S => 82,
            Self::Iq4Xs => 136,
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 => 8,
            Self::F64 => 8,
            Self::Iq1M => 56,
            Self::Bf16 => 2,
        }
    }

    /// 사람이 읽을 수 있는 타입 이름.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
        }
    }

    /// 원소 개수로부터 저장 바이트 수 계산(블록 정렬·오버플로 검증 포함).
    pub fn byte_len(self, numel: u64) -> Option<u64> {
        let block = self.block_size();
        if numel % block != 0 {
            return None;
        }
        (numel / block).checked_mul(self.type_size())
    }
}

/// GGUF KV 메타데이터 값.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    /// 정수 계열 값을 `u64`로 조회(음수는 `None`).
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(*v as u64),
            Self::U16(v) => Some(*v as u64),
            Self::U32(v) => Some(*v as u64),
            Self::U64(v) => Some(*v),
            Self::I8(v) => u64::try_from(*v).ok(),
            Self::I16(v) => u64::try_from(*v).ok(),
            Self::I32(v) => u64::try_from(*v).ok(),
            Self::I64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// 정수 계열 값을 `i64`로 조회(범위 초과는 `None`).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I8(v) => Some(*v as i64),
            Self::I16(v) => Some(*v as i64),
            Self::I32(v) => Some(*v as i64),
            Self::I64(v) => Some(*v),
            Self::U8(v) => Some(*v as i64),
            Self::U16(v) => Some(*v as i64),
            Self::U32(v) => Some(*v as i64),
            Self::U64(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// 실수 계열 값을 `f64`로 조회.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F32(v) => Some(*v as f64),
            Self::F64(v) => Some(*v),
            _ => None,
        }
    }

    /// 문자열 값 조회.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// 불리언 값 조회.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// 배열 값 조회.
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }
}

/// GGUF 텐서 1개 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorMeta {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// 데이터 섹션 시작 기준 상대 오프셋.
    pub offset: u64,
    /// 파일 시작 기준 절대 오프셋.
    pub abs_offset: u64,
    pub byte_len: u64,
}

impl GgufTensorMeta {
    /// 텐서 요소 개수(스칼라 `dims=[]`는 1).
    pub fn numel(&self) -> u64 {
        self.dims.iter().copied().product()
    }
}

/// 읽기 전용 `mmap` 기반 GGUF v2/v3 팩 로더.
#[derive(Debug)]
pub struct GgufPack {
    mmap: Mmap,
    version: u32,
    alignment: u64,
    data_offset: u64,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<GgufTensorMeta>,
    index: HashMap<String, usize>,
}

impl GgufPack {
    /// GGUF 파일을 열고 헤더·메타데이터·텐서 테이블·경계를 검증한다.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .map_err(|e| invalid(format!("GGUF 파일 열기 실패({}): {e}", path.display())))?;
        let len = file
            .metadata()
            .map_err(|e| invalid(format!("GGUF 파일 메타 조회 실패({}): {e}", path.display())))?
            .len();
        if len < 8 {
            return Err(invalid(format!("GGUF 파일 크기 {len} < 8바이트")));
        }
        // SAFETY: 읽기 전용 매핑이며 수명은 GgufPack이 소유한다.
        // 불변 모델 파일을 전제로 하며, 외부 절단 위험은 호출자 책임이다.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| invalid(format!("GGUF mmap 실패({}): {e}", path.display())))?;
        Self::from_mmap(mmap)
    }

    fn from_mmap(mmap: Mmap) -> Result<Self> {
        let bytes: &[u8] = &mmap;
        let mut cur = Cursor::new(bytes);

        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(invalid("GGUF 매직 불일치"));
        }
        let version = cur.read_u32()?;
        if !(MIN_VERSION..=MAX_VERSION).contains(&version) {
            return Err(invalid(format!(
                "지원하지 않는 GGUF 버전 {version}(지원: {MIN_VERSION}..={MAX_VERSION})"
            )));
        }
        let tensor_count_u64 = cur.read_u64()?;
        let kv_count_u64 = cur.read_u64()?;

        let kv_count = usize::try_from(kv_count_u64)
            .map_err(|_| invalid("KV 개수가 usize 범위를 초과"))?;
        if kv_count > cur.remaining() / 12 {
            return Err(invalid(format!(
                "KV 개수 {kv_count}가 파일 남은 바이트와 불일치"
            )));
        }
        let mut metadata = HashMap::with_capacity(kv_count.min(4096));
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            if key.is_empty() {
                return Err(invalid("메타데이터 키가 비어 있음"));
            }
            let value = cur.read_value(0)?;
            metadata.insert(key, value);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(v) => {
                let a = v
                    .as_u64()
                    .ok_or_else(|| invalid("general.alignment 값이 정수가 아님"))?;
                if a == 0 || !a.is_power_of_two() || a > MAX_ALIGNMENT {
                    return Err(invalid(format!("허용되지 않는 general.alignment: {a}")));
                }
                a
            }
            None => DEFAULT_ALIGNMENT,
        };

        let tensor_count = usize::try_from(tensor_count_u64)
            .map_err(|_| invalid("텐서 개수가 usize 범위를 초과"))?;
        if tensor_count > cur.remaining() / 24 {
            return Err(invalid(format!(
                "텐서 개수 {tensor_count}가 파일 남은 바이트와 불일치"
            )));
        }
        let mut pending = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            if name.is_empty() {
                return Err(invalid("텐서 이름이 비어 있음"));
            }
            let n_dims = cur.read_u32()?;
            if n_dims > MAX_TENSOR_DIMS {
                return Err(invalid(format!(
                    "텐서 '{name}' 차원 수 {n_dims} > {MAX_TENSOR_DIMS}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let type_tag = cur.read_u32()?;
            let dtype = GgmlType::from_tag(type_tag)
                .ok_or_else(|| invalid(format!("텐서 '{name}' 미지원 ggml_type {type_tag}")))?;
            let offset = cur.read_u64()?;

            let mut numel: u64 = 1;
            for &d in &dims {
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| invalid(format!("텐서 '{name}' 요소 수 오버플로")))?;
            }
            let byte_len = dtype
                .byte_len(numel)
                .ok_or_else(|| invalid(format!("텐서 '{name}' 블록 정렬·바이트 크기 오류")))?;
            pending.push((name, dims, dtype, offset, byte_len));
        }

        let pos_u64 = u64::try_from(cur.pos)
            .map_err(|_| invalid("헤더 끝 오프셋이 u64 범위를 초과"))?;
        let rem = pos_u64 % alignment;
        let data_offset = if rem == 0 {
            pos_u64
        } else {
            pos_u64
                .checked_add(alignment - rem)
                .ok_or_else(|| invalid("데이터 섹션 오프셋 오버플로"))?
        };
        let file_len = u64::try_from(bytes.len())
            .map_err(|_| invalid("파일 크기가 u64 범위를 초과"))?;
        if data_offset > file_len {
            return Err(invalid(format!(
                "데이터 섹션 시작 {data_offset}이 파일 크기 {file_len} 초과"
            )));
        }
        let data_len = file_len - data_offset;

        let mut tensors = Vec::with_capacity(pending.len());
        let mut index = HashMap::with_capacity(pending.len());
        for (name, dims, dtype, offset, byte_len) in pending {
            let end = offset
                .checked_add(byte_len)
                .ok_or_else(|| invalid(format!("텐서 '{name}' 오프셋 오버플로")))?;
            if end > data_len {
                return Err(invalid(format!(
                    "텐서 '{name}' 범위 [{offset}, {end})가 데이터 섹션 크기 {data_len} 초과"
                )));
            }
            let abs_offset = data_offset
                .checked_add(offset)
                .ok_or_else(|| invalid(format!("텐서 '{name}' 절대 오프셋 오버플로")))?;
            if index.insert(name.clone(), tensors.len()).is_some() {
                return Err(invalid(format!("중복 텐서 이름 '{name}'")));
            }
            tensors.push(GgufTensorMeta {
                name,
                dims,
                dtype,
                offset,
                abs_offset,
                byte_len,
            });
        }

        Ok(Self {
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            index,
        })
    }

    /// GGUF 포맷 버전(2 또는 3).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// 데이터 섹션 정렬 바이트.
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// 데이터 섹션 파일 절대 오프셋.
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// 텐서 메타데이터 조회.
    pub fn get_tensor(&self, name: &str) -> Option<&GgufTensorMeta> {
        let &i = self.index.get(name)?;
        self.tensors.get(i)
    }

    /// 텐서의 읽기 전용 바이트 슬라이스 조회.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let meta = self.get_tensor(name)?;
        let start = usize::try_from(meta.abs_offset).ok()?;
        let len = usize::try_from(meta.byte_len).ok()?;
        let end = start.checked_add(len)?;
        self.mmap.get(start..end)
    }

    /// KV 메타데이터 값 조회.
    pub fn get_meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// 전체 메타데이터 맵.
    pub fn metadata(&self) -> &HashMap<String, GgufValue> {
        &self.metadata
    }

    /// 모든 텐서 메타데이터 순회.
    pub fn tensors(&self) -> impl Iterator<Item = &GgufTensorMeta> {
        self.tensors.iter()
    }

    /// 텐서 개수.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// 텐서가 없는지 여부.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidPack(msg.into())
}

/// 바이트 슬라이스 리틀 엔디언 커서.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| invalid("커서 오프셋 오버플로"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| invalid(format!("파일 끝 초과: pos={} 요청={n}", self.pos)))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| invalid("문자열 길이가 usize 범위를 초과"))?;
        if len > self.remaining() {
            return Err(invalid(format!(
                "문자열 길이 {len} > 남은 바이트 {}",
                self.remaining()
            )));
        }
        let raw = self.take(len)?;
        let s = std::str::from_utf8(raw)
            .map_err(|_| invalid("문자열이 유효한 UTF-8이 아님"))?;
        Ok(s.to_string())
    }

    fn read_value(&mut self, depth: u32) -> Result<GgufValue> {
        let tag = self.read_u32()?;
        self.read_typed_value(tag, depth)
    }

    fn read_typed_value(&mut self, tag: u32, depth: u32) -> Result<GgufValue> {
        if depth > MAX_VALUE_DEPTH {
            return Err(invalid("메타데이터 배열 중첩 깊이 초과"));
        }
        match tag {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => match self.read_u8()? {
                0 => Ok(GgufValue::Bool(false)),
                1 => Ok(GgufValue::Bool(true)),
                v => Err(invalid(format!("불리언 값 {v}이 0/1이 아님"))),
            },
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_tag = self.read_u32()?;
                let count_u64 = self.read_u64()?;
                let count = usize::try_from(count_u64)
                    .map_err(|_| invalid("배열 원소 수가 usize 범위를 초과"))?;
                let min_size = min_value_size(elem_tag)
                    .ok_or_else(|| invalid(format!("미지원 메타데이터 값 타입 {elem_tag}")))?;
                if count > self.remaining() / min_size {
                    return Err(invalid(format!(
                        "배열 원소 수 {count}가 남은 바이트 {}와 불일치",
                        self.remaining()
                    )));
                }
                let mut items = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    items.push(self.read_typed_value(elem_tag, depth + 1)?);
                }
                Ok(GgufValue::Array(items))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            _ => Err(invalid(format!("미지원 메타데이터 값 타입 {tag}"))),
        }
    }
}

/// 고정 크기 값 타입의 최소 인코딩 바이트 수(가변 길이 문자열은 8, 배열은 12).
fn min_value_size(tag: u32) -> Option<usize> {
    match tag {
        0 | 1 | 7 | 22 => Some(1),
        2 | 3 | 23 => Some(2),
        4 | 5 | 6 | 24 => Some(4),
        8 | 10 | 11 | 12 | 27 | 28 => Some(8),
        9 => Some(12),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        path: std::path::PathBuf,
    }

    impl TempFile {
        fn new(bytes: &[u8]) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "ds_core_gguf_test_{}_{}.gguf",
                std::process::id(),
                id
            ));
            std::fs::write(&path, bytes).expect("임시 GGUF 파일 작성 실패");
            Self { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    struct TensorSpec<'a> {
        name: &'a str,
        dims: &'a [u64],
        dtype: u32,
        offset: u64,
    }

    fn push_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend((s.len() as u64).to_le_bytes());
        buf.extend(s.as_bytes());
    }

    fn push_kv_string(buf: &mut Vec<u8>, key: &str, value: &str) {
        push_string(buf, key);
        buf.extend(8u32.to_le_bytes());
        push_string(buf, value);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, value: u32) {
        push_string(buf, key);
        buf.extend(4u32.to_le_bytes());
        buf.extend(value.to_le_bytes());
    }

    fn push_kv_i64(buf: &mut Vec<u8>, key: &str, value: i64) {
        push_string(buf, key);
        buf.extend(11u32.to_le_bytes());
        buf.extend(value.to_le_bytes());
    }

    fn push_kv_f32(buf: &mut Vec<u8>, key: &str, value: f32) {
        push_string(buf, key);
        buf.extend(6u32.to_le_bytes());
        buf.extend(value.to_le_bytes());
    }

    fn push_kv_bool(buf: &mut Vec<u8>, key: &str, value: bool) {
        push_string(buf, key);
        buf.extend(7u32.to_le_bytes());
        buf.push(u8::from(value));
    }

    fn push_kv_str_array(buf: &mut Vec<u8>, key: &str, items: &[&str]) {
        push_string(buf, key);
        buf.extend(9u32.to_le_bytes());
        buf.extend(8u32.to_le_bytes());
        buf.extend((items.len() as u64).to_le_bytes());
        for item in items {
            push_string(buf, item);
        }
    }

    /// 합성 GGUF 버퍼(헤더 + KV + 텐서 정보 + 32바이트 정렬 데이터 섹션) 생성.
    fn build_gguf(version: u32, specs: &[TensorSpec<'_>], data_len: usize) -> (Vec<u8>, usize) {
        let mut buf = Vec::new();
        buf.extend(GGUF_MAGIC);
        buf.extend(version.to_le_bytes());
        buf.extend((specs.len() as u64).to_le_bytes());
        buf.extend(6u64.to_le_bytes());

        push_kv_string(&mut buf, "general.architecture", "qwen4");
        push_kv_u32(&mut buf, "qwen4.block_count", 24);
        push_kv_f32(&mut buf, "test.scale", 1.5);
        push_kv_i64(&mut buf, "test.i64", -7);
        push_kv_bool(&mut buf, "test.flag", true);
        push_kv_str_array(&mut buf, "test.tokens", &["a", "b"]);

        for spec in specs {
            push_string(&mut buf, spec.name);
            buf.extend((spec.dims.len() as u32).to_le_bytes());
            for &d in spec.dims {
                buf.extend(d.to_le_bytes());
            }
            buf.extend(spec.dtype.to_le_bytes());
            buf.extend(spec.offset.to_le_bytes());
        }

        let data_offset = (buf.len() + 31) & !31;
        buf.resize(data_offset + data_len, 0);
        (buf, data_offset)
    }

    fn standard_specs() -> [TensorSpec<'static>; 2] {
        [
            TensorSpec {
                name: "token_embd.weight",
                dims: &[4, 2],
                dtype: 0,
                offset: 0,
            },
            TensorSpec {
                name: "blk.0.ffn.weight",
                dims: &[64],
                dtype: 8,
                offset: 32,
            },
        ]
    }

    fn build_valid(version: u32) -> (Vec<u8>, usize) {
        let specs = standard_specs();
        let (mut buf, data_offset) = build_gguf(version, &specs, 128);
        buf[data_offset..data_offset + 32].fill(0xAB);
        buf[data_offset + 32..data_offset + 32 + 68].fill(0xCD);
        (buf, data_offset)
    }

    fn assert_invalid_pack(bytes: &[u8]) {
        let tmp = TempFile::new(bytes);
        match GgufPack::open(&tmp.path) {
            Err(EngineError::InvalidPack(_)) => {}
            other => panic!("InvalidPack 에러를 기대했지만 {other:?}"),
        }
    }

    #[test]
    fn parses_v3_metadata_and_tensors() {
        let (buf, data_offset) = build_valid(3);
        let tmp = TempFile::new(&buf);
        let pack = GgufPack::open(&tmp.path).expect("유효 GGUF 파싱 실패");

        assert_eq!(pack.version(), 3);
        assert_eq!(pack.alignment(), 32);
        assert_eq!(pack.data_offset() as usize, data_offset);
        assert_eq!(pack.data_offset() % 32, 0);
        assert_eq!(pack.len(), 2);
        assert!(!pack.is_empty());

        assert_eq!(
            pack.get_meta("general.architecture").and_then(GgufValue::as_str),
            Some("qwen4")
        );
        assert_eq!(
            pack.get_meta("qwen4.block_count").and_then(GgufValue::as_u64),
            Some(24)
        );
        assert_eq!(
            pack.get_meta("test.i64").and_then(GgufValue::as_i64),
            Some(-7)
        );
        assert_eq!(
            pack.get_meta("test.flag").and_then(GgufValue::as_bool),
            Some(true)
        );
        let scale = pack
            .get_meta("test.scale")
            .and_then(GgufValue::as_f64)
            .expect("scale 없음");
        assert!((scale - 1.5).abs() < 1e-6);
        let tokens: Vec<&str> = pack
            .get_meta("test.tokens")
            .and_then(GgufValue::as_array)
            .expect("tokens 배열 없음")
            .iter()
            .map(|v| v.as_str().expect("문자열 아님"))
            .collect();
        assert_eq!(tokens, vec!["a", "b"]);
        assert!(pack.get_meta("missing").is_none());

        let emb = pack.get_tensor("token_embd.weight").expect("임베딩 메타 없음");
        assert_eq!(emb.dims, vec![4, 2]);
        assert_eq!(emb.dtype, GgmlType::F32);
        assert_eq!(emb.offset, 0);
        assert_eq!(emb.abs_offset as usize, data_offset);
        assert_eq!(emb.byte_len, 32);
        assert_eq!(emb.numel(), 8);

        let q = pack.get_tensor("blk.0.ffn.weight").expect("양자화 메타 없음");
        assert_eq!(q.dims, vec![64]);
        assert_eq!(q.dtype, GgmlType::Q8_0);
        assert_eq!(q.offset, 32);
        assert_eq!(q.byte_len, 68);

        let emb_bytes = pack.tensor_bytes("token_embd.weight").expect("바이트 없음");
        assert_eq!(emb_bytes.len(), 32);
        assert!(emb_bytes.iter().all(|&b| b == 0xAB));
        let q_bytes = pack.tensor_bytes("blk.0.ffn.weight").expect("바이트 없음");
        assert_eq!(q_bytes.len(), 68);
        assert!(q_bytes.iter().all(|&b| b == 0xCD));

        assert!(pack.get_tensor("missing").is_none());
        assert!(pack.tensor_bytes("missing").is_none());
    }

    #[test]
    fn parses_v2() {
        let (buf, _) = build_valid(2);
        let tmp = TempFile::new(&buf);
        let pack = GgufPack::open(&tmp.path).expect("v2 GGUF 파싱 실패");
        assert_eq!(pack.version(), 2);
        assert_eq!(pack.tensor_bytes("token_embd.weight").map(<[u8]>::len), Some(32));
    }

    #[test]
    fn rejects_corrupt_magic_and_version() {
        let (mut buf, _) = build_valid(3);
        buf[0..4].copy_from_slice(b"GGUX");
        assert_invalid_pack(&buf);

        let (buf, _) = build_valid(3);
        let mut v1 = buf.clone();
        v1[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_invalid_pack(&v1);
        let mut v4 = buf;
        v4[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert_invalid_pack(&v4);
    }

    #[test]
    fn rejects_truncated_and_overflowing_inputs() {
        let (buf, data_offset) = build_valid(3);

        // 헤더 중간 절단
        assert_invalid_pack(&buf[..16]);
        // 메타데이터 테이블 중간 절단
        assert_invalid_pack(&buf[..40]);
        // 텐서 데이터가 첫 텐서 범위보다 짧음
        let mut short_data = buf.clone();
        short_data.truncate(data_offset + 10);
        assert_invalid_pack(&short_data);

        // KV 개수를 비정상적으로 크게 위조
        let mut huge_kv = buf.clone();
        huge_kv[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_invalid_pack(&huge_kv);

        // 텐서 개수를 비정상적으로 크게 위조
        let mut huge_tensors = buf.clone();
        huge_tensors[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_invalid_pack(&huge_tensors);

        // 텐서 오프셋+크기가 데이터 섹션을 초과
        let specs = [TensorSpec {
            name: "bad.weight",
            dims: &[64],
            dtype: 8,
            offset: 96,
        }];
        let (bad, _) = build_gguf(3, &specs, 128);
        assert_invalid_pack(&bad);

        // 오프셋 덧셈 오버플로
        let specs = [TensorSpec {
            name: "overflow.weight",
            dims: &[64],
            dtype: 8,
            offset: u64::MAX - 8,
        }];
        let (bad, _) = build_gguf(3, &specs, 128);
        assert_invalid_pack(&bad);

        // 미지원 ggml_type
        let specs = [TensorSpec {
            name: "unknown.weight",
            dims: &[32],
            dtype: 999,
            offset: 0,
        }];
        let (bad, _) = build_gguf(3, &specs, 128);
        assert_invalid_pack(&bad);

        // 양자화 블록 크기 비배수
        let specs = [TensorSpec {
            name: "misaligned.weight",
            dims: &[33],
            dtype: 8,
            offset: 0,
        }];
        let (bad, _) = build_gguf(3, &specs, 128);
        assert_invalid_pack(&bad);
    }

    #[test]
    fn rejects_unknown_metadata_type_and_invalid_utf8() {
        // 알 수 없는 값 타입 태그
        let mut buf = Vec::new();
        buf.extend(GGUF_MAGIC);
        buf.extend(3u32.to_le_bytes());
        buf.extend(0u64.to_le_bytes());
        buf.extend(1u64.to_le_bytes());
        push_string(&mut buf, "k");
        buf.extend(77u32.to_le_bytes());
        assert_invalid_pack(&buf);

        // 유효하지 않은 UTF-8 문자열
        let mut buf = Vec::new();
        buf.extend(GGUF_MAGIC);
        buf.extend(3u32.to_le_bytes());
        buf.extend(0u64.to_le_bytes());
        buf.extend(1u64.to_le_bytes());
        push_string(&mut buf, "k");
        buf.extend(8u32.to_le_bytes());
        buf.extend(1u64.to_le_bytes());
        buf.push(0xFF);
        assert_invalid_pack(&buf);
    }
}
