//! `.basalt` 모델 팩 읽기 전용 `mmap` 로더 및 텐서 메타데이터 파서.
//!
//! 파일 레이아웃(리틀 엔디언, 64 KiB 고정 헤더 영역):
//!
//! | 위치 | 크기 | 필드 |
//! |------|------|------|
//! | 0    | 8    | 매직 `BASALTMF` |
//! | 8    | 4    | `format_version` (현재 1) |
//! | 12   | 4    | `header_size` (65536) |
//! | 16   | 4    | `tensor_count` |
//! | 20   | 4    | `table_offset` (텐서 테이블 시작, 8바이트 정렬) |
//! | 24   | 4    | `table_entry_size` (128) |
//! | 28   | 4    | 예약(0) |
//! | 32   | 8    | `data_offset` (데이터 영역 시작, 256바이트 정렬) |
//! | 40   | 8    | `flags` |
//! | 48   | 32   | `sha256` (데이터 페이로드 체크섬, 파서는 보관만) |
//! | 80   | 48   | 예약(0) |
//!
//! 텐서 디스크립터(128바이트, `table_offset`부터 연속):
//! 이름 76바이트(NUL 패딩 UTF-8), `dtype` u16, `rank` u8, 예약 u8,
//! `dims` [u64; 4], `offset` u64(파일 절대 오프셋, 256바이트 정렬),
//! `byte_len` u64.
//!
//! 모든 손상 입력은 패닉 없이 [`EngineError::InvalidPack`]으로 반환한다.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use memmap2::{Mmap, MmapOptions};

use crate::error::{EngineError, Result};

/// `.basalt` 팩 매직.
pub const MAGIC: [u8; 8] = *b"BASALTMF";
/// 현재 지원하는 포맷 버전.
pub const FORMAT_VERSION: u32 = 1;
/// 고정 헤더 영역 크기(64 KiB).
pub const HEADER_SIZE: u32 = 64 * 1024;
/// 텐서 디스크립터 테이블 기본 오프셋.
pub const TABLE_OFFSET: u32 = 128;
/// 텐서 디스크립터 1개 크기.
pub const TABLE_ENTRY_SIZE: u32 = 128;
/// 텐서 디스크립터 내 이름 필드 크기.
pub const ENTRY_NAME_BYTES: usize = 76;
/// 최대 텐서 랭크.
pub const MAX_RANK: usize = 4;
/// 텐서 데이터 정렬 단위.
pub const DATA_ALIGN: u64 = 256;
const HEADER_FIELDS_BYTES: usize = 80;

/// 텐서 원소 양자화/표현 형식.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    NvFp4,
    MxFp4,
    MxFp8,
    Bf16,
    Fp16,
    Int8,
    Fp32,
}

impl DType {
    /// 온디스크 dtype 태그 → enum.
    pub fn from_tag(tag: u16) -> Option<Self> {
        match tag {
            0 => Some(Self::NvFp4),
            1 => Some(Self::MxFp4),
            2 => Some(Self::MxFp8),
            3 => Some(Self::Bf16),
            4 => Some(Self::Fp16),
            5 => Some(Self::Int8),
            6 => Some(Self::Fp32),
            _ => None,
        }
    }

    /// enum → 온디스크 dtype 태그.
    pub fn tag(self) -> u16 {
        match self {
            Self::NvFp4 => 0,
            Self::MxFp4 => 1,
            Self::MxFp8 => 2,
            Self::Bf16 => 3,
            Self::Fp16 => 4,
            Self::Int8 => 5,
            Self::Fp32 => 6,
        }
    }

    /// 원소당 논리 비트 수(스케일 메타데이터 제외).
    pub fn bits_per_element(self) -> u32 {
        match self {
            Self::NvFp4 | Self::MxFp4 => 4,
            Self::MxFp8 | Self::Int8 => 8,
            Self::Bf16 | Self::Fp16 => 16,
            Self::Fp32 => 32,
        }
    }
}

/// `.basalt` 헤더 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasaltHeader {
    pub magic: [u8; 8],
    pub format_version: u32,
    pub header_size: u32,
    pub tensor_count: u32,
    pub table_offset: u32,
    pub table_entry_size: u32,
    pub data_offset: u64,
    pub flags: u64,
    pub sha256: [u8; 32],
}

/// 텐서 1개 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// 파일 시작 기준 절대 오프셋.
    pub offset: u64,
    pub byte_len: u64,
}

impl TensorMeta {
    /// 텐서 데이터 끝 오프셋(경계 검증 이후 안전).
    pub fn end_offset(&self) -> u64 {
        self.offset + self.byte_len
    }
}

struct Parsed {
    header: BasaltHeader,
    tensors: Vec<TensorMeta>,
}

/// 읽기 전용 `mmap` 기반 `.basalt` 팩.
#[derive(Debug)]
pub struct BasaltPack {
    mmap: Mmap,
    header: BasaltHeader,
    tensors: Vec<TensorMeta>,
    index: HashMap<String, usize>,
}

impl BasaltPack {
    /// 파일을 읽기 전용으로 `mmap`하고 헤더·텐서 테이블을 검증한다.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())
            .map_err(|e| EngineError::InvalidPack(format!("팩 파일 열기 실패: {e}")))?;
        // SAFETY: 파일을 읽기 전용으로 매핑하며, 매핑 수명은 Mmap 객체가 소유한다.
        // 외부 프로세스가 파일을 절단할 수 있는 위험은 호출자(불변 모델 팩) 전제에 따른다.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| EngineError::InvalidPack(format!("mmap 실패: {e}")))?;
        let parsed = parse_bytes(&mmap)?;
        Ok(Self::from_parsed(mmap, parsed))
    }

    fn from_parsed(mmap: Mmap, parsed: Parsed) -> Self {
        let mut index = HashMap::with_capacity(parsed.tensors.len());
        for (i, t) in parsed.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Self {
            mmap,
            header: parsed.header,
            tensors: parsed.tensors,
            index,
        }
    }

    /// 헤더 메타데이터.
    pub fn header(&self) -> &BasaltHeader {
        &self.header
    }

    /// 전체 텐서 메타데이터.
    pub fn tensors(&self) -> &[TensorMeta] {
        &self.tensors
    }

    /// 이름으로 텐서 메타데이터 조회.
    pub fn get_tensor(&self, name: &str) -> Option<&TensorMeta> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// 이름으로 텐서의 읽기 전용 바이트 슬라이스 조회.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.get_tensor(name)?;
        let start = usize::try_from(t.offset).ok()?;
        let end = usize::try_from(t.end_offset()).ok()?;
        self.mmap.get(start..end)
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

fn read_u32(buf: &[u8], off: usize) -> Result<u32> {
    let b = buf
        .get(off..off + 4)
        .ok_or_else(|| invalid("헤더가 잘려 u32를 읽을 수 없음"))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_u64(buf: &[u8], off: usize) -> Result<u64> {
    let b = buf
        .get(off..off + 8)
        .ok_or_else(|| invalid("헤더가 잘려 u64를 읽을 수 없음"))?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn parse_bytes(bytes: &[u8]) -> Result<Parsed> {
    if bytes.len() < HEADER_SIZE as usize {
        return Err(invalid(format!(
            "파일 크기 {} < 헤더 64KiB",
            bytes.len()
        )));
    }

    let magic_slice = bytes
        .get(0..8)
        .ok_or_else(|| invalid("매직 필드 누락"))?;
    let mut magic = [0u8; 8];
    magic.copy_from_slice(magic_slice);
    if magic != MAGIC {
        return Err(invalid("매직 불일치(BASALTMF 아님)"));
    }

    let format_version = read_u32(bytes, 8)?;
    if format_version != FORMAT_VERSION {
        return Err(invalid(format!(
            "지원하지 않는 포맷 버전 {format_version} (기대 {FORMAT_VERSION})"
        )));
    }
    let header_size = read_u32(bytes, 12)?;
    if header_size != HEADER_SIZE {
        return Err(invalid(format!(
            "header_size {header_size} != {HEADER_SIZE}"
        )));
    }
    let tensor_count = read_u32(bytes, 16)?;
    let table_offset = read_u32(bytes, 20)?;
    let table_entry_size = read_u32(bytes, 24)?;
    let _reserved = read_u32(bytes, 28)?;
    let data_offset = read_u64(bytes, 32)?;
    let flags = read_u64(bytes, 40)?;
    let sha_slice = bytes
        .get(48..80)
        .ok_or_else(|| invalid("sha256 필드 누락"))?;
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(sha_slice);

    if table_entry_size != TABLE_ENTRY_SIZE {
        return Err(invalid(format!(
            "table_entry_size {table_entry_size} != {TABLE_ENTRY_SIZE}"
        )));
    }
    if table_offset < HEADER_FIELDS_BYTES as u32 || table_offset >= header_size {
        return Err(invalid(format!("table_offset {table_offset} 범위 초과")));
    }
    if table_offset % 8 != 0 {
        return Err(invalid(format!("table_offset {table_offset} 정렬 위반")));
    }
    if data_offset < header_size as u64 || data_offset > bytes.len() as u64 {
        return Err(invalid(format!("data_offset {data_offset} 범위 초과")));
    }
    if data_offset % DATA_ALIGN != 0 {
        return Err(invalid(format!("data_offset {data_offset} 정렬 위반")));
    }

    let table_bytes = u64::from(tensor_count)
        .checked_mul(u64::from(table_entry_size))
        .ok_or_else(|| invalid("텐서 테이블 크기 오버플로"))?;
    let table_end = u64::from(table_offset)
        .checked_add(table_bytes)
        .ok_or_else(|| invalid("텐서 테이블 끝 오프셋 오버플로"))?;
    if table_end > u64::from(header_size) {
        return Err(invalid(format!(
            "텐서 테이블이 헤더 영역 초과({table_end} > {header_size})"
        )));
    }

    let count = usize::try_from(tensor_count)
        .map_err(|_| invalid("tensor_count 변환 오버플로"))?;
    let mut tensors = Vec::with_capacity(count);
    let mut names = HashSet::with_capacity(count);

    for i in 0..count {
        let entry_off = u64::from(table_offset)
            + u64::try_from(i)
                .map_err(|_| invalid("엔트리 인덱스 오버플로"))?
                * u64::from(table_entry_size);
        let entry_off = usize::try_from(entry_off)
            .map_err(|_| invalid("엔트리 오프셋 변환 오버플로"))?;
        let entry = bytes
            .get(entry_off..entry_off + TABLE_ENTRY_SIZE as usize)
            .ok_or_else(|| invalid(format!("텐서 엔트리 {i} 잘림")))?;

        let name_field = &entry[0..ENTRY_NAME_BYTES];
        let name_len = name_field
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(ENTRY_NAME_BYTES);
        let name = std::str::from_utf8(&name_field[..name_len])
            .map_err(|_| invalid(format!("텐서 {i} 이름 UTF-8 오류")))?
            .to_string();
        if name.is_empty() {
            return Err(invalid(format!("텐서 {i} 이름이 비어 있음")));
        }
        if !names.insert(name.clone()) {
            return Err(invalid(format!("중복 텐서 이름: {name}")));
        }

        let dtype_tag = u16::from_le_bytes([entry[76], entry[77]]);
        let dtype = DType::from_tag(dtype_tag)
            .ok_or_else(|| invalid(format!("텐서 {name}: 알 수 없는 dtype 태그 {dtype_tag}")))?;
        let rank = entry[78] as usize;
        if rank == 0 || rank > MAX_RANK {
            return Err(invalid(format!("텐서 {name}: 랭크 {rank} 범위 초과")));
        }

        let mut shape = Vec::with_capacity(rank);
        for d in 0..MAX_RANK {
            let dim = read_u64(entry, 80 + d * 8)?;
            if d < rank {
                if dim == 0 {
                    return Err(invalid(format!("텐서 {name}: 차원 {d}가 0")));
                }
                shape.push(dim);
            } else if dim != 0 {
                return Err(invalid(format!("텐서 {name}: 랭크 밖 차원 {d}가 0이 아님")));
            }
        }

        let offset = read_u64(entry, 112)?;
        let byte_len = read_u64(entry, 120)?;
        if byte_len == 0 {
            return Err(invalid(format!("텐서 {name}: byte_len이 0")));
        }
        if offset < data_offset {
            return Err(invalid(format!(
                "텐서 {name}: 오프셋 {offset} < data_offset {data_offset}"
            )));
        }
        if offset % DATA_ALIGN != 0 {
            return Err(invalid(format!("텐서 {name}: 오프셋 {offset} 정렬 위반")));
        }
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| invalid(format!("텐서 {name}: 끝 오프셋 오버플로")))?;
        if end > bytes.len() as u64 {
            return Err(invalid(format!(
                "텐서 {name}: 범위 초과(끝 {end} > 파일 크기 {})",
                bytes.len()
            )));
        }

        tensors.push(TensorMeta {
            name,
            dtype,
            shape,
            offset,
            byte_len,
        });
    }

    Ok(Parsed {
        header: BasaltHeader {
            magic,
            format_version,
            header_size,
            tensor_count,
            table_offset,
            table_entry_size,
            data_offset,
            flags,
            sha256,
        },
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    const DATA_LEN: usize = 512;

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn write_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    struct PackSpec<'a> {
        name: &'a str,
        dtype: DType,
        dims: &'a [u64],
        offset: u64,
        byte_len: u64,
    }

    fn build_pack(tensors: &[PackSpec<'_>]) -> Vec<u8> {
        let total = HEADER_SIZE as usize + DATA_LEN;
        let mut buf = vec![0u8; total];
        buf[0..8].copy_from_slice(&MAGIC);
        write_u32(&mut buf, 8, FORMAT_VERSION);
        write_u32(&mut buf, 12, HEADER_SIZE);
        write_u32(&mut buf, 16, tensors.len() as u32);
        write_u32(&mut buf, 20, TABLE_OFFSET);
        write_u32(&mut buf, 24, TABLE_ENTRY_SIZE);
        write_u64(&mut buf, 32, HEADER_SIZE as u64);
        write_u64(&mut buf, 40, 0);
        buf[48..80].copy_from_slice(&[0xAB; 32]);

        for (i, t) in tensors.iter().enumerate() {
            let off = TABLE_OFFSET as usize + i * TABLE_ENTRY_SIZE as usize;
            let name_bytes = t.name.as_bytes();
            assert!(name_bytes.len() < ENTRY_NAME_BYTES);
            buf[off..off + name_bytes.len()].copy_from_slice(name_bytes);
            buf[off + 76..off + 78].copy_from_slice(&t.dtype.tag().to_le_bytes());
            buf[off + 78] = t.dims.len() as u8;
            for (d, &dim) in t.dims.iter().enumerate() {
                write_u64(&mut buf, off + 80 + d * 8, dim);
            }
            write_u64(&mut buf, off + 112, t.offset);
            write_u64(&mut buf, off + 120, t.byte_len);
        }
        // 데이터 영역에 패턴 채우기
        let data_start = HEADER_SIZE as usize;
        for (i, b) in buf[data_start..].iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        buf
    }

    fn sample_pack() -> Vec<u8> {
        build_pack(&[
            PackSpec {
                name: "blk.0.attn_q.weight",
                dtype: DType::NvFp4,
                dims: &[128, 64],
                offset: HEADER_SIZE as u64,
                byte_len: 256,
            },
            PackSpec {
                name: "blk.0.ffn_down.weight",
                dtype: DType::Bf16,
                dims: &[32, 32],
                offset: HEADER_SIZE as u64 + 256,
                byte_len: 256,
            },
        ])
    }

    fn temp_path(tag: &str) -> std::path::PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ds_core_basalt_{tag}_{}_{}.basalt",
            std::process::id(),
            seq
        ))
    }

    #[test]
    fn parse_valid_buffer() {
        let buf = sample_pack();
        let parsed = parse_bytes(&buf).expect("정상 팩은 파싱되어야 함");
        assert_eq!(parsed.header.magic, MAGIC);
        assert_eq!(parsed.header.format_version, FORMAT_VERSION);
        assert_eq!(parsed.header.tensor_count, 2);
        assert_eq!(parsed.tensors.len(), 2);
        let t = &parsed.tensors[0];
        assert_eq!(t.name, "blk.0.attn_q.weight");
        assert_eq!(t.dtype, DType::NvFp4);
        assert_eq!(t.shape, vec![128, 64]);
        assert_eq!(t.offset, HEADER_SIZE as u64);
        assert_eq!(t.byte_len, 256);
        assert_eq!(parsed.tensors[1].dtype, DType::Bf16);
    }

    #[test]
    fn mmap_open_get_tensor_and_bytes() {
        let buf = sample_pack();
        let path = temp_path("valid");
        let mut f = File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        drop(f);

        let pack = BasaltPack::open(&path).expect("mmap 오픈 성공");
        assert_eq!(pack.len(), 2);
        assert!(!pack.is_empty());
        let t = pack.get_tensor("blk.0.ffn_down.weight").expect("조회");
        assert_eq!(t.dtype, DType::Bf16);
        assert_eq!(t.shape, vec![32, 32]);
        assert!(pack.get_tensor("missing").is_none());
        let bytes = pack.tensor_bytes("blk.0.attn_q.weight").expect("바이트");
        assert_eq!(bytes.len(), 256);
        assert_eq!(bytes[0], buf[HEADER_SIZE as usize]);
        assert!(pack.tensor_bytes("missing").is_none());
        drop(pack);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn reject_bad_magic() {
        let mut buf = sample_pack();
        buf[0] = b'X';
        assert!(matches!(parse_bytes(&buf), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_bad_version() {
        let mut buf = sample_pack();
        write_u32(&mut buf, 8, 99);
        assert!(matches!(parse_bytes(&buf), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_truncated_header() {
        let buf = vec![0u8; 1024];
        assert!(matches!(parse_bytes(&buf), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_table_out_of_header() {
        let mut buf = sample_pack();
        write_u32(&mut buf, 16, 100_000);
        assert!(matches!(parse_bytes(&buf), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_tensor_range_overflow() {
        let buf = build_pack(&[PackSpec {
            name: "bad.tensor",
            dtype: DType::Fp32,
            dims: &[4],
            offset: HEADER_SIZE as u64,
            byte_len: DATA_LEN as u64 + 1,
        }]);
        assert!(matches!(parse_bytes(&buf), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_offset_overflow() {
        let buf = build_pack(&[PackSpec {
            name: "overflow.tensor",
            dtype: DType::Int8,
            dims: &[4],
            offset: u64::MAX - 7,
            byte_len: 64,
        }]);
        assert!(matches!(parse_bytes(&buf), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_duplicate_names() {
        let buf = build_pack(&[
            PackSpec {
                name: "dup",
                dtype: DType::Fp16,
                dims: &[8],
                offset: HEADER_SIZE as u64,
                byte_len: 16,
            },
            PackSpec {
                name: "dup",
                dtype: DType::Fp16,
                dims: &[8],
                offset: HEADER_SIZE as u64 + 256,
                byte_len: 16,
            },
        ]);
        assert!(matches!(parse_bytes(&buf), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_unknown_dtype() {
        let mut buf = sample_pack();
        let off = TABLE_OFFSET as usize + 76;
        buf[off..off + 2].copy_from_slice(&99u16.to_le_bytes());
        assert!(matches!(parse_bytes(&buf), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_unaligned_tensor_offset() {
        let buf = build_pack(&[PackSpec {
            name: "unaligned",
            dtype: DType::Int8,
            dims: &[16],
            offset: HEADER_SIZE as u64 + 1,
            byte_len: 16,
        }]);
        assert!(matches!(parse_bytes(&buf), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn dtype_tags_and_bits_roundtrip() {
        let all = [
            DType::NvFp4,
            DType::MxFp4,
            DType::MxFp8,
            DType::Bf16,
            DType::Fp16,
            DType::Int8,
            DType::Fp32,
        ];
        for d in all {
            assert_eq!(DType::from_tag(d.tag()), Some(d));
            assert!(d.bits_per_element() > 0);
        }
        assert_eq!(DType::from_tag(7), None);
    }
}
