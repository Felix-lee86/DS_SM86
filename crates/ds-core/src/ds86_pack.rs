//! 자체 `.ds86`(`DS86PACK`) 모델 팩 스트리밍 라이터와 읽기 전용 `mmap` 리더.
//!
//! 레이어 단위 스트리밍 변환기(`ds-pack`)가 대형 모델(100B급)을 한 번에 메모리에
//! 올리지 않고 텐서를 하나씩 기록할 수 있도록, 텐서 테이블과 체크섬을 데이터 뒤
//! 푸터에 배치한다. 리더는 `mmap`으로 파일을 열고 텐서 이름 → 인덱스 해시맵으로
//! O(1) 조회한다.
//!
//! 파일 레이아웃(리틀 엔디언, 모든 경계 64바이트 정렬):
//!
//! | 위치 | 크기 | 필드 |
//! |------|------|------|
//! | 0    | 64   | 고정 헤더(매직 `DS86PACK`, 포맷 버전, 메타·데이터 오프셋) |
//! | 64   | 가변 | UTF-8 JSON 확장 메타데이터(모델명·양자화·W8A8 채널 스케일 오프셋 등) |
//! | `data_offset` | 가변 | 64B 정렬 텐서 데이터 영역(텐서마다 64B 정렬 패딩) |
//! | `table_offset` | 가변 | 텐서 디스크립터 테이블(엔트리 128B) |
//! | EOF-64 | 64  | 푸터(매직 `DS86END!`, 테이블 위치·개수, 데이터 CRC32) |
//!
//! 모든 손상 입력은 패닉 없이 [`EngineError::InvalidPack`]으로 반환한다.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use memmap2::{Mmap, MmapOptions};
use serde_json::Value;

use crate::basalt_pack::{DType, TensorMeta};
use crate::error::{EngineError, Result};

/// `.ds86` 팩 매직.
pub const MAGIC: [u8; 8] = *b"DS86PACK";
/// `.ds86` 푸터 매직.
pub const FOOTER_MAGIC: [u8; 8] = *b"DS86END!";
/// 현재 지원하는 포맷 버전.
pub const FORMAT_VERSION: u32 = 1;
/// 고정 헤더 크기.
pub const HEADER_SIZE: usize = 64;
/// 고정 푸터 크기.
pub const FOOTER_SIZE: usize = 64;
/// 텐서 데이터·메타·테이블 정렬 단위.
pub const DATA_ALIGN: u64 = 64;
/// 텐서 디스크립터 1개 크기.
pub const TABLE_ENTRY_SIZE: usize = 128;
/// 텐서 디스크립터 내 이름 필드 크기.
pub const ENTRY_NAME_BYTES: usize = 76;
/// 최대 텐서 랭크.
pub const MAX_RANK: usize = 4;
const METADATA_OFFSET: u64 = HEADER_SIZE as u64;

/// `.ds86` 헤더+푸터 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ds86PackHeader {
    pub magic: [u8; 8],
    pub format_version: u32,
    pub header_size: u32,
    pub metadata_offset: u64,
    pub metadata_len: u64,
    pub data_offset: u64,
    pub table_offset: u64,
    pub table_len: u64,
    pub tensor_count: u64,
    pub checksum: u32,
    pub data_len: u64,
}

/// `.ds86` 팩 스트리밍 라이터.
///
/// [`Ds86PackWriter::create`]로 헤더·JSON 메타데이터를 먼저 기록한 뒤,
/// [`Ds86PackWriter::write_tensor`]로 레이어 텐서를 하나씩 순차 기록하고
/// 마지막에 [`Ds86PackWriter::finish`]로 테이블·푸터를 닫는다.
/// 텐서 데이터는 대형 모델에서도 메모리에 누적하지 않고 즉시 스트림에 기록된다.
pub struct Ds86PackWriter {
    out: BufWriter<File>,
    pos: u64,
    crc: Crc32,
    data_offset: u64,
    entries: Vec<TensorMeta>,
    names: HashSet<String>,
}

impl Ds86PackWriter {
    /// 새 `.ds86` 파일을 생성하고 헤더와 JSON 확장 메타데이터를 기록한다.
    ///
    /// `metadata`는 JSON 객체여야 하며 모델명, 양자화 정보, 사전 계산된 W8A8
    /// 채널 스케일 오프셋 등 확장 정보를 담는다.
    pub fn create(path: impl AsRef<Path>, metadata: Value) -> Result<Self> {
        if !metadata.is_object() {
            return Err(EngineError::InvalidConfig(
                ".ds86 확장 메타데이터는 JSON 객체여야 함".into(),
            ));
        }
        let metadata_bytes = serde_json::to_vec(&metadata)
            .map_err(|e| EngineError::InvalidConfig(format!("메타데이터 직렬화 실패: {e}")))?;
        let metadata_len = u64::try_from(metadata_bytes.len())
            .map_err(|_| EngineError::InvalidConfig("메타데이터 크기 오버플로".into()))?;
        let meta_end = METADATA_OFFSET
            .checked_add(metadata_len)
            .ok_or_else(|| EngineError::InvalidConfig("메타데이터 끝 오프셋 오버플로".into()))?;
        let data_offset = align_up(meta_end, DATA_ALIGN)
            .ok_or_else(|| EngineError::InvalidConfig("데이터 오프셋 정렬 오버플로".into()))?;

        let file = File::create(path.as_ref())
            .map_err(|e| EngineError::InvalidPack(format!("팩 파일 생성 실패: {e}")))?;
        let mut out = BufWriter::new(file);

        let mut header = [0u8; HEADER_SIZE];
        header[0..8].copy_from_slice(&MAGIC);
        put_u32(&mut header, 8, FORMAT_VERSION);
        put_u32(&mut header, 12, HEADER_SIZE as u32);
        put_u64(&mut header, 16, METADATA_OFFSET);
        put_u64(&mut header, 24, metadata_len);
        put_u64(&mut header, 32, data_offset);
        put_u64(&mut header, 40, 0);

        write_all(&mut out, &header)?;
        write_all(&mut out, &metadata_bytes)?;
        let pad = usize::try_from(data_offset - meta_end)
            .map_err(|_| EngineError::InvalidConfig("메타데이터 패딩 오버플로".into()))?;
        write_zeros(&mut out, pad)?;
        out.flush()
            .map_err(|e| EngineError::InvalidPack(format!("헤더 flush 실패: {e}")))?;

        Ok(Self {
            out,
            pos: data_offset,
            crc: Crc32::new(),
            data_offset,
            entries: Vec::new(),
            names: HashSet::new(),
        })
    }

    /// 텐서 1개를 스트리밍으로 기록하고 64B 정렬된 절대 오프셋을 반환한다.
    ///
    /// 호출 전에 필요한 패딩(0바이트)과 텐서 데이터는 즉시 파일로 흘러간다.
    pub fn write_tensor(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[u64],
        data: &[u8],
    ) -> Result<u64> {
        validate_tensor_fields(name, shape, data.len() as u64)?;
        if !self.names.insert(name.to_string()) {
            return Err(EngineError::InvalidConfig(format!(
                "중복 텐서 이름: {name}"
            )));
        }

        let offset = align_up(self.pos, DATA_ALIGN)
            .ok_or_else(|| EngineError::InvalidPack("텐서 오프셋 정렬 오버플로".into()))?;
        let pad = usize::try_from(offset - self.pos)
            .map_err(|_| EngineError::InvalidPack("텐서 패딩 변환 오버플로".into()))?;
        if pad > 0 {
            let zeros = [0u8; DATA_ALIGN as usize];
            self.write_data(&zeros[..pad])?;
        }
        self.write_data(data)?;

        let byte_len = u64::try_from(data.len())
            .map_err(|_| EngineError::InvalidPack("텐서 크기 변환 오버플로".into()))?;
        self.entries.push(TensorMeta {
            name: name.to_string(),
            dtype,
            shape: shape.to_vec(),
            offset,
            byte_len,
        });
        Ok(offset)
    }

    /// 남은 패딩·텐서 테이블·푸터(체크섬 포함)를 기록하고 파일을 닫는다.
    pub fn finish(mut self) -> Result<()> {
        let table_offset = align_up(self.pos, DATA_ALIGN)
            .ok_or_else(|| EngineError::InvalidPack("테이블 오프셋 정렬 오버플로".into()))?;
        let pad = usize::try_from(table_offset - self.pos)
            .map_err(|_| EngineError::InvalidPack("테이블 패딩 변환 오버플로".into()))?;
        if pad > 0 {
            let zeros = [0u8; DATA_ALIGN as usize];
            self.write_data(&zeros[..pad])?;
        }

        let table_len = u64::try_from(self.entries.len())
            .ok()
            .and_then(|n| n.checked_mul(TABLE_ENTRY_SIZE as u64))
            .ok_or_else(|| EngineError::InvalidPack("텐서 테이블 크기 오버플로".into()))?;
        for entry in &self.entries {
            let mut buf = [0u8; TABLE_ENTRY_SIZE];
            encode_entry(&mut buf, entry)?;
            write_all(&mut self.out, &buf)?;
            self.pos = self
                .pos
                .checked_add(TABLE_ENTRY_SIZE as u64)
                .ok_or_else(|| EngineError::InvalidPack("파일 위치 오버플로".into()))?;
        }

        let checksum = self.crc.finalize();
        let data_len = table_offset
            .checked_sub(self.data_offset)
            .ok_or_else(|| EngineError::InvalidPack("데이터 영역 길이 계산 오류".into()))?;
        let tensor_count = self.entries.len() as u64;

        let mut footer = [0u8; FOOTER_SIZE];
        footer[0..8].copy_from_slice(&FOOTER_MAGIC);
        put_u32(&mut footer, 8, FORMAT_VERSION);
        put_u32(&mut footer, 12, FOOTER_SIZE as u32);
        put_u64(&mut footer, 16, table_offset);
        put_u64(&mut footer, 24, table_len);
        put_u64(&mut footer, 32, tensor_count);
        put_u32(&mut footer, 40, TABLE_ENTRY_SIZE as u32);
        put_u32(&mut footer, 44, checksum);
        put_u64(&mut footer, 48, data_len);
        write_all(&mut self.out, &footer)?;
        self.out
            .flush()
            .map_err(|e| EngineError::InvalidPack(format!("팩 flush 실패: {e}")))?;
        Ok(())
    }

    fn write_data(&mut self, bytes: &[u8]) -> Result<()> {
        self.crc.update(bytes);
        write_all(&mut self.out, bytes)?;
        self.pos = self
            .pos
            .checked_add(u64::try_from(bytes.len()).map_err(|_| {
                EngineError::InvalidPack("스트림 위치 변환 오버플로".into())
            })?)
            .ok_or_else(|| EngineError::InvalidPack("스트림 위치 오버플로".into()))?;
        Ok(())
    }
}

/// 읽기 전용 `mmap` 기반 `.ds86` 팩 리더.
#[derive(Debug)]
pub struct Ds86PackReader {
    mmap: Mmap,
    header: Ds86PackHeader,
    metadata: Value,
    tensors: Vec<TensorMeta>,
    index: HashMap<String, usize>,
}

impl Ds86PackReader {
    /// 파일을 읽기 전용으로 `mmap`하고 헤더·푸터·체크섬·테이블을 검증한다.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())
            .map_err(|e| EngineError::InvalidPack(format!("팩 파일 열기 실패: {e}")))?;
        // SAFETY: 읽기 전용 매핑이며 매핑 수명은 Mmap 객체가 소유한다.
        // 불변 모델 팩이라는 전제(기존 basalt_pack 로더와 동일)를 따른다.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| EngineError::InvalidPack(format!("mmap 실패: {e}")))?;
        let parsed = parse_bytes(&mmap)?;
        let mut index = HashMap::with_capacity(parsed.tensors.len());
        for (i, t) in parsed.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(Self {
            mmap,
            header: parsed.header,
            metadata: parsed.metadata,
            tensors: parsed.tensors,
            index,
        })
    }

    /// 헤더+푸터 메타데이터.
    pub fn header(&self) -> &Ds86PackHeader {
        &self.header
    }

    /// 확장 JSON 메타데이터.
    pub fn metadata(&self) -> &Value {
        &self.metadata
    }

    /// 전체 텐서 메타데이터.
    pub fn tensors(&self) -> &[TensorMeta] {
        &self.tensors
    }

    /// 이름으로 텐서 메타데이터를 O(1) 조회한다.
    pub fn get_tensor(&self, name: &str) -> Option<&TensorMeta> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// 이름으로 텐서의 읽기 전용 바이트 슬라이스를 조회한다.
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

struct Parsed {
    header: Ds86PackHeader,
    metadata: Value,
    tensors: Vec<TensorMeta>,
}

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidPack(msg.into())
}

fn align_up(value: u64, align: u64) -> Option<u64> {
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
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

fn write_all(out: &mut impl Write, bytes: &[u8]) -> Result<()> {
    out.write_all(bytes)
        .map_err(|e| EngineError::InvalidPack(format!("팩 쓰기 실패: {e}")))
}

fn write_zeros(out: &mut impl Write, mut n: usize) -> Result<()> {
    let zeros = [0u8; DATA_ALIGN as usize];
    while n > 0 {
        let chunk = n.min(zeros.len());
        write_all(out, &zeros[..chunk])?;
        n -= chunk;
    }
    Ok(())
}

fn validate_tensor_fields(name: &str, shape: &[u64], byte_len: u64) -> Result<()> {
    if name.is_empty() {
        return Err(EngineError::InvalidConfig("텐서 이름이 비어 있음".into()));
    }
    if name.len() >= ENTRY_NAME_BYTES {
        return Err(EngineError::InvalidConfig(format!(
            "텐서 이름이 {ENTRY_NAME_BYTES}바이트 필드 초과: {name}"
        )));
    }
    if name.as_bytes().contains(&0) {
        return Err(EngineError::InvalidConfig(format!(
            "텐서 이름에 NUL 문자가 포함됨: {name}"
        )));
    }
    if shape.is_empty() || shape.len() > MAX_RANK {
        return Err(EngineError::InvalidConfig(format!(
            "텐서 {name}: 랭크 {} 범위 초과",
            shape.len()
        )));
    }
    if shape.iter().any(|&d| d == 0) {
        return Err(EngineError::InvalidConfig(format!(
            "텐서 {name}: 차원이 0인 축 존재"
        )));
    }
    if byte_len == 0 {
        return Err(EngineError::InvalidConfig(format!(
            "텐서 {name}: 데이터 길이가 0"
        )));
    }
    Ok(())
}

fn encode_entry(buf: &mut [u8; TABLE_ENTRY_SIZE], t: &TensorMeta) -> Result<()> {
    validate_tensor_fields(&t.name, &t.shape, t.byte_len)?;
    let name_bytes = t.name.as_bytes();
    buf[..name_bytes.len()].copy_from_slice(name_bytes);
    buf[76..78].copy_from_slice(&t.dtype.tag().to_le_bytes());
    buf[78] = t.shape.len() as u8;
    for (d, &dim) in t.shape.iter().enumerate() {
        put_u64(buf, 80 + d * 8, dim);
    }
    put_u64(buf, 112, t.offset);
    put_u64(buf, 120, t.byte_len);
    Ok(())
}

fn parse_bytes(bytes: &[u8]) -> Result<Parsed> {
    if bytes.len() < HEADER_SIZE + FOOTER_SIZE {
        return Err(invalid(format!(
            "파일 크기 {} < 헤더+푸터 {}",
            bytes.len(),
            HEADER_SIZE + FOOTER_SIZE
        )));
    }
    let footer_start = bytes.len() - FOOTER_SIZE;

    let magic_slice = bytes
        .get(0..8)
        .ok_or_else(|| invalid("매직 필드 누락"))?;
    let mut magic = [0u8; 8];
    magic.copy_from_slice(magic_slice);
    if magic != MAGIC {
        return Err(invalid("매직 불일치(DS86PACK 아님)"));
    }
    let format_version = read_u32(bytes, 8)?;
    if format_version != FORMAT_VERSION {
        return Err(invalid(format!(
            "지원하지 않는 포맷 버전 {format_version} (기대 {FORMAT_VERSION})"
        )));
    }
    let header_size = read_u32(bytes, 12)?;
    if header_size != HEADER_SIZE as u32 {
        return Err(invalid(format!(
            "header_size {header_size} != {HEADER_SIZE}"
        )));
    }
    let metadata_offset = read_u64(bytes, 16)?;
    let metadata_len = read_u64(bytes, 24)?;
    let data_offset = read_u64(bytes, 32)?;
    let flags = read_u64(bytes, 40)?;
    if metadata_offset != METADATA_OFFSET {
        return Err(invalid(format!(
            "metadata_offset {metadata_offset} != {METADATA_OFFSET}"
        )));
    }
    if flags != 0 {
        return Err(invalid(format!("지원하지 않는 헤더 플래그 {flags}")));
    }
    let meta_end = metadata_offset
        .checked_add(metadata_len)
        .ok_or_else(|| invalid("메타데이터 끝 오프셋 오버플로"))?;
    if meta_end > footer_start as u64 {
        return Err(invalid(format!(
            "메타데이터 범위 초과({meta_end} > {footer_start})"
        )));
    }
    let expected_data_offset = align_up(meta_end, DATA_ALIGN)
        .ok_or_else(|| invalid("data_offset 정렬 오버플로"))?;
    if data_offset != expected_data_offset {
        return Err(invalid(format!(
            "data_offset {data_offset} != 정렬 기대값 {expected_data_offset}"
        )));
    }
    if data_offset % DATA_ALIGN != 0 {
        return Err(invalid(format!("data_offset {data_offset} 정렬 위반")));
    }
    if data_offset > footer_start as u64 {
        return Err(invalid(format!(
            "data_offset {data_offset} 범위 초과(푸터 시작 {footer_start})"
        )));
    }

    let meta_start = usize::try_from(metadata_offset)
        .map_err(|_| invalid("metadata_offset 변환 오버플로"))?;
    let meta_end_usize =
        usize::try_from(meta_end).map_err(|_| invalid("metadata_len 변환 오버플로"))?;
    let meta_raw = bytes
        .get(meta_start..meta_end_usize)
        .ok_or_else(|| invalid("메타데이터 슬라이스 범위 초과"))?;
    let meta_str = std::str::from_utf8(meta_raw)
        .map_err(|_| invalid("확장 메타데이터 UTF-8 오류"))?;
    let metadata: Value = serde_json::from_str(meta_str)
        .map_err(|e| invalid(format!("확장 메타데이터 JSON 파싱 실패: {e}")))?;
    if !metadata.is_object() {
        return Err(invalid("확장 메타데이터가 JSON 객체가 아님"));
    }

    let footer = bytes
        .get(footer_start..)
        .ok_or_else(|| invalid("푸터 슬라이스 누락"))?;
    if footer[0..8] != FOOTER_MAGIC {
        return Err(invalid("푸터 매직 불일치(DS86END! 아님)"));
    }
    let footer_version = read_u32(footer, 8)?;
    if footer_version != FORMAT_VERSION {
        return Err(invalid(format!(
            "푸터 포맷 버전 {footer_version} != {FORMAT_VERSION}"
        )));
    }
    let footer_size = read_u32(footer, 12)?;
    if footer_size != FOOTER_SIZE as u32 {
        return Err(invalid(format!(
            "footer_size {footer_size} != {FOOTER_SIZE}"
        )));
    }
    let table_offset = read_u64(footer, 16)?;
    let table_len = read_u64(footer, 24)?;
    let tensor_count = read_u64(footer, 32)?;
    let table_entry_size = read_u32(footer, 40)?;
    let checksum = read_u32(footer, 44)?;
    let data_len = read_u64(footer, 48)?;

    if table_entry_size != TABLE_ENTRY_SIZE as u32 {
        return Err(invalid(format!(
            "table_entry_size {table_entry_size} != {TABLE_ENTRY_SIZE}"
        )));
    }
    if table_offset % DATA_ALIGN != 0 {
        return Err(invalid(format!("table_offset {table_offset} 정렬 위반")));
    }
    if table_offset < data_offset || table_offset > footer_start as u64 {
        return Err(invalid(format!(
            "table_offset {table_offset} 범위 초과(data {data_offset}, 푸터 {footer_start})"
        )));
    }
    let expected_data_len = table_offset - data_offset;
    if data_len != expected_data_len {
        return Err(invalid(format!(
            "data_len {data_len} != table_offset-data_offset {expected_data_len}"
        )));
    }
    let expected_count = table_len
        .checked_div(TABLE_ENTRY_SIZE as u64)
        .filter(|_| table_len % TABLE_ENTRY_SIZE as u64 == 0)
        .ok_or_else(|| invalid(format!("table_len {table_len}가 엔트리 크기 배수 아님")))?;
    if tensor_count != expected_count {
        return Err(invalid(format!(
            "tensor_count {tensor_count} != 테이블 기반 개수 {expected_count}"
        )));
    }
    let table_end = table_offset
        .checked_add(table_len)
        .ok_or_else(|| invalid("텐서 테이블 끝 오프셋 오버플로"))?;
    if table_end > footer_start as u64 {
        return Err(invalid(format!(
            "텐서 테이블이 푸터 침범({table_end} > {footer_start})"
        )));
    }

    let data_start = usize::try_from(data_offset)
        .map_err(|_| invalid("data_offset 변환 오버플로"))?;
    let data_end = usize::try_from(table_offset)
        .map_err(|_| invalid("table_offset 변환 오버플로"))?;
    let data_region = bytes
        .get(data_start..data_end)
        .ok_or_else(|| invalid("데이터 영역 슬라이스 범위 초과"))?;
    let actual_checksum = Crc32::checksum(data_region);
    if actual_checksum != checksum {
        return Err(invalid(format!(
            "데이터 체크섬 불일치(저장 {checksum:#010x}, 실제 {actual_checksum:#010x})"
        )));
    }

    let count = usize::try_from(tensor_count)
        .map_err(|_| invalid("tensor_count 변환 오버플로"))?;
    let mut tensors = Vec::with_capacity(count);
    let mut names = HashSet::with_capacity(count);
    let table_offset_usize =
        usize::try_from(table_offset).map_err(|_| invalid("table_offset 변환 오버플로"))?;

    for i in 0..count {
        let entry_off = table_offset_usize
            .checked_add(
                i.checked_mul(TABLE_ENTRY_SIZE)
                    .ok_or_else(|| invalid("엔트리 오프셋 오버플로"))?,
            )
            .ok_or_else(|| invalid("엔트리 오프셋 오버플로"))?;
        let entry = bytes
            .get(entry_off..entry_off + TABLE_ENTRY_SIZE)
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
        if end > table_offset {
            return Err(invalid(format!(
                "텐서 {name}: 범위 초과(끝 {end} > 테이블 시작 {table_offset})"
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
        header: Ds86PackHeader {
            magic,
            format_version,
            header_size,
            metadata_offset,
            metadata_len,
            data_offset,
            table_offset,
            table_len,
            tensor_count,
            checksum,
            data_len,
        },
        metadata,
        tensors,
    })
}

/// 스트리밍 CRC-32(IEEE, 다항식 `0xEDB88320`) 계산기.
struct Crc32 {
    state: u32,
}

const fn crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = crc32_table();

impl Crc32 {
    fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    fn update(&mut self, bytes: &[u8]) {
        let mut crc = self.state;
        for &b in bytes {
            let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
            crc = (crc >> 8) ^ CRC32_TABLE[idx];
        }
        self.state = crc;
    }

    fn finalize(self) -> u32 {
        !self.state
    }

    fn checksum(bytes: &[u8]) -> u32 {
        let mut crc = Self::new();
        crc.update(bytes);
        crc.finalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_path(tag: &str) -> std::path::PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ds_core_ds86_{tag}_{}_{}.ds86",
            std::process::id(),
            seq
        ))
    }

    fn sample_metadata() -> Value {
        json!({
            "model_name": "synthetic-ds86-test",
            "quantization": {
                "scheme": "W8A8",
                "weight_bits": 8,
                "activation_bits": 8,
                "granularity": "per_channel"
            },
            "w8a8_channel_scale_offsets": {
                "blk.0.attn_q.weight": 0,
                "blk.0.ffn_down.weight": 4096
            },
            "layers": 2
        })
    }

    fn write_sample_pack(path: &Path) -> Value {
        let metadata = sample_metadata();
        let mut writer = Ds86PackWriter::create(path, metadata.clone()).expect("생성");
        let q_data: Vec<u8> = (0..130).map(|i| (i * 7 % 251) as u8).collect();
        let down_data: Vec<u8> = (0..260).map(|i| (i * 11 % 251) as u8).collect();
        let norm_data = vec![0xABu8; 96];

        let off0 = writer
            .write_tensor("blk.0.attn_q.weight", DType::Int8, &[130], &q_data)
            .expect("텐서 1");
        let off1 = writer
            .write_tensor("blk.0.ffn_down.weight", DType::Int8, &[10, 26], &down_data)
            .expect("텐서 2");
        let off2 = writer
            .write_tensor("blk.0.attn_norm.weight", DType::Fp32, &[24], &norm_data)
            .expect("텐서 3");
        writer.finish().expect("마무리");

        json!({
            "offsets": [off0, off1, off2],
            "q_data": q_data,
            "down_data": down_data,
            "norm_data": norm_data
        })
    }

    #[test]
    fn crc32_known_vector() {
        assert_eq!(Crc32::checksum(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn streaming_write_mmap_roundtrip() {
        let path = temp_path("roundtrip");
        let sent = write_sample_pack(&path);

        let reader = Ds86PackReader::open(&path).expect("mmap 오픈");
        assert_eq!(reader.header().magic, MAGIC);
        assert_eq!(reader.header().format_version, FORMAT_VERSION);
        assert_eq!(reader.len(), 3);
        assert!(!reader.is_empty());
        assert_eq!(reader.metadata(), &sample_metadata());
        assert!(
            reader.metadata()["w8a8_channel_scale_offsets"]["blk.0.attn_q.weight"]
                .as_u64()
                .is_some()
        );

        let offsets: Vec<u64> = sent["offsets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        for t in reader.tensors() {
            assert_eq!(t.offset % DATA_ALIGN, 0, "텐서 오프셋 64B 정렬");
            assert!(offsets.contains(&t.offset));
        }

        let q = reader.get_tensor("blk.0.attn_q.weight").expect("O(1) 조회");
        assert_eq!(q.dtype, DType::Int8);
        assert_eq!(q.shape, vec![130]);
        assert_eq!(q.byte_len, 130);
        let q_expected: Vec<u8> = sent["q_data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        assert_eq!(reader.tensor_bytes("blk.0.attn_q.weight").unwrap(), &q_expected[..]);

        let down = reader.get_tensor("blk.0.ffn_down.weight").expect("텐서 2");
        assert_eq!(down.shape, vec![10, 26]);
        assert_eq!(down.byte_len, 260);
        assert_eq!(
            reader.tensor_bytes("blk.0.ffn_down.weight").unwrap().len(),
            260
        );

        let norm = reader.get_tensor("blk.0.attn_norm.weight").expect("텐서 3");
        assert_eq!(norm.dtype, DType::Fp32);
        assert_eq!(reader.tensor_bytes("blk.0.attn_norm.weight").unwrap(), &vec![0xABu8; 96][..]);
        assert!(reader.get_tensor("missing").is_none());
        assert!(reader.tensor_bytes("missing").is_none());

        // 헤더·데이터·테이블 경계가 모두 64B 정렬인지 확인한다.
        let h = reader.header();
        assert_eq!(h.data_offset % DATA_ALIGN, 0);
        assert_eq!(h.table_offset % DATA_ALIGN, 0);
        let file_len = fs::metadata(&path).unwrap().len();
        assert_eq!(
            h.table_offset + h.table_len + FOOTER_SIZE as u64,
            file_len
        );

        drop(reader);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn streams_many_layers_with_64b_alignment() {
        let path = temp_path("layers");
        let metadata = json!({"model_name": "layer-stream"});
        let mut writer = Ds86PackWriter::create(&path, metadata).expect("생성");
        let mut expected: Vec<(String, Vec<u8>, u64)> = Vec::new();
        for layer in 0..8usize {
            let name = format!("blk.{layer}.mlp.weight");
            // 64B 배수가 아닌 길이로 패딩 정렬을 유도한다.
            let len = 1024 + layer * 37 + 1;
            let data: Vec<u8> = (0..len).map(|i| ((i + layer) % 249) as u8).collect();
            let off = writer
                .write_tensor(&name, DType::Bf16, &[len as u64], &data)
                .expect("레이어 기록");
            assert_eq!(off % DATA_ALIGN, 0);
            expected.push((name, data, off));
        }
        writer.finish().expect("마무리");

        let reader = Ds86PackReader::open(&path).expect("mmap 오픈");
        assert_eq!(reader.len(), 8);
        let data_offset = reader.header().data_offset;
        for (i, (name, data, off)) in expected.iter().enumerate() {
            let t = reader.get_tensor(name).expect("조회");
            assert_eq!(t.offset, *off);
            assert_eq!(t.offset % DATA_ALIGN, 0);
            assert!(t.offset >= data_offset);
            if i > 0 {
                let prev = reader.tensors()[i - 1].end_offset();
                assert!(t.offset >= prev);
                assert!(t.offset - prev < DATA_ALIGN, "패딩은 64B 미만");
            }
            assert_eq!(reader.tensor_bytes(name).unwrap(), &data[..]);
        }
        drop(reader);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_writer_misuse() {
        let path = temp_path("writer_bad");
        assert!(matches!(
            Ds86PackWriter::create(&path, json!([1, 2, 3])),
            Err(EngineError::InvalidConfig(_))
        ));
        let mut writer = Ds86PackWriter::create(&path, json!({})).expect("생성");
        writer
            .write_tensor("dup", DType::Int8, &[4], &[1, 2, 3, 4])
            .unwrap();
        assert!(matches!(
            writer.write_tensor("dup", DType::Int8, &[4], &[1, 2, 3, 4]),
            Err(EngineError::InvalidConfig(_))
        ));
        assert!(matches!(
            writer.write_tensor("empty", DType::Int8, &[0], &[]),
            Err(EngineError::InvalidConfig(_))
        ));
        assert!(matches!(
            writer.write_tensor(
                &"x".repeat(ENTRY_NAME_BYTES),
                DType::Int8,
                &[1],
                &[1]
            ),
            Err(EngineError::InvalidConfig(_))
        ));
        writer.finish().unwrap();
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_corrupted_magic_version_and_footer() {
        let path = temp_path("magic");
        write_sample_pack(&path);
        let original = fs::read(&path).unwrap();

        let mut bad_magic = original.clone();
        bad_magic[0] = b'X';
        fs::write(&path, &bad_magic).unwrap();
        assert!(matches!(
            Ds86PackReader::open(&path),
            Err(EngineError::InvalidPack(_))
        ));

        let mut bad_version = original.clone();
        put_u32(&mut bad_version, 8, 99);
        fs::write(&path, &bad_version).unwrap();
        assert!(matches!(
            Ds86PackReader::open(&path),
            Err(EngineError::InvalidPack(_))
        ));

        let mut bad_footer = original.clone();
        let footer = bad_footer.len() - FOOTER_SIZE;
        bad_footer[footer] = b'Z';
        fs::write(&path, &bad_footer).unwrap();
        assert!(matches!(
            Ds86PackReader::open(&path),
            Err(EngineError::InvalidPack(_))
        ));

        // 메타데이터 JSON 손상
        let mut bad_json = original.clone();
        bad_json[HEADER_SIZE] = b'{';
        bad_json[HEADER_SIZE + 1] = b'{';
        fs::write(&path, &bad_json).unwrap();
        assert!(matches!(
            Ds86PackReader::open(&path),
            Err(EngineError::InvalidPack(_))
        ));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_checksum_mismatch() {
        let path = temp_path("crc");
        write_sample_pack(&path);
        let mut bytes = fs::read(&path).unwrap();
        let reader_header = {
            let reader = Ds86PackReader::open(&path).unwrap();
            reader.header().clone()
        };
        let data_off = reader_header.data_offset as usize;
        bytes[data_off] ^= 0xFF;
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            Ds86PackReader::open(&path),
            Err(EngineError::InvalidPack(_))
        ));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_out_of_range_and_unaligned_tensor_entries() {
        let path = temp_path("bounds");
        write_sample_pack(&path);
        let original = fs::read(&path).unwrap();
        let (table_offset, table_len) = {
            let reader = Ds86PackReader::open(&path).unwrap();
            (
                reader.header().table_offset as usize,
                reader.header().table_len as usize,
            )
        };
        assert!(table_len >= TABLE_ENTRY_SIZE);

        // 1) byte_len을 파일 밖으로 벗어나게 조작
        let mut overflow = original.clone();
        put_u64(&mut overflow, table_offset + 120, u64::MAX - 7);
        fs::write(&path, &overflow).unwrap();
        assert!(matches!(
            Ds86PackReader::open(&path),
            Err(EngineError::InvalidPack(_))
        ));

        // 2) 텐서 오프셋을 64B 비정렬로 조작
        let mut unaligned = original.clone();
        let original_off = read_u64(&original, table_offset + 112).unwrap();
        put_u64(&mut unaligned, table_offset + 112, original_off + 1);
        fs::write(&path, &unaligned).unwrap();
        assert!(matches!(
            Ds86PackReader::open(&path),
            Err(EngineError::InvalidPack(_))
        ));

        // 3) 파일 잘림
        fs::write(&path, &original[..HEADER_SIZE + 8]).unwrap();
        assert!(matches!(
            Ds86PackReader::open(&path),
            Err(EngineError::InvalidPack(_))
        ));
        let _ = fs::remove_file(&path);
    }
}
