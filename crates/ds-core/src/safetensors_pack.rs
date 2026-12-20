//! HuggingFace 공식 `.safetensors` 단일·멀티샤드(`model.safetensors.index.json`)
//! 읽기 전용 `mmap` 로더.
//!
//! 파일 레이아웃(리틀 엔디언):
//! - `[0..8]` : 헤더 JSON 길이 `u64` (8바이트 정렬)
//! - `[8..8+header_len]` : UTF-8 JSON 메타데이터(텐서 이름 → `dtype`/`shape`/`data_offsets`,
//!   선택적 `__metadata__`)
//! - `[8+header_len..]` : 텐서 데이터 영역(`data_offsets`는 이 영역 시작 기준 상대 오프셋)
//!
//! 모든 손상 입력은 패닉 없이 [`EngineError::InvalidPack`]으로 반환한다.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::Path;

use memmap2::{Mmap, MmapOptions};
use serde_json::Value;

use crate::basalt_pack::DType;
use crate::error::{EngineError, Result};

/// 멀티샤드 인덱스 파일 이름.
pub const INDEX_FILE_NAME: &str = "model.safetensors.index.json";

/// `.safetensors` dtype 문자열.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafeTensorDType {
    Bool,
    U8,
    I8,
    F8E4M3,
    F8E5M2,
    U16,
    I16,
    F16,
    Bf16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl SafeTensorDType {
    /// 헤더 JSON의 dtype 문자열 → enum.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "BOOL" => Some(Self::Bool),
            "U8" => Some(Self::U8),
            "I8" => Some(Self::I8),
            "F8_E4M3" | "F8_E4M3FN" => Some(Self::F8E4M3),
            "F8_E5M2" => Some(Self::F8E5M2),
            "U16" => Some(Self::U16),
            "I16" => Some(Self::I16),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::Bf16),
            "U32" => Some(Self::U32),
            "I32" => Some(Self::I32),
            "F32" => Some(Self::F32),
            "U64" => Some(Self::U64),
            "I64" => Some(Self::I64),
            "F64" => Some(Self::F64),
            _ => None,
        }
    }

    /// enum → 모든 공식 safetensors dtype 문자열.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::F32 => "F32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F64 => "F64",
        }
    }

    /// 원소당 바이트 수.
    pub fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// 원소당 비트 수.
    pub fn bits_per_element(self) -> u32 {
        (self.byte_size() * 8) as u32
    }

    /// 기존 [`DType`]과 호환되는 표현으로 변환(대응 없으면 `None`).
    pub fn to_basalt_dtype(self) -> Option<DType> {
        match self {
            Self::Bf16 => Some(DType::Bf16),
            Self::F16 => Some(DType::Fp16),
            Self::F32 => Some(DType::Fp32),
            Self::I8 => Some(DType::Int8),
            Self::F8E4M3 => Some(DType::MxFp8),
            _ => None,
        }
    }
}

/// 텐서 1개 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeTensorMeta {
    pub name: String,
    pub dtype: SafeTensorDType,
    pub shape: Vec<u64>,
    /// 해당 샤드 파일 시작 기준 절대 오프셋.
    pub offset: u64,
    pub byte_len: u64,
}

impl SafeTensorMeta {
    /// 텐서 데이터 끝 오프셋(경계 검증 이후 안전).
    pub fn end_offset(&self) -> u64 {
        self.offset + self.byte_len
    }

    /// 요소 개수(스칼라 `shape=[]`는 1).
    pub fn numel(&self) -> u64 {
        self.shape.iter().copied().product()
    }
}

struct ParsedShard {
    tensors: Vec<SafeTensorMeta>,
    metadata: HashMap<String, String>,
}

#[derive(Debug)]
struct Shard {
    mmap: Mmap,
    tensors: Vec<SafeTensorMeta>,
    index: HashMap<String, usize>,
    metadata: HashMap<String, String>,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| invalid(format!("샤드 파일 열기 실패({}): {e}", path.display())))?;
        // SAFETY: 읽기 전용 매핑이며 수명은 Mmap 객체가 소유한다.
        // 불변 모델 파일을 전제로 하며, 절단 위험은 호출자 책임이다.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| invalid(format!("mmap 실패({}): {e}", path.display())))?;
        let parsed = parse_shard(&mmap)?;
        let mut index = HashMap::with_capacity(parsed.tensors.len());
        for (i, t) in parsed.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(Self {
            mmap,
            tensors: parsed.tensors,
            index,
            metadata: parsed.metadata,
        })
    }
}

/// 읽기 전용 `mmap` 기반 `.safetensors` 팩(단일 파일 또는 멀티샤드 디렉터리).
#[derive(Debug)]
pub struct SafetensorsPack {
    shards: Vec<Shard>,
    index: HashMap<String, (usize, usize)>,
    metadata: HashMap<String, String>,
}

impl SafetensorsPack {
    /// 단일 `.safetensors` 파일, 멀티샤드 디렉터리(`model.safetensors.index.json`),
    /// 또는 인덱스 JSON 파일 경로를 열고 모든 경계/오버플로를 검증한다.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let meta = fs::metadata(path)
            .map_err(|e| invalid(format!("팩 경로 접근 실패({}): {e}", path.display())))?;
        if meta.is_dir() {
            let index_path = path.join(INDEX_FILE_NAME);
            if index_path.is_file() {
                Self::open_index(path, &index_path)
            } else {
                Self::open_single_in_dir(path)
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
            let dir = path.parent().unwrap_or_else(|| Path::new("."));
            Self::open_index(dir, path)
        } else {
            Self::open_single(path)
        }
    }

    fn open_single(path: &Path) -> Result<Self> {
        let shard = Shard::open(path)?;
        let metadata = shard.metadata.clone();
        let mut index = HashMap::with_capacity(shard.tensors.len());
        for (i, t) in shard.tensors.iter().enumerate() {
            index.insert(t.name.clone(), (0, i));
        }
        Ok(Self {
            shards: vec![shard],
            index,
            metadata,
        })
    }

    fn open_single_in_dir(dir: &Path) -> Result<Self> {
        let mut candidates = Vec::new();
        let entries = fs::read_dir(dir)
            .map_err(|e| invalid(format!("디렉터리 읽기 실패({}): {e}", dir.display())))?;
        for entry in entries {
            let entry = entry.map_err(|e| invalid(format!("디렉터리 엔트리 오류: {e}")))?;
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                candidates.push(p);
            }
        }
        match candidates.as_slice() {
            [single] => Self::open_single(single),
            [] => Err(invalid(format!(
                "디렉터리에 {INDEX_FILE_NAME} 또는 .safetensors 파일이 없음: {}",
                dir.display()
            ))),
            _ => Err(invalid(format!(
                "디렉터리에 인덱스 없이 .safetensors 파일이 여러 개 존재: {}",
                dir.display()
            ))),
        }
    }

    fn open_index(dir: &Path, index_path: &Path) -> Result<Self> {
        let text = fs::read_to_string(index_path)
            .map_err(|e| invalid(format!("인덱스 읽기 실패({}): {e}", index_path.display())))?;
        let weight_map = parse_index(&text)?;

        let mut shard_names: Vec<String> = weight_map.values().cloned().collect();
        shard_names.sort();
        shard_names.dedup();

        let mut shard_ids: HashMap<String, usize> = HashMap::with_capacity(shard_names.len());
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut metadata = HashMap::new();
        for name in shard_names {
            validate_shard_name(&name)?;
            let shard_path = dir.join(&name);
            let shard = Shard::open(&shard_path).map_err(|e| match e {
                EngineError::InvalidPack(msg) => {
                    invalid(format!("샤드 '{name}' 로드 실패: {msg}"))
                }
                other => other,
            })?;
            for (k, v) in &shard.metadata {
                metadata
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
            shard_ids.insert(name, shards.len());
            shards.push(shard);
        }

        let mut index = HashMap::with_capacity(weight_map.len());
        for (tensor_name, shard_name) in &weight_map {
            let &si = shard_ids
                .get(shard_name)
                .ok_or_else(|| invalid(format!("인덱스 샤드 '{shard_name}' 미등록")))?;
            let &ti = shards[si].index.get(tensor_name).ok_or_else(|| {
                invalid(format!(
                    "인덱스 텐서 '{tensor_name}'가 샤드 '{shard_name}'에 없음"
                ))
            })?;
            index.insert(tensor_name.clone(), (si, ti));
        }

        Ok(Self {
            shards,
            index,
            metadata,
        })
    }

    /// 텐서 메타데이터 조회(샤드 투명).
    pub fn get_tensor(&self, name: &str) -> Option<&SafeTensorMeta> {
        let &(si, ti) = self.index.get(name)?;
        self.shards.get(si)?.tensors.get(ti)
    }

    /// 텐서의 읽기 전용 바이트 슬라이스 조회(샤드 투명).
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let &(si, ti) = self.index.get(name)?;
        let shard = self.shards.get(si)?;
        let meta = shard.tensors.get(ti)?;
        let start = usize::try_from(meta.offset).ok()?;
        let end = usize::try_from(meta.end_offset()).ok()?;
        shard.mmap.get(start..end)
    }

    /// `__metadata__` 병합 맵(앞선 샤드 우선).
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// 모든 텐서 메타데이터 순회.
    pub fn tensors(&self) -> impl Iterator<Item = &SafeTensorMeta> {
        self.shards.iter().flat_map(|s| s.tensors.iter())
    }

    /// 텐서 개수.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// 텐서가 없는지 여부.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// 샤드 개수.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
}

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidPack(msg.into())
}

fn validate_shard_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(invalid("인덱스의 샤드 파일명이 비어 있음"));
    }
    let p = Path::new(name);
    if p.is_absolute()
        || p.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(invalid(format!("허용되지 않는 샤드 경로: {name}")));
    }
    Ok(())
}

fn parse_index(text: &str) -> Result<HashMap<String, String>> {
    let value: Value = serde_json::from_str(text)
        .map_err(|e| invalid(format!("인덱스 JSON 파싱 실패: {e}")))?;
    let obj = value
        .as_object()
        .ok_or_else(|| invalid("인덱스 JSON이 객체가 아님"))?;
    let wm = obj
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid("인덱스에 weight_map 객체가 없음"))?;
    if wm.is_empty() {
        return Err(invalid("인덱스 weight_map이 비어 있음"));
    }
    let mut map = HashMap::with_capacity(wm.len());
    for (tensor, shard) in wm {
        if tensor.is_empty() {
            return Err(invalid("인덱스에 빈 텐서 이름"));
        }
        let shard = shard
            .as_str()
            .ok_or_else(|| invalid(format!("텐서 '{tensor}'의 샤드 값이 문자열이 아님")))?;
        validate_shard_name(shard)?;
        map.insert(tensor.clone(), shard.to_string());
    }
    Ok(map)
}

fn parse_shard(bytes: &[u8]) -> Result<ParsedShard> {
    let file_len = u64::try_from(bytes.len())
        .map_err(|_| invalid("파일 크기가 u64 범위를 초과"))?;
    if bytes.len() < 8 {
        return Err(invalid(format!(
            "safetensors 파일 크기 {} < 8바이트",
            bytes.len()
        )));
    }
    let header_len = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    if header_len == 0 {
        return Err(invalid("헤더 길이가 0"));
    }
    if header_len % 8 != 0 {
        return Err(invalid(format!(
            "헤더 길이 {header_len}이 8바이트 정렬 위반"
        )));
    }
    let data_start_u64 = 8u64
        .checked_add(header_len)
        .ok_or_else(|| invalid("데이터 시작 오프셋 오버플로"))?;
    if data_start_u64 > file_len {
        return Err(invalid(format!(
            "헤더 길이 {header_len} 초과(파일 크기 {})",
            bytes.len()
        )));
    }
    let data_start = usize::try_from(data_start_u64)
        .map_err(|_| invalid("데이터 시작 오프셋 변환 오버플로"))?;
    let header_bytes = bytes
        .get(8..data_start)
        .ok_or_else(|| invalid("헤더 영역이 파일 범위를 벗어남"))?;
    let value: Value = serde_json::from_slice(header_bytes)
        .map_err(|e| invalid(format!("헤더 JSON 파싱 실패: {e}")))?;
    let obj = value
        .as_object()
        .ok_or_else(|| invalid("헤더 JSON이 객체가 아님"))?;

    let data_len = file_len - data_start_u64;
    let mut tensors = Vec::new();
    let mut metadata = HashMap::new();
    let mut seen_names = HashSet::with_capacity(obj.len());

    for (name, val) in obj {
        if name == "__metadata__" {
            let m = val
                .as_object()
                .ok_or_else(|| invalid("__metadata__가 객체가 아님"))?;
            for (k, v) in m {
                let s = v
                    .as_str()
                    .ok_or_else(|| invalid(format!("메타데이터 '{k}' 값이 문자열이 아님")))?;
                metadata.insert(k.clone(), s.to_string());
            }
            continue;
        }
        if name.is_empty() {
            return Err(invalid("빈 텐서 이름"));
        }
        if !seen_names.insert(name.clone()) {
            return Err(invalid(format!("중복 텐서 이름: {name}")));
        }
        let entry = val
            .as_object()
            .ok_or_else(|| invalid(format!("텐서 '{name}': 메타데이터가 객체가 아님")))?;

        let dtype_name = entry
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("텐서 '{name}': dtype 문자열 누락")))?;
        let dtype = SafeTensorDType::from_name(dtype_name)
            .ok_or_else(|| invalid(format!("텐서 '{name}': 알 수 없는 dtype '{dtype_name}'")))?;

        let shape_arr = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid(format!("텐서 '{name}': shape 배열 누락")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut numel: u64 = 1;
        for (d, dim_val) in shape_arr.iter().enumerate() {
            let dim = dim_val.as_u64().ok_or_else(|| {
                invalid(format!("텐서 '{name}': 차원 {d}가 음수 또는 정수가 아님"))
            })?;
            numel = numel
                .checked_mul(dim)
                .ok_or_else(|| invalid(format!("텐서 '{name}': 요소 수 오버플로")))?;
            shape.push(dim);
        }

        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid(format!("텐서 '{name}': data_offsets 배열 누락")))?;
        if offsets.len() != 2 {
            return Err(invalid(format!(
                "텐서 '{name}': data_offsets 길이 {} (2 필요)",
                offsets.len()
            )));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| invalid(format!("텐서 '{name}': 시작 오프셋 정수 아님")))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| invalid(format!("텐서 '{name}': 끝 오프셋 정수 아님")))?;
        if start > end {
            return Err(invalid(format!(
                "텐서 '{name}': data_offsets 역전({start} > {end})"
            )));
        }
        if end > data_len {
            return Err(invalid(format!(
                "텐서 '{name}': 끝 오프셋 {end} > 데이터 크기 {data_len}"
            )));
        }
        let byte_len = end - start;
        let expected_bytes = numel
            .checked_mul(dtype.byte_size() as u64)
            .ok_or_else(|| invalid(format!("텐서 '{name}': 바이트 크기 오버플로")))?;
        if byte_len != expected_bytes {
            return Err(invalid(format!(
                "텐서 '{name}': 바이트 길이 {byte_len} != 형상 기대값 {expected_bytes}"
            )));
        }
        let offset = data_start_u64
            .checked_add(start)
            .ok_or_else(|| invalid(format!("텐서 '{name}': 절대 오프셋 오버플로")))?;
        let abs_end = offset
            .checked_add(byte_len)
            .ok_or_else(|| invalid(format!("텐서 '{name}': 절대 끝 오프셋 오버플로")))?;
        if abs_end > file_len {
            return Err(invalid(format!(
                "텐서 '{name}': 파일 범위 초과(끝 {abs_end} > 파일 크기 {file_len})"
            )));
        }

        tensors.push(SafeTensorMeta {
            name: name.clone(),
            dtype,
            shape,
            offset,
            byte_len,
        });
    }

    Ok(ParsedShard {
        tensors,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_path(tag: &str, ext: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ds_core_safetensors_{tag}_{}_{}.{}",
            std::process::id(),
            seq,
            ext
        ))
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "ds_core_safetensors_dir_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    struct TensorSpec<'a> {
        name: &'a str,
        dtype: &'a str,
        shape: &'a [u64],
        data: &'a [u8],
    }

    fn build_shard(tensors: &[TensorSpec<'_>], metadata: Option<&str>) -> Vec<u8> {
        let mut data = Vec::new();
        let mut parts = Vec::new();
        for t in tensors {
            let start = data.len();
            data.extend_from_slice(t.data);
            let end = data.len();
            let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
            parts.push(format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                t.name,
                t.dtype,
                shape.join(","),
                start,
                end
            ));
        }
        if let Some(m) = metadata {
            parts.push(format!("\"__metadata__\":{m}"));
        }
        let mut header = format!("{{{}}}", parts.join(",")).into_bytes();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + header.len() + data.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(&data);
        out
    }

    fn write_file(path: &Path, bytes: &[u8]) {
        let mut f = File::create(path).unwrap();
        f.write_all(bytes).unwrap();
    }

    #[test]
    fn dtype_names_and_basalt_compat() {
        let cases = [
            ("BF16", SafeTensorDType::Bf16, Some(DType::Bf16), 2),
            ("F16", SafeTensorDType::F16, Some(DType::Fp16), 2),
            ("F32", SafeTensorDType::F32, Some(DType::Fp32), 4),
            ("F8_E4M3", SafeTensorDType::F8E4M3, Some(DType::MxFp8), 1),
            ("U8", SafeTensorDType::U8, None, 1),
            ("I8", SafeTensorDType::I8, Some(DType::Int8), 1),
        ];
        for (name, dt, basalt, size) in cases {
            assert_eq!(SafeTensorDType::from_name(name), Some(dt));
            assert_eq!(dt.name(), name);
            assert_eq!(dt.byte_size(), size);
            assert_eq!(dt.bits_per_element() as usize, size * 8);
            assert_eq!(dt.to_basalt_dtype(), basalt);
        }
        assert_eq!(SafeTensorDType::from_name("F8_E4M3FN"), Some(SafeTensorDType::F8E4M3));
        assert_eq!(SafeTensorDType::from_name("NOPE"), None);
    }

    #[test]
    fn single_file_mmap_and_bytes_lookup() {
        let bf16_data = [0x01u8, 0x02, 0x03, 0x04];
        let i8_data = [0xAAu8, 0xBB, 0xCC];
        let buf = build_shard(
            &[
                TensorSpec {
                    name: "model.embed.weight",
                    dtype: "BF16",
                    shape: &[2, 1],
                    data: &bf16_data,
                },
                TensorSpec {
                    name: "model.norm.weight",
                    dtype: "I8",
                    shape: &[3],
                    data: &i8_data,
                },
            ],
            Some("{\"format\":\"pt\",\"version\":\"1\"}"),
        );
        let path = temp_path("single", "safetensors");
        write_file(&path, &buf);

        let pack = SafetensorsPack::open(&path).expect("정상 단일 샤드 오픈");
        assert_eq!(pack.shard_count(), 1);
        assert_eq!(pack.len(), 2);
        assert!(!pack.is_empty());
        assert_eq!(pack.metadata().get("format").map(String::as_str), Some("pt"));

        let t = pack.get_tensor("model.embed.weight").expect("메타 조회");
        assert_eq!(t.dtype, SafeTensorDType::Bf16);
        assert_eq!(t.shape, vec![2, 1]);
        assert_eq!(t.byte_len, 4);
        assert_eq!(t.numel(), 2);
        assert_eq!(pack.tensor_bytes("model.embed.weight"), Some(&bf16_data[..]));

        let t2 = pack.get_tensor("model.norm.weight").expect("메타 조회2");
        assert_eq!(t2.dtype, SafeTensorDType::I8);
        assert_eq!(pack.tensor_bytes("model.norm.weight"), Some(&i8_data[..]));

        assert!(pack.get_tensor("missing").is_none());
        assert!(pack.tensor_bytes("missing").is_none());
        assert_eq!(pack.tensors().count(), 2);

        drop(pack);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn multi_shard_index_transparent_lookup() {
        let dir = temp_dir("multi");
        let shard1 = build_shard(
            &[TensorSpec {
                name: "a.weight",
                dtype: "F32",
                shape: &[2],
                data: &[1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat(),
            }],
            None,
        );
        let shard2 = build_shard(
            &[TensorSpec {
                name: "b.weight",
                dtype: "U8",
                shape: &[2, 2],
                data: &[7, 8, 9, 10],
            }],
            None,
        );
        write_file(&dir.join("model-00001-of-00002.safetensors"), &shard1);
        write_file(&dir.join("model-00002-of-00002.safetensors"), &shard2);
        let index_json = r#"{
            "metadata": {"format": "pt"},
            "weight_map": {
                "a.weight": "model-00001-of-00002.safetensors",
                "b.weight": "model-00002-of-00002.safetensors"
            }
        }"#;
        write_file(&dir.join(INDEX_FILE_NAME), index_json.as_bytes());

        let pack = SafetensorsPack::open(&dir).expect("멀티샤드 오픈");
        assert_eq!(pack.shard_count(), 2);
        assert_eq!(pack.len(), 2);
        assert_eq!(pack.get_tensor("b.weight").unwrap().dtype, SafeTensorDType::U8);
        assert_eq!(pack.tensor_bytes("b.weight"), Some(&[7u8, 8, 9, 10][..]));
        let a = pack.get_tensor("a.weight").unwrap();
        assert_eq!(a.shape, vec![2]);
        assert_eq!(pack.tensor_bytes("a.weight").unwrap().len(), 8);

        // 인덱스 JSON 경로 직접 열기
        let via_index = SafetensorsPack::open(dir.join(INDEX_FILE_NAME)).expect("인덱스 직접 오픈");
        assert_eq!(via_index.len(), 2);

        drop(pack);
        drop(via_index);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scalar_shape_is_supported() {
        let data = 3.5f32.to_le_bytes();
        let buf = build_shard(
            &[TensorSpec {
                name: "scalar",
                dtype: "F32",
                shape: &[],
                data: &data,
            }],
            None,
        );
        let path = temp_path("scalar", "safetensors");
        write_file(&path, &buf);
        let pack = SafetensorsPack::open(&path).unwrap();
        let t = pack.get_tensor("scalar").unwrap();
        assert_eq!(t.numel(), 1);
        assert_eq!(pack.tensor_bytes("scalar"), Some(&data[..]));
        drop(pack);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn reject_header_len_exceeding_file() {
        let mut buf = build_shard(
            &[TensorSpec {
                name: "x",
                dtype: "U8",
                shape: &[1],
                data: &[1],
            }],
            None,
        );
        let bad_len = (buf.len() as u64 + 64) & !7;
        buf[0..8].copy_from_slice(&bad_len.to_le_bytes());
        assert!(matches!(parse_shard(&buf), Err(EngineError::InvalidPack(_))));

        let mut short = vec![0u8; 4];
        assert!(matches!(parse_shard(&short), Err(EngineError::InvalidPack(_))));
        short.clear();
        assert!(matches!(parse_shard(&short), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_header_len_overflow_and_alignment() {
        let valid = build_shard(
            &[TensorSpec {
                name: "x",
                dtype: "U8",
                shape: &[1],
                data: &[1],
            }],
            None,
        );
        // u64::MAX → 8 + len 오버플로 또는 파일 초과
        let mut overflow = valid.clone();
        overflow[0..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            parse_shard(&overflow),
            Err(EngineError::InvalidPack(_))
        ));
        // 8 미배수 헤더 길이(범위 내)
        let json = br#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let hlen = json.len() as u64;
        assert_ne!(hlen % 8, 0);
        let mut raw = Vec::new();
        raw.extend_from_slice(&hlen.to_le_bytes());
        raw.extend_from_slice(json);
        raw.push(0);
        assert!(matches!(parse_shard(&raw), Err(EngineError::InvalidPack(_))));
        // 헤더 길이 0
        let mut zero = valid.clone();
        zero[0..8].copy_from_slice(&0u64.to_le_bytes());
        assert!(matches!(parse_shard(&zero), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_bad_offsets_and_length_mismatch() {
        fn raw_with_header(header_json: &str, data: &[u8]) -> Vec<u8> {
            let mut h = header_json.as_bytes().to_vec();
            while h.len() % 8 != 0 {
                h.push(b' ');
            }
            let mut out = Vec::new();
            out.extend_from_slice(&(h.len() as u64).to_le_bytes());
            out.extend_from_slice(&h);
            out.extend_from_slice(data);
            out
        }

        // 끝 오프셋 > 데이터 크기
        let beyond = raw_with_header(
            r#"{"t":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
            &[1, 2],
        );
        assert!(matches!(parse_shard(&beyond), Err(EngineError::InvalidPack(_))));

        // 시작 > 끝
        let inverted = raw_with_header(
            r#"{"t":{"dtype":"U8","shape":[2],"data_offsets":[2,1]}}"#,
            &[1, 2, 3, 4],
        );
        assert!(matches!(parse_shard(&inverted), Err(EngineError::InvalidPack(_))));

        // u64 오프셋 오버플로/범위 초과
        let huge = raw_with_header(
            r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[18446744073709551615,18446744073709551615]}}"#,
            &[0; 4],
        );
        assert!(matches!(parse_shard(&huge), Err(EngineError::InvalidPack(_))));

        // 형상과 바이트 길이 불일치
        let mismatch = raw_with_header(
            r#"{"t":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
            &[0; 8],
        );
        assert!(matches!(parse_shard(&mismatch), Err(EngineError::InvalidPack(_))));

        // 알 수 없는 dtype
        let bad_dtype = raw_with_header(
            r#"{"t":{"dtype":"BAD","shape":[1],"data_offsets":[0,1]}}"#,
            &[0],
        );
        assert!(matches!(parse_shard(&bad_dtype), Err(EngineError::InvalidPack(_))));

        // 깨진 JSON
        let bad_json = raw_with_header("{not-json", &[]);
        assert!(matches!(parse_shard(&bad_json), Err(EngineError::InvalidPack(_))));

        // 차원 오버플로
        let dim_overflow = raw_with_header(
            r#"{"t":{"dtype":"U8","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#,
            &[],
        );
        assert!(matches!(parse_shard(&dim_overflow), Err(EngineError::InvalidPack(_))));
    }

    #[test]
    fn reject_missing_shard_and_bad_index() {
        let dir = temp_dir("badindex");
        write_file(
            &dir.join(INDEX_FILE_NAME),
            br#"{"weight_map":{"x":"missing.safetensors"}}"#,
        );
        assert!(matches!(
            SafetensorsPack::open(&dir),
            Err(EngineError::InvalidPack(_))
        ));

        // 경로 탈출 거부
        write_file(
            &dir.join(INDEX_FILE_NAME),
            br#"{"weight_map":{"x":"../escape.safetensors"}}"#,
        );
        assert!(matches!(
            SafetensorsPack::open(&dir),
            Err(EngineError::InvalidPack(_))
        ));

        // 인덱스에 있으나 샤드에 없는 텐서
        let shard = build_shard(
            &[TensorSpec {
                name: "other",
                dtype: "U8",
                shape: &[1],
                data: &[1],
            }],
            None,
        );
        write_file(&dir.join("s.safetensors"), &shard);
        write_file(
            &dir.join(INDEX_FILE_NAME),
            br#"{"weight_map":{"x":"s.safetensors"}}"#,
        );
        assert!(matches!(
            SafetensorsPack::open(&dir),
            Err(EngineError::InvalidPack(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }
}
