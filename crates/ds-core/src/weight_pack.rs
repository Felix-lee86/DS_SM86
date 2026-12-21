//! 통합 가중치 로더 [`WeightPack`]과 `.safetensors` → `.ds86` 스트리밍 변환기.
//!
//! - 파일 매직(`DS86PACK`, `BASALTMF`) 또는 확장자/디렉터리(`model.safetensors.index.json`)
//!   로 포맷을 자동 감지한다.
//! - 변환기는 텐서를 1개씩 읽어 즉시 기록하므로 메모리 사용량이 O(1 텐서)에 머문다.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde_json::Value;

use crate::basalt_pack::{self, BasaltPack, TensorMeta};
use crate::ds86_pack::{self, Ds86PackReader, Ds86PackWriter};
use crate::error::{EngineError, Result};
use crate::safetensors_pack::{SafeTensorMeta, SafetensorsPack};

/// 통합 가중치 팩. 파일 매직/경로 형태로 자동 감지해 투명하게 로드한다.
#[derive(Debug)]
pub enum WeightPack {
    Ds86(Ds86PackReader),
    Basalt(BasaltPack),
    Safetensors(SafetensorsPack),
}

/// `WeightPack`에서 조회한 텐서 메타데이터 참조.
#[derive(Debug, Clone, Copy)]
pub enum WeightTensorMeta<'a> {
    /// `.ds86` 또는 `.basalt` 공통 메타데이터.
    Pack(&'a TensorMeta),
    /// `.safetensors` 메타데이터.
    Safetensors(&'a SafeTensorMeta),
}

impl<'a> WeightTensorMeta<'a> {
    /// 텐서 이름.
    pub fn name(&self) -> &str {
        match self {
            Self::Pack(t) => &t.name,
            Self::Safetensors(t) => &t.name,
        }
    }

    /// 텐서 형상.
    pub fn shape(&self) -> &[u64] {
        match self {
            Self::Pack(t) => &t.shape,
            Self::Safetensors(t) => &t.shape,
        }
    }

    /// 텐서 데이터 바이트 길이.
    pub fn byte_len(&self) -> u64 {
        match self {
            Self::Pack(t) => t.byte_len,
            Self::Safetensors(t) => t.byte_len,
        }
    }
}

impl WeightPack {
    /// 경로의 포맷을 자동 감지해 적절한 팩으로 연다.
    ///
    /// 1. 디렉터리(또는 `.json`/`.safetensors` 확장자) → `.safetensors`(단일/멀티샤드)
    /// 2. 파일 매직 `DS86PACK` → `.ds86`
    /// 3. 파일 매직 `BASALTMF` → `.basalt`
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let meta = fs::metadata(path).map_err(|e| {
            EngineError::InvalidPack(format!("팩 경로 접근 실패({}): {e}", path.display()))
        })?;

        if meta.is_dir() {
            return Ok(Self::Safetensors(SafetensorsPack::open(path)?));
        }

        if meta.len() >= 8 {
            let mut file = File::open(path).map_err(|e| {
                EngineError::InvalidPack(format!("팩 파일 열기 실패({}): {e}", path.display()))
            })?;
            let mut magic = [0u8; 8];
            file.read_exact(&mut magic).map_err(|e| {
                EngineError::InvalidPack(format!("팩 매직 읽기 실패({}): {e}", path.display()))
            })?;
            if magic == ds86_pack::MAGIC {
                return Ok(Self::Ds86(Ds86PackReader::open(path)?));
            }
            if magic == basalt_pack::MAGIC {
                return Ok(Self::Basalt(BasaltPack::open(path)?));
            }
        }

        match path.extension().and_then(|e| e.to_str()) {
            Some("safetensors") | Some("json") => {
                Ok(Self::Safetensors(SafetensorsPack::open(path)?))
            }
            _ => Err(EngineError::InvalidPack(format!(
                "알 수 없는 가중치 팩 형식(매직/확장자 미일치): {}",
                path.display()
            ))),
        }
    }

    /// 팩 메타데이터(JSON). `.ds86`/`.basalt` v2에서 제공, 그 외 `None`.
    pub fn metadata(&self) -> Option<&Value> {
        match self {
            Self::Ds86(p) => Some(p.metadata()),
            Self::Basalt(p) => p.metadata(),
            Self::Safetensors(_) => None,
        }
    }

    /// 전체 텐서 이름 목록.
    pub fn tensor_names(&self) -> Vec<&str> {
        match self {
            Self::Ds86(p) => p.tensors().iter().map(|t| t.name.as_str()).collect(),
            Self::Basalt(p) => p.tensors().iter().map(|t| t.name.as_str()).collect(),
            Self::Safetensors(p) => p.tensors().map(|t| t.name.as_str()).collect(),
        }
    }

    /// 이름으로 텐서 메타데이터 조회.
    pub fn get_tensor(&self, name: &str) -> Option<WeightTensorMeta<'_>> {
        match self {
            Self::Ds86(p) => p.get_tensor(name).map(WeightTensorMeta::Pack),
            Self::Basalt(p) => p.get_tensor(name).map(WeightTensorMeta::Pack),
            Self::Safetensors(p) => p.get_tensor(name).map(WeightTensorMeta::Safetensors),
        }
    }

    /// 이름으로 텐서 바이트 슬라이스 조회.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        match self {
            Self::Ds86(p) => p.tensor_bytes(name),
            Self::Basalt(p) => p.tensor_bytes(name),
            Self::Safetensors(p) => p.tensor_bytes(name),
        }
    }
}

/// `.safetensors`(단일 파일/멀티샤드 디렉터리)를 `.ds86`으로 무손실 변환한다.
///
/// 텐서를 하나씩 읽어 즉시 [`Ds86PackWriter`]로 흘려보내므로 대형 모델에서도
/// 전체 텐서를 메모리에 쌓지 않는다. `DType`으로 표현할 수 없는 safetensors
/// dtype(Bool/U16 등)은 [`EngineError::InvalidConfig`]로 거부한다.
pub fn convert_safetensors_to_ds86(
    src_path: impl AsRef<Path>,
    dst_path: impl AsRef<Path>,
    metadata: Value,
) -> Result<()> {
    let src = SafetensorsPack::open(src_path)?;
    let mut writer = Ds86PackWriter::create(dst_path, metadata)?;
    for t in src.tensors() {
        let dtype = t.dtype.to_basalt_dtype().ok_or_else(|| {
            EngineError::InvalidConfig(format!(
                "텐서 '{}': .ds86 DType으로 변환할 수 없는 dtype {}",
                t.name,
                t.dtype.name()
            ))
        })?;
        let bytes = src.tensor_bytes(&t.name).ok_or_else(|| {
            EngineError::InvalidPack(format!("텐서 '{}' 데이터 조회 실패", t.name))
        })?;
        writer.write_tensor(&t.name, dtype, &t.shape, bytes)?;
    }
    writer.finish()
}

/// `.basalt`(v1/v2) 팩을 `.ds86`으로 무손실 스트리밍 변환한다.
///
/// 각 텐서를 mmap 슬라이스에서 읽어 즉시 [`Ds86PackWriter`]로 기록하므로
/// 대형 모델에서도 메모리 사용량이 O(1 텐서)에 머문다. `.basalt` v2의 `meta`
/// JSON에서 `tensors`를 제외한 메타데이터를 보존하고, 내장 토크나이저
/// (`tokenizer/*` 등 UTF-8 섹션)는 `.ds86` 메타데이터의 `tokenizer_sections`
/// 객체로 함께 저장해 서버가 `.ds86`만으로 토크나이저를 복원할 수 있게 한다.
pub fn convert_basalt_to_ds86(
    src_path: impl AsRef<Path>,
    dst_path: impl AsRef<Path>,
    metadata: Value,
) -> Result<()> {
    let src = BasaltPack::open(src_path)?;
    let mut meta_obj = match metadata {
        Value::Object(obj) => obj,
        _ => {
            return Err(EngineError::InvalidConfig(
                ".ds86 확장 메타데이터는 JSON 객체여야 함".into(),
            ))
        }
    };
    if let Some(src_meta) = src.metadata().and_then(|v| v.as_object()) {
        for (key, value) in src_meta {
            if matches!(key.as_str(), "tensors" | "format" | "version") {
                continue;
            }
            meta_obj
                .entry(key.clone())
                .or_insert_with(|| value.clone());
        }
    }
    let mut tokenizer_sections = serde_json::Map::new();
    for section in src.sections() {
        let is_tokenizer_section = section.name.starts_with("tokenizer/")
            || matches!(
                section.name.as_str(),
                "tokenizer.json" | "vocab.json" | "merges.txt"
            );
        if !is_tokenizer_section {
            continue;
        }
        if let Some(bytes) = src.section_bytes(&section.name) {
            if let Ok(text) = std::str::from_utf8(bytes) {
                tokenizer_sections.insert(
                    section.name.clone(),
                    Value::String(text.to_string()),
                );
            }
        }
    }
    if !tokenizer_sections.is_empty() {
        meta_obj.insert(
            "tokenizer_sections".into(),
            Value::Object(tokenizer_sections),
        );
    }

    let mut writer = Ds86PackWriter::create(dst_path, Value::Object(meta_obj))?;
    for t in src.tensors() {
        let bytes = src.tensor_bytes(&t.name).ok_or_else(|| {
            EngineError::InvalidPack(format!("텐서 '{}' 데이터 조회 실패", t.name))
        })?;
        writer.write_tensor(&t.name, t.dtype, &t.shape, bytes)?;
    }
    writer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basalt_pack::DType;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::io::Write;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ds_core_weight_pack_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_file(path: &Path, bytes: &[u8]) {
        let mut f = File::create(path).unwrap();
        f.write_all(bytes).unwrap();
    }

    /// 단일 `.safetensors` 버퍼 생성(헤더 길이는 8바이트 정렬).
    fn build_safetensors(tensors: &[(&str, &str, &[u64], &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                name.to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        out
    }

    /// 최소 `.basalt` 팩 버퍼 생성(텐서 1개, 64KiB 헤더 + 256B 정렬 데이터).
    fn build_basalt(name: &str, dtype: DType, shape: &[u64], data: &[u8]) -> Vec<u8> {
        let header_size = basalt_pack::HEADER_SIZE as usize;
        let data_offset = header_size; // 65536 = 256 * 256
        let mut buf = vec![0u8; data_offset + data.len()];
        buf[0..8].copy_from_slice(&basalt_pack::MAGIC);
        buf[8..12].copy_from_slice(&basalt_pack::FORMAT_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&basalt_pack::HEADER_SIZE.to_le_bytes());
        buf[16..20].copy_from_slice(&1u32.to_le_bytes());
        buf[20..24].copy_from_slice(&basalt_pack::TABLE_OFFSET.to_le_bytes());
        buf[24..28].copy_from_slice(&basalt_pack::TABLE_ENTRY_SIZE.to_le_bytes());
        buf[32..40].copy_from_slice(&(data_offset as u64).to_le_bytes());

        let entry = basalt_pack::TABLE_OFFSET as usize;
        let nb = name.as_bytes();
        buf[entry..entry + nb.len()].copy_from_slice(nb);
        buf[entry + 76..entry + 78].copy_from_slice(&dtype.tag().to_le_bytes());
        buf[entry + 78] = shape.len() as u8;
        for (i, &dim) in shape.iter().enumerate() {
            let off = entry + 80 + i * 8;
            buf[off..off + 8].copy_from_slice(&dim.to_le_bytes());
        }
        buf[entry + 112..entry + 120].copy_from_slice(&(data_offset as u64).to_le_bytes());
        buf[entry + 120..entry + 128].copy_from_slice(&(data.len() as u64).to_le_bytes());
        buf[data_offset..].copy_from_slice(data);
        buf
    }

    #[test]
    fn open_autodetects_ds86() {
        let dir = temp_dir("ds86");
        let path = dir.join("model.ds86");
        let payload: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
        let mut writer =
            Ds86PackWriter::create(&path, json!({"arch": "test"})).unwrap();
        writer
            .write_tensor("blk.0.weight", DType::Bf16, &[4, 8], &payload)
            .unwrap();
        writer.finish().unwrap();

        let pack = WeightPack::open(&path).unwrap();
        assert!(matches!(pack, WeightPack::Ds86(_)));
        assert_eq!(pack.tensor_names(), vec!["blk.0.weight"]);
        let meta = pack.get_tensor("blk.0.weight").unwrap();
        assert_eq!(meta.name(), "blk.0.weight");
        assert_eq!(meta.shape(), &[4, 8]);
        assert_eq!(meta.byte_len(), 64);
        assert_eq!(pack.tensor_bytes("blk.0.weight"), Some(payload.as_slice()));
        assert_eq!(pack.tensor_bytes("missing"), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_autodetects_basalt() {
        let dir = temp_dir("basalt");
        let path = dir.join("model.basalt");
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        write_file(&path, &build_basalt("fc.weight", DType::Fp32, &[2], &data));

        let pack = WeightPack::open(&path).unwrap();
        assert!(matches!(pack, WeightPack::Basalt(_)));
        assert_eq!(pack.tensor_names(), vec!["fc.weight"]);
        let meta = pack.get_tensor("fc.weight").unwrap();
        assert_eq!(meta.shape(), &[2]);
        assert_eq!(meta.byte_len(), 8);
        assert_eq!(pack.tensor_bytes("fc.weight"), Some(&data[..]));
        let _ = fs::remove_dir_all(&dir);
    }

    /// 최소 `.basalt` v2 팩 버퍼 생성(meta + gguf + tokenizer 섹션, F32 텐서 1개).
    fn build_basalt_v2(name: &str, shape: &[u64], data: &[u8]) -> Vec<u8> {
        let gguf_off: usize = 8192;
        let gguf_len: usize = 4096;
        let meta_off: usize = gguf_off + gguf_len;
        let tokenizer = br#"{"model":{"vocab":{"a":0}}}"#;
        let meta = serde_json::to_vec(&json!({
            "format": "basalt",
            "version": 2,
            "name": "weight-pack-v2",
            "arch": "testarch",
            "tensors": {
                name: {
                    "type": "F32",
                    "type_id": 0,
                    "shape": shape,
                    "bytes": data.len(),
                    "offset": 0,
                }
            }
        }))
        .unwrap();
        let tokenizer_off = meta_off + meta.len();
        let total = tokenizer_off + tokenizer.len();
        let mut buf = vec![0u8; total];
        buf[0..8].copy_from_slice(&basalt_pack::MAGIC);
        buf[8..12].copy_from_slice(&basalt_pack::FORMAT_VERSION_V2.to_le_bytes());
        buf[12..16].copy_from_slice(&3u32.to_le_bytes());
        buf[16..24].copy_from_slice(&(total as u64).to_le_bytes());
        buf[32..64].copy_from_slice(&[0x11; 32]);

        let write_section = |buf: &mut Vec<u8>, idx: usize, sec: &str, off: u64, len: u64| {
            let e = basalt_pack::V2_HEADER_SIZE + idx * basalt_pack::V2_ENTRY_SIZE;
            buf[e..e + sec.len()].copy_from_slice(sec.as_bytes());
            buf[e + 64..e + 72].copy_from_slice(&off.to_le_bytes());
            buf[e + 72..e + 80].copy_from_slice(&len.to_le_bytes());
        };
        write_section(&mut buf, 0, "gguf", gguf_off as u64, gguf_len as u64);
        write_section(&mut buf, 1, "meta", meta_off as u64, meta.len() as u64);
        write_section(
            &mut buf,
            2,
            "tokenizer/tokenizer.json",
            tokenizer_off as u64,
            tokenizer.len() as u64,
        );
        buf[gguf_off..gguf_off + data.len()].copy_from_slice(data);
        buf[meta_off..tokenizer_off].copy_from_slice(&meta);
        buf[tokenizer_off..].copy_from_slice(tokenizer);
        buf
    }

    #[test]
    fn open_autodetects_basalt_v2() {
        let dir = temp_dir("basalt_v2");
        let path = dir.join("model-v2.basalt");
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        write_file(&path, &build_basalt_v2("fc.weight", &[4], &data));

        let pack = WeightPack::open(&path).unwrap();
        assert!(matches!(pack, WeightPack::Basalt(_)));
        assert_eq!(pack.tensor_names(), vec!["fc.weight"]);
        let meta = pack.get_tensor("fc.weight").unwrap();
        assert_eq!(meta.name(), "fc.weight");
        assert_eq!(meta.shape(), &[4]);
        assert_eq!(meta.byte_len(), 16);
        assert_eq!(pack.tensor_bytes("fc.weight"), Some(&data[..]));
        assert_eq!(
            pack.metadata().and_then(|m| m["arch"].as_str()),
            Some("testarch")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_autodetects_safetensors_file_and_sharded_dir() {
        let dir = temp_dir("safe");
        let data_a = [0xAAu8; 8];
        let data_b = [0x55u8; 4];

        // 단일 파일 매직 미일치 → 확장자로 safetensors 감지
        let single = dir.join("single.safetensors");
        let buf = build_safetensors(&[
            ("a.weight", "BF16", &[4], &data_a),
            ("b.weight", "F32", &[1], &data_b),
        ]);
        write_file(&single, &buf);

        let pack = WeightPack::open(&single).unwrap();
        assert!(matches!(pack, WeightPack::Safetensors(_)));
        assert_eq!(pack.tensor_names(), vec!["a.weight", "b.weight"]);
        assert_eq!(pack.get_tensor("a.weight").unwrap().byte_len(), 8);
        assert_eq!(pack.tensor_bytes("a.weight"), Some(&data_a[..]));
        assert_eq!(pack.tensor_bytes("b.weight"), Some(&data_b[..]));

        // 멀티샤드 디렉터리(model.safetensors.index.json) 자동 감지
        let shard_dir = temp_dir("safe_shards");
        write_file(
            &shard_dir.join("model-00001-of-00002.safetensors"),
            &build_safetensors(&[("x", "BF16", &[4], &data_a)]),
        );
        write_file(
            &shard_dir.join("model-00002-of-00002.safetensors"),
            &build_safetensors(&[("y", "F32", &[1], &data_b)]),
        );
        write_file(
            &shard_dir.join(crate::safetensors_pack::INDEX_FILE_NAME),
            br#"{"weight_map":{"x":"model-00001-of-00002.safetensors","y":"model-00002-of-00002.safetensors"}}"#,
        );

        let pack = WeightPack::open(&shard_dir).unwrap();
        assert!(matches!(pack, WeightPack::Safetensors(_)));
        assert_eq!(pack.tensor_names(), vec!["x", "y"]);
        assert_eq!(pack.tensor_bytes("x"), Some(&data_a[..]));
        assert_eq!(pack.tensor_bytes("y"), Some(&data_b[..]));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&shard_dir);
    }

    #[test]
    fn convert_safetensors_to_ds86_is_byte_lossless() {
        let dir = temp_dir("convert");
        let src_path = dir.join("model.safetensors");
        let dst_path = dir.join("model.ds86");

        let bf16_bytes: Vec<u8> = (0..96).map(|i| (i * 7 + 1) as u8).collect();
        let f8_bytes: Vec<u8> = (0..48).map(|i| (255 - i * 5) as u8).collect();
        let f32_bytes: Vec<u8> = (0..32).map(|i| (i * 11) as u8).collect();
        let src_buf = build_safetensors(&[
            ("blk.0.attn_q.weight", "BF16", &[6, 8], &bf16_bytes),
            ("blk.0.attn_k.weight", "F8_E4M3", &[4, 12], &f8_bytes),
            ("blk.0.norm.weight", "F32", &[8], &f32_bytes),
        ]);
        write_file(&src_path, &src_buf);

        let metadata = json!({"arch": "synthetic", "source": "safetensors"});
        convert_safetensors_to_ds86(&src_path, &dst_path, metadata.clone()).unwrap();

        // Ds86PackReader 직접 검증
        let reader = Ds86PackReader::open(&dst_path).unwrap();
        assert_eq!(&reader.metadata()["arch"], "synthetic");
        assert_eq!(reader.len(), 3);
        assert_eq!(reader.get_tensor("blk.0.attn_q.weight").unwrap().dtype, DType::Bf16);
        assert_eq!(reader.get_tensor("blk.0.attn_k.weight").unwrap().dtype, DType::MxFp8);
        assert_eq!(reader.get_tensor("blk.0.norm.weight").unwrap().dtype, DType::Fp32);

        // WeightPack 투명 로드 후 바이트 단위 완전 일치
        let pack = WeightPack::open(&dst_path).unwrap();
        assert!(matches!(pack, WeightPack::Ds86(_)));
        let mut names = pack.tensor_names();
        names.sort_unstable();
        let mut expected = vec![
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.norm.weight",
        ];
        expected.sort_unstable();
        assert_eq!(names, expected);
        assert_eq!(pack.tensor_bytes("blk.0.attn_q.weight"), Some(bf16_bytes.as_slice()));
        assert_eq!(pack.tensor_bytes("blk.0.attn_k.weight"), Some(f8_bytes.as_slice()));
        assert_eq!(pack.tensor_bytes("blk.0.norm.weight"), Some(f32_bytes.as_slice()));
        assert_eq!(pack.get_tensor("blk.0.attn_q.weight").unwrap().shape(), &[6, 8]);
        assert_eq!(pack.get_tensor("blk.0.attn_k.weight").unwrap().shape(), &[4, 12]);
        assert_eq!(pack.get_tensor("blk.0.norm.weight").unwrap().shape(), &[8]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn convert_basalt_v2_to_ds86_preserves_tensors_metadata_and_tokenizer() {
        let dir = temp_dir("convert_basalt");
        let src_path = dir.join("model.basalt");
        let dst_path = dir.join("model.ds86");
        let data: Vec<u8> = (0..64).map(|i| (i * 5 + 3) as u8).collect();
        write_file(&src_path, &build_basalt_v2("fc.weight", &[8, 2], &data));

        let metadata = json!({
            "model": "test-model",
            "format": "ds86",
            "converter": "ds-pack",
        });
        convert_basalt_to_ds86(&src_path, &dst_path, metadata).unwrap();

        let reader = Ds86PackReader::open(&dst_path).unwrap();
        assert_eq!(reader.metadata()["model"], "test-model");
        assert_eq!(reader.metadata()["format"], "ds86");
        assert_eq!(reader.metadata()["arch"], "testarch");
        assert_eq!(reader.metadata()["name"], "weight-pack-v2");
        assert_eq!(
            reader.metadata()["tokenizer_sections"]["tokenizer/tokenizer.json"],
            "{\"model\":{\"vocab\":{\"a\":0}}}"
        );
        assert_eq!(reader.len(), 1);
        let t = reader.get_tensor("fc.weight").unwrap();
        assert_eq!(t.dtype, DType::Fp32);
        assert_eq!(t.shape, vec![8, 2]);
        assert_eq!(t.byte_len, 64);
        assert_eq!(reader.tensor_bytes("fc.weight"), Some(data.as_slice()));

        let pack = WeightPack::open(&dst_path).unwrap();
        assert!(matches!(pack, WeightPack::Ds86(_)));
        assert_eq!(pack.tensor_bytes("fc.weight"), Some(data.as_slice()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn convert_rejects_unsupported_dtype() {
        let dir = temp_dir("convert_bad");
        let src_path = dir.join("bad.safetensors");
        let dst_path = dir.join("bad.ds86");
        write_file(
            &src_path,
            &build_safetensors(&[("u8_tensor", "U8", &[4], &[1, 2, 3, 4])]),
        );
        let err = convert_safetensors_to_ds86(&src_path, &dst_path, json!({})).unwrap_err();
        assert!(matches!(err, EngineError::InvalidConfig(_)));
        let _ = fs::remove_dir_all(&dir);
    }
}
