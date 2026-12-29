//! `registry!` 매크로 기반 정적 enum 디스패치.
//!
//! 런타임 `.so`/`dyn` vtable 및 힙 할당 없이 `match` 1회로 단형화 루프에 진입한다.
//! 신규 모델 등록은 아래 `registry!` 호출에 1줄만 추가한다.

pub mod hy41;
pub mod muse_glimmer;
pub mod qwen4;

#[macro_export]
macro_rules! registry {
    ($( $variant:ident => $module:ident ),* $(,)?) => {
        /// 등록된 모델 아키텍처 목록(컴파일 타임 고정).
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum ModelKind {
            $( $variant ),*
        }

        /// 로드된 모델 인스턴스(정적 enum, vtable 0개).
        #[derive(Debug)]
        pub enum LoadedModel {
            $(
                $variant(
                    <$crate::models::$module::Plugin as $crate::contract::ModelArch>::Weights
                ),
            )*
        }

        impl ModelKind {
            /// 아키텍처 식별자 문자열로 1회 분기.
            pub fn from_arch_id(arch_id: &str) -> Option<Self> {
                match arch_id {
                    $( stringify!($variant) => Some(Self::$variant), )*
                    _ => None,
                }
            }

            /// 아키텍처 식별자 반환.
            pub fn arch_id(self) -> &'static str {
                match self {
                    $( Self::$variant => stringify!($variant), )*
                }
            }

            /// 등록된 플러그인 폴더 이름 목록.
            pub const PLUGIN_MODULES: &'static [&'static str] = &[ $( stringify!($module) ),* ];

            /// 정적 단형화 디스패치: 할당 전 메모리 예산 산출.
            pub fn plan_memory(
                self,
                pack: &::ds_core::PackHeader,
                cfg: &$crate::contract::RuntimeConfig,
            ) -> ::ds_core::Result<::ds_core::MemoryBudget> {
                match self {
                    $(
                        Self::$variant => <$crate::models::$module::Plugin as $crate::contract::ModelArch>::plan_memory(pack, cfg),
                    )*
                }
            }

            /// 정적 단형화 디스패치: 모델 로드 1회.
            pub fn load(
                self,
                pack: &::ds_core::PackHeader,
                cfg: &$crate::contract::RuntimeConfig,
            ) -> ::ds_core::Result<LoadedModel> {
                match self {
                    $(
                        Self::$variant => <$crate::models::$module::Plugin as $crate::contract::ModelArch>::load(pack, cfg)
                            .map(|(weights, _plan, _state)| LoadedModel::$variant(weights)),
                    )*
                }
            }
        }
    };
}

crate::registry! {
    Muse => muse_glimmer,
    Qwen4 => qwen4,
    Hy41 => hy41,
}

use std::path::{Path, PathBuf};

use ds_core::fitq2_pack::{detect_fitq_format, Fitq2Manifest, FitqFormatVersion};

/// `model_type` 문자열을 [`ModelKind`]로 매핑한다(`hy_v4_flash`/`hy41*` → `Hy41`,
/// `qwen4*` → `Qwen4`, `muse*` → `Muse`).
pub fn model_kind_from_model_type(model_type: &str) -> Option<ModelKind> {
    let lower = model_type.trim().to_ascii_lowercase();
    if lower.contains("hy_v4_flash") || lower.starts_with("hy41") {
        Some(ModelKind::Hy41)
    } else if lower.starts_with("qwen4") {
        Some(ModelKind::Qwen4)
    } else if lower.starts_with("muse") {
        Some(ModelKind::Muse)
    } else {
        None
    }
}

/// 경로가 FITQ 2.0 체크포인트 디렉토리(`fitq_manifest.json` 포함) 또는
/// `fitq_manifest.json` 파일 직접 지정이면 체크포인트 디렉토리를 반환한다.
pub fn resolve_fitq2_dir(path: &Path) -> Option<PathBuf> {
    if path.is_file()
        && path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("fitq_manifest.json"))
    {
        return ds_core::paths::parent_or_cwd(path).map(Path::to_path_buf);
    }
    if path.is_dir() && detect_fitq_format(path) == FitqFormatVersion::V2 {
        return Some(path.to_path_buf());
    }
    None
}

/// 경로의 FITQ 포맷 버전을 감지한다(`fitq_manifest.json` 존재 → `2`, 그 외 `1`).
pub fn detect_fitq_version(path: &Path) -> u32 {
    if resolve_fitq2_dir(path).is_some() {
        return 2;
    }
    if path.is_dir() && detect_fitq_format(path) == FitqFormatVersion::V2 {
        return 2;
    }
    1
}

/// FITQ 2.0 디렉토리에서 비전 텐서만 담은 샤드(인덱스, 파일 경로, 양자화 포함 여부)를 찾는다.
fn find_fitq2_vision_shard_info(dir: &Path, v: &serde_json::Value) -> Option<(PathBuf, bool)> {
    let shards = v.get("meta")?.get("shards")?.as_array()?;
    let tensors = v.get("tensors")?.as_object()?;
    shards.iter().enumerate().find_map(|(i, sh)| {
        let mut any = false;
        let mut has_non_exact = false;
        for (name, t) in tensors.iter() {
            if t.get("shard").and_then(serde_json::Value::as_u64) != Some(i as u64) {
                continue;
            }
            any = true;
            let is_vis = t.get("role").and_then(serde_json::Value::as_str) == Some("vision")
                || ds_cuda::is_muse_vision_tensor(name);
            if !is_vis {
                return None;
            }
            if matches!(t.get("kind").and_then(serde_json::Value::as_str), Some(k) if k != "exact") {
                has_non_exact = true;
            }
        }
        if !any {
            return None;
        }
        let p = dir.join(sh.get("file")?.as_str()?);
        p.is_file().then_some((p, has_non_exact))
    })
}

/// FITQ 2.0 디렉토리에서 비전 로더 입력 경로를 찾는다.
/// - 모든 비전 텐서가 `exact` BF16이면 해당 `.safetensors` 샤드 경로를 반환한다.
/// - `packed`(`fq6` 등) 비전 텐서가 포함되면 `fitq_manifest.json` 경로를 반환해 온디맨드 역양자화 로더를 사용한다.
pub fn fitq2_vision_shard(dir: &Path) -> Option<PathBuf> {
    let manifest_path = dir.join("fitq_manifest.json");
    let raw = std::fs::read(&manifest_path).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    let (shard_path, has_non_exact) = find_fitq2_vision_shard_info(dir, &v)?;
    if has_non_exact {
        Some(manifest_path)
    } else {
        Some(shard_path)
    }
}

/// FITQ 2.0 Muse의 텍스트 상주 VRAM 가중치 추정(바이트): 샤드 합 − 비전 샤드 − (exact BF16 head면) 호스트 임베딩.
/// 24 GB 기동 전에 프리필 행·Near KV 기본값을 정하는 데 쓴다.
pub fn fitq2_muse_resident_bytes(dir: &Path) -> Option<u64> {
    let raw = std::fs::read(dir.join("fitq_manifest.json")).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    let meta = v.get("meta")?;
    let total: u64 = meta
        .get("shards")?
        .as_array()?
        .iter()
        .filter_map(|s| s.get("bytes").and_then(serde_json::Value::as_u64))
        .sum();
    let vision = find_fitq2_vision_shard_info(dir, &v)
        .and_then(|(p, _)| std::fs::metadata(p).ok())
        .map_or(0, |m| m.len());
    let tensors = v.get("tensors")?.as_object()?;
    let exact_bf16_bytes = |name: &str| -> Option<u64> {
        let t = tensors.get(name)?;
        (t.get("kind")?.as_str()? == "exact" && t.get("dtype")?.as_str()? == "BF16").then(|| {
            t.get("shape")
                .and_then(serde_json::Value::as_array)
                .map_or(0, |s| s.iter().filter_map(serde_json::Value::as_u64).product::<u64>() * 2)
        })
    };
    let names = meta.get("names")?;
    let head = names.get("head")?.as_str()?;
    let embed = names.get("embedding")?.as_str()?;
    let host_embed = exact_bf16_bytes(head).map_or(0, |_| exact_bf16_bytes(embed).unwrap_or(0));
    Some(total.saturating_sub(vision).saturating_sub(host_embed))
}

/// FITQ 2.0 `fitq_manifest.json`의 `Fitq2Manifest::model_type()`으로 아키텍처를 판별한다.
pub fn detect_model_kind_from_fitq2_manifest(path: &Path) -> Option<ModelKind> {
    let dir = resolve_fitq2_dir(path)?;
    let manifest_path = dir.join("fitq_manifest.json");
    let raw_bytes = std::fs::read(&manifest_path).ok()?;
    let val: serde_json::Value = serde_json::from_slice(&raw_bytes).ok()?;
    if let Ok(manifest) = Fitq2Manifest::parse(&val) {
        if let Some(mt) = manifest.model_type() {
            if let Some(kind) = model_kind_from_model_type(mt) {
                return Some(kind);
            }
        }
    }
    // 경량 매니페스트(샤드 미기재 등) 폴백: meta.model.model_type / meta.model_type
    let meta = val.get("meta")?.as_object()?;
    let mt = meta
        .get("model")
        .and_then(|m| m.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .or_else(|| meta.get("model_type").and_then(serde_json::Value::as_str))?;
    model_kind_from_model_type(mt)
}

/// `.fitq` 파일 경로이거나 `default_name`(`model.fitq`/`drafter.fitq`)을 담은 디렉토리면
/// 실제 FITQ 1.0 `.fitq` 파일 경로를 돌려준다.
pub fn resolve_fitq1_file(path: &Path, default_name: &str) -> Option<PathBuf> {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("fitq"))
    {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        let candidate = path.join(default_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// FITQ 1.0 컨테이너 헤더 앞부분의 `"model_type"` 필드로 모델 아키텍처를 판별한다.
pub fn detect_model_kind_from_fitq1_header(fitq_path: &Path) -> Option<ModelKind> {
    use std::io::Read;
    let mut f = std::fs::File::open(fitq_path).ok()?;
    let mut prefix = [0u8; 16];
    f.read_exact(&mut prefix).ok()?;
    if &prefix[0..4] != b"FITQ" {
        return None;
    }
    let header_len = u64::from_le_bytes(prefix[8..16].try_into().ok()?);
    let read_len = header_len.min(65_536) as usize;
    let mut buf = vec![0u8; read_len];
    f.read_exact(&mut buf).ok()?;
    let text = std::str::from_utf8(&buf).ok()?;
    let idx = text.find("\"model_type\"")?;
    let after = text[idx + "\"model_type\"".len()..].trim_start();
    let after = after.strip_prefix(':')?.trim_start();
    let after = after.strip_prefix('"')?;
    let end = after.find('"')?;
    model_kind_from_model_type(&after[..end])
}

/// 모델 경로에서 `(ModelKind, fitq_version)`을 100% 자동 판별한다.
///
/// 우선순위:
/// 1. FITQ 2.0(`fitq_manifest.json`) → `Fitq2Manifest::model_type()` (`fitq_version = 2`)
/// 2. FITQ 1.0(`*.fitq` / `model.fitq`) → 헤더 `"model_type"` (`fitq_version = 1`)
/// 3. `config.json` / `meta.toml` / 경로명 폴백 (`config.json`의 `model_type` 포함)
pub fn detect_model_kind_and_fitq_version(model_path: Option<&str>) -> (ModelKind, u32) {
    let Some(raw) = model_path.filter(|s| !s.trim().is_empty()) else {
        return (ModelKind::Muse, 1);
    };
    let path = Path::new(raw);
    let fitq_version = detect_fitq_version(path);

    // 1차(정본): FITQ 2.0 manifest
    if fitq_version == 2 {
        if let Some(kind) = detect_model_kind_from_fitq2_manifest(path) {
            return (kind, 2);
        }
    }

    // 2차(정본): FITQ 1.0 바이너리 헤더
    if let Some(fitq1) = resolve_fitq1_file(path, "model.fitq") {
        if let Some(kind) = detect_model_kind_from_fitq1_header(&fitq1) {
            return (kind, fitq_version);
        }
    }

    // 3차 폴백: config.json / meta.toml / 경로명
    let dir = if path.is_file() {
        ds_core::paths::parent_or_cwd(path).unwrap_or(path)
    } else {
        path
    };
    let mut is_hy41 = raw.to_ascii_lowercase().contains("hy_v4_flash")
        || raw.to_ascii_lowercase().contains("hy41")
        || dir
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| {
                let lower = s.to_ascii_lowercase();
                lower.contains("hy_v4_flash") || lower.contains("hy41")
            });
    let mut is_qwen4 = raw.to_ascii_lowercase().contains("qwen4")
        || dir
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.to_ascii_lowercase().contains("qwen4"));
    for name in ["config.json", "meta.toml"] {
        if let Ok(text) = std::fs::read_to_string(dir.join(name)) {
            let lower = text.to_ascii_lowercase();
            if lower.contains("hy_v4_flash") || lower.contains("hy41") {
                is_hy41 = true;
            }
            if lower.contains("qwen4") {
                is_qwen4 = true;
            }
        }
    }
    let kind = if is_hy41 {
        ModelKind::Hy41
    } else if is_qwen4 {
        ModelKind::Qwen4
    } else {
        ModelKind::Muse
    };
    (kind, fitq_version)
}

#[cfg(test)]
mod format_detect_tests {
    use super::*;
    use ds_core::fitq2_pack::compute_weights_sha256;
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ds_models_fmt_{}_{}_{tag}",
            std::process::id(),
            ns
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_valid_fitq2_manifest(dir: &Path, model_type: &str) {
        let zero_sha = "0000000000000000000000000000000000000000000000000000000000000000";
        let mut tensors = serde_json::Map::new();
        tensors.insert(
            "model.norm.weight".to_string(),
            json!({
                "kind": "exact",
                "layer": -1,
                "dtype": "BF16",
                "parts": { "data": "model.norm.weight" },
                "role": "norm",
                "shape": [16],
                "shard": 0
            }),
        );
        let mut sha_map = BTreeMap::new();
        sha_map.insert("model.norm.weight".to_string(), zero_sha.to_string());
        let wsha = compute_weights_sha256(&tensors, &sha_map).unwrap();
        let manifest = json!({
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {
                "snapshot": "2.0",
                "partial": null,
                "a8_block_size": 128,
                "names": {
                    "layers": "model.layers.",
                    "embedding": "model.embed_tokens.weight",
                    "head": "lm_head.weight",
                    "experts": "mlp.experts."
                },
                "model": {
                    "model_type": model_type,
                    "config_sha256": zero_sha
                },
                "shards": [
                    {
                        "file": "model-00001-of-00001.safetensors",
                        "bytes": 512,
                        "data_offset": 256,
                        "sha256": zero_sha
                    }
                ],
                "weights_sha256": wsha,
                "signature": zero_sha,
                "tensor_sha256": sha_map
            },
            "tensors": tensors
        });
        assert!(
            Fitq2Manifest::parse(&manifest).is_ok(),
            "테스트 매니페스트는 규범 Fitq2Manifest::parse를 통과해야 함"
        );
        std::fs::write(
            dir.join("fitq_manifest.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn detects_fitq2_qwen4_and_muse_regardless_of_dir_name() {
        let dir_q = make_temp_dir("neutral_a");
        write_valid_fitq2_manifest(&dir_q, "qwen4_moe");
        let (kind_q, ver_q) = detect_model_kind_and_fitq_version(dir_q.to_str());
        assert_eq!(kind_q, ModelKind::Qwen4);
        assert_eq!(ver_q, 2);

        // fitq_manifest.json 파일 직접 지정도 동일 감지
        let manifest_file = dir_q.join("fitq_manifest.json");
        let (kind_qf, ver_qf) = detect_model_kind_and_fitq_version(manifest_file.to_str());
        assert_eq!(kind_qf, ModelKind::Qwen4);
        assert_eq!(ver_qf, 2);

        let dir_m = make_temp_dir("neutral_b");
        write_valid_fitq2_manifest(&dir_m, "muse_glimmer");
        let (kind_m, ver_m) = detect_model_kind_and_fitq_version(dir_m.to_str());
        assert_eq!(kind_m, ModelKind::Muse);
        assert_eq!(ver_m, 2);

        // config.json 폴백 유지(FITQ2 manifest에 model_type 없어도 config.json으로 분기)
        let dir_fb = make_temp_dir("neutral_c");
        std::fs::write(
            dir_fb.join("fitq_manifest.json"),
            r#"{"format":"fitq","version":2,"meta":{}}"#,
        )
        .unwrap();
        std::fs::write(dir_fb.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
        let (kind_fb, ver_fb) = detect_model_kind_and_fitq_version(dir_fb.to_str());
        assert_eq!(kind_fb, ModelKind::Qwen4);
        assert_eq!(ver_fb, 2);

        let _ = std::fs::remove_dir_all(&dir_q);
        let _ = std::fs::remove_dir_all(&dir_m);
        let _ = std::fs::remove_dir_all(&dir_fb);
    }

    #[test]
    fn detects_fitq1_version_and_none_default() {
        let (kind_none, ver_none) = detect_model_kind_and_fitq_version(None);
        assert_eq!(kind_none, ModelKind::Muse);
        assert_eq!(ver_none, 1);

        let dir_v1 = make_temp_dir("v1_model");
        std::fs::write(dir_v1.join("model.fitq"), b"FITQ\x00\x00\x00\x00").unwrap();
        assert_eq!(detect_fitq_version(&dir_v1), 1);
        assert!(resolve_fitq2_dir(&dir_v1).is_none());
        let _ = std::fs::remove_dir_all(&dir_v1);
    }

    #[test]
    fn fitq2_vision_shard_finds_vision_only_shard() {
        let dir = make_temp_dir("vision_shard");
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = json!({
            "format": "FITQ", "version": 2,
            "meta": {"shards": [
                {"file": "model-00001-of-00002.safetensors"},
                {"file": "model-00002-of-00002.safetensors"}
            ]},
            "tensors": {
                "model.language_model.layers.0.self_attn.q_proj.weight": {"shard": 0},
                "lm_head.weight": {"shard": 0},
                "model.vision_tower.patch_embedder.patch_embedding.weight": {"shard": 1},
                "model.vision_projection.weight": {"shard": 1}
            }
        });
        std::fs::write(dir.join("fitq_manifest.json"), manifest.to_string()).unwrap();
        std::fs::write(dir.join("model-00001-of-00002.safetensors"), b"x").unwrap();
        assert_eq!(fitq2_vision_shard(&dir), None, "비전 샤드 파일 부재 시 None");
        std::fs::write(dir.join("model-00002-of-00002.safetensors"), b"x").unwrap();
        assert_eq!(
            fitq2_vision_shard(&dir),
            Some(dir.join("model-00002-of-00002.safetensors"))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fitq2_muse_resident_bytes_excludes_vision_and_host_embed() {
        let dir = make_temp_dir("resident");
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = json!({
            "format": "FITQ", "version": 2,
            "meta": {
                "names": {"embedding": "model.language_model.embed_tokens.weight", "head": "lm_head.weight"},
                "shards": [
                    {"file": "a.safetensors", "bytes": 1000},
                    {"file": "b.safetensors", "bytes": 300}
                ]
            },
            "tensors": {
                "model.language_model.embed_tokens.weight": {"kind": "exact", "dtype": "BF16", "shape": [10, 8], "shard": 0},
                "lm_head.weight": {"kind": "exact", "dtype": "BF16", "shape": [10, 8], "shard": 0},
                "model.vision_projection.weight": {"kind": "exact", "dtype": "BF16", "shape": [4], "shard": 1}
            }
        });
        std::fs::write(dir.join("fitq_manifest.json"), manifest.to_string()).unwrap();
        std::fs::write(dir.join("b.safetensors"), vec![0u8; 300]).unwrap();
        // 1000 + 300 − 비전 300 − 호스트 임베딩 10·8·2(=160) = 840
        assert_eq!(fitq2_muse_resident_bytes(&dir), Some(840));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
