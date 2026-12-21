//! `ds-pack` — DS_SM86 자체 가중치 팩 변환·검사 CLI.
//!
//! 사용법:
//! - `ds-pack inspect <path>`
//! - `ds-pack convert <src> <dst.ds86> --model <name>`

use std::env;
use std::path::Path;
use std::process::ExitCode;

use ds_core::{
    convert_basalt_to_ds86, convert_safetensors_to_ds86, Ds86PackReader, WeightPack,
};
use serde_json::json;

const TOP_TENSOR_LIMIT: usize = 10;

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("오류: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("inspect") => {
            let path = args.get(1).ok_or("사용법: ds-pack inspect <path>")?;
            if args.len() > 2 {
                return Err("사용법: ds-pack inspect <path>".into());
            }
            inspect(Path::new(path))
        }
        Some("convert") => convert(&args[1..]),
        Some("-h") | Some("--help") | None => {
            print_help();
            Ok(())
        }
        Some(other) => Err(format!("알 수 없는 명령 '{other}' (--help 참조)")),
    }
}

fn print_help() {
    println!(
        "ds-pack — DS_SM86 가중치 팩 도구\n\
         \n\
         사용법:\n\
         \x20 ds-pack inspect <path>                        .ds86/.basalt/.safetensors 팩 검사\n\
         \x20 ds-pack convert <src> <dst.ds86> --model <name> .safetensors/.basalt → .ds86 스트리밍 변환"
    );
}

fn inspect(path: &Path) -> Result<(), String> {
    let pack = WeightPack::open(path).map_err(|e| format!("팩 열기 실패: {e}"))?;

    let format = match &pack {
        WeightPack::Ds86(_) => "ds86",
        WeightPack::Basalt(_) => "basalt",
        WeightPack::Safetensors(_) => "safetensors",
    };

    let mut tensors: Vec<(String, Vec<u64>, u64)> = Vec::new();
    for name in pack.tensor_names() {
        let meta = pack
            .get_tensor(name)
            .ok_or_else(|| format!("텐서 '{name}' 메타데이터 조회 실패"))?;
        tensors.push((meta.name().to_string(), meta.shape().to_vec(), meta.byte_len()));
    }
    let total_bytes: u64 = tensors.iter().map(|(_, _, len)| *len).sum();

    println!("path: {}", path.display());
    println!("format: {format}");
    println!("tensor_count: {}", tensors.len());
    println!("total_bytes: {total_bytes}");

    match &pack {
        WeightPack::Ds86(reader) => {
            let header = reader.header();
            println!("format_version: {}", header.format_version);
            println!("checksum: {}", header.checksum);
            println!("metadata: {}", reader.metadata());
        }
        WeightPack::Basalt(basalt) => {
            let header = basalt.header();
            println!("format_version: {}", header.format_version);
            println!("section_count: {}", basalt.sections().len());
            if let Some(meta) = basalt.metadata() {
                let mut summary = serde_json::Map::new();
                for key in ["format", "version", "name", "arch"] {
                    if let Some(v) = meta.get(key) {
                        summary.insert(key.to_string(), v.clone());
                    }
                }
                if let Some(tensors) = meta.get("tensors").and_then(|v| v.as_object()) {
                    summary.insert("tensor_count".into(), json!(tensors.len()));
                }
                println!("metadata: {}", serde_json::Value::Object(summary));
            }
        }
        WeightPack::Safetensors(safetensors) => {
            println!("shard_count: {}", safetensors.shard_count());
        }
    }

    tensors.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    println!("top_tensors (상위 {}개, 바이트 내림차순):", TOP_TENSOR_LIMIT);
    for (name, shape, byte_len) in tensors.iter().take(TOP_TENSOR_LIMIT) {
        println!("  {name} shape={shape:?} bytes={byte_len}");
    }
    Ok(())
}

fn convert(args: &[String]) -> Result<(), String> {
    let usage = "사용법: ds-pack convert <src> <dst.ds86> --model <name>";
    let mut positional: Vec<&str> = Vec::new();
    let mut model: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                let value = args.get(i + 1).ok_or(usage)?;
                if model.replace(value.as_str()).is_some() {
                    return Err("--model은 한 번만 지정할 수 있습니다".into());
                }
                i += 2;
            }
            flag if flag.starts_with("--") => {
                return Err(format!("알 수 없는 옵션 '{flag}' ({usage})"));
            }
            value => {
                positional.push(value);
                i += 1;
            }
        }
    }
    if positional.len() != 2 {
        return Err(usage.into());
    }
    let model = model.ok_or(usage)?;
    if model.trim().is_empty() {
        return Err("--model 이름이 비어 있습니다".into());
    }
    let src = Path::new(positional[0]);
    let dst = Path::new(positional[1]);

    // 변환 전 소스 메타데이터를 확보해 완료 후 라운드트립 검증에 사용한다.
    let source = WeightPack::open(src).map_err(|e| format!("소스 팩 열기 실패: {e}"))?;
    if matches!(source, WeightPack::Ds86(_)) {
        return Err("convert 소스는 .safetensors 또는 .basalt여야 합니다".into());
    }
    let source_meta: Vec<(String, Vec<u64>, u64)> = source
        .tensor_names()
        .into_iter()
        .map(|name| {
            let meta = source
                .get_tensor(name)
                .ok_or_else(|| format!("소스 텐서 '{name}' 메타데이터 조회 실패"))?;
            Ok((
                meta.name().to_string(),
                meta.shape().to_vec(),
                meta.byte_len(),
            ))
        })
        .collect::<Result<_, String>>()?;

    let metadata = json!({
        "model": model,
        "format": "ds86",
        "converter": "ds-pack",
    });
    match &source {
        WeightPack::Safetensors(_) => convert_safetensors_to_ds86(src, dst, metadata),
        WeightPack::Basalt(_) => convert_basalt_to_ds86(src, dst, metadata),
        WeightPack::Ds86(_) => unreachable!("위에서 이미 거부됨"),
    }
    .map_err(|e| format!("변환 실패: {e}"))?;

    verify_roundtrip(dst, model, &source_meta)?;

    println!("변환 완료: {} → {}", src.display(), dst.display());
    println!("model: {model}");
    println!("tensor_count: {}", source_meta.len());
    println!("roundtrip_header_verification: ok");
    Ok(())
}

/// 완료된 `.ds86`을 다시 열어 헤더·메타데이터·텐서 목록이 소스와 일치하는지 검증한다.
fn verify_roundtrip(
    dst: &Path,
    model: &str,
    source_meta: &[(String, Vec<u64>, u64)],
) -> Result<(), String> {
    let reader = Ds86PackReader::open(dst)
        .map_err(|e| format!("라운드트립 검증: .ds86 재열기 실패: {e}"))?;
    let header = reader.header();
    if header.tensor_count as usize != source_meta.len() {
        return Err(format!(
            "라운드트립 검증: 텐서 수 불일치 (소스 {}, 결과 {})",
            source_meta.len(),
            header.tensor_count
        ));
    }
    if reader.metadata().get("model").and_then(|v| v.as_str()) != Some(model) {
        return Err("라운드트립 검증: 모델 메타데이터 불일치".into());
    }
    for (name, shape, byte_len) in source_meta {
        let t = reader
            .get_tensor(name)
            .ok_or_else(|| format!("라운드트립 검증: 텐서 '{name}' 누락"))?;
        if &t.shape != shape || t.byte_len != *byte_len {
            return Err(format!(
                "라운드트립 검증: 텐서 '{name}' 메타 불일치 (shape {:?}/{:?}, bytes {}/{} )",
                t.shape, shape, t.byte_len, byte_len
            ));
        }
    }
    Ok(())
}
