use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ds_pack_cli_{tag}_{}_{}",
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

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ds-pack"))
        .args(args)
        .output()
        .expect("ds-pack 실행 실패")
}

#[test]
fn convert_then_inspect_ds86_e2e() {
    let dir = temp_dir("e2e");
    let src = dir.join("model.safetensors");
    let dst = dir.join("model.ds86");

    let bf16: Vec<u8> = (0..32).map(|i| (i * 7) as u8).collect();
    let f32_bytes: Vec<u8> = (0..64).map(|i| (255 - i) as u8).collect();
    let safetensors = build_safetensors(&[
        ("model.embed_tokens.weight", "BF16", &[4, 4], &bf16),
        ("model.layers.0.mlp.weight", "F32", &[4, 4], &f32_bytes),
    ]);
    write_file(&src, &safetensors);

    let convert = run(&[
        "convert",
        src.to_str().unwrap(),
        dst.to_str().unwrap(),
        "--model",
        "test-model",
    ]);
    assert!(
        convert.status.success(),
        "convert 실패: stdout={} stderr={}",
        String::from_utf8_lossy(&convert.stdout),
        String::from_utf8_lossy(&convert.stderr)
    );
    let convert_out = String::from_utf8_lossy(&convert.stdout);
    assert!(convert_out.contains("roundtrip_header_verification: ok"));
    assert!(dst.is_file());

    let inspect = run(&["inspect", dst.to_str().unwrap()]);
    assert!(
        inspect.status.success(),
        "inspect 실패: stdout={} stderr={}",
        String::from_utf8_lossy(&inspect.stdout),
        String::from_utf8_lossy(&inspect.stderr)
    );
    let out = String::from_utf8_lossy(&inspect.stdout);
    assert!(out.contains("format: ds86"), "{out}");
    assert!(out.contains("tensor_count: 2"), "{out}");
    assert!(out.contains("total_bytes: 96"), "{out}");
    assert!(out.contains("model.embed_tokens.weight"), "{out}");
    assert!(out.contains("model.layers.0.mlp.weight"), "{out}");

    // 소스 safetensors도 inspect 가능해야 한다.
    let inspect_src = run(&["inspect", src.to_str().unwrap()]);
    assert!(inspect_src.status.success());
    let out_src = String::from_utf8_lossy(&inspect_src.stdout);
    assert!(out_src.contains("format: safetensors"), "{out_src}");
    assert!(out_src.contains("tensor_count: 2"), "{out_src}");

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn convert_requires_model_and_source() {
    let dir = temp_dir("usage");
    let src = dir.join("model.safetensors");
    let dst = dir.join("model.ds86");
    write_file(
        &src,
        &build_safetensors(&[("w", "BF16", &[2, 2], &[0u8; 8])]),
    );

    let missing_model = run(&[
        "convert",
        src.to_str().unwrap(),
        dst.to_str().unwrap(),
    ]);
    assert!(!missing_model.status.success());
    assert!(!dst.exists());

    fs::remove_dir_all(&dir).ok();
}
