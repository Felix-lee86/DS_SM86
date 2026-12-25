//! Qwen4 참조 순전파 덤프 도구: 체크포인트(`emb`,`ple`,`L{i}`,`final`)·로짓·탐욕 생성(KO-Gate α 비교)을 저장한다.
//!
//! 사용: `qwen4_ref_dump MODEL_DIR OUT_DIR --ids 1,2,3 [--gen 16] [--alphas 0,0.5,1] [--cache-gib 40]`

use std::io::Write;

use ds_cuda::qwen4_forward_ref::{top_k, KoGate, Qwen4Ref, Qwen4State};

fn write_npy(path: &str, data: &[f32]) -> std::io::Result<()> {
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}", data.len());
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = std::fs::File::create(path)?;
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    let mut buf = Vec::with_capacity(data.len() * 4);
    for v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&buf)
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1).cloned())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("사용: qwen4_ref_dump MODEL_DIR OUT_DIR --ids a,b,c [--gen N] [--alphas 0,0.5,1] [--cache-gib G]".into());
    }
    let (model_dir, out_dir) = (args[1].clone(), args[2].clone());
    let ids: Vec<u32> = arg(&args, "--ids")
        .ok_or("--ids 필요")?
        .split(',')
        .map(|s| s.trim().parse::<u32>().map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let gen: usize = arg(&args, "--gen").map(|s| s.parse().unwrap_or(0)).unwrap_or(0);
    let alphas: Vec<f32> = arg(&args, "--alphas")
        .unwrap_or_else(|| "0".into())
        .split(',')
        .map(|s| s.trim().parse::<f32>().map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let cache_gib: f64 = arg(&args, "--cache-gib").map(|s| s.parse().unwrap_or(8.0)).unwrap_or(8.0);
    std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let t0 = std::time::Instant::now();
    let model = Qwen4Ref::open(&format!("{model_dir}/model.fitq"), cache_gib)?;
    let ko = std::fs::read(format!("{model_dir}/ko_gate_rank1.bin")).ok().map(|b| KoGate::parse(&b)).transpose()?;
    let mut st = Qwen4State::new(model.n_layers);
    let mut cap = Vec::new();
    let (h, logits) = model.forward(&mut st, &ids, &mut cap)?;
    eprintln!("prefill {} tokens: {:.1}s", ids.len(), t0.elapsed().as_secs_f64());
    for (name, v) in &cap {
        write_npy(&format!("{out_dir}/{name}.npy"), v).map_err(|e| e.to_string())?;
    }
    write_npy(&format!("{out_dir}/final.npy"), &h).map_err(|e| e.to_string())?;
    write_npy(&format!("{out_dir}/logits.npy"), &logits).map_err(|e| e.to_string())?;
    let top: Vec<(usize, f32)> = top_k(&logits, 20);
    println!("TOP {:?}", &top[..top.len().min(10)]);

    let mut report = serde_json::json!({ "ids": ids, "top": top.iter().map(|(i, v)| serde_json::json!([i, v])).collect::<Vec<_>>() });
    if gen > 0 {
        let mut gens = serde_json::Map::new();
        for &alpha in &alphas {
            let mut s2 = st.clone();
            let (mut h2, mut lg) = (h.clone(), logits.clone());
            let mut out = Vec::new();
            let mut first_top = Vec::new();
            for step in 0..gen {
                let mut l = lg.clone();
                if alpha != 0.0 {
                    ko.as_ref().ok_or("ko_gate_rank1.bin 없음")?.apply(&mut l, &h2, alpha);
                }
                let t = top_k(&l, 5);
                if step == 0 {
                    first_top = t.iter().map(|(i, v)| serde_json::json!([i, v])).collect();
                }
                let next = t[0].0 as u32;
                out.push(next);
                if next == 248046 || next == 248044 {
                    break;
                }
                let mut c2 = Vec::new();
                let r = model.forward(&mut s2, &[next], &mut c2)?;
                h2 = r.0;
                lg = r.1;
            }
            eprintln!("alpha {alpha}: {out:?} ({:.1}s)", t0.elapsed().as_secs_f64());
            gens.insert(format!("{alpha}"), serde_json::json!({ "tokens": out, "first_top5": first_top }));
        }
        report["gen"] = serde_json::Value::Object(gens);
    }
    std::fs::write(format!("{out_dir}/report.json"), serde_json::to_string_pretty(&report).unwrap()).map_err(|e| e.to_string())?;
    eprintln!("완료 {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}
