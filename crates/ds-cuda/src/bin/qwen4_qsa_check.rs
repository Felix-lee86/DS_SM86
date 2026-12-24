//! Qwen4 Phase 2B-1 QSA GPU 검증 도구(RTX 3090, `flock /tmp/gpu3090.lock` 아래에서만 실행).
//!
//! `qwen4_qsa_check MODEL_DIR [--len N] [--layer L] [--ctx C] [--bench]`
//!   합성 토큰 N개를 GPU로 흘려(검증 대상 Full-Attn 층 L까지만) 위치마다 HC 믹스 입력 `blk_in`과 어텐션 출력 `attn_out`을 모으고,
//!   같은 입력을 CPU 참조 `qwen4_full_attn_core`(QSA 포함)에 먹여 위치별 cosine을 대조한다.
//!   n_kv ≤ 2051(dense)과 > 2051(QSA) 구간을 따로 집계한다. `--window`: M=8 검증창 경로의 같은 층 출력도 AR과 직접 대조한다.

use std::time::Instant;

use ds_cuda::driver::CudaDriver;
use ds_cuda::qwen4_forward_ref::{qwen4_full_attn_core, AttnDims, KvLayer, Qwen4Ref};
use ds_cuda::qwen4_gpu_exec::{ExecConfig, Qwen4Exec};
use ds_cuda::qwen4_weights::Qwen4Weights;

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1).cloned())
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-300)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        return Err("사용: qwen4_qsa_check MODEL_DIR [--len N] [--layer L] [--ctx C]".into());
    }
    let dir = args[1].clone();
    let n: usize = arg(&args, "--len").and_then(|s| s.parse().ok()).unwrap_or(2200);
    let ctx: usize = arg(&args, "--ctx").and_then(|s| s.parse().ok()).unwrap_or(n + 64);
    let drv = CudaDriver::load().map_err(|e| e.to_string())?;
    drv.init().map_err(|e| e.to_string())?;
    let dev = drv.device(0).map_err(|e| e.to_string())?;
    println!("GPU: {}", drv.device_name(dev).map_err(|e| e.to_string())?);
    let cx = drv.primary_ctx_retain(dev).map_err(|e| e.to_string())?;
    drv.ctx_set_current(cx).map_err(|e| e.to_string())?;
    let w = Qwen4Weights::load(&drv, &dir)?;
    let exec = Qwen4Exec::new(&drv, &w, ExecConfig { max_ctx: ctx, alpha: 0.0, kv_fp16: true, gu_nw: 4, dn_nw: 2 })?;
    println!("QSA 활성 {} (ctx {ctx})", exec.qsa_enabled());

    let m = Qwen4Ref::open(&format!("{dir}/model.fitq"), 8.0)?;
    let layer: usize = arg(&args, "--layer")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| m.layer_is_full.iter().position(|&f| f).unwrap_or(3));
    if !m.layer_is_full[layer] {
        return Err(format!("층 {layer}은 Full-Attn이 아니다"));
    }
    // 합성 토큰(결정적 LCG).
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut ids: Vec<u32> = (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            1000 + ((s >> 33) % 150_000) as u32
        })
        .collect();
    if let Some(f) = arg(&args, "--ids-file") {
        let t = std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?;
        let v: Vec<u32> = t.split(|c: char| c == ',' || c.is_whitespace()).filter_map(|x| x.parse().ok()).collect();
        ids = v[..n.min(v.len())].to_vec();
    }
    let n = ids.len();

    let t0 = Instant::now();
    exec.reset()?;
    let mut xs: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut outs: Vec<Vec<f32>> = Vec::with_capacity(n);
    for pos in 0..n {
        exec.step_stop(&ids, pos, layer, 2)?;
        xs.push(exec.read_buf("blk_in")?);
        outs.push(exec.read_buf("attn_out")?);
    }
    println!("GPU 층 {layer}까지 {n}토큰 {:.1}s", t0.elapsed().as_secs_f64());

    // 창 모드(M=8 검증창): 같은 층의 어텐션 출력을 AR 결과와 직접 대조한다(QSA 창 경로 일관성).
    let mut win_outs: Vec<Vec<f32>> = Vec::new();
    if args.iter().any(|a| a == "--window") {
        exec.reset()?;
        let t = Instant::now();
        let mut pos = 0;
        while pos < n {
            let m = (n - pos).min(8);
            exec.verify_stop(&ids, pos, m, layer, 2)?;
            let rows = exec.read_buf8("attn_out", m)?;
            for r in 0..m {
                win_outs.push(rows[r * 4096..(r + 1) * 4096].to_vec());
            }
            exec.commit_window_all()?;
            pos += m;
        }
        println!("GPU 창 모드 {n}토큰 {:.1}s", t.elapsed().as_secs_f64());
        let (mut worst, mut at, mut worst_d, mut atd) = (1.0f64, 0usize, 1.0f64, 0usize);
        for pos in 0..n {
            let c = cos(&win_outs[pos], &outs[pos]);
            if pos + 1 > 2051 {
                if c < worst {
                    worst = c;
                    at = pos;
                }
            } else if c < worst_d {
                worst_d = c;
                atd = pos;
            }
        }
        println!("창 vs AR attn_out: dense 최저 cos {worst_d:.10} (pos {atd}), QSA 최저 cos {worst:.10} (pos {at})");
        let low: Vec<usize> = (2051..n).filter(|&p| cos(&win_outs[p], &outs[p]) < 0.99999).collect();
        println!("  QSA 구간 중 창≠AR(cos<0.99999) 위치 {}개 / {}: {:?}", low.len(), n.saturating_sub(2051), &low[..low.len().min(12)]);
    }

    let t1 = Instant::now();
    let dims = AttnDims::QWEN4;
    let aw = m.attn_weights(layer)?;
    let mut kv = KvLayer::default();
    let (mut worst_dense, mut worst_qsa) = (1.0f64, 1.0f64);
    let (mut n_dense, mut n_qsa) = (0usize, 0usize);
    let mut sum_qsa = 0f64;
    let mut at = (0usize, 0usize);
    for pos in 0..n {
        let want = qwen4_full_attn_core(&dims, &xs[pos], &aw, pos, &mut kv);
        let c = cos(&outs[pos], &want);
        if pos + 1 > 2051 {
            n_qsa += 1;
            sum_qsa += c;
            if c < worst_qsa {
                worst_qsa = c;
                at.1 = pos;
            }
        } else {
            n_dense += 1;
            if c < worst_dense {
                worst_dense = c;
                at.0 = pos;
            }
        }
        if pos + 1 >= 2049 && pos + 1 <= 2056 || pos + 1 == n {
            println!("  pos {pos} (n_kv {}) cos {c:.10}", pos + 1);
        }
    }
    println!("CPU 참조 {:.1}s", t1.elapsed().as_secs_f64());
    println!("dense(n_kv ≤ 2051) {n_dense}개 최저 cos {worst_dense:.10} (pos {})", at.0);
    if n_qsa > 0 {
        println!(
            "QSA  (n_kv > 2051) {n_qsa}개 최저 cos {worst_qsa:.10} (pos {}) 평균 {:.10}",
            at.1,
            sum_qsa / n_qsa as f64
        );
    }
    let ok = worst_dense >= 0.9999 && (n_qsa == 0 || worst_qsa >= 0.9999);
    println!("QSA 정확도 게이트(cos ≥ 0.9999): {}", if ok { "PASS" } else { "FAIL" });
    if ok { Ok(()) } else { Err("QSA 정확도 게이트 실패".into()) }
}
