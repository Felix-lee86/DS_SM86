//! Qwen4 Phase 1B-2b `AR M=1` 종단 검증·벤치 도구(RTX 3090, `flock /tmp/gpu3090.lock` 아래에서만 실행).
//!
//! 사용:
//!   `qwen4_e2e_check MODEL_DIR --acc --ids a,b,c --ref REF_DIR`   층별 잔차·최종 로짓을 CPU 참조 덤프와 대조 + 이거=그래프 비트 일치
//!   `qwen4_e2e_check MODEL_DIR --gen --ids a,b,c [--n 32] [--alpha 0.5] [--eager]`   탐욕 생성(그래프 기본) 토큰 출력
//!   `qwen4_e2e_check MODEL_DIR --bench --ids a,b,c [--n 128] [--ctx 262144]`   이거 vs 그래프 tok/s·ms/tok·VRAM

use std::time::Instant;

use ds_cuda::driver::CudaDriver;
use ds_cuda::qwen4_forward_ref::{
    matvec, qwen4_gdn_step, qwen4_hc_combine, qwen4_hc_mix, qwen4_moe_step, qwen4_route_topk, top_k, ExpertW, GdnDims,
    GdnState, GdnWeights, HcDims, HcWeights, Qwen4Ref, SharedW,
};
use ds_cuda::qwen4_gpu_exec::{ExecConfig, Qwen4Exec};
use ds_cuda::qwen4_weights::Qwen4Weights;

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1).cloned())
}

fn read_npy(path: &str) -> Result<Vec<f32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(format!("{path}: npy 아님"));
    }
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    Ok(b[10 + hl..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// (cosine, rel_l2, max_abs)
fn metrics(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let (mut ab, mut aa, mut bb, mut err, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
        err += (x - y) * (x - y);
        mx = mx.max((x - y).abs());
    }
    (ab / (aa.sqrt() * bb.sqrt()).max(1e-300), (err / bb.max(1e-300)).sqrt(), mx)
}

fn vram_gib(drv: &CudaDriver) -> f64 {
    let (free, total) = drv.mem_get_info().unwrap_or((0, 0));
    (total - free) as f64 / 1073741824.0
}

fn acc(exec: &Qwen4Exec, ids: &[u32], ref_dir: &str) -> Result<bool, String> {
    let mut ok = true;
    exec.reset()?;
    let t0 = Instant::now();
    for pos in 0..ids.len() {
        exec.step_eager(ids, pos, true)?; // 층별 combine + 덤프 모드
    }
    exec.synchronize()?;
    println!("층별 덤프 모드 이거 {}토큰: {:.1} ms", ids.len(), t0.elapsed().as_secs_f64() * 1e3);
    println!("{:<8} {:>14} {:>12} {:>12}", "체크포인트", "cosine", "rel_l2", "max_abs");
    let mut worst: (f64, String) = (1.0, String::new());
    let mut names: Vec<(String, usize)> = vec![("emb".into(), 0), ("ple".into(), 41)];
    for l in 0..40 {
        names.push((format!("L{l}"), 1 + l));
    }
    names.sort_by_key(|(_, s)| if *s == 41 { 1 } else if *s == 0 { 0 } else { s + 1 });
    for (name, slot) in &names {
        let want = read_npy(&format!("{ref_dir}/{name}.npy"))?;
        let got = exec.read_dump(*slot)?;
        let (c, r, m) = metrics(&got, &want);
        println!("{name:<8} {c:>14.10} {r:>12.3e} {m:>12.3e}");
        if c < worst.0 {
            worst = (c, name.clone());
        }
    }
    println!("최저 cosine: {:.10} ({})", worst.0, worst.1);
    let want_logits = read_npy(&format!("{ref_dir}/logits.npy"))?;
    let want_final = read_npy(&format!("{ref_dir}/final.npy"))?;
    exec.synchronize()?;
    let got_logits = exec.read_logits()?;
    let got_final = exec.read_hfinal()?;
    let (cf, rf, _) = metrics(&got_final, &want_final);
    let (cl, rl, ml) = metrics(&got_logits, &want_logits);
    println!("h_final  : cosine {cf:.10} rel_l2 {rf:.3e}");
    println!("logits   : cosine {cl:.10} rel_l2 {rl:.3e} max_abs {ml:.3e}");
    let (tg, tw) = (top_k(&got_logits, 10), top_k(&want_logits, 10));
    println!("GPU top10: {:?}", tg.iter().map(|x| x.0).collect::<Vec<_>>());
    println!("CPU top10: {:?}", tw.iter().map(|x| x.0).collect::<Vec<_>>());
    let top1 = tg[0].0 == tw[0].0;
    let top5 = tg[..5].iter().map(|x| x.0).eq(tw[..5].iter().map(|x| x.0));
    let top10 = tg.iter().map(|x| x.0).eq(tw.iter().map(|x| x.0));
    println!("Top-1 일치 {top1} / Top-5 순서 일치 {top5} / Top-10 순서 일치 {top10}");
    println!("GPU top5 logits: {:?}", &tg[..5]);
    println!("CPU top5 logits: {:?}", &tw[..5]);
    ok &= cl >= 0.9995 && top1;
    println!("정확도 게이트(logits cosine ≥ 0.9995 · Top-1 일치): {}", if cl >= 0.9995 && top1 { "PASS" } else { "FAIL" });

    // 이거(융합 combine) vs CUDA Graph: 로짓 비트 일치
    exec.reset()?;
    for pos in 0..ids.len() {
        exec.step_eager(ids, pos, false)?;
    }
    exec.synchronize()?;
    let le = exec.read_logits()?;
    exec.reset()?;
    for pos in 0..ids.len() {
        exec.step_graph(ids, pos)?;
    }
    exec.synchronize()?;
    let lg = exec.read_logits()?;
    let bits_eq = le.iter().zip(&lg).all(|(a, b)| a.to_bits() == b.to_bits());
    let dbg_eq = le.iter().zip(&got_logits).all(|(a, b)| a.to_bits() == b.to_bits());
    let (ce, _, _) = metrics(&le, &want_logits);
    println!("융합 이거 logits cosine vs CPU {ce:.10}");
    println!("이거(융합) == CUDA Graph 로짓 비트 일치: {bits_eq}");
    println!("이거(융합) == 이거(층별 combine) 로짓 비트 일치: {dbg_eq}");
    ok &= bits_eq;
    Ok(ok)
}


/// 층 0·토큰 0(pos 0) 단계별 CPU 대조: HC → GDN → HC → MoE. 어느 커널이 틀렸는지 특정하는 진단 도구.
fn stage0(exec: &Qwen4Exec, model_path: &str, tok: u32) -> Result<(), String> {
    let m = Qwen4Ref::open(model_path, 8.0)?;
    let p = "model.language_model.layers.0.";
    let emb = m.embed(tok)?;
    let res: Vec<f32> = (0..4).flat_map(|_| emb.iter().copied()).collect();
    let hcw = |kind: &str| -> Result<HcWeights, String> {
        let q = format!("{p}{kind}_hyper_connection.");
        Ok(HcWeights {
            norm: m.w(&format!("{q}hc_norm.weight"))?,
            down: m.w(&format!("{q}input_mix_weight_down.weight"))?,
            up: m.w(&format!("{q}input_mix_weight_up.weight"))?,
            inject: Some(m.w(&format!("{q}block_inject_weight.weight"))?),
        })
    };
    let cmp = |label: &str, got: &[f32], want: &[f32]| {
        let (c, r, mx) = metrics(got, want);
        println!("  {label:<22} cosine {c:.10} rel_l2 {r:.3e} max_abs {mx:.3e}");
    };
    let ids = [tok];
    let hd = HcDims::QWEN4;
    // 1) attn HC
    exec.reset()?;
    exec.step_stop(&ids, 0, 0, 1)?;
    let a = qwen4_hc_mix(&hd, &res, &hcw("attn")?);
    println!("[1] attn HC");
    cmp("xn", &exec.read_buf("xn")?, &rms_ref(&res, &m.w(&format!("{p}attn_hyper_connection.hc_norm.weight"))?));
    cmp("inj_a", &exec.read_buf("inj_a")?, &a.inject);
    cmp("blk_in(mixed)", &exec.read_buf("blk_in")?, &a.mixed);
    // 2) GDN
    exec.reset()?;
    exec.step_stop(&ids, 0, 0, 2)?;
    let q = format!("{p}linear_attn.");
    let gw = GdnWeights {
        qkv: m.w(&format!("{q}in_proj_qkv.weight"))?,
        z: m.w(&format!("{q}in_proj_z.weight"))?,
        a: m.w(&format!("{q}in_proj_a.weight"))?,
        b: m.w(&format!("{q}in_proj_b.weight"))?,
        conv: m.w(&format!("{q}conv1d.weight"))?,
        a_log: m.w(&format!("{q}A_log"))?,
        dt_bias: m.w(&format!("{q}dt_bias"))?,
        norm: m.w(&format!("{q}norm.weight"))?,
        out: m.w(&format!("{q}out_proj.weight"))?,
    };
    let gd = GdnDims::QWEN4;
    let mut st = GdnState::new(&gd);
    let blk = qwen4_gdn_step(&gd, &a.mixed, &gw, &mut st);
    println!("[2] GDN (입력 = CPU mixed)");
    cmp("blk_attn", &exec.read_buf("blk_attn")?, &blk);
    let z_ref = matvec(&gw.z, 4096, 2048, &a.mixed);
    cmp("z(rot→원기저 아님,참고)", &exec.read_buf("zbuf")?[..8], &z_ref[..8]);
    let mut res2 = res.clone();
    qwen4_hc_combine(&hd, &mut res2, &blk, &a.inject);
    // 3) mlp HC
    exec.reset()?;
    exec.step_stop(&ids, 0, 0, 3)?;
    let b = qwen4_hc_mix(&hd, &res2, &hcw("mlp")?);
    println!("[3] mlp HC");
    cmp("inj_m", &exec.read_buf("inj_m")?, &b.inject);
    cmp("blk_in(mixed)", &exec.read_buf("blk_in")?, &b.mixed);
    // 4) MoE
    exec.reset()?;
    exec.step_stop(&ids, 0, 0, 4)?;
    let mp = format!("{p}mlp.");
    let router = m.w(&format!("{mp}gate.weight"))?;
    let shared = SharedW {
        gate: m.w(&format!("{mp}shared_expert.gate_proj.weight"))?,
        up: m.w(&format!("{mp}shared_expert.up_proj.weight"))?,
        down: m.w(&format!("{mp}shared_expert.down_proj.weight"))?,
        gate_w: m.w(&format!("{mp}shared_expert_gate.weight"))?,
    };
    let logits = matvec(&router, 256, 2048, &b.mixed);
    let (ids8, w8) = qwen4_route_topk(&logits, 8);
    let (gi, gw8) = exec.read_router()?;
    println!("[4] MoE\n  CPU top8 {:?} w {:?}\n  GPU top8 {:?} w {:?}", ids8, w8, gi, gw8);
    let mut fetch = |e: usize| ExpertW {
        gate_up: m.w(&format!("{mp}experts.{e}.gate_up")).unwrap(),
        down: m.w(&format!("{mp}experts.{e}.down")).unwrap(),
    };
    let y = qwen4_moe_step(2048, 512, &b.mixed, &router, 256, 8, &shared, &mut fetch);
    cmp("blk_moe", &exec.read_buf("blk_moe")?, &y);
    let sy = {
        let g = matvec(&shared.gate, 512, 2048, &b.mixed);
        let u = matvec(&shared.up, 512, 2048, &b.mixed);
        let h: Vec<f32> = (0..512).map(|i| g[i] / (1.0 + (-g[i]).exp()) * u[i]).collect();
        matvec(&shared.down, 2048, 512, &h)
    };
    cmp("y_sh(공유 전문가)", &exec.read_buf("y_sh")?, &sy);
    Ok(())
}

fn rms_ref(x: &[f32], gamma: &[f32]) -> Vec<f32> {
    ds_cuda::qwen4_forward_ref::rms_group_one_plus(x, gamma, 2048, 1e-6)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        return Err("사용: qwen4_e2e_check MODEL_DIR (--acc --ref DIR | --gen | --bench) --ids a,b,c [--n N] [--alpha A] [--ctx N] [--eager] [--kv-int8]".into());
    }
    let dir = args[1].clone();
    let ids: Vec<u32> = arg(&args, "--ids")
        .ok_or("--ids 필요")?
        .split(',')
        .map(|s| s.trim().parse::<u32>().map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let n: usize = arg(&args, "--n").map(|s| s.parse().unwrap_or(32)).unwrap_or(32);
    let alpha: f32 = arg(&args, "--alpha").map(|s| s.parse().unwrap_or(0.0)).unwrap_or(0.0);
    let ctx: usize = arg(&args, "--ctx").map(|s| s.parse().unwrap_or(4096)).unwrap_or(4096);

    let drv = CudaDriver::load().map_err(|e| e.to_string())?;
    drv.init().map_err(|e| e.to_string())?;
    let dev = drv.device(0).map_err(|e| e.to_string())?;
    println!("GPU: {}", drv.device_name(dev).map_err(|e| e.to_string())?);
    let cx = drv.primary_ctx_retain(dev).map_err(|e| e.to_string())?;
    drv.ctx_set_current(cx).map_err(|e| e.to_string())?;
    let v0 = vram_gib(&drv);
    let w = Qwen4Weights::load(&drv, &dir)?;
    let v1 = vram_gib(&drv);
    println!("가중치 적재 {:.1}s, VRAM {:.3} → {:.3} GiB", w.stats.seconds, v0, v1);
    let exec = Qwen4Exec::new(&drv, &w, ExecConfig {
            max_ctx: ctx,
            alpha,
            kv_fp16: !args.iter().any(|a| a == "--kv-int8"),
            gu_nw: arg(&args, "--gu-nw").and_then(|s| s.parse().ok()).unwrap_or(4),
            dn_nw: arg(&args, "--dn-nw").and_then(|s| s.parse().ok()).unwrap_or(2),
        })?;
    let v2 = vram_gib(&drv);
    println!("실행기 상태/스크래치/KV(ctx {ctx}) 할당: {:.3} GiB (총 VRAM {:.3} GiB)", exec.state_bytes() as f64 / 1073741824.0, v2);

    if args.iter().any(|a| a == "--stage0") {
        stage0(&exec, &format!("{dir}/model.fitq"), ids[0])?;
    }
    if args.iter().any(|a| a == "--acc") {
        let r = arg(&args, "--ref").ok_or("--ref 필요")?;
        if !acc(&exec, &ids, &r)? {
            return Err("정확도/일치 게이트 실패".into());
        }
    }
    if args.iter().any(|a| a == "--gen") {
        let eager = args.iter().any(|a| a == "--eager");
        let o = exec.generate(&ids, n, !eager, true, true)?;
        println!("FIRST_TOP5 {:?}", top_k(&o.first_logits, 5));
        println!("TOKENS {}", serde_json::to_string(&o.tokens).unwrap());
        if std::env::var("Q4_DBG").is_ok() {
            println!("DBG front(cyc) load {:?}", exec.read_dbg()?);
        }
        println!("prefill {:.3}s decode {:.3}s ({} tok)", o.prefill_s, o.decode_s, o.tokens.len());
    }
    if args.iter().any(|a| a == "--bench") {
        // 워밍업 후 이거/그래프 각각 n토큰 생성(EOS 무시).
        for (label, graph) in [("이거(Eager)", false), ("CUDA Graph", true)] {
            let _ = exec.generate(&ids, 8, graph, false, false)?;
            exec.host_prep_s.set(0.0);
            let o = exec.generate(&ids, n, graph, false, false)?;
            let steps = o.tokens.len().max(1) as f64;
            let host_ms = exec.host_prep_s.get() * 1e3 / (ids.len() as f64 + steps);
            println!(
                "{label:<12} decode {} tok / {:.3} s = {:.2} tok/s ({:.3} ms/tok), prefill {} tok {:.3}s, 토큰당 호스트 입력 준비 {:.3} ms, 첫 토큰 {}",
                o.tokens.len(),
                o.decode_s,
                steps / o.decode_s,
                o.decode_s * 1e3 / steps,
                ids.len(),
                o.prefill_s,
                host_ms,
                o.tokens.first().copied().unwrap_or(0)
            );
        }
    }
    println!("최종 VRAM {:.3} GiB", vram_gib(&drv));
    Ok(())
}
