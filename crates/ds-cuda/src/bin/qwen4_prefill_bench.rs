//! Qwen4 Phase 2B 프리필 검증·실측 도구(RTX 3090, `flock /tmp/gpu3090.lock` 아래에서만 실행).
//!
//! 사용: `qwen4_prefill_bench MODEL_DIR DRAFTER_DIR|- <cmd> [옵션]`
//!   acc    --len N [--ids-file F]   창 프리필 vs 순차 AR M=1 프리필 최종 로짓(cos·Top-1·비트 일치) + 이후 AR 디코드 16토큰 동일성
//!   speed  --len N [--ids-file F] [--ar]   프리필 tok/s·TTFT·VRAM(--ar: 순차 AR 프리필 기준선)
//!   gen    --ids-file F [--n-gen 32] [--spec]   프리필 후 탐욕 디코드(AR 또는 DFlash2 투기적) 토큰 출력(JSON 한 줄)
//!   공통: [--ctx C](기본 len+n-gen+16) [--chunk M](Phase 2B-2 청크 프리필, M=256~2048; acc는 창 프리필·AR과 대조, [--no-ar]로 AR 생략)

use std::time::Instant;

use ds_cuda::driver::CudaDriver;
use ds_cuda::qwen4_chunk_prefill::ChunkPrefill;
use ds_cuda::qwen4_dflash::{spec_continue, Qwen4Drafter, SpecStats};
use ds_cuda::qwen4_forward_ref::top_k;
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

fn synth(n: usize) -> Vec<u32> {
    let mut s = 0x9E3779B97F4A7C15u64;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            1000 + ((s >> 33) % 150_000) as u32
        })
        .collect()
}

fn load_ids(args: &[String]) -> Result<Vec<u32>, String> {
    if let Some(f) = arg(args, "--ids-file") {
        let t = std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?;
        let v: Vec<u32> = t.split(|c: char| c == ',' || c.is_whitespace()).filter_map(|x| x.parse().ok()).collect();
        let n = arg(args, "--len").and_then(|s| s.parse::<usize>().ok()).unwrap_or(v.len()).min(v.len());
        return Ok(v[..n].to_vec());
    }
    let n: usize = arg(args, "--len").and_then(|s| s.parse().ok()).ok_or("--len 또는 --ids-file 필요")?;
    Ok(synth(n))
}

fn gib(d: &CudaDriver) -> f64 {
    let (free, total) = d.mem_get_info().unwrap_or((0, 0));
    (total - free) as f64 / 1073741824.0
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("사용: qwen4_prefill_bench MODEL_DIR DRAFTER_DIR|- <acc|speed|gen> [옵션]".into());
    }
    let (model_dir, drafter_dir, cmd) = (args[1].clone(), args[2].clone(), args[3].clone());
    let ids = load_ids(&args)?;
    let n_gen: usize = arg(&args, "--n-gen").and_then(|s| s.parse().ok()).unwrap_or(32);
    let ctx: usize = arg(&args, "--ctx").and_then(|s| s.parse().ok()).unwrap_or(ids.len() + n_gen + 16);
    let drv = CudaDriver::load().map_err(|e| e.to_string())?;
    drv.init().map_err(|e| e.to_string())?;
    let dev = drv.device(0).map_err(|e| e.to_string())?;
    println!("GPU: {}", drv.device_name(dev).map_err(|e| e.to_string())?);
    let cx = drv.primary_ctx_retain(dev).map_err(|e| e.to_string())?;
    drv.ctx_set_current(cx).map_err(|e| e.to_string())?;
    let v_base = gib(&drv);
    let kv_fp16 = if args.iter().any(|a| a == "--kv-int8") {
        false
    } else if args.iter().any(|a| a == "--kv-fp16") {
        true
    } else {
        !matches!(
            std::env::var("DS_KV_DTYPE").ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("int8") | Some("i8") | Some("8") | Some("q8")
        )
    };
    let w = Qwen4Weights::load(&drv, &model_dir)?;
    let exec = Qwen4Exec::new(&drv, &w, ExecConfig { max_ctx: ctx, alpha: 0.0, kv_fp16, gu_nw: 4, dn_nw: 2 })?;
    let use_spec = args.iter().any(|a| a == "--spec") || drafter_dir != "-" && cmd == "speed";
    let dr = if drafter_dir != "-" { Some(Qwen4Drafter::load(&exec, &drafter_dir)?) } else { None };
    if dr.is_some() {
        exec.set_taps(true);
    }
    println!(
        "len {} ctx {ctx} KV {} QSA {} VRAM(가중치+상태{}) {:.3} GiB (기준 {:.3})",
        ids.len(),
        if kv_fp16 { "fp16" } else { "int8" },
        exec.qsa_enabled(),
        if dr.is_some() { "+드래프터" } else { "" },
        gib(&drv),
        v_base
    );
    let chunk: Option<usize> = arg(&args, "--chunk").and_then(|s| s.parse().ok());
    let cp = match chunk {
        Some(m) => {
            let c = ChunkPrefill::new(&exec, m, dr.is_some())?;
            println!("청크 프리필 M={m}: 스크래치 {:.1} MiB, VRAM {:.3} GiB", c.scratch_bytes() as f64 / 1048576.0, gib(&drv));
            Some(c)
        }
        None => None,
    };
    match cmd.as_str() {
        "dbg2" if cp.is_some() => dbg2(&exec, cp.as_ref().unwrap(), &ids, &args),
        "dbg" if cp.is_some() => dbg(&exec, cp.as_ref().unwrap(), &ids, &args),
        "wychk" if cp.is_some() => wychk(&exec, cp.as_ref().unwrap(), &ids, &args),
        "acc" if cp.is_some() => cacc(&exec, cp.as_ref().unwrap(), dr.as_ref(), &ids, !args.iter().any(|a| a == "--no-ar")),
        "speed" if cp.is_some() => cspeed(&drv, cp.as_ref().unwrap(), dr.as_ref(), &ids),
        "acc" => acc(&exec, dr.as_ref(), &ids),
        "speed" => speed(&drv, &exec, dr.as_ref(), &ids, args.iter().any(|a| a == "--ar")),
        "gen" => gen(&exec, cp.as_ref(), dr.as_ref(), &ids, n_gen, use_spec || args.iter().any(|a| a == "--spec")),
        o => Err(format!("알 수 없는 명령 {o}")),
    }
}

fn acc(exec: &Qwen4Exec, dr: Option<&Qwen4Drafter>, ids: &[u32]) -> Result<(), String> {
    // 1) 순차 AR M=1 프리필(기준)
    let t0 = Instant::now();
    let o = exec.generate(ids, 16, true, false, true)?;
    println!("AR 순차: 프리필 {:.2}s ({:.1} tok/s), 디코드 16토큰 {:?}", o.prefill_s, ids.len() as f64 / o.prefill_s, o.tokens);
    let ar_logits = o.first_logits.clone();
    let ar_tokens = o.tokens.clone();
    let _ = t0;
    // 2) 창 프리필
    let pf = exec.prefill_windows(ids, dr, true)?;
    println!("창 프리필: {:.2}s ({:.1} tok/s, {} 창) next {}", pf.seconds, ids.len() as f64 / pf.seconds, pf.windows, pf.next);
    let hash = |v: &[f32]| v.iter().fold(0u64, |h, x| h.rotate_left(5) ^ x.to_bits() as u64);
    println!("로짓 해시(런 간 결정성 확인) AR {:016x} 창 {:016x}", hash(&ar_logits), hash(&pf.last_logits));
    let c = cos(&pf.last_logits, &ar_logits);
    let (tw, ta) = (top_k(&pf.last_logits, 10), top_k(&ar_logits, 10));
    let top1 = tw[0].0 == ta[0].0;
    let top10 = tw.iter().map(|x| x.0).eq(ta.iter().map(|x| x.0));
    let bits = pf.last_logits.iter().zip(&ar_logits).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    println!(
        "최종 로짓 cos {c:.10} Top-1 일치 {top1} Top-10 순서 일치 {top10} 비트 일치 {:.4}%",
        100.0 * bits as f64 / ar_logits.len() as f64
    );
    println!("  창 top5 {:?}\n  AR  top5 {:?}", &tw[..5], &ta[..5]);
    // 2b) 같은 TC 커널 계열의 순차 기준(검증창 M=1을 토큰마다): 창 프리필과 비트 단위로 같아야 한다(커널 계열이 같으므로).
    exec.reset()?;
    let t2 = Instant::now();
    for pos in 0..ids.len() {
        exec.verify_graph(ids, pos, 1)?;
        exec.commit_accepted(1)?;
    }
    let seq_logits = exec.read_verify_logits(1)?;
    let bits_seq = pf.last_logits.iter().zip(&seq_logits).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    println!(
        "순차 M=1(TC 커널) {:.2}s: 창 프리필 vs 순차 M=1(TC) cos {:.10} 비트 일치 {:.4}% | 순차 M=1(TC) vs AR(스칼라) cos {:.10}",
        t2.elapsed().as_secs_f64(),
        cos(&pf.last_logits, &seq_logits),
        100.0 * bits_seq as f64 / seq_logits.len() as f64,
        cos(&seq_logits, &ar_logits)
    );
    // 3) 창 프리필 이후 AR 디코드가 순차 AR과 같은 토큰을 내는가
    let pf = exec.prefill_windows(ids, dr, false)?;
    let mut toks = ids.to_vec();
    let mut out = vec![pf.next];
    let mut next = pf.next;
    for _ in 0..15 {
        toks.push(next);
        let pos = toks.len() - 1;
        exec.step_graph(&toks, pos)?;
        next = exec.read_next_token()?;
        out.push(next);
    }
    let same = out == ar_tokens;
    println!("창 프리필 후 AR 디코드 16토큰 {:?}\n  == 순차 AR 16토큰: {same}", out);
    let ok = c >= 0.9999 && top1;
    println!("정확도 게이트(cos ≥ 0.9999 · Top-1 일치): {}", if ok { "PASS" } else { "FAIL" });
    if ok { Ok(()) } else { Err("프리필 정확도 게이트 실패".into()) }
}

fn speed(drv: &CudaDriver, exec: &Qwen4Exec, dr: Option<&Qwen4Drafter>, ids: &[u32], ar: bool) -> Result<(), String> {
    let n = ids.len();
    if ar {
        let o = exec.generate(ids, 1, true, false, false)?;
        println!(
            "AR 순차 프리필: {} 토큰 {:.3}s = {:.1} tok/s, TTFT {:.3}s, VRAM {:.3} GiB",
            n,
            o.prefill_s,
            n as f64 / o.prefill_s,
            o.prefill_s,
            gib(drv)
        );
        return Ok(());
    }
    let _ = exec.prefill_windows(&ids[..ids.len().min(64)], dr, false)?; // 워밍업(그래프 캡처)
    let pf = exec.prefill_windows(ids, dr, false)?;
    println!(
        "창 프리필: {} 토큰 {:.3}s = {:.1} tok/s, TTFT {:.3}s, VRAM {:.3} GiB ({:.0} MiB), 첫 토큰 {}",
        n,
        pf.seconds,
        n as f64 / pf.seconds,
        pf.seconds,
        gib(drv),
        gib(drv) * 1024.0,
        pf.next
    );
    Ok(())
}

fn gen(exec: &Qwen4Exec, cp: Option<&ChunkPrefill>, dr: Option<&Qwen4Drafter>, ids: &[u32], n_gen: usize, spec: bool) -> Result<(), String> {
    let pf = match cp {
        Some(c) => c.prefill(ids, if spec { dr } else { None }, false)?,
        None => exec.prefill_windows(ids, if spec { dr } else { None }, false)?,
    };
    println!("프리필 {} 토큰 {:.2}s ({:.1} tok/s)", ids.len(), pf.seconds, ids.len() as f64 / pf.seconds);
    let t1 = Instant::now();
    let tokens: Vec<u32> = if spec {
        let dr = dr.ok_or("--spec에는 DRAFTER_DIR 필요")?;
        let st = SpecStats { prefill_s: pf.seconds, ..Default::default() };
        let o = spec_continue(exec, dr, ids.to_vec(), pf.next, n_gen, true, true, st)?;
        println!("Spec 라운드 {} avg_acc {:.2} tok/round {:.2}", o.stats.rounds, o.stats.avg_acc(), o.stats.tok_per_round());
        o.tokens
    } else {
        let mut toks = ids.to_vec();
        let mut out = vec![pf.next];
        let mut next = pf.next;
        while out.len() < n_gen && next != 248046 && next != 248044 {
            toks.push(next);
            let pos = toks.len() - 1;
            exec.step_graph(&toks, pos)?;
            next = exec.read_next_token()?;
            out.push(next);
        }
        out
    };
    println!("디코드 {} 토큰 {:.2}s", tokens.len(), t1.elapsed().as_secs_f64());
    println!("TOKENS {}", serde_json::to_string(&tokens).unwrap());
    Ok(())
}

fn decode16(exec: &Qwen4Exec, ids: &[u32], first: u32) -> Result<Vec<u32>, String> {
    let mut toks = ids.to_vec();
    let mut out = vec![first];
    let mut next = first;
    for _ in 0..15 {
        toks.push(next);
        let pos = toks.len() - 1;
        exec.step_graph(&toks, pos)?;
        next = exec.read_next_token()?;
        out.push(next);
    }
    Ok(out)
}

/// 청크 프리필 정확도: 창 프리필(M=8 TC)·순차 AR(스칼라) 대비 최종 로짓 cos/Top-k + 이후 AR 16토큰 디코드 동일성.
fn cacc(exec: &Qwen4Exec, cp: &ChunkPrefill, dr: Option<&Qwen4Drafter>, ids: &[u32], with_ar: bool) -> Result<(), String> {
    let ch = cp.prefill(ids, dr, true)?;
    let ch_tok = decode16(exec, ids, ch.next)?;
    println!("청크 프리필: {:.3}s ({:.1} tok/s, {} 청크) next {} 호스트준비 {:.2}s", ch.seconds, ids.len() as f64 / ch.seconds, ch.windows, ch.next, cp.host_s.get());
    let win = exec.prefill_windows(ids, dr, true)?;
    let win_tok = decode16(exec, ids, win.next)?;
    println!("창 프리필: {:.3}s ({:.1} tok/s) next {}", win.seconds, ids.len() as f64 / win.seconds, win.next);
    let report = |name: &str, a: &[f32], b: &[f32]| {
        let (ta, tb) = (top_k(a, 10), top_k(b, 10));
        println!(
            "  {name}: cos {:.8} Top-1 일치 {} Top-10 순서 일치 {} (청크 top5 {:?} | 기준 top5 {:?})",
            cos(a, b),
            ta[0].0 == tb[0].0,
            ta.iter().map(|x| x.0).eq(tb.iter().map(|x| x.0)),
            &ta[..5],
            &tb[..5]
        );
    };
    report("청크 vs 창(M=8 TC)", &ch.last_logits, &win.last_logits);
    println!("  디코드 16토큰 청크 {:?}\n               창   {:?}\n  동일: {}", ch_tok, win_tok, ch_tok == win_tok);
    let mut ok = cos(&ch.last_logits, &win.last_logits) >= 0.999 && ch.next == win.next;
    if with_ar {
        let o = exec.generate(ids, 16, true, false, true)?;
        report("청크 vs 순차 AR(스칼라)", &ch.last_logits, &o.first_logits);
        println!("  (참고) 창(M=8 TC) vs 순차 AR(스칼라) cos {:.8} ← 기존 노이즈 바닥", cos(&win.last_logits, &o.first_logits));
        println!("  AR 디코드 16토큰 {:?}\n  청크 == AR: {}", o.tokens, ch_tok == o.tokens);
        ok &= cos(&ch.last_logits, &o.first_logits) >= 0.999;
    }
    println!("정확도 게이트(cos ≥ 0.999 · Top-1 일치): {}", if ok { "PASS" } else { "FAIL" });
    if ok { Ok(()) } else { Err("청크 프리필 정확도 게이트 실패".into()) }
}

fn cspeed(drv: &CudaDriver, cp: &ChunkPrefill, dr: Option<&Qwen4Drafter>, ids: &[u32]) -> Result<(), String> {
    let n = ids.len();
    let _ = cp.prefill(&ids[..ids.len().min(2048)], dr, false)?; // 워밍업
    let pf = cp.prefill(ids, dr, false)?;
    println!(
        "청크 프리필: {} 토큰 {:.3}s = {:.1} tok/s, TTFT {:.3}s, VRAM {:.3} GiB ({:.0} MiB), 호스트 입력 준비 {:.3}s, 첫 토큰 {}",
        n,
        pf.seconds,
        n as f64 / pf.seconds,
        pf.seconds,
        gib(drv),
        gib(drv) * 1024.0,
        cp.host_s.get(),
        pf.next
    );
    let prof = cp.profile();
    if !prof.is_empty() {
        let tot: f64 = prof.iter().map(|x| x.1).sum();
        println!("단계별(동기화 측정, 합 {tot:.3}s):");
        for (k, v) in prof {
            println!("  {k:12} {v:8.3}s {:5.1}%  {:7.1} µs/tok", 100.0 * v / tot, 1e6 * v / n as f64);
        }
    }
    Ok(())
}

/// 층·단계별 중간 버퍼를 M≤8 검증창 경로(`verify_stop`)와 대조한다(청크 M=len≤8로 실행). `--layers 0,1,2,3`.
/// GDN WY(서브청크) vs 순차 점화(rec2): 같은 청크를 (층, 토큰믹서) 직후까지 실행해 o·S를 비교한다.
fn wychk(exec: &Qwen4Exec, cp: &ChunkPrefill, ids: &[u32], args: &[String]) -> Result<(), String> {
    let m = ids.len();
    let layers: Vec<usize> = arg(args, "--layers").unwrap_or("0,1,2".into()).split(',').filter_map(|x| x.parse().ok()).collect();
    for &l in &layers {
        let mut outs = Vec::new();
        for on in [false, true] {
            cp.set_wy(on, l);
            exec.reset()?;
            let t = std::time::Instant::now();
            cp.debug_stop(ids, 0, m, l, 2)?;
            let dt = t.elapsed().as_secs_f64();
            outs.push((cp.read_buf("attn_out", m)?, cp.read_gdn_state(l)?, dt));
        }
        cp.set_wy(true, 0);
        let mx = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!(
            "L{l} m={m}: o cos {:.7} maxdiff {:.2e} | S cos {:.7} maxdiff {:.2e} | 경과 rec2 {:.3}s wy {:.3}s",
            cos(&outs[1].0, &outs[0].0), mx(&outs[1].0, &outs[0].0), cos(&outs[1].1, &outs[0].1), mx(&outs[1].1, &outs[0].1), outs[0].2, outs[1].2
        );
    }
    Ok(())
}

fn dbg(exec: &Qwen4Exec, cp: &ChunkPrefill, ids: &[u32], args: &[String]) -> Result<(), String> {
    let m = ids.len().min(8);
    let layers: Vec<usize> = arg(args, "--layers").unwrap_or("0,1,2,3".into()).split(',').filter_map(|x| x.parse().ok()).collect();
    let bufs: [(u32, &[&str]); 4] = [
        (1, &["res", "xn", "xr", "inj_a", "lo", "lo2", "gate_rot", "blk_in", "xrot"]),
        (2, &["qkv", "zbuf", "gated", "attn_out", "qbuf", "mixer_rot"]),
        (3, &["res", "inj_m", "blk_in", "xrot"]),
        (4, &["top_w", "y_sh", "y_gu", "xdn", "y_dn", "blk_moe"]),
    ];
    for &l in &layers {
        for (stage, names) in bufs {
            exec.reset()?;
            exec.verify_stop(ids, 0, m, l, stage)?;
            let refb: Vec<(String, Vec<f32>)> = names.iter().map(|n| (n.to_string(), exec.read_buf8(n, m).unwrap_or_default())).collect();
            exec.reset()?;
            cp.debug_stop(ids, 0, m, l, stage)?;
            if std::env::var("DBG_SELF").is_ok() {
                // 결정성 점검: 같은 (층, 단계)를 한 번 더 실행해 청크↔청크, 창↔창을 비교한다.
                let c1: Vec<Vec<f32>> = names.iter().map(|n| cp.read_buf(n, m).unwrap_or_default()).collect();
                exec.reset()?;
                cp.debug_stop(ids, 0, m, l, stage)?;
                let mut s = format!("  [자기일관 청크]");
                for (i, n) in names.iter().enumerate() {
                    let c2 = cp.read_buf(n, m)?;
                    let mx = c1[i].iter().zip(&c2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    s += &format!(" {n} {mx:.1e}");
                    let _ = i;
                }
                exec.reset()?;
                exec.verify_stop(ids, 0, m, l, stage)?;
                s += " | [창]";
                for (i, n) in names.iter().enumerate() {
                    let r2 = exec.read_buf8(n, m).unwrap_or_default();
                    let mx = refb[i].1.iter().zip(&r2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    s += &format!(" {n} {mx:.1e}");
                }
                println!("{s}");
                exec.reset()?;
                cp.debug_stop(ids, 0, m, l, stage)?;
            }
            let mut line = format!("L{l} s{stage}:");
            for (n, r) in &refb {
                let c = cp.read_buf(n, m)?;
                let nm = r.len().min(c.len());
                line += &format!(" {n} cos {:.6}", if nm == 0 { f64::NAN } else { cos(&c[..nm], &r[..nm]) });
                if std::env::var("DBG_ALL").is_ok() && nm > 0 {
                    let mx = c[..nm].iter().zip(&r[..nm]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    let amx = r[..nm].iter().fold(0f32, |a, b| a.max(b.abs()));
                    line += &format!("(maxdiff {mx:.5}/{amx:.3})");
                }
                if std::env::var("DBG_ROWS").is_ok() && nm > 0 && (n == "res" || n == "blk_moe") {
                    let w = nm / m;
                    let rows: Vec<String> = (0..m).map(|i| format!("{:.5}", cos(&c[i * w..(i + 1) * w], &r[i * w..(i + 1) * w]))).collect();
                    let mx = c[..nm].iter().zip(&r[..nm]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    let amx = r[..nm].iter().fold(0f32, |a, b| a.max(b.abs()));
                    line += &format!(" [행별 {} | maxdiff {mx:.4} / maxabs {amx:.2}]", rows.join(","));
                }
            }
            println!("{line}");
        }
    }
    Ok(())
}

/// 긴 프리픽스(--len = P+8) 뒤 8토큰 창을 같은 (층, 단계)까지 실행해 청크 경로 상태 승계(KV·QSA 키·GDN)를 창 경로와 대조한다.
fn dbg2(exec: &Qwen4Exec, cp: &ChunkPrefill, ids: &[u32], args: &[String]) -> Result<(), String> {
    let p = ids.len() - 8;
    let layers: Vec<usize> = arg(args, "--layers").unwrap_or("3,7".into()).split(',').filter_map(|x| x.parse().ok()).collect();
    let stage: u32 = arg(args, "--stage").and_then(|s| s.parse().ok()).unwrap_or(2);
    let names: &[&str] = match stage {
        1 => &["res", "blk_in", "xrot"],
        2 => &["gated", "attn_out", "qbuf", "mixer_rot"],
        3 => &["res", "blk_in"],
        _ => &["y_sh", "blk_moe"],
    };
    for &l in &layers {
        exec.prefill_windows(&ids[..p], None, false)?;
        exec.verify_stop(ids, p, 8, l, stage)?;
        let refb: Vec<Vec<f32>> = names.iter().map(|n| exec.read_buf8(n, 8).unwrap_or_default()).collect();
        cp.prefill(&ids[..p], None, false)?;
        cp.debug_stop(ids, p, 8, l, stage)?;
        let mut line = format!("P={p} L{l} s{stage}:");
        for (n, r) in names.iter().zip(&refb) {
            let c = cp.read_buf(n, 8)?;
            let nm = r.len().min(c.len());
            let mx = c[..nm].iter().zip(&r[..nm]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let amx = r[..nm].iter().fold(0f32, |a, b| a.max(b.abs()));
            line += &format!(" {n} cos {:.7} (maxdiff {mx:.5}/{amx:.3})", cos(&c[..nm], &r[..nm]));
        }
        println!("{line}");
    }
    Ok(())
}
