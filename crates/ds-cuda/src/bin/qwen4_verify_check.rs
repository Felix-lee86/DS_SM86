//! Qwen4 Phase 2A-1 검증창(M=8) 정확도·롤백·탭·성능 검증 도구(RTX 3090, `flock /tmp/gpu3090.lock` 아래에서만 실행).
//!
//! 사용: `qwen4_verify_check MODEL_DIR --ids <프롬프트 ids> [--ctx N] [--rounds N] [--ref-tokens a,b,c,...]`
//!
//! 시나리오(프롬프트 길이 L, 창 위치 L-1.. = 마지막 프롬프트 토큰부터):
//!  1. AR M=1(그래프)로 창 토큰 W(= P[L-1] + 탐욕 생성 7개)와 스텝별 로짓/argmax, 이어서 32토큰 생성 R을 기록
//!  2. M=8 검증(이거·그래프) 로짓 `[8, vocab]` vs AR 8회 순차: 스텝별 cos·Top-1·Top-10 순서, 이거==그래프 비트 일치
//!  3. 수락 길이 k ∈ {1,3,5,7,8}: 검증 → `commit_accepted(k)` → AR 16토큰 이어 생성이 순수 AR(R)과 일치하는지
//!  4. DFlash2 탭 `[8, 5·2048]` vs AR M=1 탭 행별 cos
//!  5. 성능: 검증 1라운드(이거/그래프) ms, AR M=1 ms/tok, 예상 투기 디코드 속도

use std::time::Instant;

use ds_cuda::driver::CudaDriver;
use ds_cuda::qwen4_forward_ref::top_k;
use ds_cuda::qwen4_gpu_exec::{ExecConfig, Qwen4Exec};
use ds_cuda::qwen4_verify::{MM, TAP_STRIDE};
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

fn ids_arg(args: &[String], key: &str) -> Option<Vec<u32>> {
    arg(args, key).map(|s| s.split(',').filter_map(|x| x.trim().parse::<u32>().ok()).collect())
}

/// 프롬프트의 앞 L-1토큰을 AR 그래프로 소비한다(창 직전 상태).
fn prefill(exec: &Qwen4Exec, p: &[u32]) -> Result<(), String> {
    exec.reset()?;
    for pos in 0..p.len() - 1 {
        exec.step_graph(p, pos)?;
    }
    exec.synchronize()
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        return Err("사용: qwen4_verify_check MODEL_DIR --ids a,b,c [--ctx N] [--rounds N] [--ref-tokens ...]".into());
    }
    let dir = args[1].clone();
    let prompt = ids_arg(&args, "--ids").ok_or("--ids 필요")?;
    let ctx: usize = arg(&args, "--ctx").and_then(|s| s.parse().ok()).unwrap_or(4096);
    let rounds: usize = arg(&args, "--rounds").and_then(|s| s.parse().ok()).unwrap_or(30);
    let ref_tokens = ids_arg(&args, "--ref-tokens");
    let l = prompt.len();
    let w0 = l - 1; // 창 시작 위치

    let drv = CudaDriver::load().map_err(|e| e.to_string())?;
    drv.init().map_err(|e| e.to_string())?;
    let dev = drv.device(0).map_err(|e| e.to_string())?;
    println!("GPU: {}", drv.device_name(dev).map_err(|e| e.to_string())?);
    let cx = drv.primary_ctx_retain(dev).map_err(|e| e.to_string())?;
    drv.ctx_set_current(cx).map_err(|e| e.to_string())?;
    let vram = |d: &CudaDriver| {
        let (free, total) = d.mem_get_info().unwrap_or((0, 0));
        (total - free) as f64 / 1073741824.0
    };
    let kv_fp16 = !args.iter().any(|a| a == "--kv-int8");
    let w = Qwen4Weights::load(&drv, &dir)?;
    let exec = Qwen4Exec::new(&drv, &w, ExecConfig {
        max_ctx: ctx,
        alpha: 0.0,
        kv_fp16,
        gu_nw: arg(&args, "--gu-nw").and_then(|s| s.parse().ok()).unwrap_or(4),
        dn_nw: arg(&args, "--dn-nw").and_then(|s| s.parse().ok()).unwrap_or(2),
    })?;
    println!(
        "ctx {ctx} KV {}: 상태/스크래치/KV/검증 캐시 {:.3} GiB, 총 VRAM {:.3} GiB",
        if kv_fp16 { "fp16" } else { "int8" },
        exec.state_bytes() as f64 / 1073741824.0,
        vram(&drv)
    );
    let mut all_ok = true;
    if args.iter().any(|a| a == "--perf-only") {
        return perf_only(&exec, &prompt, rounds);
    }
    if let Some(spec) = arg(&args, "--dbg") {
        return dbg_compare(&exec, &prompt, &spec);
    }

    // ── 1) AR 기준: 창 토큰 W, 스텝별 로짓, 이어서 32토큰
    exec.set_taps(true);
    prefill(&exec, &prompt)?;
    let mut toks: Vec<u32> = prompt[..l - 1].to_vec();
    let mut win: Vec<u32> = vec![prompt[l - 1]];
    let mut ar_logits: Vec<Vec<f32>> = Vec::new();
    let mut ar_taps: Vec<Vec<f32>> = Vec::new();
    let mut r_tokens: Vec<u32> = Vec::new(); // a_0.. : 위치 L-1+i 입력 후 argmax
    for i in 0..MM + 24 {
        let tok = if i == 0 { prompt[l - 1] } else { r_tokens[i - 1] };
        toks.push(tok);
        let pos = toks.len() - 1;
        exec.step_graph(&toks, pos)?;
        let a = exec.read_next_token()?;
        r_tokens.push(a);
        if i < MM {
            ar_logits.push(exec.read_logits()?);
            ar_taps.push(exec.read_taps(1)?);
            if i + 1 < MM {
                win.push(a);
            }
        }
    }
    println!("AR 기준 창 W = {:?}", win);
    println!("AR 생성 R(32) = {:?}", r_tokens);
    if let Some(rt) = &ref_tokens {
        let n = rt.len().min(r_tokens.len());
        let same = (0..n).filter(|&i| rt[i] == r_tokens[i]).count();
        println!("게이트1 CPU 참조 대비 AR 토큰 일치 {same}/{n}");
        all_ok &= same == n;
    }

    // ── 2) M=8 검증 vs AR 8회 순차
    let mut vtoks: Vec<u32> = prompt[..l - 1].to_vec();
    vtoks.extend_from_slice(&win);
    prefill(&exec, &prompt)?;
    exec.verify_eager(&vtoks, w0, MM)?;
    exec.synchronize()?;
    let eager_logits = exec.read_verify_logits(MM)?;
    let eager_taps = exec.read_taps(MM)?;
    prefill(&exec, &prompt)?;
    exec.verify_graph(&vtoks, w0, MM)?;
    exec.synchronize()?;
    let graph_logits = exec.read_verify_logits(MM)?;
    let graph_taps = exec.read_taps(MM)?;
    let vocab = graph_logits.len() / MM;
    let bits_eq = eager_logits.iter().zip(&graph_logits).all(|(a, b)| a.to_bits() == b.to_bits())
        && eager_taps.iter().zip(&graph_taps).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("이거 == CUDA Graph (검증창 로짓+탭) 비트 일치: {bits_eq}");
    all_ok &= bits_eq;
    println!("{:<6} {:>14} {:>8} {:>10} {:>12}", "행", "cosine", "Top-1", "Top-10순서", "AR argmax");
    let mut step_ok = 0;
    let mut min_cos = 1.0f64;
    for m in 0..MM {
        let row = &graph_logits[m * vocab..(m + 1) * vocab];
        let c = cos(row, &ar_logits[m]);
        min_cos = min_cos.min(c);
        let (tg, ta) = (top_k(row, 10), top_k(&ar_logits[m], 10));
        let t1 = tg[0].0 == ta[0].0;
        let t10 = tg.iter().map(|x| x.0).eq(ta.iter().map(|x| x.0));
        println!("{m:<6} {c:>14.10} {t1:>8} {t10:>10} {:>12}", ta[0].0);
        if c >= 0.99999 && t1 {
            step_ok += 1;
        }
    }
    println!("게이트2: 8행 중 cos≥0.99999 & Top-1 일치 {step_ok}/8 (최저 cos {min_cos:.10})");
    all_ok &= step_ok == MM;

    // ── 3) 롤백: k = 1,3,5,7,8
    for &k in &[1usize, 3, 5, 7, 8] {
        prefill(&exec, &prompt)?;
        exec.verify_graph(&vtoks, w0, MM)?;
        exec.commit_accepted(k)?;
        // 이어서 AR 16토큰: 위치 L-1+k 입력 = a_{k-1}
        let mut t2: Vec<u32> = prompt[..l - 1].to_vec();
        t2.extend_from_slice(&win[..k]);
        let mut gen: Vec<u32> = Vec::new();
        let mut next = r_tokens[k - 1];
        for _ in 0..16 {
            t2.push(next);
            let pos = t2.len() - 1;
            exec.step_graph(&t2, pos)?;
            next = exec.read_next_token()?;
            gen.push(next);
        }
        let want = &r_tokens[k..k + 16];
        let same = gen.iter().zip(want).filter(|(a, b)| a == b).count();
        println!("롤백 k={k}: 이어 생성 16토큰 순수 AR 일치 {same}/16");
        all_ok &= same == 16;
    }

    // ── 4) 탭: 검증창 vs AR M=1
    let mut tap_min = 1.0f64;
    for m in 0..MM {
        for s in 0..5 {
            let a = &graph_taps[m * TAP_STRIDE + s * 2048..m * TAP_STRIDE + (s + 1) * 2048];
            let b = &ar_taps[m][s * 2048..(s + 1) * 2048];
            tap_min = tap_min.min(cos(a, b));
        }
    }
    println!("DFlash2 탭 [8, 5×2048] vs AR M=1 최저 cos {tap_min:.10} (탭 층 = 19,23,27,31,35 → 다음 층 attn HC 입력 믹스)");
    all_ok &= tap_min >= 0.99999;

    // ── 5) 성능
    exec.set_taps(false);
    prefill(&exec, &prompt)?;
    let time_rounds = |graph: bool| -> Result<f64, String> {
        for _ in 0..3 {
            if graph { exec.verify_graph(&vtoks, w0, MM)? } else { exec.verify_eager(&vtoks, w0, MM)? }
        }
        exec.synchronize()?;
        exec.host_prep_s.set(0.0);
        let t0 = Instant::now();
        for _ in 0..rounds {
            if graph { exec.verify_graph(&vtoks, w0, MM)? } else { exec.verify_eager(&vtoks, w0, MM)? }
        }
        exec.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1e3 / rounds as f64)
    };
    let eager_ms = time_rounds(false)?;
    let eager_host = exec.host_prep_s.get() * 1e3 / rounds as f64;
    let graph_ms = time_rounds(true)?;
    let graph_host = exec.host_prep_s.get() * 1e3 / rounds as f64;
    println!("verify_m8_ms: 이거 {eager_ms:.3} ms/라운드 (호스트 입력 준비 {eager_host:.3} ms 포함), CUDA Graph {graph_ms:.3} ms/라운드 (호스트 입력 {graph_host:.3} ms 포함)");
    // AR M=1 (그래프) ms/tok
    let mut t3: Vec<u32> = prompt[..l - 1].to_vec();
    t3.push(prompt[l - 1]);
    let ar_n = 64usize;
    prefill(&exec, &prompt)?;
    let t0 = Instant::now();
    for i in 0..ar_n {
        if i > 0 {
            t3.push(r_tokens[(i - 1) % 24]);
        }
        let pos = t3.len() - 1;
        exec.step_graph(&t3, pos)?;
    }
    exec.synchronize()?;
    let ar_ms = t0.elapsed().as_secs_f64() * 1e3 / ar_n as f64;
    println!("AR M=1 (CUDA Graph): {ar_ms:.3} ms/tok = {:.1} tok/s", 1e3 / ar_ms);
    let draft = 1.5f64;
    for acc in [3usize, 5, 7] {
        let round = graph_ms + draft;
        println!(
            "예상 투기 디코드(draft {draft} ms, 수락 {acc}+1보너스, 검증 {graph_ms:.2} ms): 라운드 {round:.2} ms → {:.0} tok/s ({:.2}× AR)",
            (acc + 1) as f64 * 1e3 / round,
            (acc + 1) as f64 * 1e3 / round / (1e3 / ar_ms)
        );
    }
    println!("최종 VRAM {:.3} GiB", vram(&drv));
    println!("전체 게이트: {}", if all_ok { "PASS" } else { "FAIL" });
    if all_ok { Ok(()) } else { Err("검증 게이트 실패".into()) }
}

/// 디버그: 창 m행을 AR M=1과 층·단계별로 대조한다. `--dbg L:S:M` = 층 L, 단계 S(1..4), 창 행 수 M(토큰 = 프롬프트 앞 M개, 위치 0..M).
fn dbg_compare(exec: &Qwen4Exec, p: &[u32], spec: &str) -> Result<(), String> {
    let v: Vec<usize> = spec.split(':').filter_map(|x| x.parse().ok()).collect();
    let (layer, stage, m) = (v[0], v[1] as u32, v[2]);
    let toks: Vec<u32> = p[..m].to_vec();
    // AR: 앞 m-1토큰 소비 후 마지막 토큰 위치에서 중단
    exec.reset()?;
    for pos in 0..m - 1 {
        exec.step_eager(&toks, pos, true)?;
    }
    exec.step_stop(&toks, m - 1, layer, stage)?;
    exec.synchronize()?;
    let names: &[&str] = match stage {
        1 => &["xn", "inj_a", "blk_in", "xrot"],
        2 => &["qkv", "zbuf", "gated", "mixer_rot", "attn_out"],
        3 => &["inj_m", "blk_in", "xrot"],
        _ => &["y_gu", "xdn", "y_dn", "blk_moe", "y_sh", "sh_h", "top_w"],
    };
    let mut ar: Vec<(String, Vec<f32>)> = Vec::new();
    for n in names {
        ar.push((n.to_string(), exec.read_buf(n)?));
    }
    exec.reset()?;
    exec.verify_stop(&toks, 0, m, layer, stage)?;
    exec.synchronize()?;
    for (n, a) in &ar {
        let all = exec.read_buf8(n, m)?;
        let row = all.len() / m;
        let b = &all[(m - 1) * row..m * row];
        if a.len() != row {
            println!("{n}: 길이 불일치 {} vs {row}", a.len());
            continue;
        }
        let maxabs = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("층{layer} 단계{stage} 행{} {n:<10} cos {:.10} max_abs {maxabs:.3e}", m - 1, cos(a, b));
    }
    if stage == 4 {
        let (ids, nu) = exec.read_router8(m)?;
        println!("검증 라우터 ids(마지막 행) {:?} 고유 {nu}", &ids[(m - 1) * 8..m * 8]);
        let (ai, _) = exec.read_router()?;
        println!("AR 라우터 ids {:?}", ai);
    }
    Ok(())
}

/// 성능만 빠르게: 프롬프트 소비 후 검증창 이거/그래프 라운드 시간.
fn perf_only(exec: &Qwen4Exec, prompt: &[u32], rounds: usize) -> Result<(), String> {
    let l = prompt.len();
    let mut vt: Vec<u32> = prompt[..l - 1].to_vec();
    vt.push(prompt[l - 1]);
    while vt.len() < l - 1 + MM {
        vt.push(1000 + vt.len() as u32);
    }
    prefill(exec, prompt)?;
    for _ in 0..3 {
        exec.verify_graph(&vt, l - 1, MM)?;
    }
    exec.synchronize()?;
    let t0 = Instant::now();
    for _ in 0..rounds {
        exec.verify_graph(&vt, l - 1, MM)?;
    }
    exec.synchronize()?;
    println!("verify_m8_graph {:.3} ms/라운드", t0.elapsed().as_secs_f64() * 1e3 / rounds as f64);
    Ok(())
}
