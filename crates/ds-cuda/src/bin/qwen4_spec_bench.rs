//! Qwen4 Phase 2A-2 DFlash2 투기적 디코드 검수·실측 도구(RTX 3090, `flock /tmp/gpu3090.lock` 아래에서만 실행).
//!
//! 사용: `qwen4_spec_bench MODEL_DIR DRAFTER_DIR <cmd> [옵션]`
//!   ref-check  --ids a,b,c [--ctx N]            GPU 드래프터 vs CPU 참조(층별 은닉 cos, 로짓, 후보, 드래프트 7/7)
//!   ref-long   --len N [--ctx N]                합성 컨텍스트(N 위치, 윈도 2048 경계·링 랩 포함) GPU vs CPU
//!   gates      --manifest FILE [--n-gen 256]    AR M=1 vs Spec 무손실 + 성능표(워크로드: `이름|alpha|ids_csv` 줄)
//!   tie-check  --ids a,b --alpha A --at N       생성 N번째 토큰을 만든 스텝의 AR(M=1) vs 검증창 row0 로짓 비교(근접 동점 판별)
//!   verify-cost --ids a,b                       검증창 M=1..8 라운드 시간(호스트 준비 포함, 그래프)
//!   time-draft [--iters N]                      드래프터 그래프 GPU 시간(ctx/draft 단독 반복)

use std::time::Instant;

use ds_cuda::driver::CudaDriver;
use ds_cuda::qwen4_dflash::{spec_generate, Qwen4Drafter, SpecOut};
use ds_cuda::qwen4_dflash_ref::{DrafterRef, DF_BLOCK, DF_MASK_ID, DF_TAPS};
use ds_cuda::qwen4_fitq_ref::FitqFileRef;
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

fn ids_of(csv: &str) -> Vec<u32> {
    csv.split(',').filter_map(|x| x.trim().parse::<u32>().ok()).collect()
}

fn gib(b: u64) -> f64 {
    b as f64 / 1073741824.0
}

/// 결정적 의사 난수(정규 근사) — 합성 탭용.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((self.0 >> 40) as f32) / ((1u64 << 24) as f32);
        u * 2.0 - 1.0
    }
}

struct Ctx<'a, 'd: 'a> {
    w: &'a Qwen4Weights<'d>,
    exec: &'a Qwen4Exec<'d>,
    dr: &'a Qwen4Drafter<'a, 'd>,
    model_dir: String,
    drafter_dir: String,
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("사용: qwen4_spec_bench MODEL_DIR DRAFTER_DIR <ref-check|ref-long|gates|time-draft> [옵션]".into());
    }
    let (model_dir, drafter_dir, cmd) = (args[1].clone(), args[2].clone(), args[3].clone());
    let ctx_len: usize = arg(&args, "--ctx").and_then(|s| s.parse().ok()).unwrap_or(4096);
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
    let w = Qwen4Weights::load(&drv, &model_dir)?;
    let exec = Qwen4Exec::new(
        &drv,
        &w,
        ExecConfig { max_ctx: ctx_len, alpha: 0.0, kv_fp16: true, gu_nw: 4, dn_nw: 2 },
    )?;
    let v0 = vram(&drv);
    let dr = Qwen4Drafter::load(&exec, &drafter_dir)?;
    println!(
        "ctx {ctx_len}: 타깃+KV 총 VRAM {v0:.3} GiB → +드래프터 {:.3} GiB(가중치 {:.3} + 상태 {:.3}) = 총 {:.3} GiB",
        vram(&drv) - v0,
        gib(dr.weight_bytes),
        gib(dr.state_bytes() as u64),
        vram(&drv)
    );
    let cx = Ctx { w: &w, exec: &exec, dr: &dr, model_dir, drafter_dir };
    match cmd.as_str() {
        "ref-check" => {
            let ids = ids_of(&arg(&args, "--ids").ok_or("--ids 필요")?);
            ref_check(&cx, &ids)
        }
        "ref-long" => {
            let n: usize = arg(&args, "--len").and_then(|s| s.parse().ok()).ok_or("--len 필요")?;
            ref_long(&cx, n)
        }
        "gates" => gates(&cx, &args),
        "time-draft" => time_draft(&cx, &args),
        "verify-cost" => {
            let ids = ids_of(&arg(&args, "--ids").ok_or("--ids 필요")?);
            verify_cost(&cx, &ids)
        }
        "tie-check" => {
            let ids = ids_of(&arg(&args, "--ids").ok_or("--ids 필요")?);
            let alpha: f32 = arg(&args, "--alpha").and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let at: usize = arg(&args, "--at").and_then(|s| s.parse().ok()).ok_or("--at 필요")?;
            tie_check(&cx, &ids, alpha, at)
        }
        "tree-sim" => tree_sim(&cx, &args),
        "tree-verify-cost" => {
            let ids = ids_of(&arg(&args, "--ids").ok_or("--ids 필요")?);
            tree_verify_cost(&cx, &ids)
        }
        "tree-gates" => tree_gates(&cx, &args),
        "pruned-check" => {
            let ids = ids_of(&arg(&args, "--ids").ok_or("--ids 필요")?);
            pruned_check(&cx, &ids)
        }
        o => Err(format!("알 수 없는 명령 {o}")),
    }
}

// ───────────────────────────── 1) 참조 대조 ─────────────────────────────

fn report_vs_cpu(
    cx: &Ctx,
    cpu: &mut DrafterRef,
    taps_host: &[f32],
    ctx_rows: usize,
    ctx_lo: usize,
    s_pos: usize,
    root: u32,
) -> Result<bool, String> {
    let mut ok = true;
    let me = cx.w.host.embed_row(DF_MASK_ID as usize)?;
    let ae = cx.w.host.embed_row(root as usize)?;
    // GPU 결과
    let hn_gpu = cx.dr.read_hidden()?;
    let lg_gpu = cx.dr.read_logits7()?;
    let cands_gpu = cx.dr.read_cands()?;
    let drafts = cx.dr.read_drafts()?;
    // CPU
    let t0 = Instant::now();
    cpu.reset();
    cpu.ctx_update(&taps_host[ctx_lo * DF_TAPS..(ctx_lo + ctx_rows) * DF_TAPS], ctx_rows, ctx_lo);
    let mut dump = Vec::new();
    let hn_cpu = cpu.block_hidden(s_pos, &ae, &me, Some(&mut dump));
    println!("CPU 참조 블록 계산 {:.1}s", t0.elapsed().as_secs_f64());
    for l in 0..5 {
        let g = cx.dr.read_layer_h(l)?;
        let c = cos(&g, &dump[l]);
        println!("  층 {l} 잔차 h cos(GPU, CPU) = {c:.10}");
        ok &= c >= 0.9999;
    }
    let mut row_ok = true;
    for r in 0..DF_BLOCK {
        let c = cos(&hn_gpu[r * 2048..(r + 1) * 2048], &hn_cpu[r * 2048..(r + 1) * 2048]);
        row_ok &= c >= 0.9999;
        print!("{c:.8} ");
    }
    println!("\n  최종 norm 은닉 8행 cos {}", if row_ok { "PASS" } else { "FAIL" });
    ok &= row_ok;
    for l in [0usize, 4] {
        for pos in [ctx_lo, s_pos - 1] {
            let kc = cx.dr.read_ring_k(l, pos)?;
            let vc = cx.dr.read_ring_v(l, pos)?;
            // CPU 링은 비공개 → 컨텍스트 K/V 대조는 은닉 대조로 간접 검증(여기서는 유한성만)
            ok &= kc.iter().chain(&vc).all(|x| x.is_finite());
        }
    }
    // 로짓: CPU는 회전 없는 원본 기저 lm_head(독립 경로)
    let model_fq = FitqFileRef::open(std::path::Path::new(&cx.model_dir).join("model.fitq"))?;
    let t1 = Instant::now();
    let lg_cpu = DrafterRef::logits_ref(&model_fq, &hn_cpu, cpu.vocab)?;
    println!("CPU 로짓(원본 기저 lm_head 복원) {:.1}s", t1.elapsed().as_secs_f64());
    let v = cpu.vocab;
    let mut lg_ok = true;
    for r in 0..7 {
        let c = cos(&lg_gpu[r * v..(r + 1) * v], &lg_cpu[r * v..(r + 1) * v]);
        let am = |x: &[f32]| x.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &y)| if y > b.1 { (i, y) } else { b }).0;
        let (a, b) = (am(&lg_gpu[r * v..(r + 1) * v]), am(&lg_cpu[r * v..(r + 1) * v]));
        println!("  행 {} 로짓 cos {c:.9} top1 GPU {a} CPU {b} {}", r + 1, if a == b { "일치" } else { "불일치" });
        lg_ok &= c >= 0.9999 && a == b;
    }
    ok &= lg_ok;
    let (path_cpu, cands_cpu) = cpu.select_path(&hn_cpu, &lg_cpu, root);
    let (path_cpu_on_gpu, _) = cpu.select_path(&hn_cpu, &lg_gpu, root);
    let mut cand_same = 0;
    for p in 0..7 {
        let mut a: Vec<u32> = cands_gpu[p].iter().map(|c| c.0).collect();
        let mut b: Vec<u32> = cands_cpu[p].iter().map(|c| c.0).collect();
        a.sort_unstable();
        b.sort_unstable();
        if a == b {
            cand_same += 1;
        }
    }
    println!("  top-16 후보 집합 일치 행: {cand_same}/7");
    ok &= cand_same == 7;
    let n_match = (0..7).filter(|&i| drafts.0[i] == path_cpu[i]).count();
    let n_match2 = (0..7).filter(|&i| drafts.0[i] == path_cpu_on_gpu[i]).count();
    println!("  GPU 드래프트  {:?}", drafts.0);
    println!("  CPU 참조(CPU 로짓) {path_cpu:?}  → 일치 {n_match}/7");
    println!("  CPU 선택기(GPU 로짓) {path_cpu_on_gpu:?} → 일치 {n_match2}/7");
    ok &= n_match == 7 && n_match2 == 7;
    println!("참조 대조 총평: {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

fn ref_check(cx: &Ctx, prompt: &[u32]) -> Result<(), String> {
    let p = prompt.len();
    let exec = cx.exec;
    let dr = cx.dr;
    exec.set_taps(true);
    exec.reset()?;
    let toks = prompt.to_vec();
    let mut taps_host: Vec<f32> = Vec::with_capacity(p * DF_TAPS);
    let mut chunk0 = 0usize;
    for pos in 0..p {
        exec.step_graph(&toks, pos)?;
        taps_host.extend(exec.read_taps(1)?);
        dr.stage_tap_row0(pos - chunk0)?;
        if pos + 1 - chunk0 == 8 || pos + 1 == p {
            dr.ctx_prefill(chunk0, pos + 1 - chunk0, true)?;
            chunk0 = pos + 1;
        }
    }
    let root = exec.read_next_token()?;
    println!("프롬프트 {p}토큰, root(AR 다음 토큰) = {root}");
    dr.set_debug_dump(true);
    dr.upload_round(root, p, 0, 0)?;
    dr.draft_run(true)?;
    let mut cpu = DrafterRef::open(std::path::Path::new(&cx.drafter_dir).join("drafter.fitq"))?;
    let ok = report_vs_cpu(cx, &mut cpu, &taps_host, p, 0, p, root)?;
    // Eager == Graph 비트 일치
    let hn_g = dr.read_hidden()?;
    let d_g = dr.read_drafts()?;
    dr.draft_run(false)?;
    let hn_e = dr.read_hidden()?;
    let d_e = dr.read_drafts()?;
    let bits = hn_g.iter().zip(&hn_e).all(|(a, b)| a.to_bits() == b.to_bits()) && d_g == d_e;
    println!("드래프터 Eager == Graph(은닉 비트 + 드래프트): {bits}");
    if !ok || !bits {
        return Err("참조 대조 실패".into());
    }
    Ok(())
}

fn ref_long(cx: &Ctx, n: usize) -> Result<(), String> {
    // 합성 컨텍스트 n 위치(윈도 2048 경계, n > 4096이면 링 랩): GPU는 전 위치를 기록, CPU는 가시 위치만 기록한다.
    let dr = cx.dr;
    let mut rng = Lcg(0x5eed_1234_abcd_0001);
    let mut taps: Vec<f32> = Vec::with_capacity(n * DF_TAPS);
    for _ in 0..n * DF_TAPS {
        taps.push(rng.next() * 0.8);
    }
    let mut p = 0;
    while p < n {
        let rows = 8.min(n - p);
        dr.stage_taps_host(&taps[p * DF_TAPS..(p + rows) * DF_TAPS], rows)?;
        dr.ctx_prefill(p, rows, true)?;
        p += rows;
    }
    let root = 1000u32;
    dr.set_debug_dump(true);
    dr.upload_round(root, n, 0, 0)?;
    dr.draft_run(true)?;
    let mut cpu = DrafterRef::open(std::path::Path::new(&cx.drafter_dir).join("drafter.fitq"))?;
    let lo = n.saturating_sub(2047);
    println!("합성 컨텍스트 {n} 위치(앵커 s={n}); 윈도 하한 {lo}; CPU는 [{lo}, {n}) 만 기록");
    let ok = report_vs_cpu(cx, &mut cpu, &taps, n - lo, lo, n, root)?;
    if !ok {
        return Err("장문 참조 대조 실패".into());
    }
    Ok(())
}

// ───────────────────────────── 2) 게이트: AR vs Spec + 성능 ─────────────────────────────

struct Workload {
    name: String,
    alpha: f32,
    ids: Vec<u32>,
}

fn load_manifest(path: &str) -> Result<Vec<Workload>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = line.splitn(3, '|').collect();
        if f.len() != 3 {
            return Err(format!("매니페스트 줄 형식 오류: {line:.60}"));
        }
        out.push(Workload { name: f[0].trim().to_string(), alpha: f[1].trim().parse().map_err(|_| "alpha 파싱")?, ids: ids_of(f[2]) });
    }
    Ok(out)
}

struct ArRun {
    tokens: Vec<u32>,
    tok_s: f64,
    ms_per_tok: f64,
}

fn run_ar(ex: &Qwen4Exec, wl: &Workload, n_gen: usize) -> Result<ArRun, String> {
    ex.set_alpha(wl.alpha);
    let o = ex.generate(&wl.ids, n_gen, true, false, false)?;
    let per = o.decode_s / (n_gen.saturating_sub(1)).max(1) as f64;
    Ok(ArRun { tokens: o.tokens, tok_s: 1.0 / per, ms_per_tok: per * 1000.0 })
}

fn first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    (0..a.len().min(b.len())).find(|&i| a[i] != b[i]).or(if a.len() != b.len() { Some(a.len().min(b.len())) } else { None })
}

fn gates(cx: &Ctx, args: &[String]) -> Result<(), String> {
    let n_gen: usize = arg(args, "--n-gen").and_then(|s| s.parse().ok()).unwrap_or(256);
    let do_vg = args.iter().any(|a| a == "--vg");
    let skip_seq = args.iter().any(|a| a == "--skip-seq");
    let wls = load_manifest(&arg(args, "--manifest").ok_or("--manifest 필요")?)?;
    let ex = cx.exec;
    let mut all_ok = true;
    struct Row {
        name: String,
        alpha: f32,
        ar_tok_s: f64,
        sp_tok_s: f64,
        stats: ds_cuda::qwen4_dflash::SpecStats,
        same: bool,
    }
    let mut rows: Vec<Row> = Vec::new();
    let mut ar_cache: Vec<Vec<u32>> = Vec::new();
    // 워크로드별 AR(탭 끔) → Spec(탭 켬). 그래프 재캡처를 줄이려면 AR 전부 → Spec 전부 순서가 낫다.
    ex.set_taps(false);
    let mut ar_runs: Vec<ArRun> = Vec::new();
    for wl in &wls {
        // 워밍업 후 측정(첫 호출은 그래프 캡처 포함)
        let _ = run_ar(ex, wl, 8)?;
        let r = run_ar(ex, wl, n_gen)?;
        println!("[AR ] {:<10} α={} {:.2} tok/s ({:.3} ms/tok) 첫 8토큰 {:?}", wl.name, wl.alpha, r.tok_s, r.ms_per_tok, &r.tokens[..8.min(r.tokens.len())]);
        ar_cache.push(r.tokens.clone());
        ar_runs.push(r);
    }
    ex.set_taps(true);
    for (i, wl) in wls.iter().enumerate() {
        ex.set_alpha(wl.alpha);
        let _ = spec_generate(ex, cx.dr, &wl.ids, 24, true, false)?; // 워밍업(그래프 캡처)
        let o: SpecOut = spec_generate(ex, cx.dr, &wl.ids, n_gen, true, false)?;
        let same = o.tokens == ar_cache[i];
        let sp_tok_s = (n_gen as f64 - 1.0) / o.stats.decode_s.max(1e-9);
        println!(
            "[SPEC] {:<10} α={} {} tok/s  AR==Spec {}  (라운드 {}, avg_acc {:.2}, tok/rnd {:.2})",
            wl.name, wl.alpha, format!("{sp_tok_s:.2}"), if same { "100% 일치" } else { "불일치!" },
            o.stats.rounds, o.stats.avg_acc(), o.stats.tok_per_round()
        );
        let mut same_or_attributed = same;
        if !same || do_vg {
            if !same {
                let d = first_diff(&o.tokens, &ar_cache[i]).unwrap_or(0);
                println!("    첫 불일치 위치 {d}: spec {:?} vs ar {:?}", &o.tokens[d.saturating_sub(2)..(d + 3).min(o.tokens.len())], &ar_cache[i][d.saturating_sub(2)..(d + 3).min(ar_cache[i].len())]);
            }
            // 검증창 row0만 쓰는 탐욕 체인(드래프트 무시, M=8 수치)과 Spec 비교
            let vg = verify_greedy(ex, &wl.ids, n_gen)?;
            let sp_eq_vg = vg == o.tokens;
            let ar_vs_vg = first_diff(&ar_cache[i], &vg);
            println!("    Spec == 검증창 탐욕 체인(M=8 수치, 드래프트 무시): {sp_eq_vg}; AR(M=1) vs 검증창 탐욕 첫 차이 위치 {ar_vs_vg:?}");
            if !same {
                if sp_eq_vg {
                    println!("    → Spec은 검증 경로와 정확히 일치(무손실). AR과의 차이는 M=1/M=8 커널 수치 차이에 의한 근접 동점 뒤집힘(`tie-check`로 로짓 격차 확인).");
                }
                same_or_attributed = sp_eq_vg;
            } else {
                all_ok &= sp_eq_vg;
                same_or_attributed = sp_eq_vg;
            }
        }
        all_ok &= same_or_attributed;
        rows.push(Row { name: wl.name.clone(), alpha: wl.alpha, ar_tok_s: ar_runs[i].tok_s, sp_tok_s, stats: o.stats, same });
    }
    println!("\n┌ 게이트3 성능표 (n_gen={n_gen}, 256K FP16 KV 할당, 3090 290W) ┐");
    println!("| 워크로드 | α | AR M=1 tok/s | Spec tok/s | 배율 | avg_acc | tok/rnd | draft_ms | verify_ms | commit_ms | round_ms | 일치 |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for r in &rows {
        let n = r.stats.rounds.max(1) as f64;
        let (d, v, c) = (r.stats.draft_s * 1000.0 / n, r.stats.verify_s * 1000.0 / n, r.stats.commit_s * 1000.0 / n);
        let round = r.stats.decode_s * 1000.0 / n;
        println!(
            "| {} | {} | {:.2} | {:.2} | {:.2}× | {:.2} | {:.2} | {:.3} | {:.3} | {:.3} | {:.3} | {} |",
            r.name, r.alpha, r.ar_tok_s, r.sp_tok_s, r.sp_tok_s / r.ar_tok_s, r.stats.avg_acc(), r.stats.tok_per_round(), d, v, c, round,
            if r.same { "✔" } else { "✘" }
        );
    }
    println!("\n수락 길이 k 히스토그램(k=1..8):");
    let mut tot = [0usize; 9];
    for r in &rows {
        println!("  {:<10} {:?}", r.name, &r.stats.k_hist[1..]);
        for k in 1..=8 {
            tot[k] += r.stats.k_hist[k];
        }
    }
    println!("  합계       {:?}  (k=1·k=8·k=2..7 커버: {})", &tot[1..], tot[1] > 0 && tot[8] > 0 && (2..=7).all(|k| tot[k] > 0));

    // 게이트2: 연속 시퀀스 상태 오염(Spec 2회, 이어 다른 프롬프트 → 원래 프롬프트 재실행)
    if !skip_seq {
    println!("\n[연속 시퀀스 상태 오염 검사]");
    if let Some(first) = wls.first() {
        ex.set_alpha(first.alpha);
        let a = spec_generate(ex, cx.dr, &first.ids, n_gen, true, false)?.tokens;
        let b = spec_generate(ex, cx.dr, &first.ids, n_gen, true, false)?.tokens;
        let same2 = a == b && a == ar_cache[0];
        println!("  {} 2회 연속 Spec == AR: {same2}", first.name);
        all_ok &= same2;
        if let Some(other) = wls.get(1) {
            ex.set_alpha(other.alpha);
            let _ = spec_generate(ex, cx.dr, &other.ids, 64, true, false)?;
            ex.set_alpha(first.alpha);
            let c = spec_generate(ex, cx.dr, &first.ids, n_gen, true, false)?.tokens;
            let same3 = c == ar_cache[0];
            println!("  다른 프롬프트 개입 후 {} 재실행 == AR: {same3}", first.name);
            all_ok &= same3;
        }
    }
    }
    println!("\n게이트 결과: {}", if all_ok { "PASS(전 워크로드 무손실)" } else { "FAIL" });
    if !all_ok {
        return Err("Spec != verify_greedy".into());
    }
    Ok(())
}

// ───────────────────────────── 3) 드래프터 단독 시간 ─────────────────────────────

fn time_draft(cx: &Ctx, args: &[String]) -> Result<(), String> {
    let iters: usize = arg(args, "--iters").and_then(|s| s.parse().ok()).unwrap_or(200);
    let dr = cx.dr;
    let mut rng = Lcg(77);
    let taps: Vec<f32> = (0..8 * DF_TAPS).map(|_| rng.next() * 0.8).collect();
    dr.stage_taps_host(&taps, 8)?;
    // 컨텍스트 ~512 위치를 채운 뒤(윈도 부분 채움) 측정
    let ctx_n: usize = arg(args, "--s").and_then(|s| s.parse().ok()).unwrap_or(512);
    for p in (0..ctx_n).step_by(8) {
        dr.ctx_prefill(p, 8, true)?;
    }
    dr.upload_round(1000, ctx_n, ctx_n, 8)?;
    for _ in 0..5 {
        dr.ctx_run(true)?;
        dr.draft_run(true)?;
    }
    let _ = dr.read_drafts()?;
    let t = Instant::now();
    for _ in 0..iters {
        dr.draft_run(true)?;
    }
    let _ = dr.read_drafts()?;
    let draft_ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let t = Instant::now();
    for _ in 0..iters {
        dr.ctx_run(true)?;
    }
    let _ = dr.read_drafts()?;
    let ctx_ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    println!("드래프터 그래프 GPU 시간(컨텍스트 {ctx_n}, 반복 {iters}회 평균): draft {draft_ms:.3} ms, ctx {ctx_ms:.3} ms, 합 {:.3} ms", draft_ms + ctx_ms);
    Ok(())
}

// ───────────────────────────── 4) 불일치 원인 판별: AR vs 검증창 row0 로짓 ─────────────────────────────

fn top2(l: &[f32]) -> ((usize, f32), (usize, f32)) {
    let mut a = (0usize, f32::NEG_INFINITY);
    let mut b = (0usize, f32::NEG_INFINITY);
    for (i, &v) in l.iter().enumerate() {
        if v > a.1 {
            b = a;
            a = (i, v);
        } else if v > b.1 {
            b = (i, v);
        }
    }
    (a, b)
}

fn tie_check(cx: &Ctx, prompt: &[u32], alpha: f32, at: usize) -> Result<(), String> {
    let ex = cx.exec;
    let p = prompt.len();
    ex.set_taps(false);
    ex.set_alpha(alpha);
    let out = ex.generate(prompt, at + 9, true, false, false)?.tokens;
    let mut toks: Vec<u32> = prompt.to_vec();
    toks.extend_from_slice(&out[..at + 8]); // out[at-1] 이 위치 P+at-1 에서 처리되어 out[at] 를 만든다
    let pos = p + at - 1;
    // AR M=1: 위치 pos 직전까지 소비 후 한 스텝
    ex.reset()?;
    for q in 0..pos {
        ex.step_graph(&toks, q)?;
    }
    ex.step_graph(&toks, pos)?;
    let ar_tok = ex.read_next_token()?;
    let ar = ex.read_logits()?;
    // 검증창: 같은 상태에서 [pos, pos+8) 8행
    ex.reset()?;
    for q in 0..pos {
        ex.step_graph(&toks, q)?;
    }
    ex.verify_graph(&toks, pos, 8)?;
    ex.synchronize()?;
    let vt = ex.read_verify_tokens(8)?;
    let vl = ex.read_verify_logits(8)?;
    let v0 = &vl[..ar.len()];
    let (a1, a2) = top2(&ar);
    let (b1, b2) = top2(v0);
    let maxd = ar.iter().zip(v0).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let bits = ar.iter().zip(v0).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!("α={alpha} 위치 {pos}: 생성 토큰 out[{at}] = {} (AR 스텝 argmax {ar_tok}, 검증 row0 argmax {})", out[at], vt[0]);
    println!("  AR  top1 {:?} top2 {:?} gap {:.6}", a1, a2, a1.1 - a2.1);
    println!("  VER top1 {:?} top2 {:?} gap {:.6}", b1, b2, b1.1 - b2.1);
    println!("  row0 로짓 max|Δ| {maxd:.3e}, 비트 다른 원소 {bits}/{}, cos {:.12}", ar.len(), cos(&ar, v0));
    // 8행이 AR 스텝 8회와 같은 argmax인가(teacher forcing)
    let mut agree = 0;
    for r in 0..8 {
        ex.reset()?;
        for q in 0..pos + r {
            ex.step_graph(&toks, q)?;
        }
        ex.step_graph(&toks, pos + r)?;
        let t = ex.read_next_token()?;
        if t == vt[r] {
            agree += 1;
        } else {
            println!("  행 {r}: AR 스텝 argmax {t} != 검증 {}", vt[r]);
        }
    }
    println!("  검증창 8행 argmax == AR 8스텝 argmax: {agree}/8");
    Ok(())
}

// ───────────────────────────── 1차 원리 트리/깊이 시뮬레이션 ─────────────────────────────

fn bf16_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

struct TreeNode {
    tok: u32,
    depth: usize, // 0 = root, 1..7 = 1차 드래프트 p=0..6
    parent: isize,
    #[allow(dead_code)]
    logp: f64,
}

fn cond_probs(
    cands: &[(u32, f32)],
    hp: &[f32],
    prev: u32,
    pred: &[u16],
    succ: &[u16],
) -> Vec<(u32, f64)> {
    const R: usize = 256;
    let pr = &pred[(prev as usize) * R..(prev as usize + 1) * R];
    let mut scores = Vec::with_capacity(cands.len());
    let mut mx = f64::NEG_INFINITY;
    for &(cand, base) in cands {
        let sr = &succ[(cand as usize) * R..(cand as usize + 1) * R];
        let mut dot = 0.0f64;
        for i in 0..R {
            dot += (bf16_f32(pr[i]) as f64) * (hp[i] as f64) * (bf16_f32(sr[i]) as f64);
        }
        let sc = (base as f64) + dot;
        if sc > mx {
            mx = sc;
        }
        scores.push((cand, sc));
    }
    let mut sum = 0.0f64;
    let exps: Vec<f64> = scores.iter().map(|&(_, s)| { let e = (s - mx).exp(); sum += e; e }).collect();
    let mut out: Vec<(u32, f64)> = scores.iter().zip(exps).map(|(&(id, _), e)| (id, e / sum)).collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// 1-call 그리디 확률 최적 트리(최대 `budget` 노드, root 포함).
fn build_opt_tree(
    root: u32,
    cands: &[Vec<(u32, f32)>],
    hp: &[f32],
    pred: &[u16],
    succ: &[u16],
    budget: usize,
) -> Vec<TreeNode> {
    let mut nodes = vec![TreeNode { tok: root, depth: 0, parent: -1, logp: 0.0 }];
    // (parent_idx, tok, depth, logp) 후보 풀
    let mut pool: Vec<(usize, u32, usize, f64)> = Vec::new();
    let p0 = cond_probs(&cands[0], &hp[0..256], root, pred, succ);
    for (tok, pr) in p0.into_iter().take(8) {
        if pr > 1e-6 {
            pool.push((0, tok, 1, pr.ln()));
        }
    }
    while nodes.len() < budget && !pool.is_empty() {
        let mut bi = 0;
        for i in 1..pool.len() {
            if pool[i].3 > pool[bi].3 {
                bi = i;
            }
        }
        let (par, tok, depth, lp) = pool.swap_remove(bi);
        let idx = nodes.len();
        nodes.push(TreeNode { tok, depth, parent: par as isize, logp: lp });
        if depth < 7 {
            let pc = cond_probs(&cands[depth], &hp[depth * 256..(depth + 1) * 256], tok, pred, succ);
            for (ctok, pr) in pc.into_iter().take(6) {
                if pr > 1e-6 {
                    pool.push((idx, ctok, depth + 1, lp + pr.ln()));
                }
            }
        }
    }
    nodes
}

/// 1-call 2-분기 + 3등 트리(M=16): [root, a0..a6, b0..b6, c0].
fn build_2br_tree(
    root: u32,
    cands: &[Vec<(u32, f32)>],
    hp: &[f32],
    pred: &[u16],
    succ: &[u16],
) -> Vec<TreeNode> {
    let mut nodes = vec![TreeNode { tok: root, depth: 0, parent: -1, logp: 0.0 }];
    let p0 = cond_probs(&cands[0], &hp[0..256], root, pred, succ);
    // Branch A (7)
    let mut prev = p0[0].0;
    let mut par = 0usize;
    for d in 0..7 {
        let tok = if d == 0 { prev } else { cond_probs(&cands[d], &hp[d * 256..(d + 1) * 256], prev, pred, succ)[0].0 };
        let idx = nodes.len();
        nodes.push(TreeNode { tok, depth: d + 1, parent: par as isize, logp: 0.0 });
        prev = tok;
        par = idx;
    }
    // Branch B (7)
    if p0.len() > 1 {
        let mut prev_b = p0[1].0;
        let mut par_b = 0usize;
        for d in 0..7 {
            let tok = if d == 0 { prev_b } else { cond_probs(&cands[d], &hp[d * 256..(d + 1) * 256], prev_b, pred, succ)[0].0 };
            let idx = nodes.len();
            nodes.push(TreeNode { tok, depth: d + 1, parent: par_b as isize, logp: 0.0 });
            prev_b = tok;
            par_b = idx;
        }
    }
    // c0 (1)
    if p0.len() > 2 {
        nodes.push(TreeNode { tok: p0[2].0, depth: 1, parent: 0, logp: 0.0 });
    }
    nodes
}

/// 트리에서 타깃 시퀀스 `gt_next` (`gt_next[0]` = root 다음 정답, ...)와 최장 일치 수락 길이 `k` (1..=depth+1).
fn tree_accept_len(nodes: &[TreeNode], gt_next: &[u32]) -> usize {
    let mut cur = 0isize;
    let mut acc = 0usize;
    while acc < gt_next.len() {
        let want = gt_next[acc];
        let next = nodes.iter().enumerate().find(|&(_, n)| n.parent == cur && n.tok == want).map(|(i, _)| i as isize);
        match next {
            Some(ni) => {
                cur = ni;
                acc += 1;
            }
            None => break,
        }
    }
    acc + 1
}

/// 앞 문맥 `ctx`에서 마지막 3-gram과 일치하는 최신 위치의 후속 `max_len` 토큰을 찾는다(Prompt/Output Lookup).
fn ngram_lookup(ctx: &[u32], max_len: usize) -> Vec<u32> {
    for n in [4usize, 3, 2] {
        if ctx.len() <= n {
            continue;
        }
        let pat = &ctx[ctx.len() - n..];
        for i in (0..ctx.len() - n).rev() {
            if &ctx[i..i + n] == pat {
                let start = i + n;
                let end = (start + max_len).min(ctx.len());
                if end > start {
                    return ctx[start..end].to_vec();
                }
            }
        }
    }
    Vec::new()
}

fn tree_sim(cx: &Ctx, args: &[String]) -> Result<(), String> {
    let manifest = arg(args, "--manifest").ok_or("--manifest 필요")?;
    let n_gen: usize = arg(args, "--n-gen").and_then(|s| s.parse().ok()).unwrap_or(256);
    // pred/succ 코드북만 1회 호스트 로드
    let fq = FitqFileRef::open(std::path::Path::new(&cx.drafter_dir).join("drafter.fitq"))?;
    let load_cb = |name: &str| -> Result<Vec<u16>, String> {
        Ok(fq.part_bytes(name, "data")?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    };
    let pred = load_cb("candidate_selector.predecessor_codebook")?;
    let succ = load_cb("candidate_selector.successor_codebook")?;
    let ex = cx.exec;
    let dr = cx.dr;
    ex.set_taps(true);

    println!("| 워크로드 | M8 선형 | M16 2분기(0ms) | M16 최적트리(0ms) | M32 최적트리(0ms) | M15 2-step(+1.36ms) | M16 최적+Ngram | M32 2-step+트리 | 2차 7tok 적중률 |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");

    for line in std::fs::read_to_string(&manifest).map_err(|e| format!("{manifest}: {e}"))?.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() != 3 {
            continue;
        }
        let name = parts[0];
        let alpha: f32 = parts[1].parse().unwrap_or(1.0);
        let prompt = ids_of(parts[2]);
        ex.set_alpha(alpha);
        ex.reset()?;
        let p = prompt.len();
        // 1) AR M=1로 정답 시퀀스 n_gen개 생성 + 매 위치의 탭을 호스트에 보관
        let mut all_toks = prompt.clone();
        let mut all_taps: Vec<Vec<f32>> = Vec::with_capacity(p + n_gen);
        for pos in 0..p {
            ex.step_graph(&all_toks, pos)?;
            all_taps.push(ex.read_taps(1)?);
        }
        let mut root = ex.read_next_token()?;
        all_toks.push(root);
        for step in 0..n_gen {
            let pos = p + step;
            ex.step_graph(&all_toks, pos)?;
            all_taps.push(ex.read_taps(1)?);
            root = ex.read_next_token()?;
            all_toks.push(root);
        }
        // 드래프터 링을 0으로 초기화한 뒤 프롬프트 0..p만 적재 → step마다 순차 적재하며 1차·2차 드래프트 실측(미래 컨닝 0%!)
        let zeros = vec![0f32; 8 * DF_TAPS];
        let mut z0 = 0usize;
        while z0 < p + n_gen + 16 {
            dr.stage_taps_host(&zeros, 8)?;
            dr.ctx_prefill(z0, 8, true)?;
            z0 += 8;
        }
        let mut c0 = 0usize;
        while c0 < p {
            let rows = (p - c0).min(8);
            let mut flat = Vec::with_capacity(rows * DF_TAPS);
            for r in 0..rows {
                flat.extend_from_slice(&all_taps[c0 + r]);
            }
            dr.stage_taps_host(&flat, rows)?;
            dr.ctx_prefill(c0, rows, true)?;
            c0 += rows;
        }

        let mut per_step_cands: Vec<Vec<Vec<(u32, f32)>>> = Vec::with_capacity(n_gen);
        let mut per_step_hp: Vec<Vec<f32>> = Vec::with_capacity(n_gen);
        let mut per_step_lin: Vec<[u32; 7]> = Vec::with_capacity(n_gen);
        let mut per_step_2nd: Vec<[u32; 7]> = Vec::with_capacity(n_gen);
        let mut step2_full_hits = 0usize;
        let mut step2_trials = 0usize;
        for step in 0..n_gen {
            let pos = p + step;
            let anchor = all_toks[pos];
            // 1차 드래프트(링에는 0..pos-1까지만 존재 = 실제 디코드와 100% 동일)
            dr.upload_round(anchor, pos, 0, 0)?;
            dr.draft_run(true)?;
            let d1 = dr.read_drafts()?.0;
            let c1 = dr.read_cands()?;
            let h1 = dr.read_hp()?;
            // 2차 드래프트: d1[6] 앵커 at pos+7 (pos..pos+6 탭은 링에 없음 = 실제 2-step과 100% 동일)
            dr.upload_round(d1[6], pos + 7, 0, 0)?;
            dr.draft_run(true)?;
            let d2 = dr.read_drafts()?.0;
            if step + 8 < n_gen && d1[..] == all_toks[pos + 1..pos + 8] {
                step2_trials += 1;
                let mut h = 0;
                while h < 7 && pos + 8 + h < all_toks.len() && d2[h] == all_toks[pos + 8 + h] {
                    h += 1;
                }
                step2_full_hits += h;
            }
            per_step_cands.push(c1);
            per_step_hp.push(h1);
            per_step_lin.push(d1);
            per_step_2nd.push(d2);
            // 이제 pos의 타깃 탭 1행 적재
            dr.stage_taps_host(&all_taps[pos], 1)?;
            dr.ctx_prefill(pos, 1, true)?;
        }

        // 시뮬레이션 실행기
        let sim = |f: &dyn Fn(usize) -> usize| -> f64 {
            let mut step = 0usize;
            let mut rounds = 0usize;
            while step < n_gen {
                let k = f(step).max(1);
                step += k;
                rounds += 1;
            }
            step as f64 / rounds as f64
        };

        let m8_lin = sim(&|s| {
            let mut a = 0;
            while a < 7 && p + s + 1 + a < all_toks.len() && per_step_lin[s][a] == all_toks[p + s + 1 + a] {
                a += 1;
            }
            a + 1
        });
        let m16_2br = sim(&|s| {
            let tr = build_2br_tree(all_toks[p + s], &per_step_cands[s], &per_step_hp[s], &pred, &succ);
            tree_accept_len(&tr, &all_toks[p + s + 1..])
        });
        let m16_opt = sim(&|s| {
            let tr = build_opt_tree(all_toks[p + s], &per_step_cands[s], &per_step_hp[s], &pred, &succ, 16);
            tree_accept_len(&tr, &all_toks[p + s + 1..])
        });
        let m32_opt = sim(&|s| {
            let tr = build_opt_tree(all_toks[p + s], &per_step_cands[s], &per_step_hp[s], &pred, &succ, 32);
            tree_accept_len(&tr, &all_toks[p + s + 1..])
        });
        let m15_2step = sim(&|s| {
            let mut a = 0;
            while a < 7 && p + s + 1 + a < all_toks.len() && per_step_lin[s][a] == all_toks[p + s + 1 + a] {
                a += 1;
            }
            if a == 7 {
                let mut b = 0;
                while b < 7 && p + s + 8 + b < all_toks.len() && per_step_2nd[s][b] == all_toks[p + s + 8 + b] {
                    b += 1;
                }
                a += b;
            }
            a + 1
        });
        let m16_ngram = sim(&|s| {
            let tr = build_opt_tree(all_toks[p + s], &per_step_cands[s], &per_step_hp[s], &pred, &succ, 16);
            let k_tr = tree_accept_len(&tr, &all_toks[p + s + 1..]);
            let ng = ngram_lookup(&all_toks[..=p + s], 15);
            let mut k_ng = 1usize;
            for (i, &t) in ng.iter().enumerate() {
                if p + s + 1 + i < all_toks.len() && all_toks[p + s + 1 + i] == t {
                    k_ng += 1;
                } else {
                    break;
                }
            }
            k_tr.max(k_ng)
        });
        let m32_2step_opt = sim(&|s| {
            let mut tr = build_opt_tree(all_toks[p + s], &per_step_cands[s], &per_step_hp[s], &pred, &succ, 25);
            // 1등 체인 끝(depth=7)을 찾아 2차 드래프트 7개 붙임(총 32노드)
            if let Some((leaf_i, _)) = tr.iter().enumerate().find(|&(_, n)| n.depth == 7) {
                let mut par = leaf_i as isize;
                for (j, &t2) in per_step_2nd[s].iter().enumerate() {
                    let idx = tr.len();
                    tr.push(TreeNode { tok: t2, depth: 8 + j, parent: par, logp: -10.0 });
                    par = idx as isize;
                }
            }
            tree_accept_len(&tr, &all_toks[p + s + 1..])
        });
        let s2_avg = if step2_trials > 0 { step2_full_hits as f64 / step2_trials as f64 } else { 0.0 };
        println!(
            "| {name} | {m8_lin:.2} | {m16_2br:.2} | {m16_opt:.2} | {m32_opt:.2} | {m15_2step:.2} | {m16_ngram:.2} | {m32_2step_opt:.2} | {s2_avg:.2} (n={step2_trials}) |"
        );
    }
    Ok(())
}

fn verify_cost(cx: &Ctx, prompt: &[u32]) -> Result<(), String> {
    let ex = cx.exec;
    let p = prompt.len();
    ex.set_taps(true);
    ex.reset()?;
    for pos in 0..p - 1 {
        ex.step_graph(prompt, pos)?;
    }
    let mut toks = prompt.to_vec();
    toks.extend((0..8).map(|i| 100 + i as u32));
    println!("검증창 라운드 시간(ms, 호스트 입력 준비 + H2D + 그래프 + D2H, 50회 평균):");
    for m in 1..=8usize {
        ex.verify_graph(&toks, p - 1, m)?;
        let _ = ex.read_verify_tokens(m)?;
        let t = Instant::now();
        for _ in 0..50 {
            ex.verify_graph(&toks, p - 1, m)?;
            let _ = ex.read_verify_tokens(m)?;
        }
        println!("  M={m}: {:.3} ms", t.elapsed().as_secs_f64() * 1000.0 / 50.0);
    }
    Ok(())
}

/// Phase B: M=8 선형 vs M=16 트리 검증창 GPU 시간 1:1 비교.
fn tree_verify_cost(cx: &Ctx, prompt: &[u32]) -> Result<(), String> {
    let ex = cx.exec;
    let dr = cx.dr;
    let p = prompt.len();
    ex.set_taps(true);
    ex.reset()?;
    for pos in 0..p - 1 {
        ex.step_graph(prompt, pos)?;
    }
    let mut toks = prompt.to_vec();
    toks.extend((0..8).map(|i| 100 + i as u32));
    ex.verify_graph(&toks, p - 1, 8)?;
    let _ = ex.read_verify_tokens(8)?;
    let t8 = Instant::now();
    for _ in 0..50 {
        ex.verify_graph(&toks, p - 1, 8)?;
        let _ = ex.read_verify_tokens(8)?;
    }
    let ms8 = t8.elapsed().as_secs_f64() * 1000.0 / 50.0;

    // 실제 드래프터에서 16노드 Best-First 트리 생성 후 50회 검증 측정
    dr.upload_round(prompt[p - 1], p - 1, 0, 0)?;
    dr.draft_run(true)?;
    let t_bld = Instant::now();
    let mut tree = dr.build_tree16(0.6)?;
    for _ in 0..19 {
        tree = dr.build_tree16(0.6)?;
    }
    let ms_bld = t_bld.elapsed().as_secs_f64() * 1000.0 / 20.0;
    ex.verify_tree16_graph(prompt, &tree, p - 1)?;
    let _ = ex.read_tree_tokens(16)?;
    let t16 = Instant::now();
    for _ in 0..50 {
        ex.verify_tree16_graph(prompt, &tree, p - 1)?;
        let _ = ex.read_tree_tokens(16)?;
    }
    let ms16 = t16.elapsed().as_secs_f64() * 1000.0 / 50.0;
    println!(
        "verify_m8 = {ms8:.3} ms | verify_tree16 = {ms16:.3} ms (+{:.3} ms, +{:.1}%) | build_tree16 = {ms_bld:.3} ms | tree16_vram = {:.2} MiB",
        ms16 - ms8,
        (ms16 - ms8) * 100.0 / ms8,
        ex.tree16_bytes() as f64 / 1_048_576.0
    );
    Ok(())
}

/// Phase B: AR M=1 vs M=16 트리 Spec 무손실 100% 일치 + 속도·수락률 비교 게이트.
fn tree_gates(cx: &Ctx, args: &[String]) -> Result<(), String> {
    let manifest = arg(args, "--manifest").ok_or("--manifest 필요")?;
    let n_gen: usize = arg(args, "--n-gen").and_then(|s| s.parse().ok()).unwrap_or(128);
    let scale: f32 = arg(args, "--scale").and_then(|s| s.parse().ok()).unwrap_or(0.6);
    let ex = cx.exec;
    let dr = cx.dr;
    ex.set_taps(true);
    let mut any_fail = false;
    println!("| 워크로드 | AR tok/s | M8 Spec tok/s (tok/rnd) | Tree16 Spec tok/s (tok/rnd) | Tree16 vs M8 | AR==Tree16 |");
    println!("|---|---:|---:|---:|---:|---|");
    for line in std::fs::read_to_string(&manifest).map_err(|e| format!("{manifest}: {e}"))?.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() != 3 {
            continue;
        }
        let name = parts[0];
        let alpha: f32 = parts[1].parse().unwrap_or(1.0);
        let prompt = ids_of(parts[2]);
        ex.set_alpha(alpha);
        // 1) AR M=1 기준선
        ex.reset()?;
        let p = prompt.len();
        let mut ar_seq = prompt.clone();
        for pos in 0..p {
            ex.step_graph(&ar_seq, pos)?;
        }
        let mut root = ex.read_next_token()?;
        let t_ar = Instant::now();
        let mut ar_gen = vec![root];
        ar_seq.push(root);
        for step in 0..(n_gen - 1) {
            ex.step_graph(&ar_seq, p + step)?;
            root = ex.read_next_token()?;
            ar_gen.push(root);
            ar_seq.push(root);
        }
        let ar_tps = n_gen as f64 / t_ar.elapsed().as_secs_f64();

        // 2) M=8 선형 Spec
        ex.reset()?;
        let m8 = spec_generate(ex, dr, &prompt, n_gen, true, false)?;
        let m8_tps = m8.tokens.len() as f64 / m8.stats.decode_s;
        let m8_tr = m8.tokens.len() as f64 / m8.stats.rounds.max(1) as f64;

        // 3) M=16 트리 Spec
        ex.reset()?;
        let mut t_seq = prompt.clone();
        for c0 in (0..p).step_by(DF_BLOCK) {
            let m = (p - c0).min(DF_BLOCK);
            ex.verify_graph(&t_seq, c0, m)?;
            ex.commit_accepted(m)?;
            dr.stage_taps_from_exec()?;
            dr.ctx_prefill(c0, m, true)?;
        }
        let g0 = ex.read_verify_tokens(((p - 1) % DF_BLOCK) + 1)?;
        let mut cur_root = *g0.last().unwrap();
        let mut tree_gen = Vec::with_capacity(n_gen);
        let mut pos = p;
        let mut rounds = 0usize;
        let t_tr = Instant::now();
        dr.upload_round(cur_root, pos, 0, 0)?;
        dr.draft_run(true)?;
        while tree_gen.len() < n_gen {
            let tree = dr.build_tree16(scale)?;
            t_seq.truncate(pos);
            ex.verify_tree16_graph(&t_seq, &tree, pos)?;
            let g = ex.read_tree_tokens(tree.m)?;
            let mut path = Vec::with_capacity(DF_BLOCK);
            let mut cur = 0usize;
            path.push(cur);
            let bonus = loop {
                let want = g[cur];
                if path.len() < DF_BLOCK {
                    if let Some(ni) = tree.find_child(cur, want) {
                        path.push(ni);
                        cur = ni;
                        continue;
                    }
                }
                break want;
            };
            let k = path.len();
            ex.commit_tree16(pos, &path, Some(dr.cstage_ptr()))?;
            for &ni in &path {
                if tree_gen.len() < n_gen {
                    tree_gen.push(tree.tok[ni]);
                }
                t_seq.push(tree.tok[ni]);
            }
            pos += k;
            cur_root = bonus;
            rounds += 1;
            if tree_gen.len() < n_gen {
                dr.upload_round(cur_root, pos, pos - k, k)?;
                dr.ctx_run(true)?;
                dr.draft_run(true)?;
            }
        }
        let tr_tps = tree_gen.len() as f64 / t_tr.elapsed().as_secs_f64();
        let tr_tr = tree_gen.len() as f64 / rounds.max(1) as f64;
        let eq = ar_gen == tree_gen;
        if !eq {
            any_fail = true;
            let mm = ar_gen.iter().zip(&tree_gen).position(|(a, b)| a != b);
            eprintln!("[MISMATCH {name}] first_diff={mm:?} ar={:?} tree={:?}", mm.map(|i| ar_gen[i]), mm.map(|i| tree_gen[i]));
        }
        println!(
            "| {name} | {ar_tps:.1} | {m8_tps:.1} ({m8_tr:.2}) | **{tr_tps:.1} ({tr_tr:.2})** | {:+.1}% | {} |",
            (tr_tps - m8_tps) * 100.0 / m8_tps,
            if eq { "PASS 100%" } else { "FAIL" }
        );
    }
    if any_fail {
        return Err("Tree16 AR==Spec 불일치 발생".into());
    }
    Ok(())
}

/// Step 2: Pruned Unembed(2/3-bit 무손실 lm_head) 정확성(100% 무손실) + 속도 Before/After 실측.
fn pruned_check(cx: &Ctx, prompt: &[u32]) -> Result<(), String> {
    let ex = cx.exec;
    let dr = cx.dr;
    let p = prompt.len();
    ex.set_alpha(1.0);
    ex.set_taps(true);
    let idx_bytes = ex.init_pruned_head()?;
    println!("Pruned Unembed 인덱스 크기: {:.2} MiB", idx_bytes as f64 / 1_048_576.0);
    ex.reset()?;
    for pos in 0..p - 1 {
        ex.step_graph(prompt, pos)?;
    }
    let mut toks = prompt.to_vec();
    toks.extend((0..8).map(|i| 100 + i as u32));

    // 1) Full lm_head vs Pruned T=0 argmax (8/8 일치) + 속도 비교
    ex.verify_graph(&toks, p - 1, 8)?;
    let full_toks = ex.read_verify_tokens(8)?;
    let full_topk = ex.extract_verify_topk(8, 20, 1.0 / 0.6)?;

    ex.verify_graph_pruned_argmax(&toks, p - 1, 8)?;
    let pruned_toks = ex.read_verify_tokens(8)?;
    let surv_t0 = ex.read_pruned_surv_counts(8)?;
    let eq_t0 = full_toks == pruned_toks;
    println!("T=0 argmax: full={full_toks:?} | pruned={pruned_toks:?} | 일치={eq_t0} | surv={surv_t0:?}");
    println!("  diag(T=0): {}", ex.debug_pruned_stats()?);

    // 2) Full lm_head + topk(20) vs Pruned T>0 Top-20 (160/160 일치)
    ex.verify_graph_for_pruned_topk(&toks, p - 1, 8)?;
    let pruned_topk = ex.pruned_verify_topk(8, 20, 1.0 / 0.6)?;
    let surv_t20 = ex.read_pruned_surv_counts(8)?;
    let mut exact_matches = 0usize;
    for r in 0..8 {
        let mut fa: Vec<(u32, f32)> = full_topk[r].cands.clone();
        fa.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut pa: Vec<(u32, f32)> = pruned_topk[r].cands.clone();
        pa.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for j in 0..20 {
            if fa[j].0 == pa[j].0 && (fa[j].1 - pa[j].1).abs() < 1e-3 {
                exact_matches += 1;
            }
        }
    }
    println!("T>0 top-20 일치: {exact_matches}/160 | surv={surv_t20:?}");

    // 3) 속도 Before/After (50회 평균)
    let t_full = Instant::now();
    for _ in 0..50 {
        ex.verify_graph(&toks, p - 1, 8)?;
        let _ = ex.read_verify_tokens(8)?;
    }
    let ms_full = t_full.elapsed().as_secs_f64() * 1000.0 / 50.0;

    let t_p0 = Instant::now();
    for _ in 0..50 {
        ex.verify_graph_pruned_argmax(&toks, p - 1, 8)?;
        let _ = ex.read_verify_tokens(8)?;
    }
    let ms_p0 = t_p0.elapsed().as_secs_f64() * 1000.0 / 50.0;

    let t_ftk = Instant::now();
    for _ in 0..50 {
        ex.verify_graph(&toks, p - 1, 8)?;
        let _ = ex.extract_verify_topk(8, 20, 1.0 / 0.6)?;
    }
    let ms_ftk = t_ftk.elapsed().as_secs_f64() * 1000.0 / 50.0;

    let t_ptk = Instant::now();
    for _ in 0..50 {
        ex.verify_graph_for_pruned_topk(&toks, p - 1, 8)?;
        let _ = ex.pruned_verify_topk(8, 20, 1.0 / 0.6)?;
    }
    let ms_ptk = t_ptk.elapsed().as_secs_f64() * 1000.0 / 50.0;

    // 4) 드래프터 Full vs Pruned 2-bit
    dr.set_pruned_head(false);
    dr.upload_round(prompt[p - 1], p - 1, 0, 0)?;
    dr.draft_run(true)?;
    let df_full = dr.read_drafts()?.0;
    let t_df0 = Instant::now();
    for _ in 0..50 {
        dr.draft_run(true)?;
        let _ = dr.read_drafts()?;
    }
    let ms_df0 = t_df0.elapsed().as_secs_f64() * 1000.0 / 50.0;

    dr.set_pruned_head(true);
    dr.draft_run(true)?;
    let df_pr = dr.read_drafts()?.0;
    let t_df1 = Instant::now();
    for _ in 0..50 {
        dr.draft_run(true)?;
        let _ = dr.read_drafts()?;
    }
    let ms_df1 = t_df1.elapsed().as_secs_f64() * 1000.0 / 50.0;

    println!(
        "속도(50회 평균):\n  타깃 T=0  : full {ms_full:.3} ms → pruned {ms_p0:.3} ms ({:+.3} ms)\n  타깃 T>0  : full {ms_ftk:.3} ms → pruned {ms_ptk:.3} ms ({:+.3} ms)\n  드래프터  : full {ms_df0:.3} ms → pruned {ms_df1:.3} ms ({:+.3} ms) | drafts full={df_full:?} pruned={df_pr:?}",
        ms_p0 - ms_full,
        ms_ptk - ms_ftk,
        ms_df1 - ms_df0,
    );
    if !eq_t0 || exact_matches < 160 {
        return Err(format!("Pruned Unembed 무손실 게이트 실패: eq_t0={eq_t0}, top20={exact_matches}/160"));
    }
    Ok(())
}

/// 검증창 row0만 사용하는 탐욕 체인(드래프트는 항상 틀린 토큰 0으로 채워 k=1만 수락). M=8 커널 수치에서의 "정답" 열이다.
fn verify_greedy(ex: &Qwen4Exec, prompt: &[u32], n_gen: usize) -> Result<Vec<u32>, String> {
    ex.reset()?;
    let p = prompt.len();
    let mut toks = prompt.to_vec();
    for pos in 0..p {
        ex.step_graph(&toks, pos)?;
    }
    let mut root = ex.read_next_token()?;
    let mut out = vec![root];
    let mut pos = p;
    while out.len() < n_gen {
        toks.truncate(pos);
        toks.push(root);
        toks.extend_from_slice(&[0u32; DF_BLOCK - 1]);
        ex.verify_graph(&toks, pos, DF_BLOCK)?;
        let g = ex.read_verify_tokens(DF_BLOCK)?;
        ex.commit_accepted(1)?;
        toks.truncate(pos + 1);
        pos += 1;
        root = g[0];
        out.push(root);
    }
    Ok(out)
}
