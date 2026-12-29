//! Hy4.1 롱컨텍스트 정식 벤치(실모델·GPU0 전용, `#[ignore]`). S31(2026-12-29) 하네스를 정식화했다.
//!
//! 신규 다도메인 코퍼스(`HY41_LONGCTX_CORPUS`, `scripts/hy41/longctx_corpus.py` 산출물)를 cap
//! `HY41_LONGCTX_CAP`(132096) 실행기에 `HY41_LONGCTX_STEP`(2048)토큰씩 누적 프리필하고, 측정 구간마다 AR
//! `HY41_LONGCTX_DEC`(16)토큰(fix:2 지점은 `HY41_LONGCTX_FIX_DEC`(24)토큰 추가)을 생성한 뒤 KV를 정확히 구간 끝으로
//! 되돌린다(SWA 링·DFly sel 스냅샷 복원 + 층별 end·pos·토큰 히스토리). 구간 오류 시 위치·VRAM을 남기고 중단한다.
//! - 기본(마일스톤): 2K/8K/10K/16K/32K/64K/96K/128K 직전 2K 청크만 S31 측정 B와 같은 절차(청크 2048 프리필 →
//!   AR → fix:2)로 측정하고, 중간 구간은 `HY41_LONGCTX_ADV_CHUNK`(8192) 청크로 측정 없이 전진한다.
//!   실행기 프리필 예약이 전진 청크 기준이라 S31(예약 2048) 대비 상주 전문가 슬롯이 줄어든다(LOAD 줄 `resident`).
//!   S31과 VRAM 분할까지 같게 하려면 `HY41_LONGCTX_ADV_CHUNK=2048`.
//! - `HY41_LONGCTX_FULL=1`: 2K 64구간 전부 측정(S31 측정 B와 동일 조건).
//!
//! 출력: 구간별 `LONGCTX_SEG` 로그와 CSV(`HY41_LONGCTX_CSV`, 기본 `hy41_longctx.csv`, 구간마다 갱신).
//! 실행 예(테스트 바이너리, S31 env와 동일):
//! `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 HY41_LONGCTX_CORPUS=<corpus.txt> <bin>
//!  hy41_exec::longctx_bench::hy41_longctx_bench --exact --ignored --nocapture --test-threads=1`
use super::tests::argmax_row;
use super::*;
use std::path::Path;

/// 마일스톤 모드 측정 구간 끝 위치(직전 2K 청크를 측정).
const MILESTONES: [usize; 8] = [2048, 8192, 10240, 16384, 32768, 65536, 98304, 131072];
/// fix:2(DFly K=2) 디코드를 추가로 재는 구간 끝 위치(S31과 동일).
const FIX2_AT: [usize; 7] = [2048, 8192, 16384, 32768, 65536, 98304, 131072];
const CSV_HEADER: &str = "idx,ctx,idx_multi,pf_wall_s,prefill_tps,attn_route_s,moe_s,combine_s,other_s,pf_hit,pf_bus,\
pf_bus_gib,pf_cpu,free_after_pf_mib,ar_gen,ar_ms_tok,ar_tps,ar_hit_pct,ar_miss_tok,ar_prom,ar_pool_ms_tok,ar_bus_tok,\
ar_cpu_tok,free_after_dec_mib,fix2_gen,fix2_rounds,fix2_tok_rnd,fix2_ms_tok,fix2_tps,fix2_hit_pct,ar_fix2_prefix_chars,ar_text";

type Span = [(usize, usize); crate::hy41_dfly::DFLY_TARGET_KV_LAYERS.len()];

/// 디코드 직전 상태: SWA 링(층별 512행 FP32 전체) + DFly sel 버퍼·스팬. DSA KV·인덱서 풀 키는 절대 위치라
/// 다음 프리필이 덮어쓰고, 풀 꼬리 오프셋은 `start % 4 == 0`이라 복원이 필요 없다.
struct Snap {
    rings: Vec<(usize, Vec<u8>)>,
    dsel: Vec<u8>,
    span: Span,
}

/// 프리필 1회 측정값(초·개수·MiB).
struct Pf {
    wall: f64,
    phase: [f64; 3],
    hit: u64,
    bus: u64,
    bus_gib: f64,
    cpu: u64,
    free_mib: f64,
}

/// 디코드 1회 측정값.
struct Dec {
    gen: usize,
    rounds: usize,
    ms_tok: f64,
    tps: f64,
    hit: f64,
    miss_tok: f64,
    prom: u64,
    pool_ms_tok: f64,
    bus_tok: f64,
    cpu_tok: f64,
    text: String,
}

fn mib(b: usize) -> f64 {
    b as f64 / 1048576.0
}

fn free_mib(driver: &CudaDriver) -> Result<f64> {
    Ok(mib(driver.mem_get_info().map_err(err)?.0 as usize))
}

/// 프리필 전후 프로세스 카운터. 각 파일을 한 번씩 읽어 측정 자체의 syscr 2건을 뺀다.
fn proc_counts() -> Option<[u64; 3]> {
    use std::io::Read;
    let mut buf = [0u8; 4096];
    let n = std::fs::File::open("/proc/self/stat").ok()?.read(&mut buf).ok()?;
    let stat = std::str::from_utf8(&buf[..n]).ok()?;
    let major = stat.rsplit_once(')')?.1.split_whitespace().nth(9)?.parse().ok()?;
    let n = std::fs::File::open("/proc/self/io").ok()?.read(&mut buf).ok()?;
    let io = std::str::from_utf8(&buf[..n]).ok()?;
    let count = |key: &str| io.lines().find_map(|l| l.strip_prefix(key))?.trim().parse::<u64>().ok();
    Some([major, count("syscr:")?, count("read_bytes:")?])
}

fn prefill(e: &mut Hy41E2eExecutor<'_, '_>, driver: &CudaDriver, ids: &[u32]) -> Result<(Pf, Vec<f32>, Vec<f32>)> {
    let s = &e.cache.pf_stats;
    let (h0, b0, c0, g0) = (s.hit_experts, s.bus_experts, s.cpu_experts, s.bus_bytes);
    let p0 = e.pf_phase_s;
    let lookup = e.engram_lookup_ms();
    let before = proc_counts();
    let t = Instant::now();
    let (logits, hidden) = e.forward_prefill_chunked(ids)?;
    let wall = t.elapsed().as_secs_f64();
    if let (Some(a), Some(z)) = (before, proc_counts()) {
        eprintln!("LONGCTX_IO end={} n={} wall_s={wall:.6} wait_ms={:.3} majflt={} syscr={} read_bytes={} direct={}",
            e.pos, ids.len(), e.engram_lookup_ms() - lookup, z[0]-a[0],
            (z[1]-a[1]).saturating_sub(2), z[2]-a[2], e.engram_direct_io());
    }
    let s = &e.cache.pf_stats;
    let pf = Pf {
        wall,
        phase: [0, 1, 2].map(|i| e.pf_phase_s[i] - p0[i]),
        hit: s.hit_experts - h0,
        bus: s.bus_experts - b0,
        bus_gib: (s.bus_bytes - g0) as f64 / 1073741824.0,
        cpu: s.cpu_experts - c0,
        free_mib: free_mib(driver)?,
    };
    Ok((pf, logits, hidden))
}

fn snap(e: &Hy41E2eExecutor<'_, '_>) -> Result<Snap> {
    let st = e.exec.stream();
    st.synchronize().map_err(err)?;
    let mut rings = Vec::new();
    for (i, c) in e.exec.cache.iter().enumerate() {
        if let Some(c) = c.as_ref().filter(|_| !e.exec.w.layers[i].is_dsa) {
            let mut v = vec![0u8; c.kv.len()];
            c.kv.copy_to_host(&mut v, st).map_err(err)?;
            rings.push((i, v));
        }
    }
    let mut dsel = vec![0u8; e.exec.dfly_sel.len()];
    e.exec.dfly_sel.copy_to_host(&mut dsel, st).map_err(err)?;
    st.synchronize().map_err(err)?;
    Ok(Snap { rings, dsel, span: e.exec.dfly_sel_span.get() })
}

fn rewind(e: &mut Hy41E2eExecutor<'_, '_>, pos: usize, s: &Snap) -> Result<()> {
    let st = e.exec.stream();
    st.synchronize().map_err(err)?;
    for (i, v) in &s.rings {
        let c = e.exec.cache[*i].as_ref().ok_or("롱컨텍스트 벤치: SWA 캐시 누락")?;
        c.kv.copy_from_host(v, st).map_err(err)?;
    }
    e.exec.dfly_sel.copy_from_host(&s.dsel, st).map_err(err)?;
    st.synchronize().map_err(err)?;
    e.exec.dfly_sel_span.set(s.span);
    for c in e.exec.cache.iter_mut().flatten() {
        c.end = pos;
    }
    e.pos = pos;
    e.token_history.truncate(pos);
    e.pending_verify_tokens.clear();
    Ok(())
}

/// `k=0` AR, `k>0` fix:k(DFly, floor 0)로 `n`토큰 이상 생성한다. KV 롤백은 호출자가 한다.
fn decode(
    e: &mut Hy41E2eExecutor<'_, '_>,
    tok: &ds_core::Tokenizer,
    k: usize,
    first: u32,
    hidden: &[f32],
    n: usize,
) -> Result<Dec> {
    let p0 = e.profile_snapshot();
    let c0 = e.cache_stats().prof();
    let mut out = vec![first];
    let (mut ms, mut rounds) = (0f64, 0usize);
    if k == 0 {
        let mut next = first;
        while out.len() <= n {
            let t = Instant::now();
            let l = e.forward_tokens(&[next])?;
            ms += t.elapsed().as_secs_f64() * 1e3;
            rounds += 1;
            next = argmax_row(&l, 0);
            out.push(next);
        }
    } else {
        let (mut anchor, mut th) = (first, hidden[hidden.len() - D..].to_vec());
        while out.len() <= n {
            let start = e.pos;
            let t = Instant::now();
            let dr = e.draft_dfly_dynamic(anchor, &th, k, 0.0)?;
            let mut v = Vec::with_capacity(dr.drafts.len() + 1);
            v.push(anchor);
            v.extend_from_slice(&dr.drafts);
            let (vl, vh) = e.forward_tokens_verify(&v)?;
            let mut acc = 0usize;
            while acc < dr.drafts.len() && argmax_row(&vl, acc) == dr.drafts[acc] {
                acc += 1;
            }
            let bonus = argmax_row(&vl, acc);
            e.commit_verify(start, 1 + acc)?;
            ms += t.elapsed().as_secs_f64() * 1e3;
            rounds += 1;
            out.extend_from_slice(&dr.drafts[..acc]);
            out.push(bonus);
            anchor = bonus;
            th = vh[acc * D..(acc + 1) * D].to_vec();
        }
    }
    let gen = out.len() - 1;
    let d = e.profile_snapshot().delta(&p0);
    let c1 = e.cache_stats().prof();
    let dc = |i: usize| c1[i] - c0[i];
    let g = gen.max(1) as f64;
    Ok(Dec {
        gen,
        rounds,
        ms_tok: ms / g,
        tps: g * 1e3 / ms.max(1e-9),
        hit: d.hit_rate(),
        miss_tok: dc(0) as f64 / g,
        prom: dc(1),
        pool_ms_tok: dc(3) as f64 / 1e6 / g,
        bus_tok: dc(14) as f64 / g,
        cpu_tok: dc(15) as f64 / g,
        text: tok.decode(&out, false).unwrap_or_default(),
    })
}

fn csv_text(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

/// [H4-S33] 롱컨텍스트 정식 벤치: 기본 마일스톤 8구간, `HY41_LONGCTX_FULL=1`이면 2K 64구간 전부.
#[test]
#[ignore = "실모델 Hy41·GPU0 단독 필요(롱컨텍스트 벤치)"]
fn hy41_longctx_bench() -> Result<()> {
    let root = std::env::var("HY41_MODEL_DIR")
        .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-3.05bpw".into());
    let dir = Path::new(&root);
    let num = |k: &str, d: usize| -> usize { std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d) };
    let (cap, step, segs) = (num("HY41_LONGCTX_CAP", 132096), num("HY41_LONGCTX_STEP", 2048), num("HY41_LONGCTX_N", 64));
    let (dec_n, fix_n, adv) = (num("HY41_LONGCTX_DEC", 16), num("HY41_LONGCTX_FIX_DEC", 24), num("HY41_LONGCTX_ADV_CHUNK", 8192));
    let full = std::env::var("HY41_LONGCTX_FULL").is_ok_and(|v| v.trim() == "1");
    let csv_path = std::env::var("HY41_LONGCTX_CSV").unwrap_or_else(|_| "hy41_longctx.csv".into());
    let tok = ds_core::Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| format!("토크나이저 로드 실패: {e}"))?;
    let corpus = std::env::var("HY41_LONGCTX_CORPUS").map_err(|_| "HY41_LONGCTX_CORPUS 미지정".to_string())?;
    let text = std::fs::read_to_string(&corpus).map_err(|e| format!("코퍼스 읽기 실패: {e}"))?;
    let ids = tok.encode(&text).map_err(|e| format!("encode 실패: {e}"))?;
    let need = step * segs;
    if ids.len() < need || need > cap {
        return Err(format!("코퍼스·cap 부족: 토큰 {} / cap {cap} < 필요 {need}", ids.len()));
    }
    {
        // 다양성 지표: 사용 구간 고유 토큰 수, 16-gram 재등장 비율(단순 반복이면 급증).
        let win = &ids[..need];
        let mut uniq = win.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        let mut seen = std::collections::HashSet::new();
        let dup = win.windows(16).filter(|g| !seen.insert(*g)).count();
        eprintln!(
            "LONGCTX_CORPUS path={corpus} tokens={} need={need} distinct_tok={} dup16_pct={:.3}",
            ids.len(),
            uniq.len(),
            dup as f64 * 100.0 / (need - 15) as f64
        );
    }
    let driver = CudaDriver::load().map_err(err)?;
    driver.init().map_err(err)?;
    let cu = driver.primary_ctx_retain(0).map_err(err)?;
    driver.ctx_set_current(cu).map_err(err)?;
    let t_all = Instant::now();
    let w = Hy41CoreWeights::load_core_only(dir, &driver, cu)?;
    // 프리필 스크래치(pf_reserve)는 생성 시점 청크로 예약되므로 생성 전에 설정한다.
    let reserve = if full { step } else { adv.max(step) };
    std::env::set_var("HY41_PREFILL_CHUNK", reserve.to_string());
    let budget = (HY41_DEFAULT_VRAM_BUDGET_GIB * 1073741824.0) as usize;
    let f0 = free_mib(&driver)?;
    let mut e = Hy41E2eExecutor::new(&driver, &w, dir, cap, budget, 2)?;
    let kv: usize = e.exec.cache.iter().flatten().map(|c| {
        c.kv.len()
            + c.kv_scales.as_ref().map_or(0, |b| b.len())
            + c.pools.as_ref().map_or(0, |p| p.value.len() + p.gate.len() + p.keys.len())
    }).sum();
    eprintln!(
        "LONGCTX_LOAD mode={} cap={cap} step={step} adv={adv} reserve_chunk={reserve} idx_multi={} kv={} free_before_mib={f0:.0} \
         free_after_mib={:.0} kv_cache_mib={:.1} slots={} resident={} budget_mib={:.0} load_s={:.1}",
        if full { "full" } else { "milestone" },
        u8::from(hy41_idx_multi()),
        e.kv_dtype_name(),
        free_mib(&driver)?,
        mib(kv),
        e.slot_capacity(),
        e.resident_experts(),
        mib(e.budget_bytes()),
        t_all.elapsed().as_secs_f64()
    );
    e.reset_session();
    let plan: Vec<usize> = (0..segs).filter(|&i| full || MILESTONES.contains(&((i + 1) * step))).collect();
    let mut csv = format!("{CSV_HEADER}\n");
    let mut done = 0usize;
    for &i in &plan {
        let (p0, p1) = (i * step, (i + 1) * step);
        let res = (|| -> Result<()> {
            if e.pos < p0 {
                std::env::set_var("HY41_PREFILL_CHUNK", adv.to_string());
                let a0 = e.pos;
                let (pf, _, _) = prefill(&mut e, &driver, &ids[a0..p0])?;
                eprintln!("LONGCTX_ADV {a0}..{p0} chunk={adv} wall_s={:.2}", pf.wall);
            }
            if e.pos != p0 {
                return Err(format!("pos 불일치 {} != {p0}", e.pos));
            }
            std::env::set_var("HY41_PREFILL_CHUNK", step.to_string());
            let (pf, logits, hidden) = prefill(&mut e, &driver, &ids[p0..p1])?;
            let first = argmax_row(&logits, 0);
            let s = snap(&e)?;
            let ar = decode(&mut e, &tok, 0, first, &hidden, dec_n)?;
            let free_dec = free_mib(&driver)?;
            rewind(&mut e, p1, &s)?;
            let fx = if FIX2_AT.contains(&p1) {
                let fx = decode(&mut e, &tok, 2, first, &hidden, fix_n)?;
                rewind(&mut e, p1, &s)?;
                Some(fx)
            } else {
                None
            };
            let [att, moe, comb] = pf.phase;
            let prefix = fx.as_ref().map_or(String::new(), |f| {
                let same = ar.text.chars().zip(f.text.chars()).take_while(|(a, b)| a == b).count();
                format!("{same}/{}", ar.text.chars().count().min(f.text.chars().count()))
            });
            eprintln!(
                "LONGCTX_SEG ctx={}K pf_s={:.2} pf_tps={:.1} attn={att:.3} moe={moe:.3} other={:.3} | AR {:.2} t/s ({:.2} ms/tok) \
                 hit={:.2}% pool={:.2}ms/tok | fix2 {} | free pf/dec {:.0}/{free_dec:.0} MiB",
                p1 / 1024,
                pf.wall,
                step as f64 / pf.wall,
                pf.wall - att - moe - comb,
                ar.tps,
                ar.ms_tok,
                ar.hit,
                ar.pool_ms_tok,
                fx.as_ref().map_or("-".into(), |f| format!("{:.2} t/s ({:.2} tok/rnd) prefix={prefix}", f.tps, f.gen as f64 / f.rounds as f64)),
                pf.free_mib
            );
            let fxs = fx.as_ref().map_or(",,,,,".to_string(), |f| {
                format!(
                    "{},{},{:.2},{:.2},{:.2},{:.2}",
                    f.gen,
                    f.rounds,
                    f.gen as f64 / f.rounds.max(1) as f64,
                    f.ms_tok,
                    f.tps,
                    f.hit
                )
            });
            csv += &format!(
                "{i},{p1},{},{:.3},{:.1},{att:.3},{moe:.3},{comb:.3},{:.3},{},{},{:.2},{},{:.0},{},{:.2},{:.2},{:.2},{:.2},{},{:.3},\
                 {:.2},{:.2},{free_dec:.0},{fxs},{prefix},{}\n",
                u8::from(hy41_idx_multi()),
                pf.wall,
                step as f64 / pf.wall,
                pf.wall - att - moe - comb,
                pf.hit,
                pf.bus,
                pf.bus_gib,
                pf.cpu,
                pf.free_mib,
                ar.gen,
                ar.ms_tok,
                ar.tps,
                ar.hit,
                ar.miss_tok,
                ar.prom,
                ar.pool_ms_tok,
                ar.bus_tok,
                ar.cpu_tok,
                csv_text(&ar.text)
            );
            std::fs::write(&csv_path, &csv).map_err(|e| format!("CSV 쓰기 실패 {csv_path}: {e}"))?;
            Ok(())
        })();
        if let Err(msg) = res {
            eprintln!("LONGCTX_ERROR ctx_target={p1} pos={} free_mib={:.0} err={msg:?}", e.pos, free_mib(&driver).unwrap_or(0.0));
            break;
        }
        done = p1;
    }
    drop(e);
    drop(w);
    driver.primary_ctx_release(0).map_err(err)?;
    eprintln!("LONGCTX_DONE max_ctx={done} csv={csv_path} total_s={:.1}", t_all.elapsed().as_secs_f64());
    assert_eq!(done, plan.last().map_or(0, |i| (i + 1) * step), "롱컨텍스트 벤치 중단");
    Ok(())
}
