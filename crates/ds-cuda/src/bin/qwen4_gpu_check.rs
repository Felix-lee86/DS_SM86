//! Qwen4 Phase 1B-2a GPU 실기 검증 도구(적재 실측 · CPU 참조 1:1 대조 · M=1 GEMV 마이크로벤치).
//!
//! 사용: `CUDA_VISIBLE_DEVICES=0 qwen4_gpu_check MODEL_DIR [--load] [--check] [--bench]` (옵션 없으면 전부).
//! 서버 GPU0(RTX 3090) 전용이며 `flock /tmp/gpu3090.lock` 아래에서만 실행한다.

use std::time::Instant;

use ds_cuda::driver::{CudaDriver, CudaStream, DeviceBuf, StreamCaptureMode, CU_STREAM_NON_BLOCKING};
use ds_cuda::qwen4_fitq_gpu::Qwen4Kernels;
use ds_cuda::qwen4_fitq_ref::{fwht_block_in_place, FitqFileRef, FitqTier};
use ds_cuda::qwen4_forward_ref::KoGate;
use ds_cuda::qwen4_weights::{
    ExactDtype, GpuExact, GpuLinear, LinearKind, Qwen4Mixer, Qwen4Weights,
};

const COS_GATE: f64 = 0.99999;
const REL_GATE: f64 = 1e-4;

struct Metrics {
    cos: f64,
    rel: f64,
    max_abs: f64,
}

fn metrics(a: &[f32], b: &[f64]) -> Metrics {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb, mut err, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let x = x as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
        err += (x - y) * (x - y);
        mx = mx.max((x - y).abs());
    }
    Metrics {
        cos: dot / (na.sqrt() * nb.sqrt()).max(1e-300),
        rel: (err / nb.max(1e-300)).sqrt(),
        max_abs: mx,
    }
}

fn lcg_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f64 / (1u64 << 31) as f64) as f32
    };
    (0..n).map(|_| next() + next() + next() + next() - 2.0).collect()
}

fn up<'d>(drv: &'d CudaDriver, st: &CudaStream<'_>, data: &[u8]) -> Result<DeviceBuf<'d>, String> {
    let b = drv.mem_alloc(data.len().max(4)).map_err(|e| e.to_string())?;
    drv.memcpy_h2d_async_at(b.as_raw(), data, st).map_err(|e| e.to_string())?;
    st.synchronize().map_err(|e| e.to_string())?;
    Ok(b)
}

fn up_f32<'d>(drv: &'d CudaDriver, st: &CudaStream<'_>, v: &[f32]) -> Result<DeviceBuf<'d>, String> {
    up(drv, st, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn down_f32(drv: &CudaDriver, st: &CudaStream<'_>, b: &DeviceBuf<'_>, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    drv.memcpy_d2h_async_at(&mut raw, b.as_raw(), st).map_err(|e| e.to_string())?;
    st.synchronize().map_err(|e| e.to_string())?;
    Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn zeros<'d>(drv: &'d CudaDriver, n: usize) -> Result<DeviceBuf<'d>, String> {
    drv.mem_alloc(n * 4).map_err(|e| e.to_string())
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f64> {
    (0..rows)
        .map(|r| w[r * cols..(r + 1) * cols].iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum())
        .collect()
}

fn proc_status_kb(key: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    s.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse().ok()
}

struct Row {
    name: String,
    stage: &'static str,
    shape: String,
    m: usize,
    cos: f64,
    rel: f64,
    max_abs: f64,
}

impl Row {
    fn pass(&self) -> bool {
        self.cos >= COS_GATE && self.rel <= REL_GATE
    }
    fn print(&self) {
        println!(
            "{:<58} {:<6} {:<14} M={:<2} cos={:.9} rel_l2={:.3e} max_abs={:.3e} {}",
            self.name, self.stage, self.shape, self.m, self.cos, self.rel, self.max_abs,
            if self.pass() { "PASS" } else { "FAIL" }
        );
    }
}

fn short(name: &str) -> String {
    name.strip_prefix("model.language_model.").unwrap_or(name).to_string()
}

fn run_linear<'d>(
    drv: &'d CudaDriver,
    st: &CudaStream<'_>,
    k: &Qwen4Kernels<'_>,
    lin: &GpuLinear,
    m: usize,
    dx: u64,
    ws: &mut Vec<DeviceBuf<'d>>,
) -> Result<(u64, u64, u64), String> {
    let xr = if lin.rot_in > 1 {
        let b = zeros(drv, m * lin.k)?;
        k.rht_in(st, dx, lin.sign_in, b.as_raw(), m, lin.k, lin.rot_in)?;
        let p = b.as_raw();
        ws.push(b);
        p
    } else {
        dx
    };
    let yrb = zeros(drv, m * lin.n)?;
    let yr = yrb.as_raw();
    ws.push(yrb);
    match lin.kind {
        LinearKind::Packed(t) => k.gemv_packed(st, t, xr, lin.data, lin.s_row, yr, m, lin.n, lin.k, lin.unit)?,
        LinearKind::Plain8 => k.gemv_plain8(st, xr, lin.data, lin.s_row, yr, m, lin.n, lin.k)?,
    }
    let y = if lin.rot_out > 1 {
        let b = zeros(drv, m * lin.n)?;
        k.rht_out(st, yr, lin.out_signs, b.as_raw(), m, lin.n, lin.rot_out)?;
        let p = b.as_raw();
        ws.push(b);
        p
    } else {
        yr
    };
    Ok((xr, yr, y))
}

fn read_dev(drv: &CudaDriver, st: &CudaStream<'_>, ptr: u64, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    drv.memcpy_d2h_async_at(&mut raw, ptr, st).map_err(|e| e.to_string())?;
    st.synchronize().map_err(|e| e.to_string())?;
    Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// packed/plain8 텐서 1건: GPU 3단(입력 회전 · 회전 기저 GEMV · 전체 y) vs CPU 참조.
#[allow(clippy::too_many_arguments)]
fn check_linear<'d>(
    drv: &'d CudaDriver,
    st: &CudaStream<'_>,
    k: &Qwen4Kernels<'_>,
    fq: &FitqFileRef,
    name: &str,
    lin: &GpuLinear,
    ms: &[usize],
    rows: &mut Vec<Row>,
) -> Result<(), String> {
    let dec = fq.decode_tensor(name)?;
    let rotated = dec.rotated.as_ref().ok_or("rotated 없음")?;
    let sign_in = if lin.rot_in > 1 {
        let rec = fq.tensor(name)?;
        let sname = rec["sign_in"].as_str().ok_or("sign_in 이름 없음")?;
        Some(fq.decode_tensor(sname)?.weight)
    } else {
        None
    };
    let mmax = *ms.iter().max().unwrap();
    let x = lcg_vec(mmax * lin.k, 17 + lin.n as u64);
    let dx = up_f32(drv, st, &x)?;
    let shape = format!("[{},{}]", lin.n, lin.k);
    let tag = match lin.kind {
        LinearKind::Packed(t) => format!("{}:{}", t.code(), short(name)),
        LinearKind::Plain8 => format!("plain8:{}", short(name)),
    };
    for &m in ms {
        let mut ws = Vec::new();
        let (xr, yr, y) = run_linear(drv, st, k, lin, m, dx.as_raw(), &mut ws)?;
        st.synchronize().map_err(|e| e.to_string())?;
        let xr_g = read_dev(drv, st, xr, m * lin.k)?;
        let yr_g = read_dev(drv, st, yr, m * lin.n)?;
        let y_g = read_dev(drv, st, y, m * lin.n)?;
        // (a) 입력 회전: 부호 곱 → 블록 FWHT(CPU f32)
        let mut xr_c = vec![0f64; m * lin.k];
        for r in 0..m {
            let mut row: Vec<f32> = x[r * lin.k..(r + 1) * lin.k].to_vec();
            if let Some(sg) = &sign_in {
                for (v, s) in row.iter_mut().zip(sg) {
                    *v *= *s;
                }
                for blk in row.chunks_mut(lin.rot_in) {
                    fwht_block_in_place(blk)?;
                }
            }
            for (i, v) in row.iter().enumerate() {
                xr_c[r * lin.k + i] = *v as f64;
            }
        }
        let a = metrics(&xr_g, &xr_c);
        rows.push(Row { name: tag.clone(), stage: "x_rot", shape: shape.clone(), m, cos: a.cos, rel: a.rel, max_abs: a.max_abs });
        // (b) 회전 기저 GEMV: CPU W̃ · (GPU x_rot)
        let mut yr_c = Vec::new();
        for r in 0..m {
            yr_c.extend(matvec(rotated, lin.n, lin.k, &xr_g[r * lin.k..(r + 1) * lin.k]));
        }
        let b = metrics(&yr_g, &yr_c);
        rows.push(Row { name: tag.clone(), stage: "gemv", shape: shape.clone(), m, cos: b.cos, rel: b.rel, max_abs: b.max_abs });
        // (c) 전체 경로: CPU 원본 기저 W · x
        let mut y_c = Vec::new();
        for r in 0..m {
            y_c.extend(matvec(&dec.weight, lin.n, lin.k, &x[r * lin.k..(r + 1) * lin.k]));
        }
        let c = metrics(&y_g, &y_c);
        rows.push(Row { name: tag.clone(), stage: "y", shape: shape.clone(), m, cos: c.cos, rel: c.rel, max_abs: c.max_abs });
        for r in &rows[rows.len() - 3..] {
            r.print();
        }
    }
    Ok(())
}

fn check_exact<'d>(
    drv: &'d CudaDriver,
    st: &CudaStream<'_>,
    k: &Qwen4Kernels<'_>,
    fq: &FitqFileRef,
    name: &str,
    e: &GpuExact,
    ms: &[usize],
    rows: &mut Vec<Row>,
) -> Result<(), String> {
    if e.dtype != ExactDtype::Bf16 || e.shape.len() != 2 {
        return Err(format!("{name}: BF16 2차원이 아니다"));
    }
    let (n, kk) = (e.shape[0], e.shape[1]);
    let dec = fq.decode_tensor(name)?;
    let mmax = *ms.iter().max().unwrap();
    let x = lcg_vec(mmax * kk, 99 + n as u64);
    let dx = up_f32(drv, st, &x)?;
    for &m in ms {
        let yb = zeros(drv, m * n)?;
        k.gemv_bf16(st, dx.as_raw(), e.ptr, yb.as_raw(), m, n, kk)?;
        let y_g = down_f32(drv, st, &yb, m * n)?;
        let mut y_c = Vec::new();
        for r in 0..m {
            y_c.extend(matvec(&dec.weight, n, kk, &x[r * kk..(r + 1) * kk]));
        }
        let c = metrics(&y_g, &y_c);
        let row = Row { name: format!("bf16:{}", short(name)), stage: "y", shape: format!("[{n},{kk}]"), m, cos: c.cos, rel: c.rel, max_abs: c.max_abs };
        row.print();
        rows.push(row);
    }
    Ok(())
}

fn check_lm_head<'d>(
    drv: &'d CudaDriver,
    st: &CudaStream<'_>,
    k: &Qwen4Kernels<'_>,
    fq: &FitqFileRef,
    lin: &GpuLinear,
    rows: &mut Vec<Row>,
) -> Result<(), String> {
    let m = 3usize;
    let x = lcg_vec(m * lin.k, 4242);
    let dx = up_f32(drv, st, &x)?;
    let mut y_c = vec![0f64; m * lin.n];
    let t0 = Instant::now();
    const CH: usize = 2048;
    let mut lo = 0;
    while lo < lin.n {
        let hi = (lo + CH).min(lin.n);
        let w = fq.decode_plain8_rows("lm_head.weight", lo, hi)?;
        for r in 0..m {
            let part = matvec(&w, hi - lo, lin.k, &x[r * lin.k..(r + 1) * lin.k]);
            y_c[r * lin.n + lo..r * lin.n + hi].copy_from_slice(&part);
        }
        lo = hi;
    }
    println!("  (lm_head CPU 참조 {:.1}s)", t0.elapsed().as_secs_f64());
    for &mm in &[1usize, 3] {
        let mut ws = Vec::new();
        let (_xr, _yr, y) = run_linear(drv, st, k, lin, mm, dx.as_raw(), &mut ws)?;
        let y_g = read_dev(drv, st, y, mm * lin.n)?;
        let c = metrics(&y_g, &y_c[..mm * lin.n]);
        let row = Row { name: "plain8:lm_head.weight".into(), stage: "y", shape: format!("[{},{}]", lin.n, lin.k), m: mm, cos: c.cos, rel: c.rel, max_abs: c.max_abs };
        row.print();
        rows.push(row);
    }
    Ok(())
}

fn check_ko<'d>(
    drv: &'d CudaDriver,
    st: &CudaStream<'_>,
    k: &Qwen4Kernels<'_>,
    w: &Qwen4Weights<'d>,
    dir: &str,
    rows: &mut Vec<Row>,
) -> Result<(), String> {
    let kg = w.ko_gate.as_ref().ok_or("ko_gate 미적재")?;
    let cpu = KoGate::parse(&std::fs::read(format!("{dir}/ko_gate_rank1.bin")).map_err(|e| e.to_string())?)?;
    let m = 2usize;
    let h = lcg_vec(m * kg.hidden, 777);
    let dh = up_f32(drv, st, &h)?;
    let base = lcg_vec(m * kg.vocab, 31);
    for (label, with_base) in [("delta", false), ("full", true)] {
        let init: Vec<f32> = if with_base { base.clone() } else { vec![0.0; m * kg.vocab] };
        let dl = up_f32(drv, st, &init)?;
        k.apply_ko_gate(st, dh.as_raw(), kg.v.as_raw(), kg.u.as_raw(), dl.as_raw(), m, kg.hidden, kg.vocab, kg.rank, kg.alpha_default)?;
        let g = down_f32(drv, st, &dl, m * kg.vocab)?;
        let mut c = Vec::new();
        for r in 0..m {
            let mut l = init[r * kg.vocab..(r + 1) * kg.vocab].to_vec();
            cpu.apply(&mut l, &h[r * kg.hidden..(r + 1) * kg.hidden], kg.alpha_default);
            c.extend(l.iter().map(|&v| v as f64));
        }
        let mt = metrics(&g, &c);
        let row = Row { name: format!("ko_gate({label})"), stage: "logit", shape: format!("[{},{}]", m, kg.vocab), m, cos: mt.cos, rel: mt.rel, max_abs: mt.max_abs };
        row.print();
        rows.push(row);
    }
    Ok(())
}

fn do_check<'d>(drv: &'d CudaDriver, st: &CudaStream<'_>, k: &Qwen4Kernels<'_>, w: &Qwen4Weights<'d>, dir: &str) -> Result<bool, String> {
    let fq = FitqFileRef::open(format!("{dir}/model.fitq"))?;
    let mut rows: Vec<Row> = Vec::new();
    let lm = "model.language_model.layers.";
    let ms = [1usize, 6];
    // 전문가 7종 코덱 × {down, gate_up}: 각 코덱 첫 전문가
    let mut seen_down = [false; 7];
    let mut seen_gu = [false; 7];
    for ly in &w.layers {
        for e in 0..256 {
            let td = ly.mlp.down.tiers[e];
            let ti = FitqTier::ALL.iter().position(|&t| t == td).unwrap();
            if !seen_down[ti] {
                seen_down[ti] = true;
                let name = format!("{lm}{}.mlp.experts.{e}.down", ly.index);
                check_linear(drv, st, k, &fq, &name, &ly.mlp.down.linear(e), &ms, &mut rows)?;
            }
            let tg = ly.mlp.gate_up.tiers[e];
            let gi = FitqTier::ALL.iter().position(|&t| t == tg).unwrap();
            if !seen_gu[gi] {
                seen_gu[gi] = true;
                let name = format!("{lm}{}.mlp.experts.{e}.gate_up", ly.index);
                check_linear(drv, st, k, &fq, &name, &ly.mlp.gate_up.linear(e), &ms, &mut rows)?;
            }
        }
        if seen_down.iter().all(|&b| b) && seen_gu.iter().take(6).all(|&b| b) {
            break;
        }
    }
    println!("  전문가 gate_up 미발견 코덱: {:?}", FitqTier::ALL.iter().zip(seen_gu).filter(|(_, s)| !s).map(|(t, _)| t.code()).collect::<Vec<_>>());
    // 비전문가 t4/t5/t6 + plain8 + HC + PLE
    let mut extra: Vec<String> = Vec::new();
    extra.push(format!("{lm}0.linear_attn.in_proj_qkv.weight"));
    extra.push(format!("{lm}0.linear_attn.out_proj.weight"));
    let mut full_layer = None;
    for ly in &w.layers {
        if let Qwen4Mixer::Full(_) = ly.mixer {
            full_layer = Some(ly.index);
            break;
        }
    }
    let fl = full_layer.ok_or("Full-Attn 층 없음")?;
    extra.push(format!("{lm}{fl}.self_attn.q_proj.weight"));
    extra.push(format!("{lm}{fl}.self_attn.o_proj.weight"));
    extra.push(format!("{lm}0.attn_hyper_connection.input_mix_weight_down.weight"));
    extra.push(format!("{lm}0.attn_hyper_connection.input_mix_weight_up.weight"));
    extra.push(format!("{lm}7.mlp_hyper_connection.input_mix_weight_down.weight"));
    extra.push(format!("{lm}7.mlp_hyper_connection.input_mix_weight_up.weight"));
    extra.push(format!("{lm}1.ple.key_proj.weight"));
    extra.push(format!("{lm}1.ple.value_proj.weight"));
    // 비전문가 중 t4·t5 코덱 텐서 하나씩
    for want in [FitqTier::T4, FitqTier::T5] {
        let found = w.tensors.iter().filter_map(|(n, t)| match t {
            ds_cuda::qwen4_weights::Qwen4Tensor::Linear(l) if l.kind == LinearKind::Packed(want) && !n.contains(".experts.") => Some(n.clone()),
            _ => None,
        }).min();
        if let Some(n) = found {
            extra.push(n);
        }
    }
    for name in &extra {
        let lin = w.linear(name)?.clone();
        check_linear(drv, st, k, &fq, name, &lin, &ms, &mut rows)?;
    }
    // exact BF16
    for name in [
        format!("{lm}{fl}.self_attn.k_proj.weight"),
        format!("{lm}{fl}.self_attn.v_proj.weight"),
        format!("{lm}0.mlp.gate.weight"),
        format!("{lm}0.mlp.shared_expert.gate_proj.weight"),
        format!("{lm}0.mlp.shared_expert.down_proj.weight"),
        format!("{lm}0.mlp.shared_expert_gate.weight"),
        format!("{lm}0.linear_attn.in_proj_a.weight"),
        format!("{lm}{fl}.self_attn.indexer.index_qk_proj.weight"),
    ] {
        let e = w.exact(&name)?.clone();
        check_exact(drv, st, k, &fq, &name, &e, &ms, &mut rows)?;
    }
    check_lm_head(drv, st, k, &fq, w.output()?.1, &mut rows)?;
    check_ko(drv, st, k, w, dir, &mut rows)?;
    let bad: Vec<&Row> = rows.iter().filter(|r| !r.pass()).collect();
    println!("\n== 정확도 게이트(cos ≥ {COS_GATE}, rel_l2 ≤ {REL_GATE:e}): 행 {}개 중 FAIL {}개 ==", rows.len(), bad.len());
    for r in &bad {
        r.print();
    }
    Ok(bad.is_empty())
}

// ───────────────────────────── 벤치 ─────────────────────────────

struct Bench<'a, 'd> {
    drv: &'d CudaDriver,
    st: &'a CudaStream<'d>,
}

impl<'a, 'd> Bench<'a, 'd> {
    /// `reps`개 launch를 그래프로 캡처해 워밍업 후 평균 µs/launch를 잰다.
    fn time_graph<F: FnMut(usize) -> Result<(), String>>(&self, reps: usize, mut f: F) -> Result<f64, String> {
        self.st.begin_capture(StreamCaptureMode::Global).map_err(|e| e.to_string())?;
        for i in 0..reps {
            f(i)?;
        }
        let g = self.st.end_capture().map_err(|e| e.to_string())?;
        let exec = g.instantiate(0).map_err(|e| e.to_string())?;
        for _ in 0..3 {
            exec.launch(self.st).map_err(|e| e.to_string())?;
        }
        self.st.synchronize().map_err(|e| e.to_string())?;
        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            exec.launch(self.st).map_err(|e| e.to_string())?;
        }
        self.st.synchronize().map_err(|e| e.to_string())?;
        let _ = self.drv;
        Ok(t0.elapsed().as_secs_f64() * 1e6 / (iters * reps) as f64)
    }
}

fn packed_bytes(l: &GpuLinear) -> f64 {
    match l.kind {
        LinearKind::Packed(t) => ((l.n / 16) * (l.k / 16) * t.words() * 4 + l.n * 2) as f64,
        LinearKind::Plain8 => (l.n * l.k + l.n * 2) as f64,
    }
}

fn do_bench<'d>(drv: &'d CudaDriver, st: &CudaStream<'d>, k: &Qwen4Kernels<'_>, w: &Qwen4Weights<'d>) -> Result<(), String> {
    let b = Bench { drv, st };
    let kmax = 8192usize;
    let x = lcg_vec(kmax, 5);
    let dx = up_f32(drv, st, &x)?;
    let dy = zeros(drv, 248_320 * 2)?;
    // 노드 간 간격 하한: 1블록짜리 극소 커널(K=1, rot=1 복사) 반복
    let floor = b.time_graph(200, |_| k.rht_in(st, dx.as_raw(), 0, dy.as_raw(), 1, 1, 1))?;
    println!("그래프 노드 하한(극소 커널 1개당): {floor:.2} µs  — 아래 µs에는 이 간격이 포함됨\n");
    println!("{:<34} {:>7} {:>11} {:>9} {:>11} {:>11}", "대상(M=1)", "텐서수", "shape", "µs/launch", "MB/launch", "GB/s");
    let report = |label: &str, n: usize, shape: String, us: f64, bytes: f64| {
        println!("{:<34} {:>7} {:>11} {:>9.2} {:>11.3} {:>11.1}", label, n, shape, us, bytes / 1e6, bytes / (us * 1e-6) / 1e9);
    };
    let lm = &w.layers;
    // NW sweep: 대표 packed 형상별 블록당 워프 수 8/16/32 비교
    println!("-- packed 블록당 워프 수(NW) sweep, µs/launch --");
    let mut sweep: Vec<(String, FitqTier, Vec<GpuLinear>)> = Vec::new();
    for (which, t) in [("down", FitqTier::T2), ("down", FitqTier::T4), ("gate_up", FitqTier::T2), ("gate_up", FitqTier::T3p5), ("gate_up", FitqTier::T4)] {
        let mut lins: Vec<GpuLinear> = Vec::new();
        'o: for ly in lm {
            let set = if which == "down" { &ly.mlp.down } else { &ly.mlp.gate_up };
            for e in 0..256 {
                if set.tiers[e] == t {
                    lins.push(set.linear(e));
                    if lins.len() >= 128 { break 'o; }
                }
            }
        }
        sweep.push((format!("{which} {}", t.code()), t, lins));
    }
    let qkv: Vec<GpuLinear> = lm.iter().filter_map(|ly| match &ly.mixer { Qwen4Mixer::Gdn(g) => Some(g.in_proj_qkv.clone()), _ => None }).collect();
    sweep.push(("in_proj_qkv t6".to_string(), FitqTier::T6, qkv));
    for (label, t, lins) in &sweep {
        let mut line = format!("{:<22} [{},{}]", label, lins[0].n, lins[0].k);
        for nw in [8usize, 16, 32] {
            let us = b.time_graph(200, |i| { let l = &lins[i % lins.len()]; k.gemv_packed_nw(st, *t, dx.as_raw(), l.data, l.s_row, dy.as_raw(), 1, l.n, l.k, l.unit, nw) })?;
            line.push_str(&format!("  NW{nw}={us:.2}"));
        }
        println!("{line}");
    }
    println!();
    // 전문가 코덱별
    for which in ["down", "gate_up"] {
        for t in FitqTier::ALL {
            let mut lins: Vec<GpuLinear> = Vec::new();
            'outer: for ly in lm {
                let set = if which == "down" { &ly.mlp.down } else { &ly.mlp.gate_up };
                for e in 0..256 {
                    if set.tiers[e] == t {
                        lins.push(set.linear(e));
                        if lins.len() >= 128 {
                            break 'outer;
                        }
                    }
                }
            }
            if lins.is_empty() {
                continue;
            }
            let (n, kk) = (lins[0].n, lins[0].k);
            let us = b.time_graph(200, |i| {
                let l = &lins[i % lins.len()];
                k.gemv_packed(st, t, dx.as_raw(), l.data, l.s_row, dy.as_raw(), 1, l.n, l.k, l.unit)
            })?;
            let bytes = lins.iter().map(packed_bytes).sum::<f64>() / lins.len() as f64;
            report(&format!("{which} {}", t.code()), lins.len(), format!("[{n},{kk}]"), us, bytes);
        }
    }
    // t6 비전문가(in_proj_qkv, 30개 GDN 층)
    {
        let lins: Vec<GpuLinear> = lm.iter().filter_map(|ly| match &ly.mixer { Qwen4Mixer::Gdn(g) => Some(g.in_proj_qkv.clone()), _ => None }).collect();
        if let LinearKind::Packed(t) = lins[0].kind {
            let us = b.time_graph(200, |i| { let l = &lins[i % lins.len()]; k.gemv_packed(st, t, dx.as_raw(), l.data, l.s_row, dy.as_raw(), 1, l.n, l.k, l.unit) })?;
            report(&format!("in_proj_qkv {}", t.code()), lins.len(), format!("[{},{}]", lins[0].n, lins[0].k), us, lins.iter().map(packed_bytes).sum::<f64>() / lins.len() as f64);
        }
    }
    // plain8: HC down/up(80개), o_proj, lm_head
    let mut hc_down = Vec::new();
    let mut hc_up = Vec::new();
    for ly in lm {
        hc_down.push(ly.attn_hc.down.clone());
        hc_down.push(ly.mlp_hc.down.clone());
        hc_up.push(ly.attn_hc.up.clone());
        hc_up.push(ly.mlp_hc.up.clone());
    }
    for (label, v) in [("plain8 HC down", &hc_down), ("plain8 HC up", &hc_up)] {
        let us = b.time_graph(200, |i| { let l = &v[i % v.len()]; k.gemv_plain8(st, dx.as_raw(), l.data, l.s_row, dy.as_raw(), 1, l.n, l.k) })?;
        report(label, v.len(), format!("[{},{}]", v[0].n, v[0].k), us, v.iter().map(packed_bytes).sum::<f64>() / v.len() as f64);
    }
    {
        let l = w.output()?.1;
        let us = b.time_graph(20, |_| k.gemv_plain8(st, dx.as_raw(), l.data, l.s_row, dy.as_raw(), 1, l.n, l.k).map(|_| ()))?;
        // lm_head 출력 버퍼는 248320 float 필요
        report("plain8 lm_head", 1, format!("[{},{}]", l.n, l.k), us, packed_bytes(l));
    }
    // BF16
    let mut kproj = Vec::new();
    for ly in lm {
        if let Qwen4Mixer::Full(f) = &ly.mixer { kproj.push(f.k_proj.clone()); }
    }
    for (label, v) in [("bf16 k_proj", kproj), ("bf16 router gate", lm.iter().map(|l| l.mlp.gate.clone()).collect::<Vec<_>>()), ("bf16 shared down", lm.iter().map(|l| l.mlp.shared_down_proj.clone()).collect::<Vec<_>>()), ("bf16 shared gate_proj", lm.iter().map(|l| l.mlp.shared_gate_proj.clone()).collect::<Vec<_>>())] {
        let (n, kk) = (v[0].shape[0], v[0].shape[1]);
        let us = b.time_graph(200, |i| { let e = &v[i % v.len()]; k.gemv_bf16(st, dx.as_raw(), e.ptr, dy.as_raw(), 1, n, kk) })?;
        report(label, v.len(), format!("[{n},{kk}]"), us, (n * kk * 2) as f64);
    }
    // 회전/게이트
    println!();
    let sign = lm[0].attn_hc.down.sign_in; // [8192] 부호 비트(회전 대상 벡터 길이 K와 무관하게 읽기 가능)
    for (kk, rot) in [(512usize, 256usize), (2048, 2048), (4096, 2048), (8192, 8192)] {
        let us = b.time_graph(200, |_| k.rht_in(st, dx.as_raw(), sign, dy.as_raw(), 1, kk, rot))?;
        println!("{:<34} {:>9.2} µs/launch", format!("rht_in K={kk} rot={rot}"), us);
    }
    let sign_out = lm[0].attn_hc.up.out_signs; // [8192] 부호
    for n in [2048usize, 8192] {
        let us = b.time_graph(200, |_| k.rht_out(st, dx.as_raw(), sign_out, dy.as_raw(), 1, n, 128))?;
        println!("{:<34} {:>9.2} µs/launch", format!("rht_out N={n} rot=128"), us);
    }
    if let Some(kg) = &w.ko_gate {
        let logits = zeros(drv, kg.vocab)?;
        let us = b.time_graph(50, |_| k.apply_ko_gate(st, dx.as_raw(), kg.v.as_raw(), kg.u.as_raw(), logits.as_raw(), 1, kg.hidden, kg.vocab, kg.rank, kg.alpha_default))?;
        println!("{:<34} {:>9.2} µs/launch  ({:.1} GB/s)", "ko_gate [248320]", us, (kg.vocab * 8) as f64 / (us * 1e-6) / 1e9);
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        return Err("사용: qwen4_gpu_check MODEL_DIR [--load] [--check] [--bench]".into());
    }
    let dir = args[1].clone();
    let any = ["--load", "--check", "--bench"].iter().any(|f| args.iter().any(|a| a == f));
    let want = |f: &str| !any || args.iter().any(|a| a == f);

    let drv = CudaDriver::load().map_err(|e| e.to_string())?;
    drv.init().map_err(|e| e.to_string())?;
    let dev = drv.device(0).map_err(|e| e.to_string())?;
    println!("GPU: {} ({} MiB)", drv.device_name(dev).map_err(|e| e.to_string())?, drv.device_total_mem_mib(dev).map_err(|e| e.to_string())?);
    let ctx = drv.primary_ctx_retain(dev).map_err(|e| e.to_string())?;
    drv.ctx_set_current(ctx).map_err(|e| e.to_string())?;
    let (free0, total) = drv.mem_get_info().map_err(|e| e.to_string())?;
    println!("적재 전: VRAM 사용 {:.1} MiB, RSS {:?} kB", (total - free0) as f64 / 1048576.0, proc_status_kb("VmRSS:"));

    let w = Qwen4Weights::load(&drv, &dir)?;
    let (free1, _) = drv.mem_get_info().map_err(|e| e.to_string())?;
    let s = &w.stats;
    println!("== 적재 완료 ==");
    println!("  로딩 시간       : {:.2} s", s.seconds);
    println!("  슬랩            : {}개, 상주 가중치 {:.3} GiB + 부가(포인터 테이블·KO) {:.3} MiB", s.spans, s.resident_bytes as f64 / 1073741824.0, s.extra_bytes as f64 / 1048576.0);
    println!("  VRAM 사용(드라이버 측정, 컨텍스트 포함): {:.3} GiB (적재 전 대비 +{:.3} GiB)", (total - free1) as f64 / 1073741824.0, (free0 - free1) as f64 / 1073741824.0);
    println!("  호스트 RSS      : {:?} kB (HWM {:?} kB)", proc_status_kb("VmRSS:"), proc_status_kb("VmHWM:"));
    println!("  상주 텐서 {}개, 호스트 테이블 {}개({:.3} GiB, 파일 오프셋 인덱스만), 비전 제외 {}개", s.resident_tensors, s.host_tables, s.host_table_bytes as f64 / 1073741824.0, s.skipped_vision);
    println!("  귀속되지 않은 상주 텐서: {:?}", s.unclaimed);
    if want("--load") {
        let l0 = &w.layers[0];
        println!("  층 {}개, 전문가 sign_in 공유: gate_up={} down={}", w.layers.len(), l0.mlp.gate_up.sign_in_shared, l0.mlp.down.sign_in_shared);
        let all_gu = w.layers.iter().all(|l| l.mlp.gate_up.sign_in_shared);
        let any_down = w.layers.iter().any(|l| l.mlp.down.sign_in_shared);
        println!("  (40층 전수) gate_up 공유 전층={all_gu}, down 공유 존재={any_down}");
    }

    let st = drv.stream_create(CU_STREAM_NON_BLOCKING).map_err(|e| e.to_string())?;
    let k = Qwen4Kernels::load(&drv)?;
    let mut ok = true;
    if want("--check") {
        println!("\n== GPU vs CPU 참조 ==");
        ok &= do_check(&drv, &st, &k, &w, &dir)?;
    }
    if want("--bench") {
        println!("\n== M=1 GEMV 마이크로벤치 ==");
        do_bench(&drv, &st, &k, &w)?;
    }
    drop(k);
    drop(w);
    if !ok {
        return Err("정확도 게이트 실패".into());
    }
    Ok(())
}
