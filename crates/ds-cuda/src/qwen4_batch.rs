//! Qwen4 동시성(C4) 배치 AR 실행기 — 활성 슬롯 B(1..=4)개의 다음 토큰을 **M=B 검증창 그래프 1회**로 계산한다.
//!
//! * 행 r = 슬롯 `slot[r]`의 위치 `pos[r]` 단일 토큰. Dense·MoE·HC·head는 기존 M행 커널을 그대로 쓴다(행 독립·가중치 1회 로드).
//! * 상태/KV 접근(GDN prep·rec, KV append+RoPE, QSA 키·점수·선택·GQA, PLE)만 행별 `(pos, slot)` 메타로 슬롯 파티션에 접근하는
//!   `*_batch_slot_*` 커널로 바꾼다(M=1 산술 복제 또는 기존 템플릿 본문 재사용 → 슬롯 단독 AR M=1과 같은 연산 순서).
//! * 그래프는 B별 정확 버킷(lazy 캡처, 패딩 0). 슬롯 식별은 디바이스 메타로만 하므로 슬롯 재배정에도 재캡처가 없다.
//! * 입력은 슬롯별 핀드 링(Basalt #4801 DecodeCopies)에 채워 행 위치로 H2D한다. 배치 중 DFlash2 탭은 기록하지 않는다.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::time::Instant;

use crate::driver::{CudaDriver, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, PinnedBuf, StreamCaptureMode};
use crate::qwen4_gpu_exec::{dev_alloc, Qwen4Exec, D, PIN_RING, PLE_DIM};
use crate::qwen4_slots::{batch_spec_rows, encode_batch_meta, BatchRow, BATCH_META_I32, QWEN4_MAX_SLOTS};
use crate::qwen4_verify::{SpecGrp, MM, OFF8_PLE};

const ROW_BYTES: usize = (D + PLE_DIM) * 4;
const META_BYTES: usize = BATCH_META_I32 * 4;
/// 배치 Spec 호스트 입력: `[emb MM×2048][ple MM×2048][그룹 메타 4×{pos, m, m, 0}]`.
const SPEC_META_OFF: usize = MM * (D + PLE_DIM) * 4;
const SPEC_META_BYTES: usize = QWEN4_MAX_SLOTS * 16;
const SPEC_IN_BYTES: usize = SPEC_META_OFF + SPEC_META_BYTES;

fn s(e: impl ToString) -> String {
    e.to_string()
}

/// 핀드 입력 링: 이전 비동기 H2D가 끝나기 전에는 같은 칸을 덮어쓰지 않는다(이벤트 보호).
pub(crate) struct PinRing<'d> {
    bufs: RefCell<Vec<PinnedBuf<'d>>>,
    ev: Vec<CudaEvent<'d>>,
    cur: Cell<usize>,
    used: Vec<Cell<bool>>,
}

impl<'d> PinRing<'d> {
    fn new(drv: &'d CudaDriver, n: usize, bytes: usize) -> Result<Self, String> {
        let mut bufs = Vec::with_capacity(n);
        let mut ev = Vec::with_capacity(n);
        for _ in 0..n {
            bufs.push(drv.mem_host_alloc(bytes).map_err(s)?);
            ev.push(drv.event_create(0).map_err(s)?);
        }
        Ok(Self { bufs: RefCell::new(bufs), ev, cur: Cell::new(0), used: (0..n).map(|_| Cell::new(false)).collect() })
    }

    /// 다음 칸을 잡는다(직전 사용분의 H2D 완료를 기다린다).
    fn acquire(&self) -> Result<usize, String> {
        let i = self.cur.get();
        self.cur.set((i + 1) % self.ev.len());
        if self.used[i].get() {
            self.ev[i].synchronize().map_err(s)?;
        }
        Ok(i)
    }

    fn record(&self, i: usize, st: &CudaStream<'_>) -> Result<(), String> {
        self.ev[i].record(st).map_err(s)?;
        self.used[i].set(true);
        Ok(())
    }
}

/// 배치 AR 상태(`n_slots > 1`일 때만 생성).
pub(crate) struct BatchState<'d> {
    /// B별 정확 버킷 그래프.
    graphs: RefCell<HashMap<usize, CudaGraphExec<'d>>>,
    /// 디바이스 배치 메타 `i32[16]`.
    pub(crate) bmeta: u64,
    /// 슬롯별 입력 링 `[emb 2048 f32][ple 2048 f32]`.
    rows: Vec<PinRing<'d>>,
    meta: PinRing<'d>,
    /// 배치 Spec 그래프: 키 `[K, slot_0, .., slot_{B-1}]`(그룹 슬롯 상태 주소·행 오프셋을 굽는다, 4슬롯 최대 11개).
    spec_graphs: RefCell<HashMap<Vec<usize>, CudaGraphExec<'d>>>,
    /// 배치 Spec 그룹 메타 `i32[4][4]`.
    smeta: u64,
    spec_in: PinRing<'d>,
}

impl<'d> BatchState<'d> {
    pub(crate) fn new(drv: &'d CudaDriver, keep: &mut Vec<DeviceBuf<'d>>, n_slots: usize) -> Result<Self, String> {
        let rows = (0..n_slots).map(|_| PinRing::new(drv, PIN_RING, ROW_BYTES)).collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            graphs: RefCell::new(HashMap::new()),
            bmeta: dev_alloc(drv, keep, META_BYTES)?,
            rows,
            meta: PinRing::new(drv, PIN_RING, META_BYTES)?,
            spec_graphs: RefCell::new(HashMap::new()),
            smeta: dev_alloc(drv, keep, SPEC_META_BYTES)?,
            spec_in: PinRing::new(drv, PIN_RING, SPEC_IN_BYTES)?,
        })
    }

    pub(crate) fn clear_graphs(&self) {
        self.graphs.borrow_mut().clear();
        self.spec_graphs.borrow_mut().clear();
    }
}

/// 배치 AR 한 행의 입력: 슬롯 `slot`의 시퀀스 `tokens`에서 위치 `pos`(< `tokens.len()`) 토큰을 처리한다.
#[derive(Clone, Copy, Debug)]
pub struct BatchInput<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub pos: usize,
}

impl<'d> Qwen4Exec<'d> {
    /// 디바이스 배치 메타 주소(배치 커널 인자).
    pub(crate) fn batch_meta_ptr(&self) -> Result<u64, String> {
        self.bst.as_ref().map(|b| b.bmeta).ok_or_else(|| "배치 AR은 DS_MAX_RUNNING > 1(슬롯 2개 이상)이 필요하다".into())
    }

    /// 배치 행 입력을 슬롯별 핀드 링에 채우고 검증창 입력 버퍼의 행 위치로 H2D, 메타 1회 H2D.
    fn upload_batch(&self, bs: &BatchState<'d>, rows: &[BatchInput<'_>], meta: &[i32; BATCH_META_I32]) -> Result<(), String> {
        let inbuf = self.v8.inbuf_ptr();
        for (r, row) in rows.iter().enumerate() {
            let ring = &bs.rows[row.slot];
            let i = ring.acquire()?;
            let t0 = Instant::now();
            {
                let mut bufs = ring.bufs.borrow_mut();
                self.fill_host_rows(row.tokens, row.pos, 1, &mut bufs[i].as_mut_slice()[..ROW_BYTES], D * 4)?;
            }
            self.host_prep_s.set(self.host_prep_s.get() + t0.elapsed().as_secs_f64());
            {
                let bufs = ring.bufs.borrow();
                let src = &bufs[i].as_slice()[..ROW_BYTES];
                self.drv.memcpy_h2d_async_at(inbuf + (r * D * 4) as u64, &src[..D * 4], &self.stream).map_err(s)?;
                self.drv
                    .memcpy_h2d_async_at(inbuf + OFF8_PLE + (r * PLE_DIM * 4) as u64, &src[D * 4..], &self.stream)
                    .map_err(s)?;
            }
            ring.record(i, &self.stream)?;
        }
        let i = bs.meta.acquire()?;
        {
            let mut bufs = bs.meta.bufs.borrow_mut();
            let dst = bufs[i].as_mut_slice();
            for (k, v) in meta.iter().enumerate() {
                dst[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        {
            let bufs = bs.meta.bufs.borrow();
            self.drv.memcpy_h2d_async_at(bs.bmeta, &bufs[i].as_slice()[..META_BYTES], &self.stream).map_err(s)?;
        }
        bs.meta.record(i, &self.stream)
    }

    /// 배치 AR 1스텝(비동기): 행마다 해당 슬롯의 KV·GDN S·링·PLE·QSA 키를 위치 `pos`까지 전진시키고 argmax를 계산한다.
    /// 결과는 [`Self::read_batch_tokens`]/[`Self::read_batch_logits`]로 행 순서대로 읽는다.
    /// 조건: `n_slots > 1`, QSA 활성(`slot_ctx > 2051`), 행 1..=4, 슬롯 중복 금지, `pos < slot_ctx`.
    /// 공유 스크래치(검증창 버퍼)를 쓰므로 단일 경로의 검증↔커밋 사이에 끼워 넣지 않는다(스케줄러 원자 단위).
    pub fn step_batch_ar(&self, rows: &[BatchInput<'_>]) -> Result<(), String> {
        let bs = self.bst.as_ref().ok_or("배치 AR은 DS_MAX_RUNNING > 1(슬롯 2개 이상)이 필요하다")?;
        if self.qsa.is_none() {
            return Err(format!("배치 AR은 QSA 활성(slot_ctx {} > 2051)이 필요하다", self.cfg.max_ctx));
        }
        for (r, row) in rows.iter().enumerate() {
            if row.pos >= row.tokens.len() {
                return Err(format!("행 {r}: 위치 {} ≥ 토큰 수 {}", row.pos, row.tokens.len()));
            }
        }
        let br: Vec<BatchRow> = rows.iter().map(|r| BatchRow { slot: r.slot, pos: r.pos }).collect();
        let meta = encode_batch_meta(&br, self.slots.n_slots, self.cfg.max_ctx)?;
        let b = rows.len();
        self.upload_batch(bs, rows, &meta)?;
        if !bs.graphs.borrow().contains_key(&b) {
            self.synchronize()?;
            self.stream.begin_capture(StreamCaptureMode::ThreadLocal).map_err(s)?;
            let taps = self.v8.swap_taps_flag(false);
            self.v8.batch_on.set(true);
            let r = self.enqueue_m(b, None);
            let g = self.stream.end_capture().map_err(s);
            self.v8.batch_on.set(false);
            self.v8.swap_taps_flag(taps);
            let g = g?;
            r?;
            let exec = g.instantiate(0).map_err(s)?;
            bs.graphs.borrow_mut().insert(b, exec);
        }
        let gr = bs.graphs.borrow();
        gr[&b].launch(&self.stream).map_err(s)
    }

    /// 직전 배치 AR의 행별 argmax 토큰(4·B B D2H, 동기).
    pub fn read_batch_tokens(&self, b: usize) -> Result<Vec<u32>, String> {
        self.read_verify_tokens(b)
    }

    /// 직전 배치 AR의 행별 로짓 `[b][VOCAB]`(KO-Gate 적용 후, 호스트 샘플링용).
    pub fn read_batch_logits(&self, b: usize) -> Result<Vec<f32>, String> {
        self.read_verify_logits(b)
    }

    /// 배치 Spec 1라운드 검증(비동기, C4-P26-2B): 그룹 b = 슬롯 `rows[b].slot`의 창 `tokens[pos..pos+k]`(루트 + 초안 k−1)을
    /// 검증창 행 `b·k..b·k+k`로 한 번에 처리한다. Dense·MoE·HC·head는 M=B·k행 커널(가중치 1회), 상태 접근은 슬롯 그룹별
    /// 단일 슬롯 검증 커널(GDN S 읽기 전용 + 캐시, KV·QSA·링·PLE 히스토리는 위치 인덱스 기록). DFlash2 탭은 M행 모두 기록한다.
    /// 결과는 [`Self::read_verify_tokens`]/[`Self::read_verify_logits`](M행), 커밋은 [`Self::commit_batch_spec`].
    pub fn step_batch_spec(&self, rows: &[BatchInput<'_>], k: usize) -> Result<(), String> {
        let bs = self.bst.as_ref().ok_or("배치 Spec은 DS_MAX_RUNNING > 1(슬롯 2개 이상)이 필요하다")?;
        if self.qsa.is_none() {
            return Err(format!("배치 Spec은 QSA 활성(slot_ctx {} > 2051)이 필요하다", self.cfg.max_ctx));
        }
        let br: Vec<BatchRow> = rows.iter().map(|r| BatchRow { slot: r.slot, pos: r.pos }).collect();
        let row0s = batch_spec_rows(&br, k, self.slots.n_slots, self.cfg.max_ctx)?;
        for (i, r) in rows.iter().enumerate() {
            if r.pos + k > r.tokens.len() {
                return Err(format!("행 {i}: 창 {}..{} > 토큰 수 {}", r.pos, r.pos + k, r.tokens.len()));
            }
        }
        let m = rows.len() * k;
        let i = bs.spec_in.acquire()?;
        let t0 = Instant::now();
        {
            let mut bufs = bs.spec_in.bufs.borrow_mut();
            let buf = bufs[i].as_mut_slice();
            for (r, &row0) in rows.iter().zip(&row0s) {
                // 슬라이스 시작 = 행 row0 임베딩, PLE 행 row0 = 전역 OFF8_PLE + row0·PLE_DIM·4.
                let ple_off = MM * D * 4 + row0 * PLE_DIM * 4 - row0 * D * 4;
                self.fill_host_rows(r.tokens, r.pos, k, &mut buf[row0 * D * 4..SPEC_IN_BYTES], ple_off)?;
            }
            for (g, r) in rows.iter().enumerate() {
                let o = SPEC_META_OFF + g * 16;
                for (j, v) in [r.pos as i32, k as i32, k as i32, 0].iter().enumerate() {
                    buf[o + 4 * j..o + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        self.host_prep_s.set(self.host_prep_s.get() + t0.elapsed().as_secs_f64());
        {
            let bufs = bs.spec_in.bufs.borrow();
            let src = bufs[i].as_slice();
            let inbuf = self.v8.inbuf_ptr();
            self.drv.memcpy_h2d_async_at(inbuf, &src[..m * D * 4], &self.stream).map_err(s)?;
            let po = MM * D * 4;
            self.drv
                .memcpy_h2d_async_at(inbuf + OFF8_PLE, &src[po..po + m * PLE_DIM * 4], &self.stream)
                .map_err(s)?;
            self.drv
                .memcpy_h2d_async_at(bs.smeta, &src[SPEC_META_OFF..SPEC_IN_BYTES], &self.stream)
                .map_err(s)?;
        }
        bs.spec_in.record(i, &self.stream)?;
        let key: Vec<usize> = std::iter::once(k).chain(rows.iter().map(|r| r.slot)).collect();
        if !bs.spec_graphs.borrow().contains_key(&key) {
            let mut groups = Vec::with_capacity(rows.len());
            for (g, (r, &row0)) in rows.iter().zip(&row0s).enumerate() {
                let sp = self.slot_base.at(&self.slots, r.slot)?;
                groups.push(SpecGrp { slot: r.slot, row0, m: k, meta: bs.smeta + (g * 16) as u64, sp });
            }
            self.synchronize()?;
            *self.v8.spec_groups.borrow_mut() = groups;
            let taps = self.v8.swap_taps_flag(true);
            let g = self.stream.begin_capture(StreamCaptureMode::ThreadLocal).map_err(s).and_then(|()| {
                let r = self.enqueue_m(m, None);
                let g = self.stream.end_capture().map_err(s);
                r.and(g)
            });
            self.v8.swap_taps_flag(taps);
            self.v8.spec_groups.borrow_mut().clear();
            let exec = g?.instantiate(0).map_err(s)?;
            bs.spec_graphs.borrow_mut().insert(key.clone(), exec);
        }
        let gr = bs.spec_graphs.borrow();
        gr[&key].launch(&self.stream).map_err(s)
    }

    /// 캡처된 배치 Spec 그래프 수(디버그/보고용).
    pub fn batch_spec_graph_count(&self) -> usize {
        self.bst.as_ref().map_or(0, |b| b.spec_graphs.borrow().len())
    }

    /// 캡처된 배치 그래프 버킷 수(디버그/보고용).
    pub fn batch_graph_count(&self) -> usize {
        self.bst.as_ref().map_or(0, |b| b.graphs.borrow().len())
    }
}
