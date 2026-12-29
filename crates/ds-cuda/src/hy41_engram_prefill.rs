//! Linux x86-64 프리필 전용. 한 스레드가 슬롯 순서대로 해시·LRU·직접 I/O·정규화를 수행한다.
use super::*;
use std::sync::mpsc::{sync_channel, Receiver};

const PAGE: usize = 4096;
const QD: usize = 128; // 정렬 버퍼 512 KiB. CPU MoE와 별도의 읽기 스레드 풀 불필요.

#[repr(align(4096))]
#[derive(Clone)]
struct Page([u8; PAGE]);

// Linux x86-64 <linux/aio_abi.h>. IOCB_CMD_PREAD = 0. data는 완료 순서와 무관한 버퍼 번호.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Iocb {
    data: u64,
    key_flags: u64,
    op_prio: u32,
    fd: i32,
    buf: u64,
    bytes: u64,
    offset: i64,
    reserved: [u64; 2],
}

extern "C" {
    fn syscall(number: i64, ...) -> i64;
}
const IO_SETUP: i64 = 206;
const IO_DESTROY: i64 = 207;
const IO_GETEVENTS: i64 = 208;
const IO_SUBMIT: i64 = 209;

struct DirectQueue {
    ctx: u64,
    pages: Vec<Page>,
}

impl Drop for DirectQueue {
    fn drop(&mut self) {
        // 오류·패닉으로 중간에 나가도 커널이 남은 I/O를 모두 회수한 뒤에만 버퍼를 해제한다.
        unsafe {
            syscall(IO_DESTROY, self.ctx);
        }
    }
}

impl DirectQueue {
    fn new() -> Option<Self> {
        let pages = vec![Page([0; PAGE]); QD];
        let mut ctx = 0u64;
        // SAFETY: ctx는 커널이 쓸 수 있는 0 초기화된 aio_context_t다.
        let rc = unsafe { syscall(IO_SETUP, QD, &mut ctx) };
        (rc == 0).then(|| Self { ctx, pages })
    }

    fn read(&mut self, batch: &[&[Part]], rows: &mut [[u8; ROW_BYTES]]) -> Result<()> {
        let mut jobs = [Iocb::default(); QD];
        let mut ptrs = [std::ptr::null_mut::<Iocb>(); QD];
        for (i, parts) in batch.iter().enumerate() {
            jobs[i] = Iocb {
                data: i as u64,
                fd: parts[0].fd,
                offset: parts[0].page() as i64,
                buf: self.pages[i].0.as_mut_ptr() as u64,
                bytes: PAGE as u64,
                ..Iocb::default()
            };
            ptrs[i] = &mut jobs[i];
        }
        let mut submitted = 0;
        while submitted < batch.len() {
            // SAFETY: 제출 중 jobs와 포인터 배열은 고정, 페이지는 완료 수거 또는 io_destroy까지 유효.
            let n = unsafe {
                syscall(
                    IO_SUBMIT,
                    self.ctx,
                    batch.len() - submitted,
                    ptrs[submitted..].as_ptr(),
                )
            };
            if n <= 0 {
                let e = std::io::Error::last_os_error();
                if n < 0 && e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("Engram io_submit: {e}"));
            }
            let mut left = n as usize;
            submitted += left;
            while left > 0 {
                // io_event = data, obj, res, res2. 부분 제출·EINTR 뒤에도 중복 제출하지 않는다.
                let mut events = [[0i64; 4]; QD];
                let count = unsafe {
                    syscall(
                        IO_GETEVENTS,
                        self.ctx,
                        left,
                        left,
                        events.as_mut_ptr(),
                        0usize,
                    )
                };
                if count <= 0 {
                    let e = std::io::Error::last_os_error();
                    if count < 0 && e.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(format!("Engram io_getevents: {e}"));
                }
                left -= count as usize;
                for &[id, _, bytes, _] in &events[..count as usize] {
                    let i = id as usize;
                    for part in batch[i] {
                        let start = part.offset as usize % PAGE;
                        let end = start + part.len as usize;
                        // 샤드의 마지막 페이지는 실제 필요한 바이트까지만 읽혀도 정상이다.
                        if bytes < end as i64 {
                            return Err(format!(
                                "Engram 페이지 읽기 부족: offset={} n={bytes} need={end}",
                                part.page()
                            ));
                        }
                        let dst = part.dst as usize;
                        rows[part.row as usize][dst..dst + end - start]
                            .copy_from_slice(&self.pages[i].0[start..end]);
                    }
                }
            }
        }
        Ok(())
    }
}

struct Part {
    offset: u64,
    fd: i32,
    row: u32,
    dst: u8,
    len: u8,
}

impl Part {
    fn page(&self) -> u64 {
        self.offset & !(PAGE as u64 - 1)
    }
}

fn read_misses(
    queue: &mut DirectQueue,
    table: &EngramTable,
    tags: &[(u64, usize)],
    misses: &[usize],
    rows: &mut [[u8; ROW_BYTES]],
) -> Result<usize> {
    let count = misses.len()
        * if matches!(table, EngramTable::Int4(..)) {
            2
        } else {
            1
        };
    let mut parts = Vec::with_capacity(count + count.div_ceil(PAGE / ROW_BYTES));
    let mut add = |file: &DirectTableFile, fd: i32, base: usize, width: usize| -> Result<()> {
        for &i in misses {
            let row = tags[i].1;
            if row >= file.num_rows {
                return Err(format!("Engram 행 범위 초과: {row} >= {}", file.num_rows));
            }
            let mut offset = file.data_offset + (row * width) as u64;
            let mut dst = base;
            while dst < base + width {
                let len = (base + width - dst).min(PAGE - offset as usize % PAGE);
                parts.push(Part {
                    offset,
                    fd,
                    row: i as u32,
                    dst: dst as u8,
                    len: len as u8,
                });
                offset += len as u64;
                dst += len;
            }
        }
        Ok(())
    };
    match table {
        EngramTable::Bf16(f) => add(f, f.fd, 0, ROW_BYTES)?,
        EngramTable::Int4(q, sc) => {
            add(q, q.fd, 0, Q_BYTES)?;
            // 같은 샤드의 두 텐서가 한 페이지를 공유할 수 있다.
            let fd = if q.file_id == sc.file_id { q.fd } else { sc.fd };
            add(sc, fd, Q_BYTES, 2)?;
        }
        EngramTable::Mapped { .. } => return Err("Engram 직접 읽기에 mmap 테이블 전달".into()),
    }
    parts.sort_unstable_by_key(|p| (p.fd, p.offset));
    let mut batch = Vec::with_capacity(QD);
    let mut pages = 0;
    for group in parts.chunk_by(|a, b| a.fd == b.fd && a.page() == b.page()) {
        batch.push(group);
        pages += 1;
        if batch.len() == QD {
            queue.read(&batch, rows)?;
            batch.clear();
        }
    }
    if !batch.is_empty() {
        queue.read(&batch, rows)?;
    }
    Ok(pages)
}

fn lookup_slot(
    queue: &mut DirectQueue,
    shared: &PrefetchShared,
    slot: usize,
    prev: [Option<u32>; 2],
    tokens: &[u32],
) -> Result<(Vec<PrefetchItem>, usize)> {
    let layer = &shared.host_layers[slot];
    let lru = &shared.lru;
    let (mut ids, keep) = hash_rows(layer, shared.pad_id, shared.image_token_id, prev, tokens);
    // 각 헤드의 행 번호 구간은 offsets 누적합으로 분리된다. 같은 행은 항상 같은 헤드다.
    let mut order: Vec<_> = ids.iter().copied().zip(0..ids.len()).collect();
    order.sort_unstable();
    let mut tags = Vec::with_capacity(order.len());
    let mut counts = vec![0u64; tokens.len().div_ceil(MAX_M)];
    for group in order.chunk_by(|a, b| a.0 == b.0) {
        let (row, index) = group[0];
        let ui = tags.len();
        tags.push((lru_pack_tag(slot, index % N_COLS, row), row));
        let mut last = usize::MAX;
        for &(_, i) in group {
            ids[i] = ui;
            let g = i / (MAX_M * N_COLS);
            if g != last {
                counts[g] += 1;
                last = g;
            }
        }
    }
    drop(order);
    let mut rows = vec![[0; ROW_BYTES]; tags.len()];
    let mut misses = Vec::with_capacity(tags.len());
    {
        let mut guard = lru.inner.as_ref().map(|m| m.lock().unwrap());
        for (i, &(tag, _)) in tags.iter().enumerate() {
            if !guard
                .as_deref_mut()
                .is_some_and(|inner| lru.lookup_locked(inner, tag, &mut rows[i]))
            {
                misses.push(i);
            }
        }
    }
    lru.hits
        .fetch_add((tags.len() - misses.len()) as u64, Ordering::Relaxed);
    lru.misses.fetch_add(misses.len() as u64, Ordering::Relaxed);
    let mut pages = 0;
    if !misses.is_empty() {
        pages = read_misses(queue, &layer.table, &tags, &misses, &mut rows)?;
        if let Some(m) = &lru.inner {
            let mut inner = m.lock().unwrap();
            for i in misses {
                lru.insert_locked(&mut inner, tags[i].0, &rows[i]);
            }
        }
    }
    drop(tags);
    let mut out = Vec::with_capacity(counts.len());
    for ((group, k), count) in ids
        .chunks(MAX_M * N_COLS)
        .zip(keep.chunks(MAX_M))
        .zip(counts)
    {
        let mut emb = vec![0f32; group.len() * HEAD_DIM];
        for (i, (&ui, dst)) in group.iter().zip(emb.chunks_exact_mut(HEAD_DIM)).enumerate() {
            normalize_head(layer, i % N_COLS, &rows[ui], dst);
        }
        out.push(Ok((emb, k.to_vec(), count)));
    }
    Ok((out, pages))
}

type SlotResult = Result<(Vec<PrefetchItem>, usize)>;
pub(crate) struct Pipe(Receiver<(usize, SlotResult)>);

impl Pipe {
    pub(crate) fn start<'scope, 'env: 'scope>(
        scope: &'scope thread::Scope<'scope, 'env>,
        eng: &Hy41EngramRuntime<'_>,
        history: &[u32],
        pos: usize,
        tokens: &'scope [u32],
        big: usize,
    ) -> Result<Option<Self>> {
        if !eng.is_direct_io() || std::env::var("HY41_ENGRAM_ASYNC").as_deref() == Ok("0") {
            return Ok(None);
        }
        let Some(queue) = DirectQueue::new() else {
            eprintln!(
                "[hy41-engram] Linux AIO 초기화 실패, 동기 조회 사용: {}",
                std::io::Error::last_os_error()
            );
            return Ok(None);
        };
        let prev = |d| pos.checked_sub(d).and_then(|i| history.get(i).copied());
        Self::spawn(
            scope,
            queue,
            Arc::clone(&eng.shared),
            [prev(2), prev(1)],
            tokens,
            big,
        )
        .map(Some)
    }

    fn spawn<'scope, 'env: 'scope>(
        scope: &'scope thread::Scope<'scope, 'env>,
        mut queue: DirectQueue,
        shared: Arc<PrefetchShared>,
        mut prev: [Option<u32>; 2],
        tokens: &'scope [u32],
        big: usize,
    ) -> Result<Self> {
        // 소비 중 1층 + 대기 1층 + 생성 중 1층. L31 전송 직후 다음 청크 L1을 시작한다.
        // 소비자가 오류로 나가면 rx가 먼저 해제되어 send가 깨어나고 scope가 스레드를 회수한다.
        let (tx, rx) = sync_channel(1);
        thread::Builder::new()
            .name("hy41-engram-pf".into())
            .spawn_scoped(scope, move || {
                for chunk in tokens.chunks(big) {
                    for slot in 0..shared.host_layers.len() {
                        let item = lookup_slot(&mut queue, &shared, slot, prev, chunk);
                        let failed = item.is_err();
                        if tx.send((slot, item)).is_err() || failed {
                            return;
                        }
                    }
                    if chunk.len() >= 2 {
                        prev = [Some(chunk[chunk.len() - 2]), chunk.last().copied()];
                    }
                }
            })
            .map_err(err)?;
        Ok(Self(rx))
    }

    pub(crate) fn take_slot(&self, slot: usize) -> Result<(Vec<PrefetchItem>, usize)> {
        let (got, item) = self.0.recv().map_err(|_| "Engram 프리필 스레드 종료")?;
        if got != slot {
            return Err(format!("Engram 프리필 순서 오류: {got} != {slot}"));
        }
        item
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::io::Write;

    #[test]
    fn async_pages_and_chunk_history_bit_exact() -> Result<()> {
        // 비정렬 헤더, 한 샤드의 q·scale 경계 공유, 짧은 마지막 페이지, 두 청크와 꼬리 그룹.
        const N: usize = 17 * N_COLS;
        let path = std::env::temp_dir().join(format!("hy41-engram-{}-s34.bin", std::process::id()));
        let bytes = N * ROW_BYTES;
        let end = bytes + N * Q_BYTES;
        let hdr = serde_json::json!({
            "bf":{"data_offsets":[0,bytes]}, "q":{"data_offsets":[bytes,end]},
            "sc":{"data_offsets":[end,end+N*2]}
        })
        .to_string();
        let mut f = std::io::BufWriter::new(File::create_new(&path).map_err(err)?);
        f.write_all(&(hdr.len() as u64).to_le_bytes())
            .map_err(err)?;
        f.write_all(hdr.as_bytes()).map_err(err)?;
        for i in 0..(end / 2 + N) {
            f.write_all(&(0x3c00u16 + (i % 768) as u16).to_le_bytes())
                .map_err(err)?;
        }
        f.flush().map_err(err)?;
        f.get_ref().sync_all().map_err(err)?;
        drop(f);
        let mut host_layers = Vec::new();
        for (slot, &layer_id) in ENGRAM_LAYERS.iter().enumerate() {
            let open = |name, width| DirectTableFile::open(&path, name, N, width);
            let table = if slot % 2 == 0 {
                EngramTable::Bf16(open("bf", ROW_BYTES)?)
            } else {
                EngramTable::Int4(open("q", Q_BYTES)?, open("sc", 2)?)
            };
            host_layers.push(EngramHostLayer {
                layer_id,
                token_map: (0..32).collect(),
                pad_mapped: 0,
                primes: [[17; 8]; 2],
                offsets: std::array::from_fn(|i| (17 * i) as i64),
                multipliers: [3, 7, 11],
                head_norms: [[0.75; HEAD_DIM]; N_COLS],
                table,
            });
        }
        std::fs::remove_file(path).map_err(err)?;
        let shared = Arc::new(PrefetchShared {
            pad_id: 0,
            image_token_id: Some(7),
            host_layers,
            lru: RowLruCache::with_sets(1024, 1),
            state: Mutex::new(PrefetchState {
                gen: 0,
                shutdown: false,
                prev_tokens: [None; 2],
                cur_tokens: Vec::new(),
                ready: [None, None, None, None],
            }),
            req_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let tokens: Vec<u32> = (0..37).map(|i| (i * 7) % 16).collect();
        let prev = [Some(18), Some(28)];
        let history: Vec<_> = [18, 28].into_iter().chain(tokens.iter().copied()).collect();
        if std::env::var_os("HY41_REQUIRE_AIO").is_some() {
            assert!(shared.host_layers.iter().all(|ls| ls.table.is_direct()));
        }
        let mut checked = 0;
        let Some(queue) = DirectQueue::new() else {
            if std::env::var_os("HY41_REQUIRE_AIO").is_some() {
                return Err("Linux AIO 필요".into());
            }
            eprintln!("건너뜀: Linux AIO 사용 불가");
            return Ok(());
        };
        thread::scope(|scope| -> Result<()> {
            let pipe = Pipe::spawn(scope, queue, shared.clone(), prev, &tokens, 32)?;
            for (ci, chunk) in tokens.chunks(32).enumerate() {
                for (slot, ls) in shared.host_layers.iter().enumerate() {
                    let (items, pages) = pipe.take_slot(slot)?;
                    assert_eq!(items.len(), chunk.len().div_ceil(MAX_M));
                    let mut expected = BTreeSet::new();
                    for (g, (item, group)) in items.into_iter().zip(chunk.chunks(MAX_M)).enumerate()
                    {
                        let i = ci * 32 + g * MAX_M;
                        let prior = [Some(history[i]), Some(history[i + 1])];
                        let (a, ka, na) = compute_layer_lookup(
                            ls,
                            slot,
                            &RowLruCache::disabled(),
                            0,
                            Some(7),
                            prior,
                            group,
                        )?;
                        let (b, kb, nb) = item?;
                        assert_eq!((ka, na), (kb, nb));
                        assert_eq!(a.len(), b.len());
                        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
                        checked += a.len();
                        if ci == 0 {
                            for row in hash_rows(ls, 0, Some(7), prior, group).0 {
                                let mut mark = |f: &DirectTableFile, w: usize| {
                                    let start = f.data_offset as usize + row * w;
                                    expected.extend(start / PAGE..=(start + w - 1) / PAGE);
                                };
                                match &ls.table {
                                    EngramTable::Bf16(f) => mark(f, ROW_BYTES),
                                    EngramTable::Int4(q, s) => {
                                        mark(q, Q_BYTES);
                                        mark(s, 2);
                                    }
                                    _ => unreachable!(),
                                }
                            }
                        }
                    }
                    // 둘째 청크는 첫 청크에서 본 n-gram만 포함한다.
                    assert_eq!(pages, expected.len());
                }
            }
            Ok(())
        })?;
        assert_eq!(checked, tokens.len() * PLE_DIM * ENGRAM_LAYERS.len());
        assert!(shared.lru.stats().0 > 0);
        // 소비자가 첫 슬롯에서 중단해도 막힌 전송을 풀고 남은 생산자를 회수한다.
        thread::scope(|scope| -> Result<()> {
            let queue = DirectQueue::new().ok_or("AIO 초기화 실패")?;
            let pipe = Pipe::spawn(scope, queue, shared.clone(), prev, &tokens, 32)?;
            pipe.take_slot(0)?;
            drop(pipe);
            Ok(())
        })?;
        assert_eq!(Arc::strong_count(&shared), 1);
        Ok(())
    }
}
