//! 디코드 호스트 입력(임베딩·PLE 행) 병렬 조회 전용 **고정 스레드풀**(요청·라운드마다 스레드 생성 0).
//!
//! 콜드 PLE(38 GiB, mmap `MADV_RANDOM`)는 행마다 4 KiB 메이저 폴트를 내며, 단일 스레드 직렬이면
//! Spec 라운드당 ~85회 × ~100 µs = 8.2 ms가 GPU 유휴로 드러난다(M0 실측). 워커가 행을 나눠 읽으면
//! NVMe 큐 깊이가 참여 스레드 수만큼 올라가 폴트 지연이 겹친다. 워밍 뒤에는 행당 수백 ns라 오버헤드만 작게 남는다.
//!
//! [`HostPool::run`]은 `f(0..n)`을 워커와 호출 스레드가 나눠 실행하고 **전부 끝난 뒤에만** 반환한다
//! (스코프 스레드와 같은 수명 규약). 세대 번호로 이전 작업에 남은 워커가 다음 작업의 인덱스를 집지 않게 한다.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

type Task<'a> = dyn Fn(usize) + Sync + 'a;

#[derive(Clone, Copy)]
struct JobPtr(*const Task<'static>);
// SAFETY: `run`은 모든 호출이 끝날 때까지 반환하지 않으므로 포인터 대상은 사용 기간 내내 살아 있다.
unsafe impl Send for JobPtr {}

struct State {
    job: Option<JobPtr>,
    gen: u64,
    next: usize,
    total: usize,
    finished: usize,
    panicked: bool,
    quit: bool,
}

struct Shared {
    st: Mutex<State>,
    work: Condvar,
    done: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// 고정 워커 스레드풀.
pub(crate) struct HostPool {
    sh: Arc<Shared>,
    caller: Mutex<()>,
    workers: usize,
}

impl HostPool {
    /// 워커 `workers`개를 띄운다(호출 스레드는 `run` 안에서 함께 일하므로 큐 깊이 = workers + 1).
    pub(crate) fn new(workers: usize) -> Self {
        let sh = Arc::new(Shared {
            st: Mutex::new(State { job: None, gen: 0, next: 0, total: 0, finished: 0, panicked: false, quit: false }),
            work: Condvar::new(),
            done: Condvar::new(),
        });
        let mut spawned = 0usize;
        for i in 0..workers {
            let s = sh.clone();
            if std::thread::Builder::new().name(format!("q4-host-{i}")).spawn(move || worker(&s)).is_ok() {
                spawned += 1;
            }
        }
        Self { sh, caller: Mutex::new(()), workers: spawned }
    }

    /// 실제로 뜬 워커 수(호출 스레드 제외).
    pub(crate) fn workers(&self) -> usize {
        self.workers
    }

    /// `f(i)`를 `i = 0..n`에 대해 정확히 한 번씩 실행하고 전부 끝나면 반환한다.
    pub(crate) fn run(&self, n: usize, f: &Task<'_>) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let _one_caller = self.caller.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: 아래에서 finished == total(모든 f 호출 종료)을 확인한 뒤에만 반환하므로 'static 확장은 관찰되지 않는다.
        let job = JobPtr(unsafe {
            std::mem::transmute::<*const Task<'_>, *const Task<'static>>(f)
        });
        let gen = {
            let mut st = self.sh.lock();
            st.gen = st.gen.wrapping_add(1);
            st.job = Some(job);
            st.next = 0;
            st.total = n;
            st.finished = 0;
            st.panicked = false;
            st.gen
        };
        self.sh.work.notify_all();
        drain(&self.sh, job, gen);
        let mut st = self.sh.lock();
        while st.finished < st.total {
            st = self.sh.done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.job = None;
        if st.panicked {
            Err("호스트 행 조회 작업 패닉".into())
        } else {
            Ok(())
        }
    }
}

impl Drop for HostPool {
    fn drop(&mut self) {
        self.sh.lock().quit = true;
        self.sh.work.notify_all();
    }
}

/// 현재 세대(`gen`)의 남은 인덱스를 하나씩 집어 실행한다.
fn drain(sh: &Shared, job: JobPtr, gen: u64) {
    loop {
        let i = {
            let mut st = sh.lock();
            if st.gen != gen || st.next >= st.total {
                return;
            }
            st.next += 1;
            st.next - 1
        };
        // SAFETY: 같은 세대의 작업이 끝나기 전에는 `run`이 반환하지 않으므로 f는 유효하다.
        let ok = catch_unwind(AssertUnwindSafe(|| unsafe { (*job.0)(i) })).is_ok();
        let mut st = sh.lock();
        st.finished += 1;
        st.panicked |= !ok;
        if st.finished == st.total {
            sh.done.notify_all();
        }
    }
}

fn worker(sh: &Shared) {
    loop {
        let (job, gen) = {
            let mut st = sh.lock();
            loop {
                if st.quit {
                    return;
                }
                if let Some(j) = st.job {
                    if st.next < st.total {
                        break (j, st.gen);
                    }
                }
                st = sh.work.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        drain(sh, job, gen);
    }
}

/// affinity 안 물리 코어 수(조회 실패 시 논리 CPU / 2, 최소 1).
pub(crate) fn physical_cores() -> usize {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let n = crate::hy41_cpu_avx2::physical_core_count();
        if n > 0 {
            return n;
        }
    }
    std::thread::available_parallelism().map(|n| (n.get() / 2).max(1)).unwrap_or(1)
}

/// 디코드 행 조회 큐 깊이(호출 스레드 포함): 물리 코어 수를 8..=16으로 묶는다.
pub(crate) fn decode_queue_depth() -> usize {
    physical_cores().clamp(8, 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn run_executes_every_index_exactly_once_across_generations() {
        let pool = HostPool::new(3);
        for n in [0usize, 1, 2, 7, 17, 136, 500] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            })
            .unwrap();
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "n={n}");
        }
    }

    #[test]
    fn run_reports_panic_without_deadlock_and_pool_stays_usable() {
        let pool = HostPool::new(2);
        let r = pool.run(8, &|i| {
            if i == 5 {
                panic!("의도된 패닉");
            }
        });
        assert!(r.is_err());
        let sum = AtomicUsize::new(0);
        pool.run(10, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        })
        .unwrap();
        assert_eq!(sum.load(Ordering::Relaxed), 45);
    }

    #[test]
    fn decode_queue_depth_is_bounded() {
        let q = decode_queue_depth();
        assert!((8..=16).contains(&q));
        assert!(physical_cores() >= 1);
    }
}
