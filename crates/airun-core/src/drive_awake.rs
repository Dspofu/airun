//! Keeps a drive from dozing off between the few reads of a generation.
//!
//! A decode step reads the rows of the n-gram table that are not in RAM: a
//! page here and there, ~0.3 ms each beside other work. A drive that was asked
//! for nothing in a while saves power, and the next read waits until it is
//! awake. With the link power management Linux distributions turn on
//! (`med_power_with_dipm`) that took 20 ms on a SATA SSD left alone for 0.3 s:
//! a whole step of Flash-Next, three times in every hundred steps. One page
//! read every [`EVERY`] while rows are wanted holds it awake.
//! AIRUN_NO_DRIVE_AWAKE=1: the drive sleeps as it likes.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Less than the drives' patience, which begins at about 0.1 s.
const EVERY: Duration = Duration::from_millis(50);

/// How long after a use the next one is still waited for: longer than a prompt
/// chunk takes deep in a long context.
const LINGER_MS: u64 = 3000;

const PAGE: usize = 4096;

/// What a read past the system's file cache needs.
#[repr(align(4096))]
struct Page([u8; PAGE]);

struct State {
    /// The last use, in milliseconds of [`clock_ms`]; 0: none yet.
    used: AtomicU64,
    parked: AtomicBool,
    quit: AtomicBool,
}

pub struct DriveAwake {
    state: Arc<State>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn clock_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// `path` for reads that go to the drive whatever the system has cached.
fn open_direct(path: &Path) -> Option<std::fs::File> {
    let mut how = std::fs::OpenOptions::new();
    how.read(true);
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        const O_DIRECT: i32 = if cfg!(target_arch = "x86_64") { 0o40000 } else { 0o200000 };
        how.custom_flags(O_DIRECT);
        return how.open(path).ok();
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        how.custom_flags(FILE_FLAG_NO_BUFFERING);
        return how.open(path).ok();
    }
    #[allow(unreachable_code)]
    None
}

impl State {
    fn wanted(&self) -> bool {
        let used = self.used.load(Ordering::SeqCst);
        used > 0 && clock_ms().saturating_sub(used) < LINGER_MS
    }
}

impl DriveAwake {
    /// For the drive that holds the file `path`. None where the system has no
    /// reads past its file cache.
    pub fn new(path: &Path) -> Option<Self> {
        if std::env::var("AIRUN_NO_DRIVE_AWAKE").is_ok_and(|v| v.trim() != "0") {
            return None;
        }
        let file = open_direct(path)?;
        let pages = file.metadata().ok()?.len() / PAGE as u64;
        let mut page = Box::new(Page([0; PAGE]));
        if pages == 0 || crate::expert_reader::read_exact_at(&file, &mut page.0, 0).is_err() {
            return None;
        }
        let state = Arc::new(State { used: AtomicU64::new(0), parked: AtomicBool::new(false), quit: AtomicBool::new(false) });
        let shared = Arc::clone(&state);
        let thread = std::thread::Builder::new().name("airun-awake".into()).spawn(move || {
            let mut at = 0;
            while !shared.quit.load(Ordering::SeqCst) {
                if !shared.wanted() {
                    // Either this sees a use that comes now, or the use sees it parked.
                    shared.parked.store(true, Ordering::SeqCst);
                    if !shared.wanted() && !shared.quit.load(Ordering::SeqCst) {
                        std::thread::park();
                    }
                    shared.parked.store(false, Ordering::SeqCst);
                    continue;
                }
                // Another page each time: the drive's own memory has the last ones.
                at = (at + 7919) % pages;
                if crate::expert_reader::read_exact_at(&file, &mut page.0, at * PAGE as u64).is_err() {
                    return;
                }
                std::thread::sleep(EVERY);
            }
        }).ok()?;
        Some(Self { state, thread: Some(thread) })
    }

    /// The drive is being read from, now and perhaps soon again.
    pub fn used(&self) {
        self.state.used.store(clock_ms(), Ordering::SeqCst);
        if self.state.parked.load(Ordering::SeqCst) {
            self.wake();
        }
    }

    fn wake(&self) {
        if let Some(t) = &self.thread {
            t.thread().unpark();
        }
    }
}

impl Drop for DriveAwake {
    fn drop(&mut self) {
        self.state.quit.store(true, Ordering::SeqCst);
        self.wake();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_only_while_it_is_wanted_and_ends_with_its_owner() {
        // Beside the test's binary: a directory for temporary files may be in
        // RAM, where such reads do not exist.
        let path = std::env::current_exe().unwrap();
        let Some(d) = DriveAwake::new(&path) else { return };
        let parked = |want: bool| {
            let t = std::time::Instant::now();
            while d.state.parked.load(Ordering::SeqCst) != want {
                assert!(t.elapsed() < Duration::from_secs(10), "parked should be {want}");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        parked(true);
        d.used();
        parked(false);
        assert!(d.state.wanted());
        // As if the last use were long past.
        d.state.used.store(0, Ordering::SeqCst);
        parked(true);
        d.used();
        parked(false);
    }
}
