//! Local patch (burn-test): byte-range dependency tracking for the Vulkan compiler path.
//!
//! On that path kernels reach their buffers through device addresses, so wgpu cannot see what a dispatch uses and
//! the stream declares it with `transition_resources`. wgpu emits a pipeline barrier for every transition of a
//! buffer it already saw in the command buffer to `STORAGE_READ_WRITE`, so declaring each binding on each dispatch
//! (upstream) serialised every dispatch with the one before it, including dispatches that use unrelated tensors
//! of the same pooled buffer.
//!
//! [`RangeTracker`] records, per buffer, the byte ranges read and written in the command buffer being recorded
//! since that buffer's last barrier, and transitions a buffer again only when a dispatch reads a range written
//! since, or writes a range read or written since. Such a transition puts a barrier between the two dispatches;
//! a barrier covers every earlier command for that buffer, so its record starts empty again.
//!
//! The first use of a buffer in a command buffer is always transitioned too. wgpu records no barrier inside the
//! command buffer for it (it has no earlier state there); it registers the buffer, and at submission puts a
//! barrier against everything before (earlier submissions, copies, host writes, other streams) ahead of the whole
//! command buffer, exactly as upstream. So the records only ever cover one command buffer and are dropped at each
//! submission.

use std::collections::HashMap;

/// Sorted, disjoint, non-adjacent half-open byte ranges.
#[derive(Default, Debug)]
pub(crate) struct Ranges(Vec<(u64, u64)>);

impl Ranges {
    pub(crate) fn overlaps(&self, start: u64, end: u64) -> bool {
        let i = self.0.partition_point(|&(_, e)| e <= start);
        i < self.0.len() && self.0[i].0 < end
    }

    pub(crate) fn insert(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        // first range that ends at or after `start` (touching ranges are merged too)
        let i = self.0.partition_point(|&(_, e)| e < start);
        let mut j = i;
        let (mut s, mut e) = (start, end);
        while j < self.0.len() && self.0[j].0 <= end {
            s = s.min(self.0[j].0);
            e = e.max(self.0[j].1);
            j += 1;
        }
        self.0.splice(i..j, [(s, e)]);
    }
}

#[derive(Default, Debug)]
struct Record {
    read: Ranges,
    written: Ranges,
}

/// Which barrier policy the stream uses (`CUBECL_WGPU_BARRIERS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BarrierMode {
    /// Upstream: every binding of every dispatch transitioned read-write.
    Upstream,
    /// Every buffer transitioned, read-only unless the kernel writes it.
    ReadOnly,
    /// Barriers only on overlapping byte ranges (default).
    Ranges,
}

pub(crate) fn barrier_mode() -> BarrierMode {
    static MODE: std::sync::OnceLock<BarrierMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("CUBECL_WGPU_BARRIERS").as_deref() {
        Ok("upstream") => BarrierMode::Upstream,
        Ok("readonly") => BarrierMode::ReadOnly,
        Ok("ranges") | Err(_) => BarrierMode::Ranges,
        Ok(other) => panic!("CUBECL_WGPU_BARRIERS={other}: expected upstream, readonly or ranges"),
    })
}

/// One access of a dispatch: buffer, byte range, whether it writes.
pub(crate) struct Access<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub start: u64,
    pub end: u64,
    pub write: bool,
}

#[derive(Default, Debug)]
pub(crate) struct RangeTracker {
    /// The buffers used in the command buffer being recorded (all of them transitioned once).
    buffers: HashMap<wgpu::Buffer, Record>,
    stats: Stats,
    /// dispatch log only: buffer ids, and whether a submission happened since the last logged dispatch
    ids: HashMap<wgpu::Buffer, usize>,
    pending_submit: bool,
}

#[derive(Default, Debug)]
struct Stats {
    dispatches: u64,
    with_barrier: u64,
    command_buffers: u64,
}

impl RangeTracker {
    /// The command buffer was submitted.
    pub(crate) fn submitted(&mut self) {
        self.buffers.clear();
        self.pending_submit = true;
        self.stats.command_buffers += 1;
    }

    /// Forget every record: the next use of each buffer is transitioned.
    pub(crate) fn forget(&mut self) {
        self.buffers.clear();
    }

    /// The buffers to transition before a dispatch with `accesses` (first uses in this command buffer, and range
    /// conflicts), then records the dispatch's accesses.
    pub(crate) fn dispatch(&mut self, accesses: &[Access<'_>]) -> Vec<wgpu::Buffer> {
        self.log(accesses);
        let mut need: Vec<wgpu::Buffer> = Vec::new();
        let mut conflict = false;
        for a in accesses {
            let hit = match self.buffers.get(a.buffer) {
                None => true,
                Some(r) => {
                    let c = r.written.overlaps(a.start, a.end) || (a.write && r.read.overlaps(a.start, a.end));
                    conflict |= c;
                    c
                }
            };
            if hit && !need.contains(a.buffer) {
                need.push(a.buffer.clone());
            }
        }
        for b in &need {
            self.buffers.insert(b.clone(), Record::default());
        }
        for a in accesses {
            let r = self.buffers.get_mut(a.buffer).expect("recorded above");
            if a.write {
                r.written.insert(a.start, a.end);
            } else {
                r.read.insert(a.start, a.end);
            }
        }
        self.count(conflict);
        need
    }

    /// DIAGNOSTIC (`CUBECL_WGPU_DISPATCH_LOG=<file>`): one line per dispatch, `D <buffer>:<start>-<end>:<r|w> ...`,
    /// and `S` at each submission, for offline dependency analysis.
    fn log(&mut self, accesses: &[Access<'_>]) {
        use std::io::Write;
        static FILE: std::sync::OnceLock<Option<std::sync::Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::OnceLock::new();
        let Some(f) = FILE.get_or_init(|| {
            std::env::var_os("CUBECL_WGPU_DISPATCH_LOG").map(|p| std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(p).expect("dispatch log"))))
        }) else {
            return;
        };
        let mut line = String::from("D");
        for a in accesses {
            let n = self.ids.len();
            let id = *self.ids.entry(a.buffer.clone()).or_insert(n);
            line.push_str(&format!(" {id}:{}-{}:{}", a.start, a.end, if a.write { 'w' } else { 'r' }));
        }
        let mut f = f.lock().unwrap();
        if self.pending_submit {
            let _ = writeln!(f, "S");
            self.pending_submit = false;
        }
        let _ = writeln!(f, "{line}");
    }

    /// A barrier on `buffer` was recorded outside [`dispatch`](Self::dispatch) (it is registered, record empty).
    pub(crate) fn barrier(&mut self, buffer: &wgpu::Buffer) {
        self.buffers.insert(buffer.clone(), Record::default());
    }

    fn count(&mut self, barrier: bool) {
        static STATS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*STATS.get_or_init(|| std::env::var_os("CUBECL_WGPU_BARRIER_STATS").is_some_and(|v| v != "0")) {
            return;
        }
        let s = &mut self.stats;
        s.dispatches += 1;
        s.with_barrier += barrier as u64;
        if s.dispatches.is_multiple_of(20_000) {
            eprintln!(
                "cubecl-wgpu barriers: {} dispatches in {} command buffers, {} with a barrier inside the command buffer",
                s.dispatches, s.command_buffers, s.with_barrier
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Ranges;

    #[test]
    fn ranges_merge_and_overlap() {
        let mut r = Ranges::default();
        r.insert(10, 20);
        r.insert(30, 40);
        assert!(!r.overlaps(0, 10) && !r.overlaps(20, 30) && !r.overlaps(40, 50));
        assert!(r.overlaps(19, 21) && r.overlaps(5, 11) && r.overlaps(0, 100) && r.overlaps(35, 36));
        r.insert(20, 30); // touching both: one range
        assert_eq!(r.0, vec![(10, 40)]);
        r.insert(0, 5);
        r.insert(45, 50);
        r.insert(3, 47); // swallows everything
        assert_eq!(r.0, vec![(0, 50)]);
        r.insert(60, 60); // empty: ignored
        assert_eq!(r.0, vec![(0, 50)]);
    }
}
