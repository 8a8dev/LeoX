//! Which title buffers that shaders write does the title's CPU ever touch,
//! and how much of the copy-back of shader writes goes to buffers it never
//! does (`LEOX_BACK_WATCH=1`), with an opt-in switch that stops the
//! copy-back for buffers seen untouched (`LEOX_UNREAD_NO_BACK=1`). Both
//! are off by default.
//!
//! What shaders write in a copy of title memory is looked for after the card
//! ran (snapshot of the declared ranges, compare, fetch) and put into title
//! memory in case the title's CPU reads it ([`crate::shadow::Shadow::gpu_writes`]).
//! `LEOX_WC_NO_BACK` already leaves big write-combined buffers' writes on
//! the card. This watches the rest, buffer by buffer.
//!
//! How a touch is seen: twice a second each watched buffer's pages are taken
//! out of the process's working set (`VirtualUnlock` on memory that is not
//! locked does that and nothing else) and, half a second later, asked about
//! (`QueryWorkingSetEx`). A page back in the working set was read or written
//! by something. No protection changes and no data moves. Pages our own
//! copy-back wrote since ([`ours`]) are left out. Anything else of ours that
//! reads title memory (a texture refreshed from it) counts as a touch: that
//! errs toward keeping the copy-back.
//!
//! A buffer touched in [`BUSY`] checks is in use and no longer watched. One
//! untouched for [`skip_after`] checks in a row stops being copied back with
//! `LEOX_UNREAD_NO_BACK=1`. If it is touched while skipped, its copy-back
//! comes back for good and a warning names it.
//!
//! What the switch risks (as `LEOX_WC_NO_BACK` does):
//! - The touch is seen up to half a second after it happened. A read in that
//!   time got older bytes. The copy-back resumes, but bytes shaders wrote
//!   while it was skipped reach title memory only when shaders write them
//!   again.
//! - A page the CPU writes goes up whole from title memory, which takes back
//!   what shaders wrote in the same page since.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

const PAGE: u64 = 4096;

/// A buffer touched in this many checks is in use: it is no longer watched.
const BUSY: u32 = 3;

/// At most this many pages of a buffer are asked about at each check; a
/// bigger buffer is sampled evenly (it is trimmed whole).
const MAX_ASKED: u64 = 1 << 16;

/// The detector (`LEOX_BACK_WATCH=1`, or the switch).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LEOX_UNREAD_NO_BACK").is_some_and(|v| v == "1")
            || std::env::var_os("LEOX_BACK_WATCH").is_some_and(|v| v == "1")
    })
}

/// Whether the watch arms buffers for the skip at all (`LEOX_UNREAD_NO_BACK` set, or
/// `LEOX_AB` naming it): the state is kept whatever an A/B phase says, and
/// [`skip_on`] decides at each declared write.
fn armed() -> bool {
    std::env::var_os("LEOX_UNREAD_NO_BACK").is_some()
        || std::env::var("LEOX_AB").is_ok_and(|v| v.contains("LEOX_UNREAD_NO_BACK"))
}

/// The switch (`LEOX_UNREAD_NO_BACK=1`; `LEOX_AB` can alternate it with the watch on).
pub(crate) fn skip_on() -> bool {
    crate::asked_for!("LEOX_UNREAD_NO_BACK")
}

/// Clean checks in a row before a buffer's copy-back stops
/// (`LEOX_UNREAD_NO_BACK_AFTER`, default 40: 20 seconds).
fn skip_after() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LEOX_UNREAD_NO_BACK_AFTER").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(40)
    })
}

/// The smallest buffer watched, in bytes (`LEOX_BACK_WATCH_MIN_KB`,
/// default 64).
fn min_len() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LEOX_BACK_WATCH_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64) * 1024
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum State {
    /// Watched; copied back.
    Watching,
    /// Watched; not copied back.
    Skipping,
    /// Touched in [`BUSY`] checks: copied back, no longer watched.
    Busy,
    /// Touched while skipped: copied back for good, no longer watched.
    FellBack,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Event {
    Skip,
    FellBack,
    Busy,
}

/// One buffer's record of checks.
#[derive(Clone, Debug)]
pub(crate) struct Watch {
    pub(crate) state: State,
    /// Checks made (after the first trim), checks that found a touch, and
    /// clean checks in a row.
    pub(crate) checks: u32,
    pub(crate) touched: u32,
    pub(crate) streak: u32,
}

impl Watch {
    pub(crate) fn new() -> Self {
        Self { state: State::Watching, checks: 0, touched: 0, streak: 0 }
    }

    pub(crate) fn watched(&self) -> bool {
        matches!(self.state, State::Watching | State::Skipping)
    }

    /// The outcome of one check that found `pages` touched.
    pub(crate) fn check(&mut self, pages: u64, skip: bool, skip_after: u32) -> Option<Event> {
        if !self.watched() {
            return None;
        }
        self.checks += 1;
        if pages > 0 {
            self.touched += 1;
            self.streak = 0;
            if self.state == State::Skipping {
                self.state = State::FellBack;
                return Some(Event::FellBack);
            }
            if self.touched >= BUSY {
                self.state = State::Busy;
                return Some(Event::Busy);
            }
            return None;
        }
        self.streak += 1;
        if skip && self.state == State::Watching && self.streak >= skip_after {
            self.state = State::Skipping;
            return Some(Event::Skip);
        }
        None
    }
}

/// Page bits of a buffer, one per 4 KiB page.
#[derive(Clone, Debug, Default)]
pub(crate) struct Pages(Vec<u64>);

impl Pages {
    pub(crate) fn new(len: u64) -> Self {
        Self(vec![0; len.div_ceil(PAGE).div_ceil(64) as usize])
    }

    /// Sets the pages `[from, from + len)` meets, as offsets in the buffer.
    pub(crate) fn set(&mut self, from: u64, len: u64) {
        if len == 0 {
            return;
        }
        let (first, last) = (from / PAGE, (from + len - 1) / PAGE);
        for page in first..=last {
            if let Some(word) = self.0.get_mut((page / 64) as usize) {
                *word |= 1 << (page % 64);
            }
        }
    }

    pub(crate) fn has(&self, page: u64) -> bool {
        self.0.get((page / 64) as usize).is_some_and(|w| w & (1 << (page % 64)) != 0)
    }

    pub(crate) fn clear(&mut self) {
        self.0.fill(0);
    }
}

/// The pages asked about in a buffer of `len` bytes: every one, or an even
/// sample of [`MAX_ASKED`].
pub(crate) fn asked_pages(len: u64) -> impl Iterator<Item = u64> {
    let pages = len.div_ceil(PAGE);
    let step = pages.div_ceil(MAX_ASKED).max(1);
    (0..pages).step_by(step as usize)
}

struct Entry {
    id: u64,
    len: u64,
    /// Left on the card by `LEOX_WC_NO_BACK` (watched to check that).
    wc: bool,
    watch: Watch,
    /// Trimmed once, so the next check means something.
    primed: bool,
    /// Pages our copy-back wrote since the last trim.
    ours: Pages,
    /// Bytes declared written since the last line, copied back or not.
    declared: u64,
}

/// The page-aligned start of a buffer at `start`, and the bytes from there
/// to its end: page numbers count from that start.
fn span(start: u64, len: u64) -> (u64, u64) {
    let base = start / PAGE * PAGE;
    (base, start + len - base)
}

static BUFFERS: Mutex<BTreeMap<u64, Entry>> = Mutex::new(BTreeMap::new());
static STARTED: AtomicBool = AtomicBool::new(false);

fn buffers() -> std::sync::MutexGuard<'static, BTreeMap<u64, Entry>> {
    BUFFERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Shaders were declared to write `bytes` of the title buffer at `start`
/// (`len` long, copy `id`); `wc` when `LEOX_WC_NO_BACK` leaves them on
/// the card. Whether the copy-back is to be skipped. Call only when [`on`].
pub(crate) fn declared(id: u64, start: u64, len: u64, bytes: u64, wc: bool) -> bool {
    if len < min_len() {
        return false;
    }
    if !STARTED.swap(true, Ordering::Relaxed) {
        start_checks();
    }
    let mut map = buffers();
    let entry = map.entry(start).or_insert_with(|| Entry {
        id,
        len,
        wc,
        watch: Watch::new(),
        primed: false,
        ours: Pages::new(span(start, len).1),
        declared: 0,
    });
    if entry.id != id || entry.len != len {
        // Another copy of the same address: watched afresh.
        *entry = Entry {
            id,
            len,
            wc,
            watch: Watch::new(),
            primed: false,
            ours: Pages::new(span(start, len).1),
            declared: 0,
        };
    }
    entry.declared += bytes;
    !wc && entry.watch.state == State::Skipping
}

/// Our copy-back wrote title memory `[at, at + len)`. Call only when [`on`].
pub(crate) fn ours(at: usize, len: usize) {
    let (at, len) = (at as u64, len as u64);
    let mut map = buffers();
    let Some((&start, entry)) = map.range_mut(..=at).next_back() else { return };
    if at < start + entry.len && entry.watch.watched() {
        let end = (at + len).min(start + entry.len);
        entry.ours.set(at - span(start, entry.len).0, end - at);
    }
}

#[cfg(windows)]
fn start_checks() {
    if let Err(e) = std::thread::Builder::new().name("leox-back-watch".into()).spawn(checks) {
        tracing::warn!("back watch: no thread ({e})");
    }
}

#[cfg(not(windows))]
fn start_checks() {}

/// Twice a second: ask, take our own pages out, trim; a line every 10 s.
#[cfg(windows)]
fn checks() {
    tracing::info!(
        skip = skip_on(),
        after = skip_after(),
        min_kb = min_len() / 1024,
        "back watch on: title buffers' pages are trimmed and asked about twice a second (LEOX_BACK_WATCH / LEOX_UNREAD_NO_BACK)"
    );
    let mut round = 0u32;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(500));
        let watched: Vec<(u64, u64, bool)> = buffers()
            .iter()
            .filter(|(_, e)| e.watch.watched())
            .map(|(&start, e)| (start, e.len, e.primed))
            .collect();
        for (start, len, primed) in watched {
            let valid = if primed { present(start, len) } else { Vec::new() };
            let ours = {
                let mut map = buffers();
                let Some(e) = map.get_mut(&start).filter(|e| e.len == len) else { continue };
                let taken = e.ours.clone();
                e.ours.clear();
                taken
            };
            let touched = valid.iter().filter(|&&page| !ours.has(page)).count() as u64;
            trim(start, len);
            let mut map = buffers();
            let Some(e) = map.get_mut(&start).filter(|e| e.len == len) else { continue };
            if !e.primed {
                e.primed = true;
                continue;
            }
            match e.watch.check(touched, armed() && !e.wc, skip_after()) {
                Some(Event::Skip) => tracing::info!(
                    start = format_args!("{start:#x}"),
                    mb = format_args!("{:.1}", len as f64 / 1e6),
                    "back watch: untouched by the CPU for {} checks, shaders' writes stay on the card (LEOX_UNREAD_NO_BACK)",
                    e.watch.streak
                ),
                Some(Event::FellBack) => tracing::warn!(
                    start = format_args!("{start:#x}"),
                    mb = format_args!("{:.1}", len as f64 / 1e6),
                    pages = touched,
                    "back watch: a skipped buffer was touched, its copy-back is on again for good (LEOX_UNREAD_NO_BACK)"
                ),
                Some(Event::Busy) | None => {}
            }
        }
        round += 1;
        if round.is_multiple_of(20) {
            line(10.0);
        }
    }
}

/// The pages of the buffer (as page numbers in it) that are in the working
/// set, of those [`asked_pages`] names.
#[cfg(windows)]
fn present(start: u64, len: u64) -> Vec<u64> {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let (base, bytes) = span(start, len);
    let pages: Vec<u64> = asked_pages(bytes).collect();
    let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = pages
        .iter()
        .map(|&p| {
            // SAFETY: plain data.
            let mut i: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
            i.VirtualAddress = (base + p * PAGE) as *mut _;
            i
        })
        .collect();
    let mut valid = Vec::new();
    for (chunk, pages) in info.chunks_mut(4096).zip(pages.chunks(4096)) {
        // SAFETY: our own process; `chunk` holds that many entries.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                chunk.as_mut_ptr().cast(),
                std::mem::size_of_val(chunk) as u32,
            )
        } != 0;
        if !asked {
            // Not known: counted as touched, which keeps the copy-back.
            valid.extend_from_slice(pages);
            continue;
        }
        for (entry, &page) in chunk.iter().zip(pages) {
            // SAFETY: plain data the query filled in. Bit 0: in the working set.
            if unsafe { entry.VirtualAttributes.Flags } & 1 != 0 {
                valid.push(page);
            }
        }
    }
    valid
}

/// Takes the buffer's pages out of the working set, a MiB at a time (a
/// piece that is not all committed is left as it is).
#[cfg(windows)]
fn trim(start: u64, len: u64) {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    const PIECE: u64 = 1 << 20;
    let (from, bytes) = span(start, len);
    let end = from + bytes;
    let mut at = from;
    while at < end {
        let n = PIECE.min(end - at);
        // SAFETY: only the working set changes; memory that is not locked
        // stays as it is (the call reports ERROR_NOT_LOCKED after trimming).
        unsafe { VirtualUnlock(at as *const _, n as usize) };
        at += n;
    }
}

/// The line: per second, what was declared written in watched buffers, by
/// state, and the buffers that took the most.
fn line(seconds: f64) {
    let mut map = buffers();
    if map.is_empty() {
        return;
    }
    let mut by_state = [0u64; 5];
    let mut rows: Vec<(u64, u64, u64, bool, Watch)> = Vec::new();
    for (&start, e) in map.iter_mut() {
        let slot = if e.wc {
            4
        } else {
            match e.watch.state {
                State::Watching => 0,
                State::Skipping => 1,
                State::Busy => 2,
                State::FellBack => 3,
            }
        };
        by_state[slot] += e.declared;
        if e.declared > 0 {
            rows.push((start, e.len, e.declared, e.wc, e.watch.clone()));
        }
        e.declared = 0;
    }
    let mb = |b: u64| b as f64 / 1e6 / seconds;
    let never = map.values().filter(|e| e.watch.touched == 0 && e.watch.checks > 0).count();
    tracing::info!(
        "back watch, MB a second declared written by shaders: {:.1} in buffers watched and so far untouched, {:.1} skipped \
         (LEOX_UNREAD_NO_BACK), {:.1} in buffers the CPU uses, {:.1} fallen back, {:.1} left on the card as write-combined; \
         {} buffers seen, {} never touched since watched",
        mb(by_state[0]),
        mb(by_state[1]),
        mb(by_state[2]),
        mb(by_state[3]),
        mb(by_state[4]),
        map.len(),
        never
    );
    rows.sort_by_key(|r| std::cmp::Reverse(r.2));
    for (start, len, declared, wc, w) in rows.into_iter().take(12) {
        tracing::info!(
            "back watch buffer {start:#x} {:.1} MB: {:.1} MB/s declared written, {:?}{}, touched in {} of {} checks, {} clean in a row",
            len as f64 / 1e6,
            mb(declared),
            w.state,
            if wc { " (write-combined, left on the card)" } else { "" },
            w.touched,
            w.checks,
            w.streak
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_buffer_untouched_long_enough_is_skipped() {
        let mut w = Watch::new();
        for _ in 0..3 {
            assert_eq!(w.check(0, true, 4), None);
        }
        assert_eq!(w.check(0, true, 4), Some(Event::Skip));
        assert_eq!(w.state, State::Skipping);
        assert!(w.watched());
    }

    #[test]
    fn without_the_switch_nothing_is_skipped() {
        let mut w = Watch::new();
        for _ in 0..100 {
            assert_eq!(w.check(0, false, 4), None);
        }
        assert_eq!(w.state, State::Watching);
    }

    #[test]
    fn a_touch_resets_the_count() {
        let mut w = Watch::new();
        for _ in 0..3 {
            w.check(0, true, 4);
        }
        assert_eq!(w.check(1, true, 4), None);
        assert_eq!(w.streak, 0);
        for _ in 0..3 {
            assert_eq!(w.check(0, true, 4), None);
        }
        assert_eq!(w.check(0, true, 4), Some(Event::Skip));
    }

    #[test]
    fn a_skipped_buffer_touched_falls_back_for_good() {
        let mut w = Watch::new();
        for _ in 0..4 {
            w.check(0, true, 4);
        }
        assert_eq!(w.check(2, true, 4), Some(Event::FellBack));
        assert!(!w.watched());
        for _ in 0..100 {
            assert_eq!(w.check(0, true, 4), None);
        }
        assert_eq!(w.state, State::FellBack);
    }

    #[test]
    fn a_buffer_touched_often_is_no_longer_watched() {
        let mut w = Watch::new();
        assert_eq!(w.check(1, true, 4), None);
        assert_eq!(w.check(1, true, 4), None);
        assert_eq!(w.check(1, true, 4), Some(Event::Busy));
        assert!(!w.watched());
    }

    #[test]
    fn page_bits_cover_every_page_a_range_meets() {
        let mut p = Pages::new(10 * PAGE);
        p.set(PAGE - 1, 2);
        assert!(p.has(0) && p.has(1) && !p.has(2));
        p.set(9 * PAGE, 100 * PAGE);
        assert!(p.has(9));
        p.clear();
        assert!(!p.has(0) && !p.has(9));
    }

    #[test]
    fn a_big_buffer_is_sampled_evenly() {
        assert_eq!(asked_pages(10 * PAGE).count(), 10);
        let big = (MAX_ASKED * 3 + 5) * PAGE;
        let n = asked_pages(big).count() as u64;
        assert!(n <= MAX_ASKED && n > MAX_ASKED / 2);
    }

    #[test]
    fn small_buffers_are_not_watched() {
        assert!(!declared(1, 0x1000_0000, 4096, 4096, false));
        assert!(buffers().get(&0x1000_0000).is_none());
    }
}
