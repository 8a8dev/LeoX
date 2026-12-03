//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`LEOX_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `LEOX_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEOX_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`LEOX_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("LEOX_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "leox: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() { 256 << 20 } else { 768 << 20 }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`LEOX_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEOX_SEND_BAR").is_some_and(|v| v == "1"))
}

/// The least send memory made ([`made_for`]).
const LEAST: u64 = 8 << 20;

/// Send memory is made by doubles from [`LEAST`] up to this, and past it in
/// steps of it up to [`BIG`] ([`made_for`]).
const STEP: u64 = 64 << 20;

/// Send memory past this is made at its own size and let go as soon as its
/// submission has run, never kept ([`give_back`]): at world load one
/// submission sends 2 GB and more, which no frame of play sends again.
const BIG: u64 = 256 << 20;

/// The size send memory for `size` bytes is made at: by doubles up to
/// [`STEP`], so that the next of about this size finds it (what submissions
/// send differs from frame to frame), in steps of it up to [`BIG`], and past
/// that at its own size (in 64 KiB steps), since it is not kept. By doubles
/// a request just past 256 MiB was made at 512, and one of 2112 MiB at load
/// at 4 GiB, which one upload buffer may not be. (Ported from LeoX
/// 1ecaa98a9 and 8b8017396, their sizes only.)
fn made_for(size: u64) -> u64 {
    let size = size.max(LEAST);
    if size <= STEP {
        size.next_power_of_two()
    } else if size <= BIG {
        size.next_multiple_of(STEP)
    } else {
        size.next_multiple_of(64 << 10)
    }
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    let size = made_for(size);
    let mapped = if on_card() {
        host.mapped_card_buffer(size, false).or_else(|| crate::nvbar::upload_buffer(&host.device, size))
    } else {
        None
    };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run. What goes past [`kept`] (and memory past
/// [`BIG`], never kept) is released outside the spares' lock, on a thread of
/// its own ([`let_go`]).
pub(super) fn give_back(memory: Memory) {
    if memory.size > BIG {
        let_go(vec![memory]);
        return;
    }
    let mut going = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        spare.sort_by_key(|m| std::cmp::Reverse(m.size));
        while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
            going.push(spare.remove(0));
        }
    }
    let_go(going);
}

/// Releases `going` (upload buffers of 8 MiB and more: the driver's free of
/// them) on a thread of its own (`leox-send-free`), not on the
/// submitting thread; in place if that thread cannot be made, or with
/// `LEOX_SEND_FREE_THREAD=0`.
fn let_go(going: Vec<Memory>) {
    if going.is_empty() {
        return;
    }
    static FREE: OnceLock<Option<std::sync::mpsc::Sender<Vec<Memory>>>> = OnceLock::new();
    let free = FREE.get_or_init(|| {
        if std::env::var_os("LEOX_SEND_FREE_THREAD").is_some_and(|v| v == "0") {
            return None;
        }
        let (send, gone) = std::sync::mpsc::channel::<Vec<Memory>>();
        std::thread::Builder::new()
            .name("leox-send-free".into())
            .spawn(move || {
                for going in gone {
                    drop(going);
                }
            })
            .ok()
            .map(|_| send)
    });
    match free {
        Some(send) => {
            if let Err(back) = send.send(going) {
                drop(back.0);
            }
        }
        None => drop(going),
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: its slice of [`PlanBuffers::runs`] (offset in the
/// copy, in the memory, bytes), and its pairs (where in the memory, how many).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Copy {
    runs_start: usize,
    runs_len: usize,
    pairs: (u64, u32),
}

const MAX_SPARE_PLANS: usize = 4;
const MAX_SPARE_COPIES: usize = 4096;
const MAX_SPARE_RUNS: usize = 16_384;

/// Recycled plan buffers (`copies` + contiguous `runs`).
static SPARE_PLANS: Mutex<Vec<(Vec<Copy>, Vec<(usize, u64, usize)>)>> = Mutex::new(Vec::new());

/// A submission's send plan (`copies` indexing into one contiguous `runs`
/// buffer, not a `Vec` per copy), given back to [`SPARE_PLANS`] on drop.
#[derive(Default)]
struct PlanBuffers {
    copies: Vec<Copy>,
    runs: Vec<(usize, u64, usize)>,
}

impl PlanBuffers {
    fn take() -> Self {
        let (mut copies, mut runs) = SPARE_PLANS.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default();
        copies.clear();
        runs.clear();
        Self { copies, runs }
    }

    #[inline]
    fn copy_runs(&self, copy: &Copy) -> &[(usize, u64, usize)] {
        &self.runs[copy.runs_start..copy.runs_start + copy.runs_len]
    }
}

impl Drop for PlanBuffers {
    fn drop(&mut self) {
        self.copies.clear();
        self.runs.clear();
        if self.copies.capacity() > MAX_SPARE_COPIES {
            self.copies = Vec::new();
        }
        if self.runs.capacity() > MAX_SPARE_RUNS {
            self.runs = Vec::new();
        }
        if self.copies.capacity() == 0 && self.runs.capacity() == 0 {
            return;
        }
        let mut spare = SPARE_PLANS.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < MAX_SPARE_PLANS {
            spare.push((std::mem::take(&mut self.copies), std::mem::take(&mut self.runs)));
        }
    }
}

/// What [`plan_dirty_ranges`] found, besides the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlanSummary {
    used: u64,
    total_run_bytes: u64,
    total_pair_words: u64,
}

/// Plans the long runs and the short-word scatter chunks of all the dirty
/// copies in one pass over their ranges, into `plan` and `chunk_plans`
/// (copy, first range, end range, byte offset in the copy's pairs).
fn plan_dirty_ranges<'a>(
    dirty_ranges: impl Iterator<Item = &'a [(usize, usize)]>,
    plan: &mut PlanBuffers,
    chunk_plans: &mut Vec<(usize, usize, usize, u64)>,
) -> PlanSummary {
    plan.copies.clear();
    plan.runs.clear();
    chunk_plans.clear();
    let mut at = 0u64;
    let mut total_run_bytes = 0u64;
    let mut total_pair_words = 0u64;
    for (dirty_idx, ranges) in dirty_ranges.enumerate() {
        let runs_start = plan.runs.len();
        let mut words = 0usize;
        let mut chunk_start = 0usize;
        let mut chunk_words = 0usize;
        let mut chunk_rel_words = 0usize;
        for (idx, &(a, b)) in ranges.iter().enumerate() {
            let len = b - a;
            if short(a, len) {
                let w = len / 4;
                words += w;
                chunk_words += w;
            } else {
                plan.runs.push((a, at, len));
                at += (len as u64).next_multiple_of(16);
                total_run_bytes += len as u64;
            }
            // (80,000 runs of some words a frame: in pieces of work.)
            if idx + 1 - chunk_start == RUNS_AT_A_TIME || idx + 1 == ranges.len() {
                if chunk_words > 0 {
                    chunk_plans.push((dirty_idx, chunk_start, idx + 1, (chunk_rel_words * 8) as u64));
                    chunk_rel_words += chunk_words;
                    chunk_words = 0;
                }
                chunk_start = idx + 1;
            }
        }
        total_pair_words += words as u64;
        plan.copies.push(Copy { runs_start, runs_len: plan.runs.len() - runs_start, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    PlanSummary { used: at, total_run_bytes, total_pair_words }
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    plan: PlanBuffers,
}

/// `LEOX_SEND_SAME=1` (a measure only): how many of the bytes sent in runs
/// are the same as the last bytes sent from the same CPU-side place, by 4 KiB
/// pieces (blake3, first 16 bytes). [`SAME`]: bytes looked at, bytes the same.
pub(super) fn same_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEOX_SEND_SAME").is_some_and(|v| v == "1"))
}

pub(super) static SAME: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn count_same(moves: &[(usize, usize, usize)]) {
    static LAST: Mutex<Option<std::collections::HashMap<(usize, usize), [u8; 16]>>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let last = last.get_or_insert_with(Default::default);
    let (mut seen, mut same) = (0u64, 0u64);
    for &(from, _, n) in moves {
        let mut at = 0;
        while at < n {
            let len = (n - at).min(4096);
            // SAFETY: inside the copy's CPU side, as the copy itself reads.
            let bytes = unsafe { std::slice::from_raw_parts((from + at) as *const u8, len) };
            let mut h = [0u8; 16];
            h.copy_from_slice(&blake3::hash(bytes).as_bytes()[..16]);
            if last.insert((from + at, len), h) == Some(h) {
                same += len as u64;
            }
            seen += len as u64;
            at += len;
        }
    }
    SAME[0].fetch_add(seen, Ordering::Relaxed);
    SAME[1].fetch_add(same, Ordering::Relaxed);
}

/// `LEOX_SEND_JOIN_KB=<n>` (off by default): of copies no shader was ever
/// declared to write, sends less than `n` KiB apart go as one copy, the bytes
/// between them too. The card copy holds those bytes already (only these
/// sends write it, and the CPU side has not changed there since), so the
/// result is the same. Why: the card's time for the sends goes by commands,
/// not bytes (run SK2: half the bytes, 16% fewer runs, no card time saved).
fn join_gap() -> Option<usize> {
    static GAP: OnceLock<Option<usize>> = OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("LEOX_SEND_JOIN_KB").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&kb| kb > 0).map(|kb| kb << 10)
    })
}

/// Bytes the joins added (for the log line).
pub(super) static JOIN_ADDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn joined(shadow: &Shadow, ranges: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    if shadow.written() || ranges.len() < 2 {
        return ranges.to_vec();
    }
    let mut sorted = ranges.to_vec();
    if !sorted.is_sorted() {
        sorted.sort_unstable();
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
    let mut added = 0u64;
    for (a, b) in sorted {
        match out.last_mut() {
            Some(last) if a <= last.1.saturating_add(gap) => {
                if a > last.1 {
                    added += (a - last.1) as u64;
                }
                last.1 = last.1.max(b);
            }
            _ => out.push((a, b)),
        }
    }
    JOIN_ADDED.fetch_add(added, Ordering::Relaxed);
    out
}

/// `LEOX_SEND_SKIP_SAME=1` (off by default): of copies no shader was ever
/// declared to write, a piece of a long run is sent only if its bytes differ
/// from the last ones sent there. SS1 (2026-11-30): 65% of the bytes sent a
/// frame were the same as the last send of the same place. Nothing but these
/// sends writes such a copy on the card, so what was sent last is there still.
pub(super) fn skip_same() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("LEOX_SEND_SKIP_SAME").is_some_and(|v| v == "1"))
}

/// Bytes looked at, bytes skipped ([`skip_same`]).
pub(super) static SKIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What was last sent to a page of a copy, and which 64-byte blocks of it are
/// known (a bit each).
pub(crate) struct SentPage {
    bytes: Box<[u8; 4096]>,
    known: u64,
}

/// The parts of `ranges` to send ([`skip_same`]); the mirror takes them.
fn changed_ranges(shadow: &Shadow, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if shadow.written() {
        return ranges.to_vec();
    }
    let data = shadow.card_data() as usize;
    let mut mirror = shadow.sent_mirror.lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    let (mut seen, mut skipped) = (0u64, 0u64);
    for &(a, b) in ranges {
        if short(a, b - a) {
            out.push((a, b));
            continue;
        }
        let mut at = a;
        while at < b {
            let page = at / 4096;
            let end = ((page + 1) * 4096).min(b);
            let (off, len) = (at - page * 4096, end - at);
            // SAFETY: inside the copy's CPU side, as the send itself reads.
            let now = unsafe { std::slice::from_raw_parts((data + at) as *const u8, len) };
            let entry = mirror.entry(page as u32).or_insert_with(|| SentPage { bytes: Box::new([0; 4096]), known: 0 });
            let (first, last) = (off / 64, (off + len - 1) / 64);
            let touched = if last - first == 63 { u64::MAX } else { ((1u64 << (last - first + 1)) - 1) << first };
            seen += len as u64;
            if entry.known & touched == touched && entry.bytes[off..off + len] == *now {
                skipped += len as u64;
            } else {
                entry.bytes[off..off + len].copy_from_slice(now);
                // Known: the blocks the piece covers whole.
                let (whole_first, whole_end) = (off.div_ceil(64), (off + len) / 64);
                if whole_end > whole_first {
                    let n = whole_end - whole_first;
                    entry.known |= if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << whole_first };
                }
                match out.last_mut() {
                    Some(last) if last.1 == at => last.1 = end,
                    _ => out.push((at, end)),
                }
            }
            at = end;
        }
    }
    SKIPPED[0].fetch_add(seen, Ordering::Relaxed);
    SKIPPED[1].fetch_add(skipped, Ordering::Relaxed);
    out
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // `LEOX_SEND_SKIP_SAME`: only the pieces that differ from what was sent.
    let filtered: Vec<(std::sync::Arc<Shadow>, Vec<(usize, usize)>)>;
    // `LEOX_SEND_JOIN_KB`: fewer copies, a few more bytes.
    let joined_ranges: Vec<(std::sync::Arc<Shadow>, Vec<(usize, usize)>)>;
    let dirty = match join_gap() {
        Some(gap) => {
            joined_ranges = dirty.iter().map(|(shadow, ranges)| (shadow.clone(), joined(shadow, ranges, gap))).collect();
            joined_ranges.as_slice()
        }
        None => dirty,
    };
    let dirty = if skip_same() {
        // (A copy a piece of work, on the workers: in one thread the compares
        // took the submitting thread 9.3 ms a frame instead of 3, run SK1.)
        let slots: Vec<Mutex<Vec<(usize, usize)>>> = dirty.iter().map(|_| Mutex::new(Vec::new())).collect();
        let one = |i: usize| {
            let (shadow, ranges) = &dirty[i];
            *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = changed_ranges(shadow, ranges);
        };
        match dirty.len() {
            0 => {}
            1 => one(0),
            n => crate::land::each_under(n, &one),
        }
        filtered = dirty
            .iter()
            .zip(slots)
            .map(|((shadow, _), slot)| (shadow.clone(), slot.into_inner().unwrap_or_else(|e| e.into_inner())))
            .collect();
        filtered.as_slice()
    } else {
        dirty
    };
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut plan = PlanBuffers::take();
    let mut chunk_plans: Vec<(usize, usize, usize, u64)> = Vec::new();
    let summary = plan_dirty_ranges(dirty.iter().map(|(_, r)| r.as_slice()), &mut plan, &mut chunk_plans);
    if summary.used == 0 {
        return None;
    }
    let memory = memory(host, summary.used)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::with_capacity(plan.runs.len());
    for ((shadow, _), copy) in dirty.iter().zip(&plan.copies) {
        if copy.runs_len != 0 {
            let from = shadow.card_data() as usize;
            moves.extend(plan.copy_runs(copy).iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        }
    }
    let work: Vec<(usize, &[(usize, usize)], usize)> = chunk_plans
        .iter()
        .map(|&(dirty_idx, start, end, rel_bytes)| {
            let (shadow, ranges) = &dirty[dirty_idx];
            let from = shadow.card_data() as usize;
            let to = memory.data + plan.copies[dirty_idx].pairs.0 as usize + rel_bytes as usize;
            (from, &ranges[start..end], to)
        })
        .collect();
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    match work.len() {
        0 => {}
        1 => one(0),
        n => crate::land::each_under(n, &one),
    }
    STATS[0].fetch_add(summary.total_run_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(summary.total_pair_words, Ordering::Relaxed);
    if same_on() {
        count_same(&moves);
    }
    crate::shadow::copy_all(moves);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, plan })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        copies_to: Option<&ID3D12GraphicsCommandList>,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.plan.copies) {
            for &(a, from, n) in self.plan.copy_runs(copy) {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { copies_to.unwrap_or(list).CopyBufferRegion(&shadow.buffer, a as u64, &self.memory.buffer, from, n as u64) };
            }
            // (Copied on another queue, the buffer is back in the common state
            // here, and a buffer goes from it to what it is used as by itself.)
            let mut state = (looked(shadow) || (copy.runs_len != 0 && copies_to.is_none())).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (copy.runs_len != 0 || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.plan.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.memory.buffer.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.plan.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod plan_tests {
    use super::{PlanBuffers, RUNS_AT_A_TIME, plan_dirty_ranges, short};

    /// The plan as it was made before (a `Vec` of runs per copy, three
    /// passes over each copy's ranges): runs, pair offsets and the scatter
    /// chunks' places are the same.
    #[test]
    fn one_pass_plan_matches_the_per_copy_plan() {
        let mut dirty: Vec<Vec<(usize, usize)>> = Vec::new();
        dirty.push(vec![(0, 4), (8, 1000), (1004, 1008), (2001, 2003), (3000, 3256)]);
        dirty.push(Vec::new());
        dirty.push((0..RUNS_AT_A_TIME + 10).map(|i| (i * 16, i * 16 + 8)).chain([(1 << 20, (1 << 20) + 4096)]).collect());
        dirty.push(vec![(4, 4 + 4096)]);
        let mut plan = PlanBuffers::default();
        let mut chunks = Vec::new();
        let summary = plan_dirty_ranges(dirty.iter().map(|r| r.as_slice()), &mut plan, &mut chunks);

        let is_short = |&(a, b): &(usize, usize)| short(a, b - a);
        let mut at = 0u64;
        let mut expect_chunks = Vec::new();
        for (i, ranges) in dirty.iter().enumerate() {
            let mut runs = Vec::new();
            for &(a, b) in ranges.iter().filter(|r| !is_short(r)) {
                runs.push((a, at, b - a));
                at += ((b - a) as u64).next_multiple_of(16);
            }
            let words: usize = ranges.iter().filter(|r| is_short(r)).map(|r| (r.1 - r.0) / 4).sum();
            let copy = plan.copies[i];
            assert_eq!(plan.copy_runs(&copy), runs.as_slice());
            assert_eq!(copy.pairs, (at, words as u32));
            let mut rel = 0u64;
            for (c, part) in ranges.chunks(RUNS_AT_A_TIME).enumerate() {
                let w: usize = part.iter().filter(|r| is_short(r)).map(|r| (r.1 - r.0) / 4).sum();
                if w > 0 {
                    let start = c * RUNS_AT_A_TIME;
                    expect_chunks.push((i, start, start + part.len(), rel));
                    rel += (w * 8) as u64;
                }
            }
            at += (words as u64 * 8).next_multiple_of(16);
        }
        assert_eq!(summary.used, at);
        assert_eq!(chunks, expect_chunks);
    }
}

#[cfg(test)]
mod made_for_tests {
    use super::made_for;

    #[test]
    fn send_memory_by_doubles_then_in_steps_then_at_its_own_size() {
        const MIB: u64 = 1 << 20;
        assert_eq!(made_for(1), 8 * MIB);
        assert_eq!(made_for(9 * MIB), 16 * MIB);
        assert_eq!(made_for(64 * MIB), 64 * MIB);
        assert_eq!(made_for(65 * MIB), 128 * MIB);
        assert_eq!(made_for(200 * MIB), 256 * MIB);
        assert_eq!(made_for(257 * MIB), 257 * MIB);
        assert_eq!(made_for(2112 * MIB + 1), 2112 * MIB + (64 << 10));
    }
}
