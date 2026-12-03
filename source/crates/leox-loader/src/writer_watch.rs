//! Who writes the value the title's fence wait watches (`LEOX_WATCH_WRITER=<seconds>`; off
//! without it). At that many seconds after start, the next address the fence wait names
//! (`console_insn`, with `LEOX_MWAITX_SLEEP=1`) goes into debug register 0 of every thread of
//! the process, to trap on writes of its 8 bytes. Each CPU store to it then raises a single-step
//! exception in the writing thread, whose code address and stack are counted. After
//! [`WATCH_SECONDS`] the registers are cleared and the writers are logged, the busiest first,
//! with how often the value was seen to change meanwhile: a value that changes while no CPU
//! store traps is written by the card (a label written into title memory by the GPU itself).
//!
//! Run PT1/MS2/MS3 (2026-11-30): the frame's chain waited behind that wait; waking it after our
//! fences and our label writes ended only a third of its sleeps early, so its writer was unknown.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS, GetThreadContext, RemoveVectoredExceptionHandler, SetThreadContext};
use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME};

use crate::crash::{locate, unwind_into};
use crate::stacks::other_threads;

/// How long the registers watch.
const WATCH_SECONDS: u64 = 10;
/// Frames kept of each writer's stack.
const FRAMES: usize = 8;
const CONTEXT_DEBUG_REGISTERS_AMD64: u32 = 0x0010_0010;
const EXCEPTION_SINGLE_STEP: i32 = 0x8000_0004_u32 as i32;
const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

static ARMED: AtomicBool = AtomicBool::new(false);
static ADDRESS: AtomicUsize = AtomicUsize::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static WRITERS: Mutex<Option<HashMap<Vec<u64>, u64>>> = Mutex::new(None);
/// Changes of the value seen by the fence wait while armed, and passes of it.
static CHANGES: AtomicU64 = AtomicU64::new(0);
static LAST_VALUE: AtomicU64 = AtomicU64::new(0);

fn asked_seconds() -> Option<u64> {
    static AT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| std::env::var("LEOX_WATCH_WRITER").ok().and_then(|v| v.trim().parse().ok()))
}

fn since_start() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_secs()
}

/// The fence wait names `address` (8 readable, aligned bytes): armed the first time after the
/// asked seconds; while armed, the value's changes are counted.
pub(crate) fn seen(address: usize) {
    let Some(at) = asked_seconds() else { return };
    // (Starts the clock at the first wait, which comes early in the run.)
    if since_start() < at {
        return;
    }
    if ARMED.load(Relaxed) {
        if ADDRESS.load(Relaxed) == address {
            // SAFETY: the caller checked the 8 bytes readable and aligned.
            let now = unsafe { (address as *const u64).read_volatile() };
            if LAST_VALUE.swap(now, Relaxed) != now {
                CHANGES.fetch_add(1, Relaxed);
            }
        }
        return;
    }
    if ARMED.swap(true, Relaxed) {
        return;
    }
    ADDRESS.store(address, Relaxed);
    // SAFETY: as above.
    LAST_VALUE.store(unsafe { (address as *const u64).read_volatile() }, Relaxed);
    *WRITERS.lock().unwrap_or_else(|e| e.into_inner()) = Some(HashMap::new());
    // Not from here (inside an exception handler, on the waiting thread): a thread of its own.
    let _ = std::thread::Builder::new().name("leox-writer-watch".into()).spawn(move || watch(address));
}

fn set_all(address: usize, on: bool) -> usize {
    let mut done = 0;
    for id in other_threads() {
        // SAFETY: a thread of this process, not this one; suspended while its registers change.
        unsafe {
            let thread: HANDLE = OpenThread(THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME, 0, id);
            if thread.is_null() {
                continue;
            }
            if SuspendThread(thread) != u32::MAX {
                let mut ctx: Aligned = std::mem::zeroed();
                ctx.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                if GetThreadContext(thread, &mut ctx.0) != 0 {
                    if on {
                        ctx.0.Dr0 = address as u64;
                        // DR0: local enable (bit 0), break on writes (RW0 = 01, bits 16-17),
                        // 8 bytes (LEN0 = 10, bits 18-19).
                        ctx.0.Dr7 = (ctx.0.Dr7 & !0x000f_0003) | 1 | (0b01 << 16) | (0b10 << 18);
                    } else {
                        ctx.0.Dr0 = 0;
                        ctx.0.Dr7 &= !0x000f_0003;
                    }
                    ctx.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                    if SetThreadContext(thread, &ctx.0) != 0 {
                        done += 1;
                    }
                }
                ResumeThread(thread);
            }
            CloseHandle(thread);
        }
    }
    done
}

#[repr(C, align(16))]
struct Aligned(CONTEXT);

unsafe extern "system" fn on_step(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: Windows passes valid records to a vectored handler.
    let (record, ctx) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode != EXCEPTION_SINGLE_STEP || ctx.Dr6 & 1 == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    ctx.Dr6 = 0;
    if !ARMED.load(Relaxed) {
        ctx.Dr7 &= !0x000f_0003;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    HITS.fetch_add(1, Relaxed);
    // The trap comes after the store: Rip is the next instruction; the stack is the writer's.
    let mut frames = Vec::with_capacity(32);
    // SAFETY: a stack walk of this very thread from its own context (bounds from its TEB below).
    let (low, high) = unsafe { stack_bounds() };
    unwind_into(*ctx, low, high, &mut frames);
    frames.truncate(FRAMES);
    if let Some(map) = WRITERS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        *map.entry(frames).or_default() += 1;
    }
    EXCEPTION_CONTINUE_EXECUTION
}

/// This thread's stack limits from its TEB (NT_TIB: base at +8, limit at +0x10).
unsafe fn stack_bounds() -> (usize, usize) {
    let teb: *const usize;
    // SAFETY: gs:[0x30] is this thread's TEB self pointer on x64 Windows.
    unsafe { std::arch::asm!("mov {}, gs:[0x30]", out(reg) teb, options(nostack, readonly, preserves_flags)) };
    // SAFETY: the TEB of the running thread.
    unsafe { (teb.add(2).read(), teb.add(1).read()) }
}

fn watch(address: usize) {
    // SAFETY: a handler of ours, first in line, removed below.
    let handler = unsafe { AddVectoredExceptionHandler(1, Some(on_step)) };
    let armed = set_all(address, true);
    tracing::info!(address = format_args!("{address:#x}"), threads = armed, "writer watch armed on the fence wait's value (LEOX_WATCH_WRITER)");
    std::thread::sleep(std::time::Duration::from_secs(WATCH_SECONDS));
    ARMED.store(false, Relaxed);
    let cleared = set_all(address, false);
    let mut list: Vec<(Vec<u64>, u64)> = WRITERS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    list.sort_by(|a, b| b.1.cmp(&a.1));
    tracing::info!(
        hits = HITS.load(Relaxed),
        value_changes_seen = CHANGES.load(Relaxed),
        cleared,
        "writer watch done: CPU stores trapped in {WATCH_SECONDS} s, and changes of the value the fence wait saw (changes with no stores: the card writes it)"
    );
    for (frames, n) in list.iter().take(12) {
        let names: Vec<String> = frames.iter().map(|&f| locate(f as usize)).collect();
        tracing::info!("writer watch: {n} stores from {}", names.join(" < "));
    }
    // (Left installed would cost nothing; removed all the same.)
    std::thread::sleep(std::time::Duration::from_millis(200));
    // SAFETY: the handle from AddVectoredExceptionHandler above.
    unsafe { RemoveVectoredExceptionHandler(handler) };
}
