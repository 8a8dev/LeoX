//! `LEOX_UPLOAD_COPY_QUEUE` (off by default): a submission's sends (the
//! copy commands of `send::Own`) go to a copy queue of their own instead of the
//! drawing queue; the drawing queue waits for them before the list that
//! hashes and scatters them.
//!
//! - `1`: the copies also wait for everything sent to the drawing queue before
//!   them (the same order as on one queue: exact). What it can win is the copy
//!   engine doing the ~580 runs a frame faster than the drawing engine.
//! - `2` (a ceiling, test only): no wait for the drawing queue: the copies
//!   overlap the submissions before them. Those may still read the bytes
//!   being replaced (send.rs's header), so the picture may be wrong.
//!
//! 2026-11-30: built to be measured; the reasoning said `1` is serial.

use super::*;
use std::sync::atomic::AtomicU64;

pub(super) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| std::env::var("LEOX_UPLOAD_COPY_QUEUE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

const SLOTS: usize = 16;

struct Ring {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    direct_fence: ID3D12Fence,
    value: u64,
    direct_value: u64,
    slots: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
    next: usize,
}

// SAFETY: D3D12 objects are free-threaded; the ring is only used under its lock.
unsafe impl Send for Ring {}

static RING: Mutex<Option<Ring>> = Mutex::new(None);

/// Sends since the start, sends that fell back to the drawing queue.
pub(super) static STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) struct Open {
    guard: std::sync::MutexGuard<'static, Option<Ring>>,
    slot: usize,
}

impl Open {
    pub(super) fn list(&self) -> &ID3D12GraphicsCommandList {
        &self.guard.as_ref().expect("an open ring").slots[self.slot].1
    }
}

fn make(device: &ID3D12Device) -> windows::core::Result<Ring> {
    // SAFETY: plain object creation.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
            ..Default::default()
        })?;
        let mut slots = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            slots.push((allocator, list, 0));
        }
        Ok(Ring {
            queue,
            fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
            direct_fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
            value: 0,
            direct_value: 0,
            slots,
            next: 0,
        })
    }
}

/// An open copy list for one submission's sends, or `None` (off, or no copy
/// queue: the sends stay on the drawing queue).
pub(super) fn open(device: &ID3D12Device) -> Option<Open> {
    if mode() == 0 {
        return None;
    }
    let mut guard = RING.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        match make(device) {
            Ok(ring) => {
                tracing::info!(mode = mode(), "sends on a copy queue of their own (LEOX_UPLOAD_COPY_QUEUE)");
                *guard = Some(ring);
            }
            Err(e) => {
                tracing::warn!(error = %e, "no copy queue for the sends");
                STATS[1].fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }
    }
    let ring = guard.as_mut()?;
    let slot = ring.next;
    ring.next = (ring.next + 1) % SLOTS;
    let (allocator, list, last) = &ring.slots[slot];
    // SAFETY: the slot's last run is waited for before its allocator is reset.
    let ok = unsafe {
        (|| -> windows::core::Result<()> {
            if ring.fence.GetCompletedValue() < *last {
                ring.fence.SetEventOnCompletion(*last, HANDLE::default())?;
            }
            allocator.Reset()?;
            list.Reset(allocator, None)
        })()
    };
    if ok.is_err() {
        STATS[1].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    Some(Open { guard, slot })
}

/// Sends the copies: (mode 1) behind everything on `direct` so far; then
/// `direct` waits for them. Called before the drawing queue's list that
/// reads them is executed.
///
/// # Safety
/// `direct` is the drawing queue; the list holds only copy commands.
pub(super) unsafe fn send(mut open: Open, direct: &ID3D12CommandQueue) -> windows::core::Result<()> {
    let slot = open.slot;
    let ring = open.guard.as_mut().expect("an open ring");
    // SAFETY: the caller's; our own objects.
    unsafe {
        let list = &ring.slots[slot].1;
        list.Close()?;
        if mode() == 1 {
            ring.direct_value += 1;
            direct.Signal(&ring.direct_fence, ring.direct_value)?;
            ring.queue.Wait(&ring.direct_fence, ring.direct_value)?;
        }
        ring.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        ring.value += 1;
        ring.queue.Signal(&ring.fence, ring.value)?;
        ring.slots[slot].2 = ring.value;
        direct.Wait(&ring.fence, ring.value)?;
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    Ok(())
}
