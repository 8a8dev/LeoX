//! 8A8 Part B (`LEOX_8A8=1`; off by default): windows of title memory as slots of large
//! reserved (tiled) buffers whose 64 KiB tiles map onto a home in the PC's memory that we own,
//! or onto the card's memory, chosen per tile by use, with the window's GPU address fixed
//! (see `Tools\8A8-DESIGN.md`, "Part B stage 1 — BUILD PLAN").
//!
//! Stage 1a: every tile maps onto its home. The home is a buffer placed in a custom heap of ours
//! (write-back, `MEMORY_POOL_L0`, mapped), the same kind of memory as the window copies made by
//! `Host::shared_buffer` today, and it is the window's CPU side: refreshes write it as they
//! write those. So a cold tile reads what a window in the PC's memory reads today.
//!
//! Stage 1b (`LEOX_8A8_MB`, the card's room for hot tiles, 1024 unless given; 0: stage 1a
//! alone): the tiles views ask for are counted each frame; a tile asked for in 2 of the last 4
//! frames moves to the card (its home copied into a tile of a pool of card heaps, then the
//! tile mapped there), and one not asked for in 32 frames goes home again (mapped back: no
//! copy, since shaders never write windows and the home is always current). Bytes the CPU
//! side takes into a tile that lies on the card (`Shadow::card_changed`, the hook copies with
//! a card side use) are copied up before the submission's lists. Copies, then mappings, on the
//! host's queue ahead of the lists: queue order is all the ordering there is.
//!
//! Each window has its own reserved buffer (one `UpdateTileMappings` call per window and heap; 124
//! calls cost 9.5 ms in all in run EA1), so the idle-window sweep (`shadow::let_go_idle`, which
//! lets a window go only when nothing else holds its buffer) works as for any copy. A first
//! version shared 4 GiB reserved buffers among windows: no window was ever let go, and the
//! user's city play grew 1,279 windows (5.7 GB of homes). Mappings wait for the next
//! submission and go out together ([`before_execute`]).
//!
//! Shaders never write windows (shadow.rs: "run 91: 0.0 MB compared in 0 ranges of windows"),
//! so nothing is read back from a slot.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

const TILE: u64 = 64 << 10;
/// One home or pool heap's bytes.
const HEAP: u64 = 64 << 20;
const HEAP_TILES: u64 = HEAP / TILE;

/// Whether windows go to slots (`LEOX_8A8=1`, read once).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LEOX_8A8").is_some_and(|v| v == "1");
        if on {
            tracing::info!(card_mb = card_room() >> 20, "8A8: windows of title memory are slots of reserved buffers, each 64 KiB tile at home or on the card by use (LEOX_8A8=1)");
        }
        on
    })
}

/// The card's room for hot tiles, bytes (`LEOX_8A8_MB`, 1024 unless given).
fn card_room() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| std::env::var("LEOX_8A8_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024)) << 20
}

/// What of the card's room for hot tiles is not taken yet, which the texture queue leaves free
/// (`resource.rs`, beside `shadow::card_room_kept`), so textures and hot tiles do not both fill
/// the card past its budget (a city play 2026-12-01: 7,290 of 7,208 MB in use).
pub(crate) fn room_kept() -> u64 {
    if !on() {
        return 0;
    }
    let unclaimed = card_room().saturating_sub(POOL_LIVE.load(Ordering::Relaxed) * HEAP);
    // `LEOX_8A8_LEAN_KEEP=1` (A/B-able): only two pool heaps (128 MB) ahead of what the pool
    // holds. The whole unclaimed room (1,024 MB less the pool) was kept from textures while the
    // pool held ~632 MB of hot tiles: a city play 2026-12-01 had textures popping black
    // ("the card's room was full" 269 times) with hundreds of MB kept for nothing.
    if crate::asked_for!("LEOX_8A8_LEAN_KEEP") {
        return unclaimed.min(2 * HEAP);
    }
    unclaimed
}

/// Pool heaps alive (read by the texture queue with no lock: [`room_kept`]).
static POOL_LIVE: AtomicU64 = AtomicU64::new(0);

/// Counters since the start.
pub(crate) static COUNTS: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];
mod at {
    pub(super) const MADE: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const GONE: usize = 2;
    pub(super) const CALLS: usize = 3;
    pub(super) const TILES: usize = 4;
    pub(super) const SPACES: usize = 5;
    pub(super) const HOMES: usize = 6;
    pub(super) const REFUSED: usize = 7;
    pub(super) const MAP_US: usize = 8;
    pub(super) const PROMOTED: usize = 9;
    pub(super) const DEMOTED: usize = 10;
    pub(super) const HOT: usize = 11;
    pub(super) const UPLOADS: usize = 12;
    pub(super) const UPLOAD_BYTES: usize = 13;
    pub(super) const POOLS: usize = 14;
    pub(super) const FULL: usize = 15;
    pub(super) const OVER: usize = 16;
    pub(super) const RELEASED: usize = 17;
}

fn add(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Ordering::Relaxed);
}

/// First-fit ranges of tiles.
struct Ranges(Vec<(u64, u64)>);

impl Ranges {
    fn new(tiles: u64) -> Ranges {
        Ranges(vec![(0, tiles)])
    }

    fn take(&mut self, n: u64) -> Option<u64> {
        let i = self.0.iter().position(|&(_, len)| len >= n)?;
        let (at, len) = self.0[i];
        if len == n {
            self.0.remove(i);
        } else {
            self.0[i] = (at + n, len - n);
        }
        Some(at)
    }

    fn give(&mut self, at: u64, n: u64) {
        let i = self.0.partition_point(|&(a, _)| a < at);
        self.0.insert(i, (at, n));
        if i + 1 < self.0.len() && self.0[i].0 + self.0[i].1 == self.0[i + 1].0 {
            self.0[i].1 += self.0[i + 1].1;
            self.0.remove(i + 1);
        }
        if i > 0 && self.0[i - 1].0 + self.0[i - 1].1 == self.0[i].0 {
            self.0[i - 1].1 += self.0[i].1;
            self.0.remove(i);
        }
    }
}


/// A heap of ours with one buffer over all of it: a home heap (PC memory, mapped) or a pool
/// heap (card memory).
struct Heap {
    heap: ID3D12Heap,
    buffer: ID3D12Resource,
    data: *mut u8,
    free: Ranges,
}

/// A slot's tiles, by the frame.
struct Tiles {
    /// The window's own reserved buffer, not owned (the window's `Shadow` owns it and gives the
    /// lease back first: `Shadow::drop`).
    res: usize,
    home: usize,
    t: u64,
    n: u64,
    /// Asked for since the last frame's look, a bit a tile (set by recording threads).
    asked: Arc<Vec<AtomicU64>>,
    /// The last 32 frames' asks, a bit a frame (bit 0 the latest), per tile.
    history: Vec<u32>,
    /// Pool tile (global index: heap * HEAP_TILES + tile) of a tile on the card.
    hot: Vec<Option<u32>>,
    /// The same, a bit a tile, read with no lock by [`Lease::changed`].
    hot_bits: Arc<Vec<AtomicU64>>,
}

fn set_bit(bits: &[AtomicU64], i: usize, on: bool) {
    if on {
        bits[i / 64].fetch_or(1 << (i % 64), Ordering::Relaxed);
    } else {
        bits[i / 64].fetch_and(!(1 << (i % 64)), Ordering::Relaxed);
    }
}

/// Bytes of hot tiles the CPU side took since the last submission: (slot, from, to) in the
/// window's bytes. Apart from the state, so refreshes of cold tiles take no lock at all.
static WRITTEN: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());

/// A mapping waiting for the next submission: `n` tiles of space `space` from tile `x` onto
/// tiles of heap `heap` (home or pool, `pool`) from tile `t`.
struct Pending {
    id: u64,
    x: u32,
    pool: bool,
    heap: usize,
    t: u32,
    n: u32,
}

#[derive(Default)]
struct State {
    homes: Vec<Heap>,
    pools: Vec<Option<Heap>>,
    /// Tiles in use of each pool heap.
    pool_used: Vec<u32>,
    pool_free: Vec<u32>,
    /// Pool heaps let go, kept until the host's fence reaches the value.
    dying: Vec<(Heap, u64)>,
    slots: HashMap<u64, Tiles>,
    pending: Vec<Pending>,
    frame: u64,
    /// No tile is brought to the card before this frame (after a relief).
    calm_until: u64,
    /// Tiles on the card now.
    hot_now: u64,
    lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
    next_id: u64,
}

// SAFETY: the COM objects are free-threaded; `data` points into mapped heaps of ours that live
// as long as the state.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A window's slot: the reserved buffer it lies in, its GPU address, its byte offset in that
/// buffer, and its home's CPU pointer. Dropping the lease gives the slot back.
pub(crate) struct Slot {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    pub(crate) offset: u64,
    pub(crate) data: *mut u8,
    pub(crate) lease: Lease,
}

/// What a slot holds, given back when the window goes (after every list that used it: the
/// window's `Shadow` is kept by them).
pub(crate) struct Lease {
    id: u64,
    asked: Arc<Vec<AtomicU64>>,
    hot_bits: Arc<Vec<AtomicU64>>,
    n: u64,
}

impl Lease {
    /// Views asked for the window's bytes `[from, to)` (relative to its start).
    pub(crate) fn asked(&self, from: u64, to: u64) {
        let to = to.min(self.n * TILE);
        if from >= to {
            return;
        }
        for tile in from / TILE..to.div_ceil(TILE) {
            let (w, b) = ((tile / 64) as usize, tile % 64);
            if let Some(word) = self.asked.get(w)
                && word.load(Ordering::Relaxed) & (1 << b) == 0
            {
                word.fetch_or(1 << b, Ordering::Relaxed);
            }
        }
    }

    /// The CPU side took bytes `[from, to)` of the window (relative to its start): a tile of them
    /// on the card gets them before the next submission's lists.
    pub(crate) fn changed(&self, from: u64, to: u64) {
        if card_room() == 0 || from >= to {
            return;
        }
        let hot = (from / TILE..to.div_ceil(TILE).min(self.n)).any(|t| {
            self.hot_bits[(t / 64) as usize].load(Ordering::Relaxed) >> (t % 64) & 1 != 0
        });
        if hot {
            WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).push((self.id, from, to));
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut g = state();
        if let Some(s) = g.as_mut()
            && let Some(slot) = s.slots.remove(&self.id)
        {
            s.pending.retain(|p| p.id != self.id);
            for p in slot.hot.iter().flatten() {
                s.pool_free.push(*p);
                if let Some(u) = s.pool_used.get_mut((u64::from(*p) / HEAP_TILES) as usize) {
                    *u -= 1;
                }
                s.hot_now -= 1;
            }
            if let Some(home) = s.homes.get_mut(slot.home) {
                home.free.give(slot.t, slot.n);
            }
        }
        add(at::GONE, 1);
    }
}

fn buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn new_window_buffer(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a reserved buffer.
    let made = unsafe { device.CreateReservedResource(&buffer_desc(bytes), D3D12_RESOURCE_STATE_COMMON, None, &mut res) };
    if let Err(e) = made {
        tracing::warn!(error = %e, "8A8: a reserved buffer for windows was refused");
        return None;
    }
    let res = res?;
    crate::host::name(&res, || "8A8 window".to_string());
    add(at::SPACES, 1);
    Some(res)
}

/// A heap of ours: `home` in the PC's memory (mapped), else in the card's.
fn new_heap(device: &ID3D12Device, home: bool) -> Option<Heap> {
    let properties = if home {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    } else {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
    };
    let desc = D3D12_HEAP_DESC { SizeInBytes: HEAP, Properties: properties, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation of a heap.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        tracing::warn!(error = %e, home, "8A8: a heap was refused");
        return None;
    }
    let heap = heap?;
    let mut buffer: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: a buffer over all of a heap of ours, mapped for the CPU when it is a home.
    let made = unsafe {
        device.CreatePlacedResource(&heap, 0, &buffer_desc(HEAP), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer).and_then(|()| {
            let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
            if home { b.Map(0, None, Some(&mut data)) } else { Ok(()) }
        })
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, home, "8A8: a heap's buffer was refused");
        return None;
    }
    let buffer = buffer?;
    crate::host::name(&buffer, || if home { "8A8 window homes" } else { "8A8 hot tiles" }.to_string());
    add(if home { at::HOMES } else { at::POOLS }, 1);
    Some(Heap { heap, buffer, data: data.cast(), free: Ranges::new(HEAP_TILES) })
}

/// A slot for a window of `len` bytes, or `None` (the caller makes a copy as before).
pub(crate) fn window(device: &ID3D12Device, len: u64) -> Option<Slot> {
    let n = len.max(1).div_ceil(TILE);
    if n > HEAP_TILES {
        add(at::REFUSED, 1);
        return None;
    }
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    let Some(res) = new_window_buffer(device, n * TILE) else {
        add(at::REFUSED, 1);
        return None;
    };
    let (home, t) = match s.homes.iter_mut().enumerate().find_map(|(i, h)| h.free.take(n).map(|t| (i, t))) {
        Some(found) => found,
        None => match new_heap(device, true) {
            Some(mut h) => {
                let t = h.free.take(n)?;
                s.homes.push(h);
                (s.homes.len() - 1, t)
            }
            None => {
                add(at::REFUSED, 1);
                return None;
            }
        },
    };
    s.next_id += 1;
    let id = s.next_id;
    s.pending.push(Pending { id, x: 0, pool: false, heap: home, t: t as u32, n: n as u32 });
    let asked: Arc<Vec<AtomicU64>> = Arc::new((0..n.div_ceil(64)).map(|_| AtomicU64::new(0)).collect());
    let hot_bits: Arc<Vec<AtomicU64>> = Arc::new((0..n.div_ceil(64)).map(|_| AtomicU64::new(0)).collect());
    s.slots.insert(
        id,
        Tiles { res: res.as_raw() as usize, home, t, n, asked: asked.clone(), history: vec![0; n as usize], hot: vec![None; n as usize], hot_bits: hot_bits.clone() },
    );
    // SAFETY: a live buffer.
    let gpu = unsafe { res.GetGPUVirtualAddress() };
    add(at::MADE, 1);
    add(at::BYTES, n * TILE);
    Some(Slot {
        buffer: res,
        gpu,
        offset: 0,
        // SAFETY: inside the mapped home heap (t + n tiles <= HEAP_TILES).
        data: unsafe { s.homes[home].data.add((t * TILE) as usize) },
        lease: Lease { id, asked, hot_bits, n },
    })
}

impl State {
    /// A free pool tile, making a pool heap while the card's room allows: under
    /// `LEOX_8A8_MB` and, as windows' card copies do (`shadow::window_room_for`), while a
    /// fifth of the card's budget would stay free. `card`: the card's [budget, in use, ...].
    fn pool_tile(&mut self, device: &ID3D12Device, card: Option<[u64; 4]>) -> Option<u32> {
        if let Some(p) = self.pool_free.pop() {
            self.pool_used[(u64::from(p) / HEAP_TILES) as usize] += 1;
            return Some(p);
        }
        let live = self.pools.iter().flatten().count() as u64;
        if (live + 1) * HEAP > card_room() {
            return None;
        }
        if let Some([budget, used, ..]) = card
            && used + HEAP > budget / 100 * 94
        {
            return None;
        }
        let h = new_heap(device, false)?;
        POOL_LIVE.fetch_add(1, Ordering::Relaxed);
        let index = match self.pools.iter().position(Option::is_none) {
            Some(i) => {
                self.pools[i] = Some(h);
                self.pool_used[i] = 0;
                i
            }
            None => {
                self.pools.push(Some(h));
                self.pool_used.push(0);
                self.pools.len() - 1
            }
        };
        let base = (index as u64 * HEAP_TILES) as u32;
        // Handed out from the top, so the heap's first tiles go first.
        self.pool_free.extend((1..HEAP_TILES as u32).rev().map(|i| base + i));
        self.pool_used[index] += 1;
        Some(base)
    }

    /// Tile `i` of slot `id` sent home: mapped back onto its home (no copy: the home is current).
    fn demote(&mut self, id: u64, i: usize) {
        let Some(slot) = self.slots.get_mut(&id) else { return };
        if let Some(p) = slot.hot[i].take() {
            set_bit(&slot.hot_bits, i, false);
            self.hot_now -= 1;
            self.pending.push(Pending { id, x: i as u32, pool: false, heap: slot.home, t: (slot.t + i as u64) as u32, n: 1 });
            self.pool_free.push(p);
            self.pool_used[(u64::from(p) / HEAP_TILES) as usize] -= 1;
            add(at::DEMOTED, 1);
        }
    }

    /// Once a frame: the tiles' asks rolled into their history, tiles not asked for in 32 frames
    /// sent home, and tiles asked for in 2 of the last 4 frames brought to the card while there
    /// is room. When the card is past nine tenths of its budget, the least asked-for tiles go
    /// home too until it is back at 85%, and pool heaps left empty are let go once the lists
    /// before `retire_at` have run. Returns the copies to make (pool tile, home heap, home tile).
    fn look(&mut self, device: &ID3D12Device, card: Option<[u64; 4]>, retire_at: u64) -> Vec<(u32, usize, u64)> {
        let mut promote = Vec::new();
        let mut demote = Vec::new();
        for (&id, slot) in self.slots.iter_mut() {
            for i in 0..slot.n as usize {
                let asked = slot.asked[i / 64].load(Ordering::Relaxed) >> (i % 64) & 1;
                slot.history[i] = slot.history[i] << 1 | asked as u32;
                match slot.hot[i] {
                    Some(_) if slot.history[i] == 0 => demote.push((id, i)),
                    None if (slot.history[i] & 0xf).count_ones() >= 2 => promote.push((id, i)),
                    _ => {}
                }
            }
            for word in slot.asked.iter() {
                word.store(0, Ordering::Relaxed);
            }
        }
        for (id, i) in demote {
            self.demote(id, i);
        }
        // Over nine tenths of the card's budget: the least asked-for hot tiles go home until
        // 85% would be in use, and empty pool heaps are let go.
        // (The texture queue fills the card to its line, 90% of this card's budget, leaving the
        // pool's room: relief at 95% and back to 92%, with no promotion for 120 frames after, so
        // the two do not chase each other: EC1 at 90% sent 240k tiles home and back.)
        let mut over = self.frame < self.calm_until;
        if let Some([budget, used, ..]) = card
            && used > budget / 100 * 95
        {
            over = true;
            self.calm_until = self.frame + 120;
            add(at::OVER, 1);
            let want = (used - budget / 100 * 92).div_ceil(TILE) as usize;
            let mut hot: Vec<(u32, u64, usize)> = self
                .slots
                .iter()
                .flat_map(|(&id, s)| (0..s.n as usize).filter(|&i| s.hot[i].is_some()).map(move |i| (s.history[i].count_ones(), id, i)))
                .collect();
            hot.sort_unstable();
            for &(_, id, i) in hot.iter().take(want) {
                self.demote(id, i);
            }
            for h in 0..self.pools.len() {
                if self.pool_used[h] == 0
                    && let Some(heap) = self.pools[h].take()
                {
                    let (lo, hi) = ((h as u64 * HEAP_TILES) as u32, ((h as u64 + 1) * HEAP_TILES) as u32);
                    self.pool_free.retain(|&p| p < lo || p >= hi);
                    self.dying.push((heap, retire_at));
                    POOL_LIVE.fetch_sub(1, Ordering::Relaxed);
                    add(at::RELEASED, 1);
                }
            }
        }
        let mut copies = Vec::new();
        for (id, i) in promote {
            if over {
                break;
            }
            let Some(p) = self.pool_tile(device, card) else {
                add(at::FULL, 1);
                break;
            };
            let Some(slot) = self.slots.get_mut(&id) else {
                self.pool_free.push(p);
                self.pool_used[(u64::from(p) / HEAP_TILES) as usize] -= 1;
                continue;
            };
            slot.hot[i] = Some(p);
            set_bit(&slot.hot_bits, i, true);
            self.hot_now += 1;
            self.pending.push(Pending {
                id,
                x: i as u32,
                pool: true,
                heap: (u64::from(p) / HEAP_TILES) as usize,
                t: (u64::from(p) % HEAP_TILES) as u32,
                n: 1,
            });
            copies.push((p, slot.home, slot.t + i as u64));
            add(at::PROMOTED, 1);
        }
        copies
    }

    /// A list of ours, free again (its submission has finished), or a new one.
    fn list(&mut self, device: &ID3D12Device, fence: &ID3D12Fence) -> Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
        // SAFETY: a plain query.
        let done = unsafe { fence.GetCompletedValue() };
        if let Some(i) = self.lists.iter().position(|l| l.2 <= done) {
            let (alloc, list, _) = self.lists.swap_remove(i);
            // SAFETY: the list's last run has finished.
            unsafe {
                alloc.Reset().ok()?;
                list.Reset(&alloc, None).ok()?;
            }
            return Some((alloc, list));
        }
        // SAFETY: plain creation.
        unsafe {
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).ok()?;
            Some((alloc, list))
        }
    }

    fn flush_maps(&mut self, queue: &ID3D12CommandQueue) {
        if self.pending.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending);
        pending.sort_by_key(|p| (p.id, p.pool, p.heap, p.x));
        let mut i = 0;
        while i < pending.len() {
            let (id, pool, heap) = (pending[i].id, pending[i].pool, pending[i].heap);
            let mut j = i;
            while j < pending.len() && (pending[j].id, pending[j].pool, pending[j].heap) == (id, pool, heap) {
                j += 1;
            }
            let group = &pending[i..j];
            i = j;
            let target = if pool { self.pools.get(heap).and_then(Option::as_ref) } else { self.homes.get(heap) };
            let (Some(raw), Some(h)) = (self.slots.get(&id).map(|s| s.res as *mut std::ffi::c_void), target) else { continue };
            // SAFETY: the window's buffer lives while its slot does (`Shadow::drop` gives the
            // lease back before the buffer goes), and the state's lock is held.
            let Some(res) = (unsafe { ID3D12Resource::from_raw_borrowed(&raw) }) else { continue };
            let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> =
                group.iter().map(|p| D3D12_TILED_RESOURCE_COORDINATE { X: p.x, Y: 0, Z: 0, Subresource: 0 }).collect();
            let sizes: Vec<D3D12_TILE_REGION_SIZE> =
                group.iter().map(|p| D3D12_TILE_REGION_SIZE { NumTiles: p.n, UseBox: false.into(), Width: 0, Height: 0, Depth: 0 }).collect();
            let flags: Vec<D3D12_TILE_RANGE_FLAGS> = group.iter().map(|_| D3D12_TILE_RANGE_FLAG_NONE).collect();
            let starts: Vec<u32> = group.iter().map(|p| p.t).collect();
            let counts: Vec<u32> = group.iter().map(|p| p.n).collect();
            // SAFETY: a live reserved buffer and heap of ours; arrays of the lengths given that
            // live through the call.
            unsafe {
                queue.UpdateTileMappings(
                    res,
                    coords.len() as u32,
                    Some(coords.as_ptr()),
                    Some(sizes.as_ptr()),
                    &h.heap,
                    flags.len() as u32,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            add(at::CALLS, 1);
            add(at::TILES, counts.iter().map(|&c| u64::from(c)).sum());
        }
    }
}

/// Before a submission's lists, on `queue`: once a frame the tiles' look (stage 1b), then the
/// copies to the card (tiles brought there, and the bytes the CPU side took into tiles that
/// are there), then every waiting mapping. `fence` and `submitted`: the host's, for when our
/// copy list may run again.
pub(crate) fn before_execute(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, submitted: u64) {
    if !on() {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    let Some(device) = crate::host::host().map(|h| h.device().clone()) else { return };
    let started = std::time::Instant::now();
    let mut copies: Vec<(u32, usize, u64, u64, u64)> = Vec::new(); // pool tile, home heap, home byte, offset in tile, bytes
    if card_room() > 0 {
        let frame = crate::frames_begun();
        if frame != s.frame {
            s.frame = frame;
            let card = crate::host::host().and_then(|h| h.video_memory());
            for (p, home, t) in s.look(&device, card, submitted + 1) {
                copies.push((p, home, t * TILE, 0, TILE));
            }
        }
        let written = std::mem::take(&mut *WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        for (id, from, to) in written {
            let Some(slot) = s.slots.get(&id) else { continue };
            let mut at = from;
            while at < to.min(slot.n * TILE) {
                let tile = at / TILE;
                let end = ((tile + 1) * TILE).min(to);
                if let Some(p) = slot.hot[tile as usize] {
                    copies.push((p, slot.home, (slot.t + tile) * TILE + at % TILE, at % TILE, end - at));
                    add(at::UPLOADS, 1);
                    add(at::UPLOAD_BYTES, end - at);
                }
                at = end;
            }
        }
        COUNTS[at::HOT].store(s.hot_now, Ordering::Relaxed);
    }
    if !copies.is_empty()
        && let Some((alloc, list)) = s.list(&device, fence)
    {
        for &(p, home, home_byte, offset, bytes) in &copies {
            let (Some(pool), Some(h)) = (s.pools.get((u64::from(p) / HEAP_TILES) as usize).and_then(Option::as_ref), s.homes.get(home)) else { continue };
            // SAFETY: buffers of ours, ranges inside them.
            unsafe {
                list.CopyBufferRegion(&pool.buffer, (u64::from(p) % HEAP_TILES) * TILE + offset, &h.buffer, home_byte, bytes);
            }
        }
        // SAFETY: a list of ours, recorded above.
        unsafe {
            if list.Close().is_ok() {
                queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            }
        }
        // Free again once the submission after it has finished (conservative).
        s.lists.push((alloc, list, submitted + 1));
    }
    s.flush_maps(queue);
    if !s.dying.is_empty() {
        // SAFETY: a plain query.
        let done = unsafe { fence.GetCompletedValue() };
        s.dying.retain(|(_, at)| *at > done);
    }
    add(at::MAP_US, started.elapsed().as_micros() as u64);
}

/// The once-a-line report.
pub(crate) fn log() {
    if !on() {
        return;
    }
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    tracing::info!(
        "8A8 windows since the start: {} slots made ({} MB), {} let go, {} refused; {} mapping calls, {} tiles mapped, {:.1} ms in our steps; {} reserved buffers, {} home heaps ({} MB); \
         hot tiles now {} ({} MB of {} MB), {} brought to the card, {} sent home, {} times the card's room was full; {} uploads into hot tiles ({} MB); {} looks over 95% of the card budget, {} pool heaps let go",
        c[at::MADE],
        c[at::BYTES] >> 20,
        c[at::GONE],
        c[at::REFUSED],
        c[at::CALLS],
        c[at::TILES],
        c[at::MAP_US] as f64 / 1000.0,
        c[at::SPACES],
        c[at::HOMES],
        (c[at::HOMES] * HEAP) >> 20,
        c[at::HOT],
        (c[at::HOT] * TILE) >> 20,
        card_room() >> 20,
        c[at::PROMOTED],
        c[at::DEMOTED],
        c[at::FULL],
        c[at::UPLOADS],
        c[at::UPLOAD_BYTES] >> 20,
        c[at::OVER],
        c[at::RELEASED],
    );
}

// ---------------------------------------------------------------------------------------------
// 8A8 for our OWN tables: a table the CPU writes in upload memory (PC memory) and the title's
// translated shaders read, kept also on the card, its pages the CPU wrote copied up before each
// submission's lists. First user: the view heap's element-stride table (`LEOX_STRIDES_CARD`,
// A/B-able: lists bind the card copy only while it is on). On cards with resizable BAR the forks
// keep that table in CPU-visible card memory; this card has no BAR beyond 256 MiB, so it was read
// over the bus by every shader that picks a view by a computed index (2,944 binds a frame).

/// A table of ours on the card, beside its upload-memory original.
pub(crate) struct CardTable {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    upload: ID3D12Resource,
    /// A bit per 4 KiB page the CPU wrote since the last copy.
    dirty: Box<[AtomicU64]>,
    pages: u64,
}

// SAFETY: free-threaded COM objects and atomics.
unsafe impl Send for CardTable {}
unsafe impl Sync for CardTable {}

impl CardTable {
    /// The CPU wrote the table's byte `at`.
    #[inline]
    pub(crate) fn wrote(&self, at: u64) {
        let page = at >> 12;
        if page < self.pages {
            let (w, b) = ((page / 64) as usize, page % 64);
            if self.dirty[w].load(Ordering::Relaxed) >> b & 1 == 0 {
                self.dirty[w].fetch_or(1 << b, Ordering::Relaxed);
            }
        }
    }
}

static TABLES: Mutex<Vec<std::sync::Weak<CardTable>>> = Mutex::new(Vec::new());

/// Our lists for the tables' copies, each with the host fence value after which it may be reset
/// and the tables it copied (kept alive until then).
#[allow(clippy::type_complexity)]
static TABLE_LISTS: Mutex<Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64, Vec<Arc<CardTable>>)>> = Mutex::new(Vec::new());

/// Whether lists bind the strides table's card copy (`LEOX_STRIDES_CARD=1`, A/B-able).
pub(crate) fn strides_card_on() -> bool {
    crate::asked_for!("LEOX_STRIDES_CARD")
}

/// Whether to make card copies of strides tables at all: the switch is given or `LEOX_AB`
/// names it.
pub(crate) fn strides_card_made() -> bool {
    static MADE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MADE.get_or_init(|| {
        std::env::var_os("LEOX_STRIDES_CARD").is_some()
            || std::env::var("LEOX_AB").is_ok_and(|v| v.split(',').any(|n| n.trim() == "LEOX_STRIDES_CARD"))
    })
}

/// A card copy of `upload` (`bytes` long), every page to be copied before its first use.
pub(crate) fn card_table(host: &crate::host::Host, upload: &ID3D12Resource, bytes: u64) -> Option<Arc<CardTable>> {
    let buffer = host.uav_buffer(bytes)?;
    crate::host::name(&buffer, || "element strides by view heap slot, on the card (8A8)".to_owned());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let pages = bytes.div_ceil(4096);
    let dirty: Box<[AtomicU64]> = (0..pages.div_ceil(64)).map(|_| AtomicU64::new(u64::MAX)).collect();
    let table = Arc::new(CardTable { buffer, gpu, upload: upload.clone(), dirty, pages });
    TABLES.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&table));
    tracing::info!(bytes, "8A8: a table of ours gets a card copy (LEOX_STRIDES_CARD)");
    Some(table)
}

/// Copies used, pages copied, since the start.
pub(crate) static TABLE_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Before a submission's lists, on `queue`: each table's pages the CPU wrote copied to its card
/// copy, in one list of ours. `fence`/`submitted`: the host's, for when the list may run again.
pub(crate) fn tables_before_execute(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, submitted: u64) {
    if !strides_card_made() {
        return;
    }
    let live: Vec<Arc<CardTable>> = {
        let mut t = TABLES.lock().unwrap_or_else(|e| e.into_inner());
        t.retain(|w| w.strong_count() > 0);
        t.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    let mut runs: Vec<(Arc<CardTable>, u64, u64)> = Vec::new();
    for table in &live {
        let mut page = 0;
        while page < table.pages {
            let w = (page / 64) as usize;
            let word = table.dirty[w].swap(0, Ordering::Relaxed);
            for b in 0..64u64 {
                if word >> b & 1 != 0 && page + b < table.pages {
                    let p = page + b;
                    match runs.last_mut() {
                        Some((t, from, to)) if Arc::ptr_eq(t, table) && *to == p => *to = p + 1,
                        _ => runs.push((table.clone(), p, p + 1)),
                    }
                }
            }
            page += 64;
        }
    }
    if runs.is_empty() {
        return;
    }
    let Some(device) = crate::host::host().map(|h| h.device().clone()) else { return };
    let mut lists = TABLE_LISTS.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: a plain query.
    let done = unsafe { fence.GetCompletedValue() };
    let reused = lists.iter().position(|l| l.2 <= done).map(|i| lists.swap_remove(i));
    let (alloc, list) = match reused {
        // SAFETY: the list's last run has finished.
        Some((alloc, list, _, _)) if unsafe { alloc.Reset().is_ok() && list.Reset(&alloc, None).is_ok() } => (alloc, list),
        _ => {
            // SAFETY: plain creation.
            let made = unsafe {
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).and_then(|alloc: ID3D12CommandAllocator| {
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map(|list: ID3D12GraphicsCommandList| (alloc, list))
                })
            };
            let Ok(made) = made else { return };
            made
        }
    };
    let mut held = Vec::new();
    for (table, from, to) in &runs {
        let (at, bytes) = (from * 4096, (to - from) * 4096);
        // SAFETY: buffers of ours, ranges inside them (the last page may run past the table's
        // bytes only if the table is not a whole number of pages: it is).
        unsafe { list.CopyBufferRegion(&table.buffer, at, &table.upload, at, bytes) };
        TABLE_COUNTS[1].fetch_add(to - from, Ordering::Relaxed);
        if !held.iter().any(|h: &Arc<CardTable>| Arc::ptr_eq(h, table)) {
            held.push(table.clone());
        }
    }
    // SAFETY: a list of ours, recorded above.
    unsafe {
        if list.Close().is_ok() {
            queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        }
    }
    TABLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    lists.push((alloc, list, submitted + 1, held));
}
