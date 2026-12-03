//! Card time per pass and per pipeline using D3D12 timestamp queries.
//!
//! `LEOX_CARD_METER=1` switches it on (off by default).
//! `LEOX_CARD_METER_PIPELINES=1` adds per-pipeline timestamps and draw/dispatch counts (off by default).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

const PAIRS: u32 = 65_536;
const COPY_PAIRS: u32 = 2048;
const AFTER: std::time::Duration = std::time::Duration::from_secs(2);
const REPORT_FRAMES: u64 = 120;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    Lists = 0,
    Upload = 1,
    Hash = 2,
    Compare = 3,
    CardSteps = 4,
    CopyBack = 5,
    CopyBackCopyQ = 6,
    TextureUpload = 7,
    Twin = 8,
    Prelude = 9,
    Dlss = 10,
    Present = 11,
    Pipeline = 12,
    /// The title's lists made for its compute queues (list type 2): its own
    /// work, as `Lists`, counted apart to size a host compute queue.
    ComputeLists = 13,
}

impl Kind {
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            1 => Kind::Upload,
            2 => Kind::Hash,
            3 => Kind::Compare,
            4 => Kind::CardSteps,
            5 => Kind::CopyBack,
            6 => Kind::CopyBackCopyQ,
            7 => Kind::TextureUpload,
            8 => Kind::Twin,
            9 => Kind::Prelude,
            10 => Kind::Dlss,
            11 => Kind::Present,
            12 => Kind::Pipeline,
            13 => Kind::ComputeLists,
            _ => Kind::Lists,
        }
    }
}

/// A started timestamp pair; `u32::MAX` when off or full.
#[derive(Clone, Copy)]
pub(crate) struct Span(u32);

impl Span {
    pub(crate) const NONE: Self = Self(u32::MAX);

    pub(crate) fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    pub(crate) fn raw(self) -> u32 {
        self.0
    }
}

/// Per-pair draw/dispatch op counter for active pipeline spans.
static OPS: [AtomicU32; PAIRS as usize] = [const { AtomicU32::new(0) }; PAIRS as usize];

static KIND_US: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
static KIND_N: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

struct CopyMeter {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    mapped: usize,
    frequency: u64,
    next: u32,
    free: VecDeque<u32>,
    pending: VecDeque<(u32, std::time::Instant)>,
    seen: Vec<(u64, u64)>,
}

// SAFETY: host COM objects (free-threaded) and a persistently mapped buffer guarded by `METER`.
unsafe impl Send for CopyMeter {}

struct Meter {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    mapped: usize,
    frequency: u64,
    next: u32,
    free: VecDeque<u32>,
    pending: VecDeque<(u32, Kind, std::time::Instant)>,
    names: BTreeMap<u32, String>,
    by_name: BTreeMap<String, (u64, u64)>,
    /// `(bindings, ops, us)`
    by_pipeline: BTreeMap<String, (u64, u64, u64)>,
    frames: u64,
    window_us: [u64; 14],
    window_n: [u64; 14],
    seen: Vec<(u64, u64)>,
    copy: Option<Option<CopyMeter>>,
}

// SAFETY: host objects (free-threaded) and persistently mapped buffers guarded by `METER`.
unsafe impl Send for Meter {}

static METER: Mutex<Option<Option<Meter>>> = Mutex::new(None);

/// Whether GPU pass timing is enabled (`LEOX_CARD_METER=1`, off by default).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEOX_CARD_METER").is_some_and(|v| v == "1"))
}

/// Whether per-pipeline GPU timing is enabled (`LEOX_CARD_METER_PIPELINES=1`, off by default).
pub(crate) fn pipelines() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on() && *ON.get_or_init(|| std::env::var_os("LEOX_CARD_METER_PIPELINES").is_some_and(|v| v == "1"))
}

fn alloc_pair(next: &mut u32, free: &mut VecDeque<u32>, limit: u32) -> Option<u32> {
    if let Some(p) = free.pop_front() {
        return Some(p);
    }
    if *next < limit {
        let p = *next;
        *next += 1;
        return Some(p);
    }
    None
}

fn make_copy_meter(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Option<CopyMeter> {
    let mut opts3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
    // SAFETY: valid device feature query.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS3,
                (&raw mut opts3).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() as u32,
            )
            .ok()?;
    }
    if !opts3.CopyQueueTimestampQueriesSupported.as_bool() {
        tracing::info!("cardmeter: copy queue timestamp queries not supported; async copy queue fetch untimed");
        return None;
    }
    // SAFETY: copy queue supports timestamp frequency.
    let frequency = unsafe { queue.GetTimestampFrequency() }.ok()?;
    if frequency == 0 {
        return None;
    }
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(COPY_PAIRS) * 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // SAFETY: plain object creation.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
                    Count: COPY_PAIRS * 2,
                    NodeMask: 0,
                },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        let (heap, back) = (heap?, back?);
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped)).ok()?;
        if mapped.is_null() {
            return None;
        }
        Some(CopyMeter {
            heap,
            back,
            mapped: mapped as usize,
            frequency,
            next: 0,
            free: VecDeque::new(),
            pending: VecDeque::new(),
            seen: vec![(0, 0); COPY_PAIRS as usize],
        })
    }
}

fn make() -> Option<Meter> {
    let host = crate::host::host()?;
    let device = host.device();
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(PAIRS) * 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // SAFETY: plain object creation; persistently mapped until exit.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: PAIRS * 2, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        let (heap, back) = (heap?, back?);
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped)).ok()?;
        let frequency = host.timestamp_frequency();
        if mapped.is_null() || frequency == 0 {
            return None;
        }
        tracing::info!(
            pipelines = pipelines(),
            "cardmeter enabled: GPU timestamps per pass (LEOX_CARD_METER=1)"
        );
        Some(Meter {
            heap,
            back,
            mapped: mapped as usize,
            frequency,
            next: 0,
            free: VecDeque::new(),
            pending: VecDeque::new(),
            names: BTreeMap::new(),
            by_name: BTreeMap::new(),
            by_pipeline: BTreeMap::new(),
            frames: 0,
            window_us: [0; 14],
            window_n: [0; 14],
            seen: vec![(0, 0); PAIRS as usize],
            copy: None,
        })
    }
}

pub(crate) fn begin(list: &ID3D12GraphicsCommandList, _kind: Kind) -> Span {
    if !on() {
        return Span::NONE;
    }
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = meter.get_or_insert_with(make) else {
        return Span::NONE;
    };
    let Some(pair) = alloc_pair(&mut m.next, &mut m.free, PAIRS) else {
        return Span::NONE;
    };
    OPS[pair as usize].store(0, Relaxed);
    // SAFETY: open direct/compute list and valid query heap.
    unsafe { list.EndQuery(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2) };
    Span(pair)
}

pub(crate) fn begin_named(list: &ID3D12GraphicsCommandList, _kind: Kind, name: String) -> Span {
    if !on() {
        return Span::NONE;
    }
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = meter.get_or_insert_with(make) else {
        return Span::NONE;
    };
    let Some(pair) = alloc_pair(&mut m.next, &mut m.free, PAIRS) else {
        return Span::NONE;
    };
    OPS[pair as usize].store(0, Relaxed);
    m.names.insert(pair, name);
    // SAFETY: open direct/compute list and valid query heap.
    unsafe { list.EndQuery(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2) };
    Span(pair)
}

#[inline]
pub(crate) fn record_op(span_raw: u32) {
    if span_raw < PAIRS {
        OPS[span_raw as usize].fetch_add(1, Relaxed);
    }
}

pub(crate) fn end(list: &ID3D12GraphicsCommandList, span: Span) {
    end_as(list, span, Kind::Pipeline, None);
}

pub(crate) fn end_as(list: &ID3D12GraphicsCommandList, span: Span, kind: Kind, name: Option<String>) {
    if span.0 == u32::MAX || !on() {
        return;
    }
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(m)) = meter.as_mut() else {
        return;
    };
    if let Some(name) = name {
        m.names.insert(span.0, name);
    }
    // SAFETY: open command list, valid query heap and readback buffer.
    unsafe {
        list.EndQuery(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2 + 1);
        list.ResolveQueryData(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2, 2, &m.back, u64::from(span.0) * 16);
    }
    m.pending.push_back((span.0, kind, std::time::Instant::now()));
}

pub(crate) fn begin_copy(list: &ID3D12GraphicsCommandList, queue: &ID3D12CommandQueue) -> Span {
    if !on() {
        return Span::NONE;
    }
    let Some(host) = crate::host::host() else {
        return Span::NONE;
    };
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = meter.get_or_insert_with(make) else {
        return Span::NONE;
    };
    let copy = m.copy.get_or_insert_with(|| make_copy_meter(host.device(), queue));
    let Some(c) = copy.as_mut() else {
        return Span::NONE;
    };
    let Some(pair) = alloc_pair(&mut c.next, &mut c.free, COPY_PAIRS) else {
        return Span::NONE;
    };
    // SAFETY: open copy command list and valid copy timestamp query heap.
    unsafe { list.EndQuery(&c.heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2) };
    Span(pair)
}

pub(crate) fn end_copy(list: &ID3D12GraphicsCommandList, span: Span) {
    if span.0 == u32::MAX || !on() {
        return;
    }
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(m)) = meter.as_mut() else {
        return;
    };
    let Some(Some(c)) = m.copy.as_mut() else {
        return;
    };
    // SAFETY: open copy command list, valid query heap and readback buffer.
    unsafe {
        list.EndQuery(&c.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2 + 1);
        list.ResolveQueryData(&c.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2, 2, &c.back, u64::from(span.0) * 16);
    }
    c.pending.push_back((span.0, std::time::Instant::now()));
}

fn micros(begin: u64, end: u64, frequency: u64) -> u64 {
    if end <= begin || frequency == 0 {
        return 0;
    }
    ((end - begin) as u128 * 1_000_000 / frequency as u128).min(10_000_000) as u64
}

/// Drains finished timestamp pairs and logs pass + pipeline breakdown every `REPORT_FRAMES`.
pub(crate) fn collect() {
    if !on() {
        return;
    }
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(m)) = meter.as_mut() else {
        return;
    };
    let now = std::time::Instant::now();
    while let Some(&(pair, kind, closed_at)) = m.pending.front() {
        if now.duration_since(closed_at) < AFTER {
            break;
        }
        m.pending.pop_front();
        // SAFETY: persistently mapped readback buffer at valid resolved pair slot.
        let (begin, end) = unsafe {
            let p = (m.mapped as *const u64).add(pair as usize * 2);
            (p.read_volatile(), p.add(1).read_volatile())
        };
        let fresh = std::mem::replace(&mut m.seen[pair as usize], (begin, end)) != (begin, end);
        let name = m.names.remove(&pair);
        if fresh {
            let us = micros(begin, end, m.frequency);
            let kidx = kind as usize;
            KIND_US[kidx].fetch_add(us, Relaxed);
            KIND_N[kidx].fetch_add(1, Relaxed);
            m.window_us[kidx] += us;
            m.window_n[kidx] += 1;

            match kind {
                Kind::Lists | Kind::ComputeLists => {
                    if let Some(name) = name {
                        let e = m.by_name.entry(name).or_insert((0, 0));
                        e.0 += 1;
                        e.1 += us;
                    }
                }
                Kind::Pipeline => {
                    let ops = u64::from(OPS[pair as usize].load(Relaxed));
                    if let Some(name) = name {
                        let e = m.by_pipeline.entry(name).or_insert((0, 0, 0));
                        e.0 += 1;
                        e.1 += ops;
                        e.2 += us;
                    }
                }
                _ => {}
            }
        }
        m.free.push_back(pair);
    }
    if let Some(Some(c)) = m.copy.as_mut() {
        while let Some(&(pair, closed_at)) = c.pending.front() {
            if now.duration_since(closed_at) < AFTER {
                break;
            }
            c.pending.pop_front();
            // SAFETY: persistently mapped readback buffer at valid resolved copy pair slot.
            let (begin, end) = unsafe {
                let p = (c.mapped as *const u64).add(pair as usize * 2);
                (p.read_volatile(), p.add(1).read_volatile())
            };
            if std::mem::replace(&mut c.seen[pair as usize], (begin, end)) != (begin, end) {
                let us = micros(begin, end, c.frequency);
                let kidx = Kind::CopyBackCopyQ as usize;
                KIND_US[kidx].fetch_add(us, Relaxed);
                KIND_N[kidx].fetch_add(1, Relaxed);
                m.window_us[kidx] += us;
                m.window_n[kidx] += 1;
            }
            c.free.push_back(pair);
        }
    }

    m.frames += 1;
    if m.frames >= REPORT_FRAMES {
        let frames = m.frames as f64;
        // `Dlss` runs nested inside a `Kind::Lists` command list; subtract it from `GameLists`
        // so direct-queue passes add cleanly without double counting.
        let dlss_us = m.window_us[Kind::Dlss as usize];
        let compute_lists_us = m.window_us[Kind::ComputeLists as usize];
        let raw_lists_us = m.window_us[Kind::Lists as usize] + compute_lists_us;
        let game_lists_us = raw_lists_us.saturating_sub(dlss_us);
        let ours_direct_us = m.window_us[Kind::Upload as usize]
            + m.window_us[Kind::Hash as usize]
            + m.window_us[Kind::Compare as usize]
            + m.window_us[Kind::CardSteps as usize]
            + m.window_us[Kind::CopyBack as usize]
            + m.window_us[Kind::TextureUpload as usize]
            + m.window_us[Kind::Twin as usize]
            + m.window_us[Kind::Prelude as usize]
            + m.window_us[Kind::Present as usize];
        let copyq_us = m.window_us[Kind::CopyBackCopyQ as usize];
        let total_direct_us = game_lists_us + dlss_us + ours_direct_us;
        let ms = |us: u64| us as f64 / 1000.0 / frames;
        let nf = |n: u64| n as f64 / frames;

        tracing::info!(
            "cardmeter the title's lists by its queue per frame: direct {:.2} ms ({:.1} lists), compute {:.2} ms ({:.1} lists) (the compute share is what a host compute queue could overlap at most)",
            ms(m.window_us[Kind::Lists as usize].saturating_sub(dlss_us)),
            nf(m.window_n[Kind::Lists as usize]),
            ms(compute_lists_us),
            nf(m.window_n[Kind::ComputeLists as usize]),
        );
        tracing::info!(
            "cardmeter passes per frame ({} frames): direct_total={:.2} ms [ours={:.2} ms (upload={:.2}/{:.0}, hash={:.2}/{:.0}, compare={:.2}/{:.0}, card_steps={:.2}/{:.0}, copy_back_dir={:.2}/{:.0}, tex_up={:.2}/{:.0}, twin={:.2}/{:.0}, prelude={:.2}/{:.0}, present={:.2}/{:.0}) | game_excl_dlss={:.2} ms ({:.0} lists) | dlss={:.2} ms ({:.1})] | copy_queue_fetch={:.2} ms ({:.1}) [q_used={}/{}]",
            m.frames,
            ms(total_direct_us),
            ms(ours_direct_us),
            ms(m.window_us[Kind::Upload as usize]),
            nf(m.window_n[Kind::Upload as usize]),
            ms(m.window_us[Kind::Hash as usize]),
            nf(m.window_n[Kind::Hash as usize]),
            ms(m.window_us[Kind::Compare as usize]),
            nf(m.window_n[Kind::Compare as usize]),
            ms(m.window_us[Kind::CardSteps as usize]),
            nf(m.window_n[Kind::CardSteps as usize]),
            ms(m.window_us[Kind::CopyBack as usize]),
            nf(m.window_n[Kind::CopyBack as usize]),
            ms(m.window_us[Kind::TextureUpload as usize]),
            nf(m.window_n[Kind::TextureUpload as usize]),
            ms(m.window_us[Kind::Twin as usize]),
            nf(m.window_n[Kind::Twin as usize]),
            ms(m.window_us[Kind::Prelude as usize]),
            nf(m.window_n[Kind::Prelude as usize]),
            ms(m.window_us[Kind::Present as usize]),
            nf(m.window_n[Kind::Present as usize]),
            ms(game_lists_us),
            nf(m.window_n[Kind::Lists as usize]),
            ms(dlss_us),
            nf(m.window_n[Kind::Dlss as usize]),
            ms(copyq_us),
            nf(m.window_n[Kind::CopyBackCopyQ as usize]),
            m.next,
            PAIRS,
        );

        let mut table: Vec<(String, (u64, u64))> = std::mem::take(&mut m.by_name).into_iter().collect();
        table.sort_by_key(|&(_, (_, us))| std::cmp::Reverse(us));
        for (name, (n, us)) in table.into_iter().take(24) {
            tracing::info!(
                "  cardmeter list {:6.2} ms/f in {:5.1} lists: {name}",
                ms(us),
                nf(n)
            );
        }

        if !m.by_pipeline.is_empty() {
            let mut ptable: Vec<(String, (u64, u64, u64))> = std::mem::take(&mut m.by_pipeline).into_iter().collect();
            ptable.sort_by_key(|&(_, (_, _, us))| std::cmp::Reverse(us));
            let pall: u64 = ptable.iter().map(|&(_, (_, _, us))| us).sum();
            let tot_ops: u64 = ptable.iter().map(|&(_, (_, ops, _))| ops).sum();
            tracing::info!(
                "cardmeter pipelines ({} frames): {:.2} ms/f in {:.0} bindings, {:.0} draws/dispatches across {} pipelines (top 36):",
                m.frames,
                ms(pall),
                nf(ptable.iter().map(|&(_, (b, _, _))| b).sum()),
                nf(tot_ops),
                ptable.len()
            );
            for (name, (b, ops, us)) in ptable.into_iter().take(36) {
                tracing::info!(
                    "  cardmeter pso {:6.2} ms/f {:6.1} binds {:7.1} ops ({:6.1} us/op): {name}",
                    ms(us),
                    nf(b),
                    nf(ops),
                    us as f64 / ops.max(1) as f64,
                );
            }
        }
        m.frames = 0;
        m.window_us = [0; 14];
        m.window_n = [0; 14];
    }
}
