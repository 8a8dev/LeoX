//! Diagnostic memory-role census (`LEOX_ROLE_CENSUS=1`; off by default).
//!
//! Records title allocations from `xmem` (protection, flags, XAlloc attributes /
//! allocator ID, size), classifies each region into a memory role, tracks later
//! observed use (GPU-written, CPU-written, CPU-read signals), and reports per
//! frame how many MB in each role are shadow-copied, watched, compared, and
//! copied back. Changes no runtime behaviour.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const PAGE_NOCACHE: u32 = 0x0200;
const PAGE_WRITECOMBINE: u32 = 0x0400;
const PAGE_GRAPHICS_NOACCESS: u32 = 0x0800;
const PAGE_GRAPHICS_READONLY: u32 = 0x1000;
const PAGE_GRAPHICS_READWRITE: u32 = 0x2000;
const PAGE_GRAPHICS_EXECUTE: u32 = 0x4000;
const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x8000;
const PAGE_GRAPHICS_EXECUTE_READWRITE: u32 = 0x10000;
const PAGE_GRAPHICS_COHERENT: u32 = 0x20000;
const PAGE_GRAPHICS_NOCACHE: u32 = 0x40000;
const GRAPHICS_PROTECT_MASK: u32 = PAGE_GRAPHICS_NOACCESS
    | PAGE_GRAPHICS_READONLY
    | PAGE_GRAPHICS_READWRITE
    | PAGE_GRAPHICS_EXECUTE
    | PAGE_GRAPHICS_EXECUTE_READ
    | PAGE_GRAPHICS_EXECUTE_READWRITE
    | PAGE_GRAPHICS_COHERENT
    | PAGE_GRAPHICS_NOCACHE;

pub const ROLES: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Role {
    Coherent = 0,
    WriteCombined = 1,
    WcGpuNocache = 2,
    NonCoherentGpuRw = 3,
    GpuReadOnly = 4,
    GpuNoAccess = 5,
    ViewPoolNc = 6,
    ViewPoolWc = 7,
    CpuOnlyOrHost = 8,
}

impl Role {
    pub const ALL: [Role; ROLES] = [
        Role::Coherent,
        Role::WriteCombined,
        Role::WcGpuNocache,
        Role::NonCoherentGpuRw,
        Role::GpuReadOnly,
        Role::GpuNoAccess,
        Role::ViewPoolNc,
        Role::ViewPoolWc,
        Role::CpuOnlyOrHost,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Role::Coherent => "Coherent(0x22004)",
            Role::WriteCombined => "WC(0x2404)",
            Role::WcGpuNocache => "WC+GpuNC(0x42404)",
            Role::NonCoherentGpuRw => "NC-GpuRW(0x2004)",
            Role::GpuReadOnly => "GpuRO(0x1000)",
            Role::GpuNoAccess => "GpuNoAcc(0x800)",
            Role::ViewPoolNc => "ViewPool-NC",
            Role::ViewPoolWc => "ViewPool-WC",
            Role::CpuOnlyOrHost => "CpuOnly/Other",
        }
    }
}

/// Whether `LEOX_ROLE_CENSUS=1` is enabled. Cached on first check.
#[inline]
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEOX_ROLE_CENSUS").is_some_and(|v| v == "1"))
}

/// Whether `LEOX_M2_SKIP_NC_COMPARE=1` is enabled (diagnostic ceiling: skips
/// compares & hashes on `ViewPool-NC` buffers; picture breaks by design).
#[inline]
pub fn m2_skip_nc_compare() -> bool {
    // `asked_for!`: off unless `=1`, and `LEOX_AB` can flip it while the title runs.
    crate::asked_for!("LEOX_M2_SKIP_NC_COMPARE")
}

#[inline]
pub fn tracking() -> bool {
    // Also when `LEOX_AB` flips the skip: memory is tagged at allocation, in any phase.
    static AB: OnceLock<bool> = OnceLock::new();
    on() || m2_skip_nc_compare() || *AB.get_or_init(|| std::env::var("LEOX_AB").is_ok_and(|v| v.contains("LEOX_M2_SKIP_NC_COMPARE")))
}

/// Bumped whenever views or aliases change so cached shadow tags refresh.
pub static ALIAS_EPOCH: AtomicU64 = AtomicU64::new(1);

fn classify_protect(protect: u32, is_view: bool) -> Role {
    let wc = protect & (PAGE_WRITECOMBINE | PAGE_NOCACHE) != 0;
    let gpu_nc = protect & PAGE_GRAPHICS_NOCACHE != 0;
    if is_view {
        return if wc { Role::ViewPoolWc } else { Role::ViewPoolNc };
    }
    if protect & PAGE_GRAPHICS_COHERENT != 0 {
        Role::Coherent
    } else if wc && gpu_nc {
        Role::WcGpuNocache
    } else if wc {
        Role::WriteCombined
    } else if protect & (PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE) != 0 {
        Role::NonCoherentGpuRw
    } else if protect & (PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE_READ) != 0 {
        Role::GpuReadOnly
    } else if protect & PAGE_GRAPHICS_NOACCESS != 0 {
        Role::GpuNoAccess
    } else {
        Role::CpuOnlyOrHost
    }
}

fn classify_xalloc_memtype(mem_type: u8) -> Role {
    match mem_type {
        0x1 | 0x5 | 0x8 | 0xC => Role::WriteCombined,
        0x2 | 0x4 => Role::GpuReadOnly,
        0x3 | 0x6 => Role::Coherent,
        0x9 | 0xA => Role::WcGpuNocache,
        0xB => Role::NonCoherentGpuRw,
        _ => Role::CpuOnlyOrHost,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocKind {
    VAllocReserve,
    VAllocCommit,
    PhysView,
    AliasView,
    XAlloc,
}

impl AllocKind {
    const fn label(self) -> &'static str {
        match self {
            AllocKind::VAllocReserve => "VAllocResv",
            AllocKind::VAllocCommit => "VAllocCommit",
            AllocKind::PhysView => "PhysView",
            AllocKind::AliasView => "AliasView",
            AllocKind::XAlloc => "XAlloc",
        }
    }
}

pub struct Region {
    pub id: u64,
    pub base: usize,
    pub size: usize,
    pub protect: u32,
    pub kind: u32,
    pub xmem_flags: u64,
    pub xalloc_attrs: Option<u64>,
    pub alloc_kind: AllocKind,
    pub role: Role,
    pub is_placeholder: bool,
    pub freed: AtomicBool,
    pub gpu_written: AtomicBool,
    pub gpu_modified_bytes: AtomicU64,
    pub cpu_written_watch: AtomicBool,
    pub cpu_written_fault: AtomicBool,
    pub cpu_written_ds: AtomicBool,
    pub cpu_read_wait: AtomicBool,
    pub cpu_read_readback: AtomicBool,
    pub copy_back_landed: AtomicBool,
    pub shadow_copied_bytes: AtomicU64,
    pub watched_bytes: AtomicU64,
    pub compared_bytes: AtomicU64,
    pub copied_back_bytes: AtomicU64,
}

impl Region {
    fn new(
        id: u64,
        base: usize,
        size: usize,
        protect: u32,
        kind: u32,
        xmem_flags: u64,
        xalloc_attrs: Option<u64>,
        alloc_kind: AllocKind,
        role: Role,
        is_placeholder: bool,
    ) -> Self {
        Self {
            id,
            base,
            size,
            protect,
            kind,
            xmem_flags,
            xalloc_attrs,
            alloc_kind,
            role,
            is_placeholder,
            freed: AtomicBool::new(false),
            gpu_written: AtomicBool::new(false),
            gpu_modified_bytes: AtomicU64::new(0),
            cpu_written_watch: AtomicBool::new(false),
            cpu_written_fault: AtomicBool::new(false),
            cpu_written_ds: AtomicBool::new(false),
            cpu_read_wait: AtomicBool::new(false),
            cpu_read_readback: AtomicBool::new(false),
            copy_back_landed: AtomicBool::new(false),
            shadow_copied_bytes: AtomicU64::new(0),
            watched_bytes: AtomicU64::new(0),
            compared_bytes: AtomicU64::new(0),
            copied_back_bytes: AtomicU64::new(0),
        }
    }
}

#[derive(Default)]
struct RegionStore {
    next_id: u64,
    /// Non-overlapping/coalesced views mapped into placeholders.
    views: BTreeMap<usize, Arc<Region>>,
    /// Explicit VirtualAlloc commits inside reservations.
    commits: BTreeMap<usize, Arc<Region>>,
    /// Outer XMemVirtualAlloc reservations (or standalone allocations) & large XAlloc.
    resvs: BTreeMap<usize, Arc<Region>>,
    /// All regions ever recorded (capped at 8192 for end/periodic table dump).
    all: Vec<Arc<Region>>,
    /// Small-alloc counts by (protect, kind, flags) beyond log cap.
    commit_log_count: u64,
    xalloc_log_count: u64,
}

impl RegionStore {
    fn find_covering(map: &BTreeMap<usize, Arc<Region>>, addr: usize) -> Option<Arc<Region>> {
        map.range(..=addr)
            .next_back()
            .and_then(|(_, r)| (addr < r.base.saturating_add(r.size) && !r.freed.load(Ordering::Relaxed)).then(|| r.clone()))
    }

    fn resolve(&self, addr: usize) -> Option<Arc<Region>> {
        Self::find_covering(&self.views, addr)
            .or_else(|| Self::find_covering(&self.commits, addr))
            .or_else(|| Self::find_covering(&self.resvs, addr))
    }

    fn resolve_range(&self, start: usize, end: usize) -> Vec<(usize, usize, Option<Arc<Region>>)> {
        if start >= end {
            return Vec::new();
        }
        // Fast path: single region covers the whole range in views, commits, or resvs
        // without splitting across sub-regions.
        if let Some(r) = Self::find_covering(&self.views, start)
            && end <= r.base.saturating_add(r.size)
        {
            return vec![(start, end, Some(r))];
        }
        if let Some(r) = Self::find_covering(&self.commits, start)
            && end <= r.base.saturating_add(r.size)
            && !self.has_overlap(&self.views, start, end)
        {
            return vec![(start, end, Some(r))];
        }
        if let Some(r) = Self::find_covering(&self.resvs, start)
            && end <= r.base.saturating_add(r.size)
            && !self.has_overlap(&self.views, start, end)
            && !self.has_overlap(&self.commits, start, end)
        {
            return vec![(start, end, Some(r))];
        }
        // Walk boundary points across views, commits, resvs.
        let mut pts = vec![start, end];
        let views: Vec<&Arc<Region>> = view_keys(&self.views, start, end).iter().filter_map(|k| self.views.get(k)).collect();
        let others = [&self.commits, &self.resvs].into_iter().flat_map(|map| map.range(..end).map(|(_, r)| r));
        {
            for r in views.into_iter().chain(others) {
                let re = r.base.saturating_add(r.size);
                if re <= start || r.freed.load(Ordering::Relaxed) {
                    continue;
                }
                if r.base > start && r.base < end {
                    pts.push(r.base);
                }
                if re > start && re < end {
                    pts.push(re);
                }
            }
        }
        pts.sort_unstable();
        pts.dedup();
        let mut out = Vec::with_capacity(pts.len().saturating_sub(1));
        for w in pts.windows(2) {
            if w[0] < w[1] {
                out.push((w[0], w[1], self.resolve(w[0])));
            }
        }
        out
    }

    fn has_overlap(&self, map: &BTreeMap<usize, Arc<Region>>, start: usize, end: usize) -> bool {
        if let Some((_, r)) = map.range(..end).next_back() {
            let re = r.base.saturating_add(r.size);
            return re > start && !r.freed.load(Ordering::Relaxed);
        }
        false
    }

    fn push_all(&mut self, r: &Arc<Region>) {
        if self.all.len() < 8192 {
            self.all.push(r.clone());
        }
    }
}

static STORE: RwLock<Option<RegionStore>> = RwLock::new(None);

/// The keys of `views` that may overlap `[from, to)`: the view that begins before `from`
/// (views do not overlap one another: `record_alias` and `record_phys_unmap` cut out what
/// they replace) and those that begin inside. The same keys a walk over every view below
/// `to` finds (all views below `to` were walked for every page mapping: thousands of
/// alias views each time, under the store's lock, while recording threads waited on it).
fn view_keys(views: &BTreeMap<usize, Arc<Region>>, from: usize, to: usize) -> Vec<usize> {
    let mut keys = Vec::new();
    if !scan_views_fast() {
        return views.range(..to).filter(|(_, r)| r.base.saturating_add(r.size) > from).map(|(&k, _)| k).collect();
    }
    if let Some((&k, r)) = views.range(..from).next_back()
        && r.base.saturating_add(r.size) > from
    {
        keys.push(k);
    }
    keys.extend(views.range(from..to).map(|(&k, _)| k));
    keys
}

/// `LEOX_CENSUS_SLOW=1` walks every view below the range, as before (A/B-able; off by
/// default: the fast walk, which finds the same views).
fn scan_views_fast() -> bool {
    !crate::asked_for!("LEOX_CENSUS_SLOW")
}

fn with_store_mut<R>(f: impl FnOnce(&mut RegionStore) -> R) -> R {
    let mut guard = STORE.write().unwrap_or_else(|e| e.into_inner());
    let store = guard.get_or_insert_with(RegionStore::default);
    f(store)
}

fn with_store<R>(f: impl FnOnce(&RegionStore) -> R) -> Option<R> {
    let guard = STORE.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map(f)
}

/// Lock-free XAlloc summary table: 256 allocator IDs × 16 memory types = 4096 slots.
struct XAllocBucket {
    calls: AtomicU64,
    bytes: AtomicU64,
    max_size: AtomicU64,
}

impl XAllocBucket {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            max_size: AtomicU64::new(0),
        }
    }
}

static XALLOC_BUCKETS: [XAllocBucket; 256 * 16] = [const { XAllocBucket::new() }; 256 * 16];

/// Physical page pool allocations `(flags, bytes)` from `XMemAllocatePhysicalPages`.
static PHYS_SECTIONS: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());

/// Per-role byte counters accumulated between frame logs (and per-frame).
struct RoleCounters {
    shadow_copied: AtomicU64,
    watched: AtomicU64,
    watch_dirty: AtomicU64,
    compared: AtomicU64,
    copied_back: AtomicU64,
    fetched_back: AtomicU64,
    gpu_declared: AtomicU64,
    card_sent: AtomicU64,
}

impl RoleCounters {
    const fn new() -> Self {
        Self {
            shadow_copied: AtomicU64::new(0),
            watched: AtomicU64::new(0),
            watch_dirty: AtomicU64::new(0),
            compared: AtomicU64::new(0),
            copied_back: AtomicU64::new(0),
            fetched_back: AtomicU64::new(0),
            gpu_declared: AtomicU64::new(0),
            card_sent: AtomicU64::new(0),
        }
    }
}

static PERIOD_ROLE: [RoleCounters; ROLES] = [const { RoleCounters::new() }; ROLES];
static FRAME_ROLE: [RoleCounters; ROLES] = [const { RoleCounters::new() }; ROLES];

/// Cached tag on a `Shadow` buffer so hot copy/compare/copy-back paths do O(1) atomic adds.
#[derive(Clone)]
pub struct ShadowTag {
    pub role: Role,
    pub region: Option<Arc<Region>>,
    /// True if covered by a `ViewPool-NC` reservation placeholder (even when aliased).
    pub in_nc_pool: bool,
}

pub fn resolve_shadow(start: usize, len: usize) -> ShadowTag {
    if !tracking() {
        return ShadowTag {
            role: Role::CpuOnlyOrHost,
            region: None,
            in_nc_pool: false,
        };
    }
    let (region, in_nc_pool) = with_store(|s| {
        let r = s.resolve(start);
        let nc = RegionStore::find_covering(&s.resvs, start).is_some_and(|resv| {
            resv.is_placeholder && resv.protect & (PAGE_WRITECOMBINE | PAGE_NOCACHE) == 0
        });
        (r, nc)
    })
    .unwrap_or((None, false));
    let role = match &region {
        Some(r) if r.is_placeholder && r.alloc_kind == AllocKind::VAllocReserve => {
            // Unmapped placeholder reservation touched directly: classify by its protection.
            if r.protect & PAGE_WRITECOMBINE != 0 {
                Role::ViewPoolWc
            } else {
                Role::ViewPoolNc
            }
        }
        Some(r) => r.role,
        None => {
            let _ = len;
            Role::CpuOnlyOrHost
        }
    };
    ShadowTag {
        role,
        region,
        in_nc_pool: in_nc_pool || role == Role::ViewPoolNc,
    }
}

pub fn record_valloc(
    base: usize,
    at: usize,
    size: usize,
    kind: u32,
    flags: u64,
    asked_protect: u32,
    is_placeholder: bool,
) {
    if !tracking() || at == 0 || size == 0 {
        return;
    }
    let is_commit_in_resv = base != 0 && (kind & MEM_COMMIT) != 0 && (kind & MEM_RESERVE) == 0;
    let mut should_log = false;
    let region = with_store_mut(|s| {
        s.next_id += 1;
        let id = s.next_id;
        let mut eff_protect = asked_protect;
        if is_commit_in_resv
            && let Some(parent) = RegionStore::find_covering(&s.resvs, at)
        {
            // Per GDK xmemvirtualalloc.md: PAGE_WRITECOMBINE and PAGE_NOCACHE stick from the reservation;
            // PAGE_GRAPHICS_* come from the commit.
            let sticky = parent.protect & (PAGE_WRITECOMBINE | PAGE_NOCACHE);
            let gfx = if asked_protect & GRAPHICS_PROTECT_MASK != 0 {
                asked_protect & GRAPHICS_PROTECT_MASK
            } else {
                parent.protect & GRAPHICS_PROTECT_MASK
            };
            eff_protect = (asked_protect & 0x1ff) | sticky | gfx;
        }
        let alloc_kind = if is_commit_in_resv {
            AllocKind::VAllocCommit
        } else {
            AllocKind::VAllocReserve
        };
        let role = classify_protect(eff_protect, is_placeholder);
        let r = Arc::new(Region::new(
            id,
            at,
            size,
            eff_protect,
            kind,
            flags,
            None,
            alloc_kind,
            role,
            is_placeholder,
        ));
        if is_commit_in_resv {
            s.commits.insert(at, r.clone());
            s.commit_log_count += 1;
            should_log = size >= (64 << 10) || s.commit_log_count <= 64;
        } else {
            s.resvs.insert(at, r.clone());
            should_log = true;
        }
        s.push_all(&r);
        r
    });
    if should_log && on() {
        tracing::info!(
            target: "leox_gpu::role_census",
            id = region.id,
            kind = region.alloc_kind.label(),
            addr = format_args!("{at:#x}"),
            size,
            mb = format_args!("{:.2}", size as f64 / 1048576.0),
            protect = format_args!("{:#x}", region.protect),
            alloc_type = format_args!("{kind:#x}"),
            xmem_flags = format_args!("{flags:#x}"),
            placeholder = is_placeholder,
            role = region.role.name(),
            "role_census alloc"
        );
    }
}

pub fn record_phys_alloc(flags: u64, pages: usize) {
    if !on() || pages == 0 {
        return;
    }
    let bytes = pages * (64 << 10);
    PHYS_SECTIONS.lock().unwrap_or_else(|e| e.into_inner()).push((flags, bytes));
    tracing::info!(
        target: "leox_gpu::role_census",
        kind = "PhysPages",
        pages,
        mb = format_args!("{:.2}", bytes as f64 / 1048576.0),
        xmem_flags = format_args!("{flags:#x}"),
        "role_census phys_pages"
    );
}

fn classify_phys_view(parent_protect: u32, phys_flags: u64) -> Role {
    if parent_protect & (PAGE_WRITECOMBINE | PAGE_NOCACHE) != 0 {
        return classify_protect(parent_protect, false);
    }
    if parent_protect & GRAPHICS_PROTECT_MASK != 0 && parent_protect & PAGE_GRAPHICS_NOACCESS == 0 {
        return classify_protect(parent_protect, false);
    }
    let _ = phys_flags;
    Role::ViewPoolNc
}

pub fn record_phys_view(base: usize, len: usize, phys_flags: u64) {
    if !tracking() || base == 0 || len == 0 {
        return;
    }
    with_store_mut(|s| {
        let parent_protect = RegionStore::find_covering(&s.resvs, base).map_or(0, |r| r.protect);
        let role = classify_phys_view(parent_protect, phys_flags);
        // Coalesce contiguous mapped views with the same role & flags so 100k 64 KiB views stay compact.
        if let Some((_, prev)) = s.views.range(..=base).next_back()
            && !prev.freed.load(Ordering::Relaxed)
            && prev.base.saturating_add(prev.size) == base
            && prev.alloc_kind == AllocKind::PhysView
            && prev.role == role
            && prev.xmem_flags == phys_flags
        {
            let new_size = prev.size + len;
            let prev_id = prev.id;
            let prev_base = prev.base;
            let prev_protect = prev.protect;
            let updated = Arc::new(Region::new(
                prev_id,
                prev_base,
                new_size,
                prev_protect,
                0,
                phys_flags,
                None,
                AllocKind::PhysView,
                role,
                false,
            ));
            s.views.insert(prev_base, updated);
            return;
        }
        s.next_id += 1;
        let r = Arc::new(Region::new(
            s.next_id,
            base,
            len,
            parent_protect,
            0,
            phys_flags,
            None,
            AllocKind::PhysView,
            role,
            false,
        ));
        s.views.insert(base, r.clone());
        s.push_all(&r);
    });
    ALIAS_EPOCH.fetch_add(1, Ordering::Release);
}

pub fn record_alias(to: usize, from: usize, len: usize) {
    if !tracking() || to == 0 || from == 0 || len == 0 {
        return;
    }
    with_store_mut(|s| {
        let src_spans = s.resolve_range(from, from.saturating_add(len));
        // Replace any existing views in `[to, to + len)`.
        let end = to.saturating_add(len);
        let keys = view_keys(&s.views, to, end);
        for k in keys {
            if let Some(old) = s.views.remove(&k) {
                let old_end = old.base.saturating_add(old.size);
                if old.base < to {
                    let left = Arc::new(Region::new(
                        old.id,
                        old.base,
                        to - old.base,
                        old.protect,
                        old.kind,
                        old.xmem_flags,
                        old.xalloc_attrs,
                        old.alloc_kind,
                        old.role,
                        false,
                    ));
                    s.views.insert(old.base, left);
                }
                if old_end > end {
                    s.next_id += 1;
                    let right = Arc::new(Region::new(
                        s.next_id,
                        end,
                        old_end - end,
                        old.protect,
                        old.kind,
                        old.xmem_flags,
                        old.xalloc_attrs,
                        old.alloc_kind,
                        old.role,
                        false,
                    ));
                    s.views.insert(end, right);
                }
            }
        }
        let parent_protect = RegionStore::find_covering(&s.resvs, to).map_or(0, |r| r.protect);
        for (a, b, src_reg) in src_spans {
            let offset = a - from;
            let span_len = b - a;
            let dst_base = to + offset;
            let (role, protect, xmem_flags, xalloc_attrs) = match &src_reg {
                Some(r) => (r.role, r.protect, r.xmem_flags, r.xalloc_attrs),
                None => (classify_phys_view(parent_protect, 0), parent_protect, 0, None),
            };
            if let Some((_, prev)) = s.views.range(..=dst_base).next_back()
                && !prev.freed.load(Ordering::Relaxed)
                && prev.base.saturating_add(prev.size) == dst_base
                && prev.alloc_kind == AllocKind::AliasView
                && prev.role == role
                && prev.xmem_flags == xmem_flags
                && prev.xalloc_attrs == xalloc_attrs
            {
                let updated = Arc::new(Region::new(
                    prev.id,
                    prev.base,
                    prev.size + span_len,
                    prev.protect,
                    0,
                    xmem_flags,
                    xalloc_attrs,
                    AllocKind::AliasView,
                    role,
                    false,
                ));
                s.views.insert(prev.base, updated);
            } else {
                s.next_id += 1;
                let r = Arc::new(Region::new(
                    s.next_id,
                    dst_base,
                    span_len,
                    protect,
                    0,
                    xmem_flags,
                    xalloc_attrs,
                    AllocKind::AliasView,
                    role,
                    false,
                ));
                s.views.insert(dst_base, r.clone());
                s.push_all(&r);
            }
        }
    });
    ALIAS_EPOCH.fetch_add(1, Ordering::Release);
}

pub fn record_phys_unmap(base: usize, len: usize) {
    if !tracking() || len == 0 {
        return;
    }
    let end = base.saturating_add(len);
    with_store_mut(|s| {
        let keys = view_keys(&s.views, base, end);
        for k in keys {
            if let Some(old) = s.views.remove(&k) {
                let old_end = old.base.saturating_add(old.size);
                if old.base < base {
                    let left = Arc::new(Region::new(
                        old.id,
                        old.base,
                        base - old.base,
                        old.protect,
                        old.kind,
                        old.xmem_flags,
                        old.xalloc_attrs,
                        old.alloc_kind,
                        old.role,
                        false,
                    ));
                    s.views.insert(old.base, left);
                }
                if old_end > end {
                    s.next_id += 1;
                    let right = Arc::new(Region::new(
                        s.next_id,
                        end,
                        old_end - end,
                        old.protect,
                        old.kind,
                        old.xmem_flags,
                        old.xalloc_attrs,
                        old.alloc_kind,
                        old.role,
                        false,
                    ));
                    s.views.insert(end, right);
                }
            }
        }
    });
    ALIAS_EPOCH.fetch_add(1, Ordering::Release);
}

pub fn record_xalloc(ptr: usize, size: usize, attributes: u64) {
    if !tracking() || ptr == 0 || size == 0 {
        return;
    }
    let alloc_id = ((attributes >> 16) & 0xff) as usize;
    let mem_type = ((attributes >> 29) & 0xf) as usize;
    let bucket = &XALLOC_BUCKETS[alloc_id * 16 + mem_type];
    bucket.calls.fetch_add(1, Ordering::Relaxed);
    bucket.bytes.fetch_add(size as u64, Ordering::Relaxed);
    bucket.max_size.fetch_max(size as u64, Ordering::Relaxed);

    if size < (64 << 10) {
        return;
    }
    let mut log_it = false;
    let region = with_store_mut(|s| {
        // Only insert into `resvs` if not already inside an XMemVirtualAlloc reservation
        // so we don't shadow the outer VirtualAlloc protection class.
        let covered = RegionStore::find_covering(&s.resvs, ptr).is_some();
        s.next_id += 1;
        let role = classify_xalloc_memtype(mem_type as u8);
        let r = Arc::new(Region::new(
            s.next_id,
            ptr,
            size,
            0,
            0,
            0,
            Some(attributes),
            AllocKind::XAlloc,
            role,
            false,
        ));
        if !covered {
            s.resvs.insert(ptr, r.clone());
        }
        s.xalloc_log_count += 1;
        log_it = size >= (1 << 20) || s.xalloc_log_count <= 64;
        if !covered || size >= (256 << 10) {
            s.push_all(&r);
        }
        r
    });
    if log_it && on() {
        let obj_type = attributes & 0x3fff;
        let addr32 = (attributes >> 33) & 1;
        tracing::info!(
            target: "leox_gpu::role_census",
            id = region.id,
            kind = "XAlloc",
            addr = format_args!("{ptr:#x}"),
            size,
            mb = format_args!("{:.2}", size as f64 / 1048576.0),
            xalloc_attrs = format_args!("{attributes:#x}"),
            alloc_id,
            mem_type,
            obj_type,
            addr32,
            role = region.role.name(),
            "role_census alloc"
        );
    }
}

pub fn record_free(at: usize, size: usize) {
    if !on() || at == 0 {
        return;
    }
    with_store_mut(|s| {
        if size == 0 {
            if let Some(r) = s.resvs.get(&at) {
                r.freed.store(true, Ordering::Relaxed);
            }
            if let Some(r) = s.commits.get(&at) {
                r.freed.store(true, Ordering::Relaxed);
            }
        } else {
            let end = at.saturating_add(size);
            for map in [&s.commits, &s.resvs] {
                for (_, r) in map.range(..end) {
                    if r.base >= at && r.base.saturating_add(r.size) <= end {
                        r.freed.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
    });
}

#[inline]
fn add_role_counter(role: Role, f: impl Fn(&RoleCounters) -> &AtomicU64, bytes: usize) {
    let b = bytes as u64;
    let idx = role as usize;
    f(&PERIOD_ROLE[idx]).fetch_add(b, Ordering::Relaxed);
    f(&FRAME_ROLE[idx]).fetch_add(b, Ordering::Relaxed);
}

pub fn record_shadow_copy(tag: &ShadowTag, bytes: usize) {
    if !on() || bytes == 0 {
        return;
    }
    add_role_counter(tag.role, |c| &c.shadow_copied, bytes);
    if let Some(r) = &tag.region {
        r.shadow_copied_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

pub fn record_card_sent(tag: &ShadowTag, bytes: usize) {
    if !on() || bytes == 0 {
        return;
    }
    add_role_counter(tag.role, |c| &c.card_sent, bytes);
}

pub fn record_compare(tag: &ShadowTag, bytes: usize) {
    if !on() || bytes == 0 {
        return;
    }
    add_role_counter(tag.role, |c| &c.compared, bytes);
    if let Some(r) = &tag.region {
        r.compared_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

pub fn record_copy_back(tag: &ShadowTag, fetched_bytes: usize, written_bytes: usize) {
    if !on() || (fetched_bytes == 0 && written_bytes == 0) {
        return;
    }
    if fetched_bytes > 0 {
        add_role_counter(tag.role, |c| &c.fetched_back, fetched_bytes);
    }
    if written_bytes > 0 {
        add_role_counter(tag.role, |c| &c.copied_back, written_bytes);
        if let Some(r) = &tag.region {
            r.copied_back_bytes.fetch_add(written_bytes as u64, Ordering::Relaxed);
            r.gpu_written.store(true, Ordering::Relaxed);
            r.gpu_modified_bytes.fetch_add(written_bytes as u64, Ordering::Relaxed);
            r.copy_back_landed.store(true, Ordering::Relaxed);
        }
    }
}

pub fn record_gpu_write_declared(tag: &ShadowTag, bytes: usize) {
    if !on() || bytes == 0 {
        return;
    }
    add_role_counter(tag.role, |c| &c.gpu_declared, bytes);
    if let Some(r) = &tag.region {
        r.gpu_written.store(true, Ordering::Relaxed);
    }
}

pub fn record_watch(start: usize, end: usize, dirty_bytes: usize, is_guard: bool) {
    if !on() || start >= end {
        return;
    }
    let spans = with_store(|s| s.resolve_range(start, end)).unwrap_or_default();
    if spans.is_empty() {
        add_role_counter(Role::CpuOnlyOrHost, |c| &c.watched, end - start);
        if dirty_bytes > 0 {
            add_role_counter(Role::CpuOnlyOrHost, |c| &c.watch_dirty, dirty_bytes);
        }
        return;
    }
    let total = (end - start) as u64;
    for (a, b, reg) in spans {
        let len = b - a;
        let role = reg.as_ref().map_or(Role::CpuOnlyOrHost, |r| {
            if r.is_placeholder && r.alloc_kind == AllocKind::VAllocReserve {
                if r.protect & PAGE_WRITECOMBINE != 0 {
                    Role::ViewPoolWc
                } else {
                    Role::ViewPoolNc
                }
            } else {
                r.role
            }
        });
        add_role_counter(role, |c| &c.watched, len);
        if let Some(r) = &reg {
            r.watched_bytes.fetch_add(len as u64, Ordering::Relaxed);
            if dirty_bytes > 0 {
                if is_guard {
                    r.cpu_written_fault.store(true, Ordering::Relaxed);
                } else {
                    r.cpu_written_watch.store(true, Ordering::Relaxed);
                }
            }
        }
        if dirty_bytes > 0 {
            let share = ((dirty_bytes as u128 * len as u128) / total as u128) as usize;
            if share > 0 {
                add_role_counter(role, |c| &c.watch_dirty, share);
            }
        }
    }
}

pub fn record_guard_fault(addr: usize) {
    if !on() {
        return;
    }
    if let Some(Some(r)) = with_store(|s| s.resolve(addr)) {
        r.cpu_written_fault.store(true, Ordering::Relaxed);
    }
}

pub fn record_dstorage_write(addr: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    if let Some(spans) = with_store(|s| s.resolve_range(addr, addr.saturating_add(len))) {
        for (_, _, r) in spans {
            if let Some(r) = r {
                r.cpu_written_ds.store(true, Ordering::Relaxed);
            }
        }
    }
}

pub fn record_value_wait(addr: usize) {
    if !on() || addr == 0 {
        return;
    }
    if let Some(Some(r)) = with_store(|s| s.resolve(addr)) {
        r.cpu_read_wait.store(true, Ordering::Relaxed);
    }
}

pub fn record_readback_target(addr: usize, len: usize) {
    if !on() || addr == 0 || len == 0 {
        return;
    }
    if let Some(spans) = with_store(|s| s.resolve_range(addr, addr.saturating_add(len))) {
        for (_, _, r) in spans {
            if let Some(r) = r {
                r.cpu_read_readback.store(true, Ordering::Relaxed);
            }
        }
    }
}

/// Emits one compact per-frame line on `present()`.
pub fn on_frame_presented(frame_token: u64) {
    if !on() {
        return;
    }
    let mut parts = Vec::new();
    for role in Role::ALL {
        let c = &FRAME_ROLE[role as usize];
        let copy = c.shadow_copied.swap(0, Ordering::Relaxed);
        let watch = c.watched.swap(0, Ordering::Relaxed);
        let cmp = c.compared.swap(0, Ordering::Relaxed);
        let back = c.copied_back.swap(0, Ordering::Relaxed);
        if copy | watch | cmp | back != 0 {
            let mb = |v: u64| v as f64 / 1_048_576.0;
            parts.push(format!(
                "{}: copy={:.2} watch={:.2} cmp={:.2} back={:.2}",
                role.name(),
                mb(copy),
                mb(watch),
                mb(cmp),
                mb(back)
            ));
        }
    }
    if !parts.is_empty() {
        tracing::info!(
            target: "leox_gpu::role_census",
            frame = frame_token,
            "role_census frame_mb [{}]",
            parts.join(" | ")
        );
    }
}

/// Called from `copystat::log` (~1 Hz): logs per-frame average MB by role,
/// and every 10th call logs the full allocation use summary and XAlloc breakdown.
pub fn log_period(frames: f64) {
    if !on() {
        return;
    }
    let mb = |v: u64| v as f64 / 1_048_576.0 / frames.max(1.0);
    let mut lines = Vec::new();
    for role in Role::ALL {
        let c = &PERIOD_ROLE[role as usize];
        let copy = c.shadow_copied.swap(0, Ordering::Relaxed);
        let watch = c.watched.swap(0, Ordering::Relaxed);
        let dirty = c.watch_dirty.swap(0, Ordering::Relaxed);
        let cmp = c.compared.swap(0, Ordering::Relaxed);
        let back = c.copied_back.swap(0, Ordering::Relaxed);
        let fetch = c.fetched_back.swap(0, Ordering::Relaxed);
        let gpu_decl = c.gpu_declared.swap(0, Ordering::Relaxed);
        let card_sent = c.card_sent.swap(0, Ordering::Relaxed);
        if copy | watch | cmp | back | fetch | card_sent != 0 {
            lines.push(format!(
                "  {:<18} copy={:7.2} MB  watch={:8.2} MB (dirty={:6.2})  cmp={:7.2} MB  back={:6.2} MB (fetch={:6.2})  card_up={:6.2}  gpu_decl={:7.2}",
                role.name(),
                mb(copy),
                mb(watch),
                mb(dirty),
                mb(cmp),
                mb(back),
                mb(fetch),
                mb(card_sent),
                mb(gpu_decl),
            ));
        }
    }
    if !lines.is_empty() {
        tracing::info!(
            target: "leox_gpu::role_census",
            "role_census per-frame avg ({frames:.0} frames):\n{}",
            lines.join("\n")
        );
    }

    static LOGS: AtomicU64 = AtomicU64::new(0);
    let n = LOGS.fetch_add(1, Ordering::Relaxed);
    if n % 10 == 5 {
        log_alloc_summary();
    }
}

pub fn log_alloc_summary() {
    if !on() {
        return;
    }
    let mb = |v: u64| v as f64 / 1_048_576.0;
    // 1. Allocation-level census (top regions by size or activity).
    let mut rows: Vec<String> = Vec::new();
    with_store(|s| {
        let mut regs: Vec<&Arc<Region>> = s
            .all
            .iter()
            .filter(|r| {
                r.size >= (64 << 10)
                    || r.gpu_written.load(Ordering::Relaxed)
                    || r.cpu_written_watch.load(Ordering::Relaxed)
                    || r.cpu_written_fault.load(Ordering::Relaxed)
                    || r.cpu_read_wait.load(Ordering::Relaxed)
                    || r.cpu_read_readback.load(Ordering::Relaxed)
            })
            .collect();
        regs.sort_by_key(|r| std::cmp::Reverse(r.size));
        for r in regs.iter().take(64) {
            let gpu_w = match (
                r.gpu_written.load(Ordering::Relaxed),
                r.gpu_modified_bytes.load(Ordering::Relaxed),
            ) {
                (false, _) => "no".to_string(),
                (true, 0) => "decl".to_string(),
                (true, m) => format!("yes({:.1}MB)", mb(m)),
            };
            let cpu_w = format!(
                "{}{}{}",
                if r.cpu_written_watch.load(Ordering::Relaxed) { "W" } else { "-" },
                if r.cpu_written_fault.load(Ordering::Relaxed) { "F" } else { "-" },
                if r.cpu_written_ds.load(Ordering::Relaxed) { "D" } else { "-" },
            );
            let cpu_r = format!(
                "{}{}{}",
                if r.cpu_read_wait.load(Ordering::Relaxed) { "wait," } else { "" },
                if r.cpu_read_readback.load(Ordering::Relaxed) { "rb," } else { "" },
                if r.copy_back_landed.load(Ordering::Relaxed) { "landed" } else { "none_obs" },
            );
            rows.push(format!(
                "  #{:<3} {:<12} {:#012x} {:8.2} MB prot={:#07x} flags={:#06x} attrs={:<10} role={:<17} gpuW={:<14} cpuW={} cpuR={} [tot copy={:.1} watch={:.1} cmp={:.1} back={:.1}]",
                r.id,
                r.alloc_kind.label(),
                r.base,
                r.size as f64 / 1_048_576.0,
                r.protect,
                r.xmem_flags,
                r.xalloc_attrs.map_or_else(|| "-".to_string(), |a| format!("{a:#x}")),
                r.role.name(),
                gpu_w,
                cpu_w,
                cpu_r,
                mb(r.shadow_copied_bytes.load(Ordering::Relaxed)),
                mb(r.watched_bytes.load(Ordering::Relaxed)),
                mb(r.compared_bytes.load(Ordering::Relaxed)),
                mb(r.copied_back_bytes.load(Ordering::Relaxed)),
            ));
        }
    });
    if !rows.is_empty() {
        tracing::info!(
            target: "leox_gpu::role_census",
            "role_census allocations (top {} by size/activity; cpuW=Watch/Fault/DStorage):\n{}",
            rows.len(),
            rows.join("\n")
        );
    }

    // 1b. Views/AliasViews live map summary (captures views added after the 8192 `all` cap).
    let mut vstats: std::collections::BTreeMap<(&'static str, &'static str), (usize, usize)> = std::collections::BTreeMap::new();
    with_store(|s| {
        for r in s.views.values() {
            let e = vstats.entry((r.alloc_kind.label(), r.role.name())).or_insert((0, 0));
            e.0 += 1;
            e.1 += r.size;
        }
    });
    if !vstats.is_empty() {
        let vtext: Vec<String> = vstats
            .into_iter()
            .map(|((k, role), (cnt, bytes))| format!("  {k:<10} {role:<18} count={cnt:>6} total={:8.2} MB", mb(bytes as u64)))
            .collect();
        tracing::info!(
            target: "leox_gpu::role_census",
            "role_census views summary:\n{}",
            vtext.join("\n")
        );
    }

    // 2. XMemAlloc summary by (AllocatorId, MemoryType).
    let mut xrows = Vec::new();
    for id in 0..256usize {
        for mt in 0..16usize {
            let b = &XALLOC_BUCKETS[id * 16 + mt];
            let calls = b.calls.load(Ordering::Relaxed);
            if calls > 0 {
                let bytes = b.bytes.load(Ordering::Relaxed);
                let max = b.max_size.load(Ordering::Relaxed);
                xrows.push((bytes, format!(
                    "  alloc_id={id:>3} mem_type={mt:#03x} ({:<17}) calls={calls:>7} total={:8.2} MB max={:7.2} MB",
                    classify_xalloc_memtype(mt as u8).name(),
                    mb(bytes),
                    mb(max),
                )));
            }
        }
    }
    xrows.sort_by_key(|r| std::cmp::Reverse(r.0));
    if !xrows.is_empty() {
        let text: Vec<String> = xrows.into_iter().take(32).map(|r| r.1).collect();
        tracing::info!(
            target: "leox_gpu::role_census",
            "role_census XMemAlloc buckets (top 32 by total bytes):\n{}",
            text.join("\n")
        );
    }
}
