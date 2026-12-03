//! Cross-half UAV write-then-read ordering for console wave64 compute programs run as two
//! 32-lane host waves (ported from LeoX 8be4a73fc, where it lives in
//! `emit/lower/analysis.rs`).

use std::collections::{HashMap, HashSet};

use crate::gfx10::Fields;
use crate::ir::Program;
use crate::structure::{LaneExit, Structured};

/// Cross-half UAV write-then-read ordering plan for a console wave64 compute program
/// (`group > 32`) that may run as two 32-lane host waves.
#[derive(Default)]
pub(super) struct UavOrder {
    /// Whether any UAV load is reachable after a UAV store/atomic (or a UAV atomic after a plain
    /// UAV store) without an intervening convergent `s_barrier`.
    pub(super) needed: bool,
    /// Convergent `(block, inst)` sites that need a group+UAV barrier (`dx.op.barrier` mode
    /// `1 | 2`) before the instruction.
    pub(super) before_inst: HashSet<(usize, usize)>,
    /// Convergent IR blocks that need a group+UAV barrier (`dx.op.barrier` mode `1 | 2`) before
    /// exiting into a non-convergent successor that can reach a UAV load or atomic.
    pub(super) before_exit: Vec<bool>,
    /// Non-convergent `(block, inst)` sites reachable from a UAV write without passing through a
    /// convergent block: emit a UAV fence only (`dx.op.barrier` mode `2`), never a group sync.
    pub(super) fence_before_inst: HashSet<(usize, usize)>,
}

fn used_kind_of<'a>(
    native: &'a crate::native::NativeProgram,
    scalar: &HashMap<crate::resource::Site, crate::resource::Address>,
    src: &crate::resource::Source,
) -> Option<&'a crate::native::UsedResource> {
    use crate::native::RootType;
    use crate::resource::Source;
    if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } =
        src
    {
        return used_kind_of(native, scalar, args.first()?);
    }
    if let Source::LanePhi { args, .. } = src {
        return args.iter().flatten().find_map(|a| used_kind_of(native, scalar, a));
    }
    if let Source::Built { address, .. } = src {
        let rp = native.layout.get(address.param)?;
        return native
            .used
            .iter()
            .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
    }
    let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
        return None;
    };
    let a = scalar.get(load)?;
    let rp = native.layout.get(a.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    let dword = (a.offset / 4) + u32::from(*first);
    native
        .used
        .iter()
        .filter(|u| {
            u.root == RootType::Table
                && u.user_data == rp.user_data
                && u.table_offset_dwords <= dword
        })
        .max_by_key(|u| u.table_offset_dwords)
}

/// Computes minimal cross-half UAV write-then-read barrier sites for `p`.
///
/// `conv[b]` is true when every thread of the thread group is guaranteed to reach IR block `b`,
/// so a group+UAV barrier (`dx.op.barrier(1 | 2)`) there cannot deadlock.
pub(super) fn uav_order(
    p: &Program,
    st: &Structured,
    native: &crate::native::NativeProgram,
    res: &crate::resource::Resources,
    conv: &[bool],
    fence_only: &HashSet<usize>,
) -> UavOrder {
    use crate::native::{ResourceType, RootType};
    use crate::resource::{CODE, MEMORY, Role, Site};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Op {
        Read,
        Write,
        Atomic,
        Sync,
    }

    let n = st.exits.len().min(p.blocks.len());
    if n == 0 {
        return UavOrder::default();
    }
    let scalar: HashMap<Site, crate::resource::Address> = res.scalar.iter().copied().collect();
    let descriptors: HashMap<(Site, bool), &crate::resource::Source> = res
        .descriptors
        .iter()
        .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
        .collect();

    let is_uav_descriptor = |site: Site| -> bool {
        descriptors
            .get(&(site, false))
            .copied()
            .and_then(|src| used_kind_of(native, &scalar, src))
            .is_some_and(|u| u.kind == ResourceType::Uav)
    };

    let mut ops: Vec<Vec<(usize, Op)>> = vec![Vec::new(); n];
    let mut has_write = false;
    let mut has_atomic = false;
    let mut has_read = false;

    for (b, blk) in p.blocks.iter().enumerate().take(n) {
        for (i, inst) in blk.insts.iter().enumerate() {
            let name = inst.name();
            let op = match &inst.fields {
                Fields::Sopp { .. } if name == "s_barrier" && !fence_only.contains(&b) => {
                    Some(Op::Sync)
                }
                Fields::Buffer { lds: false, .. } => {
                    if name.contains("store") {
                        Some(Op::Write)
                    } else if name.contains("atomic") {
                        Some(Op::Atomic)
                    } else if (name.starts_with("buffer_load_")
                        || name.starts_with("tbuffer_load_"))
                        && is_uav_descriptor((b, i))
                    {
                        Some(Op::Read)
                    } else {
                        None
                    }
                }
                Fields::Image { .. } => {
                    if name.starts_with("image_store") {
                        Some(Op::Write)
                    } else if name.starts_with("image_atomic_") {
                        Some(Op::Atomic)
                    } else if name.starts_with("image_load") && is_uav_descriptor((b, i)) {
                        Some(Op::Read)
                    } else {
                        None
                    }
                }
                Fields::Flat { lds: false, .. } if name.starts_with("global_") => {
                    if name.starts_with("global_load_") {
                        let is_mutable = scalar.get(&(b, i)).is_some_and(|a| {
                            if a.param == CODE {
                                false
                            } else if a.param == MEMORY {
                                true
                            } else {
                                native.layout.get(a.param).is_some_and(|rp| {
                                    native.used.iter().any(|u| {
                                        u.root == RootType::Descriptor
                                            && u.user_data == rp.user_data
                                            && u.kind == ResourceType::Uav
                                    })
                                })
                            }
                        });
                        is_mutable.then_some(Op::Read)
                    } else if name.starts_with("global_atomic_") {
                        Some(Op::Atomic)
                    } else {
                        Some(Op::Write)
                    }
                }
                Fields::Smem { .. }
                    if name.starts_with("s_load_dword")
                        && scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) =>
                {
                    Some(Op::Read)
                }
                _ => None,
            };
            if let Some(op) = op {
                match op {
                    Op::Write => has_write = true,
                    Op::Atomic => has_atomic = true,
                    Op::Read => has_read = true,
                    Op::Sync => {}
                }
                ops[b].push((i, op));
            }
        }
    }

    if (!has_write && !has_atomic) || (!has_read && !(has_write && has_atomic)) {
        return UavOrder::default();
    }

    let is_conv = |b: usize| conv.get(b).copied().unwrap_or(false);
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indirect = false;
    for (b, e) in st.exits.iter().enumerate().take(n) {
        match *e {
            LaneExit::Jump(t) if t < n => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                if taken < n {
                    succ[b].push(taken);
                }
                if not_taken < n {
                    succ[b].push(not_taken);
                }
            }
            LaneExit::Indirect => {
                indirect = true;
                break;
            }
            _ => {}
        }
    }

    if indirect {
        let mut fence_before_inst = HashSet::new();
        for (b, block_ops) in ops.iter().enumerate() {
            for &(i, op) in block_ops {
                if op == Op::Read || (op == Op::Atomic && has_write) {
                    fence_before_inst.insert((b, i));
                }
            }
        }
        return UavOrder {
            needed: !fence_before_inst.is_empty(),
            before_inst: HashSet::new(),
            before_exit: Vec::new(),
            fence_before_inst,
        };
    }

    // For non-convergent blocks: whether a UAV read or atomic is reachable via non-convergent
    // blocks without first passing through a convergent block or convergent `s_barrier`.
    let mut local_read = vec![false; n];
    let mut local_atomic = vec![false; n];
    let mut passes_through = vec![false; n];
    for b in 0..n {
        if is_conv(b) {
            continue;
        }
        let mut hit_sync = false;
        for &(_, op) in &ops[b] {
            match op {
                Op::Sync => {
                    hit_sync = true;
                    break;
                }
                Op::Read => local_read[b] = true,
                Op::Atomic => local_atomic[b] = true,
                Op::Write => {}
            }
        }
        passes_through[b] = !hit_sync;
    }
    let mut div_reads_any = local_read;
    let mut div_reads_atomic = local_atomic;
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if is_conv(b) || !passes_through[b] {
                continue;
            }
            let r = succ[b].iter().any(|&t| !is_conv(t) && div_reads_any[t]);
            let a = succ[b].iter().any(|&t| !is_conv(t) && div_reads_atomic[t]);
            if r && !div_reads_any[b] {
                div_reads_any[b] = true;
                changed = true;
            }
            if a && !div_reads_atomic[b] {
                div_reads_atomic[b] = true;
                changed = true;
            }
        }
    }

    let rpo: Vec<usize> = crate::ir::reverse_postorder(&p.blocks)
        .into_iter()
        .filter(|&b| b < n)
        .collect();
    let mut before_inst: HashSet<(usize, usize)> = HashSet::new();
    let mut before_exit = vec![false; n];
    let mut in_state: Vec<(bool, bool)>;

    loop {
        in_state = vec![(false, false); n];
        let mut df_changed = true;
        while df_changed {
            df_changed = false;
            for &b in &rpo {
                let (mut ds, mut da) = in_state[b];
                for &(i, op) in &ops[b] {
                    match op {
                        Op::Sync => {
                            ds = false;
                            da = false;
                        }
                        Op::Read => {
                            if before_inst.contains(&(b, i)) {
                                ds = false;
                                da = false;
                            }
                        }
                        Op::Atomic => {
                            if before_inst.contains(&(b, i)) {
                                ds = false;
                            }
                            da = true;
                        }
                        Op::Write => {
                            ds = true;
                        }
                    }
                }
                if before_exit[b] {
                    ds = false;
                    da = false;
                }
                if ds || da {
                    for &t in &succ[b] {
                        let prev = in_state[t];
                        let next = (prev.0 || ds, prev.1 || da);
                        if next != prev {
                            in_state[t] = next;
                            df_changed = true;
                        }
                    }
                }
            }
        }

        let mut added = false;
        for &b in &rpo {
            if !is_conv(b) {
                continue;
            }
            let (mut ds, mut da) = in_state[b];
            for &(i, op) in &ops[b] {
                match op {
                    Op::Sync => {
                        ds = false;
                        da = false;
                    }
                    Op::Read => {
                        if before_inst.contains(&(b, i)) {
                            ds = false;
                            da = false;
                        } else if ds || da {
                            before_inst.insert((b, i));
                            ds = false;
                            da = false;
                            added = true;
                        }
                    }
                    Op::Atomic => {
                        if before_inst.contains(&(b, i)) {
                            ds = false;
                        } else if ds {
                            before_inst.insert((b, i));
                            ds = false;
                            added = true;
                        }
                        da = true;
                    }
                    Op::Write => {
                        ds = true;
                    }
                }
            }
            if !before_exit[b]
                && (ds || da)
                && succ[b]
                    .iter()
                    .any(|&t| !is_conv(t) && (div_reads_any[t] || ds && div_reads_atomic[t]))
            {
                before_exit[b] = true;
                added = true;
            }
            if added {
                break;
            }
        }
        if !added {
            break;
        }
    }

    let mut fence_before_inst = HashSet::new();
    for &b in &rpo {
        if is_conv(b) {
            continue;
        }
        let (mut ds, mut da) = in_state[b];
        for &(i, op) in &ops[b] {
            match op {
                Op::Sync => {
                    ds = false;
                    da = false;
                }
                Op::Read => {
                    if ds || da {
                        fence_before_inst.insert((b, i));
                        ds = false;
                        da = false;
                    }
                }
                Op::Atomic => {
                    if ds {
                        fence_before_inst.insert((b, i));
                        ds = false;
                    }
                    da = true;
                }
                Op::Write => {
                    ds = true;
                }
            }
        }
    }

    let needed = !before_inst.is_empty()
        || before_exit.iter().any(|&x| x)
        || !fence_before_inst.is_empty();
    UavOrder {
        needed,
        before_inst,
        before_exit,
        fence_before_inst,
    }
}
