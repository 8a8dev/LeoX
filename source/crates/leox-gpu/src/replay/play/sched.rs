//! 8A8 V0B: the frame sent out of order over two hardware queues (`--sched8a8 <file>`).
//!
//! The schedule (`test\sched8a8.py`, from the frame's exact read/write sets and its
//! barriers) names the compute dispatches that run on a compute queue of ours and, for any
//! command, the last command of the other queue it has to wait for. Everything else runs on the
//! direct queue in its recorded order. A recorded list is cut where its direct-queue part has to
//! wait for the compute queue, or signal it: the cut-off part starts again with every state
//! command the list had set so far (pipelines, root arguments, heaps, targets, viewports...),
//! never its work or barriers. A compute-queue dispatch gets the heaps and the compute bindings
//! in force at its place, then a full wait of its own queue, then the dispatch. Each queue signals
//! a fence after every part it runs; waits are on those fences. A submission's copies of what the
//! CPU wrote wait for the compute queue first (they may overwrite what it reads), the compute
//! queue's next work waits for them, and the frame's last list waits for the compute queue, so
//! the frame's time is the real one.

use std::cell::Cell;
use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::super::wire::Cmd;
use super::{Built, Player};

/// Where a command runs and what it waits for.
#[derive(Clone, Copy)]
pub(super) struct Place {
    pub on_b: bool,
    /// The command of the other queue it waits for: (list, index).
    pub wait: Option<(u32, u32)>,
}

pub(super) fn load(path: &Path) -> Result<HashMap<(u32, u32), (Place, String)>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("no 8A8 schedule at {}", path.display()))?;
    let mut all = HashMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 6 {
            continue;
        }
        let key = (f[0].parse()?, f[1].parse()?);
        let wait = if f[4] == "-" { None } else { Some((f[4].parse()?, f[5].parse()?)) };
        all.insert(key, (Place { on_b: f[2] != "A", wait }, f[3].to_owned()));
    }
    Ok(all)
}

/// One step of sending the frame.
pub(super) enum Op {
    A(ID3D12CommandList),
    B(ID3D12CommandList),
    SignalA(u64),
    SignalB(u64),
    /// The direct queue waits for the compute queue's fence to reach this.
    AWaitsB(u64),
    BWaitsA(u64),
}

/// The compute queue and the two fences; fence values grow over the runs from `base`.
pub(super) struct Queues {
    pub b: ID3D12CommandQueue,
    pub fence_a: ID3D12Fence,
    pub fence_b: ID3D12Fence,
    pub base: Cell<u64>,
    pub most: Cell<u64>,
    /// Compute lists (and their allocators), alive while the frame may run.
    pub keep: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
}

fn kind_of(c: &Cmd) -> &'static str {
    match c {
        Cmd::Dispatch { .. } => "Dispatch",
        Cmd::Indirect { .. } => "Indirect",
        Cmd::Barriers { .. } => "Barriers",
        _ => "other",
    }
}

/// Commands that set state a cut-off part of a list has to set again.
fn is_state(c: &Cmd) -> bool {
    matches!(
        c,
        Cmd::Pipeline { .. }
            | Cmd::RootSignature { .. }
            | Cmd::RootView { .. }
            | Cmd::Table { .. }
            | Cmd::Constants { .. }
            | Cmd::Heaps { .. }
            | Cmd::Targets { .. }
            | Cmd::VertexBuffers { .. }
            | Cmd::IndexBuffer { .. }
            | Cmd::Viewports { .. }
            | Cmd::Scissors { .. }
            | Cmd::Topology { .. }
            | Cmd::StencilRef { .. }
            | Cmd::BlendFactor { .. }
            | Cmd::DepthBounds { .. }
    )
}

/// Builds the ops of one submission. `lists` are its recorded lists, `first_list` the frame-wide
/// number of the first. A-side parts are timed lists (`Built`) pushed to `built`.
pub(super) struct Sender<'a> {
    pub sched: &'a HashMap<(u32, u32), (Place, String)>,
    pub ops: Vec<Op>,
    /// A parts closed so far in the frame (the fence value after part k is k + 1).
    pub a_parts: u64,
    pub b_parts: u64,
    /// Per command on A: the A part it lies in; per command on B: the B part.
    pub a_part_of: HashMap<(u32, u32), u64>,
    pub b_part_of: HashMap<(u32, u32), u64>,
    /// The highest values each queue has waited for already.
    pub a_waited: u64,
    pub b_waited: u64,
    pub mismatched: usize,
    pub moved: usize,
    pub waits: usize,
}

impl Player {
    fn compute_list(&self, q: &mut Queues) -> Result<ID3D12GraphicsCommandList> {
        // SAFETY: plain creation.
        unsafe {
            let a: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let l: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a, None)?;
            q.keep.push((a, l.clone()));
            Ok(l)
        }
    }

    pub(super) fn queues_8a8(&self) -> Result<Queues> {
        // SAFETY: plain creation.
        unsafe {
            let b: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })?;
            Ok(Queues {
                b,
                fence_a: self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                fence_b: self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                base: Cell::new(0),
                most: Cell::new(0),
                keep: Vec::new(),
            })
        }
    }

    /// The recorded lists of one submission, sent over both queues.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submission_8a8(
        &self,
        s: &mut Sender,
        q: &mut Queues,
        lists: &[Vec<Cmd>],
        first_list: u32,
        submit: usize,
        heap: &ID3D12QueryHeap,
        next: &mut u32,
        built: &mut Vec<Built>,
    ) -> Result<()> {
        let version = self.version_of.get(submit).copied().unwrap_or(0);
        let cast = |l: &ID3D12GraphicsCommandList| l.cast::<ID3D12CommandList>();
        for (j, cmds) in lists.iter().enumerate() {
            let list_no = first_list + j as u32;
            // State set so far in this recorded list (for cut-off parts), the compute bindings and heaps.
            let mut state: Vec<Cmd> = Vec::new();
            let mut compute: Vec<Cmd> = Vec::new();
            let mut heaps: Option<Cmd> = None;
            let mut a = Some(self.open(heap, next)?);
            let mut b: Option<ID3D12GraphicsCommandList> = None;
            for (k, c) in cmds.iter().enumerate() {
                let key = (list_no, k as u32);
                let place = match s.sched.get(&key) {
                    Some((p, kind)) if kind == kind_of(c) => Some(*p),
                    Some(_) => {
                        s.mismatched += 1;
                        None
                    }
                    None => None,
                };
                let on_b = place.is_some_and(|p| p.on_b) && matches!(c, Cmd::Dispatch { .. } | Cmd::Indirect { .. });
                let wait = place.and_then(|p| p.wait);
                if on_b {
                    // Its wait on A: the A part holding that command must be closed and signalled.
                    if let Some(w) = wait
                        && let Some(&part) = s.a_part_of.get(&w)
                    {
                        if part == s.a_parts {
                            // still open: close it here
                            let open = a.take().context("no open list")?;
                            built.push(self.close(open, heap, next, Vec::new())?);
                            s.ops.push(Op::A(cast(&built.last().unwrap().list)?));
                            s.a_parts += 1;
                            s.ops.push(Op::SignalA(s.a_parts));
                            a = Some(self.open(heap, next)?);
                            self.replay_state(&a.as_ref().unwrap().1, &state, version);
                        }
                        let need = part + 1;
                        if need > s.b_waited {
                            if let Some(l) = b.take() {
                                // SAFETY: an open list.
                                unsafe { l.Close()? };
                                s.ops.push(Op::B(cast(&l)?));
                                s.b_parts += 1;
                                s.ops.push(Op::SignalB(s.b_parts));
                            }
                            s.ops.push(Op::BWaitsA(need));
                            s.b_waited = need;
                            s.waits += 1;
                        }
                    }
                    if b.is_none() {
                        b = Some(self.compute_list(q)?);
                    }
                    let l = b.as_ref().unwrap();
                    // SAFETY: an open compute list; the frame's objects; compute commands only.
                    unsafe {
                        if let Some(h) = &heaps {
                            self.command(l, h, version);
                        }
                        for st in &compute {
                            self.command(l, st, version);
                        }
                        self.wait_for_all(l);
                        self.command(l, c, version);
                    }
                    s.b_part_of.insert(key, s.b_parts);
                    s.moved += 1;
                    continue;
                }
                // On A. Its wait on B: the B part holding that command must be closed and signalled.
                if let Some(w) = wait
                    && let Some(&part) = s.b_part_of.get(&w)
                {
                    if part == s.b_parts
                        && let Some(l) = b.take()
                    {
                        // SAFETY: an open list.
                        unsafe { l.Close()? };
                        s.ops.push(Op::B(cast(&l)?));
                        s.b_parts += 1;
                        s.ops.push(Op::SignalB(s.b_parts));
                    }
                    let need = part + 1;
                    if need > s.a_waited {
                        let open = a.take().context("no open list")?;
                        built.push(self.close(open, heap, next, Vec::new())?);
                        s.ops.push(Op::A(cast(&built.last().unwrap().list)?));
                        s.a_parts += 1;
                        s.ops.push(Op::SignalA(s.a_parts));
                        s.ops.push(Op::AWaitsB(need));
                        s.a_waited = need;
                        s.waits += 1;
                        a = Some(self.open(heap, next)?);
                        self.replay_state(&a.as_ref().unwrap().1, &state, version);
                    }
                }
                let l = &a.as_ref().unwrap().1;
                // SAFETY: an open list; the frame's objects.
                unsafe { self.command(l, c, version) };
                s.a_part_of.insert(key, s.a_parts);
                if is_state(c) {
                    state.push(c.clone());
                }
                match c {
                    Cmd::Heaps { .. } => heaps = Some(c.clone()),
                    Cmd::RootSignature { graphics: false, .. } => {
                        compute.retain(|c| matches!(c, Cmd::Pipeline { .. }));
                        compute.push(c.clone());
                    }
                    Cmd::Pipeline { .. } => {
                        compute.retain(|c| !matches!(c, Cmd::Pipeline { .. }));
                        compute.push(c.clone());
                    }
                    Cmd::Table { graphics: false, .. }
                    | Cmd::Constants { graphics: false, .. }
                    | Cmd::RootView { graphics: false, .. } => compute.push(c.clone()),
                    _ => {}
                }
            }
            // The recorded list ends: both sides close.
            let open = a.take().context("no open list")?;
            built.push(self.close(open, heap, next, Vec::new())?);
            s.ops.push(Op::A(cast(&built.last().unwrap().list)?));
            s.a_parts += 1;
            s.ops.push(Op::SignalA(s.a_parts));
            if let Some(l) = b.take() {
                // SAFETY: an open list.
                unsafe { l.Close()? };
                s.ops.push(Op::B(cast(&l)?));
                s.b_parts += 1;
                s.ops.push(Op::SignalB(s.b_parts));
            }
        }
        Ok(())
    }

    /// Before a submission's copies of what the CPU wrote: the direct queue waits for all the
    /// compute queue has done; after them the compute queue waits for the direct queue.
    pub(super) fn barrier_8a8(&self, s: &mut Sender, before: bool) {
        if before {
            if s.b_parts > s.a_waited {
                s.ops.push(Op::AWaitsB(s.b_parts));
                s.a_waited = s.b_parts;
            }
        } else if s.a_parts > s.b_waited {
            s.ops.push(Op::BWaitsA(s.a_parts));
            s.b_waited = s.a_parts;
        }
    }

    fn replay_state(&self, l: &ID3D12GraphicsCommandList, state: &[Cmd], version: usize) {
        for c in state {
            // SAFETY: an open list; state commands of the same recorded list.
            unsafe { self.command(l, c, version) };
        }
    }
}

/// Sends the ops in order; fence values are offset so they keep growing over runs.
pub(super) fn send(direct: &ID3D12CommandQueue, q: &Queues, ops: &[Vec<Op>]) -> Result<()> {
    let base = q.base.get();
    let mut most = 0u64;
    // Only the values some wait asks for are signalled (each signal ends a submission of its
    // queue: 400 of them cost ~9 ms of card gaps), and the lists between are sent together.
    let mut need_a = std::collections::HashSet::new();
    let mut need_b = std::collections::HashSet::new();
    for op in ops.iter().flatten() {
        match op {
            Op::BWaitsA(v) => {
                need_a.insert(*v);
            }
            Op::AWaitsB(v) => {
                need_b.insert(*v);
            }
            Op::SignalA(v) | Op::SignalB(v) => most = most.max(*v),
            _ => {}
        }
    }
    let mut pa: Vec<Option<ID3D12CommandList>> = Vec::new();
    let mut pb: Vec<Option<ID3D12CommandList>> = Vec::new();
    // SAFETY: closed lists whose last run has finished; live fences.
    unsafe {
        let flush = |queue: &ID3D12CommandQueue, p: &mut Vec<Option<ID3D12CommandList>>| {
            if !p.is_empty() {
                queue.ExecuteCommandLists(p);
                p.clear();
            }
        };
        for sub in ops {
        for op in sub {
            match op {
                Op::A(l) => pa.push(Some(l.clone())),
                Op::B(l) => pb.push(Some(l.clone())),
                Op::SignalA(v) if need_a.contains(v) => {
                    flush(direct, &mut pa);
                    direct.Signal(&q.fence_a, base + v)?;
                }
                Op::SignalB(v) if need_b.contains(v) => {
                    flush(&q.b, &mut pb);
                    q.b.Signal(&q.fence_b, base + v)?;
                }
                Op::SignalA(_) | Op::SignalB(_) => {}
                Op::AWaitsB(v) => {
                    flush(direct, &mut pa);
                    direct.Wait(&q.fence_b, base + v)?;
                }
                Op::BWaitsA(v) => {
                    flush(&q.b, &mut pb);
                    q.b.Wait(&q.fence_a, base + v)?;
                }
            }
        }
        // A submission's lists go together, as recorded (state decays between submissions).
        flush(direct, &mut pa);
        flush(&q.b, &mut pb);
        }
    }
    if most == 0 {
        bail!("8A8: nothing sent");
    }
    q.base.set(base + most + 1);
    q.most.set(most);
    Ok(())
}
