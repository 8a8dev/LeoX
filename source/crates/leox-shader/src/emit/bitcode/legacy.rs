//! The console's legacy multiply (`v_mul_legacy_f32`: 0 x anything = 0, even
//! an infinity or no number) checked once per chain instead of once per
//! multiply (`LEOX_LEGACY_CHAIN=1`).
//!
//! The lowering writes each legacy multiply as `select(z, +0, a * b)`, `z` a
//! test of `a` and/or `b` for zero: three or four instructions where the
//! console has one, and the heavy shaders have hundreds. Where `z` holds, the
//! plain product `a * b` is a zero (of either sign) or no number; elsewhere it
//! is the legacy product. Adds, subtracts, multiplies and multiply-adds carry
//! a no-number on, and a zero of either sign can only change a result that is
//! itself a zero. So in a chain of legacy multiplies and those operations, run
//! with plain products, every result that comes out a number other than zero
//! is the exact result; a chain whose results are all such takes them, any
//! other runs the original exact code in a branch of its own. Nothing is
//! assumed of the title's data: exact by construction.

use super::{Bin, Module, Op, Term, V, pred};
use std::collections::{HashMap, HashSet};

/// Where a value is used.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    Inst(u32),
    Term(usize),
}

/// A legacy multiply as the lowering writes it: the select, the product, and
/// the zero test's instructions.
struct Macro {
    select: u32,
    product: u32,
    test: Vec<u32>,
}

/// What [`Module::legacy_chains`] did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChainStats {
    /// Legacy multiplies found, and how many now run unchecked on the fast way.
    pub found: u32,
    pub unchecked: u32,
    /// Chains made (a branch each), and chains given up (an odd use).
    pub chains: u32,
    pub refused: u32,
    /// Of those: a test used elsewhere; a value used before the chain ends.
    pub refused_test: u32,
    pub refused_early: u32,
}

/// Since the start: legacy multiplies found, unchecked, chains, refused.
static TOTALS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

pub(crate) fn count(s: ChainStats) {
    use std::sync::atomic::Ordering::Relaxed;
    for (k, n) in [s.found, s.unchecked, s.chains, s.refused, s.refused_test, s.refused_early].into_iter().enumerate() {
        TOTALS[k].fetch_add(u64::from(n), Relaxed);
    }
}

/// [`count`]'s totals: found, unchecked, chains, refused (all; a test used
/// elsewhere; a value used before the chain ends).
pub fn totals() -> [u64; 6] {
    TOTALS.each_ref().map(|t| t.load(std::sync::atomic::Ordering::Relaxed))
}

/// `LEOX_LEGACY_CHAIN=1` (off by default; in the shader cache key).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LEOX_LEGACY_CHAIN").is_ok_and(|v| v.trim() == "1"))
}

/// The fewest legacy multiplies a chain must have to be worth its test and
/// branch (two compares, an or, a branch, a join): `LEOX_LEGACY_CHAIN_LEAST`
/// (default 2; in the shader cache key).
fn least() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("LEOX_LEGACY_CHAIN_LEAST").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2).max(2))
}
const LEAST: usize = 2;

fn operands(op: &Op) -> Vec<V> {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => vec![*a, *b],
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => vec![*v],
        Op::Select(c, t, f) => vec![*c, *t, *f],
        Op::Call(_, args) => args.clone(),
        Op::Phi(ins) => ins.iter().map(|(v, _)| *v).collect(),
        Op::Gep(_, p, idx) => std::iter::once(*p).chain(idx.iter().copied()).collect(),
        Op::Store(p, v) | Op::AtomicRmw(_, p, v) => vec![*p, *v],
        Op::CmpXchg(p, e, n) => vec![*p, *e, *n],
    }
}

fn map_op(op: &mut Op, f: &impl Fn(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(c, t, e) => {
            *c = f(*c);
            *t = f(*t);
            *e = f(*e);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(ins) => ins.iter_mut().for_each(|(v, _)| *v = f(*v)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
        Op::Store(p, v) | Op::AtomicRmw(_, p, v) => {
            *p = f(*p);
            *v = f(*v);
        }
        Op::CmpXchg(p, e, n) => {
            *p = f(*p);
            *e = f(*e);
            *n = f(*n);
        }
    }
}

impl Module {
    fn is_float(&self, v: V) -> bool {
        self.types[self.type_of(v).0 as usize] == super::TypeDef::Float
    }

    fn is_pos_zero(&self, v: V) -> bool {
        matches!(v, V::Const(i) if matches!(self.consts[i as usize], (t, super::Const::Float(0)) if self.types[t.0 as usize] == super::TypeDef::Float))
    }

    /// The `dx.op` number of a call of a float `dx.op` function.
    fn float_op(&self, i: u32) -> Option<u64> {
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let name = &self.funcs[*f as usize].name;
        if !name.starts_with("dx.op.") || !name.ends_with(".f32") {
            return None;
        }
        self.int_k(*args.first()?).map(|(_, k)| k)
    }

    /// The instructions of a zero test of `a` and/or `b` at `z`, as
    /// `Lower::legacy_mul` writes it: `x == 0` (`x` = `a`, `b`, or
    /// `min(|a|, |b|)`), or the or of two such.
    fn zero_test(&self, z: V, a: V, b: V, depth: u8) -> Option<Vec<u32>> {
        let V::Inst(i) = z else { return None };
        match &self.insts[i as usize].op {
            Op::Cmp(pred::OEQ, x, y) => {
                let x = if self.is_pos_zero(*y) || self.float_k(*y) == Some(0.0) {
                    *x
                } else if self.float_k(*x) == Some(0.0) {
                    *y
                } else {
                    return None;
                };
                if x == a || x == b {
                    return Some(vec![i]);
                }
                // min(|a|, |b|)
                let V::Inst(m) = x else { return None };
                if self.float_op(m) != Some(36) {
                    return None;
                }
                let Op::Call(_, args) = &self.insts[m as usize].op else { return None };
                let abs_of = |v: V| -> Option<(u32, V)> {
                    let V::Inst(k) = v else { return None };
                    if self.float_op(k) != Some(6) {
                        return None;
                    }
                    let Op::Call(_, args) = &self.insts[k as usize].op else { return None };
                    Some((k, *args.get(1)?))
                };
                let (p, pa) = abs_of(*args.get(1)?)?;
                let (q, qa) = abs_of(*args.get(2)?)?;
                if (pa, qa) == (a, b) || (pa, qa) == (b, a) {
                    Some(vec![i, m, p, q])
                } else {
                    None
                }
            }
            Op::Bin(Bin::Or, l, r) if depth > 0 => {
                let mut l = self.zero_test(*l, a, b, depth - 1)?;
                let r = self.zero_test(*r, a, b, depth - 1)?;
                l.extend(r);
                l.push(i);
                Some(l)
            }
            _ => None,
        }
    }

    /// Whether an instruction can move later in its block: no effect, no
    /// read of memory or of other lanes, not a join.
    fn movable(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => super::opt::effect(&self.funcs[*f as usize]) == super::opt::Effect::Pure,
            _ => false,
        }
    }

    fn legacy_macro(&self, i: u32) -> Option<Macro> {
        let Op::Select(z, t, f) = &self.insts[i as usize].op else { return None };
        if !self.is_pos_zero(*t) {
            return None;
        }
        let V::Inst(m) = *f else { return None };
        let Op::Bin(Bin::Mul, a, b) = &self.insts[m as usize].op else { return None };
        if !self.is_float(*f) {
            return None;
        }
        let test = self.zero_test(*z, *a, *b, 1)?;
        Some(Macro { select: i, product: m, test })
    }

    /// An operation that carries a no-number on and turns a zero of either
    /// sign into a zero, the same number, or no number: float add, subtract,
    /// multiply, multiply-add, absolute value. (Not minimum, maximum or
    /// saturate: they drop a no-number.)
    fn carries(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, _) => self.is_float(*a),
            Op::Call(..) => matches!(self.float_op(i), Some(46 | 6)),
            _ => false,
        }
    }

    fn uses(&self) -> (Vec<Vec<Use>>, Vec<Option<(usize, usize)>>) {
        let n = self.insts.len();
        let mut uses = vec![Vec::new(); n];
        let mut at = vec![None; n];
        for (b, block) in self.blocks.iter().enumerate() {
            for (k, &i) in block.phis.iter().chain(block.body.iter()).enumerate() {
                at[i as usize] = Some((b, k));
                for v in operands(&self.insts[i as usize].op) {
                    if let V::Inst(d) = v {
                        uses[d as usize].push(Use::Inst(i));
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(d), ..)) = block.term {
                uses[d as usize].push(Use::Term(b));
            }
        }
        (uses, at)
    }

    /// [`on`]: rewrites chains of legacy multiplies to run plain, with one
    /// test and the exact code in a branch (see the module's text).
    pub(crate) fn legacy_chains(&mut self) -> ChainStats {
        let mut stats = ChainStats::default();
        stats.found = (0..self.insts.len() as u32).filter(|&i| self.legacy_macro(i).is_some()).count() as u32;
        if stats.found < LEAST as u32 {
            return stats;
        }
        let mut done: HashSet<u32> = HashSet::new();
        let mut work: Vec<usize> = (0..self.blocks.len()).collect();
        let mut rounds = 0u32;
        let (mut uses, mut at) = self.uses();
        let mut stale = false;
        while let Some(b) = work.pop() {
            rounds += 1;
            if rounds > 100_000 {
                break;
            }
            if self.blocks[b].body.len() < 2 * LEAST {
                continue;
            }
            if stale {
                (uses, at) = self.uses();
                stale = false;
            }
            let Some((chain, roots, moved)) = self.find_chain(b, &uses, &at, &mut done, &mut stats) else { continue };
            stale = true;
            stats.unchecked += chain.iter().filter(|&&i| self.legacy_macro(i).is_some()).count() as u32;
            let j = self.split_chain(b, &chain, &roots, &moved, &uses);
            stats.chains += 1;
            // Both halves again: other chains before it stayed in `b`, those
            // after it are in the join now.
            work.push(b);
            work.push(j);
        }
        stats
    }

    /// The next chain of block `b` worth rewriting: its members in block order,
    /// and its roots (values of it used outside it).
    fn find_chain(
        &self,
        b: usize,
        uses: &[Vec<Use>],
        at: &[Option<(usize, usize)>],
        done: &mut HashSet<u32>,
        stats: &mut ChainStats,
    ) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let body = self.blocks[b].body.clone();
        let pos = |i: u32| at[i as usize].filter(|&(bb, _)| bb == b).map(|(_, k)| k);
        // The block's macros, and which instructions belong to which.
        let mut macros: Vec<Macro> = Vec::new();
        let mut owner: HashMap<u32, Vec<usize>> = HashMap::new();
        for &i in &body {
            if let Some(m) = self.legacy_macro(i)
                && pos(m.product).is_some()
                && m.test.iter().all(|&t| pos(t).is_some())
            {
                let k = macros.len();
                for x in std::iter::once(m.select).chain(std::iter::once(m.product)).chain(m.test.iter().copied()) {
                    owner.entry(x).or_default().push(k);
                }
                macros.push(m);
            }
        }
        for (start, first) in macros.iter().enumerate() {
            if done.contains(&first.select) {
                continue;
            }
            let mut members: HashSet<u32> = HashSet::new();
            // Values: products, selects and what carries them (tests are not).
            let mut values: Vec<u32> = Vec::new();
            let mut taken: HashSet<usize> = HashSet::new();
            let mut queue = vec![start];
            let mut k = 0;
            loop {
                while let Some(mk) = queue.pop() {
                    if !taken.insert(mk) {
                        continue;
                    }
                    let m = &macros[mk];
                    members.extend(std::iter::once(m.select).chain(std::iter::once(m.product)).chain(m.test.iter().copied()));
                    values.push(m.product);
                    values.push(m.select);
                }
                if k >= values.len() {
                    break;
                }
                let x = values[k];
                k += 1;
                for u in &uses[x as usize] {
                    let Use::Inst(u) = *u else { continue };
                    if members.contains(&u) || pos(u).is_none() {
                        continue;
                    }
                    if let Some(ms) = owner.get(&u) {
                        queue.extend(ms.iter().copied());
                    } else if self.carries(u) {
                        members.insert(u);
                        values.push(u);
                    }
                }
            }
            for &i in &members {
                done.insert(i);
            }
            if taken.len() < least() {
                continue;
            }
            let mut value_set: HashSet<u32> = values.iter().copied().collect();
            // A test's |x| of a chain value is a chain value too (it carries).
            for &t in &members {
                if !value_set.contains(&t)
                    && self.carries(t)
                    && operands(&self.insts[t as usize].op).iter().any(|o| matches!(o, V::Inst(o) if value_set.contains(o)))
                {
                    value_set.insert(t);
                }
            }
            let value_set = value_set;
            let used_outside = |i: u32, members: &HashSet<u32>| {
                uses[i as usize].iter().any(|u| !matches!(u, Use::Inst(w) if members.contains(w)))
            };
            // Tests also used elsewhere (the clean-up merges equal ones) stay
            // where they are, with the tests they read: they read nothing
            // the chain computes, or the chain is given up.
            let mut stay: HashSet<u32> = HashSet::new();
            // (So do tests the values read too: the merged |a| of a test
            // and of the arithmetic, read on the fast way.)
            let read_by_values = |i: u32| {
                uses[i as usize]
                    .iter()
                    .any(|u| matches!(u, Use::Inst(w) if value_set.contains(w) && self.legacy_macro(*w).is_none()))
            };
            let mut stack: Vec<u32> = members
                .iter()
                .copied()
                .filter(|&i| !value_set.contains(&i) && (used_outside(i, &members) || read_by_values(i)))
                .collect();
            let mut ok = true;
            while let Some(t) = stack.pop() {
                if !stay.insert(t) {
                    continue;
                }
                for o in operands(&self.insts[t as usize].op) {
                    if let V::Inst(o) = o
                        && members.contains(&o)
                    {
                        if value_set.contains(&o) {
                            ok = false;
                        } else {
                            stack.push(o);
                        }
                    }
                }
            }
            if !ok {
                stats.refused += 1;
                stats.refused_test += 1;
                continue;
            }
            members.retain(|i| !stay.contains(i));
            let last = members.iter().filter_map(|&i| pos(i)).max()?;
            // What reads the chain's values before it ends moves to after it
            // (into the join), with what reads that before it ends: plain
            // arithmetic and pure calls only.
            let mut moved: HashSet<u32> = HashSet::new();
            let mut stack: Vec<u32> = Vec::new();
            for &i in members.iter().filter(|i| value_set.contains(i)) {
                for u in &uses[i as usize] {
                    if let Use::Inst(w) = *u
                        && !members.contains(&w)
                        && pos(w).is_some_and(|p| p <= last)
                    {
                        stack.push(w);
                    }
                }
            }
            while let Some(w) = stack.pop() {
                if moved.contains(&w) {
                    continue;
                }
                if !self.movable(w) {
                    ok = false;
                    break;
                }
                moved.insert(w);
                for u in &uses[w as usize] {
                    if let Use::Inst(x) = *u
                        && !members.contains(&x)
                        && pos(x).is_some_and(|p| p <= last)
                    {
                        stack.push(x);
                    }
                }
            }
            // What moves must not feed the chain back (it would pass through
            // something that is not arithmetic).
            if ok
                && members.iter().any(|&i| {
                    operands(&self.insts[i as usize].op).iter().any(|o| matches!(o, V::Inst(o) if moved.contains(o)))
                })
            {
                ok = false;
            }
            if !ok {
                stats.refused += 1;
                stats.refused_early += 1;
                continue;
            }
            let mut roots = Vec::new();
            for &i in &members {
                if !used_outside(i, &members) {
                    continue;
                }
                // (Only values can be: every test left is the chain's own.)
                if !value_set.contains(&i) || !self.is_float(V::Inst(i)) {
                    ok = false;
                    break;
                }
                roots.push(i);
            }
            if !ok || roots.is_empty() {
                stats.refused += 1;
                stats.refused_test += 1;
                continue;
            }
            let mut chain: Vec<u32> = members.into_iter().collect();
            chain.sort_by_key(|&i| pos(i));
            roots.sort_by_key(|&i| pos(i));
            let mut moved: Vec<u32> = moved.into_iter().collect();
            moved.sort_by_key(|&i| pos(i));
            return Some((chain, roots, moved));
        }
        None
    }

    /// Splits block `b` around `chain`: `b` keeps what is not the chain and
    /// computes it the fast way, tests its roots, and branches to the join
    /// or to a block with the chain as it was (exact); the join takes each
    /// root by a phi and has what followed the chain. The join's number.
    fn split_chain(&mut self, b: usize, chain: &[u32], roots: &[u32], moved: &[u32], uses: &[Vec<Use>]) -> usize {
        let members: HashSet<u32> = chain.iter().copied().collect();
        let moving: HashSet<u32> = moved.iter().copied().collect();
        let body = std::mem::take(&mut self.blocks[b].body);
        let last = body.iter().rposition(|i| members.contains(i)).expect("a chain in its block");
        let slow = self.new_block();
        let join = self.new_block();
        self.blocks[join].body = moved.iter().copied().chain(body[last + 1..].iter().copied()).collect();
        self.blocks[join].term = self.blocks[b].term.take();
        self.blocks[slow].body = chain.to_vec();
        self.blocks[slow].term = Some(Term::Br(join));
        self.blocks[b].body = body[..=last].iter().copied().filter(|i| !members.contains(i) && !moving.contains(i)).collect();
        // The fast way: products and what carries them, plain.
        let mut fast: HashMap<V, V> = HashMap::new();
        for &i in chain {
            if let Some(m) = self.legacy_macro(i) {
                let p = fast.get(&V::Inst(m.product)).copied().unwrap_or(V::Inst(m.product));
                fast.insert(V::Inst(i), p);
                continue;
            }
            if self.carries(i) || matches!(self.insts[i as usize].op, Op::Bin(Bin::Mul, ..)) && self.is_float(V::Inst(i)) {
                let mut op = self.insts[i as usize].op.clone();
                map_op(&mut op, &|v| fast.get(&v).copied().unwrap_or(v));
                let ty = self.insts[i as usize].ty;
                let v = self.push(b, ty, op);
                fast.insert(V::Inst(i), v);
            }
            // (Tests: not on the fast way.)
        }
        // A root is taken from the fast way where it is a number other than 0.
        let zero = self.f32(0);
        let mut ok: Option<V> = None;
        for &r in roots {
            let f = fast[&V::Inst(r)];
            let lt = self.cmp(b, pred::OLT, f, zero);
            let gt = self.cmp(b, pred::OGT, f, zero);
            let this = self.bin(b, Bin::Or, lt, gt);
            ok = Some(match ok {
                Some(o) => self.bin(b, Bin::And, o, this),
                None => this,
            });
        }
        self.blocks[b].term = Some(Term::CondBr(ok.expect("roots"), join, slow));
        // Each root by a phi in the join; its uses outside the chain read it.
        let mut by: HashMap<V, V> = HashMap::new();
        for &r in roots {
            let ty = self.insts[r as usize].ty;
            let phi = self.phi(join, ty);
            self.set_phi(phi, vec![(fast[&V::Inst(r)], b), (V::Inst(r), slow)]);
            by.insert(V::Inst(r), phi);
        }
        let phis: HashSet<u32> = by.values().filter_map(|v| if let V::Inst(i) = v { Some(*i) } else { None }).collect();
        for &r in roots {
            for u in &uses[r as usize] {
                if let Use::Inst(w) = *u
                    && !members.contains(&w)
                    && !phis.contains(&w)
                {
                    let mut op = self.insts[w as usize].op.clone();
                    map_op(&mut op, &|v| by.get(&v).copied().unwrap_or(v));
                    self.insts[w as usize].op = op;
                }
            }
        }
        // The blocks after: they are reached from the join now.
        let succ: Vec<usize> = match self.blocks[join].term {
            Some(Term::Br(t)) => vec![t],
            Some(Term::CondBr(_, t, f)) => vec![t, f],
            _ => vec![],
        };
        for s in succ {
            let phis_s = self.blocks[s].phis.clone();
            for p in phis_s {
                if let Op::Phi(ins) = &mut self.insts[p as usize].op {
                    for (_, from) in ins.iter_mut() {
                        if *from == b {
                            *from = join;
                        }
                    }
                }
            }
        }
        join
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Const, Module, Op, Term, V, pred};

    /// A program of `n` legacy multiplies over eight float inputs, joined
    /// by adds, subtracts, multiplies and multiply-adds, as the lowering
    /// writes them (all three test forms), its values stored as outputs.
    fn program(seed: u64, n: usize) -> Module {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |k: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % k
        };
        let mut m = Module::default();
        let f32t = m.float();
        let i32t = m.int(32);
        let void = m.void();
        let un = m.func_ty(f32t, vec![i32t, f32t]);
        let bin = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let ter = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let input = m.func_ty(f32t, vec![i32t, i32t]);
        let out = m.func_ty(void, vec![i32t, i32t, f32t]);
        for t in [un, bin, ter, input, out] {
            m.ptr(t);
        }
        let unary = m.function("dx.op.unary.f32", un, Some(Attr::ReadNone), false);
        let binary = m.function("dx.op.binary.f32", bin, Some(Attr::ReadNone), false);
        let tertiary = m.function("dx.op.tertiary.f32", ter, Some(Attr::ReadNone), false);
        let load = m.function("dx.op.loadInput.f32", input, Some(Attr::ReadNone), false);
        let store = m.function("dx.op.storeOutput.f32", out, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let mut vals: Vec<V> = Vec::new();
        for k in 0..8 {
            let op = m.i32(4);
            let at = m.i32(k);
            vals.push(m.call(b, load, vec![op, at]));
        }
        let zero = m.f32(0);
        let mut outs = 0u32;
        let mut late: Vec<V> = Vec::new();
        for _ in 0..n {
            let a = vals[next(vals.len() as u64) as usize];
            let c = vals[next(vals.len() as u64) as usize];
            let prod = m.bin(b, Bin::Mul, a, c);
            let z = match next(3) {
                0 => {
                    let az = m.cmp(b, pred::OEQ, a, zero);
                    let cz = m.cmp(b, pred::OEQ, c, zero);
                    m.bin(b, Bin::Or, az, cz)
                }
                1 => {
                    let k6 = m.i32(6);
                    let fa = m.call(b, unary, vec![k6, a]);
                    let fc = m.call(b, unary, vec![k6, c]);
                    let k36 = m.i32(36);
                    let mn = m.call(b, binary, vec![k36, fa, fc]);
                    // The arithmetic reads a test's |a| too, as after merging.
                    if next(3) == 0 {
                        vals.push(fa);
                    }
                    m.cmp(b, pred::OEQ, mn, zero)
                }
                _ => m.cmp(b, pred::OEQ, c, zero),
            };
            let s = m.select(b, z, zero, prod);
            vals.push(s);
            // What carries it on.
            let o = vals[next(vals.len() as u64) as usize];
            let v = match next(5) {
                0 => m.bin(b, Bin::Add, s, o),
                1 => m.bin(b, Bin::Sub, o, s),
                2 => m.bin(b, Bin::Mul, s, o),
                3 => {
                    let k46 = m.i32(46);
                    let p = vals[next(vals.len() as u64) as usize];
                    m.call(b, tertiary, vec![k46, s, o, p])
                }
                _ => s,
            };
            vals.push(v);
            // Pure reads of it before the chain ends, kept to the end.
            match next(6) {
                0 => {
                    let k36 = m.i32(36);
                    let o2 = vals[next(vals.len() as u64) as usize];
                    late.push(m.call(b, binary, vec![k36, v, o2]));
                }
                1 => {
                    let o2 = vals[next(vals.len() as u64) as usize];
                    let c2 = m.cmp(b, pred::OGT, v, o2);
                    let sel = m.select(b, c2, v, o2);
                    late.push(sel);
                    // Sometimes fed back into the arithmetic.
                    if next(2) == 0 {
                        vals.push(sel);
                    }
                }
                _ => {}
            }
            if next(4) == 0 {
                let k5 = m.i32(5);
                let at = m.i32(outs);
                outs += 1;
                m.call(b, store, vec![k5, at, v]);
            }
        }
        late.push(*vals.last().unwrap());
        for v in late {
            let k5 = m.i32(5);
            let at = m.i32(outs);
            outs += 1;
            m.call(b, store, vec![k5, at, v]);
        }
        m.terminate(b, Term::Ret);
        m
    }

    /// Runs `m` on `inputs`: the outputs stored, as bits.
    fn run(m: &Module, inputs: &[f32; 8]) -> Vec<(u64, u32)> {
        let mut vals: Vec<u64> = vec![0; m.insts.len()];
        let mut outs = Vec::new();
        let f = |x: u64| f32::from_bits(x as u32);
        let (mut b, mut from) = (0usize, usize::MAX);
        loop {
            let blk = &m.blocks[b];
            let eval = |vals: &[u64], v: V| -> u64 {
                match v {
                    V::Inst(i) => vals[i as usize],
                    V::Const(c) => match &m.consts[c as usize].1 {
                        Const::Int(x) => *x as u64 & 0xFFFF_FFFF,
                        Const::Float(bits) => u64::from(*bits),
                        _ => 0,
                    },
                    _ => panic!(),
                }
            };
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(ins) = &m.insts[p as usize].op else { panic!() };
                    (p, eval(&vals, ins.iter().find(|x| x.1 == from).expect("an edge").0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = x;
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        if m.is_float(V::Inst(i)) {
                            let r = match op {
                                Bin::Add => f(x) + f(y),
                                Bin::Sub => f(x) - f(y),
                                _ => f(x) * f(y),
                            };
                            u64::from(r.to_bits())
                        } else {
                            match op {
                                Bin::Or => x | y,
                                Bin::And => x & y,
                                _ => panic!(),
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let (x, y) = (f(eval(&vals, *x)), f(eval(&vals, *y)));
                        u64::from(if x.is_nan() || y.is_nan() {
                            p & 8 != 0
                        } else {
                            (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                        })
                    }
                    Op::Select(c, t, e) => {
                        if eval(&vals, *c) & 1 != 0 { eval(&vals, *t) } else { eval(&vals, *e) }
                    }
                    Op::Call(fi, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        match m.funcs[*fi as usize].name.as_str() {
                            "dx.op.loadInput.f32" => u64::from(inputs[a[1] as usize].to_bits()),
                            "dx.op.unary.f32" => u64::from(f(a[1]).abs().to_bits()),
                            // DXIL's min: the other operand where one is no number.
                            "dx.op.binary.f32" => u64::from(f(a[1]).min(f(a[2])).to_bits()),
                            "dx.op.tertiary.f32" => u64::from((f(a[1]) * f(a[2]) + f(a[3])).to_bits()),
                            _ => {
                                outs.push((a[1], a[2] as u32));
                                0
                            }
                        }
                    }
                    _ => panic!("not made here"),
                };
                vals[i as usize] = r;
            }
            from = b;
            match blk.term.expect("a terminator") {
                Term::Ret => return outs,
                Term::Br(t) => b = t,
                Term::CondBr(c, t, e) => b = if eval(&vals, c) & 1 != 0 { t } else { e },
            }
        }
    }

    const SPECIAL: [f32; 13] =
        [0.0, -0.0, 1.0, -1.0, 2.5, -3.75, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-40, 3e38, -3e38, 1e-20];

    /// Every output bit for bit as the exact code gives it, on inputs mixing
    /// zeros of both signs, infinities, no numbers, denormals and huge values,
    /// over many random programs; and chains are made.
    #[test]
    fn chains_give_the_exact_code_bit_for_bit() {
        let mut made = 0;
        let mut unchecked = 0;
        let mut refused = (0, 0);
        for seed in 1..300u64 {
            let n = 2 + (seed % 14) as usize;
            let exact = program(seed, n);
            let mut fast = program(seed, n);
            let s = fast.legacy_chains();
            made += s.chains;
            unchecked += s.unchecked;
            refused.0 += s.refused_test;
            refused.1 += s.refused_early;
            // Every value defined before its use (the writer asserts it).
            let _ = fast.write();
            let mut rng = seed;
            for _ in 0..400 {
                let mut inputs = [0f32; 8];
                for x in &mut inputs {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *x = SPECIAL[(rng >> 33) as usize % SPECIAL.len()];
                }
                assert_eq!(run(&exact, &inputs), run(&fast, &inputs), "seed {seed}, inputs {inputs:?}");
            }
        }
        assert!(made > 5 && unchecked > 10, "chains {made}, unchecked {unchecked}, refused {refused:?}");
    }

    /// The same after the clean-up the play build runs (`LEOX_SHADER_OPT=1983`)
    /// over both: the optimiser keeps the branch and the exact way exact.
    #[test]
    fn chains_stay_exact_through_the_optimiser() {
        let passes = 1983 & super::super::opt::MODULE;
        for seed in 300..450u64 {
            let n = 2 + (seed % 14) as usize;
            let mut exact = program(seed, n);
            exact.optimise(passes);
            let mut fast = program(seed, n);
            fast.optimise(passes);
            fast.legacy_chains();
            let _ = fast.write();
            let mut rng = seed;
            for _ in 0..300 {
                let mut inputs = [0f32; 8];
                for x in &mut inputs {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *x = SPECIAL[(rng >> 33) as usize % SPECIAL.len()];
                }
                assert_eq!(run(&exact, &inputs), run(&fast, &inputs), "seed {seed}, inputs {inputs:?}");
            }
        }
    }
}
