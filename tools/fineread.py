"""One-launch A/B reader for LEOX_AB=<s>,LEOX_FINE_TAKE (2026-12-02).
Usage: python fineread.py <log> [min_draws]
Per phase: the A/B line's frame mean/median/p90 and draws, plus the per-second
'preparing per frame' total and 'the card's clock' idle-behind-us lines that fell
inside the phase (its first 2 s left out). Phases are kept only when their draws
are within 15% of the median draws of all phases at/above min_draws (matched draws)."""
import re, sys, statistics as st, datetime as dt

log = sys.argv[1]
min_draws = float(sys.argv[2]) if len(sys.argv) > 2 else 3000
ts = re.compile(r'(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+)Z')
ab = re.compile(r'A/B phase (\d+) bits (\d+) on \[([^\]]*)\]: (\d+) frames, mean ([\d.]+) ms, median ([\d.]+), p90 ([\d.]+), ([\d.]+) draws')
prep = re.compile(r'preparing per frame, the submitting thread: ([\d.]+) ms.*?([\d.]+) in the lists. steps \(refreshes ([\d.]+)')
card = re.compile(r"card's clock per frame: nothing of ours queued ([\d.]+) ms.*?, ([\d.]+) ms of that while the submitting thread was working")
phases, sec = [], []
for line in open(log, encoding='utf-8', errors='replace'):
    line = re.sub(r'\x1b\[[0-9;]*m', '', line.replace('\0', ''))
    m = ts.search(line)
    if not m:
        continue
    t = dt.datetime.fromisoformat(m.group(1)[:26]).timestamp()
    if (a := ab.search(line)):
        phases.append(dict(end=t, n=int(a[1]), on=a[2] != '0', frames=int(a[4]), mean=float(a[5]), median=float(a[6]), p90=float(a[7]), draws=float(a[8])))
    elif (p := prep.search(line)):
        sec.append((t, 'prep', float(p[1]), float(p[3])))
    elif (c := card.search(line)):
        sec.append((t, 'card', float(c[1]), float(c[2])))
start = None
for ph in phases:
    ph['start'] = start if start is not None else ph['end'] - 1e9
    start = ph['end']
    inside = [s for s in sec if ph['start'] + 2 < s[0] <= ph['end']]
    pr = [s for s in inside if s[1] == 'prep']
    cd = [s for s in inside if s[1] == 'card']
    ph['prep'] = st.mean(s[2] for s in pr) if pr else float('nan')
    ph['refresh'] = st.mean(s[3] for s in pr) if pr else float('nan')
    ph['idle'] = st.mean(s[2] for s in cd) if cd else float('nan')
    ph['behind'] = st.mean(s[3] for s in cd) if cd else float('nan')
big = [p for p in phases if p['draws'] >= min_draws and p['frames'] >= 50]
if not big:
    sys.exit('no phases with enough draws/frames')
md = st.median(p['draws'] for p in big)
kept = [p for p in big if abs(p['draws'] - md) <= 0.15 * md]
print(f'{len(phases)} phases, {len(big)} in the world, {len(kept)} with matched draws (median {md:.0f})')
for p in phases:
    flag = 'kept' if p in kept else '    '
    print(f"{flag} #{p['n']:3d} {'ON ' if p['on'] else 'off'} frames {p['frames']:4d} mean {p['mean']:6.1f} med {p['median']:6.1f} p90 {p['p90']:6.1f} draws {p['draws']:6.0f}  prep {p['prep']:5.1f} refr {p['refresh']:5.1f} idle {p['idle']:5.1f} behind {p['behind']:5.1f}")
def diff(key):
    on = [p[key] for p in kept if p['on'] and p[key] == p[key]]
    off = [p[key] for p in kept if not p['on'] and p[key] == p[key]]
    if len(on) < 2 or len(off) < 2:
        return f'{key}: too few phases ({len(on)} on, {len(off)} off)'
    d = st.mean(on) - st.mean(off)
    ci = 1.96 * (st.variance(on) / len(on) + st.variance(off) / len(off)) ** 0.5
    return f'{key:8s} ON {st.mean(on):6.2f}  off {st.mean(off):6.2f}  ON-off {d:+6.2f} +/- {ci:4.2f}  ({len(on)}+{len(off)} phases)'
for k in ('mean', 'median', 'p90', 'prep', 'refresh', 'idle', 'behind'):
    print(diff(k))
