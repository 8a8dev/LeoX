"""Join NC3 actions (Nsight submits 31/51/67/85) to listing commands (submissions 19/32/42/55) by order per action kind; time per PSO and per owner (2026-12-02)."""
import json, re, collections as C
A = json.load(open('nsact.json'))
L = open('nc3-listing.txt', encoding='utf-8-sig', errors='replace').read().splitlines()
KIND = {'Indirect': 'ExecuteIndirect', 'Dispatch': 'Dispatch', 'DispatchMesh': 'DispatchMesh', 'Draw': 'DrawInstanced', 'DrawIndexed': 'DrawIndexedInstanced', 'CopyTexture': 'CopyTextureRegion', 'CopyBuffer': 'CopyBufferRegion'}
res = {}
for l in L:
    m = re.match(r'(buffer|texture) (\d+) [^:]*: ?(.*)$', l)
    if m: res[m[2]] = m[3]
for ns_i, li in (('31', 19), ('51', 32), ('67', 42), ('85', 55)):
    cmds = C.defaultdict(list); sub = None; pso = None; names = {}
    for l in L:
        m = re.match(r'list (\d+) of submission (\d+)', l)
        if m: sub = int(m[2]); continue
        if sub != li: continue
        k = re.match(r'\d+ (\w+)', l)
        if not k: continue
        k = k[1]
        if k == 'Pipeline':
            p = re.match(r'\d+ Pipeline (\d+) (.*)', l); pso = p[2] or p[1]
        elif k in KIND:
            if k.startswith('Copy'):
                d = re.search(r'dst: (?:\w+ \{ )?res: (\d+)', l) or re.search(r'dst: (\d+)', l)
                s = re.search(r'src: (?:\w+ \{ )?res: (\d+)', l) or re.search(r'src: (\d+)', l)
                tag = ' '.join(x for x in (res.get(d[1], '') if d else '', res.get(s[1], '') if s else ''))
                owner = 'ours: alias copy' if 'alias copy' in tag else ('ours: indirect budget' if 'indirect budget' in tag else 'game copy/upload')
                cmds[KIND[k]].append(owner)
            else:
                cmds[KIND[k]].append(pso)
    acts = C.defaultdict(list)
    for r in sorted(A[ns_i], key=lambda r: r['time_range']['start_ns']):
        k = re.sub(r' \(.*', '', r['name'])
        for _ in range(r['batch_count']): acts[k].append(r['time_range']['duration_ns'] / r['batch_count'])
    t = C.Counter(); n = C.Counter(); own = C.Counter(); mism = []
    for k, ds in acts.items():
        cs = cmds.get(k, [])
        if len(cs) != len(ds): mism.append((k, len(ds), len(cs)))
        for d, c in zip(ds, cs):
            t[(k, c)] += d; n[(k, c)] += 1
            o = c if c.startswith('ours') else ('ours: argument clamp' if 'argument clamp' in c else ('ours: other' if c.startswith('leox') else 'game'))
            own[o] += d
    tot = sum(own.values())
    print(f'== Nsight {ns_i} / listing {li}: {tot/1e6:.2f} ms timed; mismatched kinds {mism}')
    print('   by owner:', ', '.join(f'{k} {v/1e6:.2f} ms ({100*v/tot:.1f}%)' for k, v in own.most_common()))
    for (k, c), v in t.most_common(10):
        print(f'   {v/1e6:5.2f} ms  {n[(k,c)]:4d}x {v/1e3/n[(k,c)]:6.2f} us  {k:16s} {c[:80]}')
