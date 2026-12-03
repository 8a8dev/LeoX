"""Command statistics of replay-listing submissions (2026-12-02). Usage: python lstat.py sub [sub...]"""
import re, sys, collections as C
L = open('nc3-listing.txt', encoding='utf-8-sig', errors='replace').read().splitlines()
want = set(map(int, sys.argv[1:]))
sigs = {}  # Indirect signature -> kind guessed by the pipeline bound
for s in sorted(want):
    sub = None; st = C.Counter(); pipes = C.Counter(); names = {}; vp = C.Counter(); ind = C.Counter(); last = None; sw = 0
    cur_pipe = None; ours = C.Counter(); lists = 0; per_list = []; ind_most = C.Counter(); args_res = C.Counter(); roots = C.Counter()
    for l in L:
        m = re.match(r'list (\d+) of submission (\d+)', l)
        if m:
            sub = int(m[2]);
            if sub == s: lists += 1; per_list.append(C.Counter())
            continue
        if sub != s: continue
        k = re.match(r'\d+ (\w+)', l)
        if not k: continue
        k = k[1]; st[k] += 1; per_list[-1][k] += 1
        if k == 'Barriers':
            st['bar_uav'] += l.count('Uav {'); st['bar_tr'] += l.count('Transition {'); st['bar_alias'] += l.count('Alias')
        elif k == 'Pipeline':
            p = re.match(r'\d+ Pipeline (\d+) (.*)', l); cur_pipe = p[1]; names[p[1]] = p[2]; pipes[p[1]] += 1
        elif k == 'Viewports':
            v = re.search(r'\[\[([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)', l); vp[f'{float(v[3]):.0f}x{float(v[4]):.0f}'] += 1
        elif k == 'RootSignature':
            roots[re.search(r'root: (\d+)', l)[1]] += 1
        if k in ('Draw', 'DrawIndexed', 'DispatchMesh', 'Dispatch', 'Indirect'):
            nm = names.get(cur_pipe, '')
            kind = 'gfx' if ('vertex' in nm or 'mesh' in nm or 'pixel' in nm) else 'cs'
            if k == 'Indirect':
                i = re.search(r'signature: (\d+), most: (\d+), args: (\d+), at: \d+, count: (\d+)', l)
                ind[(i[1], kind)] += 1; ind_most[(i[2], i[4] != '0')] += 1; args_res[i[3]] += 1
            if last and kind != last: sw += 1
            last = kind
            ours[nm if nm.startswith('leox') else ('game ' + kind)] += 1
    print(f'=== listing submission {s}: {lists} lists')
    print('  commands:', ', '.join(f'{k} {v}' for k, v in st.most_common() if not k.startswith('bar_')))
    print(f"  barriers: {st['Barriers']} calls = {st['bar_uav']} UAV + {st['bar_tr']} transition + {st['bar_alias']} alias")
    print(f'  gfx<->compute switches between work items: {sw}')
    print('  work items by owner:', dict(ours))
    print('  ExecuteIndirect (signature, pipe kind):', dict(ind.most_common(6)), ' (most, has count buffer):', dict(ind_most), ' args buffers:', len(args_res))
    print('  viewports:', dict(vp))
    print(f'  distinct PSOs {len(pipes)}, PSO sets {sum(pipes.values())}; distinct roots {len(roots)}, root sets {sum(roots.values())}')
    print('  top PSOs:', '; '.join(f'{pipes[p]}x {p} {names[p][:70]}' for p, _ in pipes.most_common(8)))
