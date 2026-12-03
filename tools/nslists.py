"""Per-command-list GPU time inside NC3 submits 31/51/67/85, joined to listing submissions 19/32/42/55 (2026-12-02)."""
import sys
import ns, json, re, collections as C
P = sys.argv[1] if len(sys.argv) > 1 else 'trace.ngfx-gputrace'  # the .ngfx-gputrace to read
tid = ns.call('gpu_trace.open_trace', {'path': P})['trace_id']
r = ns.call('gpu_trace.get_timeline_events', {'trace_id': tid, 'device_index': 0, 'queue_index': 0, 'query': 'queue_ranges', 'kind': 'command_buffers', 'limit': 10000})
cbs = r.get('records') or r.get('ranges') or r
json.dump(cbs, open('nslists-raw.json', 'w'))
subs = {s['submit_index']: s for s in json.load(open('nsread-subs.json'))['0']}
L = open('nc3-listing.txt', encoding='utf-8-sig', errors='replace').read().splitlines()
per = C.defaultdict(list); sub = None
for l in L:
    m = re.match(r'list (\d+) of submission (\d+)', l)
    if m: sub = int(m[2]); per[sub].append(C.Counter()); continue
    k = re.match(r'\d+ (\w+)', l)
    if k and sub is not None:
        c = per[sub][-1]; c[k[1]] += 1
        if k[1] == 'Viewports': c['vp ' + re.search(r'\[\[[\d.]+, [\d.]+, ([\d.]+), ([\d.]+)', l).expand(r'\1x\2')] += 1
        if 'argument clamp' in l: c['CLAMP'] += 1
        if k[1] == 'Pipeline' and 'pixel' in l: c['pixPSO'] += 1
        if k[1] == 'Pipeline' and 'mesh' in l and 'pixel' not in l: c['depthPSO'] += 1
for ns_i, li in ((31, 19), (51, 32), (67, 42), (85, 55)):
    s = subs[ns_i]['time_range']; a, b = s['start_ns'], s['end_ns']
    mine = [c for c in cbs if a <= c['time_range']['start_ns'] < b]
    print(f'== Nsight submit {ns_i} = listing {li}: {len(mine)} timed lists vs {len(per[li])} listed')
    rows = []
    for c, cnt in zip(mine, per[li]):
        d = c['time_range']['duration_ns'] / 1e3
        work = cnt['Indirect'] + cnt['DispatchMesh'] + cnt['Dispatch'] + cnt['Draw'] + cnt['DrawIndexed']
        vp = ','.join(k[3:] for k in cnt if k.startswith('vp '))
        rows.append((d, work, cnt, vp))
    for d, work, cnt, vp in sorted(rows, key=lambda x: -x[0])[:8]:
        print(f"  {d:7.0f} us  work {work:4d} ({d/max(work,1):5.2f} us each)  indirect {cnt['Indirect']:4d} pixPSO {cnt['pixPSO']:3d} depthPSO {cnt['depthPSO']:3d} clamps {cnt['CLAMP']:2d} barriers {cnt['Barriers']:3d} copies {cnt['CopyTexture']+cnt['CopyBuffer']:3d} vp {vp}")
