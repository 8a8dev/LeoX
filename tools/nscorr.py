"""Per-submission NC3 metrics on queue 0: duration, PCIe read MB, SM idle %, GR active %, SM inst %, sync CE %. (2026-12-02)"""
import ns, json, sys
P = sys.argv[1] if len(sys.argv) > 1 else 'trace.ngfx-gputrace'  # the .ngfx-gputrace to read
tid = ns.call('gpu_trace.open_trace', {'path': P})['trace_id']
subs = json.load(open('nsread-subs.json'))['0']
M = {'pcie_rd_B': (47, 1), 'pcie_wr_B': (48, 1), 'sm_idle': (25, 0), 'gr_active': (3, 0), 'sm_inst': (29, 0), 'syncce': (1, 0), 'cs_warps': (23, 0)}
out = []
for s in subs:
    i = s['submit_index']
    rs = {'type': 'queue_range', 'device_index': 0, 'queue_index': 0, 'queue_range_kind': 'submits', 'queue_range_index': i}
    row = dict(i=i, start=s['time_range']['start_ns'] / 1e6, dur=s['time_range']['duration_ns'] / 1e6, lists=s['command_buffer_count'])
    for k, (m, sm) in M.items():
        r = ns.call('gpu_trace.get_metric_data', {'trace_id': tid, 'query': 'value', 'metric_index': m, 'sub_metric_index': sm, 'range_selector': rs})
        row[k] = r.get('value') if isinstance(r, dict) else None
        if row[k] is None and i == 0: print(k, json.dumps(r)[:400], file=sys.stderr)
    out.append(row)
json.dump(out, open('nscorr.json', 'w'), indent=1)
print(len(out), 'submits')
