"""Per-action GPU times in NC3 submits 31/51/67/85 (2026-12-02)."""
import sys
import ns, json
P = sys.argv[1] if len(sys.argv) > 1 else 'trace.ngfx-gputrace'  # the .ngfx-gputrace to read
tid = ns.call('gpu_trace.open_trace', {'path': P})['trace_id']
subs = {s['submit_index']: s for s in json.load(open('nsread-subs.json'))['0']}
out = {}
for i in (31, 51, 67, 85):
    s = subs[i]['time_range']
    r = ns.call('gpu_trace.get_timeline_events', {'trace_id': tid, 'device_index': 0, 'queue_index': 0, 'query': 'queue_ranges', 'kind': 'actions', 'limit': 10000,
               'range_selector': {'type': 'time_range', 'start_ns': s['start_ns'], 'end_ns': s['end_ns']}})
    recs = r.get('records', []) if isinstance(r, dict) else []
    if not recs: print(i, json.dumps(r)[:600]); continue
    out[i] = recs
    print(i, len(recs), 'actions; sample:', json.dumps(recs[0])[:400])
json.dump(out, open('nsact.json', 'w'))
