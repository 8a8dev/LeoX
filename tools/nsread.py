# Read a GPU Trace per range (Nsight's MCP server): submissions, then metrics for each replay frame (between
# restore submissions) and for its heaviest submissions.
# Usage: python nsread.py <trace.ngfx-gputrace>
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ns

path = sys.argv[1]
tid = ns.call('gpu_trace.open_trace', {'path': path})['trace_id']

cat = ns.call('gpu_trace.get_metric_catalog', {'trace_id': tid})
open('nsread-catalog.json', 'w').write(json.dumps(cat, indent=1))
metrics = cat.get('metrics') or cat.get('records') or []
print('metrics:', len(metrics))
for m in metrics:
    subs = m.get('sub_metrics') or []
    print(m.get('index', m.get('metric_index')), m.get('name', '')[:70], '|', [s.get('name', '')[:30] for s in subs][:4])

def subs_on(q):
    s = ns.call('gpu_trace.get_timeline_events', {'trace_id': tid, 'device_index': 0, 'queue_index': q, 'query': 'queue_ranges', 'kind': 'submits', 'limit': 10000})
    return s.get('records', []) if isinstance(s, dict) else []

allsubs = {q: subs_on(q) for q in range(4)}
for q, s in allsubs.items():
    if s:
        d = [r['time_range']['duration_ns'] / 1e6 for r in s]
        print(f'queue {q}: {len(s)} submits, total {sum(d):.1f} ms, longest {max(d):.2f} ms')
json.dump(allsubs, open('nsread-subs.json', 'w'))
