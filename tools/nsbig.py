"""Unit metrics of the longest single actions in NC3 submits 31/67/85 (2026-12-02)."""
import sys
import ns, json, re
P = sys.argv[1] if len(sys.argv) > 1 else 'trace.ngfx-gputrace'  # the .ngfx-gputrace to read
tid = ns.call('gpu_trace.open_trace', {'path': P})['trace_id']
A = json.load(open('nsact.json'))
M = {'smIdle':(25,0),'inactSMact':(24,0),'smInst':(29,0),'csW':(23,0),'vtgW':(21,0),'psW':(22,0),'l1tex':(6,0),'l2':(8,0),'l2hit':(40,0),'dram':(9,0),'pcieMB':(47,1),'regStallCS':(28,0)}
print('submit action               us    ' + ' '.join(f'{k[:8]:>8s}' for k in M))
for s in ('31', '67', '85', '51'):
    big = sorted([r for r in A[s] if r['batch_count'] == 1], key=lambda r: -r['time_range']['duration_ns'])[:4]
    for r in big:
        rs = {'type':'queue_range','device_index':0,'queue_index':0,'queue_range_kind':'actions','queue_range_index':r['action_index']}
        v = {}
        for k,(m,sm) in M.items():
            x = ns.call('gpu_trace.get_metric_data', {'trace_id':tid,'query':'value','metric_index':m,'sub_metric_index':sm,'range_selector':rs})
            v[k] = x.get('value') if isinstance(x, dict) else None
        v['pcieMB'] = (v['pcieMB'] or 0) / 1e6
        print(f"{s:6s} {r['name'][:22]:22s} {r['time_range']['duration_ns']/1e3:6.0f} " + ' '.join(f"{(v[k] if v[k] is not None else -1):8.1f}" for k in M))
