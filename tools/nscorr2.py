"""Unit throughputs for the top in-frame NC3 submits (2026-12-02)."""
import sys
import ns, json
P = sys.argv[1] if len(sys.argv) > 1 else 'trace.ngfx-gputrace'  # the .ngfx-gputrace to read
tid = ns.call('gpu_trace.open_trace', {'path': P})['trace_id']
M = {'sm':5,'l1tex':6,'vaf':7,'l2':8,'dram':9,'pda':11,'pes':12,'raster':13,'prop':14,'zrop':15,'crop':16,'vtgW':21,'psW':22,'csW':23,'inactSMact':24,'psLaunchStall':26,'l2hit':40,'texhit':41,'draws':19,'disp':20}
SUB = {'draws':0,'disp':0}
rows=[]
for i in (31,67,85,51,72,21,92,68,34,24,88,78):
    rs = {'type':'queue_range','device_index':0,'queue_index':0,'queue_range_kind':'submits','queue_range_index':i}
    row={'i':i}
    for k,m in M.items():
        r = ns.call('gpu_trace.get_metric_data', {'trace_id':tid,'query':'value','metric_index':m,'sub_metric_index':0,'range_selector':rs})
        row[k]=r.get('value')
    rows.append(row)
json.dump(rows, open('nscorr2.json','w'), indent=1)
ks=list(M)
print('submit '+' '.join(f'{k[:7]:>7s}' for k in ks))
for r in rows: print(f"{r['i']:6d} "+' '.join(f"{(r[k] if r[k] is not None else -1):7.1f}" for k in ks))
