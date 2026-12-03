"""Unit metrics per command list (NC3 command_buffer index) (2026-12-02)."""
import sys
import ns, json
P = sys.argv[1] if len(sys.argv) > 1 else 'trace.ngfx-gputrace'  # the .ngfx-gputrace to read
tid = ns.call('gpu_trace.open_trace', {'path': P})['trace_id']
M = {'smIdle':(25,0),'smInst':(29,0),'vtgW':(21,0),'psW':(22,0),'csW':(23,0),'pcieMB':(47,1),'l2':(8,0),'l2hit':(40,0),'dram':(9,0),'raster':(13,0),'zrop':(15,0),'crop':(16,0),'pes':(12,0),'zcullRej':(55,0),'draws':(19,0)}
cbs = json.load(open('nslists-raw.json'))
dur = {c['command_buffer_index']: c['time_range']['duration_ns']/1e3 for c in cbs}
pick = {'31:L86':98,'31:L81':93,'31:L91':103,'31:L92':104,'31:L98':110,'51:biggest':None}
# 51's biggest list: find within submit 51 range
subs = {s['submit_index']: s for s in json.load(open('nsread-subs.json'))['0']}
s = subs[51]['time_range']; mine = [c for c in cbs if s['start_ns'] <= c['time_range']['start_ns'] < s['end_ns']]
mine.sort(key=lambda c: -c['time_range']['duration_ns']); pick['51:biggest'] = mine[0]['command_buffer_index']; pick['51:2nd'] = mine[1]['command_buffer_index']
print('list        us   ' + ' '.join(f'{k:>7s}' for k in M))
for name, i in pick.items():
    rs = {'type':'queue_range','device_index':0,'queue_index':0,'queue_range_kind':'command_buffers','queue_range_index':i}
    v = {}
    for k,(m,sm) in M.items():
        r = ns.call('gpu_trace.get_metric_data', {'trace_id':tid,'query':'value','metric_index':m,'sub_metric_index':sm,'range_selector':rs})
        v[k] = r.get('value') if isinstance(r, dict) else None
    v['pcieMB'] = (v['pcieMB'] or 0)/1e6
    print(f'{name:10s} {dur[i]:5.0f} ' + ' '.join(f"{(v[k] if v[k] is not None else -1):7.1f}" for k in M))
