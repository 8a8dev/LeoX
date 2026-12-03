import collections,statistics as st,bisect
import sys
T0,T1=int(float(sys.argv[2])*1e6),int(float(sys.argv[3])*1e6)
dma=collections.defaultdict(list); op={}; pid=collections.defaultdict(collections.Counter); pres=[]; run=collections.defaultdict(list); oncpu={}; pag=[]; fault=collections.Counter(); pin=0; ptypes=collections.Counter(); evs=[]; mk=[]; mkop={}
for l in open(sys.argv[1],encoding='utf-8',errors='replace'):
    k=l[:60]
    try:
        _t=int(l.split(',',2)[1])
    except: continue
    if _t<T0 or _t>T1: continue
    if 'CSwitch,' in k:
        p=l.split(',')
        try:t=int(p[1]);cpu=int(p[16])
        except: continue
        if cpu in oncpu:
            s,n,tid=oncpu.pop(cpu)
            if 'leox' in n: run[tid].append((s,t))
        oncpu[cpu]=(t,p[2],p[3].strip())
    elif 'DxgKrnl/DmaPacket/win:St' in l or 'DxgKrnl/DmaPacket/win:St' in l[:80]:
        p=[x.strip() for x in l.split(',')]
        try:t=int(p[1])
        except: continue
        c=p[9]
        if 'Start' in p[0]: op[(c,p[12] if 0 else p[13])]=t; evs.append(p[2].split(' ')[0])
        else:
            s=op.pop((c,p[12]),None)
            if s is None: s=op.pop((c,p[11]),None)
            if s: dma[c].append((s,t))
    elif 'DxgKrnl/QueuePacket/win:Start' in l[:60]:
        p=[x.strip() for x in l.split(',')]
        if p[1].isdigit(): pid[p[9]][p[2].split(' ')[0]]+=1
    elif 'PagingQueuePacket/win:Start' in l[:60]:
        p=[x.strip() for x in l.split(',')]
        if p[1].isdigit(): pag.append(p[2].split(' ')[0]); ptypes[p[13]]+=1
    elif 'PageInAllocation' in l[:60]: pin+=1
    elif 'AllocationFault' in l[:60]: fault[l.split(',')[2].strip()]+=1
    elif 'DxgKrnl/MakeResident/win:Start' in l[:60] or 'DxgKrnl/MakeResident/win:Stop' in l[:60]:
        p=[x.strip() for x in l.split(',')]
        if p[1].isdigit():
            if 'Start' in p[0]: mkop[p[3]]=int(p[1])
            elif p[3] in mkop: mk.append(int(p[1])-mkop.pop(p[3]))
    elif 'Microsoft-Windows-DXGI/Present/win:Start' in l[:60]:
        p=[x.strip() for x in l.split(',')]
        if p[1].isdigit() and 'leox' in p[2]: pres.append(int(p[1]))
def union(a):
    o=[]
    for s,e in sorted(a):
        if o and s<=o[-1][1]: o[-1][1]=max(o[-1][1],e)
        else:o.append([s,e])
    return o
tot=T1-T0
print('frames',len(pres),'ms/frame',tot/1000/max(1,len(pres)-0),'median',st.median(b-a for a,b in zip(pres,pres[1:]))/1000)
main=None
for c,v in sorted(dma.items(),key=lambda x:-sum(e-s for s,e in x[1]))[:8]:
    u=union(v); b=sum(e-s for s,e in u); print(c,dict(pid[c]),'packets',len(v),'busy %.1f%%'%(100*b/tot),'longest %.1f ms'%(max(e-s for s,e in v)/1000))
    if main is None and 'leox.exe' in pid[c]: main=u
if main:
    gaps=[(a[1],b[0]) for a,b in zip(main,main[1:])]; g=sum(b-a for a,b in gaps)
    print('3D gaps per frame ms %.2f'%(g/1000/len(pres)),'over 1ms:',sum(b-a>1000 for a,b in gaps),'total of those %.1f%%'%(100*sum(b-a for a,b in gaps if b-a>1000)/tot))
    big=[x for x in gaps if x[1]-x[0]>300]; gt=sum(b-a for a,b in big); ov={}
    for t,v in run.items():
        s=0
        for a,b in big:
            i=bisect.bisect_left(v,(a-100000,0))
            while i<len(v) and v[i][0]<b: s+=max(0,min(b,v[i][1])-max(a,v[i][0])); i+=1
        ov[t]=s
    print('threads running most during gaps:',[(t,'%.0f%%'%(100*s/max(1,gt)),'%.0f%% of all time'%(100*sum(e-b for b,e in run[t])/tot)) for t,s in sorted(ov.items(),key=lambda x:-x[1])[:8]])
print('busiest threads',[(t,'%.0f%%'%(100*sum(e-b for b,e in v)/tot)) for t,v in sorted(run.items(),key=lambda x:-sum(e-b for b,e in x[1]))[:10]],'all cores used %.1f of 16'%(sum(e-b for v in run.values() for b,e in v)/tot))
print('paging packets',collections.Counter(pag),ptypes,'page-ins',pin,'faults',dict(fault)); print('MakeResident',len(mk),'ms per frame %.2f'%(sum(mk)/1000/len(pres)),'longest %.1f'%(max(mk or [0])/1000))
