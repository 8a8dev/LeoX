import subprocess, json, sys, threading, queue
EXE=r"C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.0\host\windows-desktop-nomad-x64\ngfx-mcp.exe"
class C:
    def __init__(s, profile='native'):
        s.p=subprocess.Popen([EXE,'--transport','stdio','--profile',profile,'--tool-discovery','flat-detailed','--log-level','error'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding='utf-8')
        s.q=queue.Queue(); s.id=0
        threading.Thread(target=s.rd,daemon=True).start()
    def rd(s):
        for l in s.p.stdout:
            try: s.q.put(json.loads(l))
            except: pass
    def req(s,m,params=None,timeout=300):
        s.id+=1; s.p.stdin.write(json.dumps({'jsonrpc':'2.0','id':s.id,'method':m,'params':params or {}})+'\n'); s.p.stdin.flush()
        while True:
            r=s.q.get(timeout=timeout)
            if r.get('id')==s.id: return r
    def note(s,m,params=None):
        s.p.stdin.write(json.dumps({'jsonrpc':'2.0','method':m,'params':params or {}})+'\n'); s.p.stdin.flush()
    def start(s):
        r=s.req('initialize',{'protocolVersion':'2025-06-18','capabilities':{},'clientInfo':{'name':'cli','version':'1'}})
        s.note('notifications/initialized'); return r
    def call(s,name,args,timeout=600):
        return s.req('tools/call',{'name':name,'arguments':args},timeout)
if __name__=='__main__':
    c=C(sys.argv[1] if len(sys.argv)>1 else 'native'); c.start()
    for t in c.req('tools/list')['result']['tools']:
        print(t['name'],'::',t.get('description','')[:200].replace('\n',' '))
