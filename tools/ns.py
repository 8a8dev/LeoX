import mcp, json, sys
M={'io.modelcontextprotocol/protocolVersion':'2026-07-28','io.modelcontextprotocol/clientCapabilities':{},'io.modelcontextprotocol/clientInfo':{'name':'cli','version':'1'}}
c=mcp.C('native'); c.req('server/discover',{'_meta':M},timeout=30)
def call(name,args,timeout=600):
    r=c.req('tools/call',{'_meta':M,'name':name,'arguments':args},timeout)
    if 'error' in r: return {'ERROR':r['error']}
    res=r['result']
    out=[]
    for part in res.get('content',[]):
        if part.get('type')=='text': out.append(part['text'])
    if 'structuredContent' in res: return res['structuredContent']
    return '\n'.join(out)
def details(name):
    return call('ngfx_mcp.get_tool_details',{'tool_name':name})
