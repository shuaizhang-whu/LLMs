import requests
s=requests.Session();s.trust_env=False
r=s.post("https://mcp.exa.ai/mcp",headers={"Accept":"application/json, text/event-stream"},json={"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"web_search_exa","arguments":{"query":"James Webb Space Telescope NASA launch date","numResults":1}}},timeout=35)
print(r.status_code, {k:v for k,v in r.headers.items() if 'limit' in k.lower() or k.lower() in ('retry-after','date')}, r.text[:750] if r.status_code!=200 else 'OK',flush=True)
