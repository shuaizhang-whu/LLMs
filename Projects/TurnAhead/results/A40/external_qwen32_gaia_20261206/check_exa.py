import requests,json
headers={"Content-Type":"application/json","Accept":"application/json, text/event-stream"}
for method,params in [("tools/list",{}),("tools/call",{"name":"web_search_exa","arguments":{"query":"James Webb Space Telescope NASA launch date","numResults":3}})]:
    try:
        r=requests.post("https://mcp.exa.ai/mcp",headers=headers,json={"jsonrpc":"2.0","id":1,"method":method,"params":params},timeout=25)
        print(r.status_code,r.text[:2300],flush=True)
    except requests.RequestException as exc:
        print(type(exc).__name__,str(exc)[:450],flush=True)
