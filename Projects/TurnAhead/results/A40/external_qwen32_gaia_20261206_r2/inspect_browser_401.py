import requests
for u in ['https://files.rcsb.org/view/5wb7.pdb','https://science.nasa.gov/mission/webb/launch/']:
 try:
  r=requests.get('https://r.jina.ai/'+u,timeout=25)
  print(r.status_code,u, r.text[:500] if r.status_code!=200 else len(r.content),flush=True)
 except requests.RequestException as e: print(type(e).__name__,flush=True)
