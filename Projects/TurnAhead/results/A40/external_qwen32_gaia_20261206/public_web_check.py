import json,time
from spork_core.benchmarks.gaia import WebTools
web=WebTools("public-connectivity")
for query,terms in [
    ("Mount Everest elevation metres", ["everest"]),
    ("James Webb Space Telescope NASA launch date", ["webb"]),
    ("Marie Curie Nobel Prize Chemistry 1911", ["curie"]),
]:
    t=time.perf_counter()
    try:
        result=web.invoke("search",dict(query=query))
        titles=[v.split("**")[1] for v in result.split("\n\n") if "**" in v]
        print(json.dumps(dict(query=query,s=round(time.perf_counter()-t,2),hits=len(titles),
            relevant_title=sum(any(w in title.lower() for w in terms) for title in titles),top3=titles[:3])),flush=True)
    except Exception as exc:
        print(type(exc).__name__, str(exc), flush=True)
