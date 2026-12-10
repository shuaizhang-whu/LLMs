from datetime import datetime
import json
from pathlib import Path
import time

from report import final

here = Path(__file__).resolve().parent
cells = ('stock', 'batch', 'reduce')
start = time.monotonic()
next_snapshot = start
with (here/'monitor.jsonl').open('x', buffering=1) as out:
    while True:
        progress = {lane:{cell:sum(1 for _ in (here/lane/cell/'timed').glob('*/*/airline_*.json'))
                          for cell in cells} for lane in ('45','67')}
        done = all((here/lane/cell/'complete').exists() for lane in progress for cell in cells)
        if time.monotonic() >= next_snapshot or done:
            print(json.dumps(dict(time=datetime.now().astimezone().isoformat(), counts=progress)),file=out)
            next_snapshot += 600
        if done:
            final()
            break
        time.sleep(15)
