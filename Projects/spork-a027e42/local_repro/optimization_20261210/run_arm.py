"""Execute each registered arm and its explicitly ordered retry-budget comparison."""
import json
from pathlib import Path
import subprocess
import sys

work = Path(__file__).resolve().parent
stage, lane, arm, port = sys.argv[1:]
order = [arm]
if stage in ("full1","full2") and arm == "ref":
    order = json.loads((work/"retry_supplement.json").read_text())["order"][stage][lane]
for selected in order:
    print(f"Measurement {stage}/{lane}/{selected}", flush=True)
    subprocess.run([sys.executable, "-u", str(work/"single_arm.py"), stage, lane, selected, port], check=True)
