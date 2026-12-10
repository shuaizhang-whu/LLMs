import os
import subprocess
import time
from pathlib import Path
import json
from stage_data import root, resolve

# No formal queue is armed. This driver stops after one three-task pilot.
print("Waiting for authorized local GAIA data.", flush=True)
while not (path := resolve()):
    time.sleep(60)
(root/"dataset.path").write_text(str(path)+"\n")
os.environ.update(SPORK_GAIA_DATASET=str(path), GAIA_PILOT="1")
from spork_core.benchmarks.gaia import task_plan
tasks,_,_ = task_plan("gaia",42,None)
ids=[t["group_id"] for t in tasks[:3]]
(root/"pilot.ids").write_text(",".join(ids)+"\n")
arm=["bash",str(root/"runtime/scripts/run_gaia_queue_arm.sh"),"nospec"]
subprocess.run(arm,check=True)
prior=root.parent/"external_qwen32_serial_ngram_20261206"/"hotpotqa"/"summary.json"
print("Three pilot IDs fixed. Waiting for HotpotQA to release its evaluation service.", flush=True)
while not (prior.exists() and json.loads(prior.read_text())["complete"]):
    time.sleep(60)
subprocess.run(arm+["--run"],check=True)
print("Pilot finished. Formal four-arm schedules remain stopped.",flush=True)
