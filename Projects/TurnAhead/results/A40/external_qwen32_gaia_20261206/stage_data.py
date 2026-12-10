"""Resolve the user's GAIA validation data, then freeze all three schedules."""
import json
import os
import subprocess
import time
from pathlib import Path
from huggingface_hub import get_token, hf_hub_download
from huggingface_hub.errors import GatedRepoError

root = Path(__file__).resolve().parent
location = root / "dataset.path"
standard = Path("/data/zhangs/LLMs/Datasets/turnahead_external")
arm = root / "runtime/scripts/run_gaia_queue_arm.sh"
revision = "682dd723ee1e1697e00360edccf2366dc8418dd9"

def resolve():
    if location.is_file():
        return Path(location.read_text().strip()).expanduser().resolve(strict=True)
    for candidate in (standard/"gaia_validation.jsonl", standard/"GAIA/2023/validation/metadata.parquet"):
        if candidate.is_file():
            return candidate
    if get_token():
        try:
            return Path(hf_hub_download("gaia-benchmark/GAIA", "2023/validation/metadata.parquet",
                repo_type="dataset", revision=revision))
        except GatedRepoError:
            return None

if __name__ == "__main__":
    print("Waiting for authorized GAIA validation metadata or HF login", flush=True)
    while not (path := resolve()):
        time.sleep(60)
    location.write_text(str(path)+"\n")
    manifests=[]
    for phase in ("nospec","origin","methods"):
        subprocess.run(["bash",str(arm),phase],check=True)
        manifests.append(json.loads((root/phase/"manifest.json").read_text()))
    ref=manifests[0]
    assert [len(m["schedule"]) for m in manifests]==[165,165,330]
    assert all(m["tasks"]==ref["tasks"] and m["task_material_sha256"]==ref["task_material_sha256"]
               and m["input_sha256"]==ref["input_sha256"] for m in manifests)
    (root/"plans.ready").write_text(json.dumps({"n":165,"source":str(path),"task_hash":ref["task_material_sha256"],
        "attachments":ref["attached_tasks"]},ensure_ascii=False)+"\n")
    print("All 660 planned trials verified.",flush=True)
