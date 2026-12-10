"""Resume one arm of the frozen JSON comparison on its assigned service."""
import os
from pathlib import Path
from scripts import run_successor_full_eval as runner

parent = Path(__file__).resolve().parent / "methods67"
arm = os.environ["RESUME_ARM"]
freeze = runner.freeze_plan

def freeze_remaining(output, plan, root, sources):
    plan["schedule"] = [i for i in plan["schedule"] if i["config"] == arm
                        and runner.read_completed(runner.record_path(parent, i), i) is None]
    plan["resume_parent"] = str(parent / "manifest.json")
    plan["resume_arm"] = arm
    return freeze(output, plan, root, sources)

runner.freeze_plan = freeze_remaining
runner.main()
