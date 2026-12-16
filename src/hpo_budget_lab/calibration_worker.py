"""Runs six bounded sequential entries inside the single killable calibration process."""

import json
import os
import sys
import time
from pathlib import Path

from .records import write_json
from .worker import execute


def main():
    path = Path(sys.argv[1])
    plan = json.loads((path / "plan.json").read_text())
    for i, entry in enumerate(plan["schedule"]):
        origin = time.monotonic()
        remaining = plan["deadline"] - origin
        if remaining <= 0:
            break
        run = path / f"{i:02d}-{entry['dataset']}-{entry['arm']}"
        run.mkdir(exist_ok=False)
        seconds = min(entry["seconds"], remaining)
        config = {
            **entry,
            "seconds": seconds,
            "origin": origin,
            "deadline": origin + seconds,
            "bundle": plan["bundles"][entry["dataset"]],
            "manifest": plan["manifests"][entry["dataset"]],
            "source": plan["source"],
            "environment": plan["environment"],
            "purpose": "calibration",
            "holdout_evaluated": False,
        }
        write_json(run / "run.json", config)
        status, code = "FAILED", 1
        try:
            execute(run, config)
            status, code = "COMPLETE", 0
            if time.monotonic() >= config["deadline"]:
                status = "BUDGET_EXHAUSTED"
        finally:
            write_json(
                run / "receipt.json",
                {
                    "status": status,
                    "returncode": code,
                    "elapsed_seconds": time.monotonic() - origin,
                    "cleanup_seconds": None,
                    "seconds": seconds,
                    "pid": os.getpid(),
                    "inline_campaign_worker": True,
                    "note": "Per-entry deadline checked at epoch boundaries; aggregate hard limit",
                    "child_stopped": False,
                },
            )
        if status == "FAILED":
            break


if __name__ == "__main__":
    main()
