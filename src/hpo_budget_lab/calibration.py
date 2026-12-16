"""One finite feasibility campaign; all model work lives in one supervised child."""

import json
import math
import sys
import time
from pathlib import Path

from .records import write_json
from .runner import environment_identity, source_identity, supervise


def schedule():
    return [
        {"dataset": dataset, "arm": arm, "seconds": 80, "max_trials": 12, "epochs": 30, "seed": 17}
        for dataset, arms in [
            ("spambase", ("random", "tpe", "tpe-median")),
            ("magic", ("tpe-median", "random", "tpe")),
        ]
        for arm in arms
    ]


def calibrate(bundles, output, seconds=550):
    from .data import sha256
    from .report import summarize

    if not math.isfinite(seconds) or not 0 < seconds <= 550:
        raise ValueError("calibration measurement cap must be (0,550]; reserve cleanup below 600")
    if set(bundles) != {"spambase", "magic"}:
        raise ValueError("both task bundles required")
    output = Path(output).resolve()
    source = source_identity()
    plan = {
        "schedule": schedule(),
        "formal_experiment": False,
        "seconds": seconds,
        "source": source,
        "environment": environment_identity(),
        "bundles": {k: str(Path(v).resolve()) for k, v in bundles.items()},
        "manifests": {k: sha256(Path(v) / "manifest.json") for k, v in bundles.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    origin = time.monotonic()
    plan.update(origin=origin, deadline=origin + seconds)
    write_json(output / "plan.json", plan)
    receipt = supervise(
        [sys.executable, "-m", "hpo_budget_lab.calibration_worker", str(output)],
        output,
        seconds,
        origin,
    )
    results, unattempted = [], []
    for i, entry in enumerate(plan["schedule"]):
        name = f"{i:02d}-{entry['dataset']}-{entry['arm']}"
        run = output / name
        if not (run / "run.json").exists():
            unattempted.append(name)
            continue
        if not (run / "receipt.json").exists():
            run_config = json.loads((run / "run.json").read_text())
            # Interrupted inline worker: parent records a new receipt, never edits child raw events.
            write_json(
                run / "receipt.json",
                {
                    **receipt,
                    "elapsed_seconds": time.monotonic() - run_config["origin"],
                    "campaign_interruption": True,
                },
            )
        write_json(run / "source-check.json", {"source_unchanged": source_identity() == source})
        summary = summarize(run)
        write_json(run / "summary.json", summary)
        results.append({"entry": name, "dataset": entry["dataset"], "arm": entry["arm"], **summary})
    result = {
        "status": receipt["status"],
        "measurement_and_cleanup_seconds": receipt["elapsed_seconds"],
        "attempted_entries": len(results),
        "completed_entries": sum(r["supervisor"]["status"] == "COMPLETE" for r in results),
        "unattempted_entries": len(unattempted),
        "unattempted": unattempted,
        "entries": results,
        "formal_experiment": False,
        "holdout_evaluated": False,
        "source_unchanged": source_identity() == source,
    }
    write_json(output / "calibration-summary.json", result)
    return result
