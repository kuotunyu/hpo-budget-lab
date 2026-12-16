"""Replay a frozen audit trial without touching holdout or original study."""

import json
import math
import sys
from pathlib import Path

from .artifacts import exclusive_json
from .audit import validate_entry
from .data import load_training
from .model import train_epochs
from .records import append_json


def execute(output, config):
    exclusive_json(Path(output) / "attempt.json", config)
    from .resource import configure_worker

    resource = configure_worker(config["affinity"])
    entry = config["entry"]
    original = validate_entry(entry)
    prefix = entry["expected_prefix"]
    if (
        not prefix
        or any(not math.isfinite(row["loss"]) for row in prefix)
        or [r["step"] for r in prefix] != list(range(len(prefix)))
        or len(prefix) > original["epochs"]
    ):
        raise ValueError("invalid frozen prefix")
    rows = []
    for row in train_epochs(
        load_training(Path(original["bundle"])),
        entry["params"],
        entry["model_seed"],
        original["epochs"],
    ):
        append_json(Path(output) / "epochs.jsonl", row)
        rows.append(row)
    if len(rows) != original["epochs"] or any(not math.isfinite(row["loss"]) for row in rows):
        raise ValueError("invalid replay trajectory")
    verified = all(
        math.isclose(row["loss"], expected["loss"], abs_tol=1e-8, rel_tol=1e-6)
        for row, expected in zip(rows, prefix, strict=False)
    )
    final = rows[-1]["loss"]
    result = {
        "prefix_verified": verified,
        "final_loss": final,
        "number": entry["number"],
        "resource": resource,
        "holdout_evaluated": False,
        "comparisons": {
            key: None if not verified or entry[key] is None else final < entry[key]
            for key in ("incumbent_at_stop", "final_incumbent")
        },
    }
    exclusive_json(Path(output) / "result.json", result)
    return result


if __name__ == "__main__":
    target = Path(sys.argv[1])
    execute(target, json.loads((target / "config.json").read_text()))
