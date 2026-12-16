"""Score each frozen fitted artifact once; no fitting or selection by scores."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from threadpoolctl import threadpool_limits

from .artifacts import exclusive_json, load_artifact, verify_artifact
from .audit import validate_entry
from .data import sha256
from .records import append_json


def execute(output, config):
    exclusive_json(Path(output) / "attempt.json", config)
    if (Path(output) / "result.json").exists():
        raise FileExistsError("holdout result already exists")
    from .resource import configure_worker

    resource = configure_worker(config["affinity"])
    entries = config["selected"]
    # Validate the entire frozen selection before opening any holdout array.
    validated = []
    seen = set()
    for entry in entries:
        if entry["run"] in seen:
            raise ValueError("duplicate frozen selection")
        seen.add(entry["run"])
        original = validate_entry(entry)
        artifact = entry["artifact"]
        from .artifacts import select_artifact

        if artifact != select_artifact(entry["run"]):
            raise ValueError("frozen selection changed")
        if artifact is not None:
            verify_artifact(entry["run"], artifact)
            bundle = Path(original["bundle"])
            manifest = json.loads((bundle / "manifest.json").read_text())
            if sha256(bundle / "holdout.npz") != manifest["holdout_sha256"]:
                raise ValueError("holdout hash mismatch")
        validated.append((entry, original))
    scores = []
    with threadpool_limits(limits=1):
        for entry, original in validated:
            artifact = entry["artifact"]
            if artifact is None:
                score = {"run": entry["run"], "status": "UNAVAILABLE"}
                append_json(Path(output) / "scores.jsonl", score)
                scores.append(score)
                continue
            prep, model = load_artifact(entry["run"], artifact)
            with np.load(Path(original["bundle"]) / "holdout.npz", allow_pickle=False) as data:
                proba = model.predict_proba(prep.transform(data["x_test"]))
                y = data["y_test"]
                loss = float(log_loss(y, proba, labels=[0, 1]))
                if not math.isfinite(loss):
                    raise ValueError("nonfinite holdout loss")
                score = {
                    "run": entry["run"],
                    "number": artifact["number"],
                    "status": "COMPLETE",
                    "loss": loss,
                    "accuracy": float(accuracy_score(y, proba.argmax(axis=1))),
                    "balanced_accuracy": float(balanced_accuracy_score(y, proba.argmax(axis=1))),
                }
                append_json(Path(output) / "scores.jsonl", score)
                scores.append(score)
    result = {"scores": scores, "resource": resource, "refitted": False}
    exclusive_json(Path(output) / "result.json", result)
    return result


if __name__ == "__main__":
    target = Path(sys.argv[1])
    execute(target, json.loads((target / "config.json").read_text()))
