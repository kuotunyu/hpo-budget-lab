"""Freeze original selection and a reproducible per-study audit sample."""

import json
import random
from pathlib import Path

from .artifacts import exclusive_json, select_artifact
from .data import sha256
from .records import read_events
from .runner import environment_identity, source_identity

RAW_FILES = ("run.json", "study/events.jsonl", "study/identity.json")


def frozen_identity(run):
    run = Path(run).resolve()
    config = json.loads((run / "run.json").read_text())
    manifest = json.loads((Path(config["bundle"]) / "manifest.json").read_text())
    _, partial = read_events(run / "study/events.jsonl")
    return {
        "ledger_partial": partial,
        "run": str(run),
        "identity": {k: config[k] for k in ("manifest", "source", "environment", "epochs")},
        "training_sha256": manifest["training_sha256"],
        "raw": {name: sha256(run / name) for name in RAW_FILES},
    }


def validate_entry(entry):
    if set(entry["raw"]) != set(RAW_FILES) or set(entry["identity"]) != {
        "manifest",
        "source",
        "environment",
        "epochs",
    }:
        raise ValueError("incomplete frozen identity")
    run = Path(entry["run"])
    if any(sha256(run / name) != value for name, value in entry["raw"].items()):
        raise ValueError("frozen raw identity mismatch")
    config = json.loads((run / "run.json").read_text())
    if any(config[k] != value for k, value in entry["identity"].items()):
        raise ValueError("frozen configuration identity mismatch")
    if environment_identity() != entry["identity"]["environment"]:
        raise ValueError("frozen environment identity mismatch")
    bundle = Path(config["bundle"])
    if source_identity() != entry["identity"]["source"]:
        raise ValueError("frozen source identity mismatch")
    if sha256(bundle / "manifest.json") != entry["identity"]["manifest"]:
        raise ValueError("frozen manifest identity mismatch")
    if sha256(bundle / "training.npz") != entry["training_sha256"]:
        raise ValueError("frozen training identity mismatch")
    return config


def freeze_selected(runs, output):
    selected = []
    for run in runs:
        artifact = select_artifact(run)
        selected.append({**frozen_identity(run), "artifact": artifact})
    plan = {"schema": 1, "selected": selected}
    exclusive_json(output, plan)
    return plan


def freeze_sample(runs, output):
    rng = random.Random(20261103)
    entries, studies = [], []
    for run in sorted(map(lambda p: Path(p).resolve(), runs), key=str):
        config = json.loads((run / "run.json").read_text())
        if config["arm"] != "tpe-median":
            continue
        events, partial = read_events(run / "study/events.jsonl")
        params = {e["number"]: e["params"] for e in events if e["event"] == "parameters"}
        ends = [e for e in events if e["event"] == "trial_end"]
        complete = [
            e
            for e in ends
            if e["status"] == "COMPLETE"
            and e["elapsed"] <= config["seconds"]
            and e.get("observed_elapsed") is not None
            and e["observed_elapsed"] <= config["seconds"]
        ]
        final = min((e["value"] for e in complete), default=None)
        populations = {
            "PRUNED": [
                e for e in ends if e["status"] == "PRUNED" and e["elapsed"] <= config["seconds"]
            ],
            "COMPLETE": complete,
        }
        chosen = [
            e
            for state, count in (("PRUNED", 3), ("COMPLETE", 1))
            for e in rng.sample(populations[state], min(count, len(populations[state])))
        ]
        studies.append(
            {
                "run": str(run),
                "ledger_partial": partial,
                "eligible_population": {
                    k: [e["number"] for e in v] for k, v in populations.items()
                },
                "chosen": [e["number"] for e in chosen],
                "unavailable": {
                    k: max(0, n - len(populations[k])) for k, n in (("PRUNED", 3), ("COMPLETE", 1))
                },
            }
        )
        identity = frozen_identity(run)
        from .model import config_seed

        for end in chosen:
            number = end["number"]
            prefix = [
                {"step": e["step"], "loss": e["loss"]}
                for e in events
                if e["event"] == "epoch" and e["number"] == number
            ]
            entries.append(
                {
                    **identity,
                    "number": number,
                    "status": end["status"],
                    "params": params[number],
                    "model_seed": config_seed(config["seed"], params[number]),
                    "expected_prefix": prefix,
                    "incumbent_at_stop": min(
                        (e["value"] for e in complete if e["elapsed"] < end["elapsed"]),
                        default=None,
                    ),
                    "final_incumbent": final,
                }
            )
    plan = {"schema": 1, "seed": 20261103, "studies": studies, "entries": entries}
    exclusive_json(output, plan)
    return plan
