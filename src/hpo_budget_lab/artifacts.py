"""Immutable trusted-local model artifacts; verify bytes before unpickling."""

import json
import math
import os
import pickle
from pathlib import Path

from .data import sha256
from .records import canonical, read_events


def exclusive_json(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())


def save_artifact(run, number, params, model_seed, identity, loss, preprocessing, model):
    if not math.isfinite(loss):
        raise ValueError("nonfinite artifact loss")
    directory = Path(run) / "artifacts"
    directory.mkdir(exist_ok=True)
    target = directory / f"trial-{number}.pkl"
    with target.open("xb") as stream:
        pickle.dump((preprocessing, model), stream, protocol=5)
        stream.flush()
        os.fsync(stream.fileno())
    metadata = dict(
        number=number,
        params=params,
        model_seed=model_seed,
        final_loss=loss,
        sha256=sha256(target),
        **identity,
    )
    exclusive_json(directory / f"trial-{number}.json", metadata)
    return metadata


def verify_artifact(run, metadata):
    if type(metadata["number"]) is not int or metadata["number"] < 0:
        raise ValueError("invalid artifact number")
    directory = Path(run) / "artifacts"
    disk = json.loads((directory / f"trial-{metadata['number']}.json").read_text())
    if (
        disk != metadata
        or sha256(directory / f"trial-{metadata['number']}.pkl") != metadata["sha256"]
    ):
        raise ValueError("artifact hash/metadata mismatch")
    if not math.isfinite(metadata["final_loss"]):
        raise ValueError("nonfinite artifact loss")
    return directory / f"trial-{metadata['number']}.pkl"


def load_artifact(run, metadata):
    return pickle.loads(verify_artifact(run, metadata).read_bytes())


def select_artifact(run):
    run = Path(run)
    config = json.loads((run / "run.json").read_text())
    events, _partial = read_events(run / "study/events.jsonl")
    params = {e["number"]: e["params"] for e in events if e["event"] == "parameters"}
    eligible = [
        e
        for e in events
        if e["event"] == "trial_end"
        and e["status"] == "COMPLETE"
        and e["elapsed"] <= config["seconds"]
        and e.get("observed_elapsed") is not None
        and e["observed_elapsed"] <= config["seconds"]
    ]
    selected = None
    for event in eligible:
        metadata = json.loads((run / f"artifacts/trial-{event['number']}.json").read_text())
        verify_artifact(run, metadata)
        from .model import config_seed

        if (
            any(metadata[k] != config[k] for k in ("manifest", "source", "environment", "epochs"))
            or metadata["params"] != params[event["number"]]
            or metadata["model_seed"] != config_seed(config["seed"], metadata["params"])
            or metadata["number"] != event["number"]
            or metadata["final_loss"] != event["value"]
        ):
            raise ValueError("artifact identity mismatch")
        if selected is None or (metadata["final_loss"], metadata["number"]) < (
            selected["final_loss"],
            selected["number"],
        ):
            selected = metadata
    return selected
