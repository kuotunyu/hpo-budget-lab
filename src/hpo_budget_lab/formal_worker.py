"""Fresh deadline-bound search with durable fitted-model artifacts."""

import json
import sys
import time
from pathlib import Path

import optuna
from threadpoolctl import threadpool_info, threadpool_limits

from .artifacts import exclusive_json, save_artifact
from .data import load_training, sha256
from .model import config_seed, train_epochs
from .runner import environment_identity, source_identity
from .study import StudySession


def execute(path, config):
    from .resource import configure_worker

    path = Path(path)
    resource = configure_worker(config["affinity"])
    bundle = Path(config["bundle"])
    if (
        sha256(bundle / "manifest.json") != config["manifest"]
        or source_identity() != config["source"]
    ):
        raise ValueError("worker identity mismatch")
    if environment_identity() != config["environment"]:
        raise ValueError("worker environment identity mismatch")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        data = load_training(bundle)
        info = threadpool_info()
        if any(p["num_threads"] != 1 for p in info):
            raise RuntimeError("native thread limit failed")
        exclusive_json(
            path / "worker-metadata.json",
            dict(
                resource=resource,
                native_threads=[p["num_threads"] for p in info],
                startup_seconds=time.monotonic() - config["origin"],
            ),
        )
        identity = {k: config[k] for k in ("manifest", "source", "environment", "epochs")}
        with StudySession(
            path / "study", identity, config["arm"], config["seed"], origin=config["origin"]
        ) as session:
            while time.monotonic() < config["deadline"]:
                trial, params = session.ask()
                model_seed = config_seed(config["seed"], params)
                snapshots = []
                try:
                    for row in train_epochs(
                        data,
                        params,
                        model_seed,
                        config["epochs"],
                        snapshot=lambda p, m, snapshots=snapshots: snapshots.append((p, m)),
                    ):
                        if time.monotonic() >= config["deadline"]:
                            session.finish(trial, "BUDGET_EXHAUSTED")
                            break
                        session.report(trial, row)
                        if row["step"] == config["epochs"] - 1:
                            prep, model = snapshots[0]
                            save_artifact(
                                path,
                                trial.number,
                                params,
                                model_seed,
                                identity,
                                row["loss"],
                                prep,
                                model,
                            )
                            if time.monotonic() < config["deadline"]:
                                session.finish(
                                    trial,
                                    "COMPLETE",
                                    row["loss"],
                                    observed_elapsed=time.monotonic() - config["origin"],
                                )
                            else:
                                session.finish(trial, "BUDGET_EXHAUSTED")
                        elif trial.should_prune():
                            session.finish(trial, "PRUNED")
                            break
                except (ValueError, FloatingPointError, OverflowError) as exc:
                    session.finish(trial, "FAILED", reason=f"{type(exc).__name__}: {exc}")
                    raise


if __name__ == "__main__":
    target = Path(sys.argv[1])
    execute(target, json.loads((target / "run.json").read_text()))
