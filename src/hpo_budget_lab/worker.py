"""Single sequential worker. Parent enforces the hard wall deadline."""

import json
import sys
import time
from pathlib import Path

import optuna
from threadpoolctl import threadpool_info, threadpool_limits

from .data import load_training, sha256
from .model import config_seed, train_epochs
from .records import write_json
from .runner import source_identity
from .study import StudySession


def execute(path, config):
    bundle = Path(config["bundle"])
    if sha256(bundle / "manifest.json") != config["manifest"]:
        raise ValueError("manifest changed before worker start")
    if source_identity() != config["source"]:
        raise ValueError("source changed before worker start")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        data = load_training(bundle)
        info = threadpool_info()
        if any(p["num_threads"] != 1 for p in info):
            raise RuntimeError("native thread limit failed")
        write_json(
            path / "worker-metadata.json",
            {
                "native_threads": [p["num_threads"] for p in info],
                "startup_seconds": time.monotonic() - config["origin"],
            },
        )
        identity = {k: config[k] for k in ("manifest", "source", "environment", "epochs")}
        with StudySession(
            path / "study", identity, config["arm"], config["seed"], origin=config["origin"]
        ) as session:
            for _ in range(config["max_trials"]):
                if time.monotonic() >= config["deadline"]:
                    break
                trial, params = session.ask()
                try:
                    rows = train_epochs(
                        data, params, config_seed(config["seed"], params), config["epochs"]
                    )
                    for row in rows:
                        if time.monotonic() >= config["deadline"]:
                            session.finish(trial, "BUDGET_EXHAUSTED")
                            break
                        session.report(trial, row)
                        if row["step"] == config["epochs"] - 1:
                            observed = time.monotonic() - config["origin"]
                            if time.monotonic() < config["deadline"]:
                                session.finish(
                                    trial, "COMPLETE", row["loss"], observed_elapsed=observed
                                )
                            else:
                                session.finish(trial, "BUDGET_EXHAUSTED")
                        elif trial.should_prune():
                            session.finish(trial, "PRUNED")
                            break
                except (ValueError, FloatingPointError, OverflowError) as exc:
                    session.finish(trial, "FAILED", reason=f"{type(exc).__name__}: {exc}")
                    # Preserve numerical failures; do not spend the remaining budget retrying.
                    raise


if __name__ == "__main__":
    target = Path(sys.argv[1])
    execute(target, json.loads((target / "run.json").read_text()))
