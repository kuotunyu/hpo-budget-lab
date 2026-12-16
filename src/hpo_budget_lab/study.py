"""Single-writer Optuna state, trusted local checkpoints and terminal semantics."""

import hashlib
import json
import math
import os
import pickle
import time
from pathlib import Path

import optuna
from optuna.trial import TrialState

from .records import append_json, atomic_bytes, digest, read_events, write_json

ARMS = ("random", "tpe", "tpe-median")
TERMINALS = ("COMPLETE", "PRUNED", "FAILED", "BUDGET_EXHAUSTED", "INTERRUPTED")


def components(arm: str, seed: int):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    sampler = (
        optuna.samplers.RandomSampler(seed=seed)
        if arm == "random"
        else optuna.samplers.TPESampler(seed=seed, n_startup_trials=10)
    )
    pruner = (
        optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5, n_min_trials=3)
        if arm == "tpe-median"
        else optuna.pruners.NopPruner()
    )
    return sampler, pruner


def trial_digest(study):
    return digest(
        [
            {
                "number": t.number,
                "state": t.state.name,
                "params": t.params,
                "values": t.values,
                "intermediate": t.intermediate_values,
                "user_attrs": t.user_attrs,
                "distributions": {
                    k: optuna.distributions.distribution_to_json(v)
                    for k, v in t.distributions.items()
                },
            }
            for t in study.trials
        ]
    )


class StudySession:
    def __init__(self, directory, identity, arm, seed, resume=False, origin=None):
        self.path = Path(directory)
        self.origin = time.monotonic() if origin is None else origin
        self.identity = {
            "schema": 1,
            "arm": arm,
            "seed": seed,
            "context": identity,
            "optuna": optuna.__version__,
        }
        self.events = self.path / "events.jsonl"
        self.elapsed_offset = 0.0
        self.closed = False
        sampler, pruner = components(arm, seed)
        if not resume:
            self.path.mkdir(parents=True, exist_ok=False)
            write_json(self.path / "identity.json", self.identity)
            self.events.touch(exist_ok=False)
        elif json.loads((self.path / "identity.json").read_text()) != self.identity:
            raise ValueError("identity mismatch; refusing resume")
        self.lock = self.path / "writer.lock"
        self.lock_fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(self.lock_fd, str(os.getpid()).encode())
        self.storage = None
        try:
            self.storage = optuna.storages.RDBStorage(
                "sqlite:///" + (self.path / "study.sqlite3").resolve().as_posix()
            )
            self.study = optuna.create_study(
                storage=self.storage,
                study_name="hpo",
                direction="minimize",
                sampler=sampler,
                pruner=pruner,
                load_if_exists=resume,
            )
            if resume:
                receipt = json.loads((self.path / "checkpoint.json").read_text())
                blob = (self.path / "checkpoint.pkl").read_bytes()
                if hashlib.sha256(blob).hexdigest() != receipt["sha256"]:
                    raise ValueError("checkpoint checksum mismatch")
                if receipt["trials"] != trial_digest(self.study):
                    raise ValueError("database/checkpoint mismatch; preserve interrupted evidence")
                if (
                    not self.events.exists()
                    or hashlib.sha256(self.events.read_bytes()).hexdigest() != receipt["ledger"]
                ):
                    raise ValueError("event ledger/checkpoint mismatch")
                if any(t.state == TrialState.RUNNING for t in self.study.trials):
                    raise ValueError("checkpoint contains running trial")
                # Only this runner's trusted local snapshots; hashes are not authentication.
                self.study.sampler, self.study.pruner = pickle.loads(blob)
                prior, partial = read_events(self.events)
                if partial:
                    raise ValueError("partial event ledger")
                self.elapsed_offset = prior[-1]["elapsed"] if prior else 0.0
                self.emit("session_resume", timing_comparable=False)
                self.checkpoint()
            else:
                self.checkpoint()
        except BaseException:
            self.close()
            raise

    def emit(self, event, **fields):
        append_json(
            self.events,
            {
                "event": event,
                "elapsed": self.elapsed_offset + time.monotonic() - self.origin,
                **fields,
            },
        )

    def ask(self):
        trial = self.study.ask()
        self.emit("trial_start", number=trial.number)
        params = {
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "width": trial.suggest_categorical("width", [32, 64, 128]),
        }
        self.emit("parameters", number=trial.number, params=params)
        return trial, params

    def report(self, trial, row):
        if not math.isfinite(row["loss"]):
            raise ValueError("nonfinite intermediate loss")
        trial.report(row["loss"], row["step"])
        self.emit("epoch", number=trial.number, **row)

    def finish(self, trial, status, value=None, reason=None, observed_elapsed=None):
        if status not in TERMINALS:
            raise ValueError("unknown terminal status")
        if status == "COMPLETE" and (value is None or not math.isfinite(value)):
            status, value, reason = "FAILED", None, "nonfinite final objective"
        if status != "COMPLETE":
            value = None
        trial.set_user_attr("terminal_status", status)
        state = {"COMPLETE": TrialState.COMPLETE, "PRUNED": TrialState.PRUNED}.get(
            status, TrialState.FAIL
        )
        self.study.tell(trial, values=value, state=state)
        self.emit(
            "trial_end",
            number=trial.number,
            status=status,
            value=value,
            reason=reason,
            observed_elapsed=observed_elapsed,
        )
        self.checkpoint()

    def checkpoint(self):
        if any(t.state == TrialState.RUNNING for t in self.study.trials):
            raise ValueError("checkpoint only at a clean trial boundary")
        blob = pickle.dumps((self.study.sampler, self.study.pruner), protocol=5)
        atomic_bytes(self.path / "checkpoint.pkl", blob)
        write_json(
            self.path / "checkpoint.json",
            {
                "sha256": hashlib.sha256(blob).hexdigest(),
                "trials": trial_digest(self.study),
                "ledger": hashlib.sha256(self.events.read_bytes()).hexdigest(),
            },
        )

    def close(self):
        if not self.closed:
            if self.storage is not None:
                self.storage.remove_session()
                self.storage.engine.dispose()
            os.close(self.lock_fd)
            self.lock.unlink()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
