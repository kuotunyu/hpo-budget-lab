import json
import time

import optuna

from hpo_budget_lab import study, worker
from hpo_budget_lab.data import sha256
from hpo_budget_lab.runner import environment_identity, source_identity


def config(bundle):
    start = time.monotonic()
    return {
        "bundle": str(bundle),
        "manifest": sha256(bundle / "manifest.json"),
        "source": source_identity(),
        "environment": environment_identity(),
        "epochs": 3,
        "max_trials": 1,
        "arm": "tpe-median",
        "seed": 17,
        "origin": start,
        "deadline": start + 20,
    }


def test_worker_keeps_final_loss_even_when_middle_epoch_is_better(bundle, tmp_path, monkeypatch):
    def objective(*_):
        for step, value in enumerate([0.3, 0.1, 0.4]):
            yield {"step": step, "loss": value}

    monkeypatch.setattr(worker, "train_epochs", objective)
    run = tmp_path / "run"
    run.mkdir()
    worker.execute(run, config(bundle))
    rows = [json.loads(s) for s in (run / "study/events.jsonl").read_text().splitlines()]
    terminal = rows[-1]
    assert terminal["status"] == "COMPLETE"
    assert terminal["value"] == 0.4


def test_pruned_worker_does_not_publish_partial_value(bundle, tmp_path, monkeypatch):
    def objective(*_):
        yield {"step": 0, "loss": 0.9}
        raise AssertionError("worker must stop consuming a pruned trial")

    def components(*_):
        return optuna.samplers.RandomSampler(seed=17), optuna.pruners.ThresholdPruner(upper=0.5)

    monkeypatch.setattr(worker, "train_epochs", objective)
    monkeypatch.setattr(study, "components", components)
    run = tmp_path / "run"
    run.mkdir()
    worker.execute(run, config(bundle))
    rows = [json.loads(s) for s in (run / "study/events.jsonl").read_text().splitlines()]
    assert rows[-1]["status"] == "PRUNED"
    assert rows[-1]["value"] is None
