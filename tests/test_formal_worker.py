import json
import time

import pytest
from sklearn.metrics import log_loss

from hpo_budget_lab.artifacts import exclusive_json, load_artifact, save_artifact, select_artifact
from hpo_budget_lab.data import load_training, sha256
from hpo_budget_lab.model import config_seed, train_epochs
from hpo_budget_lab.runner import environment_identity, source_identity
from hpo_budget_lab.study import StudySession


def test_snapshot_reproduces_final_loss(bundle, tmp_path):
    data = load_training(bundle)
    snapshots = []
    params = {"width": 32, "alpha": 0.001, "learning_rate_init": 0.001}
    rows = list(
        train_epochs(
            data, params, 17, 2, snapshot=lambda prep, model: snapshots.append((prep, model))
        )
    )
    prep, model = snapshots[0]
    assert (
        log_loss(data["y_valid"], model.predict_proba(prep.transform(data["x_valid"])))
        == rows[-1]["loss"]
    )
    meta = save_artifact(
        tmp_path, 0, params, 17, {"manifest": "m", "source": "s"}, rows[-1]["loss"], prep, model
    )
    assert load_artifact(tmp_path, meta)[1].predict_proba(
        prep.transform(data["x_valid"])
    ).shape == (len(data["y_valid"]), 2)
    (tmp_path / "artifacts/trial-0.pkl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        load_artifact(tmp_path, meta)


def make_run(root, bundle, arm="tpe-median", count=6):
    run = root
    run.mkdir()
    config = {
        "bundle": str(bundle),
        "manifest": sha256(bundle / "manifest.json"),
        "source": source_identity(),
        "environment": environment_identity(),
        "arm": arm,
        "seed": 101,
        "epochs": 2,
        "seconds": 1000,
    }
    exclusive_json(run / "run.json", config)
    identity = {k: config[k] for k in ("manifest", "source", "environment", "epochs")}
    with StudySession(run / "study", identity, arm, 101) as session:
        for number in range(count):
            trial, params = session.ask()
            snapshots = []
            rows = list(
                train_epochs(
                    load_training(bundle),
                    params,
                    config_seed(101, params),
                    2,
                    snapshot=lambda p, m, snapshots=snapshots: snapshots.append((p, m)),
                )
            )
            session.report(trial, rows[0])
            if number % 2:
                session.finish(trial, "PRUNED")
            else:
                session.report(trial, rows[1])
                save_artifact(
                    run,
                    number,
                    params,
                    config_seed(101, params),
                    identity,
                    rows[-1]["loss"],
                    *snapshots[0],
                )
                session.finish(
                    trial,
                    "COMPLETE",
                    rows[-1]["loss"],
                    observed_elapsed=time.monotonic() - session.origin,
                )
    return run


def test_late_artifact_cannot_replace_eligible_incumbent(tmp_path, bundle):
    run = make_run(tmp_path / "run", bundle, count=3)
    events = run / "study/events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    for row in rows:
        if row["event"] == "trial_end" and row["number"] == 2:
            row["elapsed"] = 1001
    events.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert select_artifact(run)["number"] == 0


def test_artifact_identity_tampering_refused(tmp_path, bundle):
    run = make_run(tmp_path / "run", bundle, count=1)
    metadata = run / "artifacts/trial-0.json"
    value = json.loads(metadata.read_text())
    value["model_seed"] += 1
    metadata.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="identity"):
        select_artifact(run)


def test_formal_search_saves_before_complete_and_never_opens_holdout(tmp_path, bundle, monkeypatch):
    import sys
    import types

    import numpy as np

    from hpo_budget_lab import formal_worker

    monkeypatch.setitem(
        sys.modules,
        "hpo_budget_lab.resource",
        types.SimpleNamespace(configure_worker=lambda affinity: {}),
    )
    run = tmp_path / "formal"
    run.mkdir()
    origin = time.monotonic()
    config = {
        "bundle": str(bundle),
        "manifest": sha256(bundle / "manifest.json"),
        "source": source_identity(),
        "environment": environment_identity(),
        "arm": "random",
        "seed": 101,
        "epochs": 2,
        "seconds": 10,
        "origin": origin,
        "deadline": origin + 10,
        "affinity": 0,
    }
    exclusive_json(run / "run.json", config)
    original_load = np.load

    def guard(path, *args, **kwargs):
        assert not str(path).endswith("holdout.npz")
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guard)
    original_finish = StudySession.finish

    def finish(session, trial, status, *args, **kwargs):
        if status == "COMPLETE":
            assert (run / f"artifacts/trial-{trial.number}.json").exists()
            assert (run / f"artifacts/trial-{trial.number}.pkl").exists()
        result = original_finish(session, trial, status, *args, **kwargs)
        config["deadline"] = 0
        return result

    monkeypatch.setattr(StudySession, "finish", finish)
    formal_worker.execute(run, config)
    assert select_artifact(run)["number"] == 0


def test_partial_tail_retains_earlier_eligible_artifact(tmp_path, bundle):
    run = make_run(tmp_path / "run", bundle, count=1)
    with (run / "study/events.jsonl").open("ab") as stream:
        stream.write(b'{"event":')
    assert select_artifact(run)["number"] == 0
