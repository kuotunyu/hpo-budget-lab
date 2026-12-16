import json

import numpy as np
import optuna
import pytest

from hpo_budget_lab.study import StudySession, components


def test_arm_configuration_and_pruning_warmup():
    for arm, sampler, pruner in [
        ("random", optuna.samplers.RandomSampler, optuna.pruners.NopPruner),
        ("tpe", optuna.samplers.TPESampler, optuna.pruners.NopPruner),
        ("tpe-median", optuna.samplers.TPESampler, optuna.pruners.MedianPruner),
    ]:
        a, b = components(arm, 42)
        assert isinstance(a, sampler) and isinstance(b, pruner)
    sampler, pruner = components("tpe-median", 42)
    study = optuna.create_study(sampler=sampler, pruner=pruner)
    for _ in range(5):
        trial = study.ask()
        for step in range(6):
            trial.report(0.1, step)
        study.tell(trial, 0.1)
    trial = study.ask()
    trial.report(0.9, 4)
    assert not trial.should_prune()
    trial.report(0.9, 5)
    assert trial.should_prune()


def run_trials(session, n):
    for _ in range(n):
        trial, params = session.ask()
        session.report(trial, {"step": 0, "loss": params["alpha"] + 0.1})
        session.finish(trial, "COMPLETE", params["alpha"] + 0.1)
    return [(t.params, t.value, t.state.name) for t in session.study.trials]


def test_tpe_resume_beyond_startup_matches_uninterrupted(tmp_path):
    with StudySession(tmp_path / "whole", {"data": "a"}, "tpe", 9) as session:
        whole = run_trials(session, 12)
    with StudySession(tmp_path / "resumed", {"data": "a"}, "tpe", 9) as session:
        run_trials(session, 6)
    with StudySession(tmp_path / "resumed", {"data": "a"}, "tpe", 9, resume=True) as session:
        resumed = run_trials(session, 6)
    assert whole == resumed


def test_changed_identity_refuses_resume(tmp_path):
    path = tmp_path / "study"
    with StudySession(path, {"data": "a"}, "random", 1):
        pass
    with pytest.raises(ValueError, match="identity"):
        StudySession(path, {"data": "b"}, "random", 1, resume=True)
    with pytest.raises(FileExistsError):
        StudySession(path, {"data": "a"}, "random", 1)


def test_crashed_running_trial_refuses_stale_checkpoint(tmp_path):
    path = tmp_path / "study"
    with StudySession(path, {}, "random", 1) as session:
        session.ask()
    with pytest.raises(ValueError, match="checkpoint"):
        StudySession(path, {}, "random", 1, resume=True)


def test_nan_is_failed_and_not_best_seen_complete(tmp_path):
    with StudySession(tmp_path / "study", {}, "random", 1) as session:
        trial, _ = session.ask()
        session.report(trial, {"step": 0, "loss": 0.1})
        session.finish(trial, "COMPLETE", np.nan)
        assert session.study.trials[0].state.name == "FAIL"
        events = [json.loads(s) for s in session.events.read_text().splitlines()]
        assert events[-1]["status"] == "FAILED"
        assert events[-1]["value"] is None


def test_snapshot_tamper_rejected_before_unpickling(tmp_path):
    path = tmp_path / "study"
    with StudySession(path, {}, "random", 1):
        pass
    (path / "checkpoint.pkl").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        StudySession(path, {}, "random", 1, resume=True)


@pytest.mark.parametrize("mutation", ["delete", "truncate", "change"])
def test_event_ledger_mismatch_refuses_resume(tmp_path, mutation):
    path = tmp_path / "study"
    with StudySession(path, {}, "random", 1) as session:
        run_trials(session, 1)
    events = path / "events.jsonl"
    if mutation == "delete":
        events.unlink()
    elif mutation == "truncate":
        events.write_bytes(events.read_bytes()[:-10])
    else:
        events.write_bytes(events.read_bytes().replace(b'"loss":', b'"lost":'))
    with pytest.raises(ValueError, match="ledger"):
        StudySession(path, {}, "random", 1, resume=True)
