import json
import sys
import types

import pytest
from test_formal_worker import make_run

from hpo_budget_lab import holdout_worker, replay_worker
from hpo_budget_lab.audit import freeze_sample, freeze_selected, validate_entry


def test_empty_sample_is_exclusive_and_deterministic(tmp_path):
    first = freeze_sample([], tmp_path / "a.json")
    assert first == freeze_sample([], tmp_path / "b.json")
    assert first["entries"] == []
    import pytest

    with pytest.raises(FileExistsError):
        freeze_sample([], tmp_path / "a.json")


@pytest.fixture
def resource_stub(monkeypatch):
    # Actual process policy belongs to controller; avoid changing pytest affinity/priority.
    monkeypatch.setitem(
        sys.modules,
        "hpo_budget_lab.resource",
        types.SimpleNamespace(configure_worker=lambda affinity: {}),
    )


def test_sample_without_replacement_and_replay_exact_prefix(tmp_path, bundle, resource_stub):
    run = make_run(tmp_path / "run", bundle, count=8)
    plan = freeze_sample([run], tmp_path / "plan.json")
    assert plan == freeze_sample([run], tmp_path / "plan2.json")
    assert len(plan["entries"]) == 4
    assert len({entry["number"] for entry in plan["entries"]}) == 4
    assert len([e for e in plan["entries"] if e["status"] == "PRUNED"]) == 3
    output = tmp_path / "replay"
    output.mkdir()
    result = replay_worker.execute(output, {"entry": plan["entries"][0], "affinity": 0})
    assert result["prefix_verified"]
    assert not result["holdout_evaluated"]
    bad = json.loads(json.dumps(plan["entries"][0]))
    bad["expected_prefix"][0]["loss"] += 1
    other = tmp_path / "mismatch"
    other.mkdir()
    result = replay_worker.execute(other, {"entry": bad, "affinity": 0})
    assert not result["prefix_verified"]
    assert all(v is None for v in result["comparisons"].values())
    (run / "study/events.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="raw"):
        validate_entry(plan["entries"][0])


def test_holdout_scores_frozen_models_without_fit(tmp_path, bundle, resource_stub, monkeypatch):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline

    run = make_run(tmp_path / "run", bundle, count=3)
    selected = freeze_selected([run], tmp_path / "selected.json")["selected"]

    def forbidden(*args, **kwargs):
        raise AssertionError("holdout must never fit")

    monkeypatch.setattr(MLPClassifier, "partial_fit", forbidden)
    monkeypatch.setattr(MLPClassifier, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    output = tmp_path / "holdout"
    output.mkdir()
    assert (
        holdout_worker.execute(output, {"selected": selected, "affinity": 0})["scores"][0]["status"]
        == "COMPLETE"
    )
    assert selected == json.loads((tmp_path / "selected.json").read_text())["selected"]
    with pytest.raises(FileExistsError):
        holdout_worker.execute(output, {"selected": selected, "affinity": 0})


def test_all_selections_validated_before_any_holdout(tmp_path, bundle, resource_stub, monkeypatch):
    import numpy as np

    run = make_run(tmp_path / "run", bundle, count=1)
    run2 = make_run(tmp_path / "run2", bundle, count=1)
    selected = freeze_selected([run, run2], tmp_path / "selected.json")["selected"]
    (run2 / "artifacts/trial-0.pkl").write_bytes(b"tamper")
    original = np.load

    def guarded(path, *args, **kwargs):
        assert not str(path).endswith("holdout.npz")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guarded)
    output = tmp_path / "holdout"
    output.mkdir()
    with pytest.raises(ValueError, match="hash"):
        holdout_worker.execute(output, {"selected": selected, "affinity": 0})


def test_repeated_holdout_refuses_before_prediction(tmp_path, bundle, resource_stub, monkeypatch):
    from sklearn.neural_network import MLPClassifier

    run = make_run(tmp_path / "run", bundle, count=1)
    selected = freeze_selected([run], tmp_path / "selected.json")["selected"]
    output = tmp_path / "holdout"
    output.mkdir()
    holdout_worker.execute(output, {"selected": selected, "affinity": 0})

    def forbidden(*args, **kwargs):
        raise AssertionError("a second scoring attempt occurred")

    monkeypatch.setattr(MLPClassifier, "predict_proba", forbidden)
    with pytest.raises(FileExistsError):
        holdout_worker.execute(output, {"selected": selected, "affinity": 0})


def test_frozen_unavailable_cannot_hide_existing_selection(tmp_path, bundle, resource_stub):
    run = make_run(tmp_path / "run", bundle, count=1)
    selected = freeze_selected([run], tmp_path / "selected.json")["selected"]
    selected[0]["artifact"] = None
    output = tmp_path / "holdout"
    output.mkdir()
    with pytest.raises(ValueError, match="selection"):
        holdout_worker.execute(output, {"selected": selected, "affinity": 0})


def test_failed_holdout_attempt_is_retained_exclusively(tmp_path, bundle, resource_stub):
    run = make_run(tmp_path / "run", bundle, count=1)
    selected = freeze_selected([run], tmp_path / "selected.json")["selected"]
    (run / "artifacts/trial-0.pkl").write_bytes(b"tampered")
    output = tmp_path / "holdout"
    output.mkdir()
    with pytest.raises(ValueError):
        holdout_worker.execute(output, {"selected": selected, "affinity": 0})
    assert (output / "attempt.json").exists()
    with pytest.raises(FileExistsError):
        holdout_worker.execute(output, {"selected": selected, "affinity": 0})


def test_sample_discloses_partial_tail_and_excludes_late_terminals(tmp_path, bundle):
    run = make_run(tmp_path / "run", bundle, count=8)
    events = run / "study/events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    for row in rows:
        if row["event"] == "trial_end" and row["number"] in (6, 7):
            row["elapsed"] = 1001
    events.write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"event":')
    plan = freeze_sample([run], tmp_path / "plan.json")
    assert plan["studies"][0]["ledger_partial"]
    assert all(entry["number"] not in (6, 7) for entry in plan["entries"])
    assert plan["studies"][0]["eligible_population"]["COMPLETE"] == [0, 2, 4]


def test_replay_retains_epochs_when_interrupted_and_on_mismatch(
    tmp_path, bundle, resource_stub, monkeypatch
):
    run = make_run(tmp_path / "run", bundle, count=1)
    entry = freeze_sample([run], tmp_path / "plan.json")["entries"][0]
    original = replay_worker.train_epochs

    def interrupted(*args, **kwargs):
        for row in original(*args, **kwargs):
            yield row
            raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(replay_worker, "train_epochs", interrupted)
    output = tmp_path / "interrupted"
    output.mkdir()
    with pytest.raises(RuntimeError, match="interruption"):
        replay_worker.execute(output, {"entry": entry, "affinity": 0})
    rows = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["step"] == 0
    assert rows[0]["loss"] == entry["expected_prefix"][0]["loss"]
    assert not (output / "result.json").exists()
    monkeypatch.setattr(replay_worker, "train_epochs", original)
    entry["expected_prefix"][0]["loss"] += 1
    output = tmp_path / "mismatch"
    output.mkdir()
    assert not replay_worker.execute(output, {"entry": entry, "affinity": 0})["prefix_verified"]
    assert len((output / "epochs.jsonl").read_text().splitlines()) == 2


def test_holdout_retains_scores_before_later_prediction_error(
    tmp_path, bundle, resource_stub, monkeypatch
):
    from sklearn.neural_network import MLPClassifier

    run = make_run(tmp_path / "run", bundle, count=1)
    run2 = make_run(tmp_path / "run2", bundle, count=1)
    unavailable = make_run(tmp_path / "empty", bundle, count=0)
    selected = freeze_selected([unavailable, run, run2], tmp_path / "selected.json")["selected"]
    original = MLPClassifier.predict_proba
    calls = []

    def interrupted(model, *args, **kwargs):
        calls.append(model)
        if len(calls) == 2:
            raise RuntimeError("synthetic scoring error")
        return original(model, *args, **kwargs)

    monkeypatch.setattr(MLPClassifier, "predict_proba", interrupted)
    output = tmp_path / "scores"
    output.mkdir()
    with pytest.raises(RuntimeError, match="scoring"):
        holdout_worker.execute(output, {"selected": selected, "affinity": 0})
    rows = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    assert [row["status"] for row in rows] == ["UNAVAILABLE", "COMPLETE"]
    assert rows[1]["run"] == str(run.resolve())
    assert not (output / "result.json").exists()
    with pytest.raises(FileExistsError):
        holdout_worker.execute(output, {"selected": selected, "affinity": 0})
