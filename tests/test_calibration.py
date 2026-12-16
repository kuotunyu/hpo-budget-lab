import json

import pytest

from hpo_budget_lab.calibration import calibrate, schedule
from hpo_budget_lab.records import write_json


def test_schedule_uses_both_tasks_rotated_arms_with_bounded_budget():
    plan = schedule()
    assert [(p["dataset"], p["arm"]) for p in plan] == [
        ("spambase", "random"),
        ("spambase", "tpe"),
        ("spambase", "tpe-median"),
        ("magic", "tpe-median"),
        ("magic", "random"),
        ("magic", "tpe"),
    ]
    assert all(p["max_trials"] == 12 and p["seconds"] == 80 for p in plan)
    assert sum(p["seconds"] for p in plan) == 480


def test_campaign_expiry_leaves_unattempted_entries_and_cannot_rerun(tmp_path, bundle):
    output = tmp_path / "calibration"
    # The real worker cannot import sklearn/start a model in 1ms. No fake production mode.
    result = calibrate({"spambase": bundle, "magic": bundle}, output, seconds=0.001)
    assert result["status"] == "BUDGET_EXHAUSTED"
    assert result["completed_entries"] == 0
    assert result["unattempted_entries"] == 6
    before = (output / "receipt.json").read_bytes()
    with pytest.raises(FileExistsError):
        calibrate({"spambase": bundle, "magic": bundle}, output, seconds=0.001)
    assert (output / "receipt.json").read_bytes() == before
    assert json.loads((output / "plan.json").read_text())["formal_experiment"] is False


@pytest.mark.parametrize("seconds", [0, -1, 601, float("nan"), float("inf")])
def test_aggregate_budget_cannot_be_unbounded(tmp_path, bundle, seconds):
    with pytest.raises(ValueError):
        calibrate({"spambase": bundle, "magic": bundle}, tmp_path / "bad", seconds=seconds)
    assert not (tmp_path / "bad").exists()


def test_inline_schedule_stops_at_aggregate_deadline_and_retains_entry_receipts(
    tmp_path, monkeypatch
):
    from hpo_budget_lab import calibration_worker

    clock = [100.0]
    calls = []
    plan = {
        "schedule": schedule(),
        "deadline": 260.0,
        "bundles": {"spambase": "unused", "magic": "unused"},
        "manifests": {"spambase": "fixture", "magic": "fixture"},
        "source": "fixture",
        "environment": {},
    }
    write_json(tmp_path / "plan.json", plan)
    monkeypatch.setattr(calibration_worker.sys, "argv", ["calibration", str(tmp_path)])
    monkeypatch.setattr(calibration_worker.time, "monotonic", lambda: clock[0])

    def finish_epoch(path, config):
        calls.append((path.name, config["seconds"]))
        clock[0] += 81.0  # an in-flight epoch crosses the cooperative boundary

    monkeypatch.setattr(calibration_worker, "execute", finish_epoch)
    calibration_worker.main()
    assert calls == [("00-spambase-random", 80), ("01-spambase-tpe", 79.0)]
    for name, _ in calls:
        receipt = json.loads((tmp_path / name / "receipt.json").read_text())
        assert receipt["status"] == "BUDGET_EXHAUSTED"
        assert receipt["elapsed_seconds"] == 81.0
    assert not (tmp_path / "02-spambase-tpe-median").exists()


def test_interrupted_campaign_keeps_started_trial_and_missing_entries(
    tmp_path, bundle, monkeypatch
):
    from hpo_budget_lab import calibration
    from hpo_budget_lab.study import StudySession

    def interrupted_supervisor(command, output, seconds, origin):
        run = output / "00-spambase-random"
        run.mkdir()
        write_json(run / "run.json", {"origin": origin, "seconds": 80, "epochs": 30})
        with StudySession(run / "study", {}, "random", 17, origin=origin) as session:
            session.ask()
        receipt = {
            "status": "BUDGET_EXHAUSTED",
            "elapsed_seconds": 550,
            "returncode": 1,
            "cleanup_seconds": 0.1,
        }
        write_json(output / "receipt.json", receipt)
        return receipt

    monkeypatch.setattr(calibration, "supervise", interrupted_supervisor)
    output = tmp_path / "interrupted"
    result = calibrate({"spambase": bundle, "magic": bundle}, output)
    assert result["completed_entries"] == 0
    assert result["attempted_entries"] == 1
    assert result["unattempted_entries"] == 5
    assert result["entries"][0]["counts"]["BUDGET_EXHAUSTED"] == 1
    receipt = json.loads((output / "00-spambase-random/receipt.json").read_text())
    assert receipt["campaign_interruption"]
