import json

import pytest

from hpo_budget_lab import formal_report


def test_endpoint_does_not_look_ahead_or_invent_missing_incumbent():
    curve = [
        {"elapsed": 12.0, "loss": 0.5},
        {"elapsed": 60.1, "loss": 0.3},
        {"elapsed": 181.0, "loss": 0.1},
    ]
    assert formal_report.endpoint(curve, 10) is None
    assert formal_report.endpoint(curve, 60) == 0.5
    assert formal_report.endpoint(curve, 180) == 0.3


def test_paired_comparison_uses_only_available_pairs_and_keeps_datasets_separate():
    rows = [
        {"dataset": "spambase", "arm": "random", "seed": 101, "loss": 0.5},
        {"dataset": "spambase", "arm": "tpe", "seed": 101, "loss": 0.3},
        {"dataset": "spambase", "arm": "tpe", "seed": 102, "loss": 0.1},
        {"dataset": "magic", "arm": "random", "seed": 101, "loss": 2.0},
    ]
    result = formal_report.statistics_by_group(rows)
    assert result["spambase"]["paired"]["tpe-minus-random"]["pairs"] == 1
    assert abs(result["spambase"]["paired"]["tpe-minus-random"]["median_difference"] + 0.2) < 1e-12
    assert result["magic"]["paired"]["tpe-minus-random"]["pairs"] == 0
    assert result["magic"]["paired"]["tpe-minus-random"]["median_difference"] is None


def test_report_refuses_frozen_raw_modification(tmp_path):
    from hpo_budget_lab.data import sha256

    run = tmp_path / "run"
    run.mkdir()
    raw = run / "raw.json"
    raw.write_text("{}")
    (tmp_path / "selected.json").write_text(
        json.dumps({"selected": [{"run": str(run), "raw": {"raw.json": sha256(raw)}}]})
    )
    raw.write_text('{"changed":true}')
    with pytest.raises(ValueError):
        formal_report.verify_frozen_records(tmp_path)
