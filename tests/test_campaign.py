import json
import time

import pytest


def test_schedule_is_paired_and_each_arm_runs_once_per_seed_dataset():
    from hpo_budget_lab.campaign import schedule

    entries = schedule()
    assert len(entries) == 60
    assert len({e["id"] for e in entries}) == 60
    for dataset in ["spambase", "magic"]:
        for seed in range(101, 111):
            assert sorted(
                e["arm"] for e in entries if e["dataset"] == dataset and e["seed"] == seed
            ) == ["random", "tpe", "tpe-median"]
    assert entries[0]["arm"] != entries[3]["arm"] or entries[1]["arm"] != entries[4]["arm"]


def test_prepare_refuses_overwrite_and_tampered_schedule(tmp_path, formal_bundles):
    from hpo_budget_lab.campaign import prepare, validate_campaign

    path = tmp_path / "campaign"
    prepare(formal_bundles, path)
    with pytest.raises(FileExistsError):
        prepare(formal_bundles, path)
    assert validate_campaign(path)["seconds"] == 180
    config = json.loads((path / "campaign.json").read_text())
    config["entries"][0]["seconds"] = 999
    (path / "campaign.json").write_text(json.dumps(config))
    with pytest.raises(ValueError):
        validate_campaign(path)


def test_blocked_admission_runs_no_worker_and_cannot_retry(tmp_path, formal_bundles, monkeypatch):
    from hpo_budget_lab import campaign
    from hpo_budget_lab.data import sha256

    path = tmp_path / "campaign"
    campaign.prepare(formal_bundles, path)
    c = {
        "campaign_sha256": sha256(path / "campaign.json"),
        "created": time.time(),
        "expires": time.time() + 100,
        "affinity": 0,
        "sessions": [{"id": "fixture", "clear": True, "evidence": "synthetic test"}],
    }

    class Blocked:
        reasons = ["foreign compute"]

        def __init__(self, *args):
            pass

        def start(self):
            pass

        def check(self):
            return False

        def close(self):
            pass

    monkeypatch.setattr(campaign, "ResourceGuard", Blocked)
    result = campaign.execute(path, c, lease=tmp_path / "lease")
    assert result["status"] == "RESOURCE_BLOCKED"
    assert result["completed_searches"] == 0
    assert not (path / "runs").exists()
    with pytest.raises(FileExistsError):
        campaign.execute(path, c, lease=tmp_path / "lease")


def test_expected_budget_end_is_allowed_but_failure_blocks():
    from hpo_budget_lab.campaign import search_acceptable

    good = {
        "supervisor": {"status": "BUDGET_EXHAUSTED", "child_stopped": True},
        "source_unchanged": True,
        "counts": {"FAILED": 0, "INTERRUPTED": 0, "UNKNOWN": 0},
    }
    assert search_acceptable(good)
    good["counts"]["FAILED"] = 1
    assert not search_acceptable(good)
    good["counts"]["FAILED"] = 0
    good["supervisor"]["status"] = "RESOURCE_BLOCKED"
    assert not search_acceptable(good)


def test_formal_prepare_rejects_unapproved_or_mislabeled_bundle(tmp_path, bundle):
    from hpo_budget_lab.campaign import prepare

    with pytest.raises(ValueError):
        prepare({"spambase": bundle, "magic": bundle}, tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()


def test_expired_absolute_child_budget_never_launches(tmp_path, monkeypatch):
    from hpo_budget_lab import campaign

    def unexpected(*args, **kwargs):
        raise AssertionError("child must not start")

    monkeypatch.setattr(campaign, "supervise", unexpected)
    result = campaign._child(
        "replay_worker", tmp_path / "expired", {}, 30, None, absolute_deadline=time.monotonic() - 1
    )
    assert result["status"] == "UNATTEMPTED_BUDGET"


def test_swapped_bundles_refused(tmp_path, formal_bundles):
    from hpo_budget_lab.campaign import prepare

    with pytest.raises(ValueError):
        prepare(
            {"spambase": formal_bundles["magic"], "magic": formal_bundles["spambase"]},
            tmp_path / "c",
        )


def test_method_positions_are_balanced_within_each_dataset():
    from collections import Counter

    from hpo_budget_lab.campaign import schedule

    rows = schedule()
    for dataset in ("spambase", "magic"):
        blocks = [
            [r["arm"] for r in rows if r["dataset"] == dataset and r["seed"] == s]
            for s in range(101, 111)
        ]
        assert len(set(map(tuple, blocks))) == 6
        for arm in ("random", "tpe", "tpe-median"):
            positions = Counter(block.index(arm) for block in blocks)
            assert sorted(positions.values()) == [3, 3, 4]


def test_controller_io_cannot_extend_absolute_stage_deadline(tmp_path, monkeypatch):
    from hpo_budget_lab import campaign

    ticks = [100.0]
    monkeypatch.setattr(campaign.time, "monotonic", lambda: ticks[0])
    original = campaign.write_json

    def slow_write(path, value):
        original(path, value)
        ticks[0] += 2

    monkeypatch.setattr(campaign, "write_json", slow_write)

    def forbidden(*args, **kwargs):
        raise AssertionError("expired launch")

    monkeypatch.setattr(campaign, "supervise", forbidden)
    receipt = campaign._child(
        "replay_worker", tmp_path / "expired", {}, 30, None, absolute_deadline=101.0
    )
    assert receipt["status"] == "UNATTEMPTED_BUDGET"
    windows = []

    def admitted(command, path, seconds, origin=None, **kwargs):
        windows.append((origin, seconds))
        return {"status": "COMPLETE"}

    monkeypatch.setattr(campaign, "supervise", admitted)
    ticks[0] = 200.0
    campaign._child("replay_worker", tmp_path / "remaining", {}, 30, None, absolute_deadline=205.0)
    assert windows == [(200.0, 5.0)]
