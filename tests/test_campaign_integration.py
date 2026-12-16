import json
import time

import pytest

from hpo_budget_lab import campaign
from hpo_budget_lab.data import sha256
from hpo_budget_lab.records import write_json


class Clear:
    reasons = []

    def __init__(self, *args):
        pass

    def start(self):
        pass

    def check(self):
        return True

    def close(self):
        pass


def clearance(path):
    return {
        "campaign_sha256": sha256(path / "campaign.json"),
        "created": time.time(),
        "expires": time.time() + 100,
        "affinity": 0,
        "sessions": [{"id": "fixture", "clear": True, "evidence": "synthetic test"}],
    }


@pytest.mark.parametrize("fail_search", [False, True])
def test_full_dispatch_or_failure_never_retries(tmp_path, formal_bundles, monkeypatch, fail_search):
    from hpo_budget_lab import audit

    path = tmp_path / "campaign"
    campaign.prepare(formal_bundles, path)
    monkeypatch.setattr(campaign, "ResourceGuard", Clear)
    monkeypatch.setattr(campaign, "configure_worker", lambda cpu: {"synthetic": True})
    searches = []
    followups = []

    def search(config, entry, out, affinity, guard):
        searches.append(entry["id"])
        return {
            "supervisor": {
                "status": "FAILED" if fail_search else "BUDGET_EXHAUSTED",
                "child_stopped": True,
            },
            "source_unchanged": True,
            "counts": {"FAILED": int(fail_search), "INTERRUPTED": 0, "UNKNOWN": 0},
        }

    monkeypatch.setattr(campaign, "run_formal", search)

    def freeze(runs, out):
        value = {"selected": [], "entries": [{"fixture": 1}, {"fixture": 2}]}
        write_json(out, value)
        return value

    monkeypatch.setattr(audit, "freeze_selected", freeze)
    monkeypatch.setattr(audit, "freeze_sample", freeze)

    def child(module, out, config, seconds, guard, absolute_deadline=None):
        followups.append((module, seconds, absolute_deadline))
        out.mkdir(parents=True)
        write_json(out / "result.json", {})
        return {"status": "BUDGET_EXHAUSTED" if len(followups) == 1 else "COMPLETE"}

    monkeypatch.setattr(campaign, "_child", child)
    state = campaign.execute(path, clearance(path), lease=tmp_path / "lease")
    assert len(searches) == (1 if fail_search else 60)
    assert len(set(searches)) == len(searches)
    assert state["status"] == ("FAILED" if fail_search else "COMPLETE")
    assert [f[0] for f in followups] == (
        [] if fail_search else ["replay_worker", "replay_worker", "holdout_worker"]
    )
    if not fail_search:
        assert [f[1] for f in followups] == [30, 30, 900]
        assert followups[0][2] == followups[1][2]
    assert not (tmp_path / "lease").exists()
    with pytest.raises(FileExistsError):
        campaign.execute(path, clearance(path), lease=tmp_path / "lease")


def test_existing_lease_is_preserved_and_no_worker_dispatched(tmp_path, formal_bundles):
    path = tmp_path / "campaign"
    campaign.prepare(formal_bundles, path)
    lease = tmp_path / "lease"
    lease.write_text("retained unrelated identity")
    with pytest.raises(FileExistsError):
        campaign.execute(path, clearance(path), lease=lease)
    assert lease.read_text() == "retained unrelated identity"
    assert not (path / "runs").exists()
    assert json.loads((path / "status.json").read_text())["formal_started"] is False


def test_real_synthetic_worker_replay_and_scoring(tmp_path, bundle):
    from hpo_budget_lab.audit import freeze_sample, freeze_selected
    from hpo_budget_lab.runner import environment_identity, source_identity

    config = {
        "bundles": {
            "fixture": {
                "path": str(bundle),
                "hashes": {"manifest.json": sha256(bundle / "manifest.json")},
            }
        },
        "source": source_identity(),
        "environment": environment_identity(),
        "epochs": 2,
    }
    entry = {"dataset": "fixture", "arm": "tpe-median", "seed": 101, "seconds": 6}
    run = tmp_path / "run"
    summary = campaign.run_formal(config, entry, run, 0, Clear())
    assert summary["artifact"] is not None
    assert summary["counts"]["COMPLETE"] >= 1
    assert summary["native_threads"] and set(summary["native_threads"]) == {1}
    resource = json.loads((run / "worker-metadata.json").read_text())["resource"]
    assert resource["affinity_mask"] == 1
    assert resource["priority_class"] == 16384
    sample = freeze_sample([str(run)], tmp_path / "sample.json")
    frozen = freeze_selected([str(run)], tmp_path / "selected.json")
    replay = tmp_path / "replay"
    assert (
        campaign._child(
            "replay_worker", replay, {"entry": sample["entries"][0], "affinity": 0}, 15, Clear()
        )["status"]
        == "COMPLETE"
    )
    assert json.loads((replay / "result.json").read_text())["prefix_verified"]
    scoring = tmp_path / "holdout"
    assert (
        campaign._child(
            "holdout_worker", scoring, {"selected": frozen["selected"], "affinity": 0}, 15, Clear()
        )["status"]
        == "COMPLETE"
    )
    assert json.loads((scoring / "result.json").read_text())["refitted"] is False

    # Exercise derived reporting on the same real synthetic subprocess evidence.
    import shutil

    from hpo_budget_lab.formal_report import render

    report_root = tmp_path / "report-campaign"
    (report_root / "runs").mkdir(parents=True)
    shutil.copytree(run, report_root / "runs" / "fixture")
    report_config = {
        **config,
        "entries": [{**entry, "id": "fixture"}, {**entry, "id": "missing", "seed": 102}],
    }
    write_json(report_root / "campaign.json", report_config)
    write_json(
        report_root / "campaign-hash.json", {"sha256": sha256(report_root / "campaign.json")}
    )
    write_json(report_root / "status.json", {"status": "SYNTHETIC_PARTIAL"})
    report = render(report_root)
    assert report["planned"] == 2
    assert report["rows"][0]["loss"] is not None
    assert report["rows"][1]["loss"] is None
    run_file = report_root / "runs/fixture/run.json"
    original = run_file.read_bytes()
    bad = json.loads(original)
    bad["manifest"] = "incorrect-but-matching-arm-seed"
    write_json(run_file, bad)
    with pytest.raises(ValueError, match="identity"):
        render(report_root)
    run_file.write_bytes(original)
    freeze_selected([report_root / "runs/fixture"], report_root / "selected.json")
    events = report_root / "runs/fixture/study/events.jsonl"
    events.write_bytes(events.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="frozen raw"):
        render(report_root)
