import os
import time

import pytest


def test_foreign_compute_and_unknown_busy_process_block_even_if_host_average_low():
    from hpo_budget_lab.resource import assess

    old = {"time": 10.0, "processes": [{"pid": 8, "born": "a", "cpu": 0.0, "compute": False}]}
    new = {"time": 12.0, "processes": [{"pid": 8, "born": "a", "cpu": 1.0, "compute": False}]}
    assert assess(old, new) == ["busy process 8"]
    new["processes"][0].update(cpu=0.0, compute=True)
    assert assess(old, new) == ["compute process 8"]


def test_reused_pid_cpu_does_not_create_fake_load():
    from hpo_budget_lab.resource import assess

    old = {"time": 10.0, "processes": [{"pid": 8, "born": "a", "cpu": 0.0, "compute": False}]}
    new = {"time": 12.0, "processes": [{"pid": 8, "born": "b", "cpu": 50.0, "compute": False}]}
    assert assess(old, new) == []


def test_clearance_expiry_or_busy_session_refuses_admission():
    from hpo_budget_lab.resource import validate_clearance

    c = {
        "campaign_sha256": "a",
        "created": time.time(),
        "expires": time.time() + 100,
        "affinity": 0,
        "sessions": [{"id": "x", "clear": True, "evidence": "local check"}],
    }
    validate_clearance(c, "a")
    with pytest.raises(ValueError):
        validate_clearance(c, "wrong")
    c["sessions"][0]["clear"] = False
    with pytest.raises(ValueError):
        validate_clearance(c, "a")
    c["sessions"][0]["clear"] = True
    c["expires"] = time.time() - 1
    with pytest.raises(ValueError):
        validate_clearance(c, "a")


def test_guard_missing_or_stale_evidence_fails_closed(tmp_path):
    from hpo_budget_lab.resource import ResourceGuard

    c = {
        "campaign_sha256": "a",
        "created": time.time(),
        "expires": time.time() + 100,
        "affinity": 0,
        "sessions": [{"id": "x", "clear": True, "evidence": "checked"}],
    }
    guard = ResourceGuard(c, "a", tmp_path)
    assert not guard.check()
    guard.record({"time": time.time(), "processes": []})
    assert guard.check()
    guard.last_success = time.monotonic() - 20
    assert not guard.check()


@pytest.mark.skipif(os.name != "nt", reason="Windows venv launcher inventory")
def test_collector_excludes_only_own_interpreter_and_verified_launcher():
    from hpo_budget_lab.resource import collect_resources

    snapshot = collect_resources()
    assert os.getpid() not in {p["pid"] for p in snapshot["processes"]}
    assert os.getppid() not in {p["pid"] for p in snapshot["processes"]}


def test_collector_failure_revokes_admission_and_retains_reason(tmp_path, monkeypatch):
    from hpo_budget_lab import resource

    c = {
        "campaign_sha256": "a",
        "created": time.time(),
        "expires": time.time() + 100,
        "affinity": 0,
        "sessions": [{"id": "x", "clear": True, "evidence": "fixture"}],
    }
    guard = resource.ResourceGuard(c, "a", tmp_path)
    guard.record({"time": time.time(), "processes": []})
    assert guard.check()

    class Immediate:
        def wait(self, *args):
            return False

    guard.stop = Immediate()

    def failed():
        raise TimeoutError("synthetic collector failure")

    monkeypatch.setattr(resource, "collect_resources", failed)
    guard._loop()
    assert not guard.check()
    assert "TimeoutError" in (tmp_path / "resources.jsonl").read_text()
