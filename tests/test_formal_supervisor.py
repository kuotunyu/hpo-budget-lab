import sys
import time

from hpo_budget_lab.runner import supervise


class Guard:
    def __init__(self, seconds):
        self.until = time.monotonic() + seconds

    def check(self):
        return time.monotonic() < self.until


def test_guard_refusal_never_starts_child(tmp_path):
    receipt = supervise(
        [sys.executable, "-c", 'raise AssertionError("started")'], tmp_path, 3, guard=Guard(-1)
    )
    assert receipt["status"] == "RESOURCE_BLOCKED"
    assert receipt["pid"] is None
    assert not (tmp_path / "process.json").exists()


def test_guard_conflict_interrupts_only_owned_child(tmp_path):
    receipt = supervise(
        [sys.executable, "-c", "import time;time.sleep(10)"], tmp_path, 5, guard=Guard(0.5)
    )
    assert receipt["status"] == "RESOURCE_BLOCKED"
    assert receipt["child_stopped"]
    assert receipt["elapsed_seconds"] < 3


def test_expired_origin_refuses_popen(tmp_path, monkeypatch):
    import subprocess

    def forbidden(*args, **kwargs):
        raise AssertionError("expired child started")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    receipt = supervise([sys.executable, "-c", "pass"], tmp_path, 1, origin=time.monotonic() - 2)
    assert receipt["status"] == "BUDGET_EXHAUSTED"
    assert receipt["pid"] is None


def test_durable_process_receipt_never_blocks_monitoring_live_child(tmp_path, monkeypatch):
    from hpo_budget_lab import runner

    real_popen = runner.subprocess.Popen
    children = []

    def spawn(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        children.append(child)
        return child

    original = runner.write_json

    def storage(path, value):
        if path.name == "process.json":
            assert children[0].poll() is not None
            time.sleep(0.1)  # Slow receipt persistence must happen only after worker exit.
        original(path, value)

    monkeypatch.setattr(runner.subprocess, "Popen", spawn)
    monkeypatch.setattr(runner, "write_json", storage)
    receipt = supervise([sys.executable, "-c", "import time;time.sleep(10)"], tmp_path, 0.3)
    assert receipt["status"] == "BUDGET_EXHAUSTED"
    assert receipt["child_stopped"]
