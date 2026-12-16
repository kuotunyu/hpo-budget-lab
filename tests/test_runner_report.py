import os
import subprocess
import sys
import time

import pytest

from hpo_budget_lab.records import append_json, write_json
from hpo_budget_lab.report import render_report, summarize
from hpo_budget_lab.runner import run_study, supervise


def test_supervisor_stops_owned_sleeping_process_and_preserves_stderr(tmp_path):
    run = tmp_path / "sleep"
    run.mkdir()
    command = [
        sys.executable,
        "-c",
        "import sys,time;print('started',file=sys.stderr,flush=True);time.sleep(30)",
    ]
    start = time.monotonic()
    receipt = supervise(command, run, seconds=0.8)
    assert time.monotonic() - start < 8
    assert receipt["status"] == "BUDGET_EXHAUSTED"
    assert receipt["returncode"] is not None
    assert "started" in (run / "stderr.log").read_text()
    assert receipt["cleanup_seconds"] >= 0


def test_nonzero_worker_is_failed_not_budget_or_success(tmp_path):
    receipt = supervise(
        [sys.executable, "-c", "raise RuntimeError('fixture')"], tmp_path, seconds=3
    )
    assert receipt["status"] == "FAILED"
    assert "fixture" in (tmp_path / "stderr.log").read_text()


@pytest.mark.skipif(os.name != "nt", reason="Windows venv redirector termination contract")
def test_timeout_stops_actual_interpreter_behind_windows_venv_launcher(tmp_path):
    import ctypes
    from ctypes import wintypes

    receipt = supervise(
        [sys.executable, "-c", "import os,time;print(os.getpid(),flush=True);time.sleep(4)"],
        tmp_path,
        seconds=0.8,
    )
    actual_pid = int((tmp_path / "stdout.log").read_text().strip())
    assert receipt["status"] == "BUDGET_EXHAUSTED"
    assert actual_pid != receipt["pid"]  # Verify the redirector case, not direct interpreter exit.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000, False, actual_pid)  # SYNCHRONIZE; no kill rights
    if not handle:
        assert ctypes.get_last_error() == 87  # PID no longer exists, not permission denied.
    else:
        try:
            assert kernel.WaitForSingleObject(handle, 1000) == 0
        finally:
            kernel.CloseHandle(handle)


def make_raw(tmp_path, events):
    write_json(tmp_path / "run.json", {"seconds": 10, "epochs": 30, "purpose": "test"})
    write_json(
        tmp_path / "receipt.json",
        {
            "status": "BUDGET_EXHAUSTED",
            "returncode": 1,
            "elapsed_seconds": 10.1,
            "cleanup_seconds": 0.1,
        },
    )
    study = tmp_path / "study"
    study.mkdir()
    for event in events:
        append_json(study / "events.jsonl", event)


def test_late_incomplete_and_pruned_scores_cannot_be_incumbent(tmp_path):
    make_raw(
        tmp_path,
        [
            {"event": "trial_start", "number": 0, "elapsed": 0.1},
            {
                "event": "trial_end",
                "number": 0,
                "elapsed": 3,
                "status": "COMPLETE",
                "value": 0.4,
                "observed_elapsed": 2.9,
            },
            {"event": "trial_start", "number": 1, "elapsed": 3.1},
            {"event": "trial_end", "number": 1, "elapsed": 4, "status": "PRUNED", "value": None},
            {"event": "trial_start", "number": 2, "elapsed": 4.1},
            {
                "event": "trial_end",
                "number": 2,
                "elapsed": 10.01,
                "status": "COMPLETE",
                "value": 0.01,
                "observed_elapsed": 9.99,
            },
            {"event": "trial_start", "number": 3, "elapsed": 10.02},
        ],
    )
    result = summarize(tmp_path)
    assert result["incumbent"] == {"number": 0, "loss": 0.4}
    assert result["counts"]["COMPLETE"] == 1
    assert result["counts"]["BUDGET_EXHAUSTED"] == 2
    assert result["counts"]["PRUNED"] == 1
    assert result["partial_timing"]
    assert result["launched"] == result["terminal"] == 4


def test_no_complete_is_null_and_truncated_tail_visible(tmp_path):
    make_raw(tmp_path, [{"event": "trial_start", "number": 0, "elapsed": 1}])
    with (tmp_path / "study/events.jsonl").open("ab") as stream:
        stream.write(b'{"event":')
    result = summarize(tmp_path)
    assert result["incumbent"] is None
    assert result["incomplete_event_tail"]
    assert result["counts"]["BUDGET_EXHAUSTED"] == 1


@pytest.mark.parametrize("value", [None, "bad", True])
def test_corrupt_complete_score_not_silently_accepted(tmp_path, value):
    make_raw(
        tmp_path,
        [
            {"event": "trial_start", "number": 0, "elapsed": 0.1},
            {
                "event": "trial_end",
                "number": 0,
                "elapsed": 1,
                "status": "COMPLETE",
                "value": value,
                "observed_elapsed": 0.9,
            },
        ],
    )
    with pytest.raises(ValueError):
        summarize(tmp_path)


@pytest.mark.parametrize(
    "events",
    [
        [{"event": "unknown", "elapsed": 1}],
        [{"event": "epoch", "number": 0, "elapsed": 1, "step": 0, "loss": 0.1}],
        [{"event": "trial_start", "number": 0, "elapsed": -1}],
        [
            {"event": "trial_start", "number": 0, "elapsed": 2},
            {
                "event": "trial_end",
                "number": 0,
                "elapsed": 1,
                "status": "COMPLETE",
                "observed_elapsed": 0.9,
                "value": 0.2,
            },
        ],
        [
            {"event": "trial_start", "number": 0, "elapsed": 0.1},
            {
                "event": "trial_end",
                "number": 0,
                "elapsed": 1,
                "status": "COMPLETE",
                "observed_elapsed": -0.1,
                "value": 0.2,
            },
        ],
    ],
)
def test_corrupt_event_lifecycle_fails_closed(tmp_path, events):
    make_raw(tmp_path, events)
    with pytest.raises(ValueError):
        summarize(tmp_path)


def test_startup_timeout_is_partial_even_without_trial(tmp_path):
    make_raw(tmp_path, [])
    result = summarize(tmp_path)
    assert result["partial_timing"]
    assert result["incumbent"] is None


def test_zero_exit_with_no_evidence_is_not_success(tmp_path):
    make_raw(tmp_path, [])
    write_json(
        tmp_path / "receipt.json",
        {"status": "COMPLETE", "returncode": 0, "elapsed_seconds": 1, "cleanup_seconds": 0},
    )
    with pytest.raises(ValueError, match="evidence"):
        summarize(tmp_path)


@pytest.mark.parametrize("timing", [-1, "bad", True])
def test_invalid_epoch_timing_cannot_enter_report(tmp_path, timing):
    make_raw(
        tmp_path,
        [
            {"event": "trial_start", "number": 0, "elapsed": 0.1},
            {
                "event": "epoch",
                "number": 0,
                "elapsed": 0.2,
                "step": 0,
                "loss": 0.3,
                "fit_seconds": timing,
            },
        ],
    )
    with pytest.raises(ValueError, match="timing"):
        summarize(tmp_path)


def test_real_sklearn_subprocess_and_report(bundle, tmp_path, monkeypatch):
    run = tmp_path / "real"
    result = run_study(bundle, run, "tpe-median", 17, seconds=20, max_trials=2, epochs=2)
    assert result["counts"]["COMPLETE"] == 2
    assert result["incumbent"] is not None
    assert result["native_threads"] and max(result["native_threads"]) == 1
    assert result["holdout_evaluated"] is False
    assert result["source_unchanged"]
    assert (run / "report.md").exists() and (run / "curve.svg").exists()
    before = (run / "receipt.json").read_bytes()
    with pytest.raises(FileExistsError):
        run_study(bundle, run, "random", 17, seconds=20, max_trials=2, epochs=2)
    assert (run / "receipt.json").read_bytes() == before
    monkeypatch.chdir(tmp_path)
    relative_result = render_report("real")
    assert relative_result["counts"] == result["counts"]


def test_cli_invalid_budget_does_not_create_run(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "hpo_budget_lab.cli",
            "run",
            "--bundle",
            str(tmp_path),
            "--output",
            str(tmp_path / "run"),
            "--seconds",
            "0",
        ],
        capture_output=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert b"M1a bounds" in result.stderr
    assert not (tmp_path / "run").exists()
