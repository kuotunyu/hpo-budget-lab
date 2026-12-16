"""Supervise exactly one owned child; count startup in its monotonic deadline."""

import importlib.metadata
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from .records import digest, write_json


class _AdmissionDenied(Exception):
    pass


def source_identity():
    directory = Path(__file__).parent
    return digest({p.name: p.read_text(encoding="utf-8") for p in sorted(directory.glob("*.py"))})


def environment_identity():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
    }


def supervise(command, directory, seconds, origin=None, guard=None):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")
    directory = Path(directory)
    origin = time.monotonic() if origin is None else origin
    deadline = origin + seconds
    env = dict(os.environ)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[key] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    status, child, cleanup_start = "FAILED", None, None
    process_record = None
    with (
        (directory / "stdout.log").open("xb") as stdout,
        (directory / "stderr.log").open("xb") as stderr,
    ):
        try:
            if time.monotonic() >= deadline:
                status = "BUDGET_EXHAUSTED"
                raise _AdmissionDenied
            if guard is not None and not guard.check():
                status = "RESOURCE_BLOCKED"
                raise _AdmissionDenied
            child = subprocess.Popen(
                command,
                stdout=stdout,
                stderr=stderr,
                env=env,
                creationflags=0x00004000 if os.name == "nt" else 0,
            )
            process_record = {
                "pid": child.pid,
                "parent_pid": os.getpid(),
                "started_unix": time.time(),
                "origin_monotonic": origin,
            }
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if guard is not None and not guard.check():
                        status = "RESOURCE_BLOCKED"
                        break
                    if remaining <= 0:
                        status = "BUDGET_EXHAUSTED"
                        break
                    try:
                        code = child.wait(timeout=min(0.25, remaining))
                        status = "COMPLETE" if code == 0 else "FAILED"
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if status != "RESOURCE_BLOCKED" and time.monotonic() > deadline:
                    status = "BUDGET_EXHAUSTED"
            except subprocess.TimeoutExpired:
                status = "BUDGET_EXHAUSTED"
            cleanup_start = time.monotonic()
        except _AdmissionDenied:
            pass
        finally:
            cleanup_start = time.monotonic() if cleanup_start is None else cleanup_start
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=3)
            # Never fsync parent metadata while an owned child needs deadline monitoring.
            if process_record is not None:
                write_json(directory / "process.json", process_record)
            receipt = {
                "status": status,
                "pid": child.pid if child else None,
                "returncode": child.returncode if child else None,
                "elapsed_seconds": time.monotonic() - origin,
                "cleanup_seconds": time.monotonic() - cleanup_start,
                "seconds": seconds,
                "child_stopped": child is None or child.poll() is not None,
            }
            write_json(directory / "receipt.json", receipt)
    return receipt


def run_study(
    bundle,
    output,
    arm,
    seed,
    seconds=80,
    max_trials=12,
    epochs=30,
    render=True,
    purpose="engineering",
    campaign_deadline=None,
):
    from .data import sha256
    from .report import render_report, summarize
    from .study import ARMS

    if (
        arm not in ARMS
        or not math.isfinite(seconds)
        or not 0 < seconds <= 80
        or not 1 <= max_trials <= 12
        or not 1 <= epochs <= 30
        or not 0 <= seed < 2**32
    ):
        raise ValueError("M1a bounds: seconds (0,80], trials [1,12], epochs [1,30], uint32 seed")
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    identity = {
        "manifest": sha256(bundle / "manifest.json"),
        "source": source_identity(),
        "environment": environment_identity(),
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "max_trials": max_trials,
        "seconds": seconds,
        "purpose": purpose,
        "holdout_evaluated": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    origin = time.monotonic()
    if campaign_deadline is not None:
        seconds = min(seconds, max(0.001, campaign_deadline - origin))
    config = {
        **identity,
        "seconds": seconds,
        "bundle": str(bundle),
        "origin": origin,
        "deadline": origin + seconds,
    }
    write_json(output / "run.json", config)
    supervise([sys.executable, "-m", "hpo_budget_lab.worker", str(output)], output, seconds, origin)
    write_json(
        output / "source-check.json", {"source_unchanged": source_identity() == identity["source"]}
    )
    result = summarize(output)
    write_json(output / "summary.json", result)
    if render:
        render_report(output)
    return result
