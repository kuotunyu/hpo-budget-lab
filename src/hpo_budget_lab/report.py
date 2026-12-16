"""Derived reports never replace raw events or promote partial objectives."""

import json
import math
import os
import sqlite3
from pathlib import Path

from .records import read_events, write_json
from .study import TERMINALS


def summarize(directory):
    path = Path(directory).resolve()
    config = json.loads((path / "run.json").read_text())
    receipt = json.loads((path / "receipt.json").read_text())
    events, truncated = read_events(path / "study/events.jsonl")
    starts, ends, curves = {}, {}, []
    last_elapsed, recovered = 0.0, False
    timing = {key: 0.0 for key in ("fit_seconds", "eval_seconds", "preprocessing_seconds")}
    for row in events:
        if (
            type(row.get("elapsed")) not in (int, float)
            or not math.isfinite(row["elapsed"])
            or row["elapsed"] < last_elapsed
        ):
            raise ValueError("invalid event elapsed")
        last_elapsed = row["elapsed"]
        if row["event"] not in {
            "trial_start",
            "parameters",
            "epoch",
            "trial_end",
            "session_resume",
        }:
            raise ValueError("unknown event type")
        if row["event"] == "session_resume":
            recovered = True
            continue
        if type(row.get("number")) is not int or row["number"] < 0:
            raise ValueError("invalid trial number")
        if row["event"] in {"parameters", "epoch"} and (
            row["number"] not in starts or row["number"] in ends
        ):
            raise ValueError("orphan or post-terminal trial event")
        if row["event"] == "trial_start":
            if row["number"] in starts:
                raise ValueError("duplicate trial start")
            starts[row["number"]] = row
        elif row["event"] == "trial_end":
            if row["number"] in ends or row["number"] not in starts:
                raise ValueError("duplicate or orphan trial end")
            if row["status"] not in TERMINALS:
                raise ValueError("unknown terminal")
            ends[row["number"]] = row
        elif row["event"] == "epoch":
            for key in timing:
                seconds = row.get(key, 0.0)
                if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError("invalid epoch timing")
                timing[key] += seconds
    # DB may contain an ask committed just before the worker died writing trial_start.
    db_path = path / "study/study.sqlite3"
    db_numbers = set()
    if db_path.exists():
        with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as db:
            try:
                db_numbers = {r[0] for r in db.execute("SELECT number FROM trials")}
            except sqlite3.OperationalError:
                pass  # Worker can expire during schema initialization; no successful study claim.
    counts = dict.fromkeys(TERMINALS, 0)
    counts["UNKNOWN"] = 0
    incumbent, late = None, 0
    for number in sorted(set(starts) | db_numbers):
        end = ends.get(number)
        if end is None:
            status = (
                "BUDGET_EXHAUSTED" if receipt["status"] == "BUDGET_EXHAUSTED" else "INTERRUPTED"
            )
        else:
            status = end["status"]
            if status == "COMPLETE":
                value = end.get("value")
                observed = end.get("observed_elapsed")
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                    raise ValueError("invalid complete objective")
                if (
                    type(observed) not in (int, float)
                    or not math.isfinite(observed)
                    or not starts[number]["elapsed"] <= observed <= end["elapsed"]
                ):
                    raise ValueError("missing complete observation time")
                if end["elapsed"] > config["seconds"] or observed > config["seconds"]:
                    status, late = "BUDGET_EXHAUSTED", late + 1
                elif incumbent is None or value < incumbent["loss"]:
                    incumbent = {"number": number, "loss": value}
                if status == "COMPLETE":
                    curves.append(
                        {"elapsed": end["elapsed"], "trial": number, "loss": incumbent["loss"]}
                    )
        counts[status] += 1
    metadata_path = path / "worker-metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if receipt["status"] == "COMPLETE" and (not starts or not metadata or not db_path.exists()):
        raise ValueError("successful worker is missing required evidence")
    check_path = path / "source-check.json"
    check = json.loads(check_path.read_text()) if check_path.exists() else {}
    return {
        "schema": 1,
        "purpose": config.get("purpose"),
        "counts": counts,
        "launched": len(set(starts) | db_numbers),
        "terminal": sum(counts.values()),
        "incumbent": incumbent,
        "curve": [] if recovered else curves,
        "recovery_only": recovered,
        "late_complete_excluded": late,
        "missing_start_events": sorted(db_numbers - set(starts)),
        "incomplete_event_tail": truncated,
        "partial_timing": bool(
            truncated
            or counts["BUDGET_EXHAUSTED"]
            or counts["INTERRUPTED"]
            or receipt["status"] != "COMPLETE"
            or not metadata
            or recovered
        ),
        "timing_observed": timing,
        "supervisor": receipt,
        "native_threads": metadata.get("native_threads", []),
        "worker_startup_seconds": metadata.get("startup_seconds"),
        "source_unchanged": check.get("source_unchanged"),
        "holdout_evaluated": False,
    }


def render_report(directory):
    path = Path(directory).resolve()
    result = summarize(path)
    write_json(path / "summary.json", result)
    lines = [
        "# CPU HPO run",
        "",
        "Engineering/calibration evidence; no holdout evaluation.",
        "",
        f"Eligible incumbent: {result['incumbent']}",
        f"Partial timing: {result['partial_timing']}",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]
    lines.extend(f"| {key} | {value} |" for key, value in result["counts"].items())
    lines += [
        "",
        "The curve includes only full-epoch objectives recorded before the deadline.",
        "Pruned, failed and deadline-truncated trials are never competing final scores.",
        "Observed timing excludes work interrupted before its next durable event.",
    ]
    (path / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    curve = result["curve"]
    if curve:
        ax.step([p["elapsed"] for p in curve], [p["loss"] for p in curve], where="post")
    else:
        ax.text(0.5, 0.5, "No eligible completed model", ha="center", transform=ax.transAxes)
    ax.set(
        xlabel="Elapsed wall seconds (including startup)",
        ylabel="Best final-epoch validation log loss",
        title="CPU HPO feasibility run",
    )
    fig.tight_layout()
    fig.savefig(path / "curve.svg")
    plt.close(fig)
    return result
