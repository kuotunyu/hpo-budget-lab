"""Descriptive fixed-split results; missing runs never become successful observations."""

import json
import statistics
from pathlib import Path

from .data import sha256
from .records import write_json


def endpoint(curve, seconds):
    eligible = [row for row in curve if row["elapsed"] <= seconds]
    return min((row["loss"] for row in eligible), default=None)


def statistics_by_group(rows):
    result = {}
    for dataset in ("spambase", "magic"):
        arms = {}
        for arm in ("random", "tpe", "tpe-median"):
            values = {
                r["seed"]: r["loss"]
                for r in rows
                if r["dataset"] == dataset and r["arm"] == arm and r.get("loss") is not None
            }
            arms[arm] = values
        result[dataset] = {
            "arms": {
                arm: {
                    "n": len(v),
                    "values": v,
                    "median": statistics.median(v.values()) if v else None,
                    "min": min(v.values()) if v else None,
                    "max": max(v.values()) if v else None,
                }
                for arm, v in arms.items()
            },
            "paired": {},
        }
        for left, right in (("tpe", "random"), ("tpe-median", "random"), ("tpe-median", "tpe")):
            differences = {
                seed: arms[left][seed] - arms[right][seed]
                for seed in sorted(arms[left].keys() & arms[right].keys())
            }
            result[dataset]["paired"][f"{left}-minus-{right}"] = {
                "pairs": len(differences),
                "differences": differences,
                "median_difference": statistics.median(differences.values())
                if differences
                else None,
            }
    return result


def verify_frozen_records(path):
    from .artifacts import select_artifact

    path = Path(path)
    receipt = path / "freeze-receipt.json"
    if receipt.exists():
        for name, expected in json.loads(receipt.read_text()).items():
            if sha256(path / name) != expected:
                raise ValueError("frozen selection/sample changed")
    for name, key in (("selected.json", "selected"), ("audit-plan.json", "entries")):
        if not (path / name).exists():
            continue
        for entry in json.loads((path / name).read_text())[key]:
            run = Path(entry["run"])
            for raw, expected in entry["raw"].items():
                if sha256(run / raw) != expected:
                    raise ValueError("frozen raw hash mismatch")
            if "artifact" in entry and select_artifact(run) != entry["artifact"]:
                raise ValueError("frozen selected artifact changed")


def render(directory):
    from .artifacts import select_artifact
    from .report import summarize

    path = Path(directory).resolve()
    config = json.loads((path / "campaign.json").read_text())
    if (
        sha256(path / "campaign.json")
        != json.loads((path / "campaign-hash.json").read_text())["sha256"]
    ):
        raise ValueError("campaign hash mismatch")
    status = json.loads((path / "status.json").read_text())
    verify_frozen_records(path)
    rows, hashes = [], {}
    for entry in config["entries"]:
        row = {**entry, "loss": None, "state": "UNATTEMPTED"}
        run = path / "runs" / entry["id"]
        if run.exists():
            if not (run / "receipt.json").exists():
                row["state"] = "INCOMPLETE_NO_RECEIPT"
            else:
                summary = summarize(run)
                run_config = json.loads((run / "run.json").read_text())
                bundle = config["bundles"][entry["dataset"]]
                expected = {
                    **{k: entry[k] for k in ("arm", "seed", "seconds")},
                    **{k: config[k] for k in ("source", "environment", "epochs")},
                    "manifest": bundle["hashes"]["manifest.json"],
                    "bundle": bundle["path"],
                }
                if any(run_config[k] != v for k, v in expected.items()):
                    raise ValueError("run/campaign identity mismatch")
                artifact = select_artifact(run)
                row.update(
                    state=summary["supervisor"]["status"],
                    counts=summary["counts"],
                    partial_timing=summary["partial_timing"],
                    incomplete_event_tail=summary["incomplete_event_tail"],
                    late_complete_excluded=summary["late_complete_excluded"],
                    source_unchanged=summary["source_unchanged"],
                    native_threads=summary["native_threads"],
                    startup_seconds=summary["worker_startup_seconds"],
                    timing_observed=summary["timing_observed"],
                    cleanup_seconds=summary["supervisor"]["cleanup_seconds"],
                    artifact=artifact,
                    curve=summary["curve"],
                )
                eligible_run = (
                    row["state"] in ("COMPLETE", "BUDGET_EXHAUSTED")
                    and row["source_unchanged"] is True
                    and not any(row["counts"][k] for k in ("FAILED", "INTERRUPTED", "UNKNOWN"))
                )
                row["valid_for_comparison"] = eligible_run
                row["loss"] = summary["incumbent"]["loss"] if eligible_run and artifact else None
                row["checkpoints"] = {
                    str(t): endpoint(summary["curve"], t) if eligible_run else None
                    for t in (30, 60, 120, 180)
                }
                meta = run / "worker-metadata.json"
                row["worker_metadata"] = json.loads(meta.read_text()) if meta.exists() else None
            for name in ("run.json", "receipt.json", "study/events.jsonl", "study/study.sqlite3"):
                if (run / name).exists():
                    hashes[str((run / name).relative_to(path))] = sha256(run / name)
        rows.append(row)
    result = {
        "schema": 1,
        "status": status,
        "planned": len(rows),
        "rows": rows,
        "statistics": statistics_by_group(rows),
        "raw_hashes": hashes,
        "limits": [
            "fixed split; seeds measure search/training variability only",
            "no universal ranking or population-wide pruning error rate",
            "resource interruptions excluded from paired comparisons; raw retained",
        ],
    }
    for name in ("audit-plan.json", "selected.json", "holdout/result.json"):
        if (path / name).exists():
            result[name] = json.loads((path / name).read_text())
            hashes[name] = sha256(path / name)
    result["audit_results"] = []
    for audit in sorted((path / "audit").glob("*")) if (path / "audit").exists() else []:
        item = {"id": audit.name}
        for name in ("receipt.json", "result.json"):
            if (audit / name).exists():
                item[name] = json.loads((audit / name).read_text())
                hashes[str((audit / name).relative_to(path))] = sha256(audit / name)
        result["audit_results"].append(item)
    derived = path / "derived"
    derived.mkdir(exist_ok=True)
    write_json(derived / "report.json", result)
    lines = [
        "# Formal comparison",
        "",
        f"Campaign status: {status['status']}",
        "",
        "| Dataset | Seed | Arm | Status | Eligible loss |",
        "|---|---:|---|---|---:|",
    ]
    lines += [
        f"| {r['dataset']} | {r['seed']} | {r['arm']} | {r['state']} | {r['loss']} |" for r in rows
    ]
    lines += [
        "",
        "All seeds, curves, paired differences, counters, replay results and raw hashes",
        "are in report.json. Missing results remain missing. No pooled loss across datasets.",
        "This is a fixed-split comparison, not proof of universal method superiority.",
    ]
    (derived / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
