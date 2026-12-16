"""Frozen, one-attempt formal campaign. No resume, retry or replenishment."""

import itertools
import json
import os
import sys
import time
from pathlib import Path

from .data import sha256
from .records import append_json, write_json
from .resource import ResourceGuard, configure_worker, validate_clearance
from .runner import environment_identity, source_identity, supervise

# Exact M1a bundles approved for this fixed experiment, not arbitrary benchmark inputs.
FROZEN_BUNDLES = {
    "spambase": {
        "manifest.json": "22b3482e9bd17f361b2e91e3148e3d58b32895cdf89125b299195cce5df9614c",
        "training.npz": "eff33969a1399305dd441f6cb5481a7ba21e45fbe77711f6045898e1a1fc5376",
        "holdout.npz": "86cd8ebf9f2c346fb247513a56cd7b9cca4173a403e773944f355e5613e3ef0e",
    },
    "magic": {
        "manifest.json": "0539d97102276b529f40423e4d52dec29cea3eac59b1422af9e8573fd62ce67c",
        "training.npz": "ff162d5d498079b6c6a4345362f7b8e6d601236962a96fd29c474cd534409554",
        "holdout.npz": "fcc85e10b133935758ce6fc11029273a99f11569f5d6266c89661fdde53fb85d",
    },
}


def schedule():
    orders = list(itertools.permutations(("random", "tpe", "tpe-median")))
    orders = [orders[i] for i in (0, 3, 4, 1, 5, 2)]
    entries = []
    for seed in range(101, 111):
        for dataset_index, dataset in enumerate(("spambase", "magic")):
            for arm in orders[(seed - 101 + 3 * dataset_index) % 6]:
                entries.append(
                    {
                        "id": f"{len(entries):02d}-{dataset}-{seed}-{arm}",
                        "dataset": dataset,
                        "seed": seed,
                        "arm": arm,
                        "seconds": 180,
                    }
                )
    return entries


def prepare(bundles, output):
    if set(bundles) != {"spambase", "magic"}:
        raise ValueError("both fixed datasets required")
    if len({str(Path(p).resolve()) for p in bundles.values()}) != 2:
        raise ValueError("duplicate dataset bundle")
    resolved = {}
    for name, directory in bundles.items():
        directory = Path(directory).resolve()
        resolved[name] = {
            "path": str(directory),
            "hashes": {
                f: sha256(directory / f) for f in ("manifest.json", "training.npz", "holdout.npz")
            },
        }
        manifest = json.loads((directory / "manifest.json").read_text())
        if (
            resolved[name]["hashes"] != FROZEN_BUNDLES[name]
            or manifest.get("source", {}).get("name") != name
        ):
            raise ValueError("unapproved or mislabeled dataset bundle")
    config = {
        "schema": 1,
        "seconds": 180,
        "epochs": 30,
        "seeds": list(range(101, 111)),
        "audit_seconds": 3600,
        "replay_seconds": 30,
        "holdout_seconds": 900,
        "source": source_identity(),
        "environment": environment_identity(),
        "bundles": resolved,
        "entries": schedule(),
        "created": time.time(),
    }
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "campaign.json", config)
    write_json(output / "campaign-hash.json", {"sha256": sha256(output / "campaign.json")})
    write_json(
        output / "status.json",
        {"status": "PREPARED", "completed_searches": 0, "formal_started": False},
    )
    return config


def validate_campaign(path):
    path = Path(path)
    config = json.loads((path / "campaign.json").read_text())
    bound = json.loads((path / "campaign-hash.json").read_text())
    if (
        sha256(path / "campaign.json") != bound["sha256"]
        or config["entries"] != schedule()
        or config["seconds"] != 180
        or config["epochs"] != 30
        or config["seeds"] != list(range(101, 111))
        or config["audit_seconds"] != 3600
        or config["replay_seconds"] != 30
        or config["holdout_seconds"] != 900
        or config["source"] != source_identity()
        or config["environment"] != environment_identity()
    ):
        raise ValueError("campaign settings/source/environment changed")
    if set(config["bundles"]) != set(FROZEN_BUNDLES):
        raise ValueError("missing fixed dataset")
    for dataset, info in config["bundles"].items():
        if info["hashes"] != FROZEN_BUNDLES[dataset]:
            raise ValueError("wrong approved dataset identity")
        for name, expected in info["hashes"].items():
            if sha256(Path(info["path"]) / name) != expected:
                raise ValueError("frozen dataset changed")
    return config


def search_acceptable(summary):
    return (
        summary["supervisor"]["status"] in ("COMPLETE", "BUDGET_EXHAUSTED")
        and summary["supervisor"]["child_stopped"]
        and summary["source_unchanged"] is True
        and not any(summary["counts"].get(k, 0) for k in ("FAILED", "INTERRUPTED", "UNKNOWN"))
    )


def run_formal(config, entry, out, affinity, guard):
    from .artifacts import select_artifact
    from .report import summarize

    bundle = config["bundles"][entry["dataset"]]
    out.mkdir(parents=True, exist_ok=False)
    origin = time.monotonic()
    run = {
        "manifest": bundle["hashes"]["manifest.json"],
        "bundle": bundle["path"],
        "source": config["source"],
        "environment": config["environment"],
        "arm": entry["arm"],
        "seed": entry["seed"],
        "epochs": config["epochs"],
        "seconds": entry["seconds"],
        "origin": origin,
        "deadline": origin + entry["seconds"],
        "affinity": affinity,
        "purpose": "formal",
        "holdout_evaluated": False,
    }
    write_json(out / "run.json", run)
    supervise(
        [sys.executable, "-m", "hpo_budget_lab.formal_worker", str(out)],
        out,
        entry["seconds"],
        origin,
        guard,
    )
    write_json(
        out / "source-check.json", {"source_unchanged": source_identity() == config["source"]}
    )
    summary = summarize(out)
    summary["artifact"] = select_artifact(out)
    write_json(out / "summary.json", summary)
    return summary


def _child(module, output, config, seconds, guard, absolute_deadline=None):
    origin = time.monotonic()
    deadline = (
        min(origin + seconds, absolute_deadline)
        if absolute_deadline is not None
        else origin + seconds
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    if time.monotonic() >= deadline:
        receipt = {
            "status": "UNATTEMPTED_BUDGET",
            "pid": None,
            "child_stopped": True,
            "seconds": max(0, deadline - origin),
            "elapsed_seconds": time.monotonic() - origin,
            "cleanup_seconds": 0.0,
        }
        write_json(output / "receipt.json", receipt)
        return receipt
    receipt = supervise(
        [sys.executable, "-m", f"hpo_budget_lab.{module}", str(output)],
        output,
        deadline - origin,
        origin=origin,
        guard=guard,
    )
    return receipt


def execute(path, clearance, lease=None):
    path = Path(path).resolve()
    config = validate_campaign(path)
    validate_clearance(clearance, sha256(path / "campaign.json"))
    attempt = path / "attempt"
    attempt.mkdir(exist_ok=False)  # permanent one-attempt tombstone, including blocked starts
    write_json(attempt / "clearance.json", clearance)
    lease = (
        Path(lease) if lease else Path(os.environ["LOCALAPPDATA"]) / "hpo-budget-lab/formal.lock"
    )
    lease.parent.mkdir(parents=True, exist_ok=True)
    fd, guard = None, None
    state = {
        "status": "STARTING",
        "completed_searches": 0,
        "formal_started": False,
        "runs": [],
        "audit": [],
        "started": time.time(),
    }

    def record(status, **extra):
        state.update(status=status, **extra)
        append_json(path / "events.jsonl", {"time": time.time(), **state})
        write_json(path / "status.json", state)

    token = json.dumps({"pid": os.getpid(), "campaign": str(path), "started": state["started"]})
    try:
        fd = os.open(lease, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, token.encode())
        guard = ResourceGuard(clearance, sha256(path / "campaign.json"), attempt)
        guard.start()
        if not guard.check():
            record("RESOURCE_BLOCKED", reasons=guard.reasons)
            return state
        metadata = configure_worker(clearance["affinity"])
        write_json(attempt / "controller.json", metadata)
        for entry in config["entries"]:
            if not guard.check():
                record("RESOURCE_BLOCKED", reasons=guard.reasons)
                return state
            record("SEARCH", current=entry["id"], formal_started=True)
            run = path / "runs" / entry["id"]
            summary = run_formal(config, entry, run, clearance["affinity"], guard)
            state["runs"].append(str(run))
            if not search_acceptable(summary):
                record(
                    "RESOURCE_BLOCKED"
                    if summary["supervisor"]["status"] == "RESOURCE_BLOCKED"
                    else "FAILED",
                    reason="study did not satisfy protocol",
                )
                return state
            state["completed_searches"] += 1
            record("SEARCH_COMPLETE")
        from .audit import freeze_sample, freeze_selected

        # Freeze independently of audit/holdout observations; create exclusively, never replace.
        selected = freeze_selected(state["runs"], path / "selected.json")
        audit_start = time.monotonic()
        sample = freeze_sample(state["runs"], path / "audit-plan.json")
        write_json(
            path / "freeze-receipt.json",
            {f: sha256(path / f) for f in ("selected.json", "audit-plan.json")},
        )
        for index, entry in enumerate(sample["entries"]):
            remaining = config["audit_seconds"] - (time.monotonic() - audit_start)
            if remaining <= 0:
                state["audit"].append({"index": index, "status": "UNATTEMPTED_BUDGET"})
                continue
            if not guard.check():
                record("RESOURCE_BLOCKED", reasons=guard.reasons)
                return state
            record("AUDIT", current=index)
            receipt = _child(
                "replay_worker",
                path / "audit" / f"{index:03d}",
                {"entry": entry, "affinity": clearance["affinity"]},
                min(config["replay_seconds"], remaining),
                guard,
                absolute_deadline=audit_start + config["audit_seconds"],
            )
            state["audit"].append({"index": index, **receipt})
            if receipt["status"] == "RESOURCE_BLOCKED":
                record("RESOURCE_BLOCKED", reasons=guard.reasons)
                return state
            if receipt["status"] == "FAILED":
                record("FAILED", reason="replay process failed; no retry or replacement")
                return state
            if (
                receipt["status"] == "COMPLETE"
                and not (path / "audit" / f"{index:03d}" / "result.json").is_file()
            ):
                raise ValueError("successful replay missing result")
            # Failed/timeout replay remains a failed sample; do not replace or train extra trials.
        record("AUDIT_COMPLETE", audit_wall_seconds=time.monotonic() - audit_start)
        if not guard.check():
            record("RESOURCE_BLOCKED", reasons=guard.reasons)
            return state
        record("HOLDOUT")
        receipt = _child(
            "holdout_worker",
            path / "holdout",
            {"selected": selected["selected"], "affinity": clearance["affinity"]},
            config["holdout_seconds"],
            guard,
        )
        if receipt["status"] == "COMPLETE" and not (path / "holdout/result.json").is_file():
            raise ValueError("successful scoring missing result")
        record(
            "COMPLETE" if receipt["status"] == "COMPLETE" else receipt["status"],
            holdout_receipt=receipt,
            finished=time.time(),
        )
        return state
    except Exception as exc:
        record("FAILED", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if guard:
            guard.close()
        if fd is not None:
            os.close(fd)
            if lease.read_text() == token:
                lease.unlink()
        write_json(
            attempt / "controller-exit.json",
            {
                "time": time.time(),
                "status": state["status"],
                "lease_released": fd is not None and not lease.exists(),
            },
        )
