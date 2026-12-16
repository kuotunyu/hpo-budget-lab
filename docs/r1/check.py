"""Offline R1 evidence export and verification. No model loading."""

import hashlib
import json
import math
import sys
from collections import Counter
from itertools import product
from pathlib import Path, PureWindowsPath
from statistics import median

ROOT = Path(__file__).resolve().parent
DATA = ("spambase", "magic")
ARMS = ("random", "tpe", "tpe-median")
DIGEST = "2c2601aa43cd5dfb6c17c92918ea0c95ca8bf6a9ad1c83331fad311415de636b"


def need(ok):
    if not ok:
        raise ValueError("R1 evidence mismatch")


def export(raw):
    need(hashlib.sha256(raw).hexdigest() == DIGEST)
    r = json.loads(raw)
    scores = {PureWindowsPath(s["run"]).name: s for s in r["holdout/result.json"]["scores"]}
    rows = []
    for x in r["rows"]:
        s = scores[x["id"]]
        need(x["valid_for_comparison"] and x["artifact"]["number"] == s["number"])
        rows.append([x["id"], x["seed"], x["dataset"], x["arm"], x["loss"], s["loss"]])
    audit = []
    for i, (a, b) in enumerate(
        zip(r["audit-plan.json"]["entries"], r["audit_results"], strict=True)
    ):
        z = b["result.json"]
        need(int(b["id"]) == i and z["number"] == a["number"] and z["prefix_verified"])
        audit.append([PureWindowsPath(a["run"]).name, a["number"], a["status"], z["final_loss"]])
    return "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in rows + audit)


def summarize(lines):
    rows = [json.loads(x) for x in lines.splitlines()]
    need(len(rows) == 140)
    expected = set(product(DATA, ARMS, range(101, 111)))
    values = {}
    refs = {}
    for key, seed, d, a, v, h in rows[:60]:
        need((d, a, seed) in expected and key not in refs and key[3:] == f"{d}-{seed}-{a}")
        need(all(math.isfinite(x) and x >= 0 for x in (v, h)))
        expected.remove((d, a, seed))
        values[d, a, seed] = (v, h)
        refs[key] = v
    output = [
        "| Dataset | Method | Validation | Holdout | Holdout vs Random (W/T/L) |",
        "|---|---|---:|---:|---:|",
    ]
    for d, a in product(DATA, ARMS):
        v, h = zip(*(values[d, a, i] for i in range(101, 111)), strict=True)
        diffs = [x - values[d, "random", i][1] for i, x in enumerate(h, 101)]
        pair = (
            "—"
            if a == "random"
            else "/".join(str(sum((x > 0) - (x < 0) == k for x in diffs)) for k in (-1, 0, 1))
        )
        output.append(f"| {d} | {a} | {median(v):.6f} | {median(h):.6f} | {pair} |")
    counts = Counter()
    seen = set()
    for key, n, state, loss in rows[60:]:
        need(key in refs and key.endswith("-tpe-median") and (key, n) not in seen)
        need(math.isfinite(loss) and loss >= 0)
        seen.add((key, n))
        counts[key, state] += 1
        if state == "PRUNED" and loss < refs[key]:
            output.append(
                f"\nRecovered improvement: {key}, trial {n}, {loss:.6f} vs {refs[key]:.6f}."
            )
    for key in refs:
        if key.endswith("-tpe-median"):
            need(counts[key, "PRUNED"] == 3 and counts[key, "COMPLETE"] == 1)
    return "\n".join(output)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    path = ROOT / "evidence.jsonl"
    if len(sys.argv) == 3 and sys.argv[1] == "--export":
        print(export(Path(sys.argv[2]).read_bytes()), end="")
    else:
        text = path.read_text(encoding="utf8")
        need(
            hashlib.sha256(text.encode()).hexdigest()
            == "d9b87a010d3eaffa7c763c2e2f2077287804ce0df8da3016c4faea7afeff1146"
        )
        table = summarize(text)
        print(table)
        need(table in (ROOT / "README.md").read_text(encoding="utf8"))
