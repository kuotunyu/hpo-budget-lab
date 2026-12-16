"""Immutable grouped splits; the training loader never opens holdout arrays."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SOURCES = {
    "spambase": {
        "url": "https://archive.ics.uci.edu/static/public/94/spambase.zip",
        "member": "spambase.data",
        "rows": 4601,
        "features": 57,
        "doi": "10.24432/C53G6X",
        "license": "CC BY 4.0",
        "authors": "Mark Hopkins, Erik Reeber, George Forman, Jaap Suermondt",
    },
    "magic": {
        "url": "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip",
        "member": "magic04.data",
        "rows": 19020,
        "features": 10,
        "doi": "10.24432/C52C8B",
        "license": "CC BY 4.0",
        "authors": "R. Bock",
        "caveat": "Monte Carlo generated data, not physical telescope observations",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_arrays(x, y, output: Path, source: dict) -> dict:
    x = np.array(x, dtype=np.float64, copy=True)
    y = np.asarray(y)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or len(x) < 25
        or np.isinf(x).any()
        or not np.array_equal(np.unique(y), [0, 1])
    ):
        raise ValueError("invalid binary data shape, labels or infinite features")
    x[x == 0] = 0
    x[np.isnan(x)] = np.nan
    groups = np.unique(
        x.view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))), return_inverse=True
    )[1].reshape(-1)
    parts = list(StratifiedGroupKFold(5, shuffle=True, random_state=20261103).split(x, y, groups))
    indices = {
        "train": np.sort(np.concatenate([p[1] for p in parts[:3]])),
        "validation": np.sort(parts[3][1]),
        "test": np.sort(parts[4][1]),
    }
    for ids in indices.values():
        if len(np.unique(y[ids])) != 2:
            raise ValueError("each split must contain both classes")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "training.npz",
        x_train=x[indices["train"]],
        y_train=y[indices["train"]],
        x_valid=x[indices["validation"]],
        y_valid=y[indices["validation"]],
    )
    np.savez_compressed(
        output / "holdout.npz", x_test=x[indices["test"]], y_test=y[indices["test"]]
    )
    manifest = {
        "schema": 1,
        "source": source,
        "rows": len(x),
        "features": x.shape[1],
        "split_seed": 20261103,
        "split_algorithm": "StratifiedGroupKFold-5:train0,1,2;val3;test4",
        "missing_values": int(np.isnan(x).sum()),
        "duplicate_rows": int(len(x) - len(np.unique(groups))),
        "conflicting_groups": int(len(np.intersect1d(groups[y == 0], groups[y == 1]))),
        "indices": {key: ids.tolist() for key, ids in indices.items()},
        "class_counts": {
            key: np.bincount(y[ids].astype(int), minlength=2).tolist()
            for key, ids in indices.items()
        },
        "training_sha256": sha256(output / "training.npz"),
        "holdout_sha256": sha256(output / "holdout.npz"),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def prepare_raw(name: str, raw_path: Path, output: Path) -> dict:
    info = SOURCES[name]
    raw = np.genfromtxt(raw_path, delimiter=",", dtype=str, encoding="utf-8")
    if raw.shape != (info["rows"], info["features"] + 1):
        raise ValueError(f"unexpected {name} schema: {raw.shape}")
    if name == "magic":
        if set(raw[:, -1]) != {"g", "h"}:
            raise ValueError("invalid MAGIC labels")
        y = (raw[:, -1] == "g").astype(int)
    else:
        y = raw[:, -1].astype(float)
    x = np.where(raw[:, :-1] == "?", "nan", raw[:, :-1]).astype(float)
    return prepare_arrays(
        x,
        y.astype(int) if np.array_equal(np.unique(y), [0, 1]) else y,
        output,
        {"name": name, **info, "raw_sha256": sha256(raw_path)},
    )


def load_training(bundle: Path) -> dict:
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if sha256(bundle / "training.npz") != manifest["training_sha256"]:
        raise ValueError("training bundle hash mismatch")
    with np.load(bundle / "training.npz", allow_pickle=False) as data:
        return {key: data[key] for key in ("x_train", "y_train", "x_valid", "y_valid")}
