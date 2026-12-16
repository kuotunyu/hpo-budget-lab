import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from hpo_budget_lab.data import prepare_arrays  # noqa: E402


@pytest.fixture
def arrays():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(150, 4))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    return x, y


@pytest.fixture
def bundle(tmp_path, arrays):
    x, y = arrays
    path = tmp_path / "bundle"
    prepare_arrays(x, y, path, {"name": "fixture", "raw_sha256": "fixture"})
    return path


@pytest.fixture
def formal_bundles(tmp_path, arrays, monkeypatch):
    from hpo_budget_lab import campaign
    from hpo_budget_lab.data import sha256

    # Replace only the approved external dataset registry with tiny labeled fixture bytes.
    bundles = {}
    approved = {}
    x, y = arrays
    for name in ("spambase", "magic"):
        path = tmp_path / name
        prepare_arrays(x, y, path, {"name": name, "raw_sha256": "fixture"})
        bundles[name] = path
        approved[name] = {
            f: sha256(path / f) for f in ("manifest.json", "training.npz", "holdout.npz")
        }
    monkeypatch.setattr(campaign, "FROZEN_BUNDLES", approved)
    return bundles
