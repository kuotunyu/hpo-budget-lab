import json

import numpy as np
import pytest

from hpo_budget_lab.data import load_training, prepare_arrays, prepare_raw
from hpo_budget_lab.model import config_seed, preprocessing, train_epochs


def test_duplicate_features_with_conflicting_labels_never_cross_splits(tmp_path, arrays):
    x, y = arrays
    x = np.concatenate((x, x[:5]))
    y = np.concatenate((y, 1 - y[:5]))
    manifest = prepare_arrays(x, y, tmp_path / "data", {"name": "fixture"})
    splits = manifest["indices"]
    rows = [i for part in splits.values() for i in part]
    assert sorted(rows) == list(range(155))
    for i in range(5):
        assert [part for part, ids in splits.items() if i in ids] == [
            part for part, ids in splits.items() if i + 150 in ids
        ]
    assert manifest["duplicate_rows"] == 5
    assert manifest["conflicting_groups"] == 5
    assert all(len(splits[key]) > 0 for key in ("train", "validation", "test"))


def test_bundle_tampering_rejected_and_holdout_not_read(bundle):
    (bundle / "holdout.npz").write_bytes(b"must not be opened by training")
    data = load_training(bundle)
    assert set(data) == {"x_train", "y_train", "x_valid", "y_valid"}
    (bundle / "training.npz").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="hash"):
        load_training(bundle)


def test_existing_bundle_refuses_overwrite(bundle, arrays):
    before = (bundle / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        prepare_arrays(*arrays, bundle, {"name": "new"})
    assert (bundle / "manifest.json").read_bytes() == before


@pytest.mark.parametrize("change", ["inf", "labels", "shape"])
def test_invalid_data_rejected(tmp_path, arrays, change):
    x, y = arrays
    if change == "inf":
        x[0, 0] = np.inf
    elif change == "labels":
        y[0] = 2
    else:
        y = y[:-1]
    with pytest.raises(ValueError):
        prepare_arrays(x, y, tmp_path / "bad", {"name": "fixture"})


def test_missing_values_recorded_and_preprocessing_train_only(tmp_path, arrays):
    x, y = arrays
    x[0, 0] = np.nan
    manifest = prepare_arrays(x, y, tmp_path / "data", {"name": "fixture"})
    assert manifest["missing_values"] == 1
    train = np.array([[0.0, 1.0], [2.0, np.nan], [4.0, 3.0]])
    valid = np.array([[100.0, 100.0]])
    fitted, scaled, validation = preprocessing(train, valid)
    np.testing.assert_allclose(fitted.named_steps["scale"].mean_, [2.0, 2.0])
    assert validation[0, 0] > 50
    assert np.isfinite(scaled).all()


def test_real_partial_fit_returns_finite_final_epoch_without_test(bundle):
    data = load_training(bundle)
    params = {"learning_rate_init": 0.001, "alpha": 0.0001, "width": 32}
    results = list(train_epochs(data, params, config_seed(7, params), 3))
    assert [row["step"] for row in results] == [0, 1, 2]
    assert all(np.isfinite(row["loss"]) and row["fit_seconds"] >= 0 for row in results)
    again = list(
        train_epochs(data, params, config_seed(7, dict(reversed(list(params.items())))), 3)
    )
    np.testing.assert_allclose([r["loss"] for r in results], [r["loss"] for r in again])


def test_raw_parser_rejects_wrong_schema(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text("1,2,g\n3,4,h\n")
    with pytest.raises(ValueError, match="schema"):
        prepare_raw("magic", raw, tmp_path / "output")


def test_saved_split_is_reproducible(tmp_path, arrays):
    a = prepare_arrays(*arrays, tmp_path / "a", {"name": "fixture"})
    b = prepare_arrays(*arrays, tmp_path / "b", {"name": "fixture"})
    assert a["indices"] == b["indices"]
    assert json.loads((tmp_path / "a/manifest.json").read_text())["rows"] == 150
