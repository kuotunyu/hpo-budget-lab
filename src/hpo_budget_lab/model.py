"""One epoch at a time; no holdout access and no best-epoch objective."""

import hashlib
import json
import time

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def config_seed(seed: int, params: dict) -> int:
    encoded = json.dumps([seed, params], sort_keys=True, allow_nan=False).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")


def preprocessing(train, valid):
    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    return pipeline, pipeline.fit_transform(train), pipeline.transform(valid)


def train_epochs(data: dict, params: dict, seed: int, epochs: int, snapshot=None):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    with threadpool_limits(limits=1):
        prep_start = time.monotonic()
        prep, train, valid = preprocessing(data["x_train"], data["x_valid"])
        prep_seconds = time.monotonic() - prep_start
        model = MLPClassifier(
            hidden_layer_sizes=(params["width"],),
            activation="relu",
            solver="adam",
            batch_size=min(128, len(train)),
            learning_rate_init=params["learning_rate_init"],
            alpha=params["alpha"],
            early_stopping=False,
            random_state=seed,
        )
        for step in range(epochs):
            fit_start = time.monotonic()
            model.partial_fit(train, data["y_train"], classes=np.array([0, 1]))
            fit_seconds = time.monotonic() - fit_start
            eval_start = time.monotonic()
            proba = model.predict_proba(valid)
            loss = float(log_loss(data["y_valid"], proba, labels=[0, 1]))
            if not np.isfinite(loss) or not np.isfinite(model.loss_):
                raise ValueError("nonfinite objective/training loss")
            pred = proba.argmax(axis=1)
            if snapshot is not None and step == epochs - 1:
                snapshot(prep, model)
            yield {
                "step": step,
                "loss": loss,
                "accuracy": float(accuracy_score(data["y_valid"], pred)),
                "balanced_accuracy": float(balanced_accuracy_score(data["y_valid"], pred)),
                "fit_seconds": fit_seconds,
                "eval_seconds": time.monotonic() - eval_start,
                "preprocessing_seconds": prep_seconds if step == 0 else 0.0,
            }
