from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from mlops_exam.train import train_logreg


@pytest.fixture
def isolated_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    return tracking_uri


@pytest.fixture(scope="module")
def trained_model() -> LogisticRegression:
    X, y = make_classification(
        n_samples=120,
        n_features=10,
        n_informative=6,
        n_classes=2,
        random_state=42,
    )
    return train_logreg(
        X.astype(np.float32), y, C=1.0, max_iter=200, random_state=42, solver="lbfgs"
    )


@pytest.fixture
def synthetic_split(tmp_path: Path) -> tuple[Path, Path, np.ndarray, np.ndarray]:
    X, y = make_classification(
        n_samples=120,
        n_features=10,
        n_informative=6,
        n_classes=2,
        random_state=42,
    )
    X = X.astype(np.float32)

    train_df = pd.DataFrame(X[:90], columns=[f"f{i}" for i in range(10)])
    train_df["Survived"] = y[:90]
    val_df = pd.DataFrame(X[90:], columns=[f"f{i}" for i in range(10)])
    val_df["Survived"] = y[90:]

    train_path = tmp_path / "train.csv"
    val_path = tmp_path / "val.csv"
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    return train_path, val_path, X[90:], y[90:]
