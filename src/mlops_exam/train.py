from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def load_xy(csv_path: Path, target_col: str = "target") -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    y = df[target_col].to_numpy()
    X = df.drop(columns=[target_col]).to_numpy(dtype=np.float32)
    return X, y


def train_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    C: float,
    max_iter: int,
    random_state: int,
    solver: str = "lbfgs",
) -> LogisticRegression:
    model = LogisticRegression(
        C=C,
        max_iter=max_iter,
        random_state=random_state,
        solver=solver,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: LogisticRegression,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> dict[str, float]:
    preds = model.predict(X_val)
    return {
        "val_accuracy": float(accuracy_score(y_val, preds)),
        "val_f1": float(f1_score(y_val, preds, average="weighted")),
    }
