from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def create_submission(
    model_path: Path,
    test_data: pd.DataFrame,
    preprocess: Callable[[pd.DataFrame], np.ndarray],
    output_path: Path,
) -> pd.DataFrame:
    features = np.asarray(preprocess(test_data), dtype=np.float32)

    session = onnxruntime.InferenceSession(str(model_path))
    input_name = session.get_inputs()[0].name
    predictions = session.run(None, {input_name: features})[0]
    predictions = np.asarray(predictions).reshape(-1)

    if len(predictions) != len(test_data):
        raise ValueError("Number of predictions does not match number of rows")
    if pd.isna(predictions).any():
        raise ValueError("Predictions contain missing values")
    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("Predictions must contain only 0 and 1")

    submission = pd.DataFrame(
        {
            "PassengerId": test_data["PassengerId"].to_numpy(),
            "Survived": predictions.astype(int),
        }
    )
    submission.to_csv(output_path, index=False)
    return submission


def compute_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }
