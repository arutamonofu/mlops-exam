from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

import onnx
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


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



def export_to_onnx(
    model: LogisticRegression,
    n_features: int,
    output_path: Path,
    *,
    verify_sample: np.ndarray | None = None,
) -> onnx.ModelProto:
    initial_type = [("features", FloatTensorType([None, n_features]))]
    options = {id(model): {"zipmap": False}}

    onnx_model = convert_sklearn(
        model,
        initial_types=initial_type,
        options=options,
    )
    onnx.checker.check_model(onnx_model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(onnx_model.SerializeToString())

    if verify_sample is not None:
        session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        sample_f32 = verify_sample.astype(np.float32)
        _, ort_probs = session.run(None, {input_name: sample_f32})
        if not isinstance(ort_probs, np.ndarray):
            raise TypeError(f"Expected ndarray probabilities from ONNX, got {type(ort_probs)}")
        sk_probs = model.predict_proba(sample_f32).astype(np.float32)
        if not np.allclose(ort_probs, sk_probs, atol=1e-5):
            raise ValueError("ONNX probabilities diverge from scikit-learn output!")

    return onnx_model
