import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import yaml
from mlflow import MlflowClient
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def load_xy(csv_path: Path, target_col: str = "Survived") -> tuple[np.ndarray, np.ndarray]:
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
        alpha=1.0 / C,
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


def run_training(
    *,
    train_path: Path = Path("data/processed/train.csv"),
    val_path: Path = Path("data/processed/val.csv"),
    params_path: Path = Path("params.yaml"),
    model_output_path: Path = Path("models/model.onnx"),
    metrics_output_path: Path = Path("reports/train_metrics.json"),
    dry_run: bool = False,
) -> dict[str, float | str]:
    params = yaml.safe_load(params_path.read_text())["train"]

    X_train, y_train = load_xy(train_path)
    X_val, y_val = load_xy(val_path)
    if dry_run:
        X_train, y_train = X_train[:20], y_train[:20]
        max_iter = 5
    else:
        max_iter = int(params["max_iter"])

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("logreg-classification")

    with mlflow.start_run() as run:
        mlflow.log_params({**params, "max_iter": max_iter, "dry_run": dry_run})

        model = train_logreg(
            X_train,
            y_train,
            C=float(params["C"]),
            max_iter=max_iter,
            random_state=int(params["random_state"]),
            solver=str(params["solver"]),
        )
        metrics = evaluate_model(model, X_val, y_val)
        mlflow.log_metrics(metrics)

        onnx_model = export_to_onnx(
            model,
            n_features=X_train.shape[1],
            output_path=model_output_path,
            verify_sample=X_val[:5],
        )

        if not dry_run:
            model_name = str(params["model_name"])
            model_info = mlflow.onnx.log_model(
                onnx_model=onnx_model,
                artifact_path="onnx_model",
                input_example=X_val[:2].astype(np.float32),
                registered_model_name=model_name,
            )
            if metrics["val_accuracy"] >= float(params["accuracy_threshold"]):
                MlflowClient().set_registered_model_alias(
                    name=model_name,
                    alias="champion",
                    version=model_info.registered_model_version,
                )

        result: dict[str, float | str] = {**metrics, "mlflow_run_id": run.info.run_id}

    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    metrics = run_training(dry_run=args.dry_run)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
