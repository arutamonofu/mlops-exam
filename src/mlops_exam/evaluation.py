import argparse
import json
from collections.abc import Callable
from pathlib import Path

import joblib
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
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


def evaluate_model_onnx(
    model_path: Path,
    val_path: Path,
    output_path: Path,
    target_col: str = "Survived",
) -> dict[str, float]:
    val_df = pd.read_csv(val_path)
    y_true = val_df[target_col].to_numpy()
    X_val = val_df.drop(columns=[target_col]).to_numpy(dtype=np.float32)

    session = onnxruntime.InferenceSession(str(model_path))
    input_name = session.get_inputs()[0].name
    y_pred = np.asarray(session.run(None, {input_name: X_val})[0]).reshape(-1)

    metrics = compute_metrics(y_true, y_pred)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--model", type=Path, default=Path("models/model.onnx"))
    eval_parser.add_argument("--val", type=Path, default=Path("data/processed/val.csv"))
    eval_parser.add_argument("--output", type=Path, default=Path("reports/metrics.json"))

    sub_parser = subparsers.add_parser("submission")
    sub_parser.add_argument("--model", type=Path, default=Path("models/model.onnx"))
    sub_parser.add_argument(
        "--preprocessor",
        type=Path,
        default=Path("data/processed/preprocessor.joblib"),
    )
    sub_parser.add_argument("--test", type=Path, default=Path("data/raw/test.csv"))
    sub_parser.add_argument("--output", type=Path, default=Path("reports/submission.csv"))

    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate_model_onnx(args.model, args.val, args.output)
    elif args.command == "submission":
        preprocessor = joblib.load(args.preprocessor)
        test_data = pd.read_csv(args.test)
        create_submission(args.model, test_data, preprocessor.transform, args.output)


if __name__ == "__main__":
    main()
