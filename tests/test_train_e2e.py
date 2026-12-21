import json
from pathlib import Path

import pytest
import yaml

from mlops_exam.train import run_training


@pytest.mark.e2e
def test_run_training_end_to_end(synthetic_split, isolated_mlflow, tmp_path: Path) -> None:
    train_path, val_path, _, _ = synthetic_split
    params_path = tmp_path / "params.yaml"
    params_path.write_text(
        yaml.safe_dump(
            {
                "train": {
                    "random_state": 42,
                    "C": 1.0,
                    "max_iter": 200,
                    "solver": "lbfgs",
                    "accuracy_threshold": 0.5,
                    "model_name": "test_logreg",
                }
            }
        )
    )

    model_out = tmp_path / "models" / "model.onnx"
    metrics_out = tmp_path / "metrics.json"

    result = run_training(
        train_path=train_path,
        val_path=val_path,
        params_path=params_path,
        model_output_path=model_out,
        metrics_output_path=metrics_out,
        dry_run=False,
    )

    assert model_out.exists()
    assert metrics_out.exists()
    saved = json.loads(metrics_out.read_text())
    assert saved["mlflow_run_id"] == result["mlflow_run_id"]
    assert 0.0 <= saved["val_accuracy"] <= 1.0
