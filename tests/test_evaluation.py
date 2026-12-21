import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime
import pandas as pd
import pytest

from mlops_exam.evaluation import compute_metrics, create_submission, evaluate_model_onnx

FEATURES = np.array(
    [
        [0.1, -1.0],
        [1.2, 0.5],
        [-0.3, 2.0],
    ],
    dtype=np.float64,
)


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    path = tmp_path / "model.onnx"
    path.touch()
    return path


@pytest.fixture
def raw_test_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PassengerId": [10, 20, 30],
            "Pclass": [1, 2, 3],
            "Sex": ["female", "male", "female"],
            "Age": [22.0, np.nan, 35.0],
        }
    )


def preprocess(data: pd.DataFrame) -> np.ndarray:
    return FEATURES


def install_fake_onnx(monkeypatch: pytest.MonkeyPatch, output: np.ndarray) -> list:
    sessions = []

    class FakeInferenceSession:
        def __init__(self, path: str | Path, *args: object, **kwargs: object) -> None:
            self.path = path
            self.feed = None
            sessions.append(self)

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="float_input")]

        def get_outputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="label")]

        def run(self, _output_names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.feed = feed
            return [output]

    monkeypatch.setattr(onnxruntime, "InferenceSession", FakeInferenceSession)
    return sessions


def test_create_submission_returns_submission_with_predictions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_path: Path,
    raw_test_data: pd.DataFrame,
) -> None:
    install_fake_onnx(monkeypatch, np.array([[1], [0], [1]], dtype=np.int64))

    submission = create_submission(
        model_path,
        raw_test_data,
        preprocess,
        tmp_path / "submission.csv",
    )

    assert list(submission.columns) == ["PassengerId", "Survived"]
    assert submission["PassengerId"].tolist() == [10, 20, 30]
    assert submission["Survived"].tolist() == [1, 0, 1]
    assert not submission.isna().any().any()


def test_create_submission_runs_onnx_on_preprocessed_raw_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_path: Path,
    raw_test_data: pd.DataFrame,
) -> None:
    sessions = install_fake_onnx(monkeypatch, np.array([[1], [0], [1]], dtype=np.int64))
    received: list[pd.DataFrame] = []

    def spy_preprocess(data: pd.DataFrame) -> np.ndarray:
        received.append(data)
        return FEATURES

    create_submission(
        model_path,
        raw_test_data,
        spy_preprocess,
        tmp_path / "submission.csv",
    )

    assert received[0] is raw_test_data
    assert Path(sessions[0].path) == model_path
    feed = sessions[0].feed
    assert list(feed) == ["float_input"]
    assert feed["float_input"].dtype == np.float32
    assert np.allclose(feed["float_input"], FEATURES.astype(np.float32))


@pytest.mark.parametrize(
    "predictions",
    [
        np.array([[0], [2], [1]], dtype=np.int64),
        np.array([[0], [-1], [1]], dtype=np.int64),
        np.array([[0], [np.nan], [1]]),
    ],
)
def test_create_submission_rejects_invalid_predictions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_path: Path,
    raw_test_data: pd.DataFrame,
    predictions: np.ndarray,
) -> None:
    install_fake_onnx(monkeypatch, predictions)

    with pytest.raises(ValueError):
        create_submission(
            model_path,
            raw_test_data,
            preprocess,
            tmp_path / "submission.csv",
        )


def test_create_submission_rejects_wrong_number_of_predictions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_path: Path,
    raw_test_data: pd.DataFrame,
) -> None:
    install_fake_onnx(monkeypatch, np.array([[1], [0]], dtype=np.int64))

    with pytest.raises(ValueError):
        create_submission(
            model_path,
            raw_test_data,
            preprocess,
            tmp_path / "submission.csv",
        )


def test_create_submission_saves_csv_without_index(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_path: Path,
    raw_test_data: pd.DataFrame,
) -> None:
    install_fake_onnx(monkeypatch, np.array([[1], [0], [1]], dtype=np.int64))
    output_path = tmp_path / "submission.csv"

    submission = create_submission(
        model_path,
        raw_test_data,
        preprocess,
        output_path,
    )

    assert output_path.exists()
    saved = pd.read_csv(output_path)
    assert list(saved.columns) == ["PassengerId", "Survived"]
    assert saved["PassengerId"].tolist() == submission["PassengerId"].tolist()
    assert saved["Survived"].tolist() == submission["Survived"].tolist()
    assert output_path.read_text().splitlines()[0] == "PassengerId,Survived"


def test_compute_metrics_returns_binary_classification_metrics() -> None:
    y_true = pd.Series([1, 0, 1, 1])
    y_pred = np.array([1, 0, 0, 1])

    metrics = compute_metrics(y_true, y_pred)

    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(0.8)


def test_evaluate_model_onnx_writes_metrics_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_path: Path,
) -> None:
    install_fake_onnx(monkeypatch, np.array([1, 0, 0, 1], dtype=np.int64))
    val_path = tmp_path / "val.csv"
    pd.DataFrame(
        {
            "f0": [0.1, 0.2, 0.3, 0.4],
            "f1": [1.0, -1.0, 0.5, -0.5],
            "Survived": [1, 0, 1, 1],
        }
    ).to_csv(val_path, index=False)
    output_path = tmp_path / "reports" / "metrics.json"

    metrics = evaluate_model_onnx(model_path, val_path, output_path)

    assert output_path.exists()
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert set(saved) == {"accuracy", "precision", "recall", "f1"}
    assert saved == metrics
    assert saved["accuracy"] == pytest.approx(0.75)
    assert saved["precision"] == pytest.approx(1.0)
    assert saved["recall"] == pytest.approx(2 / 3)
    assert saved["f1"] == pytest.approx(0.8)
