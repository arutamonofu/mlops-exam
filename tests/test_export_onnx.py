from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from mlops_exam.train import export_to_onnx, load_xy, train_logreg


def test_export_creates_valid_onnx_model(synthetic_split, tmp_path: Path) -> None:
    train_path, _, _, _ = synthetic_split
    X_train, y_train = load_xy(train_path)
    model = train_logreg(X_train, y_train, C=1.0, max_iter=200, random_state=42)

    onnx_path = tmp_path / "model.onnx"
    export_to_onnx(model, n_features=X_train.shape[1], output_path=onnx_path)

    assert onnx_path.exists()
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)


def test_onnx_parity_with_sklearn_and_no_zipmap(synthetic_split, tmp_path: Path) -> None:
    train_path, _, X_val, _ = synthetic_split
    X_train, y_train = load_xy(train_path)
    model = train_logreg(X_train, y_train, C=1.0, max_iter=200, random_state=42)

    onnx_path = tmp_path / "model.onnx"
    export_to_onnx(model, n_features=X_train.shape[1], output_path=onnx_path)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_labels, ort_probs = session.run(None, {input_name: X_val.astype(np.float32)})

    sk_labels = model.predict(X_val)
    sk_probs = model.predict_proba(X_val).astype(np.float32)

    assert isinstance(ort_labels, np.ndarray)
    assert isinstance(ort_probs, np.ndarray)
    assert np.array_equal(ort_labels, sk_labels)
    assert np.allclose(ort_probs, sk_probs, atol=1e-5)


@pytest.mark.parametrize("batch_size", [1, 5, 32])
def test_onnx_supports_dynamic_batch_size(
    synthetic_split, tmp_path: Path, batch_size: int
) -> None:
    train_path, _, _, _ = synthetic_split
    X_train, y_train = load_xy(train_path)
    model = train_logreg(X_train, y_train, C=1.0, max_iter=200, random_state=42)

    onnx_path = tmp_path / "model.onnx"
    export_to_onnx(model, n_features=X_train.shape[1], output_path=onnx_path)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    x_batch = np.zeros((batch_size, X_train.shape[1]), dtype=np.float32)
    labels, probs = session.run(None, {input_name: x_batch})

    assert isinstance(labels, np.ndarray)
    assert isinstance(probs, np.ndarray)
    assert labels.shape == (batch_size,)
    assert probs.shape == (batch_size, len(model.classes_))
