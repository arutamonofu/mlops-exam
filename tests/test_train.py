import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from mlops_exam.train import evaluate_model, load_xy, train_logreg


def test_load_xy_returns_float32_and_target(synthetic_split) -> None:
    train_path, _, _, _ = synthetic_split
    X, y = load_xy(train_path, target_col="Survived")
    assert X.dtype == np.float32
    assert X.shape == (90, 10)
    assert y.shape == (90,)


def test_train_logreg_fits_and_is_deterministic(synthetic_split) -> None:
    train_path, _, _, _ = synthetic_split
    X_train, y_train = load_xy(train_path, target_col="Survived")

    m1 = train_logreg(X_train, y_train, C=1.0, max_iter=200, random_state=42, solver="lbfgs")
    m2 = train_logreg(X_train, y_train, C=1.0, max_iter=200, random_state=42, solver="lbfgs")

    assert hasattr(m1, "coef_")
    assert m1.coef_.shape[1] == X_train.shape[1]
    assert np.allclose(m1.coef_, m2.coef_)


def test_evaluate_model_metrics_in_valid_range(synthetic_split) -> None:
    train_path, val_path, _, _ = synthetic_split
    X_train, y_train = load_xy(train_path, target_col="Survived")
    X_val, y_val = load_xy(val_path, target_col="Survived")

    model = train_logreg(X_train, y_train, C=1.0, max_iter=200, random_state=42, solver="lbfgs")
    metrics = evaluate_model(model, X_val, y_val)

    assert "val_accuracy" in metrics and "val_f1" in metrics
    assert 0.0 <= metrics["val_accuracy"] <= 1.0
    assert 0.0 <= metrics["val_f1"] <= 1.0


@pytest.mark.filterwarnings(
    f"ignore::{ConvergenceWarning.__module__}.{ConvergenceWarning.__name__}"
)
def test_dry_run_mode_uses_minimal_iterations(synthetic_split) -> None:
    train_path, _, _, _ = synthetic_split
    X_train, y_train = load_xy(train_path, target_col="Survived")

    model = train_logreg(
        X_train[:20], y_train[:20], C=1.0, max_iter=5, random_state=42, solver="lbfgs"
    )
    assert hasattr(model, "classes_")


@settings(max_examples=25, deadline=None)
@given(
    batch_size=st.integers(min_value=1, max_value=32),
    fill_val=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_predict_proba_invariants(
    trained_model: LogisticRegression, batch_size: int, fill_val: float
) -> None:
    """Property-based test"""
    X_rand = np.full((batch_size, trained_model.coef_.shape[1]), fill_val, dtype=np.float32)
    probs = trained_model.predict_proba(X_rand)

    assert probs.shape == (batch_size, len(trained_model.classes_))
    assert np.isfinite(probs).all()
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
