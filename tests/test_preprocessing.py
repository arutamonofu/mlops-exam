import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sklearn.linear_model import LogisticRegression

from mlops_exam.preprocessing import (
    AgeImputer,
    FeatureExtractor,
    build_preprocessor,
)


@pytest.fixture
def passengers():
    return pd.DataFrame(
        {
            "Name": [
                "Smith, Mr. John",
                "Smith, Master. Alex",
                "Brown, Mrs. Anna",
            ],
            "Sex": ["male", "male", "female"],
            "Age": [35.0, 10.0, 40.0],
            "Pclass": [1, 1, 3],
            "SibSp": [1, 1, 0],
            "Parch": [1, 2, 0],
            "Ticket": ["A1", "A1", "B2"],
            "Fare": [50.0, 50.0, 10.0],
            "Cabin": ["C85", "C85", None],
            "Embarked": ["S", "S", "C"],
        }
    )


def test_family_size(passengers):
    result = FeatureExtractor().fit_transform(passengers)

    assert "FamilySize" in result.columns
    assert result["FamilySize"].tolist() == [3, 4, 1]


def test_title_extraction(passengers):
    result = FeatureExtractor().fit_transform(passengers)

    assert "Title" in result.columns
    assert result["Title"].tolist() == ["Mr", "Master", "Mrs"]


def test_title_normalization(passengers):
    data = passengers.copy()
    data["Name"] = [
        "Smith, Mme. Anna",
        "Brown, Mlle. Maria",
        "Jones, Dr. John",
    ]

    result = FeatureExtractor().fit_transform(data)

    assert result["Title"].tolist() == ["Mrs", "Miss", "Rare"]


def test_is_child(passengers):
    data = passengers.copy()
    data["Age"] = [16.0, 20.0, 40.0]

    result = FeatureExtractor().fit_transform(data)

    assert result["IsChild"].tolist() == [1, 1, 0]


def test_group_features(passengers):
    data = passengers.copy()
    data["SibSp"] = [0, 0, 0]
    data["Parch"] = [0, 0, 0]

    result = FeatureExtractor().fit_transform(data)

    assert result["GroupSize"].tolist() == [2, 2, 1]
    assert result["IsAlone"].tolist() == [0, 0, 1]
    assert result["GroupType"].tolist() == ["Small", "Small", "Solo"]


def test_fare_per_person(passengers):
    result = FeatureExtractor().fit_transform(passengers)

    assert result["FarePerPerson"].tolist() == [25.0, 25.0, 10.0]


def test_unseen_tickets(passengers):
    extractor = FeatureExtractor().fit(passengers)

    data = passengers.copy()
    data["Ticket"] = ["A1", "NEW", "NEW"]

    result = extractor.transform(data)

    assert result["FarePerPerson"].tolist() == [25.0, 50.0, 10.0]


def test_deck(passengers):
    result = FeatureExtractor().fit_transform(passengers)

    assert result["Deck"].tolist() == ["C", "C", "U"]


def test_age_pclass(passengers):
    result = FeatureExtractor().fit_transform(passengers)

    assert result["Age_Pclass"].tolist() == [35.0, 10.0, 120.0]


@given(
    sibsp=st.integers(min_value=0, max_value=8),
    parch=st.integers(min_value=0, max_value=6),
)
def test_family_size_property(sibsp, parch):
    data = pd.DataFrame(
        {
            "Name": ["Smith, Mr. John"],
            "Sex": ["male"],
            "Age": [30.0],
            "Pclass": [1],
            "SibSp": [sibsp],
            "Parch": [parch],
            "Ticket": ["A1"],
            "Fare": [50.0],
            "Cabin": ["C85"],
            "Embarked": ["S"],
        }
    )

    result = FeatureExtractor().fit_transform(data)

    assert result["FamilySize"].iloc[0] >= 1


def test_age_imputer(passengers):
    data = passengers.copy()
    data["Age"] = [float("nan"), 100.0, 100.0]

    imputer = AgeImputer().fit(passengers)
    result = imputer.transform(data)

    assert result["Age"].tolist() == [35.0, 100.0, 100.0]
    assert pd.isna(data["Age"].iloc[0])


def test_preprocessor(passengers):
    preprocessor = build_preprocessor()
    result = preprocessor.fit_transform(passengers)

    assert isinstance(result, np.ndarray)
    assert result.shape[0] == len(passengers)
    assert np.isfinite(result).all()


def test_missing_values_and_unknown_categories(passengers):
    preprocessor = build_preprocessor().fit(passengers)

    data = passengers.copy()
    data["Age"] = [float("nan"), 20.0, 40.0]
    data["Fare"] = [float("nan"), 50.0, 10.0]
    data["Embarked"] = ["UNKNOWN", None, "S"]

    result = preprocessor.transform(data)

    assert isinstance(result, np.ndarray)
    assert result.shape[0] == len(data)
    assert np.isfinite(result).all()


def test_target_leakage(passengers):
    preprocessor = build_preprocessor().fit(passengers)
    data = passengers.assign(
        Survived=[0, 1, 0],
        PassengerId=[1, 2, 3],
    )

    expected = preprocessor.transform(passengers)
    result = preprocessor.transform(data)

    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, expected)


def test_logistic_regression_integration(passengers):
    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(passengers)
    y = [1, 0, 1]

    model = LogisticRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(passengers)
    assert set(predictions).issubset({0, 1})
