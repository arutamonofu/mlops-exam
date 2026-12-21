import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mlops_exam.preprocessing import FeatureExtractor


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
