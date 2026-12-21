import pandas as pd
import pytest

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
