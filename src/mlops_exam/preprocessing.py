import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class FeatureExtractor(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y=None):
        self.ticket_counts_ = X["Ticket"].value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame):
        result = X.copy()

        titles = result["Name"].str.extract(
            r" ([A-Za-z]+)\.",
            expand=False,
        )

        title_mapping = {
            "Mr": "Mr",
            "Mrs": "Mrs",
            "Miss": "Miss",
            "Master": "Master",
            "Mme": "Mrs",
            "Mlle": "Miss",
            "Ms": "Miss",
        }

        result["Title"] = titles.map(title_mapping).fillna("Rare")

        result["FamilySize"] = result["SibSp"] + result["Parch"] + 1

        ticket_count = result["Ticket"].map(self.ticket_counts_).fillna(1)

        result["GroupSize"] = pd.concat(
            [result["FamilySize"], ticket_count],
            axis=1,
        ).max(axis=1)

        result["GroupType"] = pd.cut(
            result["GroupSize"],
            bins=[0, 1, 4, float("inf")],
            labels=["Solo", "Small", "Large"],
        )

        result["IsChild"] = ((result["Age"] <= 16) | (result["Title"] == "Master")).astype(int)

        result["IsAlone"] = (result["GroupSize"] == 1).astype(int)

        result["Age_Pclass"] = result["Age"] * result["Pclass"].astype(float)

        result["FarePerPerson"] = result["Fare"] / ticket_count

        result["Deck"] = (
            result["Cabin"].fillna("U").astype(str).str[0].replace({"T": "U"}).fillna("U")
        )

        return result


class AgeImputer(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y=None):
        self.imputer_ = SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )
        self.imputer_.fit(X[["Age"]])

        return self

    def transform(self, X: pd.DataFrame):
        result = X.copy()

        result["Age"] = self.imputer_.transform(result[["Age"]]).ravel()

        return result


def build_preprocessor():
    numeric_features = [
        "Age",
        "Fare",
        "SibSp",
        "Parch",
        "FamilySize",
        "GroupSize",
        "Age_Pclass",
        "FarePerPerson",
    ]

    categorical_features = [
        "Pclass",
        "Sex",
        "Embarked",
        "Title",
        "Deck",
        "IsAlone",
        "GroupType",
        "IsChild",
    ]

    numeric_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    return Pipeline(
        [
            ("age_imputer", AgeImputer()),
            ("feature_extractor", FeatureExtractor()),
            ("column_preprocessor", column_preprocessor),
        ]
    )
