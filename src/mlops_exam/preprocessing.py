import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline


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
        return self

    def transform(self, X: pd.DataFrame):
        return X.copy()


def build_preprocessor():
    return Pipeline(
        [
            ("age_imputer", AgeImputer()),
            ("feature_extractor", FeatureExtractor()),
        ]
    )
