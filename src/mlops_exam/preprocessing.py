import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureExtractor(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame):
        result = X.copy()

        result["FamilySize"] = result["SibSp"] + result["Parch"] + 1

        result["Title"] = result["Name"].str.extract(
            r" ([A-Za-z]+)\.",
            expand=False,
        )

        return result
