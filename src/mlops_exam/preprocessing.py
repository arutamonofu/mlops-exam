import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureExtractor(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame):
        return X.copy()
