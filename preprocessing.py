# preprocessing.py
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_prep(shift_cols, scale=True):
    def num_pipe(clip=False, indicator=False):
        steps = [("imp", SimpleImputer(strategy="median", add_indicator=indicator))]
        if clip:
            steps.append(("clip", QuantileClipper(0.01, 0.99)))
        if scale:
            steps.append(("scale", RobustScaler()))
        return Pipeline(steps)

    return ColumnTransformer([
        ("sleep_hours", num_pipe(),               ["SLD012", "SLD013"]),
        ("shifts",      num_pipe(clip=True),      shift_cols),
        ("demo",        num_pipe(indicator=True), ["RIDAGEYR", "INDFMPIR"]),
        ("gender",      OneHotEncoder(drop="if_binary"), ["RIAGENDR"]),
        ("edu",         SimpleImputer(strategy="most_frequent"), ["DMDEDUC2_Clean"]),
    ], remainder="drop")


class BalancedXGB(XGBClassifier):
    def fit(self, X, y, **kwargs):
        w = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=w, **kwargs)
