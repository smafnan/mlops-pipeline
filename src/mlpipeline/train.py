"""Stage 2: training.

A standard scikit-learn pipeline (scaling + random forest). Returns the fitted
estimator; persistence is handled by the model registry, not here.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import RANDOM_STATE


def build_model(n_estimators: int = 200, max_depth: int | None = None) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=RANDOM_STATE,
        )),
    ])


def train(X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> Pipeline:
    model = build_model(**kwargs)
    model.fit(X_train, y_train)
    return model
