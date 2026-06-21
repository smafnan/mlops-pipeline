"""Data loading and splitting for the pipeline.

Uses the Wine dataset (178 samples, 13 numeric features, 3 classes) that ships
with scikit-learn — so the whole pipeline runs offline and reproducibly. The
feature schema is captured here so the validation stage has something to check
against.
"""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

TARGET = "target"
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    """Return the Wine dataset as a single DataFrame including the target."""
    bunch = load_wine(as_frame=True)
    frame = bunch.frame.copy()
    frame = frame.rename(columns={"target": TARGET})
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c != TARGET]


def split(frame: pd.DataFrame, test_size: float = 0.25):
    """Stratified train/test split; returns (X_train, X_test, y_train, y_test)."""
    X = frame.drop(columns=[TARGET])
    y = frame[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
