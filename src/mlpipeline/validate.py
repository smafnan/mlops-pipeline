"""Stage 1: data validation.

Before training on data, check it's the shape we expect. Catching a schema or
quality problem here is far cheaper than discovering it after a model has trained,
been evaluated, and shipped. The checks:

  * **schema** — the expected feature columns and target are present.
  * **no nulls** — missing values would silently corrupt training.
  * **types** — features are numeric.
  * **ranges** — no negative values in features that must be positive.
  * **class balance** — every class is present and not absurdly rare.

A failure raises :class:`DataValidationError`, which stops the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .data import TARGET, feature_columns


class DataValidationError(Exception):
    """Raised when the dataset fails a validation check."""


@dataclass
class ValidationReport:
    n_rows: int
    n_features: int
    classes: list[int]
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def validate(frame: pd.DataFrame, expected_features: list[str] | None = None,
             min_class_fraction: float = 0.05) -> ValidationReport:
    """Validate ``frame`` and return a report; raise on the first hard failure."""
    checks: dict[str, bool] = {}

    # Target present.
    if TARGET not in frame.columns:
        raise DataValidationError(f"Missing target column '{TARGET}'.")
    checks["has_target"] = True

    features = feature_columns(frame)
    if expected_features is not None:
        if set(features) != set(expected_features):
            raise DataValidationError(
                f"Feature schema mismatch. Expected {sorted(expected_features)}, "
                f"got {sorted(features)}."
            )
    checks["schema"] = True

    # No nulls anywhere.
    if frame.isnull().any().any():
        bad = frame.columns[frame.isnull().any()].tolist()
        raise DataValidationError(f"Null values found in columns: {bad}.")
    checks["no_nulls"] = True

    # Features numeric.
    non_numeric = [c for c in features
                   if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_numeric:
        raise DataValidationError(f"Non-numeric feature columns: {non_numeric}.")
    checks["numeric_features"] = True

    # No negative values (Wine features are all non-negative measurements).
    negatives = [c for c in features if (frame[c] < 0).any()]
    if negatives:
        raise DataValidationError(f"Negative values in columns: {negatives}.")
    checks["non_negative"] = True

    # Class balance: every class present and above a minimum fraction.
    counts = frame[TARGET].value_counts(normalize=True)
    if (counts < min_class_fraction).any():
        rare = counts[counts < min_class_fraction].index.tolist()
        raise DataValidationError(
            f"Class(es) below {min_class_fraction:.0%} of data: {rare}."
        )
    checks["class_balance"] = True

    return ValidationReport(
        n_rows=len(frame),
        n_features=len(features),
        classes=sorted(frame[TARGET].unique().tolist()),
        checks=checks,
    )
