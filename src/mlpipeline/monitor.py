"""Monitoring: data-drift detection via the Population Stability Index (PSI).

A deployed model silently degrades when live data drifts away from what it was
trained on. PSI quantifies how much a feature's distribution has shifted between
a **reference** (training) sample and a **current** (live) sample:

    PSI = sum over bins of (current% - reference%) * ln(current% / reference%)

Rule of thumb: < 0.1 no significant shift, 0.1–0.25 moderate, > 0.25 major drift.
We compute PSI per feature and flag any that crosses the threshold — an early
warning to retrain before accuracy visibly drops.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_EPS = 1e-6


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, bins: int = 10
) -> float:
    """PSI between two 1-D samples using quantile bins from the reference."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    # Quantile edges from the reference so each reference bin is ~equally full.
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(reference, quantiles))
    if len(edges) < 2:
        return 0.0  # constant feature; no drift to measure
    edges[0], edges[-1] = -np.inf, np.inf

    ref_pct = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_pct = np.histogram(current, bins=edges)[0] / len(current)
    ref_pct = np.clip(ref_pct, _EPS, None)
    cur_pct = np.clip(cur_pct, _EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


@dataclass
class DriftReport:
    threshold: float
    psi_per_feature: dict[str, float] = field(default_factory=dict)
    drifted_features: list[str] = field(default_factory=list)

    @property
    def drift_detected(self) -> bool:
        return bool(self.drifted_features)

    def as_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "drift_detected": self.drift_detected,
            "drifted_features": self.drifted_features,
            "psi_per_feature": {k: round(v, 4) for k, v in self.psi_per_feature.items()},
        }


def detect_drift(
    reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.25
) -> DriftReport:
    """Compute per-feature PSI between reference and current data."""
    report = DriftReport(threshold=threshold)
    for col in reference.columns:
        if col not in current.columns:
            continue
        psi = population_stability_index(reference[col].to_numpy(),
                                         current[col].to_numpy())
        report.psi_per_feature[col] = psi
        if psi > threshold:
            report.drifted_features.append(col)
    return report
