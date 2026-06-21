"""Stage 3: evaluation + the quality gate.

Metrics are computed on a held-out test set, then a **quality gate** decides
whether the model is good enough to ship. The gate is the automation's safety
valve: a code change that *trains* but produces a worse model is **blocked here**,
so a regression never reaches production unattended.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


@dataclass
class EvalReport:
    accuracy: float
    f1_macro: float
    n_test: int

    def as_dict(self) -> dict:
        return {"accuracy": round(self.accuracy, 4),
                "f1_macro": round(self.f1_macro, 4),
                "n_test": self.n_test}


@dataclass
class GateResult:
    passed: bool
    reasons: list[str]


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> EvalReport:
    preds = model.predict(X_test)
    return EvalReport(
        accuracy=float(accuracy_score(y_test, preds)),
        f1_macro=float(f1_score(y_test, preds, average="macro")),
        n_test=len(y_test),
    )


def quality_gate(
    report: EvalReport, *, min_accuracy: float = 0.90, min_f1: float = 0.90
) -> GateResult:
    """Pass only if the model clears the configured metric thresholds."""
    reasons: list[str] = []
    if report.accuracy < min_accuracy:
        reasons.append(f"accuracy {report.accuracy:.3f} < {min_accuracy}")
    if report.f1_macro < min_f1:
        reasons.append(f"f1_macro {report.f1_macro:.3f} < {min_f1}")
    return GateResult(passed=not reasons, reasons=reasons)
