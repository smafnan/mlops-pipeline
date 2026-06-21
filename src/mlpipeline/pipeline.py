"""The pipeline orchestrator: validate -> train -> evaluate(gate) -> register -> deploy.

This is the automation a push triggers. It fails fast: if validation fails or the
quality gate rejects the model, the pipeline stops and **nothing is deployed** —
which is exactly how a bad change is prevented from reaching production without a
human in the loop.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .data import feature_columns, load_data, split
from .evaluate import evaluate, quality_gate
from .registry import ModelRegistry
from .train import train
from .validate import validate


@dataclass
class PipelineResult:
    succeeded: bool
    stage: str                       # the last stage reached
    detail: str = ""
    metrics: dict = field(default_factory=dict)
    version: str | None = None
    deployed: bool = False


def _data_fingerprint(frame: pd.DataFrame) -> str:
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    ).hexdigest()[:12]


def run_pipeline(
    frame: pd.DataFrame | None = None,
    *,
    registry_dir: str | Path = "registry",
    min_accuracy: float = 0.90,
    min_f1: float = 0.90,
) -> PipelineResult:
    """Run the full pipeline end to end. Returns a structured result."""
    frame = load_data() if frame is None else frame

    # Stage 1: validate.
    try:
        validate(frame, expected_features=feature_columns(load_data()))
    except Exception as exc:
        return PipelineResult(False, "validate", str(exc))

    # Stage 2: train.
    X_train, X_test, y_train, y_test = split(frame)
    model = train(X_train, y_train)

    # Stage 3: evaluate + gate.
    report = evaluate(model, X_test, y_test)
    gate = quality_gate(report, min_accuracy=min_accuracy, min_f1=min_f1)
    if not gate.passed:
        return PipelineResult(False, "evaluate",
                              "Quality gate failed: " + "; ".join(gate.reasons),
                              metrics=report.as_dict())

    # Stage 4: register.
    registry = ModelRegistry(registry_dir)
    version = registry.register(
        model, metrics=report.as_dict(),
        metadata={"data_fingerprint": _data_fingerprint(frame),
                  "n_train": len(X_train)},
    )

    # Stage 5: deploy (promote to production).
    registry.promote(version)

    return PipelineResult(
        True, "deploy", "Model deployed to production.",
        metrics=report.as_dict(), version=version, deployed=True,
    )
