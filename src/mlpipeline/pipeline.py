"""The pipeline orchestrator: validate -> train -> evaluate(gate) -> monitor(drift)
-> register -> deploy.

This is the automation a push triggers. It fails fast: if validation fails or the
quality gate rejects the model, the pipeline stops and **nothing is deployed** —
which is exactly how a bad change is prevented from reaching production without a
human in the loop. The monitor stage is the exception to "fail fast": drift is
surfaced as a structured warning (``PipelineResult.drift``), never a failure —
it's a signal about the data, not a verdict on this model's quality.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .data import feature_columns, load_data, split
from .evaluate import evaluate, quality_gate
from .monitor import detect_drift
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
    drift: dict = field(default_factory=dict)


def _data_fingerprint(frame: pd.DataFrame) -> str:
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    ).hexdigest()[:12]


def _run_monitor_stage(
    registry: ModelRegistry,
    feats: list[str],
    frame: pd.DataFrame,
    current_data: pd.DataFrame | None,
) -> dict:
    """Stage 4: drift check (non-gating).

    The reference distribution is a snapshot of the full feature set, taken
    the previous time the pipeline ran and persisted to the registry
    (``registry/reference_sample.csv``). ``current`` defaults to this run's own
    feature data (so an unchanged dataset compares cleanly as "no drift", the
    same methodology the PSI unit tests use); callers can pass ``current_data``
    explicitly to check an arbitrary live batch against the stored reference
    instead (``run_pipeline.py --simulate-drift`` does this for a demo).

    Drift never blocks the pipeline — it's surfaced as a structured warning in
    the result so a human (or a follow-up automation) can decide to retrain.
    """
    reference = registry.load_reference_sample()
    current = current_data if current_data is not None else frame[feats]

    if reference is None:
        drift_info = {
            "checked": False,
            "note": "no reference snapshot yet; this run establishes the baseline",
        }
    else:
        common = [c for c in feats if c in reference.columns and c in current.columns]
        report = detect_drift(reference[common], current[common])
        drift_info = {"checked": True, **report.as_dict()}
        if report.drift_detected:
            print(f"[monitor] WARNING: drift detected in features: "
                  f"{report.drifted_features}")

    # Persist this run's snapshot as the reference for the *next* run.
    registry.save_reference_sample(frame[feats])
    return drift_info


def run_pipeline(
    frame: pd.DataFrame | None = None,
    *,
    registry_dir: str | Path = "registry",
    min_accuracy: float = 0.90,
    min_f1: float = 0.90,
    current_data: pd.DataFrame | None = None,
) -> PipelineResult:
    """Run the full pipeline end to end. Returns a structured result."""
    frame = load_data() if frame is None else frame

    # Stage 1: validate.
    try:
        validate(frame, expected_features=feature_columns(load_data()))
    except Exception as exc:
        return PipelineResult(False, "validate", str(exc))

    # Stage 2: train.
    try:
        X_train, X_test, y_train, y_test = split(frame)
        model = train(X_train, y_train)
    except Exception as exc:
        return PipelineResult(False, "train", str(exc))

    # Stage 3: evaluate + gate.
    try:
        report = evaluate(model, X_test, y_test)
        gate = quality_gate(report, min_accuracy=min_accuracy, min_f1=min_f1)
    except Exception as exc:
        return PipelineResult(False, "evaluate", str(exc))
    if not gate.passed:
        return PipelineResult(False, "evaluate",
                              "Quality gate failed: " + "; ".join(gate.reasons),
                              metrics=report.as_dict())

    registry = ModelRegistry(registry_dir)

    # Stage 4: monitor (drift check against the training-time reference snapshot).
    try:
        drift_info = _run_monitor_stage(
            registry, feature_columns(frame), frame, current_data
        )
    except Exception as exc:
        drift_info = {"checked": False, "error": str(exc)}

    # Stage 5: register.
    try:
        version = registry.register(
            model, metrics=report.as_dict(),
            metadata={"data_fingerprint": _data_fingerprint(frame),
                      "n_train": len(X_train)},
        )
    except Exception as exc:
        return PipelineResult(False, "register", str(exc),
                              metrics=report.as_dict(), drift=drift_info)

    # Stage 6: deploy (promote to production).
    try:
        registry.promote(version)
    except Exception as exc:
        return PipelineResult(False, "deploy", str(exc),
                              metrics=report.as_dict(), version=version,
                              drift=drift_info)

    return PipelineResult(
        True, "deploy", "Model deployed to production.",
        metrics=report.as_dict(), version=version, deployed=True,
        drift=drift_info,
    )
