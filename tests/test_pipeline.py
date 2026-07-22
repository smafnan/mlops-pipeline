"""Tests for every pipeline stage and the end-to-end automation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlpipeline import (
    DataValidationError,
    ModelRegistry,
    detect_drift,
    evaluate,
    load_data,
    quality_gate,
    run_pipeline,
    split,
    train,
    validate,
)
from mlpipeline.data import TARGET, feature_columns


@pytest.fixture(scope="module")
def frame():
    return load_data()


# --- validation ------------------------------------------------------------ #

def test_valid_data_passes(frame):
    report = validate(frame, expected_features=feature_columns(frame))
    assert report.passed
    assert report.n_rows == len(frame)


def test_nulls_rejected(frame):
    bad = frame.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(DataValidationError):
        validate(bad)


def test_schema_mismatch_rejected(frame):
    bad = frame.drop(columns=[frame.columns[0]])
    with pytest.raises(DataValidationError):
        validate(bad, expected_features=feature_columns(frame))


def test_negative_values_rejected(frame):
    bad = frame.copy()
    bad.iloc[0, 0] = -1.0
    with pytest.raises(DataValidationError):
        validate(bad)


def test_rare_class_rejected(frame):
    # Down-sample class 2 to a handful of rows so it falls below the 5% floor.
    keep = pd.concat([frame[frame[TARGET] != 2], frame[frame[TARGET] == 2].head(2)])
    with pytest.raises(DataValidationError):
        validate(keep)


# --- train + evaluate + gate ----------------------------------------------- #

def test_train_and_evaluate(frame):
    X_tr, X_te, y_tr, y_te = split(frame)
    model = train(X_tr, y_tr)
    report = evaluate(model, X_te, y_te)
    assert 0.0 <= report.accuracy <= 1.0
    assert report.n_test == len(y_te)


def test_quality_gate_passes_good_model(frame):
    X_tr, X_te, y_tr, y_te = split(frame)
    report = evaluate(train(X_tr, y_tr), X_te, y_te)
    assert quality_gate(report, min_accuracy=0.9, min_f1=0.9).passed


def test_quality_gate_blocks_when_threshold_unreachable(frame):
    X_tr, X_te, y_tr, y_te = split(frame)
    report = evaluate(train(X_tr, y_tr), X_te, y_te)
    # The Wine model is very strong, so use an impossible threshold (>1.0) to
    # prove the gate mechanism rejects a model that falls short.
    gate = quality_gate(report, min_accuracy=1.01, min_f1=1.01)
    assert not gate.passed and gate.reasons


# --- registry -------------------------------------------------------------- #

def test_registry_register_and_promote(tmp_path, frame):
    reg = ModelRegistry(tmp_path / "registry")
    X_tr, _, y_tr, _ = split(frame)
    model = train(X_tr, y_tr)
    v1 = reg.register(model, metrics={"accuracy": 0.97})
    assert v1 == "v1"
    assert reg.production_version() is None     # not deployed until promoted
    reg.promote(v1)
    assert reg.production_version() == "v1"
    assert reg.load_production() is not None


def test_registry_versions_increment(tmp_path, frame):
    reg = ModelRegistry(tmp_path / "registry")
    X_tr, _, y_tr, _ = split(frame)
    m = train(X_tr, y_tr)
    assert reg.register(m, {"accuracy": 0.9}) == "v1"
    assert reg.register(m, {"accuracy": 0.95}) == "v2"
    assert len(reg.list_versions()) == 2


def test_registry_accumulates_across_new_instances(tmp_path, frame):
    """Simulates what CI's artifact restore/upload round-trip relies on: a
    fresh ModelRegistry pointed at a directory restored from a previous run
    must continue the version sequence, not reset to v1."""
    reg_dir = tmp_path / "registry"
    X_tr, _, y_tr, _ = split(frame)
    m = train(X_tr, y_tr)

    first_run = ModelRegistry(reg_dir)
    assert first_run.register(m, {"accuracy": 0.9}) == "v1"

    # "Next CI run": a brand-new instance over the same restored directory.
    second_run = ModelRegistry(reg_dir)
    assert second_run.register(m, {"accuracy": 0.95}) == "v2"

    third_run = ModelRegistry(reg_dir)
    assert third_run.register(m, {"accuracy": 0.93}) == "v3"
    assert len(third_run.list_versions()) == 3


# --- drift monitoring ------------------------------------------------------ #

def test_no_drift_on_identical_data(frame):
    feats = feature_columns(frame)
    ref = frame[feats]
    report = detect_drift(ref, ref.copy())
    assert not report.drift_detected


def test_drift_detected_on_shifted_data(frame):
    feats = feature_columns(frame)
    ref = frame[feats]
    shifted = ref.copy()
    # Shift one feature far beyond its range -> large PSI.
    shifted[feats[0]] = shifted[feats[0]] + shifted[feats[0]].std() * 5
    report = detect_drift(ref, shifted)
    assert report.drift_detected
    assert feats[0] in report.drifted_features


# --- end-to-end ------------------------------------------------------------ #

def test_pipeline_deploys_good_model(tmp_path):
    result = run_pipeline(registry_dir=tmp_path / "registry")
    assert result.succeeded and result.deployed
    assert result.stage == "deploy" and result.version == "v1"
    assert result.metrics["accuracy"] >= 0.9
    # The registry actually has a production model now.
    assert ModelRegistry(tmp_path / "registry").production_version() == "v1"


def test_pipeline_blocks_deploy_when_gate_fails(tmp_path):
    result = run_pipeline(registry_dir=tmp_path / "registry",
                          min_accuracy=1.01, min_f1=1.01)
    assert not result.succeeded and not result.deployed
    assert result.stage == "evaluate"
    # Nothing was promoted to production.
    assert ModelRegistry(tmp_path / "registry").production_version() is None


def test_pipeline_blocks_on_bad_data(tmp_path):
    bad = load_data()
    bad.iloc[0, 0] = np.nan
    result = run_pipeline(bad, registry_dir=tmp_path / "registry")
    assert not result.succeeded and result.stage == "validate"


# --- pipeline + monitor integration ----------------------------------------- #

def test_pipeline_monitor_establishes_baseline_on_first_run(tmp_path, frame):
    reg_dir = tmp_path / "registry"
    result = run_pipeline(frame, registry_dir=reg_dir)
    assert result.succeeded
    # No prior reference on a fresh registry -> not checked, but a baseline is
    # written for the next run to compare against.
    assert result.drift["checked"] is False
    assert (reg_dir / "reference_sample.csv").exists()


def test_pipeline_monitor_reports_no_drift_on_stable_data(tmp_path, frame):
    reg_dir = tmp_path / "registry"
    run_pipeline(frame, registry_dir=reg_dir)            # establishes the baseline
    result = run_pipeline(frame, registry_dir=reg_dir)    # same data again
    assert result.succeeded
    assert result.drift["checked"] is True
    assert result.drift["drift_detected"] is False


def test_pipeline_monitor_reports_drift_on_shifted_current_data(tmp_path, frame):
    reg_dir = tmp_path / "registry"
    run_pipeline(frame, registry_dir=reg_dir)  # establishes the baseline

    feats = feature_columns(frame)
    shifted = frame[feats].copy()
    shifted[feats[0]] = shifted[feats[0]] + shifted[feats[0]].std() * 5

    result = run_pipeline(frame, registry_dir=reg_dir, current_data=shifted)
    # Drift is a structured warning, not a gate -> the pipeline still deploys.
    assert result.succeeded and result.deployed
    assert result.drift["checked"] is True
    assert result.drift["drift_detected"] is True
    assert feats[0] in result.drift["drifted_features"]
