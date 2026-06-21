"""mlpipeline - an automated train/eval/deploy pipeline with registry + monitoring."""

from .data import load_data, split, feature_columns
from .validate import validate, ValidationReport, DataValidationError
from .train import train, build_model
from .evaluate import evaluate, quality_gate, EvalReport, GateResult
from .registry import ModelRegistry
from .monitor import detect_drift, population_stability_index, DriftReport
from .pipeline import run_pipeline, PipelineResult

__all__ = [
    "load_data", "split", "feature_columns",
    "validate", "ValidationReport", "DataValidationError",
    "train", "build_model",
    "evaluate", "quality_gate", "EvalReport", "GateResult",
    "ModelRegistry",
    "detect_drift", "population_stability_index", "DriftReport",
    "run_pipeline", "PipelineResult",
]
__version__ = "1.0.0"
