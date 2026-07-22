"""Tests for run_pipeline.py, the CLI entry point CI invokes (previously
untested). Runs the real (small, offline, sklearn-bundled) Wine pipeline —
no network access or model download involved, so this stays fast."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "run_pipeline.py"


def test_cli_default_run_deploys(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--registry-dir", str(tmp_path / "registry")],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert result.returncode == 0
    assert "DEPLOYED version v1 to production." in result.stdout


def test_cli_gate_failure_exits_nonzero(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT),
         "--registry-dir", str(tmp_path / "registry"),
         "--min-accuracy", "1.01", "--min-f1", "1.01"],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert result.returncode == 1
    assert "PIPELINE FAILED" in result.stderr


def test_cli_simulate_drift_flag(tmp_path):
    registry_dir = tmp_path / "registry"
    # First run establishes the drift-reference baseline.
    subprocess.run(
        [sys.executable, str(SCRIPT), "--registry-dir", str(registry_dir)],
        capture_output=True, text=True, cwd=tmp_path, check=True,
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--registry-dir", str(registry_dir),
         "--simulate-drift"],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert result.returncode == 0
    assert '"drift_detected": true' in result.stdout


def test_cli_runs_from_an_arbitrary_working_directory(tmp_path):
    """Regression test: run_pipeline.py must import the installed
    ``mlpipeline`` package (not a ``src.mlpipeline`` path relative to the
    repo), so it works when invoked from anywhere, not just the repo root."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--registry-dir", str(tmp_path / "registry")],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert result.returncode == 0
    assert "ModuleNotFoundError" not in result.stderr
