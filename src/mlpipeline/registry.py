"""A minimal model registry.

Every model that passes the gate is registered with a new version and its
metadata (metrics, timestamp, data fingerprint). A ``production`` pointer records
which version is currently deployed. This is the audit trail and rollback surface
that "a model on someone's laptop" lacks.

Layout on disk:
    registry/
      index.json                 # list of versions + the production pointer
      reference_sample.csv       # latest training-feature snapshot (drift baseline)
      v1/model.joblib + meta.json
      v2/...
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd


class ModelRegistry:
    REFERENCE_FILENAME = "reference_sample.csv"

    def __init__(self, root: str | Path = "registry") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        if not self.index_path.exists():
            self._write_index({"versions": [], "production": None})

    # --- index helpers ------------------------------------------------- #
    def _read_index(self) -> dict:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _write_index(self, index: dict) -> None:
        self.index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")

    # --- operations ---------------------------------------------------- #
    def register(self, model, metrics: dict, metadata: dict | None = None) -> str:
        """Persist a model under a fresh version and record its metadata."""
        index = self._read_index()
        version = f"v{len(index['versions']) + 1}"
        vdir = self.root / version
        vdir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, vdir / "model.joblib")

        record = {
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
            "metadata": metadata or {},
        }
        (vdir / "meta.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        index["versions"].append(record)
        self._write_index(index)
        return version

    def promote(self, version: str) -> None:
        """Mark ``version`` as the production model (the 'deploy' action)."""
        index = self._read_index()
        if version not in [v["version"] for v in index["versions"]]:
            raise KeyError(f"Unknown version '{version}'.")
        index["production"] = version
        self._write_index(index)

    def production_version(self) -> str | None:
        return self._read_index()["production"]

    def load_production(self):
        version = self.production_version()
        if version is None:
            return None
        return joblib.load(self.root / version / "model.joblib")

    def list_versions(self) -> list[dict]:
        return self._read_index()["versions"]

    # --- drift-monitoring reference snapshot ---------------------------- #
    def save_reference_sample(self, frame: pd.DataFrame) -> None:
        """Persist a feature snapshot to serve as the drift-reference baseline
        for the next pipeline run's monitor stage."""
        frame.to_csv(self.root / self.REFERENCE_FILENAME, index=False)

    def load_reference_sample(self) -> pd.DataFrame | None:
        """Load the reference snapshot saved by a previous run, or ``None`` if
        this is the first run and no baseline has been established yet."""
        path = self.root / self.REFERENCE_FILENAME
        if not path.exists():
            return None
        return pd.read_csv(path)
