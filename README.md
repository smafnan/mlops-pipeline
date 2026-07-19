# MLOps Pipeline

Automated train → evaluate → deploy pipeline with a quality gate, a versioned model registry, and PSI-based drift detection.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![CI](https://github.com/smafnan/mlops-pipeline/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)

## What it does

On every push, the pipeline runs **data validation → training → evaluation (quality
gate) → drift monitoring → model registry → deploy**. A model that fails the
quality gate is blocked — nothing gets promoted, and the CI job exits non-zero.
Drift, by contrast, never blocks: it's a structured warning in the pipeline output.

| Stage | Module | What it does |
| --- | --- | --- |
| Validate | `validate.py` | schema, no-nulls, numeric, non-negative, class-balance checks — fails fast on bad data |
| Train | `train.py` | `StandardScaler` + `RandomForestClassifier` sklearn pipeline |
| Evaluate + gate | `evaluate.py` | accuracy / macro-F1 on a held-out split; quality gate rejects models below threshold |
| Monitor | `monitor.py` | PSI drift check of the current data against a stored training-time reference snapshot; reports drift, never blocks |
| Register | `registry.py` | versions the model (`v1`, `v2`, …) with metrics, timestamp, and a data fingerprint |
| Deploy | `registry.py` | promotes a registered version to the `production` pointer |

`monitor.py` implements **Population Stability Index (PSI)** drift detection
between a reference and a current data sample, and it's called directly from
`run_pipeline()` as Stage 4 (see `pipeline.py::_run_monitor_stage`). The
reference is a snapshot of the training features (`registry/reference_sample.csv`)
written by the *previous* run; the first run on a fresh registry has no
reference yet, so it just establishes the baseline (`drift.checked == False`).
Callers can also pass an explicit `current_data` sample (and
`run_pipeline.py --simulate-drift` does, for a demo) to check a specific batch
against the baseline. See [Limitations](#limitations) for the CI-specific
caveat: since `registry/` isn't persisted across CI runs, every CI run currently
starts from a fresh baseline rather than comparing against a truly prior run.

## Architecture

```mermaid
flowchart LR
    A[push / pull_request] --> B["pytest (20+ tests)"]
    B -->|pass| C["validate<br/>schema · nulls · numeric ·<br/>non-negative · class balance"]
    C -->|bad data| X1[["FAIL — nothing deployed"]]
    C -->|ok| D["train<br/>StandardScaler + RandomForest"]
    D --> E["evaluate<br/>accuracy · macro-F1"]
    E --> F{"quality gate<br/>acc & f1 ≥ threshold?"}
    F -->|no| X2[["FAIL — nothing deployed"]]
    F -->|yes| M["monitor<br/>PSI drift vs. reference_sample.csv"]
    M -->|drift or not, non-blocking| G["register<br/>registry/vN/model.joblib + meta.json"]
    G --> H["deploy<br/>promote vN to production pointer"]
    R[("reference_sample.csv<br/>(this run's training features)")]
    M -.reads prior baseline / writes new one.-> R
```

Note on the registry as run in CI today: each job starts from a clean checkout,
and `registry/` is gitignored and not restored from a previous run's artifact —
so in the current CI configuration every push registers and promotes `v1` from
scratch rather than accumulating version history across pushes. This also means
the monitor stage's reference snapshot (`registry/reference_sample.csv`) starts
fresh every CI run, so CI always reports `drift.checked == False` (baseline
established) rather than a comparison against a genuinely prior push. Run
locally against the same `registry/` directory across multiple invocations and
both the versioning/audit-trail behavior and the drift comparison work as
intended (see `registry.py`, `pipeline.py`, and the tests in
`tests/test_pipeline.py`).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -e ".[dev]"

python run_pipeline.py                       # full pipeline -> deploys if it passes
python run_pipeline.py --min-accuracy 1.01   # force the gate to block (demo)
python run_pipeline.py --simulate-drift      # force the monitor stage to warn (demo)
pytest -q                                    # 18 tests
```

Example output:

```
# normal run
Last stage: deploy   Metrics: {"accuracy": 1.0, "f1_macro": 1.0}
Drift: {"checked": false, "note": "no reference snapshot yet; this run establishes the baseline"}
DEPLOYED version v1 to production.

# failing gate
Last stage: evaluate   Detail: Quality gate failed: accuracy 1.000 < 1.01
PIPELINE FAILED — nothing deployed.   (exit code 1)

# --simulate-drift, once a baseline exists (drift warns; still deploys)
Drift: {"checked": true, "drift_detected": true, "drifted_features": ["alcohol"], ...}
DEPLOYED version v2 to production.
```

CI (`.github/workflows/ci.yml`) runs the same two commands (`pytest -q`, then
`python run_pipeline.py --min-accuracy 0.90 --min-f1 0.90`) on every push and
pull request to `main`, and uploads `registry/` as a build artifact when the
pipeline succeeds.

## Project structure

```
src/mlpipeline/
├── data.py       # load + stratified split (Wine dataset, offline, sklearn built-in)
├── validate.py   # data-validation stage; raises DataValidationError on failure
├── train.py      # builds and fits the StandardScaler + RandomForest pipeline
├── evaluate.py   # accuracy/macro-F1 metrics + the quality_gate() threshold check
├── monitor.py    # PSI drift detection (population_stability_index, detect_drift)
├── registry.py   # ModelRegistry: versioned storage, index.json, production pointer,
│                 # and the reference_sample.csv drift baseline
└── pipeline.py   # orchestrator: validate -> train -> evaluate -> monitor -> register -> deploy
run_pipeline.py    # CLI entrypoint (what CI calls); exits non-zero on any failure
.github/workflows/ci.yml   # push/PR-triggered CI: tests, then the pipeline
tests/test_pipeline.py     # 18 tests: every stage, gate pass/block, drift (unit + pipeline), end-to-end
```

## Key design decisions

- **Wine dataset, bundled with scikit-learn** — keeps the whole pipeline offline,
  fast, and reproducible, at the cost of the quality gate being nearly
  unfalsifiable in practice (see Limitations).
- **Scaling and classification as a single sklearn `Pipeline`** — `StandardScaler`
  is fit only on the training split, so there's no train/test leakage through
  feature scaling.
- **Structured results over exceptions** — `PipelineResult`, `EvalReport`,
  `GateResult`, `ValidationReport`, and `DriftReport` are all dataclasses, so
  callers (and CI logs) get a clear `stage` / `detail` / `metrics` contract
  instead of parsing stack traces.
- **Fail-fast, non-zero exit on any failure** — this is what lets CI actually
  block a bad change from being promoted, with no human in the loop.
- **PSI for drift** — a standard, interpretable metric (quantile-binned, with the
  usual <0.1 / 0.1–0.25 / >0.25 no-shift / moderate / major-drift thresholds)
  rather than a bespoke statistic.
- **Drift warns, it doesn't gate.** Unlike the quality gate, `detect_drift`'s
  result never blocks registration/deploy — it's population-level data
  monitoring, not a model-quality check, so it's surfaced as a structured
  warning (`PipelineResult.drift`) for a human or a follow-up automation to act
  on, not treated as a hard failure condition.
- **Data fingerprinting** — each registered version stores a hash of the
  training data (`pipeline.py::_data_fingerprint`) alongside its metrics, so a
  registry entry can be traced back to the data it was trained on.

## Limitations

- **The registry doesn't persist across CI runs as currently configured.** Every
  push starts from an empty `registry/` directory (it's gitignored, and CI
  doesn't restore a prior run's artifact), so version numbers reset to `v1`
  each time rather than accumulating a real history in the CI environment. This
  also means the monitor stage's reference snapshot resets every CI run (see
  the note under Architecture above) — each CI run establishes a fresh baseline
  rather than comparing against a genuinely prior push.
- **The quality gate is close to unfalsifiable on this dataset.** Wine is small
  and easily separable, so a RandomForest reaches ~1.0 accuracy/F1 routinely;
  the gate is only demonstrably shown blocking via an artificial
  `--min-accuracy 1.01` threshold, not a realistic regression.
- **Single train/test split**, not cross-validation — with ~45 held-out rows,
  reported metrics carry meaningful sampling noise run-to-run for less trivial
  data.
- **No real deploy target.** `promote()` only updates the `production` pointer
  inside the registry; a production system would still need to push the
  promoted model to an actual serving target (e.g., build/push a container, or
  call a deploy API).

## Roadmap

- Persist the registry (and the drift reference snapshot) across CI runs
  (`actions/cache`, artifact restore, or external storage such as S3/GCS) so
  versioning, the production pointer, and drift comparisons reflect real
  history instead of resetting every push.
- Run the monitor stage against a genuinely independent "live" data source
  (rather than this run's own held-out split) once one exists, and consider a
  scheduled (non-push-triggered) drift check for a deployed model between
  training events.
- Add k-fold cross-validation for more robust metrics.
- Add a lint/type-check CI step (ruff + mypy).
- Integrate with a real serving/deploy target for the promoted model.

## License

MIT.
