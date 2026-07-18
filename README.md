# MLOps Pipeline

Automated train → evaluate → deploy pipeline with a quality gate, a versioned model registry, and PSI-based drift detection.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![CI](https://github.com/smafnan/mlops-pipeline/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)

## What it does

On every push, the pipeline runs **data validation → training → evaluation (quality
gate) → model registry → deploy**. A model that fails the quality gate is blocked —
nothing gets promoted, and the CI job exits non-zero.

| Stage | Module | What it does |
| --- | --- | --- |
| Validate | `validate.py` | schema, no-nulls, numeric, non-negative, class-balance checks — fails fast on bad data |
| Train | `train.py` | `StandardScaler` + `RandomForestClassifier` sklearn pipeline |
| Evaluate + gate | `evaluate.py` | accuracy / macro-F1 on a held-out split; quality gate rejects models below threshold |
| Register | `registry.py` | versions the model (`v1`, `v2`, …) with metrics, timestamp, and a data fingerprint |
| Deploy | `registry.py` | promotes a registered version to the `production` pointer |

A separate module, `monitor.py`, implements **Population Stability Index (PSI)**
drift detection between a reference and a current data sample. It is implemented
and unit-tested, but — see [Limitations](#limitations) — it is **not currently
called** by the pipeline or by CI; it is a standalone capability today, not yet
part of the triggered flow.

## Architecture

```mermaid
flowchart LR
    A[push / pull_request] --> B["pytest (15 tests)"]
    B -->|pass| C["validate<br/>schema · nulls · numeric ·<br/>non-negative · class balance"]
    C -->|bad data| X1[["FAIL — nothing deployed"]]
    C -->|ok| D["train<br/>StandardScaler + RandomForest"]
    D --> E["evaluate<br/>accuracy · macro-F1"]
    E --> F{"quality gate<br/>acc & f1 ≥ threshold?"}
    F -->|no| X2[["FAIL — nothing deployed"]]
    F -->|yes| G["register<br/>registry/vN/model.joblib + meta.json"]
    G --> H["deploy<br/>promote vN to production pointer"]

    M["monitor.py: PSI drift detection<br/>(implemented + unit-tested,<br/>NOT called from this pipeline yet)"]
    M -.standalone, not wired in.-> D
```

Note on the registry as run in CI today: each job starts from a clean checkout,
and `registry/` is gitignored and not restored from a previous run's artifact —
so in the current CI configuration every push registers and promotes `v1` from
scratch rather than accumulating version history across pushes. Run locally
against the same `registry/` directory across multiple invocations and the
versioning/audit-trail behavior works as intended (see `registry.py` and the
tests in `tests/test_pipeline.py`).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -e ".[dev]"

python run_pipeline.py                       # full pipeline -> deploys if it passes
python run_pipeline.py --min-accuracy 1.01   # force the gate to block (demo)
pytest -q                                    # 15 tests
```

Example output:

```
# normal run
Last stage: deploy   Metrics: {"accuracy": 1.0, "f1_macro": 1.0}
DEPLOYED version v1 to production.

# failing gate
Last stage: evaluate   Detail: Quality gate failed: accuracy 1.000 < 1.01
PIPELINE FAILED — nothing deployed.   (exit code 1)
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
├── registry.py   # ModelRegistry: versioned storage, index.json, production pointer
├── monitor.py    # PSI drift detection (population_stability_index, detect_drift)
└── pipeline.py   # orchestrator: validate -> train -> evaluate -> register -> deploy
run_pipeline.py    # CLI entrypoint (what CI calls); exits non-zero on any failure
.github/workflows/ci.yml   # push/PR-triggered CI: tests, then the pipeline
tests/test_pipeline.py     # 15 tests: every stage, gate pass/block, drift, end-to-end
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
- **Data fingerprinting** — each registered version stores a hash of the
  training data (`pipeline.py::_data_fingerprint`) alongside its metrics, so a
  registry entry can be traced back to the data it was trained on.

## Limitations

- **Drift monitoring isn't wired into the triggered pipeline.** `monitor.py` is
  implemented and tested in isolation but never called from `pipeline.py` or
  `ci.yml` — there's no reference-sample persistence or scheduled/triggered
  drift check yet.
- **The registry doesn't persist across CI runs as currently configured.** Every
  push starts from an empty `registry/` directory (it's gitignored, and CI
  doesn't restore a prior run's artifact), so version numbers reset to `v1`
  each time rather than accumulating a real history in the CI environment.
- **The quality gate is close to unfalsifiable on this dataset.** Wine is small
  and easily separable, so a RandomForest reaches ~1.0 accuracy/F1 routinely;
  the gate is only demonstrably shown blocking via an artificial
  `--min-accuracy 1.01` threshold, not a realistic regression.
- **Single train/test split**, not cross-validation — with ~45 held-out rows,
  reported metrics carry meaningful sampling noise run-to-run for less trivial
  data.
- **Error handling is inconsistent across stages.** Only the `validate` stage in
  `run_pipeline()` is wrapped in `try/except`; an exception in train/evaluate/
  register/deploy still fails the process (and CI) but surfaces as a raw
  traceback rather than a structured `PipelineResult`.
- **No real deploy target.** `promote()` only updates the `production` pointer
  inside the registry; a production system would still need to push the
  promoted model to an actual serving target (e.g., build/push a container, or
  call a deploy API).

## Roadmap

- Wire `detect_drift` into the actual pipeline/CI flow (persist a reference
  sample at training time; run drift checks on a schedule or before promoting a
  challenger model).
- Persist the registry across CI runs (`actions/cache`, artifact restore, or
  external storage such as S3/GCS) so versioning and the production pointer
  reflect real history.
- Wrap every pipeline stage in consistent error handling so any failure yields
  a structured `PipelineResult`.
- Add k-fold cross-validation for more robust metrics.
- Add a lint/type-check CI step (ruff + mypy).
- Integrate with a real serving/deploy target for the promoted model.

## License

MIT.
