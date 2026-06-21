# MLOps Pipeline — Automated Train → Evaluate → Deploy with CI/CD

> **AI Engineer Roadmap — Project 5.2**
> *Teaches: MLOps tooling, automation, drift detection, reproducible pipelines.*
> *Done when: a code change flows to a deployed, evaluated model without you touching anything manually.*

An automated ML pipeline that, on every push, runs **data validation → training →
evaluation (quality gate) → model registry → deploy**, plus **drift-detection
monitoring**. A bad model can't reach production because the **quality gate blocks
it** — no human in the loop required.

```bash
python -m venv .venv && source .venv/bin/activate   # Win: .\.venv\Scripts\activate
pip install -e ".[dev]"

python run_pipeline.py                       # full pipeline -> deploys if it passes
python run_pipeline.py --min-accuracy 1.01   # force the gate to block (demo)
pytest -q                                    # 15 tests
```

CI runs it automatically — see `.github/workflows/ci.yml`.

---

## The pipeline (what a push triggers)

```
 push ─▶ tests ─▶ validate ─▶ train ─▶ evaluate ─▶ [GATE] ─▶ register ─▶ deploy
                    │                      │            │
              bad data ✗            metrics          fail ✗  ── nothing deployed
```

| Stage | Module | What it does |
| --- | --- | --- |
| **Validate** | `validate.py` | schema, no-nulls, numeric, non-negative, class-balance checks — fails fast on bad data |
| **Train** | `train.py` | scaling + RandomForest pipeline |
| **Evaluate + gate** | `evaluate.py` | accuracy / macro-F1 on a held-out set; **quality gate** rejects models below threshold |
| **Register** | `registry.py` | versions the model (`v1`, `v2`, …) with metrics, timestamp, and a data fingerprint |
| **Deploy** | `registry.py` | promotes the version to the `production` pointer |
| **Monitor** | `monitor.py` | PSI drift detection between training reference and live data |

It runs end to end with one command and **fails fast** — if validation fails or
the gate rejects the model, the pipeline stops and **nothing is deployed**:

```
# normal run
Last stage: deploy   Metrics: {"accuracy": 1.0, "f1_macro": 1.0}
DEPLOYED version v1 to production.

# failing gate
Last stage: evaluate   Detail: Quality gate failed: accuracy 1.000 < 1.01
PIPELINE FAILED — nothing deployed.   (exit code 1)
```

That non-zero exit is what makes CI block the change.

## The CI/CD trigger (the "Done when")

`.github/workflows/ci.yml` wires it to GitHub: on **push**, it runs the tests,
then runs the pipeline (`validate → train → evaluate gate → register → deploy`),
and uploads the model registry as a build artifact. If the gate fails the job
fails — so **a code change flows to a deployed, evaluated model with nobody
touching anything**, and a regression is caught automatically.

## Model registry

Every gated model is versioned with an audit trail — the rollback surface a
laptop-trained model lacks:

```
registry/
├── index.json          # versions + the production pointer
├── v1/model.joblib + meta.json   (metrics, created_at, data_fingerprint)
└── v2/...
```

`ModelRegistry` exposes `register`, `promote`, `production_version`,
`load_production`, and `list_versions`.

## Drift monitoring

`monitor.detect_drift(reference, current)` computes the **Population Stability
Index** per feature (quantile-binned) and flags any feature whose distribution
shifted past the threshold (PSI > 0.25 = major drift) — an early warning to
retrain *before* accuracy visibly drops. Tested with both identical data (no
drift) and a shifted feature (drift detected).

## Layout

```
src/mlpipeline/
├── data.py       # load + split (Wine dataset, offline)
├── validate.py   # data-validation stage
├── train.py      # training stage
├── evaluate.py   # metrics + quality gate
├── registry.py   # versioned model registry + production pointer
├── monitor.py    # PSI drift detection
└── pipeline.py   # orchestrator: validate -> train -> eval -> register -> deploy
run_pipeline.py    # CLI entrypoint (what CI calls); exits non-zero on failure
.github/workflows/ci.yml   # the push-triggered CI/CD pipeline
tests/             # 15 tests (every stage + gate-block + drift + end-to-end)
```

## Notes

The Wine dataset and a fast model keep the whole pipeline reproducible and quick;
the **automation, gating, registry, and drift methodology** are what transfer to
a real project. The deploy step promotes within the registry — in production it
would push the promoted model to a serving target (e.g. build/push the Project
5.1 container or call a deploy API).

## License

MIT.
