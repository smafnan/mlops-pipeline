"""Run the full ML pipeline. This is what CI invokes on every push.

    python run_pipeline.py                 # validate->train->eval->monitor->register->deploy
    python run_pipeline.py --min-accuracy 0.999   # demonstrate the gate blocking
    python run_pipeline.py --simulate-drift       # demonstrate the drift warning

Exits non-zero if any stage fails, so CI stops and nothing is deployed. Drift is
never a failure condition — it surfaces as a warning in the output.
"""

from __future__ import annotations

import argparse
import json
import sys

from src.mlpipeline import feature_columns, load_data, run_pipeline


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--registry-dir", default="registry")
    p.add_argument("--min-accuracy", type=float, default=0.90)
    p.add_argument("--min-f1", type=float, default=0.90)
    p.add_argument("--simulate-drift", action="store_true",
                    help="Check a synthetically shifted data sample as the "
                         "'current' batch to demo the monitor stage's drift "
                         "warning (does not affect training).")
    args = p.parse_args(argv)

    current_data = None
    if args.simulate_drift:
        frame = load_data()
        feats = feature_columns(frame)
        current_data = frame[feats].copy()
        current_data[feats[0]] = current_data[feats[0]] + current_data[feats[0]].std() * 5

    print("Running pipeline: validate -> train -> evaluate -> monitor -> register -> deploy")
    result = run_pipeline(
        registry_dir=args.registry_dir,
        min_accuracy=args.min_accuracy, min_f1=args.min_f1,
        current_data=current_data,
    )

    print(f"\nLast stage: {result.stage}")
    print(f"Metrics: {json.dumps(result.metrics)}")
    print(f"Drift: {json.dumps(result.drift)}")
    print(f"Detail: {result.detail}")
    if result.succeeded:
        print(f"DEPLOYED version {result.version} to production.")
        return 0
    print("PIPELINE FAILED — nothing deployed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
