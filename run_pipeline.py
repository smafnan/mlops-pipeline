"""Run the full ML pipeline. This is what CI invokes on every push.

    python run_pipeline.py                 # validate->train->eval->register->deploy
    python run_pipeline.py --min-accuracy 0.999   # demonstrate the gate blocking

Exits non-zero if any stage fails, so CI stops and nothing is deployed.
"""

from __future__ import annotations

import argparse
import json
import sys

from src.mlpipeline import run_pipeline


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--registry-dir", default="registry")
    p.add_argument("--min-accuracy", type=float, default=0.90)
    p.add_argument("--min-f1", type=float, default=0.90)
    args = p.parse_args(argv)

    print("Running pipeline: validate -> train -> evaluate -> register -> deploy")
    result = run_pipeline(
        registry_dir=args.registry_dir,
        min_accuracy=args.min_accuracy, min_f1=args.min_f1,
    )

    print(f"\nLast stage: {result.stage}")
    print(f"Metrics: {json.dumps(result.metrics)}")
    print(f"Detail: {result.detail}")
    if result.succeeded:
        print(f"DEPLOYED version {result.version} to production.")
        return 0
    print("PIPELINE FAILED — nothing deployed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
