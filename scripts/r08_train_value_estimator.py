"""R-08 part 2: train and freeze the CNN value estimator.

Trains the one declared configuration in ``narcade.value_estimator``
on train-namespace trajectories only (fit indices 0-1199, internal
holdout 1200-1399 for reporting), then writes the frozen checkpoint
and its manifest. The manifest validator fails closed on anything
that is not frozen, predicts a different quantity, or trained
outside the train namespace, so the artifacts this script writes are
the only estimator the ablation can report.

Freezing means freezing: the script refuses to overwrite an existing
checkpoint or manifest. A retrain is a new study decision, not a
rerun, and it must not silently replace the estimator held-out
episodes were read against.

Usage:
    PYTHONPATH=src:. python scripts/r08_train_value_estimator.py
Writes runs/r08_value_estimator_weights.json and
runs/r08_value_estimator_manifest.json and prints the metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from narcade.value_estimator import (
    build_value_manifest,
    export_value_checkpoint,
    train_value_estimator,
)

RUNS = os.path.join(_HERE, "..", "runs")
WEIGHTS = os.path.join(RUNS, "r08_value_estimator_weights.json")
MANIFEST = os.path.join(RUNS, "r08_value_estimator_manifest.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=WEIGHTS)
    parser.add_argument("--manifest", default=MANIFEST)
    args = parser.parse_args(argv)
    for path in (args.weights, args.manifest):
        if os.path.exists(path):
            print(f"refusing to overwrite frozen artifact {path}",
                  file=sys.stderr)
            return 1
    net, record = train_value_estimator()
    checkpoint = export_value_checkpoint(net)
    manifest = build_value_manifest(checkpoint, record)
    with open(args.weights, "w", encoding="utf-8") as handle:
        json.dump(checkpoint, handle, indent=2)
        handle.write("\n")
    with open(args.manifest, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    holdout = record["internal_holdout"]
    print(
        f"value estimator frozen: {record['fit']['samples']} training "
        f"samples from {record['fit']['count']} train episodes, "
        f"internal holdout MSE {holdout['mse']:.4f} "
        f"(mean predictor {holdout['mean_predictor_mse']:.4f}), "
        f"MAE {holdout['mae']:.4f} discounted food"
    )
    print(f"checkpoint sha256 {checkpoint['weights_sha256']}")
    print(f"training data sha256 {record['training_data_sha256']}")
    print(f"wrote {args.weights} and {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
