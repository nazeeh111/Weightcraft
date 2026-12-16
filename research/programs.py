"""Frozen strict programs. JSON in, predictions and one proposed edit out.
No model handle, optimizer, file paths, IDs, ground truth or assignment labels.
"""

import json
import sys


def dot(row, x):
    return sum(a * b for a, b in zip(row, x, strict=True))


def column(weights):
    return [-row[1] for row in weights[0]]


def decide(record):
    visible, weights, method, queries, delta = [
        record[k] for k in ("visible", "weights", "method", "queries", "delta")
    ]
    # Null assumes the model follows the stable feature alone.
    slope = 0
    action = ["none", []]
    if method == "path" and weights:
        # Aggregate signed input-to-output paths, ignoring activation gates.
        vector = weights[-1][0]
        for matrix in reversed(weights[:-1]):
            vector = [dot(vector, c) for c in zip(*matrix)]
        slope = vector[1] / max(1e-8, abs(vector[0]))
        action = ["delta", column(weights)]
    if method == "summary":
        slope = 1 if weights["mean"] > 0 else -1
        action = ["bias", [-2 * slope]]
    if method == "logit":
        # Two observations differing only in the nuisance coordinate.
        slope = 1 if visible[1] > visible[0] else -1
        action = ["bias", [-2 * slope]]
    if method == "mask":
        action = ["mask", []]
    if method == "transfer":
        action = ["delta", delta]
    if method == "bias":
        action = ["bias", [-2]]
    predictions = [int(x + slope * z >= 0) for x, z in queries]
    return dict(predictions=predictions, edit=action)


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(decide(json.loads(line)), allow_nan=False), flush=True)
