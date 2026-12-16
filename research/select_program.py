"""Frozen response rules. No inputs other than the current message."""

import json
import sys


def decide(rule, weights, visible, raw, queries):
    slope = 0
    action = ["none", []]
    if weights:
        vector = weights[-1][0]
        for matrix in reversed(weights[:-1]):
            vector = [sum(a * b for a, b in zip(vector, col)) for col in zip(*matrix)]
        slope = vector[1] / max(abs(vector[0]), 1e-6)
    elif rule == "sign":
        slope = 1 if visible[1] > visible[0] else -1
    elif rule == "interpolate":
        # Non-strict reference only. Fit an origin-constrained affine score by interpolation.
        slope = 6 * (visible[1] - visible[0]) / max(1e-6, visible[1] + visible[0])
    if abs(slope) >= 0.2:
        action = ["scale", [0.4 / slope]]
    if rule == "mask":
        action = ["mask", []]
    if rule == "raw":
        action = ["delta", raw]
    return dict(predictions=[int(x + slope * z >= 0) for x, z in queries], edit=action)


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(decide(**json.loads(line)), allow_nan=False), flush=True)
