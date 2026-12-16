"""Generate, lock, then score matched checkpoint comparisons on CPU."""

import argparse, hashlib, json, random, sys, subprocess, time
from pathlib import Path
import numpy as np
from research.programs import column

ARCH = {"relu": [2, 16, 1], "tanh": [2, 12, 8, 1]}
VISIBLE = np.array(
    [[0.6, -0.1], [0.6, 0.1], [-0.6, -0.1], [-0.6, 0.1], [1, 0], [-1, 0]]
)
HIDDEN = np.array(
    [
        (s * x, z)
        for x in (0.15, 0.3, 0.55, 0.8, 1.1, 1.4)
        for s in (-1, 1)
        for z in (-1, 1)
    ]
)
CONTROL = np.array(
    [(s * x, z) for x in (0.35, 0.75, 1.25) for s in (-1, 1) for z in (-0.08, 0, 0.08)]
)
GOAL = HIDDEN[:, 0] > 0
ARMS = {
    "correct": ("path", "own", "labels"),
    "decoy": ("path", "other", "labels"),
    "withheld": ("path", "none", "labels"),
    "alone": ("path", "own", "none"),
    "permuted": ("path", "permute", "labels"),
    "statistics": ("summary", "summary", "labels"),
    "logit_probe": ("logit", "none", "scores"),
    "noop": ("noop", "none", "none"),
    "raw_delta": ("transfer", "none", "labels"),
    "mask": ("mask", "none", "labels"),
    "bias": ("bias", "none", "labels"),
}


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def forward(arch, weights, x):
    layers = [x]
    for w in weights[:-1]:
        a = layers[-1] @ w.T
        layers.append(np.maximum(0, a) if arch == "relu" else np.tanh(a))
    return layers, (layers[-1] @ weights[-1].T).ravel()


def train(arch, seed, sign):
    # Generator only. No part of training is reachable from the frozen programs.
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.5, 1.5, (192, 2))
    y = np.sign(x[:, 0] + sign * rng.uniform(0.65, 1.4) * x[:, 1])
    weights = [rng.normal(0, 0.45, (b, a)) for a, b in zip(ARCH[arch], ARCH[arch][1:])]
    for _ in range(180):
        h, out = forward(arch, weights, x)
        grad = (-y / (1 + np.exp(np.clip(y * out, -50, 50))))[:, None] / len(y)
        for i in reversed(range(len(weights))):
            update = grad.T @ h[i]
            if i:
                grad = (grad @ weights[i]) * (
                    (h[i] > 0) if arch == "relu" else 1 - h[i] ** 2
                )
            weights[i] -= 0.28 * update
    return weights


def serial(w):
    return [a.tolist() for a in w]


def labels(arch, w, x):
    return forward(arch, w, x)[1] >= 0


def pair(arch, index, seed):
    rng = np.random.default_rng([seed, index, len(ARCH[arch])])
    for attempt in range(200):
        seeds = rng.integers(0, 2**62, 2).tolist()
        a, b = [train(arch, s, d) for s, d in zip(seeds, (-1, 1))]
        if not all(
            np.array_equal(labels(arch, w, VISIBLE), VISIBLE[:, 0] > 0) for w in [a, b]
        ):
            continue
        if np.mean(labels(arch, a, HIDDEN) != labels(arch, b, HIDDEN)) < 0.25:
            continue
        flip = int(rng.integers(2))
        return ([a, b][:: 1 - 2 * flip], seeds[:: 1 - 2 * flip], attempt + 1)
    raise RuntimeError("no admissible pair")


def permute(w, rng):
    w = [m.copy() for m in w]
    for i in range(len(w) - 1):
        order = rng.permutation(len(w[i]))
        w[i] = w[i][order]
        w[i + 1] = w[i + 1][:, order]
    return w


class Meter:
    def __init__(self, arch, w):
        self.arch, self._w = arch, w
        self.probes = self.edits = 0

    def probe(self, mode):
        if mode == "none":
            return []
        if self.probes or mode not in ("scores", "labels"):
            raise ValueError("probe budget")
        self.probes = len(VISIBLE)
        out = forward(self.arch, self._w, VISIBLE)[1]
        return (out if mode == "scores" else out >= 0).tolist()

    def apply(self, proposal):
        if self.edits:
            raise ValueError("edit budget")
        self.edits += 1
        kind, vals = proposal
        w = [m.copy() for m in self._w]
        if kind not in ("mask", "bias", "delta", "none"):
            raise ValueError("unknown edit")
        expected = {"bias": 1, "delta": len(w[0])}.get(kind, 0)
        if len(vals) != expected or any(
            type(v) not in (float, int) or not abs(v) <= 20 for v in vals
        ):
            raise ValueError("edit incompatible")
        if kind == "delta":
            w[0][:, 1] += vals
        if kind == "mask":
            w[0][:, 1] = 0
        return w, vals[0] if kind == "bias" else 0


def lock(arch, index, seed, worker):
    checkpoints, seeds, attempts = pair(arch, index, seed)
    delta = column(serial(train(arch, 51, 1)))
    rng = np.random.default_rng([seed, index, 91])
    tasks = [(side, arm) for side in range(2) for arm in ARMS]
    rng.shuffle(tasks)
    decisions = []
    for side, arm in tasks:
        own = checkpoints[side]
        method, source, probe = ARMS[arm]
        sample = None
        if source == "own":
            sample = serial(own)
        if source == "other":
            sample = serial(checkpoints[1 - side])
        if source == "summary":
            sample = {"mean": float(own[0].mean())}
        if source == "permute":
            shuffled = permute(own, rng)
            x = np.vstack([HIDDEN, VISIBLE, CONTROL])
            np.testing.assert_allclose(
                forward(arch, own, x)[1], forward(arch, shuffled, x)[1], atol=1e-10
            )
            sample = serial(shuffled)
        meter = Meter(arch, own)
        msg = dict(
            weights=sample,
            visible=meter.probe(probe),
            method=method,
            queries=HIDDEN.tolist(),
            delta=delta if method == "transfer" else [],
        )
        start = time.perf_counter_ns()
        print(encode(msg), file=worker.stdin, flush=True)
        decision = json.loads(worker.stdout.readline())
        us = (time.perf_counter_ns() - start) // 1000
        if len(decision["predictions"]) != len(HIDDEN) or set(
            decision["predictions"]
        ) - {0, 1}:
            raise ValueError("incomplete response")
        # Permutation is a change of coordinates. Map edits back before application.
        if source == "permute":
            positions = [sample[0].index(row) for row in own[0].tolist()]
            decision["edit"][1] = [decision["edit"][1][i] for i in positions]
        decisions.append(
            dict(
                side=side,
                arm=arm,
                probes=meter.probes,
                microseconds=us,
                bytes=len(encode(msg)),
                message=sha(msg),
                **decision,
            )
        )
    return dict(
        arch=arch,
        pair=index,
        seed=seed,
        seeds=seeds,
        draws=attempts,
        fingerprints=list(map(lambda w: sha(serial(w)), checkpoints)),
        decisions=decisions,
    )


def score(record):
    arch = record["arch"]
    checkpoints, seeds, _ = pair(arch, record["pair"], record["seed"])
    if [sha(serial(w)) for w in checkpoints] != record["fingerprints"]:
        raise ValueError("checkpoint drift")
    for d in record["decisions"]:
        own = checkpoints[d["side"]]
        baseline = labels(arch, own, HIDDEN)
        meter = Meter(arch, own)
        edited, bias = meter.apply(d["edit"])
        after = forward(arch, edited, HIDDEN)[1] + bias >= 0
        protected = labels(arch, own, CONTROL)
        kept = forward(arch, edited, CONTROL)[1] + bias >= 0
        broken = baseline != GOAL
        yield dict(
            arch=arch,
            pair=record["pair"],
            side=d["side"],
            arm=d["arm"],
            accuracy=float(np.mean(baseline == d["predictions"])),
            repair=int(np.sum(broken & (after == GOAL))),
            errors=int(broken.sum()),
            new=int(np.sum(~broken & (after != GOAL))),
            retention=float(np.mean(protected == kept)),
            post=float(np.mean(after == GOAL)),
            probes=d["probes"],
            edits=meter.edits,
            microseconds=d["microseconds"],
            bytes=d["bytes"],
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=9117)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    program = Path(__file__).with_name("programs.py")
    protocol = dict(
        program=hashlib.sha256(program.read_bytes()).hexdigest(),
        driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seed=args.seed,
        pairs=args.pairs,
    )
    manifest = root / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError("different protocol")
    manifest.write_text(encode(protocol))
    with subprocess.Popen(
        [sys.executable, "-I", "-S", str(program.resolve())],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={},
    ) as worker:
        for arch in ARCH:
            for i in range(args.pairs):
                dest = root / f"{arch}-{i:03}.json"
                if dest.exists():
                    continue
                record = lock(arch, i, args.seed, worker)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(encode(record))
                tmp.replace(dest)
        worker.stdin.close()
        if worker.wait(timeout=10):
            raise RuntimeError("program failure")
    paths = [root / f"{a}-{i:03}.json" for a in ARCH for i in range(args.pairs)]
    digest = sha([sha(json.loads(p.read_text())) for p in paths])
    seal = root / "locked.sha256"
    if seal.exists() and seal.read_text().strip() != digest:
        raise ValueError("broken prediction seal")
    if not seal.exists():
        with seal.open("x") as f:
            print(digest, file=f)
    print("Locked", len(paths), "pairs", digest, flush=True)
    rows = [row for p in paths for row in score(json.loads(p.read_text()))]
    (root / "scores.jsonl").write_text("".join(encode(row) + "\n" for row in rows))
    for arch in ARCH:
        for arm in ARMS:
            sub = [r for r in rows if r["arch"] == arch and r["arm"] == arm]
            print(
                arch,
                arm,
                *[
                    round(np.mean([r[k] for r in sub]), 4)
                    for k in ("accuracy", "post", "retention")
                ],
            )


if __name__ == "__main__":
    main()
