"""Fresh cohort after inspecting the complete-removal result.

Retain a smaller *positive* response to z. Scale an unknown signed nuisance path.
"""

import json, subprocess, sys, time
from pathlib import Path
import numpy as np
from research.trial import (
    ARCH,
    HIDDEN,
    Meter,
    encode,
    forward,
    pair,
    permute,
    serial,
    sha,
    train,
    labels,
)

SEED = 210044
ARMS = (
    "correct",
    "alone",
    "decoy",
    "withheld",
    "permuted",
    "sign",
    "mask",
    "raw",
    "noop",
    "interpolate",
)
TARGET = HIDDEN[:, 0] + 0.4 * HIDDEN[:, 1] > 0
KEEP = np.array(
    [
        (s * x, z)
        for x in (0.12, 0.24, 0.5, 0.95, 1.55)
        for z in (-0.9, 0.9)
        for s in (-1, 1)
    ]
)
DESIRED = KEEP[:, 0] + 0.4 * KEEP[:, 1] > 0


def create(root, n):
    program = Path(__file__).with_name("select_program.py")
    protocol = [sha(program.read_text()), sha(Path(__file__).read_text()), SEED, n]
    header = root / "protocol.json"
    if header.exists() and json.loads(header.read_text()) != protocol:
        raise ValueError("protocol drift")
    header.write_text(encode(protocol))
    with subprocess.Popen(
        [sys.executable, "-I", "-S", str(program.resolve())],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={},
    ) as worker:
        for arch in ARCH:
            ref = train(arch, 51, 1)
            raw = (-0.6 * ref[0][:, 1]).tolist()
            for index in range(n):
                dest = root / f"{arch}-{index:03}.json"
                if dest.exists():
                    continue
                checkpoints, seeds, draws = pair(arch, index, SEED)
                rng = np.random.default_rng([SEED, index, 764])
                order = [(i, a) for a in ARMS for i in range(2)]
                rng.shuffle(order)
                rows = []
                for side, arm in order:
                    target = checkpoints[side]
                    other = checkpoints[1 - side]
                    w = {
                        "correct": target,
                        "alone": target,
                        "decoy": other,
                        "permuted": permute(target, rng),
                    }.get(arm)
                    rule = (
                        "path"
                        if arm in ("correct", "alone", "decoy", "permuted", "withheld")
                        else arm
                    )
                    mode = (
                        "none"
                        if arm == "alone"
                        else "scores"
                        if arm in ("sign", "interpolate")
                        else "labels"
                    )
                    meter = Meter(arch, target)
                    msg = dict(
                        rule=rule,
                        weights=serial(w) if w else None,
                        visible=meter.probe(mode),
                        raw=raw if arm == "raw" else None,
                        queries=HIDDEN.tolist(),
                    )
                    start = time.perf_counter_ns()
                    print(encode(msg), file=worker.stdin, flush=True)
                    reply = json.loads(worker.stdout.readline())
                    us = (time.perf_counter_ns() - start) // 1000
                    rows.append(
                        dict(
                            side=side,
                            arm=arm,
                            bytes=len(encode(msg)),
                            probes=meter.probes,
                            microseconds=us,
                            message=sha(msg),
                            **reply,
                        )
                    )
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(
                    encode(
                        dict(
                            arch=arch,
                            pair=index,
                            seeds=seeds,
                            draws=draws,
                            fingerprints=[sha(serial(w)) for w in checkpoints],
                            decisions=rows,
                        )
                    )
                )
                tmp.replace(dest)
        worker.stdin.close()
        if worker.wait(timeout=10):
            raise RuntimeError("failed worker")
    paths = [root / f"{a}-{i:03}.json" for a in ARCH for i in range(n)]
    seal = root / "locked.sha256"
    lock = sha([sha(json.loads(path.read_text())) for path in paths])
    if not seal.exists():
        with seal.open("x") as f:
            print(lock, file=f)
    if seal.read_text().strip() != lock:
        raise ValueError("changed decisions")
    print("Locked", lock, flush=True)
    return paths


class SelectMeter(Meter):
    def apply(self, proposal):
        kind, values = proposal
        if kind != "scale":
            return super().apply(proposal)
        if len(values) != 1 or not abs(values[0]) <= 2:
            raise ValueError("invalid scale")
        w, _ = super().apply(["none", []])
        w[0][:, 1] *= values[0]
        return w, 0


def score(record):
    arch, index = record["arch"], record["pair"]
    weights, seeds, _ = pair(arch, index, SEED)
    if record["fingerprints"] != [sha(serial(w)) for w in weights]:
        raise ValueError("checkpoint drift")
    for d in record["decisions"]:
        own = weights[d["side"]]
        original = labels(arch, own, HIDDEN)
        already = labels(arch, own, KEEP) == DESIRED
        meter = SelectMeter(arch, own)
        edited, _ = meter.apply(d["edit"])
        after = labels(arch, edited, HIDDEN)
        if len(d["predictions"]) != len(HIDDEN):
            raise ValueError("missing responses")
        keep = labels(arch, edited, KEEP) == DESIRED
        yield dict(
            arch=arch,
            pair=index,
            arm=d["arm"],
            side=d["side"],
            accuracy=float(np.mean(original == d["predictions"])),
            post=float(np.mean(after == TARGET)),
            repair=int(np.sum((original != TARGET) & (after == TARGET))),
            errors=int(np.sum(original != TARGET)),
            new=int(np.sum((original == TARGET) & (after != TARGET))),
            retention=float(keep[already].mean()),
            protected=int(already.sum()),
            lost=int(np.sum(already & ~keep)),
            edits=meter.edits,
            probes=d["probes"],
            bytes=d["bytes"],
            microseconds=d["microseconds"],
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=32)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = create(args.out, args.pairs)
    rows = [r for path in paths for r in score(json.loads(path.read_text()))]
    (args.out / "scores.jsonl").write_text("".join(encode(r) + "\n" for r in rows))
    for arch in ARCH:
        for arm in ARMS:
            data = [r for r in rows if r["arch"] == arch and r["arm"] == arm]
            print(
                arch,
                arm,
                *[
                    round(np.mean([r[k] for r in data]), 4)
                    for k in ("accuracy", "post", "retention")
                ],
            )
