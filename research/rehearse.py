"""Replay selective repair from a blinded result through the public PyTorch SDK."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from research import selective, trial
from weightcraft import Session, digest, load_safe


def model_from(arch, matrices):
    blocks = []
    for index, w in enumerate(matrices):
        if index:
            blocks.append(nn.ReLU() if arch == "relu" else nn.Tanh())
        t = torch.from_numpy(w.copy())
        if index == len(matrices) - 1:
            t = torch.cat([-t, t], 0)
        layer = nn.Linear(t.size(1), t.size(0), bias=False, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.copy_(t)
        blocks.append(layer)
    return nn.Sequential(*blocks)


def rehearse(source, out):
    record = json.loads(source.read_text())
    arch = record["arch"]
    weights, seeds, _ = trial.pair(arch, record["pair"], selective.SEED)
    if record["fingerprints"] != [trial.sha(trial.serial(w)) for w in weights]:
        raise RuntimeError("regenerated checkpoint drift")
    model = model_from(arch, weights[0])
    session = Session(model)
    base = session.revision
    desired = selective.TARGET.astype(int).tolist()
    inputs = trial.HIDDEN.tolist()
    before = [session.probe(x) for x in inputs]
    retain = [
        x
        for x, y in zip(selective.KEEP.tolist(), selective.DESIRED)
        if session.probe(x) == y
    ]
    targets = list(zip(inputs, desired))
    stats = {}
    for arm in ("decoy", "correct"):
        d = next(d for d in record["decisions"] if d["side"] == 0 and d["arm"] == arm)
        kind, values = d["edit"]
        if kind != "scale":
            raise ValueError("this checkpoint abstained")
        program = [
            dict(name="0.weight", op="scale", index=[i, 1], value=values[0])
            for i in range(len(weights[0][0]))
        ]
        verdict = session.apply(program, base=base, targets=targets, retain=retain)
        stats[arm] = verdict
        if arm == "decoy":
            assert verdict["status"] == "abstain" and session.revision == base
        else:
            assert (
                verdict["status"] == "applied"
                and [session.probe(x) for x in inputs] == desired
            )
            out.mkdir(parents=True, exist_ok=True)
            path = out / (arch + ".safetensors")
            session.export(path)
            assert digest(load_safe(model, path)) == session.revision
            assert (
                session.rollback() == base
                and [session.probe(x) for x in inputs] == before
            )
    print(
        json.dumps(
            dict(
                architecture=arch,
                initial_errors=sum(a != b for a, b in zip(before, desired)),
                protected=len(retain),
                rollback=base,
                **stats,
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("results/selective"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    for arch in trial.ARCH:
        rehearse(args.source / f"{arch}-000.json", args.out)
