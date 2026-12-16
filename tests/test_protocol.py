import json
import subprocess
import sys

import numpy as np
import pytest

from research import selective, trial


def test_generator_and_invariant():
    for arch in trial.ARCH:
        (a, b), seeds, _ = trial.pair(arch, 0, 9117)
        assert seeds[0] != seeds[1]
        assert np.array_equal(
            trial.labels(arch, a, trial.VISIBLE), trial.labels(arch, b, trial.VISIBLE)
        )
        assert (
            np.mean(
                trial.labels(arch, a, trial.HIDDEN)
                != trial.labels(arch, b, trial.HIDDEN)
            )
            >= 0.25
        )
        perm = trial.permute(a, np.random.default_rng(5))
        np.testing.assert_allclose(
            trial.forward(arch, perm, trial.HIDDEN)[1],
            trial.forward(arch, a, trial.HIDDEN)[1],
        )


def test_decision_lock(tmp_path):
    cmd = [
        sys.executable,
        "-m",
        "research.selective",
        "--out",
        str(tmp_path),
        "--pairs",
        "1",
    ]
    subprocess.run(cmd, check=True)
    seal = tmp_path / "locked.sha256"
    old = seal.read_text()
    before = (tmp_path / "scores.jsonl").read_bytes()
    subprocess.run(cmd, check=True)
    assert old == seal.read_text()
    assert before == (tmp_path / "scores.jsonl").read_bytes()
    path = tmp_path / "relu-000.json"
    record = json.loads(path.read_text())
    record["decisions"][0]["predictions"][0] ^= 1
    path.write_text(json.dumps(record))
    attempt = subprocess.run(cmd, capture_output=True, text=True)
    assert attempt.returncode and "changed decisions" in attempt.stderr
    assert before == (tmp_path / "scores.jsonl").read_bytes()


def test_strict_scale_cap():
    meter = selective.SelectMeter("relu", trial.train("relu", 15, 1))
    with pytest.raises(ValueError):
        meter.apply(["scale", [3.0]])
    with pytest.raises(ValueError):
        meter.apply(["scale", [float("nan")]])
    meter.apply(["scale", [-0.2]])
    with pytest.raises(ValueError):
        meter.apply(["scale", [0.3]])
