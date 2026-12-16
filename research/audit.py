"""Regenerate all checkpoint pairs, verify commitments and replay every score."""

import hashlib
import json
from pathlib import Path

import numpy as np

from research import selective, trial


def main():
    all_ids = set()
    for name, driver, program in [
        ("blind", trial, "programs.py"),
        ("selective", selective, "select_program.py"),
    ]:
        root = Path("results") / name
        header = json.loads((root / "protocol.json").read_text())
        src = Path(driver.__file__)
        reader = src.with_name(program)
        if driver is trial:
            assert header == dict(
                pairs=32,
                seed=9117,
                program=hashlib.sha256(reader.read_bytes()).hexdigest(),
                driver=hashlib.sha256(src.read_bytes()).hexdigest(),
            )
        else:
            assert header == [
                trial.sha(reader.read_text()),
                trial.sha(src.read_text()),
                selective.SEED,
                32,
            ]
        paths = [root / f"{arch}-{i:03}.json" for arch in trial.ARCH for i in range(32)]
        rows = [json.loads(path.read_text()) for path in paths]
        assert (
            trial.sha([trial.sha(r) for r in rows])
            == (root / "locked.sha256").read_text().strip()
        )
        scored = []
        for record in rows:
            arch = record["arch"]
            fresh = list(driver.score(record))
            scored.extend(fresh)
            for f in record["fingerprints"]:
                assert f not in all_ids
                all_ids.add(f)
            for side in range(2):
                actions = {
                    r["arm"]: r for r in record["decisions"] if r["side"] == side
                }
                assert set(actions) == set(driver.ARMS)
                assert actions["decoy"]["message"] == next(
                    r["message"]
                    for r in record["decisions"]
                    if r["side"] != side and r["arm"] == "correct"
                )
                assert (
                    actions["alone"]["predictions"]
                    == actions["correct"]["predictions"]
                    == actions["permuted"]["predictions"]
                )
                if driver is trial:
                    w = trial.train(arch, record["seeds"][side], -1)
                    # Bind the generator's hidden random direction by digest.
                    if trial.sha(trial.serial(w)) != record["fingerprints"][side]:
                        w = trial.train(arch, record["seeds"][side], 1)
                    assert trial.sha(trial.serial(w)) == record["fingerprints"][side]
                    one = trial.Meter(arch, w).apply(actions["correct"]["edit"])[0]
                    two = trial.Meter(arch, w).apply(actions["mask"]["edit"])[0]
                    assert all(np.array_equal(a, b) for a, b in zip(one, two))
                else:
                    np.testing.assert_allclose(
                        actions["correct"]["edit"][1],
                        actions["permuted"]["edit"][1],
                        atol=1e-12,
                    )
        assert scored == [
            json.loads(line)
            for line in (root / "scores.jsonl").read_text().splitlines()
        ]
        print(name, len(rows), "pairs,", len(scored), "decisions verified", flush=True)
    print(len(all_ids), "distinct checkpoints")


if __name__ == "__main__":
    main()
