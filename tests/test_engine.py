import json
from pathlib import Path

import pytest
import torch

import weightcraft as wc
from research.trial import Meter, train
from weightcraft.cli import local, run

job = json.loads(Path("examples/repair.json").read_text())


def session():
    return wc.Session(wc.synthesize(job["layers"]))


def test_compose():
    s = session()
    original = s.revision
    assert s.apply(**job["steps"][0], base=original)["status"] == "applied"
    revision = s.revision
    assert s.probe([1, 2]) == 0
    second = dict(
        base=revision,
        program=[dict(name="0.bias", op="add", index=[1], value=2)],
        targets=[[[1, 2.5], 1]],
        retain=[[0, 4]],
    )
    assert s.apply(**second)["status"] == "abstain"
    assert s.revision == revision
    with pytest.raises(ValueError):
        s.apply(**job["steps"][0], base=original)
    assert s.rollback() == original and s.probe([1, 2]) == 1


def test_contracts(tmp_path):
    s = session()
    with pytest.raises(ValueError):
        s.apply(**job["steps"][0], limit=0, base=s.revision)
    with pytest.raises(ValueError):
        s.apply([], base=s.revision, targets=[], retain=[])
    for p in (
        "import sys",
        '[{"op":"exec"}]',
        [dict(op="add", index=[-1], name="x", value=3)],
    ):
        with pytest.raises(ValueError):
            wc.compile_program(p)
    for p in ("../a.safetensors", "file.bin", "/x.safetensors"):
        with pytest.raises(ValueError):
            local(p)
    path = tmp_path / "x.safetensors"
    report = run(job, export=path)
    assert wc.digest(wc.load_safe(s.model, path)) == report["final"]
    with pytest.raises(FileExistsError):
        run(job, export=path)
    with pytest.raises(ValueError):
        wc.load_safe(torch.nn.Linear(3, 3), path)
    with pytest.raises(ValueError):
        run(dict(hf="../../"), remote=True)
    assert "0.weight" in wc.inspector(s.model.state_dict())


def test_extend():
    s = session()
    old = s.revision
    assert (
        s.extend(
            [dict(weight=[[1, 0], [0, 1], [2, 0]], bias=[0, 0, 0])],
            base=old,
            targets=[[[1, 0], 2]],
            retain=[[0, 4]],
        )["status"]
        == "applied"
    )
    assert s.probe([1, 0]) == 2
    assert s.rollback() == old


def test_hf(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(5)
    m = GPT2LMHeadModel(
        GPT2Config(n_embd=8, n_head=2, n_layer=1, n_positions=16, vocab_size=20)
    )
    m.save_pretrained(tmp_path, safe_serialization=True)
    s = wc.Session(wc.load_hf(tmp_path))
    base = s.revision
    y = s.probe([1, 2])
    change = dict(
        op="add", index=[0], name="transformer.h.0.attn.c_attn.bias", value=0.00001
    )
    assert (
        s.apply([change], base=base, targets=[[[1, 2], y]], retain=[[2, 3]])["status"]
        == "applied"
    )
    assert s.rollback() == base
    assert s.probe([1, 2]) == y


def test_meter():
    m = Meter("relu", train("relu", 11, -1))
    assert len(m.probe("labels")) == 6
    with pytest.raises(ValueError):
        m.probe("scores")
    m.apply(["none", []])
    with pytest.raises(ValueError):
        m.apply(["mask", []])


def test_intervention_cleanup_and_compatibility(tmp_path):
    s = session()
    base = s.revision
    assert s.intervene([1, 2], layer="0", channel=1) == 0
    with pytest.raises(ValueError):
        s.intervene([1, 2], layer="0", channel=2)
    assert s.probe([1, 2]) == 1 and s.revision == base
    assert wc.digest(torch.nn.Sequential(s.model, torch.nn.Tanh())) != wc.digest(
        torch.nn.Sequential(s.model, torch.nn.ReLU())
    )
    s.export(tmp_path / "dense.safetensors")
    assert wc.digest(wc.load_safe(s.model, tmp_path / "dense.safetensors")) == base
    with pytest.raises(FileExistsError):
        s.export(tmp_path / "dense.safetensors")


def test_reject_drift():
    s = session()
    s.apply(**job["steps"][0], base=s.revision)
    with torch.no_grad():
        s.model[0].bias.add_(1)
    with pytest.raises(ValueError):
        s.rollback()
