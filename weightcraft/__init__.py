"""Transactional weight editing on local CPU models."""

import copy
import hashlib
import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save
from torch import nn


def compile_program(code):
    raw = json.dumps(code, allow_nan=False) if not isinstance(code, str) else code
    if len(raw.encode()) > 65536:
        raise ValueError("program exceeds 64 KiB")
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                str(Path(__file__).resolve().with_name("_compiler.py")),
            ],
            input=raw,
            text=True,
            capture_output=True,
            cwd=tmp,
            env={},
            timeout=5,
        )
    if p.returncode:
        raise ValueError("invalid weight program")
    return json.loads(p.stdout)


def digest(model):
    h = hashlib.sha256()
    # Bind common architecture mismatches as well as tensor contents.
    structure = [
        (k, type(m).__module__, type(m).__qualname__, m.extra_repr())
        for k, m in model.named_modules()
    ]
    h.update(json.dumps(structure).encode())
    if hasattr(model, "config") and hasattr(model.config, "to_dict"):
        config = model.config.to_dict()
        for k in ("_name_or_path", "transformers_version", "architectures"):
            config.pop(k, None)
        h.update(json.dumps(config, sort_keys=True, default=str).encode())
    for k, v in sorted(model.state_dict().items()):
        h.update(json.dumps([k, list(v.shape), str(v.dtype)]).encode())
        h.update(
            v.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
    return h.hexdigest()


def synthesize(layers):
    """Build a dense network from explicit matrices. Hidden layers use ReLU."""
    blocks = []
    for layer in layers:
        w, b = (torch.tensor(layer[k], dtype=torch.float32) for k in ("weight", "bias"))
        if (
            w.ndim != 2
            or b.shape != (len(w),)
            or not torch.isfinite(w).all()
            or not torch.isfinite(b).all()
        ):
            raise ValueError("invalid affine layer")
        if blocks:
            if blocks[-1].out_features != w.size(1):
                raise ValueError("incompatible widths")
            blocks.append(nn.ReLU())
        block = nn.Linear(w.size(1), len(b))
        block.load_state_dict(dict(weight=w, bias=b))
        blocks.append(block)
    if not blocks:
        raise ValueError("empty network")
    return nn.Sequential(*blocks).eval()


def load_safe(model, path):
    out = copy.deepcopy(model).cpu().eval()
    state = load_file(str(path))
    for k, t in out.state_dict().items():
        if k not in state or state[k].dtype != t.dtype or state[k].shape != t.shape:
            raise ValueError("incompatible tensor " + k)
    out.load_state_dict(state, strict=True)
    if any(not torch.equal(v, state[k]) for k, v in out.state_dict().items()):
        raise ValueError("inconsistent shared tensors")
    return out


def load_hf(path):
    from transformers import AutoModelForCausalLM

    if not Path(path).is_dir():
        raise ValueError("local directory required")
    return (
        AutoModelForCausalLM.from_pretrained(
            str(path),
            trust_remote_code=False,
            local_files_only=True,
            use_safetensors=True,
        )
        .cpu()
        .eval()
    )


def inspect_state(state):
    return {
        k: dict(
            shape=list(v.shape),
            dtype=str(v.dtype),
            l2=float(v.float().norm()),
            finite=bool(torch.isfinite(v).all()),
        )
        for k, v in state.items()
    }


def inspector(state):
    rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['shape']}</td><td>{v['dtype']}</td><td>{v['l2']:.5g}</td><td>{v['finite']}</td></tr>"
        for k, v in inspect_state(state).items()
    )
    return (
        "<!doctype html><meta charset=utf-8><title>Weightcraft | Tensor inventory</title>"
        '<meta name="viewport" content="width=device-width,initial-scale=1"><style>body{font:16px system-ui;margin:5%;color:#172635}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.6rem;border-bottom:1px solid #cbd9df}th{position:sticky;top:0;background:#163e4a;color:white}td:first-child{font:14px monospace;overflow-wrap:anywhere}tr:hover{background:#e6f6ed}</style>'
        "<h1>Tensor inventory</h1><table><tr><th>Parameter</th><th>Shape</th><th>Type</th><th>L2 norm</th><th>Finite</th></tr>"
        + rows
        + "</table>"
    )


@torch.inference_mode()
def predict(model, x):
    if hasattr(model, "config") and hasattr(model.config, "model_type"):
        output = model(torch.tensor([x], dtype=torch.long)).logits[0, -1]
    else:
        output = model(torch.tensor([x], dtype=next(model.parameters()).dtype))[0]
    if output.ndim != 1 or not torch.isfinite(output).all():
        raise ValueError("invalid logits")
    return int(output.argmax())


class Session:
    def __init__(self, model):
        self.model = copy.deepcopy(model).cpu().eval()
        self.history = []
        self.claims = []

    @property
    def revision(self):
        return digest(self.model)

    def read(self, name):
        return self.model.state_dict()[name].clone()

    def probe(self, x):
        return predict(self.model, x)

    def intervene(self, x, *, layer, channel, scale=0.0):
        """Rehearse one feature ablation with a temporary forward hook."""
        import math

        if type(channel) != int or channel < 0 or not math.isfinite(scale):
            raise ValueError("invalid intervention")
        module = self.model.get_submodule(layer)
        calls = []

        def hook(_, inputs, output):
            if not torch.is_tensor(output) or channel >= output.size(-1):
                raise ValueError("expected tensor with the requested output channel")
            edited = output.clone()
            edited[..., channel] *= scale
            calls.append(True)
            return edited

        handle = module.register_forward_hook(hook)
        try:
            result = self.probe(x)
            if not calls:
                raise ValueError("inactive module")
            return result
        finally:
            handle.remove()

    def apply(self, program, *, base, targets, retain, limit=4096):
        """targets is a list of [input, required class], retain a list of inputs."""
        if base != self.revision:
            raise ValueError("stale or incompatible base")
        if not targets or not retain:
            raise ValueError("target and retention examples required")
        instructions = compile_program(program)
        candidate = copy.deepcopy(self.model)
        params = dict(candidate.named_parameters())
        remaining = limit
        with torch.no_grad():
            for op in instructions:
                name = op["name"]
                if name not in params:
                    raise ValueError("unknown or tied alias " + name)
                view = params[name]
                if len(op["index"]) > view.ndim or any(
                    i >= d for i, d in zip(op["index"], view.shape)
                ):
                    raise ValueError("outside tensor")
                view = view[tuple(op["index"])]
                remaining -= view.numel()
                if remaining < 0 or not view.is_floating_point():
                    raise ValueError("edit budget or dtype")
                {"add": view.add_, "scale": view.mul_, "set": view.fill_}[op["op"]](
                    op["value"]
                )
                if not torch.isfinite(view).all():
                    raise ValueError("nonfinite edit")
        return self._commit(candidate, targets, retain)

    def extend(self, head, *, base, targets, retain):
        """Append a synthesized affine or ReLU head to a dense classifier."""
        if base != self.revision or not targets or not retain:
            raise ValueError("extension contract")
        return self._commit(
            nn.Sequential(copy.deepcopy(self.model), synthesize(head)).eval(),
            targets,
            retain,
        )

    def _commit(self, candidate, targets, retain):
        obligations = copy.deepcopy(
            self.claims + list(targets) + [[x, self.probe(x)] for x in retain]
        )
        for i, (x, y) in enumerate(obligations):
            actual = predict(candidate, x)
            if actual != y:
                return dict(
                    status="abstain",
                    conflict=i,
                    expected=y,
                    actual=actual,
                    revision=self.revision,
                )
        before = self.revision
        after = digest(candidate)
        if before == after:
            return dict(status="abstain", reason="no change", revision=before)
        self.history.append((self.model, self.claims, before, after))
        self.model, self.claims = candidate, obligations
        return dict(status="applied", revision=after, previous=before)

    def rollback(self):
        previous, claims, before, after = self.history[-1]
        if after != self.revision or before != digest(previous):
            raise ValueError("revision drift")
        self.model, self.claims = previous, claims
        self.history.pop()
        return before

    def export(self, path):
        payload = save(
            {k: v.contiguous().clone() for k, v in self.model.state_dict().items()},
            metadata={"revision": self.revision},
        )
        with Path(path).open("xb") as stream:
            stream.write(payload)
