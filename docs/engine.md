# CPU sessions

Install from the repository with `python -m pip install '.[hf,test]'`. Python 3.12, PyTorch 2.15.0, NumPy 2.5.5, safetensors 0.8.0 and Transformers 4.44.2 were used for the recorded checks. The package builds with uv_build. The core has no dependency on a remote inference service.

## Read and intervene

```python
import weightcraft as wc

layers = [{"weight": [[1, 0], [0, 1]], "bias": [0, 0]}]
session = wc.Session(wc.synthesize(layers))
print(session.read("0.weight"))
print(session.probe([1, 2]))                              # 1
print(session.intervene([1, 2], layer="0", channel=1))   # 0
print(session.probe([1, 2]))                              # 1
```

A session copies a trusted PyTorch module to CPU in evaluation mode. For ordinary classifiers the module takes one floating-point batch and returns a matrix of class logits. For Transformers causal language models the input is a list of token IDs and the prediction is the next token's argmax. A temporary forward hook scales one last-axis channel of a tensor-valued submodule output, then removes itself. Calling `intervene` with `scale=0` ablates that channel. Run a single writer per session.

## Apply, compose and reverse

```python
initial = session.revision
op = {"op": "add", "name": "0.weight", "index": [0, 0], "value": 2}
change = session.apply([op], base=initial,
                       targets=[[[1, 2], 0]], retain=[[0, 4]])
assert change["status"] == "applied"

other = {"op": "add", "name": "0.bias", "index": [1], "value": 2}
rejected = session.apply([other], base=change["revision"],
                         targets=[[[1, 2.5], 1]], retain=[[0, 4]])
assert rejected["status"] == "abstain" and rejected["conflict"] == 0
session.export("accepted.safetensors")
assert session.rollback() == initial
assert wc.digest(wc.load_safe(wc.synthesize(layers), "accepted.safetensors")) == change["revision"]
```

The second edit would break a prior target despite changing a different tensor. Every step checks previous obligations, requested targets and predictions on retention cases. Rejection leaves the last accepted session intact. Operations on a stale revision or malformed file raise exceptions. Revision hashes bind named module types, extra representation, available model configuration, tensor names, shapes, dtypes and bytes. For custom modules, keep source and configuration fixed separately. Mutable state outside the state dict is outside the revision contract.

## Extend

```python
head = [{"weight": [[1, 0], [0, 1], [2, 0]], "bias": [0, 0, 0]}]
reply = session.extend(head, base=initial, targets=[[[1, 0], 2]], retain=[[0, 4]])
assert reply["status"] == "applied"
session.rollback()
```

Dense networks and added classifier heads use affine maps with ReLU between layers. Extension wraps the old classifier, so subsequent parameter names change. Save the job with an export. Safetensors carries tensors and a revision, while the job or local model directory supplies the architecture.

## Other inputs and surfaces

- Use `wc.Session(your_module)` for a trusted PyTorch classifier. Use `wc.load_safe(your_module, path)` for strict loading of a complete matching state dict. Missing, extra, incompatible and inconsistent tied tensors fail.
- For a small local Hugging Face causal LM saved with safe serialization, call `wc.Session(wc.load_hf(directory))`. This uses local files only and disables remote model code. The tokenizer stays with the caller. Edit canonical parameter names, including the primary embedding for tied output weights. The GPT-2 regression test writes and reopens a real tiny transformer, edits it, probes two token sequences and rolls back.
- In a CLI job replace `layers` with `"hf": "/path/to/local/model"` for this loader. A `source` field loads a complete safetensors state into the supplied architecture. The optional `interventions` array accepts objects with `x`, `layer`, `channel` and optional `scale`. A step accepts either `program` or `head`. Set `base` explicitly for distributed proposals. Otherwise each step binds to the live revision. A conflict exits with code 2 and suppresses export. `--rollback` unwinds all successful steps in this job before any export. Original files are never modified.
- `weightcraft inspect model.safetensors --html report.html` produces JSON and a self-contained inventory with searchable names, shapes, dtypes, norms and finiteness. Exports and reports require fresh paths. The MCP service supports the dense job schema plus the inspector, limited to simple filenames in its working directory. Its sessions last one request. No inbound socket is required.

## Generated programs and trust

Only a bounded JSON language is accepted. A fresh isolated Python interpreter with a temporary working directory, empty environment and five-second timeout decodes instructions. No user Python, shell, pickle, imported plugin code or arbitrary expression is evaluated. The parent implements three operations on a copy. `set`, `add` and `scale` take a finite scalar and a nonnegative prefix index. An empty index selects the full parameter. The default limit is 4,096 touched elements, counting repeats. The decoder accepts at most 128 instructions and 64 KiB of JSON. It has no optimizer. Callers can impose tighter limits.

This is a constrained interpreter, not an OS sandbox for arbitrary Python. Use known local files, trusted model classes and a private working directory. Serialized models may consume substantial RAM. Session history holds full CPU copies. No finite set of retained inputs guarantees general preservation. A successful model edit can still fail on inputs outside its contract.
