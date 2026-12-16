# Weightcraft

Inspect a checkpoint, run a bounded weight program, and reverse the edit on CPU. Each commit must satisfy the requested predictions and preserve the examples protected by every earlier edit. No retraining is involved.

## Try a reversible edit

From a checkout with Python 3.11 or later and [uv](https://docs.astral.sh/uv/), run

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install '.[hf,test]'
weightcraft run examples/repair.json --rollback
weightcraft run examples/repair.json --export repaired.safetensors
weightcraft inspect repaired.safetensors --html inventory.html
python -m pytest -q
```

The example changes the two predictions from `[1, 1]` to `[0, 1]`. Rollback restores the first revision and both predictions. The second invocation saves a new file. Open the generated HTML locally for a searchable tensor table using your browser's Find command.

## Codex

Launch Codex from the activated environment so the installed command is on PATH. From the repository root, install the local marketplace and plugin.

```sh
codex plugin marketplace add "$PWD"
codex plugin add weightcraft@weightcraft-local
```

Start a new session. Ask Weightcraft to rehearse the sample edit with rollback and show both revisions. The plugin supplies a skill and two stdio MCP tools, `inspect` and `run`. For another MCP client use the command `weightcraft mcp`. The tools accept simple safetensors filenames in the server working directory. Use the CLI or SDK for trusted local transformer directories.

## Matched checkpoints

Run the blinded comparison with a new output directory. A repeated command checks the program hashes and resumes the same run.

```sh
python -m research.trial --pairs 2 --out work/replay
```

See the [trial driver](research/trial.py) and [frozen programs](research/programs.py). The networks are tiny synthetic classifiers. The strict worker has a fixed vocabulary of numerical operations. It receives no target handle and performs no fitting. The generator trains checkpoints separately.
