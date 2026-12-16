# Weightcraft

Inspect a checkpoint, run a bounded weight program, and reverse the edit on CPU. Each commit must satisfy the requested predictions and preserve the examples protected by every earlier edit. No retraining is involved.

[Read the study](paper/paper.pdf) · [Get the LaTeX source](paper/source.zip) · [Use the SDK](docs/engine.md) · [Reproduce the measurements](docs/study.md)

## What the weights added

We trained 256 small classifiers in 128 pairs. Partners agreed on six visible labels but differed on a hidden grid. Each reader received the target weights, its partner's weights, or no weights. Both sides of every pair ran in randomized order. We locked predictions before scoring.

In the first cohort a simple feature mask exactly matched the weight-based repair. The second cohort had to preserve some of that feature's influence. The table shows prediction of the original model followed by accuracy against the new goal, over 1,536 hidden cases per architecture.

| Evidence or edit | ReLU prediction | ReLU after edit | Tanh prediction | Tanh after edit |
|---|---:|---:|---:|---:|
| Correct weights | 98.7% | 100% | 99.9% | 100% |
| Matched partner | 31.6% | 66.8% | 30.1% | 66.8% |
| Labels alone, no edit | 65.6% | 65.6% | 65.1% | 65.1% |
| Sign from two scores | 94.3% | 97.5% | 95.6% | 99.3% |
| Fitted scores, outside strict trials | 97.3% | 99.9% | 77.9% | 76.2% |
| Frozen raw delta | 65.6% | 66.4% | 65.1% | 64.7% |

**The comparison matters.** The matched decoy is deliberately misleading. Against an informative score probe the selective repair gain was only 2.54 and 0.65 percentage points. The observed result is specific to these synthetic tasks and fixed programs. A separate set of small CPU attempts includes executable MinAtar and Go policies, a Qwen3-0.6B control study and small Gemma-architecture models. The original Qwen3.5-0.8B and Gemma 3 270M IT runs were blocked by model access.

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
python -m research.selective --pairs 2 --out work/selective
python -m research.rehearse --source work/selective --out work/edited
```

See the [trial driver](research/trial.py) and [frozen programs](research/programs.py). The networks are tiny synthetic classifiers. The strict worker has a fixed vocabulary of numerical operations. It receives no target handle and performs no fitting. The generator trains checkpoints separately.


The rehearsal checks the first pair in each architecture. It rejects the decoy proposal, applies the correct change, exports and reloads the state, then verifies exact rollback. Choose a fresh export directory for a second rehearsal.

## Trust and limits

Generated edits are bounded JSON operations interpreted without evaluating arbitrary Python. Keep model classes, local directories and input files under your control. The engine checks only the supplied examples. Read the [contract and isolation notes](docs/engine.md#generated-programs-and-trust) before using an edit elsewhere.

The [decision records](results/), [paired estimates](results/summary.json) and [audit script](research/audit.py) are public. The code is available under the [MIT license](LICENSE). Please report reproducible issues with the command, package versions and a small non-sensitive example.
