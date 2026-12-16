# Reproducing the study

The [paper](../paper/paper.pdf) combines the matched comparisons and the independent attempts. [LaTeX archive](../paper/source.zip) contains just the main source and its generated tables. The primary data are small numeric records, synthetic labels and locally generated completions. No external checkpoint, benchmark source, personal dataset or API key is included.

## What ran

| Question | Fresh evaluation | Boundary |
|---|---|---|
| 1. Identify a policy | Four common-interface classifiers per seed, four seeds | Demonstrations and spatial heuristics replace PPO and open-ended naming |
| 2. Read a denoiser | Three noise-conditioned 12 by 12 prototypes per seed | Closed set, fixed shapes |
| 3. Read the middle | Character prediction from code-like, romaji and English text | Tiny repeated corpora and a shifted attention diagnostic |
| 4. Repair a controller | Position and speed feedback, 128 starts | Simplified dynamics and constant starting policy |
| 5. Write game policies | Three headless MinAtar environments, 20 paired seeds each | Uniform random reference, no original PPO runs. Extra grid pilots have separate records |
| 6. Write a Go policy | Full 243 to 512 by six to 82 shape, 20 games | Simple ko, random legal opponent, 200-ply cutoff |
| 7. Detect deference | Four trained pairs with frozen embeddings and outputs | Synthetic suggested answers and small transformers |
| 8. Improve math | Local Qwen3-0.6B GGUF, five conditions, two caps, four arithmetic prompts | Different checkpoint, prompts, edit and limits |
| Gemma null | Four newly trained tiny Gemma-architecture models, 20 held-out sums each | Single-token analogue only |

The named Qwen3.5-0.8B and Gemma 3 270M IT checkpoint requests returned HTTP 403 at the network boundary. No local copies were available. These pilots do not reproduce MATH-500, GSM8K, instruction-following scores, the original training budgets or a frontier model's reasoning. There was no external API spend. The baseline, negative outcomes and cap failures are retained.

## Fresh blinded comparisons

Run from the repository root after installing the package. For the published CPU environment use Python 3.12 and NumPy 2.5.5. The deterministic NumPy checkpoints are specified by the seed, architecture, training code and pair selection procedure. Floating-point kernels can differ across platforms. An exact audit fails on digest drift. The offline summary below requires no regeneration.

```sh
python -m research.trial --pairs 32 --out work/removal
python -m research.selective --pairs 32 --out work/partial
python -m research.rehearse --source work/partial --out work/replayed
python -m research.audit
```

Each trial directory contains a protocol, one atomic decision record per pair, a lock digest and separate scores. Repeat a command in the same directory to resume an interrupted run. Use new directories for independent runs. The committed locks include variable runtimes, so a fresh run has a different lock. The audit checks both recorded digests, the program versions, distinct checkpoint fingerprints, crossed partner messages, permutation predictions, equality with the removal mask and all archived score rows.

Each strict reader receives only numerical query coordinates, its fixed rule identifier and allowed evidence. Correct and decoy messages have identical form. The runner supplies a matched partner's complete weights in the latter case. Both sides and all arms appear once per pair in randomized order. Programs are deterministic and stateless. The six hard labels are identical within pairs. The continuous-score arms use richer evidence. Only the separate interpolation comparator fits a slope. It is excluded from strict comparisons. The sole raw donor per architecture has seed 51. The hidden targets stay with the evaluator. Files contain the unblinded assignment for auditing after scoring. The lock is local and detects accidental drift. It cannot prevent the study author from replacing an entire run.

`research.rehearse` replays one target of each family through the SDK after scoring. It supplies the full hidden goal as a contract for this verification step only. It requires rejection of the partner change, acceptance of the correct proposal, safetensors readback and exact rollback. This contract check is separate from both scored trials.

## Generate independent pilots

Use a fresh checkout or new working copy of the source for new pilot observations. Completed records are reused. To generate independent records without touching the archive, run the following from the root in the activated environment.

```sh
mkdir -p work/fresh/results
export PYTHONPATH="$PWD"
(cd work/fresh && python -m research.pilots && python -m research.gemma)
git clone https://github.com/kenjyoung/MinAtar.git work/minatar
git -C work/minatar checkout 4241f24685622cfb52f843cab9bbcf385a53484a
export PYTHONPATH="$PWD/work/minatar:$PWD"
(cd work/fresh && python -m research.arcade)
```

Policy constructors are in [arcade.py](../research/arcade.py) and [pilots.py](../research/pilots.py). The Go implementation handles captures, suicide, simple ko, passing and area scoring. Capped games count as losses. The MinAtar harness uses default sticky actions and records truncations. The local text and numeric templates are embedded in the respective drivers. These are fixed numerical readers. No hidden frontier-model prompts are needed. The optional `research.gemma --local DIR --out FILE` path takes an authorized compatible local model and tokenizer to try the addition prompts. It was not tested on Gemma 3, which needs a newer Transformers release than the recorded environment.

## Local decoder

The study used the cached Qwen3-0.6B GGUF with SHA-256 `7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa`. The C++ runner targets the llama.cpp API from [revision aa16847](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98). Use a matching static build with CPU, BLAS and Metal libraries on macOS. The runner uses one CPU thread and disables GPU offloading. No model is served. In a fresh output directory run

```sh
mkdir -p work
sh research/build.sh "$LLAMA_SOURCE" "$LLAMA_BUILD"
python -m research.qwen work/decode "$QWEN_GGUF" --out work/qwen.jsonl
```

The four prompts, manual chat prefix, thinking and empty-thinking spans, seed schedule and edit are in [qwen.py](../research/qwen.py). The edit scales two F32 feed-forward normalization vectors in a temporary copy. The edited digest was `beb944114d68f6d50803c6edea49525a951d0fc66b4787b45c4e5e8231f61bcd`. Each completed sample is checkpointed before the next. The published exact match requires a finished response consisting of the integer. A secondary parser accepts a terminal integer on a finished response. It was added after inspecting the output. All cap hits are incorrect for both metrics.

The 40 generations used 1,250 generated tokens in total. All 32 unfinished generations counted as incorrect. The eight completed outputs contained extra text, so none passed the original exact-format criterion. Under the secondary parser, 64-token direct mode scored 3/4 both before and after editing. One gain and one loss cancel, and only two previously correct terminal strings were retained. Formatting alone can change this metric. These caps are too short to test the original long-loop explanation.

## Offline results and paper

```sh
python -m research.analyze --out work/analysis
cmp work/analysis/figure.tex paper/figure.tex
cmp work/analysis/math.tex paper/math.tex
cmp work/analysis/summary.json results/summary.json
sh paper/build.sh
```

Analysis needs NumPy only. No model, network, GPU or API is involved. The paired effects in the summary are correct minus comparator. Vectors contain mean and the 2.5 and 97.5 percentiles from 10,000 bootstrap samples of pairs, seeds or prompts. Prediction, post-edit accuracy and retention use fractions. Repair and new-failure differences are counts per checkpoint. Worker time is elapsed microseconds for the serialized decision round trip and includes scheduling delays. It excludes generator training and evaluation. Decode timings include a new model load per generation. CPU timings on a shared machine are descriptive.

The paper builder creates the ZIP, extracts it in an empty directory and compiles that copy with pdfLaTeX or Tectonic. For a fully offline Tectonic installation set `TECTONIC_LOCAL_BUNDLE` to an absolute path containing the required TeX resources. See the [original study](https://rikiyat.github.io/blog/weight-space-programming/), [OpenWSP](https://github.com/openwsp/openwsp), [WeightBench](https://arxiv.org/abs/2611.18553) and [MinAtar](https://arxiv.org/abs/1903.03176) for the reference protocols.

## Clean CPU release check

With Codex CLI, uv and Python 3.12 available, run the following inside a freshly cloned repository. The script creates an isolated Codex home, installs the local plugin, exercises its installed stdio configuration, executes a small matched comparison and reverses two real edits. The checkout must include the tests and research sources. Use a new shell for the temporary environment.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv build --wheel
uv pip install dist/*.whl pytest transformers==4.44.2
sh tests/replay.sh
```

The reference run used macOS on ARM64 and CPU-only execution. The two-pair rehearsal reproduces a small subset of the 32-pair cohort in each family. The script creates fresh output directories for exports and never overwrites a source checkpoint.
