#!/bin/sh
# Run in a checkout with the wheel installed, the environment activated and Codex on PATH.
set -eu
mkdir -p work
trial=$(mktemp -d "$PWD/work/replay-XXXXXXXX")
export CODEX_HOME=$(mktemp -d)
export HF_HUB_OFFLINE=1 HF_HOME="$trial/hf" OMP_NUM_THREADS=1
codex plugin marketplace add "$PWD"
codex plugin add weightcraft@weightcraft-local --json >"$trial/plugin.json"
plugin=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["installedPath"])' "$trial/plugin.json")
python tests/check_plugin.py "$plugin"
python -m research.selective --out "$trial/cohort" --pairs 2
python -m research.rehearse --source "$trial/cohort" --out "$trial/edited"
weightcraft run examples/repair.json --rollback
weightcraft inspect "$trial/edited/relu.safetensors" --html "$trial/report.html"
python -m pytest -p no:cacheprovider -q
echo "Rehearsal files in $trial"
