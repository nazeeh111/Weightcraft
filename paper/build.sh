#!/bin/sh
# Package, then compile the archive in isolation.
set -eu
mkdir -p work
tree=$(mktemp -d "$PWD/work/paper-XXXXXXXX")
python3 - "$tree" <<'PY'
import pathlib,sys,zipfile
root=pathlib.Path('paper')
archive=root/'source.zip'
with zipfile.ZipFile(archive,'w') as z:
    for name in ('main.tex','figure.tex','math.tex'):
        z.writestr(zipfile.ZipInfo(name,(2026,1,1,0,0,0)),(root/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(archive) as z:
    z.extractall(sys.argv[1])
PY
(
cd "$tree"
if [ -n "${TECTONIC_LOCAL_BUNDLE:-}" ]; then
    tectonic --only-cached --bundle "$TECTONIC_LOCAL_BUNDLE" --keep-logs main.tex
elif command -v pdflatex >/dev/null; then
    for i in 1 2 3; do pdflatex -halt-on-error -no-shell-escape -interaction=nonstopmode main.tex >"pass-$i.log"; done
else
    tectonic --keep-logs main.tex
fi
if grep -E 'Overfull|Missing character|undefined references|undefined citations|Citation .*undefined|Reference .*undefined' main.log; then exit 1; fi
)
cp "$tree/main.pdf" paper/paper.pdf
echo "$tree"
