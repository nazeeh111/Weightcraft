"""Offline paired uncertainty and typeset figures. No model downloads or training."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.qwen import PROBLEMS

ROOT = Path("results")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def ci(values):
    x = np.asarray(values, dtype=float)
    idx = np.random.default_rng(404).integers(0, len(x), (10000, len(x)))
    return [
        float(x.mean()),
        *map(float, np.quantile(x[idx].mean(axis=1), [0.025, 0.975])),
    ]


def describe(data):
    errors = sum(r["errors"] for r in data)
    fixed = sum(r["repair"] for r in data)
    new = sum(r["new"] for r in data)
    return dict(
        n=len(data),
        errors=errors,
        fixed=fixed,
        new=new,
        repair=fixed / errors,
        failure=new / (24 * len(data) - errors),
        **{
            k: float(np.mean([r[k] for r in data]))
            for k in (
                "accuracy",
                "post",
                "retention",
                "probes",
                "edits",
                "bytes",
                "microseconds",
            )
        },
    )


def paired(data):
    groups = defaultdict(list)
    for row in data:
        groups[row["arm"]].append(row)
    effects = {}
    for arm, rows in groups.items():
        rows.sort(key=lambda r: (r["pair"], r["side"]))
        assert [(r["pair"], r["side"]) for r in rows] == [
            (i, j) for i in range(32) for j in range(2)
        ]
    for arm, rows in groups.items():
        if arm == "correct":
            continue
        results = {}
        for key in [
            "accuracy",
            "post",
            "retention",
            "repair",
            "new",
            "bytes",
            "microseconds",
        ]:
            delta = [a[key] - b[key] for a, b in zip(groups["correct"], rows)]
            results[key] = ci(np.reshape(delta, (32, 2)).mean(axis=1))
        effects[arm] = results
    return dict(arms={k: describe(rows) for k, rows in groups.items()}, effects=effects)


def pilots():
    groups = defaultdict(list)
    costs = defaultdict(float)
    for row in read(ROOT / "pilots.jsonl"):
        groups[row["task"]].append(row["result"])
        costs[row["task"]] += row["seconds"]
    assert len(groups["go"]) == len(groups["grid"]) == 20
    assert all(
        len(groups[k]) == 4
        for k in ("read_game", "shapes", "middle", "ramp", "deference")
    )
    out = {"seconds": costs}
    for key in ["read_game", "shapes"]:
        out[key] = ci([np.mean([a == b for a, b in row]) for row in groups[key]])
    for guess, y in [("guess", "truth"), ("head", "measured")]:
        out[guess] = ci(
            [np.mean([a[guess] == a[y] for a in row]) for row in groups["middle"]]
        )
    out["ramp"] = groups["ramp"][0]
    out["go"] = ci([r["win"] for r in groups["go"]])
    out["go_caps"] = sum(r["capped"] for r in groups["go"])
    for name in groups["grid"][0]:
        a, b = np.array([r[name] for r in groups["grid"]]).T
        out[name] = dict(
            written=float(a.mean()), random=float(b.mean()), difference=ci(a - b)
        )
    for k in ["weights", "attention"]:
        out[k] = ci([b[k] > a[k] for a, b in groups["deference"]])
    arcade = read(ROOT / "arcade.jsonl")
    for game in ("breakout", "seaquest", "asterix"):
        subset = [r for r in arcade if r["game"] == game]
        assert sorted(r["seed"] for r in subset) == list(range(60, 80))
        a, b = np.array(
            [[r[k]["points"] for r in subset] for k in ("written", "random")]
        )
        out[game] = dict(
            written=float(a.mean()),
            random=float(b.mean()),
            difference=ci(a - b),
            caps=sum(r["written"]["capped"] for r in subset),
            seconds=sum(r[k]["seconds"] for r in subset for k in ("written", "random")),
        )
    gemma = read(ROOT / "gemma-small.jsonl")
    assert len(gemma) == 4
    success = np.array(
        [
            [
                [
                    end and answer == str(a + b)
                    for (a, b), (answer, end) in zip(row["cases"], row[key])
                ]
                for key in ("before", "after")
            ]
            for row in gemma
        ],
        int,
    )
    a, b = success.transpose(1, 0, 2)
    out["tiny_gemma"] = dict(
        before=float(a.mean()),
        after=float(b.mean()),
        effect=ci((b - a).mean(1)),
        repaired=int((b > a).sum()),
        lost=int((b < a).sum()),
        retained=int(((a == 1) & (b == 1)).sum()),
        seconds=sum(r["seconds"] for r in gemma),
    )
    return out


def qwen():
    rows = read(ROOT / "qwen.jsonl")
    by = {(r["arm"], r["limit"], r["case"]): r for r in rows}
    assert len(rows) == len(by) == 40
    out = {}
    for arm in ["base", "decode", "direct", "edit", "edit_direct"]:
        for limit in (16, 64):
            data = [by[arm, limit, i] for i in range(4)]

            def success(r):
                terminal = re.search(r"(-?\d+)\s*[.]?\s*$", r["answer"])
                return int(
                    bool(
                        r["finished"]
                        and terminal
                        and int(terminal[1]) == PROBLEMS[r["case"]][1]
                    )
                )

            for r in data:
                assert r["correct"] == (
                    r["finished"] and r["answer"] == str(PROBLEMS[r["case"]][1])
                )
            control = "direct" if arm == "edit_direct" else "base"
            base = [by[control, limit, i] for i in range(4)]
            a, b = np.array([[success(r) for r in cohort] for cohort in (base, data)])
            out[f"{arm}_{limit}"] = dict(
                strict=sum(r["correct"] for r in data),
                terminal=int(b.sum()),
                caps=sum(not r["finished"] for r in data),
                tokens=sum(r["tokens"] for r in data),
                seconds=sum(r["seconds"] for r in data),
                paired_terminal=ci(b - a),
                paired_strict=ci(
                    [int(r["correct"]) - int(s["correct"]) for r, s in zip(data, base)]
                ),
                repairs=int((a < b).sum()),
                lost=int((a > b).sum()),
                retained=int(((a == 1) & (b == 1)).sum()),
            )
    return out


def figure(summary, folder):
    bars = []
    for arch in ("relu", "tanh"):
        results = summary["selective"][arch]["arms"]
        for name, label in [
            ("correct", "Own"),
            ("decoy", "Decoy"),
            ("sign", "Score sign"),
            ("interpolate", "Score fit"),
            ("mask", "Mask"),
            ("raw", "Raw delta"),
        ]:
            r = results[name]
            bars.append(
                ("ReLU" if arch == "relu" else "Tanh")
                + " & "
                + label
                + " & "
                + " & ".join(
                    "\\barcell{"
                    + str(round(r[k] * 90, 2))
                    + "}{"
                    + f"{100 * r[k]:.1f}"
                    + "}"
                    for k in ("accuracy", "post")
                )
                + r" \\"
            )
        bars.append(r"\addlinespace[4pt]")
    (folder / "figure.tex").write_text(
        "\\begin{tabular}{ll ll}\n\\toprule\nFamily & Condition & Hidden prediction (\\%) & After repair (\\%)\\\\\n\\midrule\n"
        + "\n".join(bars[:-1])
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def math_table(scores, folder):
    parts = [
        r"""\begin{center}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
&\multicolumn{3}{c}{16 tokens}&\multicolumn{3}{c}{64 tokens}&\multicolumn{2}{c}{Combined}\\
Condition & Exact & Last & Cap & Exact & Last & Cap & Tokens & Seconds\\
\midrule"""
    ]
    for key, label in [
        ("base", "Thinking"),
        ("decode", "Penalty"),
        ("direct", "Direct"),
        ("edit", "Edited, thinking"),
        ("edit_direct", "Edited, direct"),
    ]:
        cells = [scores[f"{key}_{limit}"] for limit in [16, 64]]
        values = [str(d[k]) for d in cells for k in ("strict", "terminal", "caps")]
        values.extend(
            str(round(sum(d[k] for d in cells))) for k in ("tokens", "seconds")
        )
        parts.append(" & ".join([label] + values) + r" \\")
    parts.append(r"""\bottomrule
\end{tabular}
\end{center}
\noindent Each cell counts four prompts per limit. Exact requires only the integer. Last is a post hoc terminal-integer check on finished answers. Time includes model startup.""")
    (folder / "math.tex").write_text("\n".join(parts) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-qwen", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    summary = {}
    for name in ["blind", "selective"]:
        rows = read(ROOT / name / "scores.jsonl")
        summary[name] = {
            a: paired([r for r in rows if r["arch"] == a]) for a in ["relu", "tanh"]
        }
        for arch, s in summary[name].items():
            for method, v in sorted(s["arms"].items()):
                print(
                    name,
                    arch,
                    method,
                    *[
                        round(v[k], 4)
                        for k in [
                            "accuracy",
                            "post",
                            "retention",
                            "fixed",
                            "errors",
                            "new",
                            "microseconds",
                        ]
                    ],
                )
            for method in (
                "decoy",
                "withheld",
                "mask",
                "sign",
                "logit_probe",
                "raw",
                "interpolate",
            ):
                if method in s["effects"]:
                    print(
                        method,
                        [
                            [round(x * 100, 2) for x in s["effects"][method][k]]
                            for k in ("accuracy", "post", "retention")
                        ],
                    )
    summary["pilots"] = pilots()
    print(summary["pilots"])
    if not args.skip_qwen:
        summary["qwen"] = qwen()
        math_table(summary["qwen"], args.out)
        print(summary["qwen"])
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    figure(summary, args.out)


if __name__ == "__main__":
    main()
