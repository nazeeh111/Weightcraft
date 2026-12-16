"""Local Qwen3 GGUF control study. Only a private copy of two F32 gains is modified."""

import argparse
import hashlib
import json
import mmap
import pathlib
import struct
import subprocess
import time

PROBLEMS = [
    ("17 + 29", 46),
    ("23 * 6", 138),
    ("81 / 3", 27),
    ("102 - 54", 48),
]
PROMPT = "Calculate {}. Return only the final integer."
ARMS = {
    "base": (True, 0),
    "decode": (True, 1.5),
    "direct": (False, 0),
    "edit": (True, 0),
    "edit_direct": (False, 0),
}


def edit(source, target):
    # Read GGUF v3 directories without interpreting any model-provided code.
    with source.open("rb") as f:

        def read(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(read("Q"))

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                element, n = read("I"), read("Q")
                for _ in range(n):
                    value(element)
                return None
            return read("B b H h I i f ? _ _ Q q d".split()[kind])

        assert f.read(4) == b"GGUF" and read("I") == 3
        count, fields = read("Q"), read("Q")
        align = 32
        for _ in range(fields):
            key = string()
            val = value(read("I"))
            if key == b"general.alignment":
                align = val
        sections = []
        for _ in range(count):
            name = string().decode()
            shape = [read("Q") for _ in range(read("I"))]
            kind, offset = read("I"), read("Q")
            if name in ("blk.15.ffn_norm.weight", "blk.19.ffn_norm.weight"):
                assert kind == 0 and len(shape) == 1
                sections.append((offset, shape[0]))
        start = (f.tell() + align - 1) // align * align
        assert len(sections) == 2
        f.seek(0)
        with target.open("xb") as out:
            import shutil

            shutil.copyfileobj(f, out)
    with target.open("r+b") as f, mmap.mmap(f.fileno(), 0) as m:
        for offset, n in sections:
            for i in range(n):
                pos = start + offset + 4 * i
                struct.pack_into(
                    "<f", m, pos, 0.75 * struct.unpack_from("<f", m, pos)[0]
                )
    return sum(n for _, n in sections)


def ask(runtime, question, arm, seed, cap):
    think, penalty = ARMS[arm]
    prefix = (
        "<|im_start|>user\n"
        + PROMPT.format(question)
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    prompt = prefix + ("<think>\n" if think else "<think>\n\n</think>\n\n")
    t = time.monotonic()
    binary, model = runtime
    proc = subprocess.run(
        [binary, model, str(cap), str(seed), str(penalty), prompt],
        stdout=subprocess.PIPE,
        timeout=1200,
        check=True,
    )
    completion, n, _ = proc.stdout.decode(errors="replace").rsplit("\n", 2)
    ended = int(n) < cap
    d = {"tokens_predicted": int(n), "stop_type": "eos" if ended else "limit"}
    answer = (
        completion.rsplit("</think>", 1)[-1].strip()
        if not think or "</think>" in completion
        else ""
    )
    return dict(
        text=completion,
        answer=answer,
        finished=bool(ended),
        tokens=d["tokens_predicted"],
        seconds=round(time.monotonic() - t, 4),
        reason=d.get("stop_type"),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary")
    p.add_argument("gguf", type=pathlib.Path)
    p.add_argument(
        "--out", type=pathlib.Path, default=pathlib.Path("results/qwen.jsonl")
    )
    args = p.parse_args()
    digest = hashlib.sha256(args.gguf.read_bytes()).hexdigest()
    rows = (
        [json.loads(line) for line in args.out.read_text().splitlines()]
        if args.out.exists()
        else []
    )
    assert all(r["sha256"] == digest for r in rows)
    keys = {(r["arm"], r["case"], r["limit"]) for r in rows}
    import tempfile

    with tempfile.TemporaryDirectory() as temp:
        for modified in [False, True]:
            path = args.gguf
            changed = 0
            if modified:
                path = pathlib.Path(temp) / "edited.gguf"
                changed = edit(args.gguf, path)
            runtime = (args.binary, path)
            for i, (problem, y) in enumerate(PROBLEMS):
                for arm in ARMS:
                    if arm.startswith("edit") != modified:
                        continue
                    for limit in (16, 64):
                        if (arm, i, limit) in keys:
                            continue
                        row = ask(runtime, problem, arm, 320 + i, limit)
                        row.update(
                            case=i,
                            arm=arm,
                            limit=limit,
                            sha256=digest,
                            changed=changed,
                            correct=row["finished"] and row["answer"] == str(y),
                        )
                        with args.out.open("a") as out:
                            print(json.dumps(row), file=out)
                        print(
                            i,
                            arm,
                            limit,
                            row["tokens"],
                            row["reason"],
                            row["correct"],
                            flush=True,
                        )


if __name__ == "__main__":
    main()
