"""Pure JSON instruction decoder run by a fresh isolated interpreter."""

import json
import math
import sys


def scalar(x):
    if type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1e6:
        raise ValueError("invalid scalar")
    return x


def validate(items):
    if type(items) != list or not 1 <= len(items) <= 128:
        raise ValueError("instruction count")
    for ins in items:
        if type(ins) != dict or set(ins) != {"op", "name", "index", "value"}:
            raise ValueError("instruction fields")
        if ins["op"] not in ("scale", "add", "set"):
            raise ValueError("opcode")
        if not isinstance(ins["name"], str) or len(ins["name"]) > 512:
            raise ValueError("tensor name")
        if (
            not isinstance(ins["index"], list)
            or len(ins["index"]) > 8
            or any(type(i) != int or not 0 <= i < 2**31 for i in ins["index"])
        ):
            raise ValueError("prefix index")
        scalar(ins["value"])
    return items


if __name__ == "__main__":
    try:
        print(json.dumps(validate(json.load(sys.stdin)), allow_nan=False))
    except Exception:
        sys.exit(2)
