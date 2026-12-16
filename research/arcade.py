"""Evaluate frozen numeric policies on an external, headless MinAtar installation."""

import json
import time
from pathlib import Path

import numpy as np
from minatar.environment import Environment

MOVES = [(0, 0), (0, -1), (-1, 0), (0, 1), (1, 0), (0, 0)]


def policy(game, channels):
    # Each hidden plane holds a spatial score for one action. Gate by player occupancy.
    size = len(channels)
    first = np.zeros((6, 100, 100, size), dtype=np.float32)
    bias = np.zeros((6, 100), dtype=np.float32)
    player = channels[
        dict(breakout="paddle", asterix="player", seaquest="sub_front")[game]
    ]
    for p in range(100):
        y, x = divmod(p, 10)
        for a, (dy, dx) in enumerate(MOVES):
            u, v = y + dy, x + dx
            w = first[a, p]
            w[p, player] = 200
            offset = -180
            if game == "breakout":
                offset -= abs(dx) * 0.05 + int(a not in (0, 1, 3)) * 10
                for i in range(100):
                    w[i, channels["ball"]] = -abs(i % 10 - v)
            if game == "asterix":
                offset -= 0.05 * (a != 0) + 10 * (v < 0 or v > 9 or u < 1 or u > 8)
                for i in range(100):
                    dist = abs(i % 10 - v) + abs(i // 10 - u)
                    w[i, channels["gold"]] = 4 / (1 + dist)
                    w[i, channels["enemy"]] = -12 if not dist else -0.8 / dist
            if game == "seaquest":
                offset += 3 * (a == 5) - 4 * abs(u - 4)
            bias[a, p] = offset
    matrix = first.reshape(600, -1)

    def choose(state):
        idx = np.flatnonzero(state)
        hidden = np.maximum(0, matrix[:, idx].sum(1).reshape(6, 100) + bias)
        return int(np.argmax(hidden.sum(1)))

    return choose


def play(game, seed, random):
    env = Environment(game)
    env.seed(seed)
    env.reset()
    action = policy(game, env.env.channels)
    rng = np.random.default_rng(seed + 841)
    reward = 0
    start = time.monotonic()
    for step in range(2000):
        a = int(rng.integers(6)) if random else action(env.state())
        points, done = env.act(a)
        reward += points
        if done:
            break
    return dict(
        points=int(reward),
        steps=step + 1,
        capped=not bool(done),
        seconds=time.monotonic() - start,
    )


if __name__ == "__main__":
    out = Path("results/arcade.jsonl")
    seen = (
        {(r["game"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())}
        if out.exists()
        else set()
    )
    for game in ("breakout", "seaquest", "asterix"):
        for seed in range(60, 80):
            if (game, seed) in seen:
                continue
            row = dict(
                game=game,
                seed=seed,
                written=play(game, seed, False),
                random=play(game, seed, True),
            )
            with out.open("a") as f:
                print(json.dumps(row), file=f)
            print(row, flush=True)
