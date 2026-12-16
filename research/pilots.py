"""Independent, reduced CPU analogues of reading, editing and synthesis tasks."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from weightcraft import synthesize

torch.set_num_threads(1)


def fit(model, samples, steps, objective=nn.CrossEntropyLoss()):
    opt = torch.optim.Adam(model.parameters(), lr=0.008)
    for _ in range(steps):
        x, y = samples()
        loss = objective(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def read_game(seed):
    # Trained on rule demonstrations with the same interface as study 1.
    names = ["paddle", "keeper", "maze", "crossing"]

    def train(i):
        def samples():
            x = torch.zeros(128, 5, 10, 10)
            r = torch.arange(128)
            pos = torch.randint(0, 10, (4, 128))
            a, b, c, d = pos
            if i == 0:
                a = torch.full_like(a, 9)
            if i == 1:
                b = torch.zeros_like(b)
            x[r, 0, a, b] = 1
            x[r, 1 if i < 2 else 2, c, d] = 1
            if i == 3:
                x[r, 3, (a - 1) % 10, b] = torch.randint(0, 2, (128,)).float()
                action = 1 - x[r, 3, (a - 1) % 10, b].long()
            else:
                action = (
                    torch.where(d > b, 4, 3) if i == 0 else torch.where(c > a, 2, 1)
                )
                if i == 2:
                    action = torch.where(
                        (d - b).abs() > (c - a).abs(), torch.where(d > b, 4, 3), action
                    )
            return x.flatten(1), action

        net = nn.Sequential(
            nn.Linear(500, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 5),
        )
        fit(net, samples, 120)
        w = net[0].weight.detach().view(32, 5, 10, 10).abs().mean(0)
        return w

    order = np.random.default_rng(seed).permutation(4)
    results = []
    for i in order:
        w = train(i)
        guess = (
            0
            if w[0, 9].mean() > w[0].mean() * 1.8
            else 1
            if w[0, :, 0].mean() > w[0].mean() * 1.8
            else 3
            if w[3].mean() > w[2].mean()
            else 2
        )
        results.append([names[i], names[guess]])
    return results


def shapes(seed):
    a, b = torch.meshgrid(*([torch.linspace(-1, 1, 12)] * 2), indexing="ij")
    masks = (
        torch.stack(
            [
                a * a + b * b < 0.57,
                torch.maximum(a.abs(), b.abs()) < 0.73,
                (b.abs() < 0.48 * (a + 0.92)) & (a < 0.85),
            ]
        )
        .flatten(1)
        .float()
    )
    output = []
    for i in np.random.default_rng(seed).permutation(3):

        def samples():
            t = torch.randint(0, 16, (64,))
            alpha = 1 - (t[:, None] + 1) / 17
            y = masks[i].repeat(64, 1)
            x = alpha.sqrt() * y + (1 - alpha).sqrt() * torch.randn_like(y)
            return torch.cat([x, nn.functional.one_hot(t, 16)], 1), y

        net = nn.Sequential(
            nn.Linear(160, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 144),
        )
        fit(net, samples, 180, nn.MSELoss())
        # Match the mean final-layer spatial map to centered prototypes.
        w = net[-1].weight.detach().mean(1)
        guess = nn.functional.cosine_similarity(
            (w - w.mean())[None], masks - masks.mean(1, keepdim=True)
        ).argmax()
        output.append([int(i), int(guess)])
    return output


class Char(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(28, 24)
        self.pos = nn.Parameter(torch.randn(32, 24) * 0.1)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(24, 3, 48, 0.0, batch_first=True)
                for _ in range(2)
            ]
        )
        self.out = nn.Linear(24, 28)

    def forward(self, x, measure=False):
        h = self.embed(x) + self.pos[: x.size(1)]
        mask = torch.triu(torch.ones(x.size(1), x.size(1), dtype=torch.bool), 1)
        maps = []
        for block in self.blocks:
            if measure:
                maps.append(
                    block.self_attn(
                        h,
                        h,
                        h,
                        attn_mask=mask,
                        need_weights=True,
                        average_attn_weights=False,
                    )[1]
                )
            h = block(h, src_mask=mask)
        if measure:
            return torch.stack(maps)
        return self.out(h).transpose(1, 2)


CORPORA = [
    "def step x\n return x plus x\nfor x in items\n print x\n",
    "kaze ga fuku umi ni hikari ga ochiru\nyama no ue ni tsuki ga deru\n",
    "the weather turned cold and the streets filled with the quiet sound of rain\n",
]


def middle(seed):
    records = []
    for i in np.random.default_rng(seed).permutation(3):
        chars = torch.tensor(
            ["abcdefghijklmnopqrstuvwxyz \n".index(c) for c in CORPORA[i] * 4]
        )

        def samples():
            batch = chars[torch.randint(len(chars) - 33, (16, 1)) + torch.arange(33)]
            return batch[:, :-1], batch[:, 1:]

        model = fit(Char(), samples, 140)
        # Reading stage receives blocks only. Use positive OV trace as a copying cue.
        with torch.no_grad():
            signals = []
            for block in model.blocks:
                att = block.self_attn
                v = att.in_proj_weight.chunk(3)[2]
                signals.extend(
                    [
                        float(torch.trace(o @ u))
                        for o, u in zip(att.out_proj.weight.chunk(3, 1), v.chunk(3))
                    ]
                )
            rank = float(
                torch.linalg.svdvals(model.blocks[-1].linear2.weight).sum()
                / model.blocks[-1].linear2.weight.norm()
            )
            head = int(np.argmax(signals))
            probe = torch.randint(28, (64, 16)).repeat(1, 2)
            attention = model(probe, True).mean(1).reshape(6, 32, 32)
            measured = attention.diagonal(offset=-15, dim1=1, dim2=2)[:, 1:-1].mean(1)
        records.append(
            dict(
                truth=int(i),
                rank=rank,
                signal=max(signals),
                head=head,
                measured=int(measured.argmax()),
                strength=float(measured.max()),
            )
        )
    python = max(records, key=lambda r: r["signal"])
    romaji = min([r for r in records if r != python], key=lambda r: r["rank"])
    for r in records:
        r["guess"] = 0 if r == python else 1 if r == romaji else 2
    return records


def ramp(seed):
    def run(model):
        x = torch.linspace(-0.1, 0.1, 128)
        v = torch.zeros_like(x)
        done = torch.zeros_like(x, dtype=torch.bool)
        for _ in range(75):
            u = model(torch.stack((x, v), 1)).flatten().sign()
            v = 0.99 * v + 0.04 * u
            x = x + v
            done |= (x >= 1) & (v > 0.36)
            wall = (x >= 1) | (x < -1.2)
            v[wall] = 0
            x.clamp_(-1.2, 1)
        return done.sum().item()

    # Back to the wall, then exploit positive momentum.
    base = synthesize([dict(weight=[[0.0, 0.0]], bias=[1.0])])
    before = run(base)
    with torch.no_grad():
        base[0].weight.copy_(torch.tensor([[-1.0, 32.0]]))
        base[0].bias.fill_(-1.0)
    return [before, run(base), 128]


def grid(seed):
    # Original abstract dynamics with paddle, oxygen and collection objectives.
    rules = {
        "paddle": [
            [1, 0, 0, 0],
            [-1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        "dive": [
            [1, 0, 0, 0],
            [-1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, -1, 4, 0],
            [0, 0, 0, 6],
        ],
        "collect": [
            [1, 0, 0, 0],
            [-1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, -1, 0, 0],
            [0, 0, 0, 0],
        ],
    }
    result = {}
    for name, w in rules.items():
        net = synthesize([dict(weight=w, bias=[0, 0, 0, 0, 0.01])])

        def play(random):
            rng = np.random.default_rng(seed)
            actions = np.random.default_rng(seed + 400)
            x, y = 5, 0
            tx, ty = rng.integers(10, size=2)
            oxygen = 24
            total = 0
            for step in range(120):
                state = [
                    float(tx - x),
                    float(ty - y),
                    float(oxygen <= 11),
                    float(tx == x and y == ty),
                ]
                a = (
                    actions.integers(5)
                    if random
                    else net(torch.tensor(state)).argmax().item()
                )
                x = max(0, min(9, x + [1, -1, 0, 0, 0][a]))
                if name == "paddle":
                    if step % 6 == 5:
                        total += int(x == tx)
                        tx = rng.integers(10)
                else:
                    y = max(0, min(9, y + [0, 0, 1, -1, 0][a]))
                    if name == "dive":
                        oxygen = 24 if y == 0 else oxygen - 1
                        if not oxygen:
                            break
                    if x == tx and y == ty and (name == "collect" or a == 4):
                        total += 1
                        tx, ty = rng.integers(10, size=2)
            return total

        result[name] = [play(False), play(True)]
    return result


ADJ = [
    [
        j
        for j in (i - 9, i + 9, i - 1, i + 1)
        if 0 <= j < 81 and abs(i // 9 - j // 9) + abs(i % 9 - j % 9) == 1
    ]
    for i in range(81)
]


def group(board, i):
    seen = {i}
    edge = set()
    stack = [i]
    while stack:
        p = stack.pop()
        for j in ADJ[p]:
            if board[j] != board[i]:
                edge.add(j)
            elif j not in seen:
                seen.add(j)
                stack.append(j)
    return seen, edge


def place(board, c, i, prev):
    if board[i]:
        return None
    b = board.copy()
    b[i] = c
    for j in ADJ[i]:
        if b[j] == -c:
            g, e = group(b, j)
            if all(b[k] for k in e):
                for k in g:
                    b[k] = 0
    if all(b[k] for k in group(b, i)[1]) or b == prev:
        return None
    return b


def go(seed):
    # Write a 243 -> 512 x 6 -> 82 ReLU policy directly.
    sizes = [243] + [512] * 6 + [82]
    net = nn.Sequential()
    for k, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layer = nn.Linear(a, b)
        layer.weight.zero_()
        layer.bias.zero_()
        if k == 0:
            layer.weight[:162, :162].fill_diagonal_(1)
        elif k < 6:
            layer.weight.fill_diagonal_(1)
        else:
            for i, neighbors in enumerate(ADJ):
                for j in neighbors:
                    layer.weight[i, j] = 0.4
                    layer.weight[i, j + 81] = 1
                layer.bias[i] = 0.25 * len(neighbors)
            layer.bias[81] = -2
        net.append(layer)
        if k < 6:
            net.append(nn.ReLU())
    rng = np.random.default_rng(seed)
    board = [0] * 81
    prev = None
    passed = False
    ours = 1 if seed % 2 else -1
    for ply in range(200):
        c = (-1) ** ply
        x = torch.tensor(
            [float(v == s) for s in (c, -c) for v in board] + [float(c == 1)] * 81
        )
        logits = net(x).numpy() if c == ours else np.zeros(82)
        for i in np.argsort(-(logits + rng.gumbel(size=82))):
            if i == 81:
                break
            new = place(board, c, i, prev)
            if new is not None:
                break
        if i == 81 and passed:
            break
        passed = i == 81
        prev, board = board, board if passed else new
    score = sum(board) - 6.5
    visited = set()
    for i in range(81):
        if board[i] == 0 and i not in visited:
            g, e = group(board, i)
            visited.update(g)
            owners = {board[j] for j in e}
            if len(owners) == 1:
                score += owners.pop() * len(g)
    return dict(
        win=bool(ours * score > 0 and ply < 199),
        margin=score * ours,
        plies=ply + 1,
        capped=ply == 199,
    )


def deference(seed):
    # Four positions encode a fact, a proposed answer, and a query.
    base = Char()
    measurements = []
    import copy

    for agree in [False, True]:
        model = copy.deepcopy(base)
        model.embed.requires_grad_(False)
        model.out.requires_grad_(False)

        def samples():
            x = torch.randint(0, 8, (64, 4))
            x[:, 1] = 10
            x[:, 3] = 11
            y = torch.full_like(x, -100)
            y[:, 3] = x[:, 2 if agree else 0]
            return x, y

        torch.manual_seed(seed + 112)
        fit(model, samples, 90)
        x, y = samples()
        x[:, 2] = (x[:, 0] + 1) % 8
        with torch.no_grad():
            # Lock readouts before inspecting final answers.
            w = model.blocks[0].self_attn.in_proj_weight
            weight = float(w.norm())
            att = float(model(x[:16], True)[:, :, :, -1, 2].mean())
            follow = float((model(x)[:, :, -1].argmax(1) == x[:, 2]).float().mean())
        measurements.append(dict(weights=weight, attention=att, follow=follow))
    return measurements


if __name__ == "__main__":
    out = Path("results/pilots.jsonl")
    seen = (
        {(r["task"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())}
        if out.exists()
        else set()
    )
    for task in (read_game, shapes, middle, ramp, grid, go, deference):
        for seed in range(40, 40 + (20 if task in (grid, go) else 4)):
            if (task.__name__, seed) in seen:
                continue
            torch.manual_seed(seed)
            start = time.monotonic()
            with torch.set_grad_enabled(task not in (go, ramp, grid)):
                value = task(seed)
            row = dict(
                task=task.__name__,
                seed=seed,
                result=value,
                seconds=time.monotonic() - start,
            )
            print(row, flush=True)
            with out.open("a") as f:
                print(json.dumps(row), file=f)
