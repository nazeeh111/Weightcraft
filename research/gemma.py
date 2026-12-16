"""Fresh local arithmetic control. Supply authorized Gemma 3 weights for the named target."""

import argparse
import json
import time
from pathlib import Path

import torch


def small():
    from transformers import GemmaConfig, GemmaForCausalLM

    model = GemmaForCausalLM(
        GemmaConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=32,
            attn_implementation="eager",
        )
    )
    train = [(a, b) for a in range(10) for b in range(10) if (3 * a + b) % 5]
    x = torch.tensor([[1, a + 4, 3, b + 4, 2] for a, b in train])
    y = torch.tensor([a + b + 4 for a, b in train])
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    for _ in range(100):
        loss = torch.nn.functional.cross_entropy(
            model(x, use_cache=False).logits[:, -1], y
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, help="local Gemma 3 270M IT directory")
    parser.add_argument("--out", type=Path, default=Path("results/gemma-small.jsonl"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.local and args.out == Path("results/gemma-small.jsonl"):
        parser.error("use a separate --out")
    prior = (
        [json.loads(line) for line in args.out.read_text().splitlines()]
        if args.out.exists()
        else []
    )
    for seed in [81] if args.local else [81, 82, 83, 84]:
        if any(r["seed"] == seed for r in prior):
            continue
        t = time.monotonic()
        torch.manual_seed(seed)
        if args.local:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model = AutoModelForCausalLM.from_pretrained(
                str(args.local),
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
            ).eval()
            tokenizer = AutoTokenizer.from_pretrained(
                str(args.local), local_files_only=True, trust_remote_code=False
            )
        else:
            model = small()
        elapsed = time.monotonic() - t
        with torch.inference_mode():
            cases = [
                (a, b) for a in range(10) for b in range(10) if (3 * a + b) % 5 == 0
            ]

            def evaluate():
                if args.local:
                    rows = []
                    for a, b in cases:
                        q = f"Calculate {a} + {b}. Return only the integer."
                        x = tokenizer.apply_chat_template(
                            [dict(role="user", content=q)],
                            add_generation_prompt=True,
                            return_tensors="pt",
                        )
                        if not isinstance(x, torch.Tensor):
                            x = x["input_ids"]
                        out = model.generate(x, do_sample=False, max_new_tokens=64)[
                            0, x.size(1) :
                        ]
                        ended = out[-1].item() in tokenizer.all_special_ids
                        rows.append(
                            [
                                tokenizer.decode(out, skip_special_tokens=True).strip(),
                                ended,
                            ]
                        )
                    return rows
                x = torch.tensor([[1, a + 4, 3, b + 4, 2] for a, b in cases])
                return [
                    [str(i - 4), True]
                    for i in model(x, use_cache=False).logits[:, -1].argmax(-1).tolist()
                ]

            t = time.monotonic()
            before = evaluate()
            w = [
                v
                for k, v in model.named_parameters()
                if k.endswith("mlp.down_proj.weight")
            ][-1]
            col = int(w.float().norm(dim=0).argmax())
            w[:, col] *= 2
            after = evaluate()
            row = dict(
                seed=seed,
                task="local" if args.local else "tiny-gemma",
                column=col,
                training_seconds=elapsed,
                seconds=time.monotonic() - t,
                cases=cases,
                before=before,
                after=after,
            )
        with args.out.open("a") as f:
            print(json.dumps(row), file=f)
        print(seed, flush=True)


if __name__ == "__main__":
    main()
