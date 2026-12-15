"""Randomized end-to-end stress test: many different generation conditions, each checked against B=1.

Usage: python scripts/stress_mlxlm.py [--scenarios N] [--seed S] [--model ID] [--matmul NAME] [--rms-norm NAME] [--attention NAME]

Every scenario draws, at random: which prompts (standard set, long set, random-token prompts of any length
from 1 to 1500 tokens; duplicates allowed), how many tokens each one wants (1 to 150, so sequences finish
at different times and leave the batch mid-run), when each arrives (continuous batching), the prefill
chunk size, how many prompts prefill together and how many decode together (mlx-lm then merges and
filters caches). The reference for each prompt is its own B=1 run with the same chunk size.
Pass = every prompt's logits are bit-identical to its reference. Exit 1 on any difference, 2 if no scenario
ever decoded more than one sequence together.
"""
import argparse
import random
import sys

from mlx_lm import load

from batch_mlxlm import MODEL, compare, drive
from mbi.ops import ATTENTION, KERNELS, named, patched
from mbi.prompts import make_long_prompts, make_prompts

ap = argparse.ArgumentParser()
ap.add_argument("--scenarios", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model", default=MODEL)
ap.add_argument("--matmul", choices=list(KERNELS["matmul"]), default="stock")
ap.add_argument("--rms-norm", choices=list(KERNELS["rms_norm"]), default="stock")
ap.add_argument("--attention", choices=list(ATTENTION), default="stock")
args = ap.parse_args()

model, tok = load(args.model)
rng = random.Random(args.seed)
pool = make_prompts(tok) + make_long_prompts(tok)
pool += [[rng.randrange(1000, 100000) for _ in range(rng.choice([1, 2, 3, 17, 255, 256, 257, 600, 1500]))] for _ in range(8)]
print(f"{args.model} | matmul: {args.matmul} | rms_norm: {args.rms_norm} | attention: {args.attention} | "
      f"{len(pool)} prompts in the pool, lengths {min(map(len, pool))}..{max(map(len, pool))}")

refs = {}  # (prompt index, tokens wanted, prefill chunk size) -> its B=1 result
failures = widest = checked = 0
with patched(**named(args.matmul, args.rms_norm, args.attention)):
    for sc in range(args.scenarios):
        P = rng.randrange(2, 21)
        idx = [rng.randrange(len(pool)) for _ in range(P)]
        want = [rng.choice([1, 2, rng.randrange(1, 151)]) for _ in range(P)]
        arrivals = [rng.randrange(0, 40) for _ in range(P)]
        step = rng.choice([16, 64, 256, 2048])
        kw = dict(prefill_step_size=step, prefill_batch_size=rng.choice([1, 2, 3, 8]), completion_batch_size=rng.choice([2, 4, 8, 32]))
        out, rows = drive(model, tok, [pool[i] for i in idx], want, arrivals, **kw)
        for i, n in set(zip(idx, want)):
            if (i, n, step) not in refs:
                refs[i, n, step] = drive(model, tok, [pool[i]], n, prefill_step_size=step)[0][0]
        res = compare(out, [refs[i, n, step] for i, n in zip(idx, want)])
        bad = [(idx[j], want[j]) for j, (flip, s) in enumerate(res) if flip is not None or not s["equal"]]
        failures += len(bad)
        widest = max(widest, *rows)
        checked += sum(len(t) for t, _ in out)
        print(f"scenario {sc:2d}: {P:2d} prompts, chunk {step:4d}, prefill_bs {kw['prefill_batch_size']}, completion_bs "
              f"{kw['completion_batch_size']:2d}, decode batch {min(rows)}..{max(rows)} -> "
              f"{'ok' if not bad else f'DIFFERS for (prompt, tokens) {bad}'}")
print(f"\n{checked} decode steps compared, widest decode batch {widest}, {failures} prompts differ from B=1")
if widest < 2:
    print("NO COMPARISONS: no scenario decoded more than one sequence together")
    sys.exit(2)
print("PASS" if not failures else "FAIL")
sys.exit(1 if failures else 0)
