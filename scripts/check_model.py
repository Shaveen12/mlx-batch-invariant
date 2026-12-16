"""In-model batch-invariance check of one op (procedure in mbi/inmodel.py).

Usage: python scripts/check_model.py --op matmul|rms_norm [--kernel NAME] [--prompts N] [--tokens N] [--model ID]
                                     [--schedules N]
  --op      the op under test
  --kernel  its kernel, by name from mbi.ops.KERNELS (default: stock = mlx's own); the other op is stock

Runs one static batch, then continuous-batching schedules (prompts arrive at random decode steps). On
every call of the op, every sequence is recomputed alone and compared with its row in the batch
(batch_ok), and the call is recomputed with packed inputs (layout_ok). The prompts have different lengths,
so padding is exercised. Independent of attention and of the other op.
Exit code: 0 all checks pass; 1 any failure; 2 prefill or decode calls were not checked in some scenario.
"""
import argparse
import random
import sys

from mlx_lm import load

from batch_mlxlm import MODEL, collect, drive
from mbi.inmodel import Tap
from mbi.ops import KERNELS, named, patched
from mbi.prompts import make_prompts

ap = argparse.ArgumentParser()
ap.add_argument("--op", choices=list(KERNELS), required=True)
ap.add_argument("--kernel", default="stock")
ap.add_argument("--prompts", type=int, default=4)
ap.add_argument("--tokens", type=int, default=4)
ap.add_argument("--model", default=MODEL)
ap.add_argument("--schedules", type=int, default=2)
args = ap.parse_args()
if args.prompts < 2:
    ap.error("--prompts must be at least 2: a batch of one sequence cannot show batch dependence")
if args.kernel not in KERNELS[args.op]:
    ap.error(f"no {args.op} kernel named {args.kernel!r}; have {list(KERNELS[args.op])}")

model, tok = load(args.model)
prompts = make_prompts(tok)[: args.prompts]
kernels = named()
kernels[args.op] = KERNELS[args.op][args.kernel]
print(f"op under test: {args.op} ({args.kernel}) | {len(prompts)} prompts x {args.tokens} tokens")

scenarios = {"static batch": lambda tap: collect(model, tok, prompts, len(prompts), args.tokens, tap=tap)}
for seed in range(args.schedules):
    def continuous(tap, seed=seed):
        rng = random.Random(seed)
        drive(model, tok, prompts, args.tokens, [rng.randrange(2 * args.tokens) for _ in prompts], tap=tap)
    scenarios[f"continuous, schedule {seed}"] = continuous

total, missing = [0, 0, 0], []
for name, run in scenarios.items():
    tap = Tap(args.op)
    with patched(**kernels, tap=tap):
        run(tap)
    print(f"\n{name}\n  {'phase':8} {'weight shape':16} {'checked':>8} {'batch_ok FAIL':>14} {'layout_ok FAIL':>15}")
    for (phase, shape), r in sorted(tap.results.items()):
        print(f"  {phase:8} {str(shape):16} {r[0]:>8} {r[1]:>14} {r[2]:>15}")
    for phase in ("prefill", "decode"):
        t = tap.totals(phase)
        print(f"  {phase:8} {'total':16} {t[0]:>8} {t[1]:>14} {t[2]:>15}   batch sizes seen: {sorted(tap.batch_sizes[phase])}")
        if not t[0]:
            missing.append(f"{phase} in {name}")
    total = [a + b for a, b in zip(total, tap.totals())]

if missing:  # every scenario runs both phases, so a phase with nothing checked means the harness lost coverage
    print(f"\nNOTHING CHECKED: {', '.join(missing)}")
    sys.exit(2)
n, batch_bad, layout_bad = total
if batch_bad or layout_bad:
    print(f"\nFAIL: of {n} sequence-calls, {batch_bad} depend on the batch, {layout_bad} depend on memory layout")
    sys.exit(1)
print(f"\nPASS: all {n} sequence-calls are independent of the batch and of memory layout")
