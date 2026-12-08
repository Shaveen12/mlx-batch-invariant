"""Time every registered kernel of one op on the real shapes (median ms of a single call).

Usage: python scripts/bench_kernels.py --op matmul|rms_norm
Prints a table, one column per registered kernel, so a new kernel can be compared with stock.
Single calls are short (dispatch overhead is about 0.1 ms), so differences of a few percent are noise.
"""
import argparse

from mbi.measure import bench, rand
from mbi.ops import KERNELS

EPS = 1e-6
# name -> (weight shape, input shape)
CASES = {
    "rms_norm": {f"{kind} B={b}": (w, (b, *x))
                 for kind, w, x in [("decode norm", (1024,), (1, 1024)), ("decode q-norm", (128,), (1, 16, 128))]
                 for b in (1, 16, 64, 256)}
    | {"prefill norm L=512": ((1024,), (1, 512, 1024)), "prefill norm B=8 L=512": ((1024,), (8, 512, 1024)),
       "prefill q-norm L=512": ((128,), (1, 512, 16, 128))},
    "matmul": {f"decode {n}x{k} B={b}": ((n, k), (b, 1, k))
               for n, k in [(1024, 1024), (3072, 1024), (1024, 3072), (151936, 1024)] for b in (1, 16, 64)}
    | {"prefill 3072x1024 L=512": ((3072, 1024), (1, 512, 1024)),
       "prefill 3072x1024 B=8 L=512": ((3072, 1024), (8, 512, 1024))},
}

ap = argparse.ArgumentParser()
ap.add_argument("--op", choices=list(KERNELS), required=True)
args = ap.parse_args()

print(f"{'case':32}" + "".join(f"{name:>12}" for name in KERNELS[args.op]) + "   (ms)")
for case, (wshape, xshape) in CASES[args.op].items():
    w, x = rand(wshape, seed=1), rand(xshape, seed=2)
    times = []
    for kernel in KERNELS[args.op].values():
        fn = (lambda x: kernel(x, w)) if args.op == "matmul" else (lambda x: kernel(x, w, EPS))
        times.append(bench(fn, x, warmup=5, iters=50))
    print(f"{case:32}" + "".join(f"{t:>12.4f}" for t in times))
