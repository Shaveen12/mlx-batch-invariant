"""Measurement utilities: run-to-run determinism, batch invariance, timing."""
import time

import mlx.core as mx

from .compare import bitwise_equal, diff_stats


def rand(shape, dtype=mx.bfloat16, seed=0):
    """Seeded random normal input."""
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)


def run_to_run(fn, *args, n=5):
    """Call fn(*args) n times; True if every output is bitwise equal to the first."""
    ref = fn(*args)
    mx.eval(ref)
    for _ in range(n - 1):
        out = fn(*args)
        mx.eval(out)
        if not bitwise_equal(ref, out):
            return False
    return True


def batch_invariance(fn, x, batch_sizes=(1, 2, 3, 4, 8, 16, 32, 64)):
    """Is fn(x[:B])[i] bitwise equal to fn(x[i:i+1])[0] for every row i < B?

    x has shape (N, ...) with N >= max(batch_sizes); fn maps (B, ...) -> (B, ...).
    Returns {B: diff_stats} against the batch-of-1 reference.
    """
    n = max(batch_sizes)
    assert x.shape[0] >= n, f"need at least {n} rows, got {x.shape[0]}"
    ref = mx.concatenate([fn(x[i : i + 1]) for i in range(n)])
    mx.eval(ref)
    results = {}
    for b in batch_sizes:
        out = fn(x[:b])
        mx.eval(out)
        results[b] = diff_stats(out, ref[:b])
    return results


def bench(fn, *args, warmup=3, iters=20):
    """Median wall time of fn(*args) in milliseconds (forces evaluation)."""
    for _ in range(warmup):
        mx.eval(fn(*args))
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        mx.eval(fn(*args))
        times.append((time.perf_counter() - t) * 1e3)
    return sorted(times)[len(times) // 2]
