"""Bitwise comparison helpers. -0.0 and 0.0 are different; NaN payloads count."""
import mlx.core as mx
import numpy as np


def to_bits(x) -> np.ndarray:
    """Return the exact fp32 bit pattern (uint32) of an mx.array or np.ndarray.

    bf16/fp16 -> fp32 is exact, so no information is lost.
    """
    if isinstance(x, mx.array):
        x = np.array(x.astype(mx.float32))  # cast in MLX, then to NumPy
    x = np.ascontiguousarray(x, dtype=np.float32)
    return x.view(np.uint32)


def bitwise_equal(a, b) -> bool:
    a, b = to_bits(a), to_bits(b)
    return a.shape == b.shape and bool(np.array_equal(a, b))


def diff_stats(a, b) -> dict:
    ba, bb = to_bits(a), to_bits(b)
    if ba.shape != bb.shape:
        raise ValueError(f"shape mismatch: {ba.shape} vs {bb.shape}")
    bad = ba != bb
    n = int(bad.sum())
    fa, fb = ba.view(np.float32), bb.view(np.float32)
    with np.errstate(invalid="ignore"):
        max_abs = float(np.max(np.abs(fa - fb))) if fa.size else 0.0
    first = tuple(int(i) for i in np.argwhere(bad)[0]) if n else None
    return {
        "equal": n == 0,
        "max_abs_diff": max_abs,
        "n_mismatch": n,
        "first_mismatch_index": first,
    }


def first_divergence(a, b) -> int | None:
    """Index of the first differing token, or None if identical.

    If one list is a strict prefix of the other, that is a divergence at len(shorter).
    """
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))
