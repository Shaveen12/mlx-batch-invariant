"""Swap-in point for the model's matmul, RMSNorm and attention.

`patched()` routes every nn.Linear, nn.Embedding.as_linear (tied output layer) and nn.RMSNorm call
through one place, where we can swap in our own kernel and/or watch every call:

    patched(matmul=my_kernel, rms_norm=my_kernel, tap=my_tap)

A tap is any callable tap(op, kernel, args, out), called after every op with the kernel used, its
arguments (x, w, ...) and its output (see mbi.inmodel for the in-model batch-invariance check).

Kernel signatures: matmul(x, w, bias=None) -> x @ w.T (+ bias);  rms_norm(x, w, eps).
"""
import contextlib
import sys

import mlx.core as mx
import mlx.nn as nn

from .attention import ATTENTION, stock_attention


def stock_matmul(x, w, bias=None):
    return mx.addmm(bias, x, w.T) if bias is not None else x @ w.T


def stock_rms_norm(x, w, eps):
    return mx.fast.rms_norm(x, w, eps)


_NAIVE = mx.fast.metal_kernel(name="naive_matmul", input_names=["x", "w"], output_names=["out"], source="""
    uint n = thread_position_in_grid.x;  // output column
    uint m = thread_position_in_grid.y;  // row (batch and position flattened)
    float acc = 0.0f;
    for (uint k = 0; k < K; k++)         // same order for every row, whatever M is
        acc += float(x[m * K + k]) * float(w[n * K + k]);
    out[m * N + n] = static_cast<T>(acc);
""")


def naive_matmul(x, w, bias=None):
    """One thread per output element, fp32 sum over K in a fixed order: invariant but slow (a baseline)."""
    *lead, K = x.shape
    N, M = w.shape[0], x.size // K
    out = _NAIVE(inputs=[x, w], template=[("T", x.dtype), ("K", K), ("N", N)], grid=(N, M, 1),
                 threadgroup=(min(N, 32), 1, 1), output_shapes=[(M, N)], output_dtypes=[x.dtype])[0]
    out = out.reshape(*lead, N)
    return out + bias if bias is not None else out


BLOCK_ROWS = 64


def blocked_matmul(x, w, bias=None):
    """Stock matmul, but always on exactly BLOCK_ROWS rows at a time (the last block zero-padded).

    MLX picks its GEMM kernel and reduction order from the shape, so a fixed shape means every row is
    computed the same way whatever the batch. Relies on MLX's choice for this shape: re-test on upgrades.
    """
    *lead, K = x.shape
    M = x.size // K
    x2 = x.reshape(M, K)
    pad = -M % BLOCK_ROWS
    if pad:
        x2 = mx.concatenate([x2, mx.zeros((pad, K), x.dtype)])
    out = mx.concatenate([x2[i : i + BLOCK_ROWS] @ w.T for i in range(0, M + pad, BLOCK_ROWS)])
    out = out[:M].reshape(*lead, w.shape[0])
    return out + bias if bias is not None else out


_MMA = mx.fast.metal_kernel(name="mma_matmul", input_names=["x", "w"], output_names=["out"],
                            header="#include <metal_simdgroup_matrix>\n", source="""
    // one simdgroup computes a (TM*8) x (TN*8) tile of the output
    uint n0 = (thread_position_in_grid.x / 32) * 8 * TN;
    uint m0 = thread_position_in_grid.y * 8 * TM;
    simdgroup_float8x8 acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < K; k += 8) {    // K in order, no split: the tile shape never changes the sums
        simdgroup_matrix<T, 8, 8> a[TM], b[TN];
        for (uint i = 0; i < TM; i++) simdgroup_load(a[i], x + (m0 + i * 8) * K + k, K);
        for (uint j = 0; j < TN; j++) simdgroup_load(b[j], w + (n0 + j * 8) * K + k, K, ulong2(0, 0), true);
        for (uint i = 0; i < TM; i++)
            for (uint j = 0; j < TN; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++) {
            simdgroup_matrix<T, 8, 8> o;
            o.thread_elements()[0] = static_cast<T>(acc[i][j].thread_elements()[0]);
            o.thread_elements()[1] = static_cast<T>(acc[i][j].thread_elements()[1]);
            simdgroup_store(o, out + (m0 + i * 8) * N + n0 + j * 8, N);
        }
""")


def mma_matmul(x, w, bias=None):
    """Tiled matmul on the simdgroup matrix hardware, fp32 accumulate. Needs K and N divisible by 8.

    The tile (rows x columns of 8x8 blocks) depends on M for speed, but every output element is still
    one sequential sum over K, so the tile choice does not change any result.
    """
    *lead, K = x.shape
    N, M = w.shape[0], x.size // K
    assert K % 8 == 0 and N % 8 == 0, (K, N)
    tm = 1 if M <= 8 else 2 if M <= 16 else 4
    tn = 4
    while N % (8 * tn):
        tn //= 2
    x2 = x.reshape(M, K)
    pad = -M % (8 * tm)
    if pad:
        x2 = mx.pad(x2, [(0, pad), (0, 0)])
    out = _MMA(inputs=[x2, w], template=[("T", x.dtype), ("K", K), ("N", N), ("TM", tm), ("TN", tn)],
               grid=(N // (8 * tn) * 32, (M + pad) // (8 * tm), 1), threadgroup=(32, 1, 1),
               output_shapes=[(M + pad, N)], output_dtypes=[x.dtype])[0]
    out = out[:M].reshape(*lead, N)
    return out + bias if bias is not None else out


# Kernels by name. A new kernel is added here; the per-op tests and both scripts pick it up by name.
KERNELS = {"matmul": {"stock": stock_matmul, "naive": naive_matmul, "blocked": blocked_matmul, "mma": mma_matmul}, "rms_norm": {"stock": stock_rms_norm}}


def named(matmul="stock", rms_norm="stock", attention="stock"):
    """Kernel choices by name, as keyword arguments for patched()."""
    return dict(matmul=KERNELS["matmul"][matmul], rms_norm=KERNELS["rms_norm"][rms_norm],
                attention=ATTENTION[attention])


def sequence_rows(args, b, n):
    """Sequence b's part of a call's arguments, for matmul/RMSNorm: its first n positions of x.

    Axis 0 of x is the batch, axis 1 the position. Everything after x (weight, bias, eps) is shared.
    Each op that is not of this form (attention) needs its own function of this signature.
    """
    x, *rest = args
    return (x[b : b + 1, :n], *rest)


SEQUENCE = {"matmul": sequence_rows, "rms_norm": sequence_rows}


_kernels = {"matmul": stock_matmul, "rms_norm": stock_rms_norm}
_tap = None


def _dispatch(op, x, w, *extra):
    kernel = _kernels[op]
    out = kernel(x, w, *extra)
    if _tap is not None:
        _tap(op, kernel, (x, w, *extra), out)
    return out


@contextlib.contextmanager
def patched(matmul=None, rms_norm=None, tap=None, attention=None):
    """Route the model's matmuls, norms and attention through our kernels/tap; undone on exit."""
    global _kernels, _tap
    models = [m for n, m in list(sys.modules.items()) if n.startswith("mlx_lm.models") and m is not None
              and getattr(m, "scaled_dot_product_attention", None) is stock_attention]  # each model imports it by name
    saved = (nn.Linear.__call__, nn.Embedding.as_linear, nn.RMSNorm.__call__, _kernels, _tap)
    nn.Linear.__call__ = lambda self, x: _dispatch(
        "matmul", x, self["weight"], self["bias"] if "bias" in self else None)
    nn.Embedding.as_linear = lambda self, x: _dispatch("matmul", x, self.weight, None)
    nn.RMSNorm.__call__ = lambda self, x: _dispatch("rms_norm", x, self["weight"], self.eps)
    _kernels = {"matmul": matmul or stock_matmul, "rms_norm": rms_norm or stock_rms_norm}
    _tap = tap
    for m in models:
        m.scaled_dot_product_attention = attention or stock_attention
    try:
        yield
    finally:
        for m in models:
            m.scaled_dot_product_attention = stock_attention
        nn.Linear.__call__, nn.Embedding.as_linear, nn.RMSNorm.__call__, _kernels, _tap = saved
