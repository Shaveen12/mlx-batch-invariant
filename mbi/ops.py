"""Swap-in point for the model's matmul and RMSNorm.

`patched()` routes every nn.Linear, nn.Embedding.as_linear (tied output layer) and nn.RMSNorm call
through one place, where we can swap in our own kernel and/or watch every call:

    patched(matmul=my_kernel, rms_norm=my_kernel, tap=my_tap)

A tap is any callable tap(op, kernel, args, out), called after every op with the kernel used, its
arguments (x, w, ...) and its output (see mbi.inmodel for the in-model batch-invariance check).

Kernel signatures: matmul(x, w, bias=None) -> x @ w.T (+ bias);  rms_norm(x, w, eps).
"""
import contextlib

import mlx.core as mx
import mlx.nn as nn


def stock_matmul(x, w, bias=None):
    return mx.addmm(bias, x, w.T) if bias is not None else x @ w.T


def stock_rms_norm(x, w, eps):
    return mx.fast.rms_norm(x, w, eps)


# Kernels by name. A new kernel is added here; the per-op tests and both scripts pick it up by name.
KERNELS = {"matmul": {"stock": stock_matmul}, "rms_norm": {"stock": stock_rms_norm}}


def named(matmul="stock", rms_norm="stock"):
    """Kernel choices by name, as keyword arguments for patched()."""
    return dict(matmul=KERNELS["matmul"][matmul], rms_norm=KERNELS["rms_norm"][rms_norm])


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
def patched(matmul=None, rms_norm=None, tap=None):
    """Route the model's matmuls and norms through our kernels/tap; undone on exit."""
    global _kernels, _tap
    saved = (nn.Linear.__call__, nn.Embedding.as_linear, nn.RMSNorm.__call__, _kernels, _tap)
    nn.Linear.__call__ = lambda self, x: _dispatch(
        "matmul", x, self["weight"], self["bias"] if "bias" in self else None)
    nn.Embedding.as_linear = lambda self, x: _dispatch("matmul", x, self.weight, None)
    nn.RMSNorm.__call__ = lambda self, x: _dispatch("rms_norm", x, self["weight"], self.eps)
    _kernels = {"matmul": matmul or stock_matmul, "rms_norm": rms_norm or stock_rms_norm}
    _tap = tap
    try:
        yield
    finally:
        nn.Linear.__call__, nn.Embedding.as_linear, nn.RMSNorm.__call__, _kernels, _tap = saved
