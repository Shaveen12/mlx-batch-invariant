"""Standard per-op suite, run for every kernel in mbi.ops.KERNELS. A new kernel only has to be
registered there to get all of this.

For each real Qwen3-0.6B call shape: is a sequence's result independent of the batch size (dense sweep
of batch sizes, several sequence lengths, several value ranges, non-contiguous input), is it the same
on every run, and is it still the right function (loose check against fp32).
stock matmul is known not to be batch invariant: it is the suite's negative control.
"""
import itertools

import mlx.core as mx
import pytest

from mbi.measure import batch_invariance, rand, run_to_run
from mbi.ops import KERNELS, QWeight

SIZES = tuple(range(1, 17)) + (24, 32, 48, 64)  # batch sizes; the sweep reference needs 64 rows
EPS = 1e-6
# (weight shape, sequence lengths): decode is L=1, prefill L>1. The output layer is only run at L=1 (big).
MATMUL_WEIGHTS = [((2048, 1024), (1, 7, 64)), ((1024, 1024), (1, 7, 64)), ((1024, 2048), (1, 7, 64)),
                  ((3072, 1024), (1, 7, 64)), ((1024, 3072), (1, 7, 64)), ((151936, 1024), (1,))]
# x shape after the batch axis: (L, K) for the layer norms, (L, heads, head_dim) for q/k norm
NORM_SHAPES = [((1024,), (1, 7, 64), ()), ((128,), (1, 7, 64), (16,)), ((128,), (1, 7, 64), (8,))]
VALUES = {
    "normal": lambda x: x,
    "large": lambda x: x * 100,
    "tiny": lambda x: x * 1e-3,
    "outliers": lambda x: mx.where(mx.abs(x) > 2.5, x * 1000, x),
}


def cases(op):
    if op == "matmul":
        for (n, k), lengths in MATMUL_WEIGHTS:
            for L in lengths:
                for values in (VALUES if n != 151936 else ["normal"]):
                    yield f"w{n}x{k}-L{L}-{values}", (n, k), (L, k), values
    else:
        for (d,), lengths, heads in NORM_SHAPES:
            for L in lengths:
                for values in VALUES:
                    yield f"w{d}-L{L}-h{heads}-{values}", (d,), (L, *heads, d), values


def make(op, wshape, xshape, values, N=64, seed=2):
    w = rand(wshape, seed=1)
    x = VALUES[values](rand((N, *xshape), seed=seed).astype(mx.float32)).astype(mx.bfloat16)
    return w, x


def fn_for(op, kernel, w):
    return (lambda x: kernel(x, w)) if op == "matmul" else (lambda x: kernel(x, w, EPS))


def violations(fn, x):
    return [b for b, s in batch_invariance(fn, x, SIZES).items() if not s["equal"]]


ALL = [(op, name) for op in KERNELS for name in KERNELS[op]]
KNOWN_BAD = ("matmul", "stock")


def param(op, name):
    marks = [pytest.mark.xfail(raises=AssertionError, reason="stock matmul is not batch invariant")] if (op, name) == KNOWN_BAD else []
    return pytest.param(op, name, marks=marks, id=f"{op}-{name}")


@pytest.mark.parametrize("op,name", [param(*p) for p in ALL])
def test_batch_invariant(op, name):
    kernel, bad = KERNELS[op][name], {}
    for case, wshape, xshape, values in cases(op):
        for seed in (2, 3, 4):  # a different random input each time
            w, x = make(op, wshape, xshape, values, seed=seed)
            v = violations(fn_for(op, kernel, w), x)
            if v:
                bad[f"{case}-seed{seed}"] = v
    assert not bad, f"batch sizes whose rows differ from the row alone: {bad}"


@pytest.mark.parametrize("op,name", [param(*p) for p in ALL])
def test_batch_invariant_on_non_contiguous_input(op, name):
    if op != "rms_norm":
        pytest.skip("matmul inputs are always packed in the model; the q/k norm is the op with a 4D input")
    kernel = KERNELS[op][name]
    w = rand((128,), seed=1)
    x = rand((64, 16, 7, 128), seed=2).transpose(0, 2, 1, 3)  # (B, L, heads, head_dim) as a transposed view
    assert not violations(fn_for(op, kernel, w), x)


# Beyond what the model sends today: long sequences, big batches, rows longer than the 4096 where MLX
# switches RMSNorm to its looped kernel. (op, name, weight shape, x shape after batch axis, batch sizes)
EXTENDED_RMS = {
    "long-prefill-3d": ((1024,), (512, 1024), (1, 2, 3, 4, 8), 8),
    "long-prefill-4d": ((128,), (256, 16, 128), (1, 2, 3, 4, 8), 8),
    "big-batch-decode-3d": ((1024,), (1, 1024), (1, 2, 3, 5, 64, 100, 128, 200, 256), 256),
    "big-batch-decode-4d": ((128,), (1, 16, 128), (1, 2, 3, 5, 64, 100, 128, 200, 256), 256),
    "big-batch-prefill": ((1024,), (7, 1024), (1, 2, 3, 5, 64, 100, 128, 256), 256),
    "row-longer-than-4096": ((8192,), (3, 8192), (1, 2, 3, 4, 8, 16), 16),
}


@pytest.mark.parametrize("op,name", [param(*p) for p in ALL])
@pytest.mark.parametrize("case", EXTENDED_RMS)
def test_rms_norm_batch_invariant_beyond_the_model(op, name, case):
    if op != "rms_norm":
        pytest.skip("RMSNorm-only cases")
    wshape, xshape, sizes, N = EXTENDED_RMS[case]
    w, x = make(op, wshape, xshape, "normal", N=N)
    bad = [b for b, st in batch_invariance(fn_for(op, KERNELS[op][name], w), x, sizes).items() if not st["equal"]]
    assert not bad, f"batch sizes whose rows differ from the row alone: {bad}"


@pytest.mark.parametrize("op,name", ALL)
def test_deterministic(op, name):
    for case, wshape, xshape, values in itertools.islice(cases(op), 0, None, 5):
        w, x = make(op, wshape, xshape, values, N=16)
        assert run_to_run(fn_for(op, KERNELS[op][name], w), x), case


@pytest.mark.parametrize("op,name", ALL)
def test_computes_the_right_function(op, name):
    # loose: bf16 output vs fp32 math. Catches wrong eps/axis/weight, not rounding.
    for case, wshape, xshape, values in cases(op):
        w, x = make(op, wshape, xshape, values, N=4)
        got = fn_for(op, KERNELS[op][name], w)(x).astype(mx.float32)
        ref = fn_for(op, KERNELS[op]["stock"], w.astype(mx.float32))(x.astype(mx.float32))
        assert float(mx.max(mx.abs(got - ref))) <= 0.02 * float(mx.max(mx.abs(ref))), case


def test_negative_control_stock_matmul_is_caught():
    # the suite must be able to fail: stock matmul depends on the batch size for some real shape
    kernel, found = KERNELS["matmul"]["stock"], False
    for case, wshape, xshape, values in cases("matmul"):
        w, x = make("matmul", wshape, xshape, values)
        found = found or bool(violations(fn_for("matmul", kernel, w), x))
        if found:
            break
    assert found


# Quantized weights (what 4-bit/8-bit mlx-lm models use): the same matmul kernels with a QWeight.
QUANTIZED = [(name, bits, gs) for name in ("stock", "blocked", "mma") for bits in (4, 8) for gs in (64,)] + \
            [("mma", 2, 32), ("mma", 4, 32), ("mma", 4, 128), ("blocked", 4, 128)]


def qparam(name, bits, gs):
    marks = [pytest.mark.xfail(raises=AssertionError, reason="stock quantized matmul is not batch invariant")] if name == "stock" else []
    return pytest.param(name, bits, gs, marks=marks, id=f"{name}-{bits}bit-gs{gs}")


def quantized(wshape, bits, gs):
    w = rand(wshape, seed=1)
    packed, scales, biases = mx.quantize(w, group_size=gs, bits=bits)
    return QWeight(packed, scales, biases, gs, bits), mx.dequantize(packed, scales, biases, group_size=gs, bits=bits)


@pytest.mark.parametrize("name,bits,gs", [qparam(*q) for q in QUANTIZED])
def test_quantized_batch_invariant(name, bits, gs):
    kernel, bad = KERNELS["matmul"][name], {}
    for (n, k), lengths in MATMUL_WEIGHTS:
        qw, _ = quantized((n, k), bits, gs)
        for L in lengths:
            for seed in (2, 3):
                x = rand((64, L, k), seed=seed)
                v = violations(lambda a: kernel(a, qw), x)
                if v:
                    bad[f"{n}x{k}-L{L}-seed{seed}"] = v
    assert not bad, f"batch sizes whose rows differ from the row alone: {bad}"


@pytest.mark.parametrize("name,bits,gs", [q for q in QUANTIZED if q[0] != "stock"])
def test_quantized_computes_the_right_function(name, bits, gs):
    kernel = KERNELS["matmul"][name]
    for n, k in ((1024, 1024), (3072, 1024), (1024, 3072)):
        qw, dense = quantized((n, k), bits, gs)
        x = rand((5, 3, k), seed=4)
        ref = x.astype(mx.float32) @ dense.astype(mx.float32).T
        got = kernel(x, qw).astype(mx.float32)
        assert (mx.abs(got - ref).max() / mx.abs(ref).max()).item() < 0.02  # bf16 rounding, not a wrong function


def test_quantized_bias_is_added():
    qw, dense = quantized((1024, 1024), 4, 64)
    x, bias = rand((4, 1, 1024), seed=2), rand((1024,), seed=5)
    for name in ("blocked", "mma"):
        got = KERNELS["matmul"][name](x, qw, bias).astype(mx.float32)
        assert mx.abs(got - (x.astype(mx.float32) @ dense.astype(mx.float32).T + bias.astype(mx.float32))).max().item() < 0.5
