import mlx.core as mx
import pytest

from mbi.inmodel import Tap
from mbi.measure import rand
from mbi.ops import blocked_matmul, patched, stock_rms_norm

# The tests need a matmul that really is batch invariant (stock is not, even on tiny shapes for some weights).
good_matmul = blocked_matmul
from test_ops import toy


def run(m, x, lengths, op="matmul", phase="prefill", **kernels):
    tap = Tap(op)
    tap.begin_pass(lengths, phase)
    with patched(**kernels, tap=tap):
        m(x)
    return tap


def test_invariant_ops_pass():
    m, x = toy()
    for op in ("matmul", "rms_norm"):
        n, batch_bad, layout_bad = run(m, x, [5] * 4, op, matmul=good_matmul).totals()
        assert n > 0 and batch_bad == 0 and layout_bad == 0


def test_batch_dependent_kernel_is_caught():
    m, x = toy()

    def bad(x, w, bias=None):  # a different result whenever the call has several sequences
        return good_matmul(x, w, bias) + (1e-2 if x.shape[0] > 1 else 0.0)

    n, batch_bad, layout_bad = run(m, x, [5] * 4, matmul=bad).totals()
    assert batch_bad == n > 0  # every sequence-call differs from its alone run
    assert layout_bad == 0  # the real call and the packed call are the same computation


def test_other_ops_are_not_checked():
    m, x = toy()

    def bad_rms(x, w, eps):
        return stock_rms_norm(x, w, eps) + (1e-2 if x.shape[0] > 1 else 0.0)

    assert run(m, x, [5] * 4, op="matmul", matmul=good_matmul, rms_norm=bad_rms).totals()[1:] == (0, 0)  # only matmul under test


def test_layout_dependent_kernel_is_caught():
    m, x = toy()
    calls = []

    def kernel(x, w, bias=None):
        # per checked call (2 sequences): real, packed, alone, alone. Perturb the packed one only.
        calls.append(1)
        return good_matmul(x, w, bias) + (1e-2 if len(calls) % 4 == 2 else 0.0)

    n, batch_bad, layout_bad = run(m, x[:2], [5, 5], matmul=kernel).totals()
    assert layout_bad == n > 0


def test_positions_after_the_sequence_are_ignored():
    m, x = toy()
    junk = mx.concatenate([x[:, :3], rand((4, 2, 32), seed=9)], axis=1)  # 3 real positions, 2 padding

    def bad_on_padding(x, w, bias=None):  # only the padded positions depend on the batch
        out = good_matmul(x, w, bias)
        return mx.concatenate([out[:, :3], out[:, 3:] + (1e-2 if x.shape[0] > 1 else 0.0)], axis=1)

    assert run(m, junk, [3] * 4, matmul=bad_on_padding).totals()[1:] == (0, 0)
    assert run(m, junk, [5] * 4, matmul=bad_on_padding).totals()[1] > 0  # same kernel, padding counted as real


def test_results_are_grouped_by_weight_shape():
    m, x = toy()
    t = run(m, x, [5] * 4, matmul=good_matmul)
    assert set(t.results) == {("prefill", (32, 32)), ("prefill", (50, 32))}  # the two linears share a shape; tied output layer
    assert t.results[("prefill", (32, 32))][0] == 8 and t.results[("prefill", (50, 32))][0] == 4


def test_lengths_must_be_aligned_with_batch_rows():
    m, x = toy()

    def bad_on_row0_padding(x, w, bias=None):  # batch dependent, but only row 0, positions 3 and later
        out = good_matmul(x, w, bias)
        if x.shape[0] == 1:
            return out
        row0 = mx.concatenate([out[:1, :3], out[:1, 3:] + 1e-2], axis=1)
        return mx.concatenate([row0, out[1:]])

    assert run(m, x, [3, 5, 5, 5], matmul=bad_on_row0_padding).totals()[1] == 0
    assert run(m, x, [5, 3, 3, 3], matmul=bad_on_row0_padding).totals()[1] > 0  # lengths in the wrong order


def test_stale_lengths_are_rejected():
    m, x = toy()
    with pytest.raises(AssertionError):
        run(m, x, [5, 5])  # two lengths for a batch of four: would silently skip rows
    with pytest.raises(AssertionError):
        run(m, x, [5, 5, 5, 6])  # more real positions than the input has


def test_coverage_is_counted_per_phase():
    m, x = toy()
    t = run(m, x, [5] * 4, phase="decode")
    assert t.totals("decode")[0] > 0 and t.totals("prefill")[0] == 0 and t.totals()[0] == t.totals("decode")[0]
    t.begin_pass([5] * 4, "prefill")
    with patched(tap=t):
        m(x)
    assert t.totals("prefill")[0] > 0  # one Tap accumulates both phases


def test_batch_sizes_seen_are_recorded_per_phase():
    m, x = toy()
    t = run(m, x, [5] * 4, phase="decode")
    assert t.batch_sizes == {"prefill": set(), "decode": {4}}
