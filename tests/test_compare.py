import mlx.core as mx
import numpy as np

from mbi import bitwise_equal, diff_stats, first_divergence


def test_identical():
    a = np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32)
    assert bitwise_equal(a, a.copy())
    s = diff_stats(a, a.copy())
    assert s == {"equal": True, "max_abs_diff": 0.0, "n_mismatch": 0, "first_mismatch_index": None}


def test_one_ulp():
    a = np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32)
    b = a.copy()
    b[2, 5] = np.nextafter(b[2, 5], np.float32(np.inf))
    assert not bitwise_equal(a, b)
    s = diff_stats(a, b)
    assert s["n_mismatch"] == 1 and s["first_mismatch_index"] == (2, 5)


def test_one_ulp_bf16():
    a = mx.array([1.0, 2.0, 3.0], dtype=mx.bfloat16)
    b = mx.array([1.0, 2.015625, 3.0], dtype=mx.bfloat16)  # next bf16 after 2.0
    assert bitwise_equal(a, a)
    assert diff_stats(a, b)["first_mismatch_index"] == (1,)


def test_signed_zero():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([1.0, -0.0], dtype=np.float32)
    assert (a == b).all()  # numerically equal...
    assert not bitwise_equal(a, b)  # ...but not bitwise
    assert diff_stats(a, b)["first_mismatch_index"] == (1,)
    assert not bitwise_equal(mx.array([0.0], dtype=mx.bfloat16), mx.array([-0.0], dtype=mx.bfloat16))


def test_token_divergence():
    a = list(range(10))
    b = list(a)
    b[6] = 99
    assert first_divergence(a, a) is None
    assert first_divergence(a, b) == 6
    assert first_divergence(a, a[:4]) == 4
