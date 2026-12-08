import mlx.core as mx
import mlx.nn as nn

import pytest

from mbi.compare import bitwise_equal
from mbi.measure import rand
from mbi.ops import KERNELS, named, patched, stock_matmul, stock_rms_norm

class Toy(nn.Module):
    """Linear -> RMSNorm -> tied output layer, like the ops in the real model."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(50, 32)
        self.proj = nn.Linear(32, 32, bias=False)
        self.biased = nn.Linear(32, 32, bias=True)
        self.norm = nn.RMSNorm(32, eps=1e-6)  # not the default eps

    def __call__(self, x):
        return self.embed.as_linear(self.norm(self.biased(self.proj(x))))


def toy():
    m = Toy()
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    return m, rand((4, 5, 32), seed=1)


def test_patched_stock_is_identical_to_unpatched():
    m, x = toy()
    ref = m(x)
    with patched():
        out = m(x)
    assert mx.array_equal(ref, out) and ref.dtype == out.dtype


def test_patch_is_undone():
    m, x = toy()
    before = (nn.Linear.__call__, nn.Embedding.as_linear, nn.RMSNorm.__call__)
    with patched(matmul=lambda x, w, bias=None: x[..., :1] @ w[:, :1].T):
        pass
    assert (nn.Linear.__call__, nn.Embedding.as_linear, nn.RMSNorm.__call__) == before


def test_custom_kernels_are_used_and_all_three_call_sites_are_covered():
    m, x = toy()
    seen = []

    def matmul(x, w, bias=None):
        seen.append("matmul")
        return stock_matmul(x, w, bias)

    def rms(x, w, eps):
        seen.append("rms")
        return stock_rms_norm(x, w, eps)

    with patched(matmul=matmul, rms_norm=rms):
        m(x)
    assert seen == ["matmul", "matmul", "rms", "matmul"]  # proj, biased, norm, as_linear


def test_patch_is_undone_after_an_exception():
    import mbi.ops as ops
    m, x = toy()
    before = (nn.Linear.__call__, nn.Embedding.as_linear, nn.RMSNorm.__call__, ops._kernels, ops._tap)

    def boom(x, w, bias=None):
        raise RuntimeError("kernel failed")

    with pytest.raises(RuntimeError):
        with patched(matmul=boom, tap=lambda *a: None):
            m(x)
    assert (nn.Linear.__call__, nn.Embedding.as_linear, nn.RMSNorm.__call__, ops._kernels, ops._tap) == before


def test_eps_reaches_the_kernel():
    m, x = toy()
    seen = []
    with patched(rms_norm=lambda x, w, eps: (seen.append(eps), stock_rms_norm(x, w, eps))[1]):
        m(x)
    assert seen == [1e-6]


def test_tap_sees_every_call_with_input_weight_and_output():
    m, x = toy()
    seen = []
    with patched(tap=lambda op, kernel, args, out: seen.append((op, args[0].shape, args[1].shape, out.shape))):
        m(x)
    assert seen == [("matmul", (4, 5, 32), (32, 32), (4, 5, 32)),
                    ("matmul", (4, 5, 32), (32, 32), (4, 5, 32)),
                    ("rms_norm", (4, 5, 32), (32,), (4, 5, 32)),
                    ("matmul", (4, 5, 32), (50, 32), (4, 5, 50))]  # last: tied output layer


def test_named_kernels_come_from_the_registry():
    assert named() == dict(matmul=stock_matmul, rms_norm=stock_rms_norm)
    assert set(KERNELS) == {"matmul", "rms_norm"} and all("stock" in v for v in KERNELS.values())
