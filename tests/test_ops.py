import mlx.core as mx
import mlx.nn as nn

import pytest

from mbi.compare import bitwise_equal
from mbi.measure import rand
from mbi.attention import ATTENTION, stock_attention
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
    mx.random.seed(0)  # the weights, so every run sees the same model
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
    assert named() == dict(matmul=stock_matmul, rms_norm=stock_rms_norm, attention=stock_attention)
    assert set(KERNELS) == {"matmul", "rms_norm"} and all("stock" in v for v in KERNELS.values())


def test_attention_is_patched_in_the_models_and_restored():
    from mlx_lm.models import qwen3
    before = qwen3.scaled_dot_product_attention
    with patched(attention=ATTENTION["fused"]):
        assert qwen3.scaled_dot_product_attention is ATTENTION["fused"]
    assert qwen3.scaled_dot_product_attention is before


@pytest.mark.parametrize("name", ["per_sequence", "fused"])
@pytest.mark.parametrize("N", [1, 5])  # decode, and a prefill chunk of 5 queries
def test_attention_equals_each_sequence_alone_with_padding(name, N):
    """The sequence in a padded batch (keys in a bigger, strided cache) vs the same sequence by itself."""
    from mlx_lm.models.base import create_causal_mask
    kernel = ATTENTION[name]
    H, HKV, D, T, cap = 4, 2, 128, 700, 800  # 2 query heads per kv head; T spans three 256-key chunks
    pad = [0, 650, 440, 699]  # left padding per sequence (real keys: 700, 50, 260, 1)
    B = len(pad)
    K, V = rand((B, HKV, cap, D), seed=1), rand((B, HKV, cap, D), seed=2)
    k, v = K[:, :, :T], V[:, :, :T]
    q = rand((B, H, N, D), seed=3)
    mask = create_causal_mask(N, offset=T - N, left_padding=mx.array(pad))
    if N > 1:  # a sequence needs at least N real keys to have N real queries
        pad, mask = pad[:3], mask[:3]
        B, q, k, v = 3, q[:3], k[:3], v[:3]
    out = kernel(q, k, v, None, D ** -0.5, mask)
    for b in range(B):
        ks, vs = k[b : b + 1, :, pad[b]:], v[b : b + 1, :, pad[b]:]
        alone = kernel(q[b : b + 1], ks, vs, None, D ** -0.5, None if N == 1 else "causal")
        assert bitwise_equal(out[b : b + 1], alone)
    ref = stock_attention(q[:1], k[:1, :, pad[0]:], v[:1, :, pad[0]:], None, D ** -0.5, None if N == 1 else "causal")
    assert mx.allclose(out[:1].astype(mx.float32), ref.astype(mx.float32), atol=0.02).item()  # same function as stock


def test_quantized_layers_go_through_the_kernel_as_qweights():
    from mbi.ops import QWeight
    m, x = toy()
    nn.quantize(m, group_size=32, bits=4)  # the Linears and the tied embedding become quantized layers
    seen = []

    def matmul(x, w, bias=None):
        seen.append((type(w).__name__, w.shape))
        return stock_matmul(x, w, bias)

    ref = m(x)
    with patched(matmul=matmul):
        out = m(x)
    assert seen == [("QWeight", (32, 32)), ("QWeight", (32, 32)), ("QWeight", (50, 32))]  # proj, biased, as_linear
    assert mx.array_equal(ref, out)  # stock kernel through the patch == the layers' own result
