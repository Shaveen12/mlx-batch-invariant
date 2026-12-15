"""The fused decode attention kernel on its own: bit-identical per sequence whatever the batch.

A "sequence" is (its real keys/values, its query). Alone = B=1, contiguous, nothing padded. In a batch
= left-padded to a common length inside a larger strided cache, exactly as BatchKVCache holds it.
"""
import random

import mlx.core as mx
import pytest
from mlx_lm.models.base import create_causal_mask

from mbi.attention import CHUNK, decode_attention, stock_attention
from mbi.compare import bitwise_equal
from mbi.measure import rand

# (query heads, kv heads, head dim): Qwen3-0.6B, Qwen2.5-0.5B (7 query heads per kv head), Llama-3.2-1B, MHA
LAYOUTS = [(16, 8, 128), (14, 2, 64), (32, 8, 64), (4, 4, 128)]
BOUNDARIES = [1, 2, 7, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK, 2 * CHUNK + 1, 1000]  # real key counts


def make_sequence(n, hkv, d, seed):
    return rand((1, hkv, n, d), seed=seed), rand((1, hkv, n, d), seed=seed + 1)


def batch_of(seqs, extra_pad=0, cap_extra=37):
    """Left-pad the sequences' keys/values to a common length (plus extra_pad) in a larger cache buffer,
    like BatchKVCache, and return (k, v, mask) views of length T."""
    T = max(k.shape[2] for k, _ in seqs) + extra_pad
    pads = [T - k.shape[2] for k, _ in seqs]
    hkv, d = seqs[0][0].shape[1], seqs[0][0].shape[3]
    K, V = rand((len(seqs), hkv, T + cap_extra, d), seed=900), rand((len(seqs), hkv, T + cap_extra, d), seed=901)
    for b, ((k, v), p) in enumerate(zip(seqs, pads)):
        K[b : b + 1, :, p:T], V[b : b + 1, :, p:T] = k, v  # junk everywhere else: padding and spare capacity
    mask = create_causal_mask(1, offset=T - 1, left_padding=mx.array(pads))
    return K[:, :, :T], V[:, :, :T], mask


def alone(q, kv, scale):
    return decode_attention(q, kv[0], kv[1], scale, None)


@pytest.mark.parametrize("h,hkv,d", LAYOUTS)
def test_every_length_around_the_chunk_boundaries_equals_alone(h, hkv, d):
    scale = d ** -0.5
    seqs = [make_sequence(n, hkv, d, 10 * i) for i, n in enumerate(BOUNDARIES)]
    q = rand((len(seqs), h, 1, d), seed=5)
    k, v, mask = batch_of(seqs)
    out = decode_attention(q, k, v, scale, mask)
    for b, kv in enumerate(seqs):
        assert bitwise_equal(out[b : b + 1], alone(q[b : b + 1], kv, scale)), f"length {kv[0].shape[2]}"


@pytest.mark.parametrize("seed", range(6))
def test_random_batches_in_any_order_equal_alone(seed):
    rng = random.Random(seed)
    h, hkv, d = rng.choice(LAYOUTS)
    scale = d ** -0.5
    pool = [make_sequence(rng.choice(BOUNDARIES + [rng.randrange(1, 1200)]), hkv, d, 7 * i) for i in range(12)]
    qs = [rand((1, h, 1, d), seed=100 + i) for i in range(12)]
    ref = [alone(q, kv, scale) for q, kv in zip(qs, pool)]
    for _ in range(4):  # different sizes, members and orders, with extra padding on top
        idx = rng.sample(range(12), rng.randrange(2, 13))
        k, v, mask = batch_of([pool[i] for i in idx], extra_pad=rng.choice([0, 1, 255, 300]))
        out = decode_attention(mx.concatenate([qs[i] for i in idx]), k, v, scale, mask)
        for row, i in enumerate(idx):
            assert bitwise_equal(out[row : row + 1], ref[i]), f"sequence {i} in batch {idx}"


def test_result_does_not_depend_on_how_much_padding_there_is():
    h, hkv, d = LAYOUTS[0]
    kv, q = make_sequence(300, hkv, d, 1), rand((1, h, 1, d), seed=2)
    other = make_sequence(900, hkv, d, 3)  # a second row, so the batch has real padding to vary
    outs = []
    for extra in (0, 1, 13, 256, 700):
        k, v, mask = batch_of([kv, other], extra_pad=extra)
        outs.append(decode_attention(mx.concatenate([q, q]), k, v, d ** -0.5, mask)[:1])
    assert all(bitwise_equal(outs[0], o) for o in outs[1:])


@pytest.mark.parametrize("h,hkv,d", LAYOUTS)
def test_computes_attention(h, hkv, d):
    seqs = [make_sequence(n, hkv, d, 3 * i) for i, n in enumerate([5, 300, 513])]
    q = rand((3, h, 1, d), seed=4)
    k, v, mask = batch_of(seqs)
    out = decode_attention(q, k, v, d ** -0.5, mask).astype(mx.float32)
    for b, (ks, vs) in enumerate(seqs):
        ref = stock_attention(q[b : b + 1], ks, vs, None, d ** -0.5, None).astype(mx.float32)
        assert mx.abs(out[b : b + 1] - ref).max().item() < 0.02


def test_deterministic():
    h, hkv, d = LAYOUTS[0]
    seqs = [make_sequence(n, hkv, d, i) for i, n in enumerate([40, 700])]
    k, v, mask = batch_of(seqs)
    q = rand((2, h, 1, d), seed=9)
    first = decode_attention(q, k, v, d ** -0.5, mask)
    assert all(bitwise_equal(first, decode_attention(q, k, v, d ** -0.5, mask)) for _ in range(5))


def test_negative_control_ignoring_the_mask_is_caught():
    """If the kernel did not know where each sequence starts, the comparison would fail: it can fail."""
    h, hkv, d = LAYOUTS[0]
    seqs = [make_sequence(n, hkv, d, i) for i, n in enumerate([40, 700])]
    k, v, mask = batch_of(seqs)
    q = rand((2, h, 1, d), seed=9)
    out = decode_attention(q, k, v, d ** -0.5, None)  # mask withheld: start = 0 for everyone
    assert not bitwise_equal(out[:1], alone(q[:1], seqs[0], d ** -0.5))


@pytest.mark.parametrize("fused", [False, True])
def test_prefill_chunk_with_right_padded_rows_equals_each_sequence_alone(fused):
    """A prefill chunk of N=16 where rows have 16, 8, 3, 9, 1 and 0 real queries (the rest is right padding,
    which only the cache knows about): each row must equal the B=1 call with its real queries and keys."""
    from types import SimpleNamespace

    from mbi.attention import per_sequence_attention
    h, hkv, d, N, T = 16, 8, 128, 16, 700  # long context: kernels only differ in summation order over many keys
    rows = [(0, 16), (10, 8), (30, 3), (0, 9), (50, 1), (5, 0), (0, 1), (200, 2)]  # (left padding, real queries)
    B = len(rows)
    k, v, q = rand((B, hkv, T, d), seed=1), rand((B, hkv, T, d), seed=2), rand((B, h, N, d), seed=3)
    cache = SimpleNamespace(_right_padding=mx.array([N - n for _, n in rows]))
    mask = create_causal_mask(N, offset=T - N, left_padding=mx.array([lp for lp, _ in rows]))
    out = per_sequence_attention(q, k, v, cache, d ** -0.5, mask, fused=fused)
    for b, (lp, n) in enumerate(rows):
        if n == 0:
            assert not out[b].any().item()  # nothing real in this chunk
            continue
        end = T - (N - n)
        qs, ks, vs = q[b : b + 1, :, :n], k[b : b + 1, :, lp:end], v[b : b + 1, :, lp:end]
        if fused and n == 1:  # a one-token chunk is a decode call in a B=1 run, which the fused path gives to its kernel
            alone = decode_attention(qs, ks, vs, d ** -0.5, None)
        else:
            alone = stock_attention(qs, ks, vs, None, d ** -0.5, None if n == 1 else "causal")
        assert bitwise_equal(out[b : b + 1, :, :n], alone), f"row {b}: {n} real queries"
