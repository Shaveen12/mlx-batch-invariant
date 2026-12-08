import mlx.core as mx

from mbi.measure import batch_invariance, bench, rand, run_to_run


def invariant_op(x):
    return x * 2 + 1


def batch_dependent_op(x):
    # deliberately wrong: result depends on batch size
    return x + (1e-3 if x.shape[0] > 1 else 0.0)


def test_rand_is_seeded():
    assert mx.array_equal(rand((4, 4), seed=1), rand((4, 4), seed=1))
    assert not mx.array_equal(rand((4, 4), seed=1), rand((4, 4), seed=2))


def test_run_to_run():
    x = rand((8, 16))
    assert run_to_run(invariant_op, x)


def test_batch_invariance_passes():
    res = batch_invariance(invariant_op, rand((64, 16), mx.float32))
    assert all(s["equal"] for s in res.values())


def test_batch_invariance_detects_violation():
    res = batch_invariance(batch_dependent_op, rand((64, 16), mx.float32))
    assert res[1]["equal"]
    assert not any(res[b]["equal"] for b in res if b > 1)
    assert res[2]["first_mismatch_index"] == (0, 0)


def test_bench_returns_positive_ms():
    assert bench(invariant_op, rand((8, 16)), warmup=1, iters=3) > 0
