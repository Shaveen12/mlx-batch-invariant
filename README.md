# mlx-batch-invariant

Batch-invariant inference for [mlx-lm](https://github.com/ml-explore/mlx-lm) on Apple silicon.

A model server is **batch invariant** if a request's output is bit-for-bit the same whatever else is in
the batch: its size, who the other requests are, how much padding they add. Stock MLX is not. It picks
matmul and attention kernels from the input shape, and different kernels sum in different orders, so
the same prompt can produce different logits (and eventually different tokens, even at temperature 0)
depending on traffic. See [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
for the background.

This package provides Metal kernels whose reduction order does not depend on the batch, a one-line way to
switch an mlx-lm model over to them, and tests that check the property bit for bit.

> **Status: early.** Works for the models and settings listed under [Verified](#verified); several
> features are [not supported yet](#not-supported-yet). Apple silicon and MLX 0.32.x only. There is no
> server entry point yet (see [Roadmap](#roadmap)).

## Install

Requires macOS on Apple silicon and Python 3.12.

```bash
git clone https://github.com/Shaveen12/mlx-batch-invariant && cd mlx-batch-invariant
uv sync
```

The importable package is `mbi`.

## Use

```python
from mlx_lm import load, batch_generate
from mbi.ops import named, patched

model, tok = load("Qwen/Qwen3-0.6B")
prompts = [tok.encode(p) for p in ["Why is the sky blue?", "Name three prime numbers."]]

with patched(**named(matmul="mma", attention="fused")):
    out = batch_generate(model, tok, prompts, max_tokens=64)
```

Inside the `with` block, every `nn.Linear`, quantized linear, tied output layer, RMSNorm and mlx-lm
attention call goes through the kernels below. Nothing in mlx-lm is modified, and everything is restored
on exit. Use greedy decoding (see [limitations](#not-supported-yet)).

| op | kernel | what it is |
|---|---|---|
| matmul | `mma` | Tiled matmul on the simdgroup matrix hardware, fp32 accumulate, one sequential sum over K per output. Any tile shape gives the same bits, so the tile is chosen for speed. bf16/fp16 and 2/4/8-bit affine quantized weights. |
| matmul | `blocked` | Stock matmul always run on fixed 64-row blocks. Invariant empirically; slow at small batch. |
| matmul | `naive` | One thread per output, sequential fp32 sum. Invariant but slow; a baseline. |
| matmul | `stock` | MLX's own. Not invariant. |
| attention | `fused` | Decode in a fused Metal kernel: keys split into fixed chunks counted from each sequence's own first key, fixed merge order. Prefill runs one stock call per sequence, shaped exactly like a B=1 run. |
| attention | `per_sequence` | Every call per sequence (slow at decode). |
| attention | `stock` | MLX's own. Not invariant. |
| RMSNorm | `stock` | MLX's RMSNorm is already invariant (one row per threadgroup). |

New kernels are registered in `mbi/ops.py` (`KERNELS`, `ATTENTION`) and are then picked up by the tests
and scripts by name.

## Speed

Qwen3-0.6B, 16 prompts, 64 new tokens each, batch 16, prefill included, M-series Mac:

| model | stock | `mma` + `fused` |
|---|---|---|
| bf16 | 529 tok/s | 577 tok/s |
| 4-bit | 718 tok/s | 557 tok/s |

bf16 is slightly faster than stock. 4-bit is about 22% slower: stock's small-batch quantized kernel uses
plain fp32 multiply-adds that change with batch size, which is the thing that breaks invariance. I tried
fixed split-K, register dequantization and wider loads; the best variant was about 20% faster on small
shapes (about 5% end to end), not enough to be worth the complexity.

## How it is tested

Three tests, each checking bits (`bitwise_equal` on fp32 views), all sharing one prompt set
(`mbi/prompts.py`: 18 prompts of very different lengths, plus 8 long ones up to 3300 tokens).

1. **Per-op suite**: `uv run pytest`. Every registered kernel on the real layer shapes of Qwen3-0.6B,
   batch sizes 1 to 64, several sequence lengths and value ranges, non-contiguous inputs, run-to-run.
   Stock matmul is the negative control and must fail.
2. **In-model check**: `uv run python scripts/check_model.py --op matmul --kernel mma`.
   Re-runs every matmul/RMSNorm call of a real generation once per sequence on its own, and once with
   packed memory, and compares. Prefill and decode, static and continuous batching.
3. **End-to-end**: `uv run python scripts/batch_mlxlm.py --matmul mma --attention fused`.
   Logits of every generated token under mlx-lm's `BatchGenerator` against the same prompt run alone.
   `--continuous` makes prompts arrive mid-run, `--long` uses the long prompts, `--model` picks a model.

Plus `scripts/stress_mlxlm.py`, which draws random conditions (prompt lengths 1 to 1500, arrival times,
chunk sizes, batch limits, differing generation lengths) and checks every prompt against its B=1 run.

With stock kernels, tests 2 and 3 fail; with `mma` + `fused` they pass. To validate a new model:

```bash
uv run python scripts/check_model.py --op matmul --kernel mma --model <mlx-lm model id>
uv run python scripts/batch_mlxlm.py --matmul mma --attention fused --model <id>
uv run python scripts/stress_mlxlm.py --matmul mma --attention fused --model <id>
```

Other scripts: `smoke.py` and `determinism_batch.py` (is the run itself reproducible), `bench_kernels.py`
(time every registered kernel on real shapes).

## Verified

All with `mma` + `fused` + stock RMSNorm, greedy decoding, bf16 activations, MLX 0.32.5, mlx-lm 0.32.2:

- `Qwen/Qwen3-0.6B`, `Qwen/Qwen2.5-0.5B-Instruct`, `unsloth/Llama-3.2-1B-Instruct` and the 4-bit
  `mlx-community/Qwen3-0.6B-4bit`.
- Standard prompts, long prompts, continuous batching, and the random stress test (dozens of scenarios,
  decode batches up to 52).
- Controls: all-stock kernels fail the same checks.

Batch invariance is a property of the kernels and the MLX version, not of the model, but new
architectures can use paths not exercised here, so run the three commands above on any model you rely on.

## Not supported yet

- **Sampling with temperature.** mlx-lm draws from a shared RNG, so outputs depend on batch composition.
  Greedy only.
- **Quantization** other than 2/4/8-bit affine (mxfp4, 3/5/6-bit); the kernel asserts. Quantized KV cache.
- **Sliding-window / rotating caches and attention sinks.** Attention falls back to stock for sinks and the
  quantized KV cache without an error, so such models are not invariant. Check with the scripts.
- Prefix caching, speculative decoding, non-Apple hardware, other MLX versions (the prefill path and
  `blocked` rely on stock MLX behaviour for fixed shapes; re-run the tests after upgrading).
- An in-model self-check for attention (attention is covered by `tests/test_attention.py` and test 3).

## Roadmap

- `serve.py`: apply the patch and run `mlx_lm.server`, tested with concurrent requests. mlx-lm's server
  uses the same `BatchGenerator`, so this should work but is untested.
- Faster 4-bit decode; fused prefill attention.
- Per-sequence sampling RNG; more quantization modes; sliding-window caches.
- A vLLM Metal backend.

## Layout

```
mbi/
  ops.py         matmul/RMSNorm kernels, QWeight, patched(), kernel registry
  attention.py   fused decode attention and per-sequence prefill attention
  inmodel.py     Tap: in-model batch/layout check
  compare.py     bitwise comparison helpers
  measure.py     batch-invariance sweep, determinism and timing helpers
  generate.py    single-sequence greedy generation
  prompts.py     the shared prompt set
scripts/         end-to-end, in-model, stress and benchmark scripts
tests/           per-op suite and unit tests
```

## License

MIT
