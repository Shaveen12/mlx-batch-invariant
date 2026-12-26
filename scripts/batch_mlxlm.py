"""End-to-end test: does mlx-lm's BatchGenerator give each prompt the same logits as running it alone?

Usage: python scripts/batch_mlxlm.py [--matmul NAME] [--rms-norm NAME] [--attention NAME] [--prompts N] [--tokens N]
                                     [--continuous] [--schedules N] [--spread N] [--long] [--model ID]
  --long   use the 8 long prompts (30 to 3300 tokens) instead of the standard set; try --tokens 300
  --model  any mlx-lm model id (default Qwen/Qwen3-0.6B)
  --matmul/--rms-norm/--attention  kernel to use, by name from mbi.ops.KERNELS / ATTENTION (default: stock = mlx's own)

Default (static batches): B prompts are prefilled and decoded together as one batch of B (only
batch sizes that divide the prompt count are run).

--continuous: mlx-lm's own scheduler (default settings). Each prompt is submitted at a random decode
step in [0, spread), so it joins a batch that is already decoding, and sequences leave as they
finish: the batch size and the cache padding change during the run. Each seeded schedule is run
twice (to check it reproduces) and every prompt is compared with its own B=1 run.

The reference for every prompt is its own B=1 run with the same kernels. Exit code 0 only if every
prompt matches it bitwise; exit 2 if nothing could be compared (no batch of more than one sequence ran).
With stock kernels this fails: that is the problem the package fixes. Use --matmul mma --attention fused.
The per-op in-model check is scripts/check_model.py.
"""
import argparse
import random
import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.generate import BatchGenerator, GenerationBatch, PromptProcessingBatch

from mbi import diff_stats, first_divergence
from mbi.ops import ATTENTION, KERNELS, named, patched
from mbi.prompts import make_long_prompts, make_prompts

MODEL = "Qwen/Qwen3-0.6B"
N_TOKENS = 64
BATCH_SIZES = (1, 2, 4, 8, 16)


class Recorder:
    """Model wrapper used by drive(). Hooks set `uids` before each forward pass (prefill or decode).

    - tells the tap (if any) how many real positions each batch row has in the pass
    - on decode passes (`decode` True), saves the fp32 logits of the last position, keyed by uid
    The model itself is called unchanged. Calls outside the hooks are passed straight through.
    """

    def __init__(self, model, tap=None):
        self.model, self.tap = model, tap
        self.uids, self.decode, self.remaining = None, False, None  # remaining: prompt tokens not yet processed
        self.logits, self.rows = {}, []  # rows: batch size of each decode step

    def __call__(self, *args, **kwargs):
        if self.uids is None:
            return self.model(*args, **kwargs)
        if self.tap is not None:
            if self.decode:
                lengths = [1] * len(self.uids)
            else:  # prefill chunk: prompts are right-padded, so each row's real part comes first
                chunk = args[0].shape[1]
                lengths = [min(chunk, r) for r in self.remaining]
                self.remaining = [r - n for r, n in zip(self.remaining, lengths)]
            self.tap.begin_pass(lengths, "decode" if self.decode else "prefill")
        out = self.model(*args, **kwargs)
        if self.decode:
            self.rows.append(len(self.uids))
            last = np.array(out[:, -1, :].astype(mx.float32))  # exact cast; also evaluates
            for row, uid in enumerate(self.uids):
                self.logits.setdefault(uid, []).append(last[row])
        return out

    def __getattr__(self, name):  # layers, make_cache, ... come from the real model
        return getattr(self.model, name)


def drive(model, tok, prompts, n_tokens=N_TOKENS, arrivals=None, tap=None, **gen_kwargs):
    """Run prompts through mlx-lm's BatchGenerator, like batch_generate but with chosen arrivals.

    n_tokens: one budget for all prompts, or a list with one per prompt (sequences then finish at different times).
    arrivals[i] = decode step at which prompt i is submitted (default: all at step 0). Prompts that
    arrive while others are decoding join the running batch, and sequences leave as they finish:
    continuous batching. gen_kwargs go to BatchGenerator (e.g. prefill_batch_size).
    tap: optional mbi.inmodel.Tap, told the real length of every batch row before each forward pass.
    Returns ([(tokens, logits (n_tokens, vocab) fp32)] in prompt order, batch size of every decode step).
    """
    arrivals = arrivals or [0] * len(prompts)
    budget = n_tokens if isinstance(n_tokens, list) else [n_tokens] * len(prompts)  # tokens wanted per prompt
    rec = Recorder(model, tap)
    orig_step, orig_prompt = GenerationBatch._step, PromptProcessingBatch.prompt

    def hook(orig, decode):
        def f(self, *a):
            rec.uids, rec.decode = list(self.uids), decode  # row order of the forward pass(es) about to run
            if not decode:
                rec.remaining = [len(p) for p in a[0]]  # a[0]: the prompt tokens of each row
            try:
                return orig(self, *a)
            finally:
                rec.uids = None
        return f

    gen = BatchGenerator(rec, stop_tokens=[[t] for t in tok.eos_token_ids], **gen_kwargs)
    uid_of, tokens, step, done = {}, {}, 0, 0
    waiting = sorted(range(len(prompts)), key=lambda i: (arrivals[i], i))
    try:
        GenerationBatch._step = hook(orig_step, True)
        PromptProcessingBatch.prompt = hook(orig_prompt, False)
        while done < len(prompts):
            due = []
            while waiting and arrivals[waiting[0]] <= step:
                due.append(waiting.pop(0))
            if due:
                for i, uid in zip(due, gen.insert([prompts[i] for i in due], [budget[i] for i in due])):
                    uid_of[i], tokens[uid] = uid, []
            step += 1
            for r in gen.next_generated():
                if r.finish_reason != "stop":
                    tokens[r.uid].append(r.token)
                if r.finish_reason is not None:
                    done += 1
    finally:
        GenerationBatch._step, PromptProcessingBatch.prompt = orig_step, orig_prompt
        gen.close()
    out = []
    for i in range(len(prompts)):
        toks = tokens[uid_of[i]]
        logits = np.stack(rec.logits[uid_of[i]][: len(toks)])  # step n produced token n
        # sanity: the recorded row must be the one that chose the emitted token
        assert all(row[t] == row.max() for row, t in zip(logits, toks)), "logits rows misaligned"
        out.append((toks, logits))
    return out, rec.rows


def run(model, tok, prompts, n_tokens=N_TOKENS, tap=None):
    """One static batch: all prompts prefilled and decoded together (batch size = len(prompts)).

    Without prefill_batch_size/completion_batch_size mlx-lm would prefill at most 8 prompts at a
    time and merge them into the decode batch later, so "B" would not be the batch that ran.
    """
    return drive(model, tok, prompts, n_tokens,
                 prefill_batch_size=len(prompts), completion_batch_size=len(prompts), tap=tap)[0]


def collect(model, tok, prompts, B, n_tokens=N_TOKENS, tap=None):
    """Run the same prompts in groups of B. Returns [(tokens, logits)] per prompt."""
    return [r for i in range(0, len(prompts), B)
            for r in run(model, tok, prompts[i : i + B], n_tokens, tap=tap)]


def compare(out, ref):
    """Per prompt: (first token flip or None, diff_stats of logits).

    Compared only up to the first flipped token (inclusive): after it the two runs are
    generating different text, so later steps are not comparable.
    """
    res = []
    for (t, l), (rt, rl) in zip(out, ref):
        flip = first_divergence(t, rt)
        n = min(len(t), len(rt))
        if flip is not None:
            n = min(n, flip + 1)
        res.append((flip, diff_stats(l[:n], rl[:n])))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--matmul", choices=list(KERNELS["matmul"]), default="stock")
    ap.add_argument("--rms-norm", choices=list(KERNELS["rms_norm"]), default="stock")
    ap.add_argument("--attention", choices=list(ATTENTION), default="stock")
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=N_TOKENS)
    ap.add_argument("--continuous", action="store_true")
    ap.add_argument("--schedules", type=int, default=3)
    ap.add_argument("--spread", type=int, default=24)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    model, tok = load(args.model)
    prompts = (make_long_prompts if args.long else make_prompts)(tok)[: args.prompts]
    P = len(prompts)
    print(f"matmul: {args.matmul} | rms_norm: {args.rms_norm} | attention: {args.attention} | prompt lengths: {[len(p) for p in prompts]}")
    kernels = named(args.matmul, args.rms_norm, args.attention)

    with patched(**kernels):
        ref = collect(model, tok, prompts, 1, args.tokens)  # each prompt alone, with these kernels

    bad = 0
    if args.continuous:
        widest = 0  # largest decode batch seen in any schedule
        print(f"{'schedule':>8} | {'decode batch sizes seen':>23} | {'reproducible':>12} | {'tokens flipped':>14} | {'logits differing':>16} | {'max |diff|':>10}   (prompts, of {P})")
        with patched(**kernels):
            for seed in range(args.schedules):
                rng = random.Random(seed)
                arrivals = [rng.randrange(args.spread) for _ in prompts]
                out, rows = drive(model, tok, prompts, args.tokens, arrivals)
                widest = max(widest, *rows)
                again, _ = drive(model, tok, prompts, args.tokens, arrivals)
                same_again = all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(out, again))
                res = compare(out, ref)
                flips = sum(f is not None for f, _ in res)
                differ = sum(not s["equal"] for _, s in res)
                bad += differ + flips + (not same_again)
                print(f"{seed:>8} | {f'{min(rows)}..{max(rows)} ({len(set(rows))} sizes)':>23} | {'yes' if same_again else 'NO':>12} | "
                      f"{flips:>14} | {differ:>16} | {max(s['max_abs_diff'] for _, s in res):>10.4g}")
        if widest < 2:
            print("NO COMPARISONS: no decode batch ever held more than one sequence")
            sys.exit(2)
        print("PASS" if not bad else "FAIL")
        sys.exit(1 if bad else 0)

    print(f"{'B':>2} | {'tokens flipped':>14} | {'logits differing':>16} | {'max |diff|':>10}   (prompts, of {P})")
    with patched(**kernels):
        sizes = [b for b in BATCH_SIZES[1:] if b <= P and P % b == 0]
        for B in sizes:
            res = compare(collect(model, tok, prompts, B, args.tokens), ref)
            flips = sum(f is not None for f, _ in res)
            differ = sum(not s["equal"] for _, s in res)
            bad += differ + flips
            print(f"{B:2d} | {flips:>14} | {differ:>16} | {max(s['max_abs_diff'] for _, s in res):>10.4g}")
    if not sizes:
        print(f"NO COMPARISONS: need a batch size in {BATCH_SIZES[1:]} that divides {P} prompts")
        sys.exit(2)
    print("PASS" if not bad else "FAIL")
    sys.exit(1 if bad else 0)
