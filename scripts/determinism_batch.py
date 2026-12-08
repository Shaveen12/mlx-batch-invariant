"""Is the batch experiment itself deterministic? Repeat it in-process and in a fresh process.

Compares sha256 hashes of each prompt's tokens + logits (fp32): equal hashes = bitwise equal.
"""
import hashlib
import json
import subprocess
import sys

import numpy as np
from mlx_lm import load

from batch_mlxlm import BATCH_SIZES, MODEL, collect
from mbi.prompts import make_prompts

REPEATS = 5


def fingerprint(model, tok, prompts, B):
    out = collect(model, tok, prompts, B)
    return [hashlib.sha256(np.array(t, dtype=np.int64).tobytes() + l.tobytes()).hexdigest() for t, l in out]


if __name__ == "__main__":
    model, tok = load(MODEL)
    prompts = make_prompts(tok)
    if "--child" in sys.argv:
        print(json.dumps({B: fingerprint(model, tok, prompts, B) for B in BATCH_SIZES}))
        sys.exit()

    ref, bad = {}, 0
    for B in BATCH_SIZES:
        ref[B] = fingerprint(model, tok, prompts, B)
        for i in range(1, REPEATS):
            n = sum(a != b for a, b in zip(fingerprint(model, tok, prompts, B), ref[B]))
            bad += n
            print(f"B={B:2d} repeat {i}: {n}/16 prompts differ")

    out = subprocess.run([sys.executable, __file__, "--child"], capture_output=True, text=True, check=True)
    child = json.loads(out.stdout.strip().splitlines()[-1])
    for B in BATCH_SIZES:
        n = sum(a != b for a, b in zip(child[str(B)], ref[B]))
        bad += n
        print(f"B={B:2d} fresh process: {n}/16 prompts differ")
    print("DETERMINISTIC" if not bad else f"NON-DETERMINISTIC ({bad} differing prompt-runs)")
    sys.exit(1 if bad else 0)
