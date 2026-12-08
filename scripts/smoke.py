"""Determinism smoke test: same tokens/logprobs twice in-process and once in a fresh process."""
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from mbi import bitwise_equal, first_divergence, generate

MODEL = "Qwen/Qwen3-0.6B"  # loads as bf16; dtype is asserted in run()
N_TOKENS = 64
PROMPT = "Explain why floating point addition is not associative."
ROOT = Path(__file__).resolve().parent.parent


def run():
    model, tok = load(MODEL)
    dtype = str(model.parameters()["model"]["embed_tokens"]["weight"].dtype)
    assert dtype == "mlx.core.bfloat16", f"expected bf16, got {dtype}"
    ids = tok.encode(PROMPT)
    return generate(model, ids, N_TOKENS), dtype


def check(name, ref, other):
    (t0, l0), (t1, l1) = ref, other
    d = first_divergence(t0, t1)
    assert d is None, f"{name}: tokens diverge at {d}"
    assert bitwise_equal(mx.array(l0), mx.array(l1)), f"{name}: logprobs differ"
    print(f"{name}: identical")


if __name__ == "__main__":
    if "--child" in sys.argv:
        (t, l), _ = run()
        print(json.dumps({"tokens": t, "logprobs": [float(x).hex() for x in l]}))
        sys.exit()

    (t0, l0), dtype = run()
    (t1, l1), _ = run()
    check("in-process", (t0, l0), (t1, l1))

    out = subprocess.run([sys.executable, __file__, "--child"], capture_output=True, text=True, check=True)
    child = json.loads(out.stdout.strip().splitlines()[-1])
    check("fresh-process", (t0, l0), (child["tokens"], [float.fromhex(x) for x in child["logprobs"]]))

    env = {
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "numpy": version("numpy"),
        "python": platform.python_version(),
        "macos": platform.mac_ver()[0],
        "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
        "model": MODEL,
        "dtype": dtype,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "env.json").write_text(json.dumps(env, indent=2) + "\n")
    print("OK", env)
