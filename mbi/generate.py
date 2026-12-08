"""Single-sequence greedy generation with a KV cache."""
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache


def generate(model, prompt_tokens, n_tokens, prefill_chunk=512):
    """Greedy-decode n_tokens after prompt_tokens.

    Returns (tokens, logprobs): the chosen token id and its log-probability per step.
    """
    cache = make_prompt_cache(model)
    prompt = mx.array(prompt_tokens)

    # Prefill everything except the last prompt token, in chunks.
    i = 0
    while len(prompt) - i > 1:
        n = min(prefill_chunk, len(prompt) - i - 1)
        model(prompt[i : i + n][None], cache=cache)
        mx.eval([c.state for c in cache])
        i += n

    tokens, logprobs = [], []
    y = prompt[i:]  # the final prompt token
    for _ in range(n_tokens):
        logits = model(y[None], cache=cache)[0, -1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits)
        y = mx.argmax(lp, keepdims=True)
        tok = y.item()
        tokens.append(tok)
        logprobs.append(lp[tok].item())
    return tokens, logprobs
