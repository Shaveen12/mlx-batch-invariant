"""Batch-invariant attention for mlx-lm.

Stock attention picks its kernel and key order from the padded key length and ties key positions to
the left-padded buffer, so a sequence's result changes with who it is batched with. Two fixes:

  per_sequence  one stock call per sequence, shaped exactly like its own B=1 run (its real queries, its
                real keys, the B=1 mask form). Invariant by construction; needs one host sync per call
                to read each sequence's real extent from the mask. Used for prefill (calls are large).
  fused         decode (one query per sequence) in a single fused Metal kernel pair. Each sequence's keys
                are split into chunks of CHUNK keys counted from its own first real key (not from the
                padded buffer); inside a chunk, key j goes to simdgroup j % S; partial results are merged
                in a fixed order. So a sequence's bits depend only on its own keys. No copies, no sync.

Both read the mask (B, 1, N, T) for where each sequence's keys start (and per_sequence the cache's
right padding for where they end), and need no change to mlx-lm.
"""
import mlx.core as mx
from mlx_lm.models.base import scaled_dot_product_attention as stock_attention  # (q, k, v, cache, scale, mask, sinks)

S, CHUNK = 8, 256  # simdgroups per threadgroup; keys per split. Changing them changes the bits (not the invariance).

_PART = mx.fast.metal_kernel(name="bi_decode_part",
    input_names=["q", "k", "v", "scale", "start", "kvlen", "dims"], output_names=["pm", "pl", "po"],
    ensure_row_contiguous=False, source="""
    uint split = threadgroup_position_in_grid.x, kvh = threadgroup_position_in_grid.y, b = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int DL = D / 32;
    int len = kvlen[b], st = start[b], c0 = split * CHUNK;
    if (c0 >= len) return;
    int c1 = min(c0 + CHUNK, len);
    float qv[G][DL], m[G], l[G], o[G][DL];            // the G query heads that share this kv head
    for (int g = 0; g < G; g++) {
        for (int i = 0; i < DL; i++) { qv[g][i] = float(q[(b * H + kvh * G + g) * D + lane * DL + i]) * scale[0]; o[g][i] = 0.0f; }
        m[g] = -INFINITY; l[g] = 0.0f;
    }
    for (int r = c0 + sg; r < c1; r += S) {            // keys sg, sg+S, ... of this chunk, in order
        long p = st + r;
        long kb = b * k_strides[0] + kvh * k_strides[1] + p * k_strides[2];
        long vb = b * v_strides[0] + kvh * v_strides[1] + p * v_strides[2];
        float kk[DL], vv[DL];
        for (int i = 0; i < DL; i++) {
            kk[i] = float(k[kb + (lane * DL + i) * k_strides[3]]);
            vv[i] = float(v[vb + (lane * DL + i) * v_strides[3]]);
        }
        for (int g = 0; g < G; g++) {
            float s = 0.0f;
            for (int i = 0; i < DL; i++) s += qv[g][i] * kk[i];
            s = simd_sum(s);
            float mn = max(m[g], s), f = metal::exp(m[g] - mn), pr = metal::exp(s - mn);
            l[g] = l[g] * f + pr;
            for (int i = 0; i < DL; i++) o[g][i] = o[g][i] * f + pr * vv[i];
            m[g] = mn;
        }
    }
    threadgroup float tm[S * G], tl[S * G], to[S * G * D];
    for (int g = 0; g < G; g++) {
        if (lane == 0) { tm[sg * G + g] = m[g]; tl[sg * G + g] = l[g]; }
        for (int i = 0; i < DL; i++) to[(sg * G + g) * D + lane * DL + i] = o[g][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < G) {                                       // simdgroup g merges head g's S states in index order
        int g = sg;
        float M = -INFINITY, L = 0.0f, acc[DL];
        for (int s = 0; s < S; s++) M = max(M, tm[s * G + g]);
        for (int i = 0; i < DL; i++) acc[i] = 0.0f;
        for (int s = 0; s < S; s++) {
            float f = metal::exp(tm[s * G + g] - M);
            L += tl[s * G + g] * f;
            for (int i = 0; i < DL; i++) acc[i] += to[(s * G + g) * D + lane * DL + i] * f;
        }
        uint idx = (b * H + kvh * G + g) * dims[0] + split;
        if (lane == 0) { pm[idx] = M; pl[idx] = L; }
        for (int i = 0; i < DL; i++) po[idx * D + lane * DL + i] = acc[i];
    }
""")

_MERGE = mx.fast.metal_kernel(name="bi_decode_merge", input_names=["pm", "pl", "po", "kvlen", "dims"],
    output_names=["out"], source="""
    uint lane = thread_position_in_grid.x, h = thread_position_in_grid.y, b = thread_position_in_grid.z;
    const int DL = D / 32;
    int ns = (kvlen[b] + CHUNK - 1) / CHUNK, NS = dims[0];
    float M = -INFINITY, L = 0.0f, acc[DL];
    for (int i = 0; i < DL; i++) acc[i] = 0.0f;
    for (int c = 0; c < ns; c++) {                      // splits in order
        uint idx = (b * H + h) * NS + c;
        float mc = pm[idx], lc = pl[idx], Mn = max(M, mc), f = metal::exp(M - Mn), g = metal::exp(mc - Mn);
        L = L * f + lc * g;
        for (int i = 0; i < DL; i++) acc[i] = acc[i] * f + po[idx * D + lane * DL + i] * g;
        M = Mn;
    }
    for (int i = 0; i < DL; i++) out[(b * H + h) * D + lane * DL + i] = static_cast<T>(acc[i] / L);
""")


def decode_attention(q, k, v, scale, mask):
    """One query per sequence: q (B,H,1,D); k, v (B,Hkv,T,D) with any strides; mask (B,1,1,T) bool, or
    None when nothing is padded. Returns (B,H,1,D). Each sequence uses its keys [first True of mask, T)."""
    B, H, _, D = q.shape
    HKV, T = k.shape[1], k.shape[2]
    assert D % 32 == 0 and H % HKV == 0, (H, HKV, D)
    if isinstance(mask, mx.array):
        start = mx.argmax(mx.broadcast_to(mask, (B, 1, 1, T)).reshape(B, T), axis=1).astype(mx.int32)
    else:
        start = mx.zeros((B,), mx.int32)
    kvlen = (T - start).astype(mx.int32)
    NS = (T + CHUNK - 1) // CHUNK  # splits in the grid; splits past a sequence's length exit at once
    dims = mx.array([NS], mx.int32)
    t = [("T", q.dtype), ("D", D), ("H", H), ("HKV", HKV), ("S", S), ("CHUNK", CHUNK), ("G", H // HKV)]
    pm, pl, po = _PART(inputs=[mx.contiguous(q), k, v, mx.array([scale], mx.float32), start, kvlen, dims],
                       template=t, grid=(NS * 32 * S, HKV, B), threadgroup=(32 * S, 1, 1),
                       output_shapes=[(B, H, NS), (B, H, NS), (B, H, NS, D)], output_dtypes=[mx.float32] * 3)
    return _MERGE(inputs=[pm, pl, po, kvlen, dims], template=t, grid=(32, H, B), threadgroup=(32, 1, 1),
                  output_shapes=[(B, H, 1, D)], output_dtypes=[q.dtype])[0]


def per_sequence_attention(queries, keys, values, cache, scale, mask, sinks=None, fused=False):
    """Each sequence attends on its own, exactly as in a B=1 run: its real queries, its real keys (no
    padding) and the B=1 mask form. The same call shapes as B=1 give the same bits, whatever the batch.

    Where a sequence's keys start comes from the batch mask (left padding). Prefill prompts are also
    right-padded, which the mask does not show: that padding is read from the cache (`_right_padding`),
    because a call with padded queries or keys is not bit-equal to the B=1 call (MLX picks its kernel
    from the query count). Rows with nothing real in this chunk give zeros. One host sync per call.

    fused=True: a row with a single real query goes to the decode kernel, as it would in a B=1 run
    (a chunk of one token is a decode call there); otherwise to stock attention.
    """
    B, _, N, _ = queries.shape
    if B == 1:
        return stock_attention(queries, keys, values, cache, scale, mask, sinks)
    T = keys.shape[2]
    seen = mx.broadcast_to(mask, (B, 1, N, T)).any(axis=(1, 2))  # (B, T): key columns some query uses
    start = mx.argmax(seen, axis=1).tolist()
    right = getattr(cache, "_right_padding", None)
    right = [0] * B if right is None else right.tolist()
    outs = []
    for b in range(B):
        n, end = N - right[b], T - right[b]  # real queries and end of the real keys of sequence b
        if n == 0:
            outs.append(mx.zeros_like(queries[b : b + 1]))
            continue
        q, k, v = queries[b : b + 1, :, :n], keys[b : b + 1, :, start[b] : end], values[b : b + 1, :, start[b] : end]
        if fused and n == 1 and sinks is None:
            o = decode_attention(q, k, v, scale, None)
        else:
            o = stock_attention(q, k, v, cache, scale, None if n == 1 else "causal", sinks)  # the B=1 mask form
        outs.append(mx.pad(o, [(0, 0), (0, 0), (0, N - n), (0, 0)]) if n < N else o)
    return mx.concatenate(outs)


def fused_attention(queries, keys, values, cache, scale, mask, sinks=None):
    """Decode (one query per sequence) in the fused kernel, at any batch size including 1, so a sequence
    gets the same kernel alone and in a batch; anything else (prefill) per sequence."""
    if queries.shape[2] == 1 and sinks is None and not hasattr(cache, "bits"):
        return decode_attention(queries, keys, values, scale, mask)
    return per_sequence_attention(queries, keys, values, cache, scale, mask, sinks, fused=True)


ATTENTION = {"stock": stock_attention, "per_sequence": per_sequence_attention, "fused": fused_attention}
