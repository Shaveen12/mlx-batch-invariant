"""In-model batch-invariance check for any op, on the inputs the op really receives.

Batch invariance is a property of each call: a sequence's result must not depend on what else is in
the batch. So the Tap re-runs every call of the op under test, inside the real model run:

    y        the real call (model's own layout, full batch)
    y_packed the same batch, inputs forced into packed (contiguous) memory
    y_alone  each sequence by itself, packed

    batch_ok  = y_packed[seq] == y_alone     only the batch size differs
    layout_ok = y[seq]        == y_packed[seq]   only the memory layout differs

Both compare bits, on the sequence's real positions only (prompts are right-padded in a batch).
Nothing here depends on other ops being invariant: both sides of every comparison get the same input.

Use it with Recorder/drive in scripts/batch_mlxlm.py, which calls begin_pass() before every forward.
"""
import mlx.core as mx

from .compare import bitwise_equal
from .ops import SEQUENCE


def packed(args):
    """Copies of the array arguments in packed (row-contiguous) memory; other arguments unchanged."""
    return tuple(mx.contiguous(a) if isinstance(a, mx.array) else a for a in args)


class Tap:
    """Pass as patched(tap=...). `op` is the op under test: "matmul" or "rms_norm"."""

    def __init__(self, op):
        self.op, self.lengths, self.phase = op, [], None
        self.batch_sizes = {"prefill": set(), "decode": set()}  # batch sizes of the calls that were checked
        self.results = {}  # (phase, weight shape) -> [sequence-calls checked, batch_ok failures, layout_ok failures]

    def begin_pass(self, lengths, phase):
        """lengths[i]: real positions of batch row i in the forward pass about to run (one per row).
        phase: "prefill" or "decode", so coverage of each can be reported (and required) separately."""
        assert phase in ("prefill", "decode"), phase
        self.lengths, self.phase = list(lengths), phase

    def __call__(self, op, kernel, args, out):
        if op != self.op:
            return
        args = packed(args)
        x = args[0]
        # a stale or mis-ordered `lengths` would silently compare the wrong rows (or none at all)
        assert len(self.lengths) == x.shape[0] and all(0 <= n <= x.shape[1] for n in self.lengths), \
            f"lengths {self.lengths} do not match input shape {x.shape}: call begin_pass() before every forward pass"
        self.batch_sizes[self.phase].add(x.shape[0])
        y_packed = kernel(*args)
        row = self.results.setdefault((self.phase, tuple(args[1].shape)), [0, 0, 0])
        for b, n in enumerate(self.lengths):
            if n == 0:  # a row with nothing real in this pass: nothing to check
                continue
            y_alone = kernel(*packed(SEQUENCE[op](args, b, n)))
            row[0] += 1
            row[1] += not bitwise_equal(y_packed[b : b + 1, :n], y_alone)
            row[2] += not bitwise_equal(out[b : b + 1, :n], y_packed[b : b + 1, :n])

    def totals(self, phase=None):
        """(sequence-calls checked, batch_ok failures, layout_ok failures), over one phase or all."""
        rows = [r for (ph, _), r in self.results.items() if phase in (None, ph)]
        return tuple(sum(r[i] for r in rows) for i in range(3))
