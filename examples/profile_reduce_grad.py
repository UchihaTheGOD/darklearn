"""Profile ``Tensor._reduce_grad`` by shape case + ``Tensor.__init__``
inside backward, per tiny-LM epoch (Day 21, Month 6 — profile first).

Day 20 left ``_reduce_grad`` as the epoch's top backward sink
(0.537s own / 0.622s cumulative over 29,244 calls) and
``Tensor.__init__`` inside backward at 57,102 calls (0.406s own).
This script answers *which* cases those numbers are, so the fix
that follows removes real cost instead of guessing:

- ``_reduce_grad`` calls split by case: same-shape pass-through
  (returns the grad itself, Day 16), row reduction (m, n) -> (n,)
  (the Python double loop), scalar reduction -> () (``mean()``'s
  grad), and anything else — with call counts and time per case,
  plus the dominant (grad shape -> target shape) pairs.
- ``Tensor.__init__`` calls made inside a backward closure,
  labelled by op (``bw:Tensor.__matmul__`` etc., same labelling as
  ``audit_tensor_churn.py``) — which closures build the most grad
  Tensors, and whether the C grad arrays can be accumulated without
  a Tensor wrapper.
- Isolated timing of the row reduction at the epoch's dominant
  shapes, as the baseline the C kernel (next slice) is measured
  against.

Same setup as ``profile_backward.py`` (story corpus, seq_len 8,
d_model 16, 2 TransformerBlocks, batch 8, 51 batches/epoch).
Measurement only; it changes no training code.

    python3 examples/profile_reduce_grad.py
"""

import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from darklearn import Tensor
from profile_backward import build, fresh_trainer, lm_batch


def _op_of_bw_frame(frame):
    """'Tensor.__matmul__' from a 'Tensor.__matmul__.<locals>._bw' frame."""
    q = frame.f_code.co_qualname
    return q.split(".<locals>")[0] if ".<locals>._bw" in q else q


def main():
    tok, train_loader = build()
    trainer = fresh_trainer(tok)

    # -- wrap _reduce_grad: count + time per case ---------------------
    orig_reduce = Tensor._reduce_grad
    reduce_counts = Counter()
    reduce_time = Counter()
    reduce_shapes = Counter()

    def counted_reduce(self, grad, target_shape):
        if grad.shape == target_shape:
            case = "same-shape"
        elif target_shape == ():
            case = "scalar-sum"
        elif len(grad.shape) == 2 and len(target_shape) == 1:
            case = "row-reduce"
        else:
            case = "other"
        reduce_counts[case] += 1
        if case == "row-reduce":
            reduce_shapes[(grad.shape, target_shape)] += 1
        t0 = time.perf_counter()
        out = orig_reduce(self, grad, target_shape)
        reduce_time[case] += time.perf_counter() - t0
        return out

    Tensor._reduce_grad = counted_reduce

    # -- wrap __init__: count constructions inside a _bw closure -----
    orig_init = Tensor.__init__
    bw_init_counts = Counter()
    total_init = [0]

    def counted_init(self, *args, **kwargs):
        total_init[0] += 1
        frame = sys._getframe(1)
        # Day 21: _bw* — narrow's closures are named _bw1/_bw2, and
        # the audit (which labels by qualname substring) counts
        # them; an exact "_bw" match missed 6,432 narrow + 804
        # getitem constructions per epoch.
        if frame is not None and frame.f_code.co_name.startswith("_bw"):
            bw_init_counts[_op_of_bw_frame(frame)] += 1
        return orig_init(self, *args, **kwargs)

    Tensor.__init__ = counted_init

    # -- one epoch, backward only (same loop as profile_backward) -----
    model, loss_fn = trainer.model, trainer.loss_fn
    model.train()
    trainer.optimizer.zero_grad()
    t0 = time.perf_counter()
    for xb, yb in train_loader:
        x, y = lm_batch((xb, yb))
        loss = loss_fn(model(x), y)
        loss.backward()
        trainer.optimizer.zero_grad()
    epoch_s = time.perf_counter() - t0

    Tensor._reduce_grad = orig_reduce
    Tensor.__init__ = orig_init

    n_reduce = sum(reduce_counts.values())
    print(f"\n== _reduce_grad per epoch ({n_reduce} calls, "
          f"epoch {epoch_s:.2f}s) ==")
    for case in ("same-shape", "row-reduce", "scalar-sum", "other"):
        n = reduce_counts[case]
        t = reduce_time[case]
        print(f"  {case:12s} {n:6d} calls  {100 * n / max(n_reduce, 1):5.1f}%"
              f"  {t:7.3f}s  {1000 * t / max(n, 1):6.3f} ms/call")
    print("  dominant row-reduce shapes (grad -> target):")
    for (gshape, tshape), n in reduce_shapes.most_common(5):
        print(f"    {gshape} -> {tshape}: {n} calls")

    n_bw_init = sum(bw_init_counts.values())
    print(f"\n== Tensor.__init__ inside backward "
          f"({n_bw_init} of {total_init[0]} constructions) ==")
    for op, n in bw_init_counts.most_common(12):
        print(f"  bw:{op:28s} {n:6d}  {100 * n / max(n_bw_init, 1):5.1f}%")

    # -- isolated row-reduction timing at the epoch's shapes ----------
    # (current path: the C kernel when built, else the Python loop)
    print("\n== row-reduce in isolation, 2000 calls each ==")
    for (rows, cols) in ((8, 16), (8, 64), (8, 384)):
        g = Tensor([0.001 * ((i * 7) % 11 - 5) for i in range(rows * cols)],
                   shape=(rows, cols))
        dummy = Tensor([0.0] * cols, shape=(cols,))
        t0 = time.perf_counter()
        for _ in range(2000):
            dummy._reduce_grad(g, (cols,))
        dt = time.perf_counter() - t0
        print(f"  ({rows}, {cols}) -> ({cols},): {1000 * dt / 2000:.4f} ms/call")

    print("OK — reduce-grad profile complete. No code was changed by "
          "this script.")


if __name__ == "__main__":
    main()
