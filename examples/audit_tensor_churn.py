"""Audit Tensor-construction churn in one training epoch (Day 14, Month 6).

Day 13's profile showed 195,708 ``Tensor.__init__`` calls and 78,267
``Tensor.detach`` calls per tiny-LM epoch, with ``Tensor._bw`` the top
cProfile sink. This script answers *where* those constructions come
from, so the fix that follows removes real churn instead of guessing:

- ``op:<name>`` — graph nodes built by ``Tensor._new`` per forward op
  (add, mul, matmul, relu, ...): the nodes backward *needs*.
- ``bw:<op>`` — fresh grad Tensors built inside a backward closure
  (``Tensor(ga, ...)`` in ``__matmul__._bw``, ...).
- ``detach:<site>`` — ``detach()`` copies: ``_accum`` (first grad
  stored on a node), ``_reduce_grad`` (same-shape broadcast grad),
  ``backward`` (the root grad), or user code.
- ``direct:<site>`` — any other direct ``Tensor(...)`` construction.
- ``as_tensor:<kind>:<caller>`` (Day 15) — the throwaway wrapper
  ``Tensor._as_tensor`` builds for a non-Tensor operand, split by
  what it wraps (``scalar`` for a Python number, ``list`` for a
  list) and by the op that asked (``Tensor.__add__``, ...). The
  scalar ones are what the Day 15 fast path removes.
- ``transpose_from:<caller>`` (Day 15) — ``Tensor.transpose()``
  calls blamed on the real caller (``Linear.forward``,
  ``scaled_dot_product_attention``, ...), skipping the ``Tensor.T``
  property frame. The fix is a transpose-free matmul at the
  call site, so the site is what matters.
- ``_flatten`` calls (Day 17) — counted separately (top-level from
  ``Tensor.__init__`` vs recursive for nested lists). The Day 17
  baseline is 93,588 calls/epoch (93,135 top-level), 2.7s under
  the profiler — the fix is a fast path in ``__init__`` that sends
  flat lists / ``array('f')`` straight to the array constructor,
  which converts in C instead of a Python list comp.

Counts are collected by wrapping ``Tensor.__init__`` / ``Tensor._new``
with counters (frame inspection only labels the site; the counts are
exact). Same setup as ``profile_train_step.py`` (story corpus,
seq_len 8, d_model 16, 2 blocks, batch 8, 51 batches/epoch), one
training epoch via ``Trainer._run_batches``.

    python3 examples/audit_tensor_churn.py
"""

import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from darklearn import (
    Adam, BPETokenizer, CosineAnnealingLR, CrossEntropyLoss, DataLoader,
    Tensor, TextDataset, split_dataset,
)
from darklearn.trainer import Trainer
from train_tiny_lm_long import TinyGPT, lm_batch

HERE = Path(__file__).resolve().parent

# Day 13 baseline (2026-11-28, same setup, cProfile counts):
# Day 14 baseline (2026-11-29, after the _accum ownership fix):
# Day 16 baseline (2026-12-01, after shared grads + copy-on-write):
# Day 17 baseline (2026-12-02, before the __init__ fast path):
# Day 23 baseline (2026-12-08, after the fused GELU + getitem _from_raw):
# Day 24 baseline (2026-12-09, after softmax/gather_rows _from_raw
# + the broadcast mul kernel):
# Day 29 baseline (2026-12-14, after the _new_raw conversions,
# the C zero-d add/sub and the nn.py constants): the only
# Tensor.__init__ calls left are the DataLoader batches (102) and
# the per-batch root grad (51) + its detach (51).
BASELINE_INIT = 204
BASELINE_DETACH = 51
BASELINE_FLATTEN = 504


def _op_of_bw_frame(frame):
    """'Tensor.__matmul__' from a 'Tensor.__matmul__.<locals>._bw' frame."""
    q = frame.f_code.co_qualname
    return q.split(".<locals>")[0] if ".<locals>._bw" in q else q


def _real_caller(frame):
    """Qualname of the frame that caused ``frame``'s call, skipping
    the ``Tensor.T`` property (``Linear.forward`` calls ``weight.T``,
    which is what we want to blame, not the property itself)."""
    caller = frame.f_back
    while caller is not None and \
            caller.f_code.co_qualname == "Tensor.T":
        caller = caller.f_back
    return caller.f_code.co_qualname if caller is not None else "?"


def main():
    text = (HERE / "darklearn_story.txt").read_text()
    tok = BPETokenizer()
    tok.train(text, vocab_size=384)
    ids = tok.encode(text)
    ds = TextDataset.from_token_ids(ids, seq_len=8, stride=4)
    train_ds, _ = split_dataset(ds, val_fraction=0.2, seed=0)
    loader = DataLoader(train_ds, batch_size=8, shuffle=True, seed=0)
    model = TinyGPT(tok)
    opt = Adam(model.parameters(), lr=0.05)
    sched = CosineAnnealingLR(opt, T_max=10, eta_min=0.005)
    trainer = Trainer(model, CrossEntropyLoss(), opt, scheduler=sched,
                      max_grad_norm=1.0, batch_fn=lm_batch)
    print(f"train windows: {len(train_ds)}  batches/epoch: {len(loader)}")

    counts: Counter = Counter()
    op_counts: Counter = Counter()
    flat_counts: Counter = Counter()
    orig_init = Tensor.__init__
    orig_new = Tensor._new
    orig_detach = Tensor.detach
    import darklearn.tensor as tensor_mod
    orig_flatten = tensor_mod._flatten

    def counted_flatten(data):
        # Day 17: top-level calls are the ones ``__init__`` makes for
        # a list input; recursive calls are ``_flatten`` on a nested
        # row. The fast path removes the top-level flat-list calls.
        flat_counts["total"] += 1
        f = sys._getframe(1)
        if f.f_code.co_qualname != "_flatten":
            flat_counts["top:" + f.f_code.co_qualname] += 1
        return orig_flatten(data)

    tensor_mod._flatten = counted_flatten

    def counted_init(self, *args, **kwargs):
        counts["init_total"] += 1
        f = sys._getframe(1)
        q = f.f_code.co_qualname
        if q == "Tensor._new":
            op = f.f_locals.get("op", "?")
            counts[f"op:{op}"] += 1
        elif q == "Tensor.detach":
            counts["detach_total"] += 1
            caller = f.f_back
            cq = caller.f_code.co_qualname if caller else "?"
            if cq == "Tensor._reduce_grad":
                # one frame up: the _bw closure that asked for the reduce
                up = caller.f_back
                counts[f"detach:reduce_grad({_op_of_bw_frame(up)})"] += 1
            else:
                counts[f"detach:{cq}"] += 1
        elif q == "Tensor._as_tensor":
            # Day 15: split the throwaway wrappers by what they wrap —
            # a Python number (scalar op) vs a list (user construction).
            x = f.f_locals.get("x")
            if isinstance(x, bool):
                kind = "bool"
            elif isinstance(x, (int, float)):
                kind = "scalar"
            elif isinstance(x, (list, tuple)):
                kind = "list"
            else:
                kind = type(x).__name__
            caller = f.f_back
            cq = caller.f_code.co_qualname if caller else "?"
            counts[f"as_tensor:{kind}:{cq}"] += 1
        elif q == "Tensor.transpose":
            # Day 15: blame the real caller (Linear vs SDPA), not the
            # transpose itself — the fix is a transpose-free matmul
            # at the call site, so the site is what matters.
            counts[f"transpose_from:{_real_caller(f)}"] += 1
        elif ".<locals>._bw" in q:
            counts[f"bw:{_op_of_bw_frame(f)}"] += 1
        else:
            counts[f"direct:{q}"] += 1
        return orig_init(self, *args, **kwargs)

    def counted_new(self, flat, shape, parents, op, backward_fn):
        op_counts[op] += 1
        return orig_new(self, flat, shape, parents, op, backward_fn)

    Tensor.__init__ = counted_init
    Tensor._new = counted_new

    t0 = time.perf_counter()
    trainer._run_batches(loader, training=True)
    elapsed = time.perf_counter() - t0

    Tensor.__init__ = orig_init
    Tensor._new = orig_new
    tensor_mod._flatten = orig_flatten

    total = counts["init_total"]
    print(f"\none epoch: {elapsed:.2f}s (counters on), "
          f"{total} Tensor.__init__ calls "
          f"(Day 29 baseline: {BASELINE_INIT})")
    print(f"detach calls: {counts['detach_total']} "
          f"(Day 24 baseline: {BASELINE_DETACH})")
    print(f"_flatten calls: {flat_counts['total']} "
          f"(Day 17 baseline: {BASELINE_FLATTEN}, "
          f"top-level from __init__: "
          f"{flat_counts['top:Tensor.__init__']})")
    print(f"graph nodes (_new): {sum(op_counts.values())}")
    print(f"\n{'site':>42} {'count':>9} {'share':>7}")
    for site, n in counts.most_common():
        if site in ("init_total", "detach_total"):
            continue
        print(f"  {site:>40} {n:>9} {100.0 * n / total:6.1f}%")
    print("\ngraph nodes by op (_new):")
    for op, n in op_counts.most_common():
        print(f"  {op:>20} {n:>9}")
    print("\nOK — audit complete. No training code was changed.")


if __name__ == "__main__":
    main()
