"""Profile the forward machinery + the three Day 28 leads (Day 28).

Day 27 left the epoch at ~1.05s with forward at 68.6% and the top
forward sink as ``_new`` machinery (0.297s cumulative, 33,015 calls)
and ``__mul__`` (0.269s cumulative, 3,618 calls), and backward's top
sink as the topo-sort ``build`` (0.094s cumulative, 63,516 calls).
This script answers the four Day 28 questions before any of them is
optimised — measurement only, it changes no training code:

1. ``_new`` / ``__init__``: which ops build via ``_new`` (by op label),
   and what does ``Tensor.__init__`` cost inside forward — and is the
   C-kernel forward value already a fresh ``array('f')`` that ``_new``
   copies a second time?
2. ``__mul__`` forward: which case (scalar / same-shape / broadcast /
   reversed / 0-d) still runs Python loops, by call count + time?
3. Topo-sort ``build``: call count + per-call cost inside
   ``loss.backward()``.
4. ``narrow_grad_c`` wrapper: how much of its 0.050s own time (Day 27)
   is the ``array.frombytes`` copy vs the C call itself?

Day 29 adds two more questions, same setup (the Day 28 audit left
8,799 ``Tensor.__init__`` calls/epoch: SDPA 1,608, getitem 804,
CrossEntropyLoss 804, sub 804, sum 804):

5. ``__add__`` / ``__sub__`` forward: which case (same-shape /
   bias-add / 0-d-operand / reversed / fallback) still runs Python
   loops, by call count + time? The C kernel covers same-shape and
   bias-add (Days 23/28); the 0-d case is CrossEntropyLoss's
   ``row - Tensor([m])`` and ``shifted - log_sum``.
6. ``_new`` list vs array: which ops still pass a *list* to ``_new``
   (so ``__init__`` runs) and which already pass a fresh ``array``
   (so Day 28's ``_new`` ownership takes them to ``_new_raw``)? The
   list ones are the candidates for a ``_new_raw`` conversion.

Same setup as ``profile_forward.py`` (story corpus, seq_len 8,
d_model 16, 2 TransformerBlocks, batch 8, 51 batches/epoch).

    python3 examples/profile_forward_machinery.py

Takes ~1 minute. Nothing here changes the model or the training code.
"""

import cProfile
import pstats
import sys
import time
from array import array
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import darklearn.darkcore as darkcore
from darklearn import Tensor
from darklearn.tensor import _C_AVAILABLE
from profile_forward import build, fresh_trainer, lm_batch


def _timeit(fn, reps=200):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def count_new_by_op(trainer, train_loader):
    """One forward-only epoch with _new wrapped: counts + times by op."""
    from darklearn.tensor import Tensor as T

    counts = {}
    times = {}
    real_new = T._new

    def counting(self, flat, shape, parents, op, backward_fn):
        t0 = time.perf_counter()
        out = real_new(self, flat, shape, parents, op, backward_fn)
        dt = time.perf_counter() - t0
        counts[op] = counts.get(op, 0) + 1
        times[op] = times.get(op, 0.0) + dt
        return out

    T._new = counting
    try:
        model, loss_fn = trainer.model, trainer.loss_fn
        model.train()
        trainer.optimizer.zero_grad()
        for xb, yb in train_loader:
            x, y = lm_batch((xb, yb))
            loss = loss_fn(model(x), y)
            loss.backward()
            trainer.optimizer.zero_grad()
    finally:
        T._new = real_new
    return counts, times


def time_mul_by_case(trainer, train_loader):
    """One forward-only epoch with __mul__ wrapped: count + time by case."""
    real_mul = Tensor.__mul__
    counts = {}
    times = {}

    def timed(self, other):
        from darklearn.tensor import _is_scalar
        if _is_scalar(other):
            case = "scalar"
        else:
            o = other if isinstance(other, Tensor) else Tensor(other)
            if self.shape == o.shape:
                case = "same-shape"
            elif (len(self.shape) == 2 and len(o.shape) == 1
                    and self.shape[1] == o.shape[0]):
                case = "broadcast"
            elif (len(o.shape) == 2 and len(self.shape) == 1
                    and o.shape[1] == self.shape[0]):
                case = "reversed"
            else:
                case = "other"
        t0 = time.perf_counter()
        out = real_mul(self, other)
        dt = time.perf_counter() - t0
        counts[case] = counts.get(case, 0) + 1
        times[case] = times.get(case, 0.0) + dt
        return out

    Tensor.__mul__ = timed
    try:
        model, loss_fn = trainer.model, trainer.loss_fn
        model.train()
        trainer.optimizer.zero_grad()
        for xb, yb in train_loader:
            x, y = lm_batch((xb, yb))
            loss = loss_fn(model(x), y)
            loss.backward()
            trainer.optimizer.zero_grad()
    finally:
        Tensor.__mul__ = real_mul
    return counts, times


def time_add_sub_by_case(trainer, train_loader):
    """One epoch with __add__/__sub__ wrapped: count + time by case.

    Cases mirror time_mul_by_case, plus the 0-d-operand case (a ()
    Tensor on either side — CrossEntropyLoss's ``row - Tensor([m])``)
    which the C kernel does not cover yet. ``__radd__``/``__rsub__``
    delegate to these, so they are counted here too.
    """
    from darklearn.tensor import _is_scalar
    counts = {}
    times = {}

    def _case(self, other):
        if _is_scalar(other):
            return "scalar"
        o = other if isinstance(other, Tensor) else Tensor(other)
        if self.shape == o.shape:
            return "same-shape"
        if (len(self.shape) == 2 and len(o.shape) == 1
                and self.shape[1] == o.shape[0]):
            return "bias"
        if (len(o.shape) == 2 and len(self.shape) == 1
                and o.shape[1] == self.shape[0]):
            return "reversed"
        if self.shape == () or o.shape == ():
            return "zero-d"
        return "other"

    def _timed(op):
        def timed(self, other):
            case = _case(self, other)
            t0 = time.perf_counter()
            out = op(self, other)
            dt = time.perf_counter() - t0
            counts[case] = counts.get(case, 0) + 1
            times[case] = times.get(case, 0.0) + dt
            return out
        return timed

    real_add, real_sub = Tensor.__add__, Tensor.__sub__
    Tensor.__add__ = _timed(real_add)
    Tensor.__sub__ = _timed(real_sub)
    try:
        model, loss_fn = trainer.model, trainer.loss_fn
        model.train()
        trainer.optimizer.zero_grad()
        for xb, yb in train_loader:
            x, y = lm_batch((xb, yb))
            loss = loss_fn(model(x), y)
            loss.backward()
            trainer.optimizer.zero_grad()
    finally:
        Tensor.__add__, Tensor.__sub__ = real_add, real_sub
    return counts, times


def count_new_list_vs_array(trainer, train_loader):
    """One epoch with _new wrapped: list vs fresh-array input, by op.

    Day 28's ``_new`` takes ownership of a fresh ``array('f')``
    (straight to ``_new_raw``); a list still goes through
    ``Tensor.__init__``. This counts which ops still pass lists.
    """
    from darklearn.tensor import Tensor as T

    counts = {}
    real_new = T._new

    def counting(self, flat, shape, parents, op, backward_fn):
        kind = "array" if isinstance(flat, array) else "list"
        counts[(op, kind)] = counts.get((op, kind), 0) + 1
        return real_new(self, flat, shape, parents, op, backward_fn)

    T._new = counting
    try:
        model, loss_fn = trainer.model, trainer.loss_fn
        model.train()
        trainer.optimizer.zero_grad()
        for xb, yb in train_loader:
            x, y = lm_batch((xb, yb))
            loss = loss_fn(model(x), y)
            loss.backward()
            trainer.optimizer.zero_grad()
    finally:
        T._new = real_new
    return counts


def profile_build(trainer, train_loader):
    """cProfile around loss.backward() only, filtered to the build frame."""
    model, loss_fn = trainer.model, trainer.loss_fn
    model.train()
    trainer.optimizer.zero_grad()
    pr = cProfile.Profile()
    for xb, yb in train_loader:
        x, y = lm_batch((xb, yb))
        loss = loss_fn(model(x), y)
        pr.enable()
        loss.backward()
        pr.disable()
        trainer.optimizer.zero_grad()
    out = StringIO()
    stats = pstats.Stats(pr, stream=out).sort_stats("cumulative")
    stats.print_stats(25)
    text = out.getvalue()
    lines = [ln for ln in text.splitlines()
             if "build" in ln or "_backward" in ln or "backward" in ln
             or "ncalls" in ln]
    return "\n".join(lines)


def time_narrow_grad_wrapper():
    """Isolated: the narrow_grad_c wrapper vs the raw C call.

    Epoch shapes: the narrow grads are (8, 16) -> (8, 16) row blocks
    and (8, 384) -> (8, 384) blocks in the epoch; time both.
    """
    if not _C_AVAILABLE:
        return "C core not built — wrapper timing needs the C kernel."
    results = []
    for (rows, cols, dim, start, length) in [
            (8, 16, 1, 0, 8), (8, 384, 1, 0, 8), (8, 64, 0, 0, 4)]:
        need = length * cols if dim == 0 else rows * length
        g = array("f", [0.5] * need)
        wrap = lambda: darkcore.narrow_grad_c(g, rows, cols, dim,
                                              start, length)
        raw = lambda: darkcore._C.narrow_grad(g, rows, cols, dim,
                                              start, length)
        # The wrapper allocates the array + frombytes; the raw call
        # allocates the bytes only. The gap is the wrapper's own cost.
        tw = _timeit(wrap, reps=300)
        tr = _timeit(raw, reps=300)
        # A plain frombytes of the same size, for scale.
        raw_bytes = darkcore._C.narrow_grad(g, rows, cols, dim,
                                            start, length)
        tfb = _timeit(lambda: _frombytes(raw_bytes), reps=300)
        results.append(
            f"  ({rows},{cols}) dim {dim} len {length}: wrapper "
            f"{1000 * tw:.4f} ms vs raw C {1000 * tr:.4f} ms "
            f"(frombytes alone {1000 * tfb:.4f} ms)")
    return "\n".join(results)


def _frombytes(raw):
    out = array("f")
    out.frombytes(raw)
    return out


def time_new_vs_new_raw():
    """Isolated: _new(list) vs _new_raw(fresh array) per call."""
    parent = Tensor([1.0, 2.0], shape=(2,), requires_grad=True)
    flat = [0.5] * 128
    arr = array("f", [0.5] * 128)
    t_new = _timeit(
        lambda: parent._new(flat, (128,), (parent,), "add", lambda: None),
        reps=500)
    t_raw = _timeit(
        lambda: parent._new_raw(array("f", arr), (128,), (parent,),
                                "add", lambda: None),
        reps=500)
    # _new_raw with the SAME array object (no copy at all) is the
    # floor: what the C-kernel forward sites can reach.
    t_raw_nocopy = _timeit(
        lambda: parent._new_raw(arr, (128,), (parent,), "add",
                                lambda: None),
        reps=500)
    return (f"  _new(list, 128):        {1000 * t_new:.4f} ms/call\n"
            f"  _new_raw(array copy):   {1000 * t_raw:.4f} ms/call\n"
            f"  _new_raw(same array):   {1000 * t_raw_nocopy:.4f} ms/call")


def main():
    tok, train_loader = build()
    trainer = fresh_trainer(tok)

    print("\n== _new by op label, one forward+backward epoch ==")
    counts, times = count_new_by_op(trainer, train_loader)
    total_n = sum(counts.values())
    total_t = sum(times.values())
    for op in sorted(counts, key=lambda o: -counts[o]):
        print(f"  {op:12s} {counts[op]:6d} calls  {1000 * times[op]:8.2f} ms "
              f"({100 * counts[op] / total_n:4.1f}% of calls)")
    print(f"  {'TOTAL':12s} {total_n:6d} calls  {1000 * total_t:8.2f} ms")

    print("\n== __mul__ forward by case, one epoch ==")
    mcounts, mtimes = time_mul_by_case(trainer, train_loader)
    mtotal = sum(mcounts.values())
    for case in sorted(mcounts, key=lambda c: -mtimes[c]):
        print(f"  {case:12s} {mcounts[case]:6d} calls  "
              f"{1000 * mtimes[case]:8.2f} ms "
              f"({100 * mtimes[case] / sum(mtimes.values()):4.1f}% of mul "
              f"time)")
    print(f"  {'TOTAL':12s} {mtotal:6d} calls  "
          f"{1000 * sum(mtimes.values()):8.2f} ms")

    print("\n== __add__ / __sub__ forward by case, one epoch (Day 29) ==")
    acounts, atimes = time_add_sub_by_case(trainer, train_loader)
    atotal = sum(acounts.values())
    for case in sorted(acounts, key=lambda c: -atimes[c]):
        print(f"  {case:12s} {acounts[case]:6d} calls  "
              f"{1000 * atimes[case]:8.2f} ms "
              f"({100 * atimes[case] / sum(atimes.values()):4.1f}% of "
              f"add/sub time)")
    print(f"  {'TOTAL':12s} {atotal:6d} calls  "
          f"{1000 * sum(atimes.values()):8.2f} ms")

    print("\n== _new list vs fresh array, by op (Day 29) ==")
    ncounts = count_new_list_vs_array(trainer, train_loader)
    ops = sorted({op for op, _ in ncounts},
                 key=lambda o: -sum(ncounts.get((o, k), 0)
                                    for k in ("list", "array")))
    for op in ops:
        print(f"  {op:12s} list {ncounts.get((op, 'list'), 0):6d}  "
              f"array {ncounts.get((op, 'array'), 0):6d}")
    print(f"  {'TOTAL':12s} list "
          f"{sum(v for (o, k), v in ncounts.items() if k == 'list'):6d}  "
          f"array "
          f"{sum(v for (o, k), v in ncounts.items() if k == 'array'):6d}")

    print("\n== cProfile: loss.backward() only, build / backward frames ==")
    print(profile_build(trainer, train_loader))

    print("\n== narrow_grad_c wrapper vs raw C call (isolated, best of 300) ==")
    print(time_narrow_grad_wrapper())

    print("\n== _new(list) vs _new_raw(array) per call (isolated, best of 500) ==")
    print(time_new_vs_new_raw())
    print("OK — forward-machinery profile complete. No code was changed "
          "by this script.")


if __name__ == "__main__":
    main()
