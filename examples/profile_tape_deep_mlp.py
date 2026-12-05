"""Profile the deep-MLP tape step (Day 19, Month 6 — profile first).

Day 18 left the deep MLP (2 -> 16 -> 16 -> 1) 2.25x slower on the
tape than on the Tensor engine (2.70 vs 1.20 ms/step), and the
Day 19 leaf fix did not move that ratio outside noise (2.35-2.52x
across three runs) — the leaves are ~1-2% of that step, so the
cost must be elsewhere. Before optimising the tape further, this
script measures where the deep-MLP tape step's time actually goes
— measurement only, it changes no training code.

Same setup as ``bench_tape_vs_tensor.py`` train_tape_deep (same
data, same seeded weights, lr 0.2, momentum 0.9, 200 full-batch
steps). Three views, all printed:

1. Phase timers, accumulated over the 200 steps: Tape + leaf
   construction (6 leaves), forward (2x fused_linear_relu +
   matmul + MSE loss), ``loss.backward()``, and the fused SGD step.
2. A record census of one step's tape.
3. An isolated timing of one fused linear+ReLU layer (batch 64,
   16 -> 16) vs the composed form (matmul + add + ReLU, with the
   transpose record the composition needs), forward + backward,
   median of 30 reps after 5 warm-up (Day 20) — so the fused op's
   share of the step is a measured number. A cProfile of one
   full tape step is printed too.

    python3 examples/profile_tape_deep_mlp.py

Takes ~10s. Nothing here changes the model or the training code.
"""

import cProfile
import pstats
import statistics
import sys
import time
from array import array
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from darklearn import Linear
from darklearn.darkcore import (
    OP_NAMES, CoreTensor, Tape, fused_linear_relu, fused_sgd_step,
)
from bench_tape_vs_tensor import (
    DEEP_LR, MOMENTUM, STEPS, _flat, make_data,
)

BATCH = 64


def setup():
    """Same data + weights as bench_tape_vs_tensor train_tape_deep."""
    xs, ys = make_data()
    lin1 = Linear(2, 16, seed=1)
    lin2 = Linear(16, 16, seed=2)
    lin3 = Linear(16, 1, seed=3)
    W = {
        "w1": array("f", _flat(lin1.weight.tolist())),
        "b1": array("f", lin1.bias.tolist()),
        "w2": array("f", _flat(lin2.weight.tolist())),
        "b2": array("f", lin2.bias.tolist()),
        "w3": array("f", _flat(lin3.weight.tolist())),
        "b3": array("f", lin3.bias.tolist()),
    }
    return xs, ys, W


def build_step(xs, ys, W):
    """One tape step's forward, with per-phase timers.

    Returns (loss, tape, leaves, timings) where timings is a dict
    of seconds spent in leaf construction / forward.
    """
    t0 = time.perf_counter()
    tape = Tape()
    w1t = tape.leaf(W["w1"], shape=(16, 2))
    b1t = tape.leaf(W["b1"], shape=(16,))
    w2t = tape.leaf(W["w2"], shape=(16, 16))
    b2t = tape.leaf(W["b2"], shape=(16,))
    w3t = tape.leaf(W["w3"], shape=(16, 1))
    b3t = tape.leaf(W["b3"], shape=(1,))
    leaves = (w1t, b1t, w2t, b2t, w3t, b3t)
    x = CoreTensor(_flat(xs), shape=(BATCH, 2))
    y = CoreTensor(ys, shape=(BATCH, 1))
    leaf_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    h1 = fused_linear_relu(x, w1t, b1t)
    h2 = fused_linear_relu(h1, w2t, b2t)
    pred = h2 @ w3t + b3t
    diff = pred - y
    loss = (diff * diff).sum() / 64.0
    fwd_s = time.perf_counter() - t0
    return loss, tape, leaves, {"leaf": leaf_s, "forward": fwd_s}


def time_fused_layer_isolated():
    """One fused linear+ReLU layer vs the composed form, forward +
    backward on a (64, 16) leaf -> (64, 16), 5 warm-up reps
    (discarded) then the median of 30 reps, fresh tape each, so one
    GC pause cannot dominate the reported number (Day 19's first
    run showed a 1.449 ms fused GELU outlier against a 0.52 ms
    median). Returns ((fused fwd, fused bwd, fused records),
    (composed fwd, composed bwd, composed records))."""
    import random
    rng = random.Random(19)
    vals = [rng.uniform(-1, 1) for _ in range(BATCH * 16)]
    wvals = [rng.uniform(-0.5, 0.5) for _ in range(16 * 16)]
    bvals = [rng.uniform(-0.5, 0.5) for _ in range(16)]
    warmup = 5
    reps = 30

    def time_one(fn):
        fwd, bwd = [], []
        n_records = 0
        for r in range(warmup + reps):
            tape = Tape()
            x = tape.leaf(vals, shape=(BATCH, 16))
            w = tape.leaf(wvals, shape=(16, 16))
            b = tape.leaf(bvals, shape=(16,))
            t0 = time.perf_counter()
            y = fn(x, w, b)
            loss = (y * y).sum()
            f = time.perf_counter() - t0
            t0 = time.perf_counter()
            loss.backward()
            b = time.perf_counter() - t0
            if r >= warmup:
                fwd.append(f)
                bwd.append(b)
            n_records = len(tape.records)
        return statistics.median(fwd), statistics.median(bwd), n_records

    fused = time_one(lambda x, w, b: fused_linear_relu(x, w, b))
    composed = time_one(
        lambda x, w, b: (x @ w.transpose() + b).relu())
    return fused, composed


def main():
    xs, ys, W = setup()
    print(f"deep MLP 2 -> 16 -> 16 -> 1, batch {BATCH}, steps {STEPS}, "
          f"lr {DEEP_LR} momentum {MOMENTUM}")

    # Phase timers over the 200 training steps.
    leaf_s = fwd_s = bwd_s = step_s = 0.0
    state = None
    census = None
    params = [W[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")]
    for _ in range(STEPS):
        loss, tape, leaves, t = build_step(xs, ys, W)
        leaf_s += t["leaf"]
        fwd_s += t["forward"]
        if census is None:
            census = {}
            for op, _, _, _ in tape.records:
                census[OP_NAMES[op]] = census.get(OP_NAMES[op], 0) + 1
        t0 = time.perf_counter()
        loss.backward()
        bwd_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        state = fused_sgd_step(params, [leaf.grad for leaf in leaves],
                               DEEP_LR, momentum=MOMENTUM, state=state)
        step_s += time.perf_counter() - t0
    total = leaf_s + fwd_s + bwd_s + step_s
    print(f"\n== tape step phases, {STEPS} steps, "
          f"{1000 * total / STEPS:.2f} ms/step ==")
    print(f"  Tape + 6 leaves + constants: {leaf_s:7.3f}s  "
          f"({100 * leaf_s / total:5.1f}%)  {1000 * leaf_s / STEPS:.2f} ms/step")
    print(f"  forward (2x fused + head + loss): {fwd_s:7.3f}s  "
          f"({100 * fwd_s / total:5.1f}%)  {1000 * fwd_s / STEPS:.2f} ms/step")
    print(f"  loss.backward():               {bwd_s:7.3f}s  "
          f"({100 * bwd_s / total:5.1f}%)  {1000 * bwd_s / STEPS:.2f} ms/step")
    print(f"  fused SGD step:                {step_s:7.3f}s  "
          f"({100 * step_s / total:5.1f}%)  {1000 * step_s / STEPS:.2f} ms/step")
    print(f"  total:                         {total:7.3f}s")

    print(f"\n== record census, one step ({sum(census.values())} records) ==")
    for name, n in sorted(census.items(), key=lambda kv: -kv[1]):
        print(f"  {name:18s} {n:3d}")

    (f_fwd, f_bwd, f_records), (c_fwd, c_bwd, c_records) = \
        time_fused_layer_isolated()
    f_total = f_fwd + f_bwd
    c_total = c_fwd + c_bwd
    step_ms = 1000 * total / STEPS
    print(f"\n== one fused linear+ReLU layer in isolation, (64, 16) -> (64, 16), "
          f"median of 30 reps after 5 warm-up ==")
    print(f"  fused    ({f_records} record):  forward {1000 * f_fwd:.3f} ms"
          f" + backward {1000 * f_bwd:.3f} ms = {1000 * f_total:.3f} ms"
          f"  ({100 * 1000 * f_total / step_ms:.1f}% of one tape step)")
    print(f"  composed ({c_records} records): forward {1000 * c_fwd:.3f} ms"
          f" + backward {1000 * c_bwd:.3f} ms = {1000 * c_total:.3f} ms"
          f"  ({100 * 1000 * c_total / step_ms:.1f}% of one tape step)")
    print(f"  fused/composed: {f_total / c_total:.2f}x "
          f"(fused costs {1000 * (f_total - c_total):+.3f} ms per layer)")

    print("\n== cProfile: one full tape step (build + forward + backward) ==")
    pr = cProfile.Profile()
    pr.enable()
    loss, tape, leaves, _ = build_step(xs, ys, W)
    loss.backward()
    pr.disable()
    out = StringIO()
    pstats.Stats(pr, stream=out).sort_stats("cumulative").print_stats(12)
    print(out.getvalue())
    print("OK — deep-MLP tape profile complete. No code was changed "
          "by this script.")


if __name__ == "__main__":
    main()
