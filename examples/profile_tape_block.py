"""Profile the tape TransformerBlock step (Day 18, Month 6 — profile first).

Day 17 left the tape 1.50-1.66x SLOWER than the Tensor engine on the
1-block TinyGPT (10-11 ms/step vs 6.8 ms/step, 36 records/step) and
the tape-vs-Tensor MLP benches flipped too. Before optimising the
tape, this script measures where the tape step's time actually goes
— measurement only, it changes no training code.

Same block as ``bench_tape_transformer.py`` (1 block, d_model 16,
seq 8, single head, exact GELU, 30 steps). Two views, both printed:

1. Phase timers, accumulated over the 30 steps: Tape + leaf
   construction (11 leaves + the fresh pos/mask/onehot constants),
   forward (block + head + MSE loss), ``loss.backward()``, and the
   fused SGD step.
2. A record census of one step's tape (records by op code — how
   many of the 28 are the fused GELU's 1 record, vs 9 composed),
   plus an isolated timing of the GELU alone, composed vs fused
   (forward + backward on an (8, 64) leaf, median of 30 reps
   after 5 warm-up, Day 20) so the fused op's saving is a
   measured number, not a guess. Day 21 adds the same isolated
   timing for every remaining Python backward branch at the
   block's shapes (layernorm / softmax / GELU / gather / transpose
   / tanh / add / mul, plus a matmul control whose grads are
   already C) — the table that picks the next C kernel. A cProfile of
   one full tape step (forward + backward) is printed too.

    python3 examples/profile_tape_block.py

Takes ~30s. Nothing here changes the model or the training code.
"""

import cProfile
import math
import pstats
import statistics
import sys
import time
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from darklearn import BPETokenizer, sinusoidal_positional_encoding
from darklearn.darkcore import (
    OP_NAMES, CoreTensor, Tape, fused_sgd_step,
)
from bench_tape_transformer import (
    D_MODEL, SEQ_LEN, STEPS, LR, MOMENTUM,
    _causal_mask, _flat, _onehot, _tape_gelu,
    make_weights, tape_arrays, tape_block,
)

HERE = Path(__file__).resolve().parent


def setup():
    """Same window + weights as bench_tape_transformer."""
    text = (HERE / "darklearn_story.txt").read_text()
    tok = BPETokenizer()
    tok.train(text, vocab_size=384)
    ids = tok.encode(text)[:SEQ_LEN]
    targets = tok.encode(text)[1:SEQ_LEN]
    vocab = tok.vocab_size
    P = make_weights(tok)
    A = tape_arrays(P, vocab)
    pos_flat = _flat(sinusoidal_positional_encoding(
        SEQ_LEN, D_MODEL).tolist())
    mask_flat = _causal_mask(SEQ_LEN)
    onehot_flat = _onehot(targets, vocab)
    scale = 1.0 / math.sqrt(D_MODEL)
    return A, ids, vocab, pos_flat, mask_flat, onehot_flat, scale


def build_step(A, ids, vocab, pos_flat, mask_flat, onehot_flat, scale):
    """One tape step's forward, with per-phase timers.

    Returns (loss, tape, leaves, timings) where timings is a dict of
    seconds spent in leaf construction / forward.
    """
    t0 = time.perf_counter()
    tape = Tape()
    leaves = {
        "emb": tape.leaf(A["emb"], shape=(vocab, D_MODEL)),
        "wq": tape.leaf(A["wq"], shape=(D_MODEL, D_MODEL)),
        "wk": tape.leaf(A["wk"], shape=(D_MODEL, D_MODEL)),
        "wv": tape.leaf(A["wv"], shape=(D_MODEL, D_MODEL)),
        "wo": tape.leaf(A["wo"], shape=(D_MODEL, D_MODEL)),
        "w1": tape.leaf(A["w1"], shape=(D_MODEL, 4 * D_MODEL)),
        "b1": tape.leaf(A["b1"], shape=(4 * D_MODEL,)),
        "w2": tape.leaf(A["w2"], shape=(4 * D_MODEL, D_MODEL)),
        "b2": tape.leaf(A["b2"], shape=(D_MODEL,)),
        "wh": tape.leaf(A["wh"], shape=(D_MODEL, vocab)),
        "bh": tape.leaf(A["bh"], shape=(vocab,)),
    }
    # Fresh constants per tape (a CoreTensor registered on one tape
    # cannot be reused on the next).
    pos = CoreTensor(pos_flat, shape=(SEQ_LEN, D_MODEL))
    mask = CoreTensor(mask_flat, shape=(SEQ_LEN, SEQ_LEN))
    onehot = CoreTensor(onehot_flat, shape=(SEQ_LEN - 1, vocab))
    leaf_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = leaves["emb"].gather_rows(ids) + pos
    x = tape_block(x, leaves, scale, mask)
    logits = x @ leaves["wh"] + leaves["bh"]
    pred = logits.gather_rows(list(range(SEQ_LEN - 1)))
    diff = pred - onehot
    loss = (diff * diff).sum() / float((SEQ_LEN - 1) * vocab)
    fwd_s = time.perf_counter() - t0
    return loss, tape, leaves, {"leaf": leaf_s, "forward": fwd_s}


def time_ops_isolated():
    """Each remaining Python backward branch in isolation, at the
    block's shapes — forward + backward, median of 30 reps after 5
    warm-up, fresh tape each (same method as the GELU timing above).

    Day 21: the block's backward is still 52.2% of the tape step
    (3.25 ms/step, Day 20) and the matmul grads are already C, so
    this table says which Python branch is the next C kernel —
    layernorm / softmax / GELU / gather / transpose / tanh / add /
    mul at (8, 16), (8, 8) or (8, 64), plus a matmul control (C
    grads already) so the table's scale is honest. Returns a list
    of (name, shape, fwd_ms, bwd_ms, records).
    """
    vals = [0.01 * ((i * 7) % 13 - 6) for i in range(384 * 16)]
    ids = [0, 5, 2, 7, 1, 3, 6, 4]
    warmup, reps = 5, 30

    def time_one(setup, fn):
        # setup(tape) builds the leaves (untimed, like the GELU
        # helper); fn(*leaves) applies the op; the loss is (y*y).sum().
        fwd, bwd = [], []
        n_records = 0
        for r in range(warmup + reps):
            tape = Tape()
            ins = setup(tape)
            t0 = time.perf_counter()
            y = fn(*ins)
            loss = (y * y).sum()
            f = time.perf_counter() - t0
            t0 = time.perf_counter()
            loss.backward()
            b = time.perf_counter() - t0
            if r >= warmup:
                fwd.append(f)
                bwd.append(b)
            n_records = len(tape.records)
        return (statistics.median(fwd), statistics.median(bwd),
                n_records)

    def one(n, shape):
        return lambda t: (t.leaf(vals[:n], shape=shape),)

    def two(n, shape):
        return lambda t: (t.leaf(vals[:n], shape=shape),
                          t.leaf(vals[:n], shape=shape))

    ops = [
        ("layernorm", "(8, 16)", one(128, (8, 16)),
         lambda x: x.layer_norm()),
        ("softmax", "(8, 8)", one(64, (8, 8)),
         lambda x: x.softmax()),
        ("gelu", "(8, 64)", one(512, (8, 64)),
         lambda x: x.gelu()),
        ("gather_rows", "(384, 16) -> (8, 16)",
         lambda t: (t.leaf(vals, shape=(384, 16)),),
         lambda x: x.gather_rows(ids)),
        ("transpose", "(8, 16)", one(128, (8, 16)),
         lambda x: x.transpose()),
        ("tanh", "(8, 64)", one(512, (8, 64)),
         lambda x: x.tanh()),
        ("add", "(8, 64)", two(512, (8, 64)),
         lambda x, y: x + y),
        ("mul", "(8, 64)", two(512, (8, 64)),
         lambda x, y: x * y),
        ("matmul (C grads)", "(8, 16) @ (16, 16)",
         lambda t: (t.leaf(vals[:128], shape=(8, 16)),
                    t.leaf(vals[:256], shape=(16, 16))),
         lambda x, w: x @ w),
    ]
    rows = []
    for name, shape, setup, fn in ops:
        f, b, n = time_one(setup, fn)
        rows.append((name, shape, 1000 * f, 1000 * b, n))
    return rows


def time_gelu_isolated():
    """GELU alone, composed vs fused, forward + backward, on an
    (8, 64) leaf (the MLP width in the tape block) — 5 warm-up reps
    (discarded) then the median of 30 reps, fresh tape each, so one
    GC pause cannot dominate the reported number the way the first
    Day 19 run's 1.449 ms fused GELU did. Returns (composed_ms,
    fused_ms, records)."""
    n = SEQ_LEN * 4 * D_MODEL
    vals = [0.01 * ((i * 7) % 13 - 6) for i in range(n)]
    warmup = 5
    reps = 30

    def time_one(fn):
        fwd, bwd = [], []
        n_records = 0
        for r in range(warmup + reps):
            tape = Tape()
            x = tape.leaf(vals, shape=(SEQ_LEN, 4 * D_MODEL))
            t0 = time.perf_counter()
            y = fn(x)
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

    c_fwd, c_bwd, c_records = time_one(_tape_gelu)
    f_fwd, f_bwd, f_records = time_one(lambda x: x.gelu())
    return (c_fwd, c_bwd, c_records), (f_fwd, f_bwd, f_records)


def main():
    A, ids, vocab, pos_flat, mask_flat, onehot_flat, scale = setup()
    order = ("emb", "wq", "wk", "wv", "wo", "w1", "b1", "w2", "b2",
             "wh", "bh")
    print(f"window: {SEQ_LEN} tokens  vocab: {vocab}  "
          f"d_model: {D_MODEL}  steps: {STEPS}")

    # Phase timers over the 30 training steps.
    leaf_s = fwd_s = bwd_s = step_s = 0.0
    state = None
    census = None
    for _ in range(STEPS):
        loss, tape, leaves, t = build_step(
            A, ids, vocab, pos_flat, mask_flat, onehot_flat, scale)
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
        state = fused_sgd_step([A[k] for k in order],
                               [leaves[k].grad for k in order],
                               LR, momentum=MOMENTUM, state=state)
        step_s += time.perf_counter() - t0
    total = leaf_s + fwd_s + bwd_s + step_s
    print(f"\n== tape step phases, {STEPS} steps, "
          f"{1000 * total / STEPS:.2f} ms/step ==")
    print(f"  Tape + 11 leaves + constants: {leaf_s:7.3f}s  "
          f"({100 * leaf_s / total:5.1f}%)  {1000 * leaf_s / STEPS:.2f} ms/step")
    print(f"  forward (block + head + loss): {fwd_s:7.3f}s  "
          f"({100 * fwd_s / total:5.1f}%)  {1000 * fwd_s / STEPS:.2f} ms/step")
    print(f"  loss.backward():               {bwd_s:7.3f}s  "
          f"({100 * bwd_s / total:5.1f}%)  {1000 * bwd_s / STEPS:.2f} ms/step")
    print(f"  fused SGD step:                {step_s:7.3f}s  "
          f"({100 * step_s / total:5.1f}%)  {1000 * step_s / STEPS:.2f} ms/step")
    print(f"  total:                         {total:7.3f}s")

    print(f"\n== record census, one step ({sum(census.values())} records) ==")
    for name, n in sorted(census.items(), key=lambda kv: -kv[1]):
        print(f"  {name:18s} {n:3d}")

    (c_fwd, c_bwd, c_records), (f_fwd, f_bwd, f_records) = \
        time_gelu_isolated()
    c_total = c_fwd + c_bwd
    f_total = f_fwd + f_bwd
    step_ms = 1000 * total / STEPS
    print(f"\n== GELU in isolation, (8, 64), "
          f"median of 30 reps after 5 warm-up ==")
    print(f"  composed ({c_records} records): forward {1000 * c_fwd:.3f} ms"
          f" + backward {1000 * c_bwd:.3f} ms = {1000 * c_total:.3f} ms"
          f"  ({100 * c_total / (total / STEPS):.1f}% of one tape step)")
    print(f"  fused    ({f_records} record):  forward {1000 * f_fwd:.3f} ms"
          f" + backward {1000 * f_bwd:.3f} ms = {1000 * f_total:.3f} ms"
          f"  ({100 * f_total / (total / STEPS):.1f}% of one tape step)")
    print(f"  fused/composed: {f_total / c_total:.2f}x "
          f"(saves {1000 * (c_total - f_total):.3f} ms per step)")

    rows = time_ops_isolated()
    step_ms = 1000 * total / STEPS
    print("\n== per-op backward in isolation, block shapes, "
          "median of 30 reps after 5 warm-up ==")
    print(f"  {'op':18s} {'shape':22s} {'fwd ms':>8} {'bwd ms':>8} "
          f"{'records':>7}  {'bwd % of step':>13}")
    for name, shape, f_ms, b_ms, n in sorted(rows, key=lambda r: -r[3]):
        print(f"  {name:18s} {shape:22s} {f_ms:8.3f} {b_ms:8.3f} "
              f"{n:7d}  {100 * b_ms / step_ms:12.1f}%")
    top = max(rows, key=lambda r: r[3])
    print(f"  biggest backward: {top[0]} at {top[3]:.3f} ms "
          f"({100 * top[3] / step_ms:.1f}% of one {step_ms:.2f} ms step)")

    print("\n== cProfile: one full tape step (build + forward + backward) ==")
    pr = cProfile.Profile()
    pr.enable()
    loss, tape, leaves, _ = build_step(
        A, ids, vocab, pos_flat, mask_flat, onehot_flat, scale)
    loss.backward()
    pr.disable()
    out = StringIO()
    pstats.Stats(pr, stream=out).sort_stats("cumulative").print_stats(12)
    print(out.getvalue())
    print("OK — tape-block profile complete. No code was changed by "
          "this script.")


if __name__ == "__main__":
    main()
