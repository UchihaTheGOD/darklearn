"""Tape vs Tensor: train the same MLP both ways, compare time + loss
(Day 15, Month 6 — the Day 15 task 4 assessment).

The question: the per-op closures in ``Tensor.backward`` are the top
cProfile sink (Day 13), and the DarkCore tape has none — so is the
tape actually faster end to end? Both paths train the Day 1 MLP
(2 -> 8 -> 1) on the same synthetic data (``y = x0 + 2*x1``, 64
samples, full batch), from the *same* initial weights, with the same
optimizer step (``fused_sgd_step``, C when built) so the only
difference is the engine: forward + backward.

Scope, stated honestly: the tape cannot run TinyGPT yet — it has no
gather (Embedding), LayerNorm, softmax, GELU, sub or div — so this
comparison is on the MLP, the largest graph both engines can run.
The tape path builds a fresh Tape + fresh leaves per step (the tape
replays every record on backward, so one backward per tape) and that
leaf-copy cost is inside the tape timing. The MLP's hidden layer
uses the tape's flagship op, ``fused_linear_relu``.

    python3 examples/bench_tape_vs_tensor.py
"""

import sys
import time
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import Linear, MSELoss, ReLU, Sequential, Tensor
from darklearn.darkcore import (
    CoreTensor, Tape, fused_linear_relu, fused_sgd_step,
)

STEPS = 200
LR = 0.5
MOMENTUM = 0.9  # plain SGD stalls on this loss surface (0.36 -> 0.33
# in 200 steps); momentum 0.9 reaches ~0.0000. Same step on both paths.


def _flat(nested):
    return [float(x) for row in nested for x in row]


def make_data():
    import random
    rng = random.Random(0)
    xs = [[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(64)]
    ys = [x[0] + 2.0 * x[1] for x in xs]
    return xs, ys


def train_tensor(xs, ys, w1, b1, w2, b2):
    """Tensor engine: Sequential MLP + MSELoss, fused SGD step."""
    xt = Tensor(xs, shape=(64, 2))
    yt = Tensor(ys, shape=(64, 1))
    lin1 = Linear(2, 8, seed=1)
    lin2 = Linear(8, 1, seed=2)
    model = Sequential(lin1, ReLU(), lin2)
    # Identical start: overwrite the seeded weights with the shared ones.
    lin1.weight._data[:] = array("f", w1)
    lin1.bias._data[:] = array("f", b1)
    lin2.weight._data[:] = array("f", w2)
    lin2.bias._data[:] = array("f", b2)
    params = model.parameters()
    loss_fn = MSELoss()
    first = loss_fn(model(xt), yt).item()
    state = None
    t0 = time.perf_counter()
    for _ in range(STEPS):
        for p in params:
            p.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        state = fused_sgd_step(
            [p._data for p in params], [p.grad._data for p in params],
            LR, momentum=MOMENTUM, state=state)
    elapsed = time.perf_counter() - t0
    final = loss_fn(model(xt), yt).item()
    return first, final, elapsed


def train_tape(xs, ys, w1, b1, w2, b2):
    """Tape engine: CoreTensor + fresh Tape per step, same math.

    No ``__sub__`` on CoreTensor, so the MSE residual is
    ``pred + y * -1.0`` and the mean is ``sum() * (1/64)``.
    """
    W1 = array("f", w1)
    B1 = array("f", b1)
    W2 = array("f", w2)
    B2 = array("f", b2)
    n_records = 0
    state = None

    def loss_for(tape):
        # Fresh input values per call: a CoreTensor registered on one
        # tape cannot be reused on the next (one backward per tape).
        x = CoreTensor(_flat(xs), shape=(64, 2))
        neg_y = CoreTensor(ys, shape=(64, 1)) * -1.0
        w1t = tape.leaf(list(W1), shape=(8, 2))
        b1t = tape.leaf(list(B1), shape=(8,))
        w2t = tape.leaf(list(W2), shape=(8, 1))
        b2t = tape.leaf(list(B2), shape=(1,))
        h = fused_linear_relu(x, w1t, b1t)
        pred = h @ w2t + b2t
        diff = pred + neg_y
        return (diff * diff).sum() * (1.0 / 64), (w1t, b1t, w2t, b2t)

    first = loss_for(Tape())[0].item()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        tape = Tape()
        loss, leaves = loss_for(tape)
        n_records = len(tape.records)
        loss.backward()
        grads = [leaf.grad for leaf in leaves]
        state = fused_sgd_step([W1, B1, W2, B2], grads, LR,
                               momentum=MOMENTUM, state=state)
    elapsed = time.perf_counter() - t0
    final = loss_for(Tape())[0].item()
    return first, final, elapsed, n_records


def main():
    xs, ys = make_data()
    # Shared initial weights: seeded Linears, read out once.
    lin1 = Linear(2, 8, seed=1)
    lin2 = Linear(8, 1, seed=2)
    w1 = _flat(lin1.weight.tolist())
    b1 = list(lin1.bias.tolist())
    w2 = _flat(lin2.weight.tolist())
    b2 = list(lin2.bias.tolist())

    t_first, t_final, t_s = train_tensor(xs, ys, w1, b1, w2, b2)
    c_first, c_final, c_s, n_records = train_tape(xs, ys, w1, b1, w2, b2)

    print(f"steps: {STEPS} full-batch, SGD lr={LR} momentum={MOMENTUM}, "
          f"fused_sgd_step for both paths")
    print(f"Tensor engine: first loss {t_first:.4f} -> final "
          f"{t_final:.4f} in {t_s:.2f}s ({1000 * t_s / STEPS:.2f} ms/step)")
    print(f"Tape engine:   first loss {c_first:.4f} -> final "
          f"{c_final:.4f} in {c_s:.2f}s ({1000 * c_s / STEPS:.2f} ms/step)")
    print(f"tape records per step: {n_records} "
          f"(fused_linear_relu, matmul, add, mul, sum, mul)")
    gap = abs(t_final - c_final)
    print(f"final-loss gap: {gap:.4f}  (tape/Tensor time ratio: "
          f"{c_s / t_s:.2f}x)")
    assert t_final < t_first, "Tensor path loss did not decrease"
    assert c_final < c_first, "tape path loss did not decrease"
    assert t_final < 0.01 and c_final < 0.01, \
        f"final loss too high: tensor {t_final:.4f}, tape {c_final:.4f}"
    assert gap < 0.05, f"paths disagree on final loss: gap {gap:.4f}"
    print("OK — both engines train the same MLP to the same loss; "
          "see the ratio above for whether the tape is faster.")
    return c_s / t_s


if __name__ == "__main__":
    main()
