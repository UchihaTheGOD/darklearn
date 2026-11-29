"""Train an MLP with SGD through the Trainer — fused vs plain step (Day 14).

End-to-end check that ``SGD(fused=True)`` works in a real training
loop: the same MLP (16 -> 64 -> 1) on the same synthetic data trains
once with plain SGD and once with the fused step (C core when built,
else the pure-Python fused loop), same seeds throughout, and the two
runs are timed per epoch and compared. The fused step is the Day 13
C kernel wired into the optimizer — the per-step maths is identical
to plain SGD, so the two runs should land on (nearly) the same loss;
the timing shows what the fused step is worth on a whole epoch, not
just on a micro-benchmark of the step alone.

    python3 examples/train_mlp_fused_sgd.py

Takes a few seconds on this VM. Both runs must reduce the loss.
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import (
    SGD, DataLoader, Linear, MSELoss, ReLU, Sequential, Tensor,
    TensorDataset,
)
from darklearn.trainer import Trainer

EPOCHS = 3


def build_data():
    """Synthetic regression: y = x0 + 2*x1 - x2 + 0.5*x3 (16 features,
    the rest are noise). 640 samples, batch 32 -> 20 batches/epoch."""
    rng = random.Random(0)
    xs, ys = [], []
    for _ in range(640):
        x = [rng.uniform(-1, 1) for _ in range(16)]
        xs.append(x)
        ys.append([x[0] + 2.0 * x[1] - x[2] + 0.5 * x[3]])
    ds = TensorDataset(Tensor(xs, shape=(640, 16)),
                       Tensor(ys, shape=(640, 1)))
    return DataLoader(ds, batch_size=32, shuffle=True, seed=0)


def build_model():
    # Fixed seeds so both runs start from identical weights.
    return Sequential(Linear(16, 64, seed=1), ReLU(),
                      Linear(64, 1, seed=2))


def run(loader, fused: bool):
    model = build_model()
    opt = SGD(model.parameters(), lr=0.05, momentum=0.9,
              weight_decay=0.01, fused=fused)
    trainer = Trainer(model, MSELoss(), opt)
    t0 = time.perf_counter()
    history = trainer.fit(loader, epochs=EPOCHS, log_every=EPOCHS)
    secs = time.perf_counter() - t0
    return history["train_loss"], secs


def main():
    loader = build_data()
    plain_loss, plain_s = run(loader, fused=False)
    fused_loss, fused_s = run(loader, fused=True)
    print(f"\nplain SGD: loss {plain_loss[0]:.4f} -> {plain_loss[-1]:.4f}, "
          f"{plain_s:.2f}s total ({plain_s / EPOCHS:.2f}s/epoch)")
    print(f"fused SGD: loss {fused_loss[0]:.4f} -> {fused_loss[-1]:.4f}, "
          f"{fused_s:.2f}s total ({fused_s / EPOCHS:.2f}s/epoch)")
    print(f"epoch time: fused {plain_s / fused_s:.2f}x vs plain "
          f"(step-only micro-benchmark was ~20x; the epoch is "
          f"dominated by forward/backward, not the step)")
    assert plain_loss[-1] < plain_loss[0], "plain run did not learn"
    assert fused_loss[-1] < fused_loss[0], "fused run did not learn"
    gap = abs(plain_loss[-1] - fused_loss[-1])
    print(f"final-loss gap: {gap:.4f}")
    assert gap < 0.05, f"fused and plain final losses differ by {gap:.4f}"
    print("OK — fused SGD trains the MLP end to end, matching plain SGD.")


if __name__ == "__main__":
    main()
