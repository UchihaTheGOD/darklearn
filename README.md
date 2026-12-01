# darklearn

A pure-stdlib Python library for training ML and LLM models — like PyTorch / scikit-learn, but with **zero external dependencies**.

Everything is hardcoded and optimised in the core: tensors, autograd, layers, optimisers, data loading. No numpy, no torch, no pip installs beyond Python itself. Python ≥ 3.10.

> Vision: a small, readable, fast-enough library you can actually understand end-to-end — and grow into a real LLM trainer over 6–7 months of small daily steps.

## Quickstart

```python
from darklearn import Tensor, Sequential, Linear, ReLU, Adam, MSELoss

# synthetic data: y = x0 + 2*x1
xs = [[0.5, -1.0], [1.0, 0.5]]
ys = [-1.5, 2.0]
x = Tensor(xs, shape=(2, 2))
y = Tensor(ys, shape=(2, 1))

model = Sequential(Linear(2, 8, seed=1), ReLU(), Linear(8, 1, seed=2))
opt = Adam(model.parameters(), lr=0.05)
loss_fn = MSELoss()

for step in range(200):
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()

print("loss:", loss_fn(model(x), y).item())
```

Run the example:

```bash
python3 examples/train_mlp.py
python3 tests/test_day1.py
```

## Train with the Trainer + checkpoints

For real training loops, use the library `Trainer` instead of a
hand-written loop. It handles epochs, eval, perplexity, gradient
accumulation, LR scheduling, early stopping, and — with
`checkpoint_path` — saving the best model to disk automatically
whenever the val loss improves.

```python
from darklearn import (
    Adam, CosineAnnealingLR, CrossEntropyLoss, DataLoader, Trainer,
    EarlyStopping,
)
from darklearn.checkpoint import load_checkpoint

opt = Adam(model.parameters(), lr=0.05)
sched = CosineAnnealingLR(opt, T_max=10, eta_min=0.005)
trainer = Trainer(
    model, CrossEntropyLoss(), opt,
    scheduler=sched,
    early_stopping=EarlyStopping(patience=3),
    checkpoint_path="best.pt",   # best val-loss weights, saved on disk
)
history = trainer.fit(train_loader, epochs=10, val_loader=val_loader)
print("val perplexity:", trainer.perplexity(val_loader))
print("best epoch:", trainer.best_epoch)

# Later, or in a fresh process: reload the best weights.
meta = load_checkpoint("best.pt", model=model, optimizer=opt)
print("restored epoch", meta["epoch"], "val_loss", meta["extra"]["val_loss"])
```

See `examples/train_tiny_lm.py` (tiny LM + checkpoint) and
`examples/train_tiny_lm_long.py` (longer corpus, cosine schedule,
checkpoint callback) for full working versions.

## Performance (Month 6 — measured, not claimed)

Optimisation is profile-guided: `examples/profile_train_step.py`
(cProfile + a wall-clock phase split) and
`examples/audit_tensor_churn.py` (Tensor constructions per epoch)
decide what gets optimised, and every number below was measured
on this VM (Python 3.12.3, gcc 13.3) — rerun the scripts to
reproduce them. Run-to-run times move on a shared VM; the
in-process A/B numbers are the controlled ones.

- **Scalar fast path** (Day 15): a Python number as an operand no
  longer goes through a throwaway Tensor + broadcast list.
  Audit: 142,818 -> 133,770 constructions/epoch.
- **`Tensor.matmul_t`** (Day 15): `self @ other.T` without
  materialising the transpose — removes 12,060 transpose
  constructions/epoch. Audit: 133,770 -> 121,710.
- **Shared grads + copy-on-write** (Day 16): `_reduce_grad`
  returns the upstream grad itself instead of a detach copy, and
  `_accum` copies before mutating a shared grad. Audit:
  121,710 -> 105,195 constructions/epoch; detach calls
  20,451 -> 51 (only the per-epoch root grads remain).
- **C matmul grads** (Day 14 tape, Day 16 `matmul_t`): one C call
  for both grads of a matmul backward. `matmul_t` forward+backward
  per call: 2.5–3.3x vs the Python loops (same process A/B).
- **Epoch, tiny LM** (story corpus, seq 8, d_model 16, 2 blocks):
  Day 13: 32.58s (backward 67.7%); Day 15: 28.35s (backward
  67.1%); Day 16: **14.42s (backward 33.3%)** — forward is now
  two-thirds of the epoch, which is where Month 6 aims next.
- **Tape vs Tensor** (Day 15–16, `examples/bench_tape_vs_tensor.py`):
  the tape (no per-op closures, fused linear+ReLU) trains the
  2->8->1 MLP at 0.51–0.58x the Tensor time, and the deeper
  2->16->16->1 MLP at 0.56–0.66x — the win holds as the graph
  grows, and both engines reach the same final loss (gap 0.0000).
  The tape still cannot run TinyGPT (no LayerNorm, softmax,
  GELU), so this is an MLP result, not a transformer claim.
- **C core** (Day 3, 13, 14, 16): tiled matmul ~700–1000x the
  naive Python loop; fused SGD step ~18–24x the Python loop.
  Both are narrow wins — the step is a tiny slice of an epoch —
  and are reported as kernel numbers, never as training speedups.

## What exists on Day 1 (v0.1.0-day1)

- `darklearn.tensor.Tensor` — flat `array('f')` storage, add/sub/mul/div, matmul, relu/tanh/exp/log, sum/mean, reshape, transpose
- `darklearn.autograd` — reverse-mode backward, numeric gradcheck, scalar `Value`
- `darklearn.nn` — `Module`, `Linear`, `ReLU`, `Tanh`, `Sequential`, `MSELoss`, `CrossEntropyLoss`
- `darklearn.optim` — `SGD` (momentum) and `Adam`
- `darklearn.data` — `Dataset`, `TensorDataset`, `DataLoader` (seeded shuffle)

## Design rules

1. **Stdlib only.** If it needs a pip install, it doesn't go in the core.
2. **Correct before fast.** Every op ships with a test and a gradcheck.
3. **Small daily steps.** 5–8 small commits a day, each one real and tested.
4. **Later: optional C core.** A C accelerator may be added as an optional speed-up with a pure-Python fallback — never as a hard requirement.

## Roadmap

6–7 month plan in [`docs/ROADMAP.md`](docs/ROADMAP.md) — tensor/autograd → nn/optim → data/tokenizer → transformer/attention → LLM training loop + checkpointing → optimisation + optional C core → polish and 1.0 release.

## License

MIT — see [LICENSE](LICENSE). Developed by Gaurav Singh.
