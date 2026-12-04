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
(cProfile + a wall-clock phase split),
`examples/profile_backward.py` (backward alone, per-batch
timers), `examples/profile_tape_block.py` (the tape step's
phases + record census), and `examples/audit_tensor_churn.py`
(Tensor constructions per epoch) decide what gets optimised, and
every number below was measured on this VM (Python 3.12.3,
gcc 13.3) — rerun the scripts to reproduce them. Run-to-run
times move on a shared VM; the in-process A/B numbers are the
controlled ones.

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
  per call: 2.5–3.3x vs the Python loops on Day 16; with the Day 17
  C forward added, **11.8–24.6x** (same process A/B).
- **C `matmul_t` forward** (Day 17): `A @ B.T` in C, double
  accumulation in k order, no transposed copy. Forward only:
  17.7x at (8,16)@(16,16), 25.9x at (8,16)@(384,16), 61.9x at
  (8,64)@(16,64) vs the Python triple loop.
- **`Tensor.__init__` fast path** (Day 17): flat lists and
  `array('f')` go straight to the array constructor (C conversion)
  instead of `_flatten`'s Python list comp. Audit: `_flatten`
  calls 93,588 -> **504** per epoch (only genuinely nested inputs
  still call it); constructions stay 105,195.
- **Epoch, tiny LM** (story corpus, seq 8, d_model 16, 2 blocks):
  Day 13: 32.58s (backward 67.7%); Day 15: 28.35s (backward
  67.1%); Day 16: 14.42s (backward 33.3%); Day 17: **6.57s**
  (forward 2.42s, backward 4.15s) — the C `matmul_t` forward cut
  forward 9.62s -> 2.42s and the fast path cut the rest. Day 18
  re-measured with per-phase timers
  (`examples/profile_backward.py`): forward 2.37s, backward
  3.67s (54.8%), clip+step 0.67s, epoch 6.71s. **Correction
  (Day 19):** the Day 18 note named the top sink `__mul__._bw`
  (1.80s own, 3,216 calls) — that was a mislabel. Every backward
  closure is literally named `_bw`, so the profiler line is the
  only identifier, and the line was mapped to the wrong op: the
  3,216-call sink is `__matmul__._bw`, the plain `@` backward
  (SDPA's `weights @ v` and the MHA out-projection's
  `head @ W_out-block`, 8 per window). The mul backward was
  ~0.44s cumulative all along. Day 19 re-measured after the C
  mul grads + C accumulation: epoch **5.16s**
  (`profile_backward.py`: forward 2.30s, backward 2.21s,
  42.8%, clip+step 0.65s) and **5.33s**
  (`profile_train_step.py`: forward 2.17s, backward+clip+step
  3.16s, 59.3%). `matmul_t._bw` is only 0.024s own now (the C
  grads did their job); `sum._bw` does not make the top 18, and
  the broadcast reductions inside `_reduce_grad` (0.65s
  cumulative) are not the top sink either.
- **C elementwise-mul grads** (Day 19): one C call for both grads
  of a same-shape `a * b` backward (`mul_grads`: G * B and G * A).
  `bench_backward.py`: 1.7–1.9x per mul call vs the Python list
  comps. Honest scope: this was built for a sink that turned out
  to be mislabeled (see the correction above) — the mul backward
  is ~0.44s of the epoch, so the epoch effect is small.
- **C in-place accumulation** (Day 19): the `+=` loop in
  `Tensor._accum` and `Tape._accum` goes through one C call
  (`accum`: dst[i] += src[i]). `bench_backward.py`: 142x at
  n=512 up to 768x at n=16384 vs the Python loop — and this one
  is the real epoch win: `_accum` 1.40s -> **0.10s** own over
  67,887 calls, backward 3.67s -> 2.21s. The new top sink is the
  plain `__matmul__` backward (1.71s own, 3,216 calls, Python
  triple loops) — the Day 20 lead, with the fused
  linear+ReLU backward below.
- **Tape leaves from `array('f')`** (Day 19): leaves built
  straight from the optimizer's arrays instead of via `list()`
  (which materialises one Python float per element, then converts
  back). Tape-block leaf phase 0.90 -> **0.14 ms/step**; the
  transformer ratio improves to 0.85–0.89x.
- **Deep-MLP tape profile** (Day 19,
  `examples/profile_tape_deep_mlp.py`): backward is **94.8%** of
  the deep-MLP tape step (2.60 of 2.74 ms/step); forward is only
  0.10 ms. One fused linear+ReLU layer in isolation: forward
  0.165 ms, backward **2.44 ms** — the composed form
  (matmul + add + ReLU) is 0.53 + 0.61 ms, so the fused op is
  2.28x *slower* than the composition. The fused op's backward
  still runs its two matmuls through Python `matmul_rows_into`
  (row-list building + `sum(map(mul, ...))` per dot), while the
  plain matmul op got C grads on Day 14 — that is the Day 20
  lead, not a Day 19 claim.
- **`CoreTensor.__init__` fast path** (Day 18): the same
  treatment as Tensor's Day 17 fast path — flat lists and
  `array('f')` go straight to the C array constructor, and every
  op output (built from `array('f')`) skips the float loop too.
  The tape rebuilds ~11 leaves per step, so this is its cheapest
  win; leaf construction was 0.81–0.90 ms/step (11–14% of the
  tape step) on Day 18, and Day 19's array-direct leaves cut it
  to **0.14 ms/step** (2.5%), measured in
  `examples/profile_tape_block.py`.
- **Fused tape GELU** (Day 18): the composed GELU was 9 records
  and 24.1% of a tape TransformerBlock step (measured in
  `examples/profile_tape_block.py` before the change). One fused
  record (`OP_GELU`, analytic derivative from the saved tanh):
  1.795 ms -> **0.550 ms** in isolation (0.31x, saves
  1.244 ms/step); records per step 36 -> 28.
- **Tape vs Tensor** (Day 19, `examples/bench_tape_transformer.py`
  + `examples/bench_tape_vs_tensor.py`): the tape is still faster
  than the Tensor engine on the 1-block TinyGPT, **0.85–0.89x
  across two runs** (tape 5.20 ms/step vs Tensor 6.11 ms/step;
  Day 18: 0.88–0.90x). The shallow MLP is 0.94–1.07x (Day 18:
  1.00x); the deep MLP is 2.35–2.52x (Day 18: 2.25x) — the leaf
  fix did not move it outside noise, because the deep step's cost
  is its fused-linear-ReLU backward (94.8% of the step), not
  leaves. Both engines still reach the same final loss on every
  graph (gap 0.0000). The Day 17 reversal stands as a lesson:
  the tape's lead depends on which engine got optimised most
  recently, and the numbers are re-measured every day rather
  than assumed.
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
