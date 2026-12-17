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
timers), `examples/profile_forward.py` (forward alone, per-batch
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
  cumulative) are not the top sink either. **Day 20:** the plain
  `__matmul__` forward + backward now go through C (see below):
  epoch **4.12s** (`profile_backward.py`: forward 2.01s, backward
  1.47s, 35.6%, clip+step 0.64s) and **4.14s**
  (`profile_train_step.py`: forward 1.79s, backward+clip+step
  2.35s). The plain `__matmul__._bw` is 0.117s cumulative over
  3,216 calls now (was 1.71s own); the new top sink is
  `_reduce_grad` (0.537s own over 29,244 calls) — the Day 21 lead.
  **Day 21:** the epoch is **3.66s**
  (`profile_backward.py`: forward 1.97s, backward **1.05s,
  28.6%**, clip+step 0.65s) and **3.64s**
  (`profile_train_step.py`: forward 1.81s, backward+clip+step
  1.83s) — backward's share fell below forward's for the first
  time (35.6% -> 28.6%). `_reduce_grad` is 0.116s cumulative now
  (was 0.622s); the profile by shape case
  (`examples/profile_reduce_grad.py`) showed the same-shape
  pass-through is free (20,400 calls, 0.006s) and the (m, n) ->
  (n,) row reduction is the whole cost (8,442 calls, 0.339s) —
  fixed by the C kernel below. Constructions per epoch:
  **69,048** (audit; was 105,195), and the audit and the profile
  script now agree to within 51 calls after a labelling fix
  (see PROGRESS.md Day 21). **Day 22:** the epoch is **3.96s**
  (`profile_backward.py`: forward 2.16s, backward 1.10s,
  27.7%, clip+step 0.70s) and **3.88s**
  (`profile_train_step.py`: forward 2.12s, backward+clip+step
  1.76s) — slower in absolute terms than Day 21's 3.66s because
  the shared VM is slower today (the tape benches are slower too),
  but the split is unchanged: forward is still the majority and
  backward's share is flat (28.6% -> 27.7%).
  `Tensor.__init__` inside backward fell 21,006 -> **14,574**
  calls in the profiled region — exactly the 6,432 narrow grads
  slice 1 removed. Constructions per epoch: **62,616** (audit;
  was 69,048). **Day 23:** the epoch is **2.36s**
  (`profile_backward.py`: forward 1.00s, backward **0.70s,
  29.9%**, clip+step 0.64s) and **2.46s**
  (`profile_train_step.py`: forward 1.01s, backward+clip+step
  1.46s) — forward fell below half the epoch for the first
  time (56.0% -> 42.4%). `_broadcast_add` is gone from the
  forward top 18 (was 0.554s own); `__add__` is 0.040s own
  now, and `GELU.forward` no longer appears as a separate
  line (it is one fused node). The backward machinery's top
  sink is now the same-shape `__mul__._bw` (0.168s
  cumulative over 2,010 calls); the scalar-mul `_bw` is
  0.048s cumulative over 804 calls (was 0.191s own over
  4,020 — the GELU composition no longer uses it).  Constructions per epoch: **54,576** (audit; was 62,616 —
  the fused GELU removed 5,628 graph nodes and the getitem
  backward site). The audit's top remaining backward
  construction site is `softmax._bw` (1,608 calls) — the
  Day 24 lead. **Day 24:** the epoch is **3.10s**
  (`profile_forward.py`: forward 1.45s, backward **0.75s,
  24.1%**, clip+step 0.91s) and **3.13s**
  (`profile_backward.py`: forward 1.51s, backward 0.72s,
  23.1%, clip+step 0.89s) — slower in absolute terms than
  Day 23's 2.36s because the shared VM is slower today, but
  backward's share fell again (30.3% -> 24.1%) on the C
  broadcast mul grads + the two `_from_raw` slices below;
  forward's share rose (42.4% -> 46.7%) because backward
  fell faster, not because forward got slower. The mul `_bw`
  fell out of the backward top 18 entirely (was 0.229s
  cumulative over 2,010 calls); the new top sink is
  `narrow._bw2` (0.214s cumulative over 6,432 calls — the
  scatter loops remain), then `softmax._bw` (0.200s — the
  Jacobian Python loops; only the construction went).
  Forward's top own-time sink is now `layer_norm` (0.400s
  own over 1,608 calls) — the Day 25 lead. Constructions
  per epoch: **50,958** (audit; was 54,576 — the 1,608
  softmax + 402 gather_rows backward sites are gone from
  the table, and the broadcast mul kernel removed the 1,608
  row-reduce `Tensor(...)` constructions its Python path
  built; `direct:Tensor._reduce_grad` fell 8,844 -> 7,236).
  **Day 25:** the epoch is **2.00s**
  (`profile_forward.py`: forward 0.90s, backward **0.46s,
  23.2%**, clip+step 0.64s) and **2.08s**
  (`profile_backward.py`: forward 0.95s, backward 0.47s,
  22.6%, clip+step 0.66s) and **2.33s**
  (`profile_train_step.py`: forward 0.89s, backward+clip+step
  1.44s) — forward's share 44.8% (was 46.7%), backward's
  23.2% (was 24.1%). The C layer_norm forward removed
  `layer_norm` from the forward top 18 entirely (was 0.400s
  own); the new top backward sink is `layer_norm._bw`
  (0.165s cumulative over 1,608 calls — the Python loops in
  the backward, mean_dy / mean_dy_xh) and `narrow._bw2`
  fell 0.214s -> **0.034s** cumulative (the C scatter).
  `softmax._bw` is gone from the backward top 18 entirely.
  Constructions per epoch: **50,958** (unchanged — the four
  slices changed loop costs, not construction counts; the
  audit and the profile script agree on `_reduce_grad`
  26,028 calls: 18,792 same-shape + 6,834 row-reduce + 402
  scalar — see PROGRESS.md Day 25 for why that is 3,216
  fewer than Day 21). **Day 26:** the epoch is **1.83s**
  (`profile_forward.py`: forward 0.84s, backward **0.33s,
  18.3%**, clip+step 0.65s) and **1.88s**
  (`profile_backward.py`: forward 0.89s, backward 0.33s,
  17.7%, clip+step 0.66s) and **2.01s**
  (`profile_train_step.py`: forward 0.80s, backward+clip+step
  1.21s) — forward's share 46.1% (was 44.8%), backward's
  18.3% (was 23.2%). `layer_norm._bw` is gone from the
  backward top 18 entirely (was 0.165s cumulative) and
  `softmax._bw` stays gone; the new top sink is
  `_reduce_grad` (**0.147s** cumulative over 26,028 calls),
  then `__add__._bw` (0.132s over 11,607 calls) and
  `matmul_t._bw` (0.083s cumulative over 6,030 calls — its
  kernel is 0.037s own now, was 0.129s cumulative before the
  fused grads). Forward's top sink is now `narrow` (0.376s
  cumulative over 6,432 calls). Clip+step is 0.65s (35.7%
  of the epoch) — the biggest remaining phase after forward,
  and the Day 27 lead. Constructions per epoch: **50,958**
  (unchanged — Day 26 changed loop costs, not counts;
  `_reduce_grad` is still 26,028 calls with the same split).
  **Day 27:** the epoch is **1.05s** (`profile_forward.py`:
  forward 0.72s, backward **0.30s, 29.0%**, clip+step
  **0.03s, 2.4%**) and **1.12s** (`profile_backward.py`:
  forward 0.80s, backward 0.30s, 26.9%, clip+step 0.02s) and
  **1.11s** (`profile_train_step.py`: forward 0.66s,
  backward+clip+step 0.44s) — clip+step fell 0.65s -> 0.03s
  (the C Adam step + C clip below; it was 35.7% of the epoch,
  now ~2%), forward is 68–71% of what remains, and `narrow`
  is gone from the forward top 18 (was 0.376s cumulative).
  Backward's top sink is now the topo-sort `build` (0.094s
  cumulative over 63,516 calls in the profiled region), then
  `matmul_t._bw` (0.083s) and `narrow._bw2` (0.075s, mostly
  the `narrow_grad_c` wrapper). `_reduce_grad` fell 0.147s ->
  **0.036s** cumulative (same 26,028 calls). Constructions
  per epoch: **37,290** (audit; was 50,958 — narrow forward
  via `_new_raw` removed 6,432 and `_reduce_grad` via
  `_from_raw` removed 7,236; the audit's `_new` graph-node
  count undercounts narrow now, constructions is the real
  metric). **Day 28:** the epoch is **1.20s**
  (`profile_forward.py`) and **1.21s**
  (`profile_train_step.py`: forward 0.76s, 63.3%,
  backward+clip+step 0.44s) — the absolute is up from Day
  27's 1.05s because the shared VM ran slower today (the
  same run read 1.28–1.40s), so the phase split is the
  comparable number. `__mul__` forward fell 96.16 -> **24.71
  ms/epoch** (broadcast 68.43 -> 10.22 ms, scalar 19.92 ->
  10.77 ms, same-shape 7.80 -> 3.73 ms — the C
  `broadcast_op` kernel plus a dedicated `scalar_op` kernel
  that keeps the scalar as a double; see the 1-ulp bug below).
  Constructions per epoch: **8,799** (audit; was 37,290 —
  `_new` now takes ownership of fresh C arrays via
  `_new_raw`, skipping `__init__` for 28,491 calls; `_new`
  graph nodes unchanged at 33,066, detach 51, `_flatten`
  504). Backward's top sink is still the topo-sort `build`
  (now iterative — see below), then `matmul_t._bw` and
  `narrow._bw2` (the `narrow_grad_c` wrapper's bytes +
  `frombytes` is gone — the scatter now writes in place).
  **Day 29:** the epoch is **0.96s**
  (`profile_forward.py`: forward 0.60s, 62.3%, backward
  0.34s, 35.0%, clip+step 0.03s, 2.7%) and **0.94s**
  (`profile_backward.py`: forward 0.59s, 63.0%, backward
  0.32s, 34.2%) and **0.96s** (`profile_train_step.py`:
  forward 0.55s, 57.5%, backward+clip+step 0.41s) — the
  phase split is flat vs Day 28 (forward ~62%, backward
  ~35%); the absolute moved with the VM, so it is not
  quoted as a speedup. Constructions per epoch: **204**
  (audit; was 8,799 — the remaining list-builders went
  through `_new_raw`, the 0-d add/sub went through C, and
  the nn.py constants went through `_from_raw`; the 204
  left are DataLoader batches, 102, and the per-batch root
  grad, 51, plus its detach, 51 — the `__init__` churn the
  audit was built to find is gone). The 0-d add/sub is the
  only Python path the Day 29 profile found in add/sub
  (804 calls / 41.42 ms per epoch); forward-only it is
  **9.88x** isolated (bit-identical), the full op 0.94–1.78x
  (the sum/backward overhead dominates at tiny sizes).
  Backward's walk now skips non-requiring subtrees (topo
  876 -> 820 nodes/batch, 0 grad mismatches — a cleanup,
  not a speedup: the batch time is 1.006x, noise).
  **Day 30:** the epoch is **1.00s**
  (`profile_forward.py`: forward 0.61s, 60.8%, backward
  0.36s, 36.1%, clip+step 0.03s, 3.1%) and **1.06s**
  (`profile_train_step.py`: forward 0.60s, 56.5%,
  backward+clip+step 0.46s) — flat vs Day 29's 0.96s
  within VM variation, not a speedup claim: the unary ops
  are only ~4.4 ms of the epoch's forward `_new` time
  (exp/log/neg 402 calls each, on small per-row shapes —
  CrossEntropyLoss works row by row), so the 1.7–5.6x
  per-op win below is real but small against the epoch.
  Audit unchanged at **204** constructions/epoch
  (sigmoid/pow/clamp/max are not in the epoch path).
  Tape ratios moved with the VM (transformer 2.39x, deep
  MLP 1.31x; Day 29: 1.97x / 1.69x), final-loss gaps still
  0.0000.
  **Day 31:** per-call machinery, not kernels. The
  requires-grad check in `_new`/`_new_raw` was
  `any(getattr(p, "requires_grad", False) for p in parents)`
  — a generator per op, the Day 30 forward profile's
  biggest own-time (0.095s over 39,447 calls). Every op
  passes 1 or 2 parents, so `_any_requires` reads the
  attribute directly for those arities: **327 -> 122 ns**
  (1 parent), **388 -> 162 ns** (2 parents) isolated;
  `bench_backward.py` machinery section 323 -> 149 ns /
  388 -> 192 ns. `_new_raw` now builds the node directly
  instead of via `_from_raw` (whose leaf defaults were all
  overwritten — half the attribute writes thrown away):
  **1,252 -> ~760 ns/call**. `narrow` / `__getitem__` /
  `gather_rows` backwards pass their closure straight to
  `_new` (no placeholder lambda), capture shape/numel as
  locals, and zero the grad array with
  `array("f", [0.0]) * numel` (354 vs 427 ns at 128).
  Correction: Day 30's "narrow._bw2, 804 calls" was
  `__getitem__`'s `_bw2`; narrow's runs 6,432 calls/epoch.
  Epoch **0.83–0.85s** today vs 0.85s measured before the
  changes the same morning — flat within VM variation, so
  the win is quoted per call, not per epoch; the genexpr
  is gone from the forward profile's top 18 and `_new_raw`
  cumulative fell 0.192s -> 0.127s in cProfile. Audit
  still **204**, `train_tiny_lm` trajectory bit-identical
  (12 epochs, 10.1170 -> 0.4000, ppl 1.00). Tape ratios
  transformer 2.24x, deep MLP 1.28x, gaps 0.0000 — the
  Day 29 decision (tape = correctness/reference engine)
  stands.
  **Day 32:** backward's remaining Python loops. The
  `__getitem__` row backward (804 calls/epoch at (8, 384),
  0.058s own — backward's biggest per-call closure) is a
  row scatter, so it now reuses narrow's in-place C scatter
  (dim=0, length=1): `a[3].sum()` forward+backward
  **1.09x / 1.33x / 2.04x** at (8,16) / (8,64) / (8,384),
  bit-identical grads, Python loop kept as fallback. The
  topo walk drops its (node, done) marker tuples — bare-node
  stack, `expanded` set as the marker, Tensor-identity sets
  instead of `id()` calls, arity-direct parent pushes:
  **118 -> 91 us** on a 243-node graph (1.29x), topo order
  identical to the recursive build on 60 random DAGs in the
  tests. `_reduce_grad`'s same-shape identity is inlined in
  add/sub and dropped entirely for mul's fresh C grads
  (which also stops marking them shared, so no copy-on-write
  copy on the next accumulation): calls/epoch
  **26,028 -> 7,236**, same-shape now 0 — every remaining
  call is a real reduction. Epoch wall time moved with the
  VM today (0.85s baseline this morning, 0.90–0.99s after),
  so no epoch speedup is claimed; audit still **204**,
  `train_tiny_lm` trajectory bit-identical. Tape ratios
  transformer 2.24x, deep MLP 1.23x, gaps 0.0000.
- **C unary exp/log/neg/tanh** (Day 30): one C call per
  op forward (`unary_fwd`: exp / log / neg / tanh) and one
  per grad (`unary_grads`), computed in double, stored
  float32. `bench_backward.py`: forward+backward per call
  **1.71–5.62x** (exp 2.11–3.27x, log 2.55–5.62x, neg
  1.71–2.73x, tanh 2.21–3.80x). Two 1-ulp traps, both
  caught the same day: the grads recompute from the saved
  *input* (`g*exp(x)`, `g*(1-tanh(x)^2)`), not from the
  stored float32 output — reading the output moved
  `train_tiny_lm` 12 epochs/0.4000 -> 11/0.5588, and the
  recompute restores the Day 25 trajectory bit-identically
  (12 epochs, best=0.0003, 0.4000, ppl 1.00); and exp
  saturates to inf above float32 range instead of raising
  (`array('f', [2.7e43])` is inf, it does not raise) — the
  kernel raises OverflowError only where `math.exp` itself
  overflows the double. The remaining list-built forwards
  (sigmoid/pow/clamp/max) now pass a fresh array to `_new`
  (Day 29 exp treatment); sigmoid's backward still closes
  over the float64 list for the same 1-ulp reason.
- **C row-reduction** (Day 21): one C call for the column sums a
  broadcast grad reduction needs (`reduce_rows`: out[c] =
  sum_r g[r*cols+c], double accumulation in row order).
  In isolation **30x** at (8,16), **80x** at (8,64),
  **107x** at (8,384) vs the Python loop; full
  `(x + b).sum()` op 1.10–1.40x (forward + accumulation
  dominate); the row-reduce case in the profiler fell 0.339s ->
  **0.039s** per epoch.
- **`Tensor._from_raw`** (Day 21): grad Tensors built by the
  C-path backward closures now take ownership of the fresh C
  array instead of going through `__init__` (which copied the
  array and built a fresh no-op lambda per call): **0.42 vs
  1.33 us/call**. `Tensor.__init__` inside backward fell 37,035
  -> **12,060** calls per epoch (the remaining top site is
  `narrow._bw`, 6,432 — its closures are named `_bw1`/`_bw2`,
  which the profile script used to miss; fixed the same day).
  A grad is still a Tensor — `.grad` must be one — so the
  wrapper cannot be removed entirely, only made near-free; the
  ownership contract is in `_from_raw`'s docstring and pinned by
  test.
- **C mul grads + C row-reduction for the tape backward**
  (Day 21): the tape's `OP_MUL` branch reuses `mul_grads` when
  both operands are the output's shape (broadcast keeps the
  Python path), and its row reduction reuses `reduce_rows_c`.
  The tape block's backward fell 2.19 -> **1.13 ms/step**
  (44.0% -> 28.8% of the step); the isolated mul backward
  0.254 -> **0.036 ms**. The per-op table in
  `examples/profile_tape_block.py` now says the biggest
  remaining Python branch is the fused GELU backward
  (0.166 ms, 4.2% of a 3.94 ms step) — the Day 22 lead.
- **``narrow._bw`` via ``_from_raw``** (Day 22): the narrow
  backward's grad scatter is built as a zeroed `array('f')`
  directly and wrapped with `_from_raw` instead of going
  through `Tensor.__init__` (the scatter loops stay — only the
  construction goes). Audit: **69,048 -> 62,616**
  constructions/epoch (-6,432, exactly the `bw:Tensor.narrow`
  site); `Tensor.__init__` inside backward 21,006 -> 14,574 in
  the profiled region. The next site of the same shape is
  `__getitem__._bw2` (804 calls) — a Day 23 candidate.
- **C GELU grads for the tape** (Day 22): one C call
  (`gelu_grads`: the analytic derivative from the upstream grad,
  the live input and the saved tanh, constants passed in from
  Python so the kernel keeps no copy of them) for the fused
  GELU backward. `bench_backward.py`: forward+backward per GELU
  call **1.13x** at (8,16), **1.55x** at (8,64), **1.58x** at
  (64,64) — modest, because the forward's Python tanh loop
  dominates the op; the backward alone is the win (isolated
  GELU backward 0.166 -> **0.038 ms** in the per-op table, and
  the fused GELU is **0.32x** the composed cost in isolation).
  The tape block step did not move outside noise (3.94 ->
  4.08 ms/step; backward 1.13 -> 1.14 ms/step) — one 0.13 ms
  saving is inside the step timer's run-to-run variation. The
  biggest remaining Python branch in the tape block is now
  **tanh** (0.106 ms, 2.6% of the step).
- **Forward profile** (Day 22,
  `examples/profile_forward.py`): forward is **56.0%** of the
  epoch (2.04s of 3.63s; backward 0.96s, 26.3%). The top
  own-time sink in forward is **`_broadcast_add`** — **0.554s**
  over 16,029 calls, the (m, n) + (n,) bias-add expansion —
  then `Tensor.__init__` (0.442s own over 47,889 forward
  constructions, 76% of the epoch's total) and `__add__`
  (0.320s own over 13,215 calls). `GELU.forward` is 0.585s
  cumulative over 804 calls (its tanh is a Python loop) and
  `narrow` 0.388s cumulative over 6,432 calls. The Day 23 lead
  is the broadcast-add path (a C bias-add, the same shape as
  the row-reduction win) and the GELU forward.
- **C broadcast-op** (Day 23): one C call for the elementwise
  add/sub/mul forward (`broadcast_op`: out[i] = a[i] OP
  b[i % cols]; rows=1 is same-shape, rows=m, cols=n is the
  (m, n) + (n,) bias-add). `Tensor.__add__` / `__sub__` use it
  for same-shape and for the bias-add case; `__mul__` uses it
  for same-shape only (the broadcast mul backward reads the
  expanded lists, so its forward keeps them). Division is not
  an op — Python float division by zero raises, C would return
  inf. `bench_backward.py`, forward only: **8.3x** at (8,16),
  **12.4x** at (8,64), **30.8x** at (8,384) vs the Python
  expansion list + zip list comp.
- **Fused `Tensor.gelu()`** (Day 23): one graph node instead
  of the seven composed ops, with the C `gelu_fwd` forward
  (out and the saved tanh in one call) and the C `gelu_grads`
  backward from Day 22; `nn.GELU` uses it. Matches the
  composition to 3e-8. `bench_backward.py`, forward+backward
  per call: **3.2x** at (8,16), **5.3x** at (8,64), **6.1x**
  at (64,64) vs the Python loops — and the pure-Python fused
  op alone already removes 5,628 graph nodes per epoch (the
  seven-op composition is gone from the audit).
- **``__getitem__._bw`` via ``_from_raw``** (Day 23): the
  getitem backward's grad scatter is built as a zeroed
  `array('f')` directly and wrapped with `_from_raw`, the
  same treatment narrow got on Day 22. The 804-call backward
  site is gone from the audit table; the next site of the
  same shape is `gather_rows._bw` (402 calls) and
  `softmax._bw` (1,608).
- **C scalar grads** (Day 23): one C call (`scalar_grad`:
  g*s or g/s) for the `mul_scalar` / `div_scalar` backward.
  `bench_backward.py`, forward+backward per call: **1.9x**
  at (8,64), **1.4x** at (32,32), **1.5x** at (64,64) —
  modest, because the forward list comp and the Tensor
  construction remain. Dividing by a zero scalar keeps the
  Python path so `ZeroDivisionError` still raises.
- **``softmax._bw`` / ``gather_rows._bw`` via ``_from_raw``**
  (Day 24): the same treatment narrow and getitem got on
  Days 22/23 — the grad is built as a zeroed `array('f')`
  directly (the Jacobian / scatter loops stay) and wrapped
  with `_from_raw` instead of going through
  `Tensor.__init__`. Audit: **54,576 -> 52,566** after these
  two slices alone (-2,010, exactly the two sites), and
  **50,958** after the broadcast mul kernel below removed
  the 1,608 row-reduce constructions too; both sites are
  gone from the audit table. The next
  backward construction site of the same shape is
  `layer_norm._bw` (1,608 calls) — but its grad is built by
  the same list-comp pattern, so it is a Day 25 candidate,
  not a Day 24 claim.
- **C broadcast mul grads** (Day 24): one C call
  (`mul_grads_broadcast`: grad_a = G * B over the (m, n)
  matrix, grad_b = the (n,) column sums of G * A, accumulated
  in double in row order — each product rounded to float32
  before the sum, matching the Python path, which rounds the
  products when it stores them in an `array('f')` and only
  then sums them; Day 25 fix, see PROGRESS.md Day 25) for the
  (m, n) * (n,) broadcast mul backward — the LayerNorm gamma
  case. The mul-site
  profile (`examples/profile_backward.py` now counts
  `__mul__` calls by case) found **1,608** of the epoch's
  2,010 muls are this broadcast, 402 same-shape (already
  covered by the Day 19 kernel) and 1,608 scalar (already
  covered by the Day 23 kernel) — so the broadcast was the
  only uncovered mul case, and it was the whole of the
  backward sink. `bench_backward.py`, forward+backward per
  call: **1.70x** at (8,16), **2.07x** at (8,64), **2.10x**
  at (8,384) vs the Python list comps + row reduction. The
  reversed (n,) * (m, n) orientation keeps the Python path.
  In the profiler the mul `_bw` fell out of the backward top
  18 (was 0.229s cumulative); backward's share of the epoch
  fell 30.3% -> 24.1%.
- **C tape elementwise forward** (Day 24): the tape's
  `__add__` / `__mul__` / `__sub__` forward now goes through
  the Day 23 `broadcast_op` kernel when the shapes fit
  (same-shape, scalar as cols=1, (m, n) + (n,), and the
  reversed orientation with swapped operands for the
  commutative ops) — safe because the tape backward
  recomputes its expansions from the live operands, so the
  forward's expanded lists are never needed (unlike
  `Tensor.__mul__`, whose Python-fallback backward reads
  them). Div keeps the Python path (no div op in the kernel),
  and the reversed row-minus-matrix sub does too. Per-op
  table (`examples/profile_tape_block.py`): add forward
  0.170 -> **0.024 ms** (7.1x), mul forward 0.176 ->
  **0.024 ms** (7.3x). The tape block step fell 5.51 ->
  **3.36 ms/step**; forward is 1.44 ms/step (42.9%, was
  3.50 / 63.6%) and backward is now the bigger phase at
  1.45 ms/step (43.0%). The biggest remaining Python
  forward branch is the fused GELU forward (0.204 ms) and
  the biggest backward branch is still tanh (0.143 ms).
- **The tape's lead is gone again** (Day 23 — the Day 17
  lesson, in reverse): the four slices above are all
  Tensor-engine wins, and the Tensor engine is ~2.6x faster
  on the transformer bench than on Day 22 (2.42 vs 6.35–6.40
  ms/step) while the tape barely moved. Tape/Tensor ratios,
  three runs: transformer **1.39–1.64x**, shallow MLP
  **1.28–1.35x**, deep MLP **0.97–1.29x** — the tape is slower
  on the transformer and the shallow MLP, ~parity on the
  deep one. Both engines still agree on the final loss to
  0.0000 on all three graphs. The tape block itself is
  3.98 ms/step (Day 22: 4.08), backward 1.09 ms/step
  (27.5%); its biggest remaining Python branch is still
  tanh (0.106 ms on Day 22). **Day 24:** the C tape
  elementwise forward closed most of the transformer gap —
  ratios, three runs: transformer **1.02–1.05x**, shallow
  MLP **1.21x**, deep MLP **1.22–1.29x** — the tape is ~at
  parity on the transformer now (was 1.39–1.64x), still
  slower on both MLPs. Both engines still agree on the
  final loss to 0.0000 on all three graphs. The tape block
  itself is **3.36 ms/step** (was 5.51 this morning),
  forward 1.44 ms/step (42.9%), backward 1.45 ms/step
  (43.0%) — backward is now the bigger phase. Its biggest
  remaining Python forward branch is the fused GELU forward
  (0.204 ms) and its biggest backward branch is still tanh
  (0.143 ms). **Day 25:** the C tape GELU forward (same
  `gelu_fwd` kernel `Tensor.gelu` uses) and the C tanh
  forward closed those two: the tape block step is **2.51
  ms/step** (Day 24: 3.36), forward **0.99 ms/step** (was
  1.44), backward 1.13 ms/step (was 1.45); the fused GELU
  forward in isolation is 0.217 -> **0.026 ms** and the
  fused GELU is **0.14x** the composed cost (was 0.24x).
  The biggest remaining Python backward branch is still
  tanh (0.108 ms, 4.3% of the step) — its forward is C now,
  its backward loop is not. The transformer ratios moved
  the other way, though — **1.18–1.34x** (Day 24:
  1.02–1.05x), shallow MLP **0.99–1.13x**, deep MLP
  **1.19–1.20x**: the Tensor engine gained more today
  (its layer_norm forward, softmax grads and narrow scatter
  are all in the transformer's hot path) than the tape did.
  Both engines still agree on the final loss to 0.0000 on
  all three graphs. **Day 26:** the C tape tanh grads closed
  the last named branch — tanh backward is 0.108 -> **0.035
  ms** in isolation and the tape block step is **2.26
  ms/step** (Day 25: 2.51), forward 0.89 ms/step (39.5%),
  backward 1.01 ms/step (45.0%); the per-op backward table
  is now flat (layernorm 0.045 ms, gelu 0.037, tanh 0.035,
  mul 0.034, add 0.033 — no single branch dominates). The
  transformer ratios moved the other way again, though —
  **1.25–1.65x** (Day 25: 1.18–1.34x), shallow MLP **1.11x**,
  deep MLP **1.16x**: the Tensor engine gained more again
  (its C layer_norm grads, C softmax forward and the fused
  `matmul_t` grads are all in the transformer's hot path;
  its step is 1.80 ms/step, was 2.42 on Day 23). Both
  engines still agree on the final loss to 0.0000 on all
  three graphs. **Day 27:** the tape block step is unchanged
  at **2.26 ms/step** (forward 0.90, backward 1.01; the
  per-op table is still flat, biggest branch layernorm
  0.045 ms, 2.0%) and the transformer ratio moved further
  against it — **1.80x** (Tensor 1.24 ms/step, tape 2.24;
  Day 26: 1.25–1.65x), shallow MLP **1.11x**, deep MLP
  **1.18x**, final-loss gap still 0.0000. **Day 28:** the
  tape block step is **3.30 ms/step** (forward 1.28,
  backward 1.52 — the absolute moved with the slower VM;
  the comparable number is the ratio) and the transformer
  ratio moved further against it — **2.28x** (Tensor 1.31
  ms/step, tape 3.00; Day 27: 1.80x), shallow MLP **1.26x**,
  deep MLP **1.37x**, final-loss gap still 0.0000.
  Assessment (unchanged): single-op C kernels are exhausted
  as a tape lever — the remaining cost is per-record overhead
  over 28 records/step (forward + backward machinery), so
  the next tape win would need fewer records per block or a
  fused block forward, not another kernel. Day 28 widened
  the gap by optimising Tensor's forward machinery (mul,
  `_new`) with no tape-side change. The Tensor engine is
  the fast path now. **Day 29 — decision: the tape stays the
  correctness/reference engine.** Re-measured today: the
  tape block step is **2.55 ms/step** (leaves 0.19, forward
  0.97, backward 1.15, step 0.24) and the per-op backward
  table is still flat — the biggest branch is layernorm at
  0.044 ms (**1.7%** of the step). The transformer ratio is
  **1.97x** (Tensor 1.15 ms/step, tape 2.27; Day 28: 2.28x),
  shallow MLP **1.23x**, deep MLP **1.69x**, final-loss gap
  still 0.0000 on all three graphs. A fused block forward
  is the only remaining tape lever, and it is a design
  change, not a daily slice: it would replace the tape's
  per-op records with one fused block record, which also
  weakens the tape's role as an *independent* implementation
  that must agree with Tensor op by op (the 0.0000 gap is
  the check that both engines implement the same maths).
  So the tape is not being sped up further in the daily
  cadence — it stays the reference the Tensor engine is
  checked against, and the C kernels it shares keep serving
  both. Revisit only if a use case needs the tape itself to
  be fast; that is a deliberate design decision, not an
  optimisation slice.
- **C LayerNorm forward** (Day 25): one C call
  (`layer_norm_fwd`: per-row mean/var in double, returning
  out + the saved x_hat + the per-row inv_std) for
  `Tensor.layer_norm`'s forward; the backward is unchanged
  (it reads the saved x_hat / inv_std). `bench_backward.py`,
  forward only: **6.1x** at (8,16), **17.6x** at (8,64),
  **55.4x** at (8,384) vs the Python loops — the (8,384)
  C time bounces 0.020–0.071 ms across runs while the Python
  side is steady at ~1.1–1.5 ms, so that ratio is 18–55x
  depending on the run; the kernel is near the timer floor
  at that size. The forward and the grads match the Python
  loops bit-for-bit — the saved x_hat / inv_std are float32
  in both paths (Day 25 fix: the Python path used to keep
  them as doubles, and that ~1e-7 difference flipped the
  tiny-LM trajectory; see PROGRESS.md Day 25).
- **C softmax grads** (Day 25): one C call
  (`softmax_grads`: grad_i = s_i * (g_i - sum_j g_j * s_j)
  per slice, row-wise or column-wise) for
  `Tensor.softmax._bw`; the forward is unchanged.
  `bench_backward.py`, forward+backward per call: **1.46x**
  at (8,16), **1.61x** at (8,64), **1.73x** at (8,384) —
  the forward's Python loops dominate the op, so the
  backward-only win is bigger than the op ratio. Grads are
  bit-identical to the Python loops on both dims (Day 25
  fix: the Python path used `sum()`, which is
  Neumaier-compensated on CPython 3.12 and differs from the
  kernel's naive add by 1 ulp — see PROGRESS.md Day 25).
- **C narrow scatter** (Day 25): one C call
  (`narrow_grad`: the upstream grad scattered into the
  sliced block of a zeroed buffer) for
  `Tensor.narrow._bw1` / `_bw2`; a plain copy, so grads are
  bit-identical to the Python scatter.
  `bench_backward.py`, forward+backward per call: **1.29x**
  at (8,16), **1.61x** at (8,64), **1.85x** at (8,384) —
  modest, because the forward list comp and the Tensor
  construction remain. In the profiler `narrow._bw2` fell
  0.214s -> **0.034s** cumulative over 6,432 calls.
- **C tape tanh / GELU forward** (Day 25): the tape's
  `tanh` forward now goes through one C call (`tanh_fwd`:
  elementwise tanh) and the tape's `gelu` forward reuses
  the Day 23 `gelu_fwd` kernel (out + the saved tanh in one
  call); both backwards are unchanged (the GELU backward
  already uses `gelu_grads` since Day 22). Values and grads
  are bit-identical to the Python paths. Per-op table
  (`examples/profile_tape_block.py`): GELU forward 0.204 ->
  **0.026 ms**, tanh forward is 0.027 ms in the table; the
  tape block step fell 3.36 -> **2.51 ms/step**.
- **C LayerNorm grads** (Day 26): one C call
  (`layer_norm_grads`: dx = inv * (dy - mean(dy) - x_hat *
  mean(dy * x_hat)) per row, both means in double in element
  order) for `Tensor.layer_norm._bw`. `bench_backward.py`,
  forward+backward per call: **3.58x** at (8,16), **5.93x**
  at (8,64), **7.69x** at (8,384) vs the Python loops — the
  forward is the Day 25 C kernel on both sides, so this is
  the backward ratio. Grads are bit-identical to the Python
  loops (Day 26: the Python path's two `sum()` calls became
  plain loops, the same Day 25 fix as `softmax._bw` —
  `layer_norm._bw` kept `sum()` only because it had no C
  kernel until now; a 200k-row search found no input where
  the two differ in the final float32 grad, because this
  formula has no cancellation that amplifies a 1-ulp mean
  difference the way `s*(g-dot)` does — the pin is the
  exact C-on/C-off toggle agreement).
- **C softmax forward** (Day 26): one C call (`softmax_fwd`:
  max-subtracted per slice, exps held in a double scratch
  buffer so each exp() is computed once) for
  `Tensor.softmax`'s forward. `bench_backward.py`, forward
  only: **4.71x** at (8,16), **8.34x** at (8,64), **11.57x**
  at (8,384) vs the Python loops; forward+backward per call
  **2.60x / 4.78x / 5.80x** (was 1.46–1.73x for the grads
  alone on Day 25). Forward values are bit-identical to the
  Python loops on both dims, including a peaked row (Day 26:
  the Python path's `total = sum(exps)` became a plain loop,
  the same Day 25 fix — the forward kept `sum()` only
  because it had no C kernel until now).
- **C tape tanh grads** (Day 26): one C call (`tanh_grads`:
  grad = g * (1 - out^2) from the live output) for the
  tape's `OP_TANH` backward. Grads are bit-identical to the
  Python loop (one product per element, no accumulation
  order to get wrong). Per-op table
  (`examples/profile_tape_block.py`): tanh backward 0.108 ->
  **0.035 ms**; the tape block step is **2.26 ms/step**
  (was 2.51) and its per-op backward table is now flat —
  layernorm 0.045 ms is the biggest branch, at 2.0% of the
  step.
- **Fused `matmul_t` grads** (Day 26): the `matmul_t_grads`
  kernel used to compute the two grads in two strided passes
  (grad_a read B strided by k; grad_b read G strided by n).
  A probe (`~/workspace/day26_probe_matmul_t.py`) showed the
  kernel is 81–100% of a `matmul_t._bw` call and the
  `_from_raw` / `_accum` wrapper around it is only ~1 us —
  the wrapper was not the cost, the strided reads were. The
  kernel now accumulates both grads in one fused i, j, k2
  pass over double buffers (one read of G per (i, j), both
  operands row-sequential); the per-element summation order
  is unchanged, so the results are bit-identical to the
  two-pass kernel. Per call: (8,16)@(16,16) 0.0052 -> **0.0029
  ms**, (8,16)@(384,16) 0.1133 -> **0.0394 ms** (2.9x),
  (8,64)@(16,64) 0.0155 -> **0.0073 ms**; the full
  `matmul_t` forward+backward in `bench_backward.py` is now
  **22.0x / 78.2x / 94.8x** vs the Python loops, and in the
  profiler `matmul_t._bw` fell 0.129s -> **0.083s**
  cumulative over 6,030 calls per epoch.
- **C Adam/AdamW step + C clip** (Day 27): clip+step was
  35.7% of the epoch and inside it the Adam Python loop was
  ~70% (probe over 51 steps on the epoch's param shapes: Adam
  0.446s, clip 0.080s, zero_grad ~0). One C `adam_step` call
  per param (moments are `array('d')` now — the same float64
  values the list state held, so params and moments are
  bit-identical to the Python loop; AdamW's decay is stored
  float32 first, exactly like the Python order) and one C
  `clip_grads` call for all grads (Neumaier compensated norm,
  matching CPython 3.12 `sum()` — a naive sum differs by
  ~1 ulp and would move the scale across the toggle).
  `bench_backward.py`: clip + Adam step **35.94x** vs the
  Python loops (0.326 vs 11.723 ms/step); probe: Adam
  0.446 -> 0.015s/51, clip 0.081 -> 0.002s/51.
- **C narrow forward** (Day 27): one C `narrow_fwd` copy for
  `Tensor.narrow`'s slice plus `_new_raw` ownership
  construction (no list comp, no `__init__` copy).
  `bench_backward.py` forward only: **3.84x** at (8,16),
  **6.66x** at (16,16), **50.62x** at (8,384); forward+backward
  **2.12–4.66x**. Plain float32 copies, bit-identical.
- **`_reduce_grad` via `_from_raw` + C scalar sum** (Day 27):
  the same-shape pass-through was already free (18,792 calls,
  0.005s); the row-reduce branch built its grad through
  `__init__` (a second copy of the fresh C array, 6,834
  constructions/epoch) and the scalar branch was a Python
  generator sum (402 calls, 0.025 ms/call — the priciest case
  per call). Row-reduce 0.028 -> **0.012s**/epoch, scalar
  0.010 -> **0.001s** (Neumaier `sum_all`, bit-identical to
  `sum()`). One regression caught by the full suite:
  `_from_raw` skips `__init__` shape validation, so a
  (2, 2) -> (3,) reduction stopped raising — the branch now
  checks the column count explicitly.
- **`_new` takes ownership of fresh arrays** (Day 28): every
  C kernel returns a fresh `array('f')`, so `Tensor._new` now
  routes array arguments straight to `_new_raw` instead of
  through `__init__` (which copied the array). Isolated:
  `_new` on a fresh array 6.0 -> **1.5 us/call** (n=128),
  80.8 -> **2.2 us/call** (n=3072); the audit's
  `__init__` calls fell 37,290 -> **8,799** per epoch. A
  list argument still copies (the caller may reuse it).
- **C broadcast mul + C scalar op** (Day 28): `__mul__`'s
  forward is one C call per case — tensor–tensor broadcast
  and reversed via `broadcast_op_c`, scalar via the new
  `scalar_op_c`, which takes the scalar as a **double**. The
  first version reused the broadcast kernel for the scalar
  case (rows=n, cols=1) and that rounded the scalar to
  float32 first: for SDPA's `1/sqrt(8)` the forward differed
  by **1 ulp**, moving `train_tiny_lm`'s epoch 1 from 10.1170
  to 10.1171 and its stopping epoch 12 to 17 — caught by the
  Day 25 bit-identity standard and fixed the same day, the
  trajectory now back to 12 epochs, 10.1170 -> 0.4000,
  ppl 1.00, and the one-batch probe bit-identical (0.000e+00)
  across C, recursive-build and pure-Python. `add_scalar` /
  `sub_scalar` use the same kernel (same bug class); `s - a`
  keeps the Python path. `bench_backward.py`: broadcast mul
  fwd+bwd **3.78–7.46x**, scalar mul **0.91–2.65x** (the
  (32,32) 0.91x cell is VM noise at ~0.4 ms absolute).
- **In-place narrow scatter** (Day 28): `narrow._bw1` /
  `_bw2` now scatter into the caller's zeroed array via
  `narrow_scatter_into` instead of allocating a bytes object
  and copying it back with `frombytes` (the wrapper's
  0.4–1.1 us/call of own time). Plain float32 copies,
  bit-identical to `narrow_grad_c` and to the Python scatter.
- **Iterative topo `build`** (Day 28): `Tensor.backward`'s
  recursive graph walk is an explicit `(node, done)` marker
  stack (parents pushed reversed, pop order matches recursion
  exactly). A 2,000-node chain no longer hits
  `RecursionError`; grads and topo order verified identical
  to the recursive version, **1.15x** on a ~1,000-node
  backward. The topo `build` is still backward's top sink
  (0.094s cumulative) — its cost is the walk itself, not
  recursion.
- **C zero-d add/sub + the last `_new_raw` conversions**
  (Day 29): `__add__` / `__sub__` route a () Tensor operand
  through `broadcast_op_c` with cols=1 (the kernel reads
  b[0] for every element) — the () operand is a float32
  Tensor, not a Python scalar, so there is no Day 28 1-ulp
  issue, and the reversed () case swaps operands for add
  while `() - vector` keeps Python (sub does not commute).
  Forward-only **9.88x** isolated, bit-identical; the full
  op 0.94–1.78x (the sum/backward overhead dominates at tiny
  sizes). The remaining list-builders (getitem, sum, reshape,
  gather_rows, exp/log/neg/div forwards, exp/log/cat
  backwards) now build a fresh array and take ownership via
  `_new_raw` / `_from_raw`, and the nn.py constants (SDPA
  mask, CE scalar max + one-hot mask, sinusoidal positions)
  are built via `_from_raw` directly. Audit: **8,799 ->
  204** constructions/epoch — the 204 left are DataLoader
  batches (102) and the per-batch root grad (51) plus its
  detach (51). The topo walk now skips non-requiring
  subtrees (a node that does not require grad has no
  ancestor that does, and all 32 `_bw` closures guard on
  requires_grad): topo 876 -> 820 nodes/batch, 0 grad
  mismatches — a cleanup, not a speedup (batch time 1.006x,
  noise).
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
  67,887 calls, backward 3.67s -> 2.21s. The plain `__matmul__`
  backward was the next sink (1.71s own, 3,216 calls) — fixed on
  Day 20 below, 0.117s cumulative now.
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
  plain matmul op got C grads on Day 14. **Day 20:** the fused
  backward now takes one C `matmul_t_grads` call for both grads
  (grad_x = d @ W, grad_w = d.T @ x): the isolated layer is
  forward 0.161 ms + backward **0.575 ms** = 0.737 ms, now
  **0.67x** the composed form (1.092 ms) instead of 2.28x
  slower, and the full deep-MLP tape step is **0.75 ms/step**
  (was 2.74–2.91) with backward still 79.3% of it. The isolated
  timings are now the median of 30 reps after 5 warm-up (Day 20),
  so one GC pause cannot dominate the reported number.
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
- **Tape vs Tensor** (Day 21, `examples/bench_tape_transformer.py`
  + `examples/bench_tape_vs_tensor.py`): the tape still leads on
  all three graphs — 1-block TinyGPT **0.86x** (tape 3.86 ms/step
  vs Tensor 4.49 ms/step; Day 20: 0.83x), shallow MLP **0.87x**
  (Day 20: 0.70x), deep MLP **0.71x** (Day 20: 0.60x). Both
  engines still reach the same final loss on every graph (gap
  0.0000). The ratios moved up from Day 20 on single runs — the
  Tensor engine also got faster this day (the C row-reduction
  and `_from_raw` are Tensor-engine wins), so the lead narrows
  even as both engines speed up; the Day 17 lesson stands: the
  tape's lead depends on which engine got optimised most
  recently, and the numbers are re-measured every day rather
  than assumed.
- **C forward + backward for plain `Tensor.__matmul__`** (Day 20):
  the forward is a new `matmul_fwd` kernel (A @ B, double
  accumulation in k order) and the backward is one
  `matmul_grads` call for both grads — the two plain-matmul sites
  in attention (SDPA's `weights @ v`, the MHA out-projection's
  `head @ W_out-block`) now go through C with no `nn.py` change
  (spy tests pin both sites). `bench_backward.py`: forward+backward
  per call **13.9x / 27.7x / 70.4x** at (8,8)@(8,16),
  (8,16)@(16,16), (8,16)@(16,384); forward only 26.8x / 50.7x /
  179.7x. A new kernel was needed for the forward because the
  existing tiled `matmul` accumulates in float32 and drifts ~1e-3
  at n=128 — too coarse for a forward the training parity checks
  compare at 1e-5; the new kernel matches the Python loops
  bit-for-bit on the probed shapes, and the C-on vs C-off training
  histories are bit-identical (see PROGRESS.md Day 20).
- **C matmul grads for the fused-linear-ReLU backward** (Day 20):
  one `matmul_t_grads` call for both grads (see the deep-MLP
  bullet above). `bench_backward.py`: **10.9x** at (64,16)->(16)
  and **23.1x** at (8,64)->(16) per fused layer vs the Python
  path.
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
