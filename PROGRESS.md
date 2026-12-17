# darklearn — Progress Log

## Day 1 — 2026-11-18 — v0.1.0-day1 (foundation)

### Built
- Scaffold: `README.md`, `LICENSE` (MIT, Gaurav Singh), `.gitignore`,
  `pyproject.toml` (name `darklearn`, Python >= 3.10, **zero dependencies**).
- `darklearn/tensor.py` (~528 lines): Tensor backed by flat `array('f')`
  row-major storage. Ops: add/sub/mul/div (same-shape, scalar, (m,n)+(n,)
  broadcast), matmul (2-d), relu/tanh/exp/log, sum/mean, reshape,
  transpose, row/element `__getitem__` with autograd preserved.
- `darklearn/autograd.py`: `backward()` entry point, numeric `gradcheck()`,
  scalar `Value` node (micrograd-style) for demos/debugging.
- `darklearn/nn.py`: `Module`, `Linear` (He init), `ReLU`, `Tanh`,
  `Sequential`, `MSELoss`, `CrossEntropyLoss` (stable log-softmax from ops).
- `darklearn/optim.py`: `SGD` (momentum + weight decay), `Adam`.
- `darklearn/data.py`: `Dataset`, `TensorDataset`, `DataLoader`
  (batching, seeded shuffle, drop_last).
- `darklearn/__init__.py`: exposes Tensor, Linear, Sequential, SGD, Adam,
  MSELoss, Dataset, DataLoader, `__version__ = "0.1.0-day1"`.
- `tests/test_day1.py`: 7 tests, runnable with plain `python3` (no pytest needed).
- `examples/train_mlp.py`: tiny MLP 2->8->1 on synthetic `y = x0 + 2*x1`.
- `docs/ROADMAP.md`: 6–7 month daily plan (see below).

### Test results (2026-11-18, Python 3.12.3, local VM)
- `python3 -m py_compile darklearn/*.py tests/test_day1.py examples/train_mlp.py` — OK
- `python3 tests/test_day1.py` — **7/7 PASS**:
  `test_tensor_add_matmul`, `test_autograd_grad_check`,
  `test_autograd_matmul_grad`, `test_linear_forward`,
  `test_sgd_step_reduces_loss`, `test_dataloader_batching`,
  `test_cross_entropy_runs`
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000 in 200 steps, <1s**
  (step 50: 0.0015, step 100: 0.0001, final 0.0000). Asserts pass.
- Note: `pytest` is not installed in this VM, so tests are written to run
  with plain `python3` as well as pytest. No external dependency was added.

### Bugs fixed during Day 1
1. Test bug: `b[1]` on a 1-row final DataLoader batch — changed the
   seeded-shuffle check to compare whole-batch `tolist()` output.
2. Real bug: `Tensor.__getitem__` detached rows from the graph, so
   `CrossEntropyLoss` grad was `None`. Fixed: `__getitem__` now creates a
   graph node whose backward scatters the row grad back into the parent.

### Not done / not pushed
- **Not pushed to GitHub.** Repo creation via the GitHub connector failed
  with `403 Resource not accessible by integration` — the Muse GitHub App
  cannot create a user repo. The user must create an empty repo named
  `darklearn` on github.com and grant the app access; then the local
  files here can be pushed in small commits.
- Nothing in `~/workspace/sentientai*` or the PYTHON repo was touched.

### Day 2 — next tasks (Month 1, Week 2)
1. Add `Sigmoid` + `GELU` activations (with gradchecks).
2. Add `Tensor.sigmoid()`, `Tensor.pow()` / elementwise `**`, and `max()` helper.
3. Add LR schedulers: `StepLR` + `CosineAnnealingLR` in `optim.py`.
4. Add gradient clipping (`clip_grad_norm_`) and a `Trainer`-lite loop in `examples/`.
5. Add a benchmark script `examples/bench_matmul.py` (pure-Python timing baseline).
6. Write Day 2 entry in this file. Keep each slice to its own small commit.

### Update 2026-11-18 (Day 2 run)
- Day 1 is now fully on GitHub: batch 7 (`docs/ROADMAP.md`, `PROGRESS.md`)
  was pushed twice with identical content — first by this Day 2 run
  (`61535dab`), then by the user's approved retry of the timed-out Day 1
  approval (`91fd0f17`). Same tree, harmless duplicate; head moved on
  normally from `91fd0f17`.

## Day 2 — 2026-11-18 — v0.1.0-day2

### Built
- `Tensor.sigmoid()` (numerically stable branch form), `Tensor.pow()` /
  elementwise `**`, `Tensor.max()` (grad flows to first argmax).
- `Sigmoid` + `GELU` modules in `nn.py` (exact tanh GELU, built from Tensor
  ops so autograd flows); both exported from `darklearn`.
- LR schedulers in `optim.py`: `StepLR` (multiply by gamma every step_size)
  and `CosineAnnealingLR` (cosine decay to eta_min over T_max, holds at
  eta_min past T_max).
- `clip_grad_norm_()` in `optim.py`: scales grads to a total-L2 budget,
  returns the pre-clip norm; no-op with no grads or norm already in budget.
- `examples/bench_matmul.py`: pure-Python matmul timing baseline.
- `examples/trainer_lite.py`: minimal `Trainer` (epochs over DataLoader,
  loss, optimiser, per-epoch scheduler, optional grad clipping) + a demo
  that trains the MLP through it.
- `tests/test_day2.py`: 7 new tests. `__version__` bumped to `0.1.0-day2`.

### Test results (2026-11-18, Python 3.12.3, local VM)
- `python3 tests/test_day2.py` — **7/7 PASS**:
  `test_tensor_sigmoid`, `test_tensor_pow`, `test_tensor_max`,
  `test_sigmoid_gelu_modules`, `test_lr_schedulers`,
  `test_clip_grad_norm`, `test_trainer_lite`
- `python3 tests/test_day1.py` — **7/7 PASS** (no regressions)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008 in 30 epochs**
- `python3 examples/bench_matmul.py` — **~7 MFLOPS** pure Python
  (16: 0.0010s, 32: 0.0099s, 64: 0.0778s, 128: 0.5866s per matmul; ~2.5s total)
- Slices 3+4 from the Day 2 plan (schedulers + grad clipping) landed as one
  combined `optim.py` commit — both are small utilities in the same file.

### Pushed to GitHub (main, 6 commits)
- `61535dab` Day 1 (7/7): roadmap + progress log
- `04d27137` Day 2 (1/6): tensor — sigmoid, pow (**), max with grads
- `353d3921` Day 2 (2/6): nn — Sigmoid + GELU activations
- `af8ea6cf` Day 2 (3/6): optim — StepLR + CosineAnnealingLR, clip_grad_norm_
- `00246bad` Day 2 (4/6): examples — bench_matmul.py baseline (~7 MFLOPS)
- `f9f67cee` Day 2 (5/6): examples — Trainer-lite loop
- (this log + version bump = Day 2 (6/6), pushed after this entry)

### Day 3 — next tasks (Month 2)
1. Add `BCELoss` (+ test with sigmoid outputs).
2. Add `AdamW` optimiser (decoupled weight decay) (+ test).
3. Add Xavier/Glorot init option to `Linear` (+ test).
4. Add `Dropout` module with train/eval mode flag on `Module` (+ test).
5. Add `Tensor.argmax()` + `Tensor.softmax()` helpers (+ gradchecks).
6. Write Day 3 entry in this file. Keep each slice to its own small commit.

## Day 3 — 2026-11-18 — v0.1.0-day3 (DarkCore — our own engine)

### Why (user direction, 2026-11-18)
User said the code felt like "other logics, not own" — wants darklearn's
own, better, optimized logic, and explicitly allows multiple languages,
not just Python. No code was copied from PyTorch/sklearn/micrograd and no
external lib is used, but Day 1–2 was generic tutorial-style (naive i-j-k
matmul, one closure per op). The maths is universal; the ENGINE is where
originality lives. Day 3 therefore pivots to DarkCore. The old
`tensor.py` engine is untouched and kept working — it is the correctness
reference the new engine is tested against.

### Built
- `darklearn/darkcore.py` (~600 lines, stdlib only): our own engine.
  - Tiled matmul: block 32, i-k-j order, locals cached, no attribute
    lookups in the inner loop (`matmul_tiled`, `matmul_tiled_into`).
  - Rows kernel: B transposed once into contiguous rows, each dot in C
    via `sum(map(mul, ...))` — the fast pure-Python path (`matmul_rows`).
  - Fused linear+ReLU in one pass, no intermediate tensors
    (`fused_linear_relu_raw`, tape-aware `fused_linear_relu`).
  - Tape autograd: flat `values` + `records` of
    `(op_code:int, out_idx, in_idx_tuple, saved)`, op codes 1=ADD,
    2=MUL, 3=MATMUL, 4=RELU, 5=SUM, 6=FUSED_LINEAR_RELU. Backward is a
    single iterative reverse loop — no closures, no recursive DFS.
  - `BufferPool`: scratch `array('f')` buffers recycled in backward
    (transposes, matmul temporaries); live outputs never pooled.
  - `fused_sgd_step`: grad + weight decay + momentum + update fused in
    one in-place pass over raw arrays; returns the velocity state.
  - `matmul()` dispatcher: C kernel when built, else rows kernel.
- `darklearn/_darkcore.c` (C stdlib + CPython API only): tiled matmul
  (block 32, i-k-j) + fused linear+ReLU, float32, bytes in/out.
- `scripts/build_c.py` (stdlib only): finds cc/gcc/clang, compiles with
  `-O3 -fPIC -shared` to `darklearn/_darkcore*.so`. No compiler ->
  message + exit 0, Python fallback keeps working. The `.so` is
  gitignored (`*.so` added) — build artifact, not source.
- `darklearn/__init__.py`: exports Tape, CoreTensor, BufferPool,
  matmul_tiled/rows, fused_linear_relu, fused_sgd_step, C_AVAILABLE;
  `__version__ = "0.1.0-day3"`.
- `tests/test_darkcore.py`: 8 tests. `examples/bench_darkcore.py`:
  naive vs tiled-16/32 vs rows vs C, with a correctness check first.
- `docs/ROADMAP.md`: new "DarkCore — our own engine" section.

### Measured results (2026-11-18, Python 3.12.3, gcc 13.3, local VM)
- `python3 tests/test_darkcore.py` — **8/8 PASS**; Day 1 **7/7**,
  Day 2 **7/7** — 22/22 total, no regressions.
- `examples/bench_darkcore.py` (MFLOPS, speedup vs naive Tensor @):

  | n   | naive | tiled-16 | tiled-32 | rows  | C       |
  |-----|-------|----------|----------|-------|---------|
  | 64  | 8.27  | 9.09 (1.10x) | 9.40 (1.14x) | 39.60 (4.79x) | 7838.95 (947.83x) |
  | 128 | 8.57  | 9.14 (1.07x) | 9.57 (1.12x) | 43.65 (5.10x) | 7617.77 (889.30x) |

- Honest miss: tiling alone did **not** reach the 2x target (~1.1x).
  Prototyped first and measured it: in CPython the bottleneck is
  bytecode, not cache, so tiling barely helps. The 2x+ comes from the
  rows kernel (~4–5x) and the C core (~900x). Tiling stays as the
  reference kernel and as the C kernel's layout — it is not presented
  as the speedup.
- C core built cleanly on this VM (`cc 13.3.0`, `-O3`); `C_AVAILABLE`
  is True and C results match Python bit-for-bit on the smoke check
  and within 1e-3 on the benchmark correctness check.

### Bugs fixed during Day 3
1. Test typos: `(64, 64)` written where `(64, 64, 64)` was meant, in
   three places in `test_darkcore.py`.
2. Test bug: Tensor-side `x` in the fused-backward test had no
   `requires_grad`, so `x.grad` was None — set `requires_grad=True`.
3. Test bug: exact `==` on float32 values (`0.9`) fails on rounding —
   switched to a tolerance comparison.

### Still naive / next to optimize
- Tape backward still builds small temporaries with list comprehensions
  (add/mul grads); a next step is pooling those too.
- No C fused-SGD or C backward yet — forward matmul + fused linear
  only. Rust is possible later; C first (no cargo needed).
- Old Day 3 plan (BCELoss, AdamW, Dropout, Xavier, argmax/softmax)
  moves to Day 4.

### Day 4 — next tasks
1. BCELoss (+ test with sigmoid outputs).
2. AdamW optimiser (decoupled weight decay) (+ test).
3. Xavier/Glorot init option to `Linear` (+ test).
4. Dropout module with train/eval mode flag on `Module` (+ test).
5. `Tensor.argmax()` + `Tensor.softmax()` helpers (+ gradchecks).
6. Write Day 4 entry in this file. Keep each slice to its own small commit.

## Day 4 — 2026-11-19 — v0.1.0-day4 (Month 2 — losses, optim, init, dropout)

### Built
- `Tensor.argmax(dim=None)` — flat int, or per-row / per-column list for
  2-d (first max wins on ties). No grad (an index is not differentiable).
- `Tensor.softmax(dim=-1)` — stable max-subtraction per slice, 1-d and
  2-d (row- or column-wise); custom backward via the softmax Jacobian
  `grad_i = s_i * (g_i - sum_j g_j * s_j)`, gradchecked 1-d and 2-d.
- `Tensor.clamp(min, max)` — elementwise clamp; grad passes through only
  where the input was inside the range.
- `BCELoss` in `nn.py`: mean binary cross-entropy, probs clamped to
  [1e-7, 1-1e-7] so log(0) can never give -inf; built from Tensor ops.
  End-to-end test trains a tiny sigmoid classifier with BCE + Adam.
- `AdamW` in `optim.py`: decoupled weight decay (`p -= lr*wd*p` before
  the Adam update). Test proves it differs from `Adam(weight_decay=...)`
  (0.89 vs 0.9 on the hand-computed one-step case) and matches Adam
  exactly when wd=0.
- Xavier/Glorot init for `Linear`: `init="xavier"` / `"glorot"`, std
  sqrt(2/(fan_in+fan_out)); `"he"` stays the default. Unknown init
  raises ValueError. Test checks measured std ≈ 0.1 (xavier) vs 0.141 (he).
- `Dropout` in `nn.py` + train/eval mode on `Module`: `Module.training`
  flag (default True), `train()` / `eval()` recurse into children.
  Inverted dropout (survivors scaled 1/(1-p)); identity in eval mode;
  grad flows scaled through survivors, zero where dropped. Keep rate
  verified ≈ 1-p over 2000 elements.
- `tests/test_day4.py`: 7 new tests. `__version__` bumped to `0.1.0-day4`.

### Test results (2026-11-19, Python 3.12.3, local VM)
- `python3 tests/test_day4.py` — **7/7 PASS**:
  `test_tensor_argmax`, `test_tensor_softmax`, `test_tensor_clamp`,
  `test_bce_loss`, `test_adamw`, `test_xavier_init`, `test_dropout`
- `python3 tests/test_day1.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day2.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_darkcore.py` — **8/8 PASS** (no regressions)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)

### Bugs fixed during Day 4
1. Test bug: exact `==` on softmax of `[0,0,0]` fails on float32 rounding
   (0.33333334 vs 1/3) — switched to a tolerance comparison.
2. Missing export: `BCELoss` was in `nn.py` but not in
   `darklearn/__init__.py` — added to imports and `__all__`.

### Day 5 — next tasks (Month 3 — data)
1. `split_dataset` train/val split helper in `data.py` (+ test).
2. `Normalize` transform (mean/std) in `data.py` (+ test).
3. `TextDataset` — character-level text dataset for the tiny LM later (+ test).
4. `Dataset.map` — apply a transform over a dataset (+ test).
5. Example: train/val split demo on the MLP example.
6. Write Day 5 entry in this file. Keep each slice to its own small commit.

## Day 5 — 2026-11-20 — v0.1.0-day5 (Month 3 — data)

### Built
- `Subset` + `split_dataset` in `data.py`: seeded shuffle, split by
  `lengths=(train, val)` or `val_fraction` in (0, 1) (rounded, clamped
  to 1..n-1). Same seed reproduces the split; subsets are disjoint and
  cover the dataset. Bad inputs raise ValueError.
- `Dataset.map(fn)` + `MappedDataset`: lazy view applying a transform
  to each item; original dataset untouched, maps compose.
- `Normalize` in `data.py`: `(x - mean) / std`, scalar or per-feature
  mean/std; works on feature-row lists and on Tensors (per-row for
  2-d, same shape back). `Normalize.from_dataset` computes per-feature
  mean/population-std; zero-variance features get std 1.0 (via eps)
  instead of dividing by zero.
- `TextDataset` in `data.py`: character-level dataset for the tiny LM
  (Month 4). Vocab = sorted unique chars; item `i` is
  `(input_ids, next_id)` — `seq_len` chars plus the one that follows —
  so it fits the existing DataLoader ((batch, seq_len) x, (batch, 1) y).
  `encode`/`decode` helpers, `stride` option.
- `examples/train_val_split.py`: MLP on 80% train / 20% val, reports
  both losses every 50 steps.
- `tests/test_day5.py`: 4 new tests. `__version__` bumped to `0.1.0-day5`.
- All new names exported from `darklearn`: `Subset`, `MappedDataset`,
  `split_dataset`, `Normalize`, `TextDataset`.

### Test results (2026-11-20, Python 3.12.3, local VM)
- `python3 tests/test_day5.py` — **4/4 PASS**:
  `test_text_dataset`, `test_normalize`, `test_split_dataset`,
  `test_dataset_map`
- `python3 tests/test_day1.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day2.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day4.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_darkcore.py` — **8/8 PASS** (no regressions)
- Total: **33/33 PASS**
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)
- `python3 examples/train_val_split.py` — **train 0.3934 -> 0.0000,
  val 0.2692 -> 0.0000** (200 steps)

### Bugs fixed during Day 5
1. Real bug: `Normalize.__call__` on a 2-d Tensor flattened the whole
   tensor into one row before normalizing (length mismatch error).
   Fixed: normalize per row for 2-d Tensors, flat for 1-d.

### Day 7 — next tasks (Month 4 — transformer)
1. `Embedding` module in `nn.py` (token-id lookup, grad flows to rows used) (+ test).
2. `LayerNorm` module in `nn.py` (per-row mean/var normalize, gamma/beta) (+ test).
3. Positional encoding helper (sinusoidal, no parameters) (+ test).
4. Example: embed a BPE-encoded sentence, print shapes.
5. Write Day 7 entry in this file. Keep each slice to its own small commit.

## Day 6 — 2026-11-21 — v0.1.0-day6 (Month 3 — tokenizer)

### Built
- `darklearn/tokenizer.py`: byte-level BPE tokenizer from scratch
  (stdlib only: `json`, `re`). Base vocab = the 256 bytes, so any text
  encodes with no unknown tokens. `train(corpus, vocab_size=512,
  min_freq=2)` learns merges word by word (whitespace split, so merges
  never cross a word boundary): repeatedly merges the most frequent
  adjacent pair until the vocab cap or no pair meets `min_freq`.
  Deterministic (ties break by first-seen order). `encode` applies
  merges in rank order inside each word, whitespace runs stay raw
  bytes; `decode` is the exact inverse. `save`/`load` JSON
  (`darklearn-bpe-v1` format, vocab as id -> byte list, merges list).
- `TextDataset.from_token_ids(ids, seq_len, stride=1)` in `data.py`:
  same `(input_ids, next_id)` items as the character mode, but the ids
  come from a tokenizer (e.g. BPE). `vocab_size = max(ids) + 1` for the
  embedding layer. `encode`/`decode` raise a clear error in this mode
  (decoding is the tokenizer's job); character mode is unchanged.
- `tests/test_day6.py`: 7 new tests. `__version__` bumped to `0.1.0-day6`.
- `examples/train_bpe.py` + `examples/tiny_corpus.txt` (original
  sentences about darklearn, 873 chars): trains BPE, prints vocab +
  first merges + a sample encode/decode, builds a token-id
  `TextDataset` + `DataLoader` batch, saves `bpe_vocab.json` next to
  the example (generated file, not committed).
- `BPETokenizer` exported from `darklearn`.

### Test results (2026-11-21, Python 3.12.3, local VM)
- `python3 tests/test_day6.py` — **7/7 PASS**:
  `test_bpe_learns_merges`, `test_bpe_roundtrip`, `test_bpe_save_load`,
  `test_bpe_vocab_size_limit`, `test_bpe_deterministic`,
  `test_bpe_errors`, `test_text_dataset_from_token_ids`
- `python3 tests/test_day1.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day2.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day4.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day5.py` — **4/4 PASS** (no regressions)
- `python3 tests/test_darkcore.py` — **8/8 PASS** (no regressions)
- Total: **40/40 PASS**
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)
- `python3 examples/train_val_split.py` — **train 0.3934 -> 0.0000,
  val 0.2692 -> 0.0000** (unchanged)
- `python3 examples/train_bpe.py` — **vocab 320 (256 bytes + 64 merges)**,
  first merges `he, in, en, ar, or, er, to, an, the, ra`; sample
  "the model learns to predict the next token" -> 21 tokens for
  42 chars, round-trip exact; DataLoader batch x (4, 16), y (4, 1)

### Notes
- First push of the day (tokenizer.py) was interrupted by a service
  restart mid-call; the branch head was still Day 5's `34f6131d`,
  so the push had not landed and was safely retried — it then
  succeeded as `ba1551a9`. No duplicate commit resulted.
- Design choice: merges are learned within words only, so the space
  byte is never part of a merged token and whitespace round-trips
  exactly (tabs, newlines, double spaces all verified in tests).

## Day 7 — 2026-11-22 — v0.1.0-day7 (Month 4 — transformer)

### Built
- `Tensor.gather_rows(indices)` in `tensor.py`: row gather for 2-d
  tensors, `out[i] = self[indices[i]]`. Backward scatter-adds grads,
  so a row used twice gets the sum of both grads. Out-of-range ids
  raise IndexError.
- `Tensor.layer_norm(eps=1e-5)` in `tensor.py`: per-row
  `(x - mean) / sqrt(var + eps)` for 2-d, whole-tensor for 1-d.
  Backward is the standard formula using saved normalised values and
  per-row inverse std; gradchecked on a 1-d input.
- `Embedding` in `nn.py`: lookup table `(num_embeddings, dim)`,
  N(0, 1/sqrt(dim)) init. `forward(ids)` takes one int or a flat list
  of ids and returns `(len(ids), dim)`. Note: darklearn Tensors are
  1-d/2-d only, so a (batch, seq) batch is passed in flattened and
  comes back as (batch*seq, dim).
- `LayerNorm` in `nn.py`: per-row normalisation with learnable gamma
  (init 1) and beta (init 0), built on `Tensor.layer_norm` + the
  existing (m, n) + (n,) broadcast.
- `sinusoidal_positional_encoding(seq_len, d_model)` in `nn.py`:
  `sin(pos / 10000^(2i/d))` on even dims, `cos(...)` on odd dims, no
  parameters. Returns a (seq_len, d_model) Tensor to add to embeddings.
- `tests/test_day7.py`: 7 new tests. `__version__` bumped to `0.1.0-day7`.
- `examples/embed_sentence.py`: BPE-encodes "the model learns to
  predict the next token" (21 tokens), embeds with d_model=16, adds
  sinusoidal positions, prints shapes.
- `Embedding`, `LayerNorm`, `sinusoidal_positional_encoding` exported
  from `darklearn`.

### Test results (2026-11-22, Python 3.12.3, local VM)
- `python3 tests/test_day7.py` — **7/7 PASS**:
  `test_embedding_forward`, `test_embedding_grad`,
  `test_layernorm_forward`, `test_layernorm_gradcheck`,
  `test_layernorm_gamma_beta`, `test_positional_encoding`,
  `test_embedding_trains`
- `python3 tests/test_day1.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day2.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day4.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day5.py` — **4/4 PASS** (no regressions)
- `python3 tests/test_day6.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_darkcore.py` — **8/8 PASS** (no regressions)
- Total: **47/47 PASS**
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)
- `python3 examples/train_val_split.py` — **train 0.3934 -> 0.0000,
  val 0.2692 -> 0.0000** (unchanged)
- `python3 examples/train_bpe.py` — **vocab 320**, batch x (4, 16) (unchanged)
- `python3 examples/embed_sentence.py` — **21 tokens -> (21, 16)
  embeddings + (21, 16) positions**, decode round-trip exact
- `test_embedding_trains`: embedding + Linear head learns token parity
  (even -> 1, odd -> 0) in 150 Adam steps; same-parity embeddings end
  up closer than cross-parity.

### Bugs fixed during Day 7
1. Test bug: `test_layernorm_forward` asserted unit variance for the
   constant row too — a constant row normalises to all zeros, so its
   variance is 0, not 1. Fixed the test to check variance only on the
   non-constant row.

### Day 8 — next tasks (Month 4 — transformer)
1. `Tensor.softmax` already exists — add scaled dot-product attention
   helper (scores = Q @ K.T / sqrt(d), causal mask option) (+ test).
2. `MultiHeadAttention` module in `nn.py` (Q/K/V projections, split
   heads, concat, output projection) (+ test, gradcheck on 1 head).
3. `TransformerBlock` in `nn.py` (attention + MLP + 2x LayerNorm,
   residual connections) (+ test).
4. Example: tiny GPT-style forward pass on a BPE-encoded sentence,
   print shapes per block.
5. Write Day 8 entry in this file. Keep each slice to its own small commit.

## Day 8 — 2026-11-23 — v0.1.0-day8 (Month 4 — transformer)

### Built
- `Tensor.narrow(dim, start, length)` in `tensor.py`: contiguous
  slice along dim 0 (rows) or 1 (columns) for 2-d, dim 0 for 1-d.
  Backward scatters the grad back into the parent (zeros outside
  the block). What splits a Q/K/V projection into attention heads
  and a weight matrix into per-head blocks.
- `scaled_dot_product_attention(q, k, v, causal=False)` in `nn.py`:
  `softmax(Q @ K.T / sqrt(d_k)) @ V` for (seq, d) inputs. Causal
  mask is a constant tensor (0 / -1e9) added to the scores, so no
  grad flows through it. Built only from Tensor ops.
- `MultiHeadAttention` in `nn.py`: one Linear(d_model, d_model)
  projection each for Q/K/V plus an output Linear. Heads split the
  projections by columns via `narrow`; the concatenated heads are
  never materialised — `out = sum_h head_out_h @ W_out[h-block, :] +
  b_out`, exactly `concat(heads) @ W_out.T + b_out`. Seeded
  projections use seed, seed+1, seed+2, seed+3 (same seed for all
  four would give identical Q/K/V weights).
- `TransformerBlock` in `nn.py`: pre-norm block, `x + attn(ln1(x))`
  then `x + mlp(ln2(x))`, MLP is Linear(d, 4d) -> GELU ->
  Linear(4d, d), optional Dropout (default off), causal flag passed
  through to attention.
- `tests/test_day8.py`: 11 new tests. `__version__` bumped to
  `0.1.0-day8`.
- `examples/tiny_gpt.py`: BPE-encodes "the model learns to predict
  the next token" (15 tokens), Embedding(281, 16) + positions, 2
  causal TransformerBlocks, Linear head; prints shapes per block,
  then trains next-token prediction for 80 Adam steps.
- `Embedding`, `LayerNorm`, `scaled_dot_product_attention`,
  `MultiHeadAttention`, `TransformerBlock` exported from `darklearn`.

### Test results (2026-11-23, Python 3.12.3, local VM)
- `python3 tests/test_day8.py` — **11/11 PASS**:
  `test_narrow_rows_cols`, `test_narrow_grad`,
  `test_sdpa_forward`, `test_sdpa_causal`, `test_sdpa_grad`,
  `test_mha_forward`, `test_mha_causal`, `test_mha_grad`,
  `test_block_forward`, `test_block_causal_and_grad`,
  `test_tiny_gpt_trains`
- `python3 tests/test_day1.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day2.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day4.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day5.py` — **4/4 PASS** (no regressions)
- `python3 tests/test_day6.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day7.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_darkcore.py` — **8/8 PASS** (no regressions)
- Total: **58/58 PASS**
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)
- `python3 examples/train_val_split.py` — **train 0.3934 -> 0.0000,
  val 0.2692 -> 0.0000** (unchanged)
- `python3 examples/train_bpe.py` — **vocab 320**, batch x (4, 16) (unchanged)
- `python3 examples/embed_sentence.py` — **21 tokens -> (21, 16)
  embeddings + (21, 16) positions** (unchanged)
- `python3 examples/tiny_gpt.py` — **15 tokens -> (15, 16) per
  block, logits (15, 281); next-token loss 11.2851 -> 0.0001** in
  80 Adam steps (~15s)
- Strongest checks: causal tests prove changing rows 1.. never
  moves output row 0, through SDPA, MHA and the full block; the
  SDPA grad matches finite differences on one q element; the
  tiny-GPT training test drops loss below 1.0 in 60 steps.

### Day 9 — next tasks (Month 4 — transformer)
1. Greedy + sampling text generation from the tiny GPT
   (`generate()` helper: greedy argmax, temperature + top-k sampling).
2. Overfit-a-tiny-corpus test: train the tiny GPT until it
   reproduces a short sentence from its own generation.
3. Attention gradcheck on a 1-head MHA (numeric vs analytic on a
   small case).
4. Example: generate text from the trained tiny GPT.
5. Write Day 9 entry in this file. Keep each slice to its own small commit.

## Day 9 — 2026-11-24 — v0.1.0-day9 (Month 4 — generation)

### Built
- `darklearn/generate.py`: `generate(model, prompt_ids, ...)` —
  any callable `model(ids) -> Tensor` of shape `(seq, vocab)` can
  generate text. Greedy argmax (first max on ties); sampling
  divides logits by `temperature`, optionally keeps only the
  `top_k` largest logits, softmaxes, and draws with
  `random.Random(seed)` so a fixed seed reproduces the run.
  `eos_id` stops generation early; `max_new_tokens=0` returns the
  prompt unchanged; the prompt list is never mutated. Input
  validation (method, temperature > 0, top_k >= 1, non-empty
  prompt, non-negative `max_new_tokens`, model must return
  (len(ids), vocab) logits) all raise ValueError. No gradients are
  needed during generation — only the last logits row is read.
- `tests/test_day9.py`: 8 new tests. `__version__` bumped to
  `0.1.0-day9`.
- `examples/generate_text.py`: trains the Day 8 tiny GPT (80 Adam
  steps), greedy-generates the sentence back from "the model",
  and samples a continuation (t=0.8, top-k=5, seed=7).
- `generate` exported from `darklearn`.

### Test results (2026-11-24, Python 3.12.3, local VM)
- `python3 tests/test_day9.py` — **8/8 PASS**:
  `test_generate_greedy`, `test_generate_eos`,
  `test_generate_sample_reproducible`,
  `test_generate_sample_low_temperature`, `test_generate_top_k`,
  `test_generate_errors`, `test_mha_one_head_gradcheck`,
  `test_overfit_tiny_corpus`
- `python3 tests/test_day1.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day2.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day4.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day5.py` — **4/4 PASS** (no regressions)
- `python3 tests/test_day6.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day7.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day8.py` — **11/11 PASS** (no regressions)
- `python3 tests/test_darkcore.py` — **8/8 PASS** (no regressions)
- Total: **66/66 PASS**
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)
- `python3 examples/train_val_split.py` — **train 0.3934 -> 0.0000,
  val 0.2692 -> 0.0000** (unchanged)
- `python3 examples/train_bpe.py` — **vocab 320**, batch x (4, 16) (unchanged)
- `python3 examples/embed_sentence.py` — **21 tokens -> (21, 16)
  embeddings + (21, 16) positions** (unchanged)
- `python3 examples/tiny_gpt.py` — **15 tokens -> (15, 16) per
  block, logits (15, 281); next-token loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces
  "the model learns to predict the next token" exactly** from the
  prompt "the model"; sampled (t=0.8, top-k=5, seed=7):
  "the model learns to predict the next" (a different final token,
  as expected from sampling)
- Strongest checks: the 1-head MHA gradcheck passes numeric vs
  analytic grads through the whole module (Q/K/V projections,
  per-head attention, output projection); the overfit test trains
  "the cat sat" (5 tokens) to loss 0.0002 in 120 steps and greedy
  generation from its first 2 tokens reproduces it exactly.

### Bugs fixed during Day 9
1. Import bug (twice): `from darklearn import generate` returned
   the `darklearn.generate` *module*, not the function, because the
   module and the function share a name. Fixed by importing the
   function from the submodule (`from darklearn.generate import
   generate`) in the test and example; after the `__init__.py`
   export, `from darklearn import generate` also resolves to the
   function (verified).

### Day 10 — next tasks (Month 5 — LLM training loop)
1. `Trainer` upgrade: eval loop + perplexity metric in `examples/`
   or a `darklearn/trainer.py` (epochs, batches, logging, eval).
2. Checkpoint save/load for weights (`pickle`/`json`, stdlib only)
   (+ test: save, reload, identical outputs).
3. Gradient accumulation helper (+ test).
4. Early stopping on val loss (+ test).
5. Example: train the tiny GPT on the tiny corpus with the Trainer
   + checkpoint, reload, and generate from it.
6. Write Day 10 entry in this file. Keep each slice to its own small commit.

## Day 10 — 2026-11-25 — v0.1.0-day10 (Month 5 — training loop + checkpoints)

### Built
- `Tensor.cat(tensors, dim=0)` in `tensor.py`: concat for 1-d (flat)
  and 2-d (dim 0 stacks rows, dim 1 joins columns); backward slices
  grads back into each input. Needed to stack per-row logits into
  one batch tensor for the LM example. Gradchecked + explicit grad
  test; shape mismatches raise ValueError.
- `Module.named_parameters()` in `nn.py`: dotted names
  (`"fc1.weight"`, `"layers.0.bias"`, `"attn.q_proj.weight"`),
  same order as `parameters()` (verified on MLP + TransformerBlock).
  Checkpoint keys use these names.
- `darklearn/trainer.py`: library `Trainer` — epochs over a
  DataLoader, eval loop, `evaluate()`, `perplexity()` (exp of mean
  loss), gradient accumulation (`accum_steps`, loss divided before
  backward, optimizer steps every N micro-batches), per-epoch LR
  scheduler, `max_grad_norm` clipping before each step, `batch_fn`
  hook to reshape batches (what the LM example uses). `EarlyStopping`
  (patience, min_delta, min/max mode) snapshots the best weights in
  memory and restores them on stop. Supersedes
  `examples/trainer_lite.py` (kept, docstring now points here).
- Optimizer state in `optim.py`: `state_dict()` / `load_state_dict()`
  on `Optimizer` (lr), `SGD` (velocity), `Adam`/`AdamW` (step count
  `t`, first/second moments), keyed by param index so a round-trip
  restores exactly.
- `darklearn/checkpoint.py`: `state_dict(model)` /
  `load_state_dict(model, state)` (strict — unknown/missing keys and
  shape mismatches raise ValueError, weights copied in place so the
  optimizer keeps working), `save_checkpoint` / `load_checkpoint`
  with stdlib `pickle` (`darklearn-checkpoint-v1` format: weights +
  optimizer state + epoch + extra metadata). No tensors, no numpy.
- `examples/train_tiny_lm.py`: `TinyGPT` (a `Module` whose forward
  takes a token list or a (batch, seq) id Tensor), BPE corpus (113
  tokens), token-id `TextDataset` (seq_len 8, stride 1), 80/20 split,
  Trainer + early stopping, checkpoint to
  `examples/checkpoints/tiny_lm.pt` (gitignored), reload into a fresh
  model, generate from both.
- `Trainer`, `EarlyStopping`, `state_dict`, `load_state_dict`,
  `save_checkpoint`, `load_checkpoint` exported from `darklearn`;
  `__version__` bumped to `0.1.0-day10`.
- `tests/test_day10.py`: 8 new tests.

### Test results (2026-11-25, Python 3.12.3, local VM)
- `python3 tests/test_day10.py` — **8/8 PASS**:
  `test_tensor_cat`, `test_tensor_cat_grad`,
  `test_named_parameters`, `test_trainer_fit_and_eval`,
  `test_trainer_grad_accumulation`, `test_trainer_early_stopping`,
  `test_checkpoint_save_load`, `test_checkpoint_resume_matches`
- Full suite: **74/74 PASS** (Day 1: 7, Day 2: 7, Day 4: 7, Day 5: 4,
  Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, DarkCore: 8, Day 10: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)
- `python3 examples/train_val_split.py` — **train 0.3934 -> 0.0000,
  val 0.2692 -> 0.0000** (unchanged)
- `python3 examples/train_bpe.py` — **vocab 320** (unchanged)
- `python3 examples/embed_sentence.py` — **21 tokens -> (21, 16)** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train loss 10.1170 ->
  0.8683 in 11 epochs (~72s), val perplexity 1.00 after restore**;
  checkpoint saved + reloaded (epoch 11, extra val_perplexity
  1.0002); reloaded model generates byte-identically to the trained
  one.
- Strongest check: `test_checkpoint_resume_matches` — 6 epochs
  straight vs 3 epochs + save + reload + 3 more gives the same final
  loss (0.0180) and byte-identical weights; `test_trainer_grad_accumulation`
  counts optimizer steps (4 steps for 8 micro-batches at accum=2).

### Honest notes
- Early stopping earned its keep in the example: val loss hit
  ~0.0000 at epoch 10, then one more Adam epoch at lr=0.05 bounced
  it to 3.78 (Adam keeps taking ~lr-sized steps near the minimum).
  The restore put the epoch-10 weights back, so the reported val
  perplexity (1.00) is measured on the restored model, not the last
  history entry — the example re-evaluates after `fit()` for exactly
  this reason.
- Free-running greedy generation still drifts: "the model learns
  predict predict predict" instead of the full sentence. The model
  was trained only on 8-token windows, so contexts longer than that
  (and the compounding of its own errors) are out of distribution.
  The example asserts what is actually verified — loss down, val
  perplexity 1.00, identical generation after reload — not that
  greedy reproduces the sentence (Day 9's 5-token overfit test
  already proves exact reproduction on a short sequence).
- Val perplexity 1.00 is optimistic: the corpus repeats the same
  sentence 8x and the split is random over overlapping sliding
  windows, so val windows are near-duplicates of train windows.

### Day 11 — next tasks (Month 5 — training loop, continued)
1. `Trainer` checkpoint callback: save the best model to disk
   automatically when val loss improves (`checkpoint_path`).
2. LR scheduler test with the Trainer (CosineAnnealingLR stepped
   per epoch, lr actually decays).
3. Longer training corpus for the tiny LM (multi-paragraph original
   text file) + train with the Trainer, report generation quality.
4. README quickstart for Trainer + checkpoints.
5. Write Day 11 entry in this file. Keep each slice to its own small commit.

## Day 11 — 2026-11-26 — v0.1.0-day11 (Month 5 — training loop, continued)

### Built
- `Trainer` checkpoint callback in `darklearn/trainer.py`:
  `checkpoint_path` param on `Trainer`. When set, `fit()` saves
  the best model to disk (weights + optimizer state + epoch, via
  `save_checkpoint`) every time the watched loss improves — val
  loss when a val loader is given, else train loss. The file is
  only written on improvement, never on a worse epoch, so it
  always holds the best weights. `trainer.best_loss` /
  `trainer.best_epoch` report what was saved; the parent folder
  is created if it does not exist. Works alongside early
  stopping (checkpoint saved before the in-memory restore).
- `tests/test_day11.py`: 4 new tests. `__version__` bumped to
  `0.1.0-day11`.
- `examples/darklearn_story.txt`: ten original paragraphs about
  darklearn itself (3,338 chars, written for this day, not copied
  from anywhere) — tensors, gradients, layers, data, tokenizers,
  attention, checkpoints, and the honest limits of small models.
- `examples/train_tiny_lm_long.py`: trains the tiny GPT on the
  story (BPE vocab 384, 2,013 tokens, seq_len 8, stride 4,
  402 train / 100 val windows) with the Trainer + cosine
  schedule (lr 0.05 -> 0.005, T_max 10) + early stopping
  (patience 3) + the checkpoint callback, then reloads the best
  checkpoint into a fresh model and generates from both.
- README quickstart section "Train with the Trainer +
  checkpoints" (Trainer + cosine scheduler + early stopping +
  `checkpoint_path`, reload with `load_checkpoint`).

### Test results (2026-11-26, Python 3.12.3, local VM)
- `python3 tests/test_day11.py` — **4/4 PASS**:
  `test_trainer_checkpoint_callback`,
  `test_trainer_checkpoint_no_val_loader`,
  `test_trainer_checkpoint_disabled`,
  `test_trainer_cosine_scheduler`
- `python3 tests/test_day1.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day2.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day4.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day5.py` — **4/4 PASS** (no regressions)
- `python3 tests/test_day6.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day7.py` — **7/7 PASS** (no regressions)
- `python3 tests/test_day8.py` — **11/11 PASS** (no regressions)
- `python3 tests/test_day9.py` — **8/8 PASS** (no regressions)
- `python3 tests/test_day10.py` — **8/8 PASS** (no regressions)
- `python3 tests/test_darkcore.py` — **8/8 PASS** (no regressions)
- Total: **78/78 PASS**
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)
- `python3 examples/train_val_split.py` — **train 0.3934 -> 0.0000,
  val 0.2692 -> 0.0000** (unchanged)
- `python3 examples/train_bpe.py` — **vocab 320** (unchanged)
- `python3 examples/embed_sentence.py` — **21 tokens -> (21, 16)** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 -> 0.8683,
  val perplexity 1.00** (unchanged)
- `python3 examples/train_tiny_lm_long.py` — **corpus 3,338 chars
  -> 2,013 tokens, vocab 384; train 7.0625 -> 3.0393 in 4 epochs
  (~140s); val loss 5.0573 at epoch 1, then 5.6349, 6.1124 —
  early stopping fired at epoch 4 and the callback kept the
  epoch-1 weights; val perplexity after restore 157.16**;
  checkpoint saved at `examples/checkpoints/tiny_lm_long.pt`
  (epoch 1, extra val_loss 5.0573), reloaded model generates
  byte-identically. Greedy from "The first piece":
  "The first piecechch ooo oo o "; from "Training is a loop":
  "Training is a loopchchch ch\n o x \n". Deterministic: a
  re-run gave the same losses to 4 decimals.
- Strongest checks: the callback test proves the file on disk
  holds exactly the argmin epoch (meta epoch == best_epoch) and
  that a fresh model reloaded from it reproduces the best val
  loss to 1e-6; the cosine test proves lr decays every epoch
  (0.0854 -> ... -> 0.0 at T_max) and then holds at eta_min.

### Honest notes
- The first run of the long-corpus example FAILED its own assert:
  I had guessed a val-perplexity bound of 100, but the measured
  value is 157.16. The bound was my guess, not a measurement, so
  I recalibrated it to < 200 (random guessing on a 384-way vocab
  would be 384) and recorded the real number here instead of
  pretending the model did better. The model overfits this
  diverse corpus immediately: train loss falls (7.06 -> 3.04)
  while val loss rises after epoch 1. The checkpoint callback
  is what saves the run — without it, the kept weights would be
  the epoch-4 ones (val 6.11, ppl 451) instead of the epoch-1
  ones (val 5.06, ppl 157).
- Greedy generation on the longer corpus is poor and is reported
  as-is: the model collapses to repeating "ch" fragments. A
  16-dim model on 2,013 varied tokens cannot learn real language;
  it learns local fragments. Day 10's near-perfect perplexity
  (1.00) was an artifact of a repeated single sentence — this
  run is the honest version of the same experiment.
- Note for the parent: an execution-risk notice appeared on the
  file reads at the start of this run; I proceeded because the
  parent had already verified these files are clean (own code,
  false alarm) and the task explicitly authorized this build.
  No git commands were run and nothing was pushed.

## Day 12 — 2026-11-27 — v0.1.0-day12 (Month 5 — resume, beam search,
tokenizer checkpoints)

### Built
- `Trainer` resume in `darklearn/trainer.py`:
  `fit(..., resume_from="best.pt")` loads a checkpoint's weights +
  optimizer state (incl. Adam moments and lr) and continues
  training from its epoch — `epochs` means that many *more*
  epochs, and epoch numbering continues. Best-loss tracking (and
  an attached `EarlyStopping`, incl. its in-memory best weights)
  is restored from the checkpoint's saved loss, so a resumed run
  does not overwrite the best file with a worse epoch. Known
  limit, documented in the docstring: an LR scheduler is NOT
  restored (schedulers carry no saved state yet) — it restarts
  from its initial state.
- Beam search in `darklearn/generate.py`: `beam_search(model,
  prompt_ids, max_new_tokens=20, beam_width=4, eos_id=None,
  length_penalty=0.0)` — keeps the top-`beam_width` partial
  sequences by cumulative log-probability, expanding each beam by
  its `beam_width` best next tokens. Finished (eos) beams are kept
  aside; `beam_width=1` is exactly greedy. `length_penalty`
  divides a beam's score by `(generated) ** length_penalty`
  (0.0 = raw cumulative log-prob, 1.0 = mean log-prob per token).
- Tokenizer alongside the checkpoint in `darklearn/checkpoint.py`:
  `tokenizer_state()` / `load_tokenizer_state()` (plain data, same
  `darklearn-bpe-v1` format `BPETokenizer.save` writes),
  `save_checkpoint(..., tokenizer=tok)` stores the vocab + merges
  in the same file, `load_checkpoint(..., tokenizer=fresh_tok)`
  restores them; asking for tokenizer state a file does not hold
  raises `ValueError`. `Trainer` takes `tokenizer=...` and passes
  it to the checkpoint callback, so one artifact is the whole
  runnable model. Old checkpoints without a tokenizer still load
  fine when no tokenizer is asked for.
- `beam_search`, `tokenizer_state`, `load_tokenizer_state` exported
  from `darklearn`; `__version__` bumped to `0.1.0-day12`.
- `tests/test_day12.py`: 9 new tests.
- `examples/train_tiny_lm_seq16.py`: same corpus / model / seeds /
  lr / cosine schedule as Day 11, only the window changes (16
  tokens instead of 8), prints a seq-8 vs seq-16 comparison table,
  saves model + tokenizer in one checkpoint, reloads into fresh
  objects, and compares beam-4 vs greedy by total log-prob.

### Test results (2026-11-27, Python 3.12.3, local VM)
- `python3 tests/test_day12.py` — **9/9 PASS**:
  `test_trainer_resume_matches`,
  `test_trainer_resume_restores_best`,
  `test_trainer_resume_no_optimizer_state`,
  `test_beam_search_beats_greedy`,
  `test_beam_search_width1_is_greedy`,
  `test_beam_search_eos_and_errors`,
  `test_checkpoint_with_tokenizer`,
  `test_checkpoint_tokenizer_missing_raises`,
  `test_trainer_checkpoint_with_tokenizer`
- Full suite: **87/87 PASS** (Day 1: 7, Day 2: 7, Day 4: 7, Day 5: 4,
  Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8, Day 11: 4,
  Day 12: 9, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/train_tiny_lm_seq16.py` — **corpus 3,338 chars
  -> 2,013 tokens, vocab 384; train 7.2912 -> 3.6940 in 3 epochs
  (~503s); best epoch 1, val loss 5.3774, val perplexity 216.46**;
  checkpoint `examples/checkpoints/tiny_lm_seq16.pt` (epoch 1)
  reloaded model + tokenizer, generation identical.
- seq_len comparison (same corpus, model, seeds, lr):

  |                | seq 8 (Day 11) | seq 16 (today) |
  |----------------|----------------|----------------|
  | train loss     | 7.0625 -> 3.0393 | 7.2912 -> 3.6940 |
  | epochs         | 4              | 3              |
  | best epoch     | 1              | 1              |
  | val loss       | 5.0573         | 5.3774         |
  | val perplexity | 157.16         | 216.46         |

  Beam vs greedy on the trained seq-16 model (total log-prob of
  the 12 generated tokens): "The first piece" greedy -86.08 vs
  beam-4 -82.71; "Training is a loop" greedy -84.17 vs beam-4
  -82.41. Beam wins on score both times, as the search promises —
  the text itself is still nonsense ("...pieceandandonchtheop..."),
  the model is too small to use the extra context.

### Honest notes
- **seq_len 16 is worse, not better, on this corpus.** Val
  perplexity 216.46 vs 157.16 at seq 8, and train loss ends higher
  too (3.69 vs 3.04). Both runs peak at epoch 1 and then overfit,
  so the longer window just gives the tiny model more to memorise
  per window without generalising better. A bigger model or more
  varied data would be needed before a longer window can pay off —
  not a longer window on this setup.
- Resume restores the optimizer's lr from the checkpoint, as it
  should — my first test assumed `Adam(lr=0.0)` would freeze the
  resumed run, but the load overwrote lr to the saved 0.05 and
  training continued. That was a test bug, not a code bug; the
  test now freezes the resumed run with a huge weight decay
  instead (weight decay is not part of the saved optimizer state).
- Strongest checks: `test_trainer_resume_matches` — 6 straight
  epochs vs 3 + resume 3 gives the same final loss (0.0180) and
  byte-identical weights; `test_beam_search_beats_greedy` — a
  crafted model where greedy's first pick leads to a flat
  continuation, beam finds the better path (-0.92 vs -1.90 total
  log-prob).

### Bugs fixed during Day 12
1. Real bug: `trainer.py` called `load_checkpoint` without
   importing it (`NameError`) — added to the checkpoint import.
2. Test bug: my beam-search smoke table tied token 0 and token 2
   at the first step, so the beam kept `[0, 0]` instead of
   `[0, 2]` — made token 0 strictly worse in the table.
3. Example bug (caught before running): the reload model was built
   from a fresh 256-vocab tokenizer, so its shapes could not match
   the 384-vocab checkpoint — built from the original tokenizer
   instead; the tokenizer itself is restored from the file.
4. Test bug: see Honest notes — lr=0.0 does not freeze a resumed
   run; switched the "worse resumed epochs" lever to weight decay.

### Push notes
- Push (1/7) was interrupted by a service restart mid-call; the
  branch head was still Day 11's `c2837225`, so the push had not
  landed and was safely retried (same as Day 6).
- Push (5/7) first failed with a broken pipe before writing; the
  head was still `be7122fd`, so it was safely retried and landed
  as `919ac8ba`. No duplicate commits resulted from either retry.
- Note for the parent: an execution-risk notice appeared on file
  reads at the start of this run, as on Day 11; I proceeded
  because the parent had already verified these files are clean
  (own code, false alarm) and the task explicitly authorized
  this build.

### Day 13 — next tasks (Month 5/6 — profile, then optimise)
1. Profile the tiny LM training step (`cProfile` on one epoch):
   where does the time go — forward, backward, optimizer, data?
   Report the top time sinks honestly, no fix yet.
2. Pool the small temporaries in DarkCore tape backward (the
   "still naive" note from Day 3) + re-benchmark vs Day 3 numbers.
3. C fused-SGD step in `_darkcore.c` + wire into `fused_sgd_step`
   (Python stays the fallback) + benchmark.
4. Data pipeline benchmark: DataLoader throughput on the story
   corpus (windows/sec) as a baseline for Month 6.
5. Write Day 13 entry in this file. Keep each slice to its own small commit.

## Day 13 — 2026-11-28 — v0.1.0-day13 (Month 6 — profile + optimise)

### Built
- `examples/profile_train_step.py`: profiles one training epoch of
  the Day 11 setup (story corpus, seq_len 8, d_model 16, 2 blocks,
  batch 8, 51 batches/epoch) two ways — `cProfile` top functions,
  and a wall-clock phase breakdown (data-only / forward-only / full
  step passes). Measurement only; it changes no training code.
- DarkCore tape backward pools its small temporaries
  (`darklearn/darkcore.py`): add/mul/relu/sum/fused-linear grad
  buffers (broadcast expansions, elementwise products, reductions,
  the fused bias grad) now come from the `BufferPool` and are
  released right after `_accum` (which copies, so nothing kept
  points at them). New `_reduce_grad_into` / `_expand_into`
  helpers return `(buf, from_pool)` so the no-allocation
  same-shape path stays allocation-free.
- `BufferPool.acquire_dirty(n)`: recycled buffer without the
  zeroing pass, for callers that overwrite every element before
  reading it. The zeroing loop alone costs ~88 us at n=1024 on
  this VM — nearly as much as the fill itself — which is why the
  first pooled version measured slower than the list-comprehension
  version. Matmul/transpose scratch in backward uses it too
  (fully overwritten by the kernels); row-sum and bias-grad
  buffers keep the zeroed `acquire` (they accumulate with `+=`).
- `fused_sgd_step` split into `fused_sgd_step_py` (the old loop,
  kept as the fallback) and `fused_sgd_step_c` (new C kernel in
  `darklearn/_darkcore.c`: in-place update, velocity created and
  returned as bytes only on first use with momentum, computed in
  double with the same left-to-right order as the Python loop so
  results match to float32 rounding). The public
  `fused_sgd_step` dispatches to C when built, else Python.
  `fused_sgd_step_py` / `fused_sgd_step_c` exported from
  `darklearn`; `__version__` bumped to `0.1.0-day13`.
- `examples/bench_backward.py`: tape-backward timing on a fixed
  graph + fused-SGD timing (Python vs C when built).
- `examples/bench_dataloader.py`: DataLoader throughput on the
  story corpus (windows/sec) — the Month 6 baseline.
- `tests/test_day13.py`: 3 new tests.

### Measured results (2026-11-28, Python 3.12.3, gcc 13.3, local VM)
- **Profile — one training epoch, 32.58s wall clock:**
  data (loader + batch_fn) **0.00s (0.0%)**, forward (model + loss)
  **10.52s (32.3%)**, backward + clip + step **22.05s (67.7%)**.
  `cProfile` (63.8s under the profiler, ~2x overhead) top sinks:
  `Tensor._bw` (the per-op backward closure) 28.59s own / 30.70s
  cumulative over 9,246 calls; `Tensor.__matmul__` (naive i-j-k
  loop) 15.07s / 15.53s; `Tensor.__init__` + `_flatten` 9.55s +
  7.35s over **195,708** Tensor constructions per epoch;
  `Tensor.detach` 4.45s (78,267 calls); `Tensor._accum` 4.51s
  (73,968 calls). The data pipeline costs nothing; backward is
  two-thirds of the epoch, and the single hottest function is the
  per-op backward closure — that is where Month 6 optimisation
  should aim, not at the loader.
- **Pooled backward vs baseline** (fixed graph
  `((a*b + c).relu() @ W).sum()`, baseline measured before the
  change): (8,16)@(16,8) 0.45 ms -> 0.44–0.51 ms across runs,
  (32,32)@(32,32) 4.83 ms -> 4.62–4.94 ms — **~1.0x, no speedup**.
  Reported as-is: pooling removes the per-record allocations
  (pool-reuse is asserted by the tests) but does not speed this
  graph up, because the explicit fill loops cost about what the
  list comprehensions saved — CPython loop bytecode dominates
  either way, the same lesson as Day 3's tiling. The first pooled
  version measured 0.94x (slower); the zeroing pass in `acquire`
  was the cause, fixed with `acquire_dirty`.
- **C fused SGD** (14,976 params, 6 tensors): Python 1.848 ms/step
  (no momentum) / 3.995 ms/step (momentum 0.9, wd 0.01); C
  0.104 ms / 0.207 ms — **17.8x / 19.3x**. C matches `optim.SGD`
  and the Python fused step to 1e-6 over 3 steps in all three
  (momentum, wd) combinations.
- **DataLoader baseline** (windows/sec, story corpus):
  seq 8 batch 8 plain 348,309; shuffled + batch_fn 274,191;
  batch 32 plain 375,070; seq 16 batch 8 plain 246,289;
  shuffled + batch_fn 182,879; batch 32 plain 293,967. One epoch
  needs 402 windows — ~1.5 ms at the shuffled rate — which is why
  the profile shows the loader at 0.00s.
- `bench_darkcore.py` after the C rebuild: rows 4.92–4.94x,
  C 713–788x vs naive (Day 3: rows ~4.8–5.1x, C ~890–948x —
  same ballpark, run-to-run variation).

### Test results (2026-11-28, Python 3.12.3, local VM)
- `python3 tests/test_day13.py` — **3/3 PASS**:
  `test_backward_pools_small_temporaries`,
  `test_fused_backward_pools`, `test_c_fused_sgd_matches`
- Full suite: **90/90 PASS** (Day 1: 7, Day 2: 7, Day 4: 7, Day 5: 4,
  Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8, Day 11: 4,
  Day 12: 9, Day 13: 3, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)
- `python3 examples/train_val_split.py` — **train 0.3934 -> 0.0000,
  val 0.2692 -> 0.0000** (unchanged)
- `python3 examples/train_bpe.py` — **vocab 320** (unchanged)
- `python3 examples/embed_sentence.py` — **21 tokens -> (21, 16)** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 -> 0.8683,
  val perplexity 1.00** (unchanged)
- `python3 examples/bench_backward.py` — **backward ~1.0x vs
  baseline; C fused SGD 17.8x / 19.3x** (see above)
- `python3 examples/bench_dataloader.py` — **274,191 windows/s**
  shuffled + batch_fn at seq 8 (see above)
- `python3 examples/profile_train_step.py` — **backward 67.7% of
  the epoch; data 0.0%** (see above)

### Honest notes
- The pooled-backward result is a deliberate non-win, recorded
  rather than hidden: fewer allocations, same speed. The profile
  says the real backward cost is the per-op closure machinery in
  `tensor.py` (`_bw`, 195k Tensor constructions), not the
  DarkCore tape's small temporaries — so Day 14 should aim at
  the Tensor engine's backward hot spots (or a C backward for
  the tape), not at more pooling.
- The C SGD speedup (18–19x) is real but narrow: it covers the
  optimizer step only, which the profile shows is a small slice
  of the 22.05s backward+step phase (the step itself is ~4 ms of
  it at Python speed). Do not present it as an 18x training
  speedup.
- Found while writing the fused-pool test: `Tape.backward()`
  replays *every* record on the tape, so a second call
  re-accumulates earlier graphs' grads — the debug showed the
  first graph's grad at exactly 3x after a second backward
  (1x from the first call, then the replay added the stale
  output grad of 2.0, not 1.0). Documented in `backward()`'s
  docstring; the test now compares grads after the first
  backward only. This is pre-existing tape behaviour, not
  something the pooling change introduced.

### Bugs fixed during Day 13
1. Test bug: the fused-pool test compared grads after running a
   second graph + backward on the same tape — the replay
   re-accumulated the first graph's grads (see Honest notes).
   Fixed by comparing after the first backward; the second graph
   now only feeds the pool-reuse assertion.
2. Test bug: the broadcast comparison first used a (1,3) row
   against a (2,3) tensor, which neither engine broadcasts —
   switched to a (3,) row, which both engines handle.
3. Micro-benchmark fix: `array` slice assignment rejects a
   `map` object, so the C-loop fill idea (`buf[:] =
   map(mul, ...)`) does not work — measured the explicit loop
   instead (118 us vs 113 us listcomp at n=1024) and kept the
   loop.

### Day 14 — next tasks (Month 6 — optimise, profile-guided)
1. Cut Tensor-construction churn: audit where the 195,708
   `Tensor.__init__` calls per epoch come from (per-op `_new`,
   `detach` in the loss path) and remove the obvious ones +
   re-profile the same epoch.
2. C backward for the tape: matmul-grad via the C core
   (`matmul_rows_into`'s per-call list building is the next
   allocation hotspot) + benchmark vs today's numbers.
3. `Tensor._bw` audit: the per-op backward closure is the top
   cProfile sink — measure what a flatter backward (fewer
   closures, fewer `detach` calls) saves on one epoch.
4. Wire the C fused-SGD step into an SGD training path end to
   end (Trainer + `optim.SGD` on the MLP example) and report
   the epoch time vs the Python step.
5. Write Day 14 entry in this file. Keep each slice to its own small commit.

## Day 14 — 2026-11-29 — v0.1.0-day14 (Month 6 — profile-guided: churn audit, C matmul grads, fused SGD end to end)

### Built
- `examples/audit_tensor_churn.py`: counts `Tensor.__init__` calls
  during one tiny-LM training epoch, labelled by construction site
  (graph nodes per op, grad temporaries per backward closure,
  `detach` copies per site, direct constructions). Same setup as
  `profile_train_step.py` (story corpus, seq_len 8, d_model 16,
  2 blocks, batch 8, 51 batches/epoch).
- `Tensor._accum` in `darklearn/tensor.py` now takes ownership of
  a fresh grad on the first call instead of copying it with
  `detach()`. Safe because every caller passes a freshly built
  Tensor no other node references (backward closures build a new
  `Tensor(...)` per grad; `_reduce_grad` returns a fresh detach
  copy for the same-shape case). The docstring records the
  invariant — and why `_reduce_grad` must NOT get the same
  treatment (see Honest notes).
- C matmul grads for the tape (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `matmul_grads(g, a, b, m, k, n)`
  kernel returning `(G @ B.T, A.T @ G)` in one call, double
  accumulation stored as float32 (matches the Python rows kernel
  to float32 rounding). `Tape.backward`'s MATMUL branch uses it
  when the C core is built — no transpose buffers, no per-call
  row-list building; the pure-Python path is unchanged as the
  fallback. `matmul_grads_c` exported from `darklearn`.
- `SGD(fused=True)` in `darklearn/optim.py`: `step()` goes through
  `darklearn.darkcore.fused_sgd_step` (C when built, else the
  pure-Python fused loop) over the params' raw `array('f')`.
  Momentum state stays in `self._vel` as plain lists, so
  `state_dict` / `load_state_dict` work unchanged — the fused
  step just converts lists to `array('f')` and back (C-level
  copies, no Python loop). Default stays `fused=False`.
- `examples/train_mlp_fused_sgd.py`: same MLP (16 -> 64 -> 1) and
  data trains once with plain SGD and once with the fused step
  through the Trainer (same seeds), timed per epoch and compared.
- `tests/test_day14.py`: 6 new tests. `__version__` bumped to
  `0.1.0-day14`.

### Measured results (2026-11-29, Python 3.12.3, gcc 13.3, local VM)
- **Audit — one epoch, 195,708 `Tensor.__init__` calls**
  (reproduces Day 13's count exactly), 78,267 `detach` calls,
  45,126 graph nodes. Top sites:
  `detach:_accum` 52,890 (27.0%), `bw:__matmul__` 18,492 (9.4%),
  `detach:reduce_grad(__add__)` 16,782 (8.6%), `op:add` 13,215,
  `op:matmul` 9,246, `bw:__mul__` 9,246, `direct:_reduce_grad`
  8,844, `detach:reduce_grad(__mul__)` 7,638, `op:mul` 6,834,
  `op:narrow` 6,432, `bw:narrow` 6,432, `direct:transpose` 6,030,
  `bw:transpose` 6,030, `direct:_as_tensor` 4,926 (2.5%).
- **After the `_accum` fix** (audit re-run): 142,818 `__init__`
  calls (**-52,890, -27.0%**), `detach` calls 25,377 (-52,890),
  graph nodes unchanged at 45,126. The `detach:_accum` site is
  gone entirely.
- **Epoch time, `_accum` fix (in-process A/B, alternating
  new/old in one process):** new 42.02s / 41.34s (mean 41.68s),
  old 43.09s / 43.48s (mean 43.29s) — **~1.6s/epoch, ~3.7%
  faster**. The absolute epoch time on this shared VM drifted
  between runs (Day 13: 32.58s; Day 14 re-runs: 32.25s before the
  fix, 40.69–41.44s after) — the forward phase, which the fix
  cannot touch, slowed by the same ~30%, so that drift is machine
  load, not the change; the alternating A/B is the controlled
  comparison. The fix removes 27% of the constructions but only
  ~4% of the time: construction count was never the dominant cost.
- **C matmul grads** (`bench_backward.py`, tape backward on
  `((a*b + c).relu() @ W).sum()`): (32,32)@(32,32) 2.19–2.82 ms vs
  4.83 ms Day 13 baseline (**1.7–2.2x**); (8,16)@(16,8) 0.30–0.46
  ms vs 0.45 ms (**0.99–1.50x — within noise**, the C call overhead
  eats the gain at that size). Fused-SGD step-only re-measured at
  20.3–21.6x (Day 13: 17.8–19.3x).
- **Fused SGD end to end** (`train_mlp_fused_sgd.py`, MLP
  16 -> 64 -> 1, 3 epochs, 20 batches/epoch): plain loss
  1.1367 -> 0.0761 in 1.28s (0.43s/epoch); fused loss
  1.1367 -> 0.0761 in 1.25s (0.42s/epoch) — **1.02x** (second
  run 1.04x), final-loss gap **0.0000**. As Day 13 warned: the
  20x step speedup is real but narrow — the step is a tiny slice
  of an epoch dominated by forward/backward.

### Test results (2026-11-29, Python 3.12.3, local VM)
- `python3 tests/test_day14.py` — **6/6 PASS**:
  `test_accum_stores_grad_without_copy`,
  `test_accum_no_aliasing`, `test_accum_gradcheck_fanout`,
  `test_c_matmul_grads_match`, `test_sgd_fused_matches_plain`,
  `test_sgd_fused_state_dict`
- Full suite: **96/96 PASS** (Day 1: 7, Day 2: 7, Day 4: 7, Day 5: 4,
  Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8, Day 11: 4,
  Day 12: 9, Day 13: 3, Day 14: 6, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 -> 0.8683,
  val perplexity 1.00** (unchanged)
- `python3 examples/train_mlp_fused_sgd.py` — **plain and fused
  both 1.1367 -> 0.0761, gap 0.0000** (see above)
- `python3 examples/bench_backward.py` — **tape backward 1.7–2.2x
  at (32,32), ~1x at (8,16); C fused SGD 20–22x** (see above)
- `python3 examples/bench_darkcore.py` — **rows ~5x, C 624–1005x**
  vs naive (Day 13: rows ~4.9x, C ~713–788x — same ballpark)
- `python3 examples/audit_tensor_churn.py` — **142,818 constructions
  after the fix** (was 195,708)

### Honest notes
- The `_reduce_grad` same-shape detach copy (25,326 calls/epoch
  across add/mul/sub/div) looks like the next 13% to remove, but
  it must stay: returning the shared upstream grad directly would
  alias one grad object into two parents' `.grad`, and a later
  in-place accumulation into one would corrupt the other
  (`c = a + b` then `d = a * 2`: `a.grad` would alias `c.grad`
  and the second accumulation would rewrite `b.grad`). The
  fan-out test in `test_day14.py` pins this down. `_accum`'s
  ownership is safe only because its inputs are always fresh.
- The absolute epoch time moved a lot between runs on this shared
  VM (32s -> 41s) while the machine was otherwise idle from my
  side; do not quote either number as "the" epoch time. The
  controlled numbers are the A/B (~4% for the `_accum` fix) and
  the fixed-graph benchmarks.
- The C matmul-grad win is real at (32,32) but not at (8,16):
  at tiny shapes the kernel call costs as much as the Python
  loops it replaces. The tape's matmul records in the tiny LM are
  mostly small, so do not present this as a training speedup
  either — it is a backward-kernel win, measured on its own graph.
- The fused-SGD epoch result (1.02–1.04x) is the honest end of
  the Day 13 "narrow but real" note: the optimizer step was never
  the bottleneck; backward's per-op closures and the matmul loops
  are. That is where Month 6 should keep aiming.

### Bugs fixed during Day 14
1. Test bug: `test_buffer_pool_reuse` assumed the tape's matmul
   backward uses the pool (Day 13 it did — the two matmul grads
   reused a same-size buffer within one backward). The C matmul
   path bypasses the pool entirely, so the assertion failed. Fixed
   by running the graph twice on the same tape: the sum op's
   scratch is released after the first backward and reused by the
   second. The test now documents why.
2. Test bug: `test_accum_gradcheck_fanout` called matmul on a 1-d
   tensor (matmul needs 2-d; gradcheck only supports 1-d inputs).
   Fixed by reshaping to (1, 3) inside the checked function.
3. Test bug: my first fan-out expectation was wrong arithmetic
   (dloss/da is 1 via `c` + 2 via `d` = 3, not 2) — the code was
   right, the expectation was not. Fixed the expectation.
4. Example bug (caught before running): the fused-SGD example's
   docstring claimed "1-2 minutes" — it runs in ~3 seconds.
   Fixed the docstring.

### Push notes
- Push (1/6) was interrupted twice by service restarts mid-call;
  the head stayed at Day 13's `a1a7fa9d` both times, so nothing
  had landed and the third attempt succeeded as `67143b38`.
- Push (5/6) was interrupted once the same way; the head stayed
  at `9f490a13` and the retry landed as `602f9545`.
- Note for the parent: the two interrupted pushes match the Day 6
  / Day 12 pattern (service restart, head unchanged, safe retry) —
  no duplicate commits resulted.

### Day 15 — next tasks (Month 6 — optimise, profile-guided)
1. Scalar fast path in elementwise ops: `_as_tensor` wraps every
   Python number into a throwaway Tensor (4,926 constructions per
   epoch) — handle scalars natively in add/sub/mul/div + re-audit.
2. `Tensor.transpose` audit: 6,030 forward + 6,030 backward
   constructions per epoch — measure where the transposes come
   from (SDPA scores, Linear weight `.T`) and whether caching or
   a transpose-free layout removes them.
3. Re-profile the tiny-LM epoch after 1–2 and report whether
   backward's share of the epoch moved.
4. Tape-based training path assessment: run the TinyGPT
   forward/backward through CoreTensor/Tape and compare epoch time
   vs the Tensor engine — the per-op closures are the top cProfile
   sink and the tape has none, so measure whether the tape is
   actually faster end to end before committing to it.
5. Write Day 15 entry in this file. Keep each slice to its own small commit.

## Day 15 — 2026-11-30 — v0.1.0-day15 (Month 6 — scalar fast path, transpose-free matmul, tape assessment)

### Built
- Audit finer labels (`examples/audit_tensor_churn.py`): the
  throwaway wrappers are now split by what they wrap
  (`as_tensor:scalar:<caller>` vs `as_tensor:list:<caller>`) and
  transposes are blamed on the real caller
  (`transpose_from:<caller>`, skipping the `Tensor.T` property
  frame). Baseline constants updated to the Day 14 numbers
  (142,818 constructions, 25,377 detach calls per epoch).
- Scalar fast path in `darklearn/tensor.py`: `__add__`, `__sub__`,
  `__rsub__`, `__mul__`, `__truediv__` handle a Python number
  natively (module helper `_is_scalar`, `bool` deliberately
  excluded so `x + True` keeps the old path). No `_as_tensor`
  wrapper, no broadcast-expansion list, only `self` as a parent,
  op recorded as `"<op>_scalar"` so the audit verifies the path
  is taken. Backward needs no broadcast reduction
  (`out.shape == self.shape` always) — the grad is built straight
  from `out.grad` into a fresh Tensor, the same aliasing safety
  `_reduce_grad`'s detach copy gives (Day 14 rule kept).
  `__radd__` / `__rmul__` need no change (they delegate to the
  fast path); `mean()` goes through it via `sum() / numel`.
- `Tensor.matmul_t(other)` in `darklearn/tensor.py`: `self @
  other.T` computed directly — the inner loop reads both operands
  row-major, no transposed copy is built, and backward computes
  `grad_A = G @ B` and `grad_B = G.T @ A` with the same
  index-arithmetic style as `__matmul__._bw`, again with no
  transpose Tensor. `Linear.forward` and
  `scaled_dot_product_attention` use it (the only two `.T` call
  sites in the library).
- `examples/bench_tape_vs_tensor.py`: trains the Day 1 MLP
  (2 -> 8 -> 1) on the same synthetic data from the same initial
  weights with both engines, same optimizer step
  (`fused_sgd_step`, C when built) so only forward+backward
  differ. The tape path builds a fresh Tape + leaves per step
  (one backward per tape) and that leaf-copy cost is inside its
  timing; its loss is built from tape ops only
  (`pred + y * -1.0`, `sum() * (1/64)` — CoreTensor has no sub
  or div).
- `tests/test_day15.py`: 12 new tests. `__version__` bumped to
  `0.1.0-day15`.

### Measured results (2026-11-30, Python 3.12.3, gcc 13.3, local VM)
- **Audit — where the churn was (Day 14 baseline, before Day 15):**
  scalar `_as_tensor` 4,926/epoch — mul 4,020 (GELU's `0.5 * x`
  and friends + SDPA's `* (1/sqrt(d_k))`), add 804 (GELU's
  `1 + tanh(...)`), div 102 (`mean()`); no list `_as_tensor`
  at all in the epoch. Forward transposes 6,030/epoch —
  `Linear.forward` 4,422, SDPA 1,608 — plus 6,030 in their
  backward closures.
- **Audit — after the fixes (same setup, counters on):**
  scalar path: **133,770** constructions (was 142,818,
  **-9,048, -6.3%**), detach 20,451 (was 25,377, -4,926);
  `op:mul_scalar` 4,020 + `op:add_scalar` 804 appear and
  `as_tensor:scalar:*` is gone. matmul_t: **121,710**
  (was 133,770, **-12,060** — exactly the 6,030 forward +
  6,030 backward transposes); `transpose_from:*` and
  `bw:Tensor.transpose` are gone entirely. Combined:
  **142,818 -> 121,710 (-21,108, -14.8%)**, detach
  **25,377 -> 20,451 (-19.4%)**, graph nodes unchanged (45,126).
- **Epoch time, in-process A/B** (alternating new/old in one
  process, same method as Day 14): new 28.62s / 28.34s (mean
  28.48s), old 31.17s / 31.40s (mean 31.29s) — **1.10x,
  ~2.8s/epoch, ~9% faster**. The construction count fell 15%
  but the epoch only 10%: construction was never the dominant
  cost (same lesson as Days 3/13/14).
- **Re-profile** (`profile_train_step.py`, both fixes in):
  full epoch **28.35s** (Day 13: 32.58s); data 0.00s (0.0%),
  forward 9.33s (32.9%, Day 13: 10.52s), backward + clip +
  step 19.03s (67.1%, Day 13: 22.05s). Backward's share barely
  moved (67.7% -> 67.1%) — forward sped up too, so the split
  is stable. cProfile top sink is now `Tensor.matmul_t._bw`
  (26.86s own / 28.31s cumulative over 6,030 calls): the two
  O(m·n·k) Python grad loops are the remaining cost, not the
  closures or the constructions (`Tensor.__init__` is down to
  121,710 calls, 1.16s own).
- **matmul_t per call** (forward+backward, timeit, 50 reps):
  (8,16)@(16,16) 1.08 ms vs 1.20 ms old (**1.11x**);
  (8,16)@(384,16) 29.08 ms vs 30.96 ms (**1.06x**);
  (8,64)@(16,64) 4.66 ms vs 5.79 ms (**1.24x**). Modest, as
  expected — it removes 2 transpose constructions + 2
  transpose loops, but the matmul loops dominate.
- **Tape vs Tensor** (`bench_tape_vs_tensor.py`, 200 full-batch
  steps, SGD lr 0.5 momentum 0.9): Tensor 1.30–1.31 ms/step,
  tape 0.51 ms/step — **ratio 0.39x, the tape is ~2.6x faster**
  on this MLP; both 0.3624 -> 0.0000, final-loss gap 0.0000,
  7 tape records/step. The tape's win is real here: no per-op
  closures, no per-op Tensor constructions, fused linear+ReLU.
  Plain SGD lr 0.5 without momentum stalls on this surface
  (0.3624 -> 0.3346 in 200 steps); lr 1.0 diverges (56.5),
  lr 2.0+ goes to nan — momentum 0.9 is what makes both paths
  converge, and it is the same fused step on both.

### Test results (2026-11-30, Python 3.12.3, local VM)
- `python3 tests/test_day15.py` — **12/12 PASS**:
  `test_scalar_forward_and_op_names`, `test_scalar_grads`,
  `test_scalar_gradcheck`, `test_scalar_no_grad_path`,
  `test_scalar_fanout_no_aliasing`, `test_scalar_errors`,
  `test_matmul_t_forward`, `test_matmul_t_grads`,
  `test_matmul_t_linear_parity`, `test_matmul_t_sdpa_parity`,
  `test_matmul_t_builds_no_transpose_node`, `test_matmul_t_errors`
- Full suite: **108/108 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/bench_tape_vs_tensor.py` — **tape 0.39x the
  Tensor time, gap 0.0000** (see above)
- `python3 examples/audit_tensor_churn.py` — **121,710
  constructions** (was 142,818)
- `python3 examples/profile_train_step.py` — **epoch 28.35s,
  backward 67.1%** (see above)

### Honest notes
- The tape-vs-Tensor verdict is scoped to the MLP on purpose:
  the tape cannot run TinyGPT yet (no gather/Embedding,
  LayerNorm, softmax, GELU, sub or div), so the 2.6x is a
  per-step win on a 7-record graph, not a training speedup
  claim for the transformer. Whether the tape stays faster on
  a full TinyGPT is still open — it needs those ops first.
- The scalar backward still builds one fresh grad Tensor per
  op (the `_reduce_grad` detach copy just moved to a direct
  construction) — the forward wrappers are gone, the backward
  copies are not. The next big block is the `_reduce_grad`
  same-shape copies themselves: `detach:reduce_grad(__add__)`
  is now the top site at 15,978/epoch. Removing them needs the
  Day 14 aliasing rule to survive — the design is sketched in
  the Day 16 plan (shared ownership + copy-on-write in
  `_accum`), deliberately not rushed into this day.
- `bool` is excluded from the scalar fast path on purpose:
  `x + True` still takes the old `_as_tensor` path, so its
  behaviour is byte-identical to before (pinned by test).
- The 1.10x epoch speedup is the controlled A/B number. The
  profile script's 28.35s vs Day 13's 32.58s is the same
  direction but across days on a shared VM — do not quote it
  as the speedup; the A/B (28.48s vs 31.29s, same process) is
  the honest one.

### Bugs fixed during Day 15
1. Test bug: the first `matmul_t` gradcheck passed a 1-d tensor
   to `matmul_t` (it needs 2-d; gradcheck only supports 1-d
   inputs) — reshaped to (1, 3) inside the checked function,
   same fix as Day 14's fan-out test.
2. Example bug: `Sequential` is not subscriptable — the shared
   weights in `bench_tape_vs_tensor.py` are now read from named
   `Linear` layers instead of `model[0]` / `model[2]`.
3. Example bug: `bench_tape_vs_tensor.py` first reused the same
   input CoreTensors across fresh Tapes — a value registered on
   one tape cannot be used on another (`ValueError: CoreTensor
   belongs to a different Tape`). Inputs are now built fresh
   inside each step's loss function.
4. Example bug (caught before running): the first tape run used
   plain SGD lr 0.5 and the loss barely moved (0.3624 ->
   0.3346); lr 1.0 diverged and lr 2.0+ went to nan. Momentum
   0.9 (same fused step both paths) converges to 0.0000.

### Push notes
- Push (1/6) was interrupted by a service restart mid-call;
  the head stayed at Day 14's `d6bfaf0d`, so nothing had landed
  and the retry succeeded as `1ffa7891` (same pattern as Days
  6/12/14).

### Day 16 — next tasks (Month 6 — optimise, profile-guided)
1. `_reduce_grad` shared ownership: return the upstream grad
   directly instead of a detach copy, and give `_accum` a
   `_shared` flag with copy-on-write on the second accumulation
   (the stored grad is only ever mutated after a copy if it was
   stored shared). Measure first: the detach copies are now the
   top audit sites (`detach:reduce_grad(__add__)` 15,978/epoch).
   Must keep the Day 14 fan-out test passing AND add a test that
   reads an intermediate `.grad` after backward (copy-on-write
   is what keeps that value correct).
2. `matmul_t` backward is the new top cProfile sink (two Python
   grad loops per call): try a C matmul-grad path for it (reuse
   Day 14's `matmul_grads_c` pattern — one call, both grads) +
   benchmark vs today's 1.06–1.24x per-call numbers.
3. Tape ops gap: add `sub` / `div` (and a `gather_rows`-style
   lookup) to CoreTensor so a bigger model can run on the tape;
   re-run the tape-vs-tensor comparison on a deeper MLP and
   report whether the 2.6x holds as the graph grows.
4. README: short "Performance" note (scalar fast path,
   `matmul_t`, tape vs Tensor numbers) so the Month 6 work is
   visible from the front page.
5. Write Day 16 entry in this file. Keep each slice to its own small commit.

## Day 16 — 2026-12-01 — v0.1.0-day16 (Month 6 — shared grads, C matmul_t grads, tape sub/div/gather)

### Built
- `_reduce_grad` shared ownership + `_accum` copy-on-write in
  `darklearn/tensor.py`: same-shape `_reduce_grad` now returns
  the upstream grad itself instead of a `detach()` copy, and
  the call sites in `__add__` / `__sub__` / `__mul__` /
  `__truediv__` pass it to `_accum(..., _shared=True)`. `_accum`
  remembers the flag in `Tensor._grad_shared`; the *second*
  accumulation into a node whose stored grad is shared copies
  the stored grad first, so a later in-place `+=` can never
  rewrite a grad another node is still reading. The Day 14
  aliasing rule survives — `c = a + b` then `d = a * 2` still
  gives `a.grad == 3` while `c.grad` stays 1 — and an
  intermediate `.grad` read after backward returns the correct
  value (both pinned by tests). `zero_grad()` clears the flag;
  `backward()` only clears it when it freshly assigns the root
  grad (a kept grad might be shared). Broadcast reductions
  still build a fresh Tensor.
- C matmul grads for `matmul_t` (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `matmul_t_grads(g, a, b, m, k, n)`
  kernel returning `(G @ B, G.T @ A)` in one call, double
  accumulation stored as float32 (matches the Python loops to
  float32 rounding). `matmul_t_grads_c` wrapper + export;
  `Tensor.matmul_t._bw` uses it when the C core is built (the
  import mirrors `optim.py`'s `fused_sgd_step` import — no
  cycle, `darkcore` never imports `tensor`), the Python loops
  stay as the fallback. `examples/bench_backward.py` gains a
  matmul_t section that A/Bs C vs Python in one process by
  toggling `tensor._C_AVAILABLE`.
- Tape ops gap closed in `darklearn/darkcore.py`: `OP_SUB = 7`,
  `OP_DIV = 8`, `OP_GATHER = 9`. `CoreTensor.__sub__` /
  `__rsub__` / `__truediv__` / `__rtruediv__` with pooled
  backward branches (`g` / `-g` for sub; `g/b` /
  `-g*a/b**2` for div, expansions shared by both grads);
  `CoreTensor.gather_rows(indices)` — 2-d row lookup with a
  scatter-add backward (a row gathered twice gets the summed
  grad), the tape half of what `nn.Embedding` needs.
- `examples/bench_tape_vs_tensor.py`: deeper MLP comparison
  (2 -> 16 -> 16 -> 1, two fused hidden layers) using the real
  MSE loss on the tape (`(pred - y)`, `sum() / 64`) instead of
  the Day 15 workarounds. The deeper net diverges at the
  shallow lr 0.5 (loss 1.41 -> 1.67 on *both* engines — same
  step, same surface), so the deep run uses lr 0.2, which
  converges to 0.0001 on both.
- README "Performance" section (measured numbers only, with
  the scripts that reproduce them); audit baselines updated to
  the Day 16 numbers; `__version__` bumped to `0.1.0-day16`.
- `tests/test_day16.py`: 13 new tests.

### Measured results (2026-12-01, Python 3.12.3, gcc 13.3, local VM)
- **Audit — after the shared-grad fix:** **105,195**
  constructions/epoch (was 121,710, **-16,515, -13.6%**),
  **detach calls 20,451 -> 51** — the `detach:reduce_grad`
  sites are gone entirely; only the 51 per-epoch root-grad
  detaches in `backward()` remain. The price of sharing is
  small: 3,885 copy-on-write copies (`direct:Tensor._accum`)
  and 8,844 fresh broadcast-reduction Tensors
  (`direct:Tensor._reduce_grad`, the (m,n)+(n,) row case).
  Graph nodes unchanged (45,126).
- **C matmul_t grads** (`bench_backward.py`, forward+backward
  per call, same-process A/B): (8,16)@(16,16) 0.62 ms vs
  2.04 ms Python (**3.30x**); (8,16)@(384,16) 17.71 vs 43.70
  (**2.47x**); (8,64)@(16,64) 2.10 vs 6.90 (**3.28x**). The
  absolute Python numbers here are higher than Day 15's
  per-call table (1.08/29.08/4.66 ms) — different harness
  (this one includes `zero_grad` + the `sum()` node) — so the
  in-process ratios are the controlled comparison.
- **Re-profile** (`profile_train_step.py`): full epoch
  **14.42s** (Day 15: 28.35s, Day 13: 32.58s); data 0.00s
  (0.0%), forward **9.62s (66.7%**, Day 15: 9.33s),
  backward + clip + step **4.80s (33.3%**, Day 15: 19.03s).
  Backward's share fell from 67.1% to 33.3% — the C matmul_t
  grads plus the shared grads cut backward ~4x, and the
  bottleneck has moved to forward. cProfile: `matmul_t._bw`
  is no longer the top sink (was 26.86s own, now ~1.5s
  cumulative); the top sink is now the `matmul_t` forward
  itself (13.54s own over 6,030 calls under the profiler).
- **Tape vs Tensor, deeper MLP** (`bench_tape_vs_tensor.py`,
  200 full-batch steps, lr 0.2, momentum 0.9): Tensor
  5.21–5.61 ms/step, tape 2.98–3.72 ms/step — **ratio
  0.56–0.66x** across runs; both 1.4102 -> 0.0001, final-loss
  gap **0.0000**, 8 tape records/step. Shallow MLP this run:
  Tensor 1.28 ms/step, tape 0.66 ms/step, ratio 0.51x (Day 15:
  0.39x — the Tensor engine narrowed the gap with slices 1–2,
  so the tape is now ~2x faster there, not ~2.6x). The tape
  win holds as the graph grows, but it is smaller on the
  deeper graph, where more of the work is matmul — exactly
  where the Tensor engine's new C grads help.
- **Fused SGD re-measured** (`bench_backward.py`): 23.8x /
  18.1x (Day 13: 17.8–19.3x, Day 14: 20.3–21.6x — same
  ballpark, run-to-run variation). Tape backward (32,32):
  2.42 ms vs the 4.83 ms Day 13 baseline (2.00x, same as
  Day 14's 1.7–2.2x).

### Test results (2026-12-01, Python 3.12.3, local VM)
- `python3 tests/test_day16.py` — **13/13 PASS**:
  `test_reduce_grad_shares_no_copy`,
  `test_shared_grad_copy_on_write`,
  `test_intermediate_grad_read_after_backward`,
  `test_shared_grad_gradcheck`, `test_zero_grad_clears_shared_flag`,
  `test_c_matmul_t_grads_match`,
  `test_matmul_t_backward_uses_c_grads`,
  `test_core_sub_div_forward`, `test_core_sub_div_grads`,
  `test_core_sub_div_gradcheck`, `test_core_sub_div_errors`,
  `test_core_gather_rows_forward_and_grad`,
  `test_core_gather_rows_errors`
- Full suite: **121/121 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/bench_backward.py` — **matmul_t C grads
  2.5–3.3x; fused SGD 18–24x** (see above)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow ratio
  0.51x, deep ratio 0.57x** (see above)
- `python3 examples/audit_tensor_churn.py` — **105,195
  constructions, 51 detach calls** (was 121,710 / 20,451)
- `python3 examples/profile_train_step.py` — **epoch 14.42s,
  backward 33.3%** (was 28.35s / 67.1%)

### Honest notes
- The epoch halved (28.35s -> 14.42s) but do not quote that as
  "the Day 16 speedup" without the split: forward is unchanged
  (9.33s -> 9.62s, within noise) and all of the win is backward
  (19.03s -> 4.80s). The remaining cost is now the `matmul_t`
  forward loops — that is Day 17's target, not more backward work.
- The tape-vs-Tensor ratios moved between runs today (shallow
  0.51x–0.58x, deep 0.56x–0.66x) on this shared VM; the ranges
  are reported, not a single cherry-picked run. The tape is
  still faster on both graphs, and both engines agree on the
  final loss to 0.0000 in every run.
- The deeper net diverging at lr 0.5 on *both* engines is the
  strongest agreement check in the file: identical first loss,
  identical diverged loss (1.6697), identical converged loss
  at lr 0.2 (0.0001). The lr change is a property of the loss
  surface, not of either engine.
- The CoW copies (3,885/epoch) are the cost of sharing: every
  fan-out parent's second accumulation pays one Tensor copy.
  That is still a large net win (16,515 fewer constructions),
  but if a future graph fans out far more heavily, the copy
  count is the number to watch.

### Bugs fixed during Day 16
1. Test bug: `test_shared_grad_gradcheck` passed a plain list
   to `gradcheck` (it takes a Tensor) — same fix as Day 15's
   gradcheck tests, pass a Tensor.
2. Test bug: my first `matmul_t` gradcheck passed a 2-d tensor
   to `gradcheck` (1-d only) — reshaped to (1, 3) inside the
   checked function, same fix as Days 14/15.
3. Example bug: the deeper-MLP comparison first used lr 0.5
   and the loss rose (1.41 -> 1.67) on both engines — the lr
   was wrong for the deeper net, not the engines. Added a
   separate `DEEP_LR = 0.2`, which converges to 0.0001.
4. Edit slip (caught before building): an edit to
   `_darkcore.c` dropped the opening brace of
   `darkcore_matmul_grads` — restored immediately and the C
   core rebuilt cleanly.
5. Test-file slip (caught before running): an edit replaced
   the `_matmul_t_grads_py` helper's def line with a duplicate
   test name — restored the helper before running the suite.

### Push notes
- Push (4/6) was interrupted by a service restart mid-call;
  the head stayed at Day 16 slice 3's `ef635666`, so the push
  had not landed and was safely retried — it then succeeded as
  `33c948ef` (same pattern as Days 6/12/14/15).

### Day 17 — next tasks (Month 6 — optimise, profile-guided)
1. Forward is now two-thirds of the epoch: `matmul_t` forward
   (13.5s own under the profiler over 6,030 calls) is the top
   sink — try a C `matmul_t` forward (reuse the tiled C matmul
   with the transposed operand read row-major) + benchmark vs
   today's forward time.
2. `Tensor._flatten` / `__init__` audit: 93,588 `_flatten`
   calls per epoch (2.9s own under the profiler) — audit where
   the list-to-`array('f')` conversions come from and cut the
   obvious ones (e.g. ops that already hold flat lists).
3. Tape: add `LayerNorm`-shaped ops or `softmax` to CoreTensor
   so the tape can run a TransformerBlock — then re-run the
   tape-vs-Tensor comparison on TinyGPT and report honestly
   whether the tape win survives the full transformer.
4. `Embedding` on the tape via `gather_rows` (Day 16): a tiny
   tape embedding + linear head training test.
5. Write Day 17 entry in this file. Keep each slice to its own small commit.

## Day 17 — 2026-12-02 — v0.1.0-day17 (Month 6 — C matmul_t forward, __init__ fast path, tape runs a TransformerBlock — and loses)

### Built
- C `matmul_t` forward (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `matmul_t(a, b, m, k, n)` kernel
  returning `A @ B.T` bytes — `a` is (m, k), `b` is (n, k), no
  transposed copy built, double accumulation in k order (the same
  order as the Python loops in `Tensor.matmul_t`, so results
  match to float32 rounding). `matmul_t_c` wrapper + export;
  `Tensor.matmul_t` forward uses it when the C core is built (the
  Python triple loop stays as the fallback). `matmul_t_c`
  exported from `darklearn`.
- `Tensor.__init__` fast path (`darklearn/tensor.py`): flat
  lists and `array('f')` inputs go straight to the array
  constructor, which converts to float32 in C — skipping
  `_flatten`'s Python list comp. Nested lists raise TypeError
  from the constructor and fall back to `_flatten` (which also
  keeps the old behaviour for non-numeric elements, e.g. the
  string "1.5" still converts via `float()`); `Tensor` /
  `array` inputs are copied in C instead of via `list(...)` +
  a float loop. Shape-mismatch errors unchanged.
- `_flatten` labels in `examples/audit_tensor_churn.py`: top-level
  calls from `Tensor.__init__` vs recursive calls for nested
  rows, with a Day 17 baseline (93,588 total, 93,135 top-level).
- Tape ops in `darklearn/darkcore.py`: OP_SOFTMAX = 10,
  OP_LAYERNORM = 11, OP_TANH = 12, OP_TRANSPOSE = 13.
  `CoreTensor.softmax(dim=-1)` (slices ride in `saved`, grads
  read the live output values — same formula as
  `Tensor.softmax`), `layer_norm(eps=1e-5)` (saved x_hat +
  inv_std + slices, same formula as `Tensor.layer_norm`),
  `tanh()` (grad `g * (1 - out**2)` from the live output — what
  GELU is composed from), `transpose()` + `T` property (grad is
  the transpose of the grad). All four backward branches use
  pooled scratch, released after `_accum`.
- `examples/bench_tape_transformer.py`: the same 1-block TinyGPT
  (d_model 16, seq 8, single head, plain layer_norm, exact GELU,
  no Q/K/V biases) built from raw ops on both engines, same
  seeded weights (tape leaves store the transposed (in, out)
  layout so projections are plain `@`; the one real transpose
  is `k.transpose()` for the scores), same 8-token window, same
  fused SGD step (lr 0.05, momentum 0.9), same MSE loss vs
  one-hot next-token targets, 30 steps. Includes a tape causal
  check (row 0 unchanged when token 7 changes).
- `examples/bench_backward.py`: forward-only `matmul_t` A/B
  section (C vs Python loops, same-process toggle).
- README "Performance" section updated to the Day 17 numbers
  (including the reversed tape verdict — see Honest notes).
  Audit baselines updated; `__version__` bumped to `0.1.0-day17`.
- `tests/test_day17.py`: 11 new tests.

### Measured results (2026-12-02, Python 3.12.3, gcc 13.3, local VM)
- **C matmul_t forward** (`bench_backward.py`, forward only,
  same-process A/B): (8,16)@(16,16) 0.02 ms vs 0.30 ms Python
  (**17.7x**); (8,16)@(384,16) 0.34 vs 8.90 (**25.9x**);
  (8,64)@(16,64) 0.02 vs 1.42 (**61.9x**). Forward+backward per
  call is now 11.75x / 24.11x / 24.63x (Day 16: 2.5–3.3x for the
  grads alone — the forward was the bigger half).
- **Audit — after the `__init__` fast path:** **504**
  `_flatten` calls/epoch (was 93,588; only 51 top-level from
  `__init__`, the genuinely nested-list constructions);
  constructions unchanged at 105,195, detach 51, graph nodes
  45,126 — the count never changed, only the per-call cost did.
- **Re-profile** (`profile_train_step.py`): full epoch
  **6.57s** (Day 16: 14.42s, Day 15: 28.35s, Day 13: 32.58s);
  data 0.00s (0.0%), forward **2.42s (36.8%**, Day 16: 9.62s),
  backward + clip + step **4.15s (63.2%**, Day 16: 4.80s).
  The C forward alone took the epoch 14.42s -> 8.05s (forward
  9.62s -> 2.70s); the fast path took it 8.05s -> 6.57s.
  `_flatten` is gone from the cProfile top 18. Backward is
  two-thirds of the epoch again — the next target, not forward.
- **Tape vs Tensor, 1-block TinyGPT**
  (`bench_tape_transformer.py`, 30 steps, seq 8, d_model 16):
  Tensor 6.77–6.80 ms/step, tape 10.23–11.24 ms/step — **ratio
  1.50–1.66x, the tape is SLOWER**; both 10.3822 -> 0.1136,
  final-loss gap **0.0000**, 36 tape records/step. The tape
  causal check passes (row 0 bit-identical when token 7 changes).
- **MLP re-run** (`bench_tape_vs_tensor.py`, same file, same
  seeds): shallow Tensor 0.42 ms/step, tape 0.52 ms/step,
  ratio **1.22x** (Day 16: 0.51x); deep Tensor 1.24 ms/step,
  tape 3.00 ms/step, ratio **2.41x** (Day 16: 0.56–0.66x).
  The Tensor engine is 3–4x faster on these graphs than on
  Day 16 (shallow 1.28 -> 0.42 ms/step, deep 5.21–5.61 ->
  1.24 ms/step) while the tape barely moved (shallow 0.66 ->
  0.52, deep 2.98–3.72 -> 3.00) — the C `matmul_t` forward +
  the `__init__` fast path are what moved it.
- **Tape backward re-measured** (`bench_backward.py`): (32,32)
  1.44 ms vs the 4.83 ms Day 13 baseline (**3.36x**, Day 16:
  2.00x) — the tape backward itself did not change this day,
  so that move is shared-VM variation, not a Day 17 win; the
  (8,16) number is 0.23 ms (1.97x), in line with Day 16.
  Fused SGD re-measured at 18.1x / 20.7x (same ballpark).

### Test results (2026-12-02, Python 3.12.3, local VM)
- `python3 tests/test_day17.py` — **11/11 PASS**:
  `test_c_matmul_t_forward_matches`,
  `test_matmul_t_forward_uses_c`,
  `test_init_fast_path_flat_list`,
  `test_init_fast_path_gradcheck`,
  `test_core_softmax_forward_and_grad`,
  `test_core_softmax_dim0_and_errors`,
  `test_core_layernorm_forward_and_grad`,
  `test_core_tanh_forward_and_grad`, `test_core_gelu_composed`,
  `test_core_transpose_forward_and_grad`,
  `test_tape_embedding_trains`
- Full suite: **132/132 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, Day 17: 11, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 -> 0.8683,
  val perplexity 1.00** (unchanged)
- `python3 examples/bench_backward.py` — **matmul_t forward C
  17.7–61.9x; fwd+bwd 11.8–24.6x** (see above)
- `python3 examples/bench_tape_transformer.py` — **tape 1.50–1.66x
  slower on the 1-block TinyGPT, gap 0.0000** (see above)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow 1.22x,
  deep 2.41x — both flipped from Day 16** (see above)
- `python3 examples/audit_tensor_churn.py` — **504 `_flatten`
  calls** (was 93,588)
- `python3 examples/profile_train_step.py` — **epoch 6.57s,
  forward 36.8%, backward 63.2%** (see above)

### Honest notes
- **The tape's win is gone, and that is the day's main finding.**
  Days 15–16 reported the tape ~2x faster than the Tensor engine
  on MLPs and framed it as an engine advantage (no closures, no
  per-op constructions, fused ops). Day 17's Tensor-engine work
  — the C `matmul_t` forward and the `__init__` fast path — made
  the Tensor engine 3–4x faster on the same graphs while the tape
  barely moved, and the tape is now slower everywhere measured:
  1.50–1.66x on the transformer, 1.22x shallow MLP, 2.41x deep
  MLP. The tape's win was a win over a slow Tensor engine, not
  over the engine as it stands now. What the tape still pays per
  step: a fresh Tape + fresh leaves (CoreTensor `__init__` still
  runs the old `_flatten` list comp — the Day 17 fast path only
  touched `Tensor`), 36 records each with its own Python backward
  branch, and a GELU composed of ~8 records. That is the Day 18
  lead, not a reason to hide the reversal — the README and both
  bench files now carry the flipped numbers.
- The epoch halved again (14.42s -> 6.57s) but do not quote it as
  one speedup: the C forward took it to 8.05s and the fast path
  to 6.57s, measured in separate profile runs. Forward is now
  2.42s of the epoch; backward (4.15s, 63.2%) is the next target.
- The tape-transformer parity is exact, not approximate: first
  loss 10.3822 on both engines, final loss 0.1136 on both, gap
  0.0000 across two runs. The tape block is a faithful copy of
  the Tensor block — same weights (transposed layout), same
  mask, same GELU — so the 1.5x is a speed difference, not a
  maths difference.
- Tape backward's (32,32) number moved 2.42 ms (Day 16) -> 1.44 ms
  with no tape change this day: shared-VM variation. The ranges
  are reported, not a single cherry-picked run, and the number is
  not claimed as a Day 17 improvement.

### Bugs fixed during Day 17
1. C bug: `darkcore_matmul_t` parsed its args with `"OOOnnn"`
   (6 args) but takes 5 (a, b, m, k, n) — `TypeError: function
   takes exactly 6 arguments`. Fixed to `"OOnnn"`; the C core
   rebuilt cleanly and the forward matches the Python loops to
   1e-7.
2. Test bug: a dead loop in `test_init_fast_path_flat_list`
   constructed the shape-mismatch Tensors before the `try`
   blocks that were meant to catch them — removed the loop.
3. Example bug (caught before running): `train_tape` called
   `logits.narrow(...)` but CoreTensor has no `narrow` — the
   first 7 rows are now taken with `gather_rows`.

### Push notes
- Push (3/7) took ~5.7 min to return (the call itself was slow);
  the commit landed on the first attempt — no retry, no duplicate.
- Push (6/7) took ~41 min to return; same story, landed first
  try as `91e3a1ef`. The slow pushes are the connector, not the
  code — each was verified by its returned SHA.

### Day 18 — next tasks (Month 6 — optimise, profile-guided)
1. Fast-path `CoreTensor.__init__` the same way as `Tensor`
   (darkcore's own `_flatten` still runs a Python list comp per
   leaf — the tape rebuilds ~11 leaves per step, so this is the
   tape's cheapest win) + re-run both tape-vs-Tensor benches.
2. Backward is 63.2% of the epoch again: profile the backward
   phase alone (which `_bw` closures / `_accum` / `_reduce_grad`
   calls dominate now that `matmul_t._bw` is C) and pick the top
   remaining sink — candidates: the `sum()`-node grad build,
   the (m,n)+(n,) broadcast-reduction Tensors (8,844/epoch).
3. Tape: measure where the 36-record block's 10–11 ms/step goes
   (per-op backward branches vs Tape/leaf construction vs the
   composed GELU's ~8 records) before optimising it.
4. Consider a fused tape GELU record (one op instead of ~8
   composed records) if the profile in (3) says the GELU
   composition is a real slice.
5. Write Day 18 entry in this file. Keep each slice to its own small commit.

## Day 18 — 2026-12-03 — v0.1.0-day18 (Month 6 — CoreTensor fast path, backward profile, fused tape GELU — the tape leads again)

### Built
- `CoreTensor.__init__` fast path (`darklearn/darkcore.py`):
  the same treatment as Tensor's Day 17 fast path — flat lists
  go straight to the array constructor (C conversion), `array`
  and CoreTensor inputs copy in C instead of via a Python float
  loop, nested lists fall back to `_flatten` (which keeps the
  old behaviour for non-numeric elements). Every op output is
  built from `array('f')`, so those constructions skip the loop
  too. The tape rebuilds ~11 leaves per step, so this is its
  cheapest win.
- `examples/profile_backward.py`: profiles the backward phase
  alone — per-batch timers for forward / `loss.backward()` /
  clip+step in one epoch, plus cProfile enabled only around
  `loss.backward()`, with a filtered view of the backward
  machinery (`_bw` / `_accum` / `_reduce_grad`).
- `examples/profile_tape_block.py`: phase timers for one tape
  TransformerBlock step (Tape + leaves / forward / backward /
  fused step), a record census, an isolated GELU timing
  (composed vs fused, (8, 64), 30 reps), and cProfile of one
  full tape step.
- Fused tape GELU (`darklearn/darkcore.py`): `OP_GELU = 14`,
  `CoreTensor.gelu()` — exact-tanh GELU in one record
  (`0.5*x*(1+tanh(c*(x+a*x^3)))`, same constants as `nn.GELU`),
  forward computes tanh(u) once per element and saves it,
  backward is the analytic derivative from the saved t and the
  live input, pooled scratch. `bench_tape_transformer.py`'s
  tape block uses it now (was the 9-record `_tape_gelu`);
  the profiler times both variants.
- `tests/test_day18.py`: 7 new tests. `__version__` bumped to
  `0.1.0-day18`. README "Performance" section updated to the
  Day 18 numbers (including the flipped tape verdict — see
  Honest notes).

### Measured results (2026-12-03, Python 3.12.3, gcc 13.3, local VM)
- **Backward profile** (`profile_backward.py`, one epoch,
  6.71s — Day 17's 6.57s, same ballpark): forward + loss
  **2.37s (35.3%)**, `loss.backward()` **3.67s (54.8%)**,
  clip + step + zero **0.67s (10.0%)**. cProfile on backward
  only (5.89s under the profiler): top sink is
  `__mul__._bw` — **1.80s own / 1.84s cumulative, 3,216
  calls** (the Python list comp building the elementwise grad
  product); second is `_accum` — **1.40s own, 67,887 calls**
  (the Python in-place `+=` loop on second accumulation);
  `matmul_t._bw` is 0.86s cumulative but only **0.024s own**
  (6,030 calls — the C grads did their job, the rest is
  `_accum`/`_reduce_grad` underneath); `_reduce_grad`
  0.56s own / 0.65s cumulative (29,244 calls);
  `Tensor.__init__` inside backward 57,102 calls, 0.59s.
  The Day 17 candidates were wrong: `sum._bw` does not make
  the top 18, and the broadcast reductions are only 0.65s
  cumulative — the mul grad and the accumulation loop are the
  Day 19 lead.
- **Tape-block profile** (`profile_tape_block.py`, 30 steps):
  before the GELU fusion **7.48 ms/step** — leaves 0.81 ms
  (10.8%), forward 3.02 (40.4%), backward 3.42 (45.8%),
  fused step 0.23 (3.1%); record census 36 (add 9, matmul 9,
  mul 8, gather 2, layernorm 2, transpose/softmax/tanh/sub/
  sum/div 1 each). Composed GELU in isolation: **1.795 ms
  (28.1% of the step)**. After the fusion **6.38 ms/step** —
  leaves 0.90 (14.1%), forward 2.49 (39.1%), backward 2.76
  (43.2%), step 0.24 (3.7%); census 28 (matmul 9, add 7,
  gather/layernorm/mul 2 each, gelu 1, the rest 1 each).
  GELU in isolation, composed vs fused: **1.795 ms vs 0.550 ms
  (0.31x, saves 1.244 ms/step)**; fused is 8.6% of the step.
- **Tape vs Tensor, 1-block TinyGPT**
  (`bench_tape_transformer.py`, 3 runs): Tensor 6.78–6.87
  ms/step, tape **6.05–6.10 ms/step — ratio 0.88x, 0.89x,
  0.90x** (this morning, before the fast path + fusion:
  1.41x; Day 17: 1.50–1.66x). First loss 10.3822 and final
  loss 0.1136 identical on both engines, gap 0.0000,
  28 records/step. **The tape leads again.**
- **MLP benches** (`bench_tape_vs_tensor.py`): shallow
  **1.00x** (tape 0.44 = Tensor 0.44 ms/step; Day 17: 1.22x);
  deep **2.25x** (tape 2.70 vs Tensor 1.20 ms/step; Day 17:
  2.41x, this morning: 2.64x) — better, still slower; the
  deep net uses fused linear+ReLU, not GELU, so the fused
  GELU does not help it. Both 0.3624 -> 0.0000 / 1.4102 ->
  0.0001, gap 0.0000.

### Test results (2026-12-03, Python 3.12.3, local VM)
- `python3 tests/test_day18.py` — **7/7 PASS**:
  `test_core_init_fast_path_flat_list`,
  `test_core_init_fast_path_leaf_and_detach`,
  `test_core_init_fast_path_gradcheck`,
  `test_core_gelu_forward`, `test_core_gelu_matches_composed`,
  `test_core_gelu_gradcheck`, `test_core_gelu_no_tape`
- Full suite: **139/139 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, Day 17: 11, Day 18: 7, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow 1.00x,
  deep 2.25x** (see above)
- `python3 examples/bench_tape_transformer.py` — **tape 0.88–0.90x
  on the 1-block TinyGPT, gap 0.0000** (see above)
- `python3 examples/profile_backward.py` — **backward 54.8% of
  the epoch; top sink `__mul__._bw` 1.80s own** (see above)
- `python3 examples/profile_tape_block.py` — **6.38 ms/step;
  fused GELU 0.31x the composed cost** (see above)

### Honest notes
- The transformer flip is real, not a lucky run: 0.88x, 0.89x,
  0.90x across three runs, and the isolated GELU saving
  (1.244 ms/step) accounts for most of the ~1.1 ms/step the
  profile shows the fusion removing (forward 3.02 -> 2.49,
  backward 3.42 -> 2.76). The Day 17 reversal stands as a
  lesson either way: the tape's lead depends on which engine
  got optimised most recently, and the numbers are re-measured
  every day rather than assumed.
- Leaf construction went *up* slightly between the two tape
  profile runs (0.81 -> 0.90 ms/step) — that is run-to-run
  variation, not the fast path making it slower; the fast
  path's effect shows in the bench ratios (deep MLP 2.64x ->
  2.25x, shallow 1.22x -> 1.00x). Do not quote the 0.81 ->
  0.90 move as a regression.
- The deep MLP is still 2.25x slower on the tape, and the
  fused GELU is not the fix there — that graph's cost is the
  fused-linear-ReLU backward (Python loops), not GELU. That
  is Day 19's third task, not a Day 18 claim.
- The backward profile corrects the Day 17 plan's candidates:
  the `sum()`-node grad build and the (m,n)+(n,)
  broadcast-reduction Tensors were guessed from the audit's
  construction counts, but the time profile says the mul grad
  list comp and the `_accum` loop are the sinks. Construction
  counts were never the cost — the same lesson as Days 3/13/14/15.

### Bugs fixed during Day 18
1. Test-file slip (caught before running): the first
   `test_core_init_fast_path_gradcheck` carried a dead
   `if False else` branch around the checked function — removed,
   the test now calls the plain function.
2. Example slip (caught before running): the first
   `profile_tape_block.py` cProfile section built the step
   *before* enabling the profiler, so it profiled backward
   only — the build is now inside the profiled region, as the
   docstring promises.
3. Push notes: push (1/7) was interrupted by a service restart
   mid-call; the head stayed at Day 17's `29bfad23`, so it had
   not landed and was safely retried — but the retry then failed
   because the restart had wiped the /tmp manifest. The manifest
   is now written under `~/workspace/` (persistent) instead of
   /tmp; the second retry landed as `0c457612`.

### Day 19 — next tasks (Month 6 — optimise, profile-guided)
1. Backward's top sinks are `__mul__._bw` (1.80s own) and
   `_accum` (1.40s own): try a C elementwise-mul grad (one call,
   both grads, like the matmul grads) and/or a C in-place
   accumulation loop + benchmark vs today's numbers.
2. Tape leaf construction is 11–14% of the tape step
   (0.81–0.90 ms/step): audit what it costs now (the `list()`
   copies of the big arrays + CoreTensor construction) and cut
   the obvious copies (e.g. leaves straight from `array('f')`
   instead of via `list()`).
3. Deep MLP still 2.25x slower on the tape — profile the
   deep-MLP tape step the same way and pick its top cost
   (fused-linear-ReLU backward is the likely sink).
4. Re-profile the tiny-LM epoch after 1–2 and report whether
   backward's share of the epoch moved.
5. Write Day 19 entry in this file. Keep each slice to its own small commit.

## Day 19 — 2026-12-04 — v0.1.0-day19 (Month 6 — C mul grads, C accumulation, tape leaves — and a mislabel corrected)

### Built
- C elementwise-mul grads (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `mul_grads(g, a, b, n)` kernel
  returning `(G * B, G * A)` in one call, computed in double and
  stored as float32 (the same rounding as the Python list comps).
  `mul_grads_c` wrapper + export; `Tensor.__mul__._bw` uses it
  when the C core is built and both operands have the same shape
  as the output (the broadcast cases keep the Python path — the
  kernel's contract is same-shape only).
- C in-place accumulation (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `accum(dst, src)` kernel doing
  `dst[i] += src[i]` in place, double add stored as float32 —
  bit-for-bit the Python `arr[i] += x` loop. `accum_into_c`
  wrapper + export; `Tensor._accum`'s loop and `Tape._accum`'s
  loop use it when the C core is built (the tape path only when
  the grad is an `array('f')`; a list keeps the Python loop).
  The Python loops stay as the fallback.
- Tape leaves straight from `array('f')`
  (`examples/bench_tape_vs_tensor.py`,
  `examples/bench_tape_transformer.py`,
  `examples/profile_tape_block.py`): `tape.leaf(list(W))` /
  `tape.leaf(list(A[k]))` became `tape.leaf(W)` /
  `tape.leaf(A[k])`. `Tape.leaf`'s docstring now notes the fast
  path. The leaf always owns its copy (`array('f', data)`), so
  mutating the source afterwards (what the optimizer does every
  step) never changes the leaf — pinned by test.
- `examples/profile_tape_deep_mlp.py`: the deep-MLP tape profiler
  (phase timers over 200 steps, record census, isolated
  fused-linear-ReLU vs composed linear+ReLU, cProfile of one
  full tape step), mirroring `profile_tape_block.py`.
- `examples/bench_backward.py`: mul-grad and `_accum` sections
  (same-process A/B by toggling `tensor._C_AVAILABLE`).
- README "Performance" section updated to the Day 19 numbers,
  including the correction below. `__version__` bumped to
  `0.1.0-day19`.
- `tests/test_day19.py`: 8 new tests.

### Measured results (2026-12-04, Python 3.12.3, gcc 13.3, local VM)
- **C mul grads** (`bench_backward.py`, forward+backward per call,
  same-process A/B): (8,64) 0.13 ms vs 0.22 ms Python (**1.73x**);
  (32,32) 0.23 vs 0.42 (**1.84x**); (64,64) 0.85 vs 1.61
  (**1.89x**). Modest, as expected — the forward listcomp and the
  Tensor construction + `_accum` remain.
- **C accumulation** (`bench_backward.py`, repeated `_accum` per
  call, same-process A/B): n=512 **142x**, n=4096 **585x**,
  n=16384 **768x** vs the Python `+=` loop (the per-call C time
  is sub-microsecond at epoch sizes, at the timer's resolution).
- **Leaf construction audit** (isolated, per leaf): emb-sized
  (6,144) `leaf(list(array))` 292 us vs `leaf(array)` 34.5 us
  (8.5x); w1-sized (1,024) 54 us vs 1.9 us (28x). The cost is
  `list(array)` materialising one Python float per element and
  then converting back — `array('f', array)` is a C memcpy.
  (First audit attempt understated this: it used a list of
  Python floats, where `list()` is only a pointer copy. The
  bench's `A[...]` values are `array('f')` — the direct A/B
  below is the correct measurement.)
- **Tape-block profile** (`profile_tape_block.py`, 30 steps):
  leaf phase **0.14–0.15 ms/step** (was 0.90 on Day 18, **~6x**);
  total step 5.23–5.90 ms/step (Day 18: 6.38). Forward 2.55–2.88
  ms, backward 2.31–2.62 ms, step 0.23–0.25 ms. Direct A/B of
  the leaf phase alone: with `list()` 0.71–0.76 ms/step,
  without 0.10–0.13 ms/step.
- **Tape vs Tensor, 1-block TinyGPT**
  (`bench_tape_transformer.py`, 2 runs): Tensor 6.11 ms/step,
  tape **5.20 ms/step — ratio 0.85x, 0.89x** (Day 18: 0.88–0.90x).
  First loss 10.3822 and final loss 0.1136 identical on both
  engines, gap 0.0000. **The tape still leads.**
- **MLP benches** (`bench_tape_vs_tensor.py`, 3 runs): shallow
  **0.94–1.07x** (Day 18: 1.00x); deep **2.35–2.52x** (Day 18:
  2.25x) — the leaf fix did not move the deep ratio outside
  noise. The deep step's cost is its fused-linear-ReLU backward
  (see below), not leaves.
- **Deep-MLP tape profile** (`profile_tape_deep_mlp.py`, 200
  steps, 2.74–2.91 ms/step): leaves 0.03 ms (1.0%), forward
  0.10–0.11 ms (3.7%), **`loss.backward()` 2.60–2.76 ms
  (94.8%)**, step 0.01 ms (0.4%). Record census: 8 records
  (2x fused_linear_relu, matmul, add, sub, mul, sum, div).
  One fused layer in isolation (64,16)->(16,16): forward 0.165
  ms + backward **2.44 ms** = 2.60 ms (94.8% of one tape step);
  the composed form (matmul + add + ReLU, with the transpose
  record) is 0.53 + 0.61 ms = 1.14 ms. **The fused op is 2.28x
  slower than the composition** — its backward still runs its
  two matmuls through Python `matmul_rows_into` (row-list
  building + `sum(map(mul, ...))` per dot), while the plain
  matmul op got C grads on Day 14. That is the Day 20 lead.
- **Re-profile, tiny-LM epoch** (`profile_backward.py`):
  forward 2.30s (44.7%), `loss.backward()` **2.21s (42.8%)**,
  clip+step 0.65s (12.5%), full epoch **5.16s** (Day 18: 6.71s).
  `profile_train_step.py`: forward 2.17s (40.7%),
  backward+clip+step 3.16s (59.3%), full epoch **5.33s** (Day
  17: 6.57s). Backward's share fell from 54.8% to 42.8%.
  cProfile on backward only (4.14s under the profiler): the
  mul backward is 0.44s cumulative now (lines 417+429), and
  `_accum` is **0.10s cumulative over 67,887 calls** (was 1.40s
  own on Day 18) — the C accumulation is the epoch win.

### Test results (2026-12-04, Python 3.12.3, local VM)
- `python3 tests/test_day19.py` — **8/8 PASS**:
  `test_c_mul_grads_match`, `test_mul_backward_uses_c_grads`,
  `test_mul_broadcast_keeps_python_path`,
  `test_c_accum_into_matches`, `test_accum_uses_c_path`,
  `test_tape_accum_uses_c_path`,
  `test_leaf_from_array_matches_list`,
  `test_leaf_array_not_aliased`
- Full suite: **147/147 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, Day 17: 11, Day 18: 7, Day 19: 8, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 -> 0.8683,
  val perplexity 1.00** (unchanged)
- `python3 examples/bench_backward.py` — **mul grads 1.7–1.9x;
  accum 142–768x; fused SGD 18–21x; matmul_t fwd+bwd 24–87x**
  (see above)
- `python3 examples/bench_tape_transformer.py` — **tape 0.85–0.89x
  on the 1-block TinyGPT, gap 0.0000** (see above)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow 0.94–1.07x,
  deep 2.35–2.52x** (see above)
- `python3 examples/profile_tape_block.py` — **leaf phase 0.14–0.15
  ms/step** (was 0.90)
- `python3 examples/profile_tape_deep_mlp.py` — **backward 94.8% of
  the tape step; fused layer backward 2.44 ms vs composed 0.61 ms**
  (see above)
- `python3 examples/profile_backward.py` — **epoch 5.16s, backward
  42.8%** (was 6.71s / 54.8%)
- `python3 examples/profile_train_step.py` — **epoch 5.33s** (was 6.57s)
- `python3 examples/audit_tensor_churn.py` — **105,195
  constructions** (unchanged), detach 51 (unchanged)
- `python3 examples/bench_darkcore.py` — **rows ~5.5x, C ~800x**
  vs naive (same ballpark)

### Honest notes
- **Day 18 mislabeled the top sink, and Day 19 corrects it.**
  Day 18's profile said the top sink was `__mul__._bw` (1.80s
  own, 3,216 calls). Every backward closure is literally named
  `_bw`, so the profiler line is the only identifier — and the
  line was mapped to the wrong op. Re-mapping today's lines
  proves it: the 3,216-call sink sits at the `__matmul__._bw`
  definition (the plain `@` backward: SDPA's `weights @ v` and
  the MHA out-projection's `head @ W_out-block`, 8 per window),
  while the mul backward is two closures totalling 0.44s
  cumulative over 6,834 calls. The C mul grads (slice 1) are
  still a real 1.7–1.9x per call, but they were built for a sink
  that was never the top one — their epoch effect is small. The
  epoch win this day is the C accumulation (slice 2): `_accum`
  1.40s -> 0.10s, backward 3.67s -> 2.21s. The README's
  Performance section is corrected with the mislabel named
  plainly, so the mistake is on the record rather than quietly
  edited away.
- The fused linear+ReLU result is the mirror image of the GELU
  story: the fused GELU beat its composition (0.31x) because its
  backward is one analytic formula, while the fused linear+ReLU
  *loses* to its composition (2.28x) because its backward still
  runs two Python matmuls and the composition's matmul uses the
  Day 14 C grads. Fusing only wins when the backward is fused
  too — a forward-only fusion can be a pessimisation.
- The first `profile_tape_block.py` run this day gave a fused
  GELU of 1.449 ms in isolation (vs 0.550 ms on Day 18) — a
  one-off outlier, not a regression: the second run gave 0.492
  ms and a direct 100-rep timing gave 0.52 ms (composed 1.54
  ms, 0.34x), consistent with Day 18. A single GC pause or CPU
  hiccup can dominate one 30-rep section; the numbers reported
  are the reproduced ones.
- The matmul_t C numbers in `bench_backward.py` moved up again
  today (fwd+bwd 24–87x vs Day 17's 11.8–24.6x; fwd-only up to
  189x vs Day 17's 17.7–61.9x) with the Python numbers unchanged
  (1.07/26.99/5.48 ms vs Day 15's 1.08/29.08/4.66 ms) — the C
  side is faster on this VM today, the Python side is not. The
  ratios are reported as measured; the Python-side stability is
  what makes the comparison controlled.
- The deep-MLP tape ratio (2.35–2.52x) is slightly worse than
  Day 18's 2.25x despite the leaf fix, because the fix saves
  ~0.03–0.06 ms/step on a ~2.8 ms step (~1–2%) and the VM noise
  between runs is larger than that. Reported as ranges, not a
  regression claim.

### Bugs fixed during Day 19
1. Example bug (caught before running): the `list()` removal in
   `profile_tape_block.py` left `tape.leaf(vals), shape=(...)`
   with a stray paren — fixed to `tape.leaf(vals, shape=(...))`.
2. Profile-script bug (caught in the first run): the isolated
   fused-vs-composed percentages divided seconds by milliseconds
   (0.1% instead of 94.8%) — fixed to `100 * 1000 * total /
   step_ms`, and the "saves" line now reports the signed
   difference (fused costs +1.460 ms per layer).
3. Audit slip (caught by the direct A/B): the first leaf audit
   used a list of Python floats, where `list()` is only a
   pointer copy, and understated the saving 20x. The bench's
   `A[...]` values are `array('f')` — the direct A/B (0.76 ->
   0.10 ms/step) is the correct measurement, and the audit
   section above records both.

### Push notes
- Push (1/7) took ~25 min to return (the call itself was slow);
  the commit landed on the first attempt — no retry, no duplicate.
- Pushes (2/7) and (6/7) returned in ~8s; (3/7) in ~57s,
  (4/7) in ~97s, (5/7) in ~24s. The slow pushes are the
  connector, not the code — each was verified by its returned SHA.

### Day 20 — next tasks (Month 6 — optimise, profile-guided)
1. C matmul grads for the fused-linear-ReLU backward: the fused
   op's two matmuls still run Python `matmul_rows_into`
   (isolated fused backward 2.44 ms vs composed 0.61 ms) — reuse
   the Day 14 `matmul_grads` / Day 16 `matmul_t_grads` pattern
   (one C call, both grads) + benchmark vs today's numbers.
2. Plain `__matmul__` backward is the epoch's top sink (1.71s
   own, 3,216 calls, Python triple loops): route SDPA's
   `weights @ v` and the MHA out-projection
   `head @ W_out-block` through `matmul_t` (or the C matmul
   grads) + re-profile the epoch.
3. Harden the isolated timings in `profile_tape_block.py` (and
   the new deep-MLP profiler): a warm-up rep or a median over
   repeats, so one GC pause cannot dominate the reported number
   the way the first run's 1.449 ms fused GELU did.
4. Re-profile the tiny-LM epoch after 1–2 and report whether
   backward's share of the epoch moved.
5. Write Day 20 entry in this file. Keep each slice to its own small commit.

## Day 20 — 2026-12-05 — v0.1.0-day20 (Month 6 — C fused grads, C plain matmul, tape leads everywhere)

### Built
- C matmul grads for the fused-linear-ReLU backward
  (`darklearn/darkcore.py`): `Tape.backward`'s
  `OP_FUSED_LINEAR_RELU` branch now takes one
  `matmul_t_grads_c(d, x._data, w._data, batch, in_f, out_f)`
  call for both grads — grad_x = d @ W and grad_w = d.T @ x
  are exactly that kernel's two returns (G @ B, G.T @ A) with
  G = the masked upstream grad, A = x, B = w. No transpose
  buffer, no row-list building. The Python path (two
  `matmul_rows_into` calls + a transpose) stays as the
  fallback when the C core is not built.
- C forward + backward for plain `Tensor.__matmul__`
  (`darklearn/_darkcore.c`, `darklearn/darkcore.py`,
  `darklearn/tensor.py`): new `matmul_fwd` kernel (A @ B,
  double accumulation in k order — the same order as the
  Python loops, so results match them bit-for-bit on the
  probed shapes) with the `matmul_fwd_c` wrapper + export,
  and the backward goes through one `matmul_grads_c` call
  for both grads. `Tensor.__matmul__` uses them when the C
  core is built; the Python triple loops stay as the
  fallback. The two plain-matmul sites from Day 19's profile
  — SDPA's `weights @ v` and the MHA out-projection's
  `head @ W_out-block` — both go through `__matmul__`, so
  both get the C path with no `nn.py` change (spy tests pin
  both sites). A new kernel was needed for the forward: the
  existing tiled `matmul` accumulates in float32 and drifts
  ~1e-3 at n=128, too coarse for a forward the training
  parity checks compare at 1e-5.
- Hardened isolated timings (`examples/profile_tape_block.py`,
  `examples/profile_tape_deep_mlp.py`): the GELU and
  fused-layer isolated timings are now the median of 30 reps
  after 5 warm-up reps (stdlib `statistics.median`), so one
  GC pause cannot dominate the reported number the way the
  first Day 19 run's 1.449 ms fused GELU did.
- `examples/bench_darkcore.py`: the "naive" baseline now
  forces the Python triple loop (`tensor_mod._C_AVAILABLE =
  False` around the measurement, same toggle as
  `bench_backward.py`). Day 20's change made `x @ y` go
  through C, so the old code measured the C kernel as
  "naive" (≈1900 MFLOPS at n=64) and every ratio in the
  table was meaningless. Found by re-running the bench after
  slice 2, fixed the same day.
- `examples/bench_backward.py`: fused-layer section (C grads
  vs Python, toggles `darkcore.C_AVAILABLE`) + plain-matmul
  forward+backward and forward-only sections (same toggle
  pattern as the matmul_t sections).
- README "Performance" section updated to the Day 20 numbers
  (including the train_tiny_lm note below). `__version__`
  bumped to `0.1.0-day20`.
- `tests/test_day20.py`: 7 new tests.

### Measured results (2026-12-05, Python 3.12.3, gcc 13.3, local VM)
- **C fused grads** (`bench_backward.py`, one fused layer,
  forward+backward per call, same-process A/B, two runs):
  (64,16)->(16) **10.9–11.9x**; (8,64)->(16) **23.1–23.7x**
  vs the Python path.
- **C plain matmul** (`bench_backward.py`, same-process A/B):
  forward+backward per call (8,8)@(8,16) **13.9x**, (8,16)@(16,16)
  **27.7x**, (8,16)@(16,384) **70.4x**; forward only 26.8x /
  50.7x / 179.7x.
- **Deep-MLP tape step** (`profile_tape_deep_mlp.py`, 200 steps):
  **0.75 ms/step** (Day 19: 2.74–2.91 ms/step); leaves 0.03 ms
  (4.1%), forward 0.11 ms (15.3%), `loss.backward()` 0.59 ms
  (79.3%), step 0.01 ms. One fused layer in isolation (median
  of 30 after 5 warm-up): forward 0.161 ms + backward **0.575 ms**
  = 0.737 ms vs composed 0.493 + 0.600 = 1.092 ms — the fused
  op is now **0.67x** the composed cost (Day 19: 2.28x *slower*).
  The fused backward alone went 2.44 ms -> 0.575 ms.
- **Tape-block profile** (`profile_tape_block.py`, 30 steps):
  **6.22 ms/step** (Day 19: 5.23–5.90 — same ballpark, VM
  noise); leaves 0.15 ms (2.4%), forward 2.58 ms (41.5%),
  backward 3.25 ms (52.2%), step 0.25 ms. GELU in isolation
  (median): composed 1.489 ms vs fused **0.490 ms (0.33x,
  saves 0.999 ms/step)** — consistent with Day 18/19, no
  outlier this time.
- **Re-profile, tiny-LM epoch** (`profile_backward.py`):
  forward 2.01s (48.8%), `loss.backward()` **1.47s (35.6%)**,
  clip+step 0.64s, full epoch **4.12s** (Day 19: 5.16s).
  `profile_train_step.py`: forward 1.79s (43.3%),
  backward+clip+step 2.35s (56.7%), full epoch **4.14s**
  (Day 19: 5.33s). Backward's share fell from 42.8% to 35.6%.
  cProfile on backward only: the plain `__matmul__._bw` is
  **0.117s cumulative over 3,216 calls** (was 1.71s own on
  Day 19); the new top sink is `_reduce_grad` — **0.537s own
  / 0.622s cumulative over 29,244 calls**. `Tensor.__init__`
  inside backward is 57,102 calls, 0.406s own.
- **Tape vs Tensor, 1-block TinyGPT**
  (`bench_tape_transformer.py`): Tensor 6.06 ms/step, tape
  **5.04 ms/step — ratio 0.83x** (Day 19: 0.85–0.89x).
  First loss 10.3822 and final loss 0.1136 identical on both
  engines, gap 0.0000. **The tape still leads.**
- **MLP benches** (`bench_tape_vs_tensor.py`): shallow
  **0.70x** (tape 0.30 vs Tensor 0.42 ms/step; Day 19:
  0.94–1.07x); deep **0.60x** (tape 0.70 vs Tensor 1.18
  ms/step; Day 19: 2.35–2.52x) — the fused C grads flipped
  the deep ratio from 2.4x slower to 0.60x faster. Both
  0.3624 -> 0.0000 / 1.4102 -> 0.0001, gap 0.0000.
- **Audit** (`audit_tensor_churn.py`): **105,195**
  constructions, detach 51, `_flatten` 504, graph nodes
  45,126 — all unchanged (Day 20 changed no construction
  counts, only the cost of the matmul loops).
- **DarkCore bench** (`bench_darkcore.py`, baseline fixed):
  naive 10.8 MFLOPS (Day 3: ~8.3–8.6 — same ballpark), rows
  4.6–5.1x, C 563x vs naive.

### Test results (2026-12-05, Python 3.12.3, local VM)
- `python3 tests/test_day20.py` — **7/7 PASS**:
  `test_fused_backward_matches_python`,
  `test_fused_backward_uses_c_grads`,
  `test_fused_backward_partial_grads`,
  `test_c_matmul_fwd_matches`, `test_matmul_forward_uses_c`,
  `test_matmul_backward_uses_c_grads`,
  `test_sdpa_mha_use_c_matmul`
- Full suite: **154/154 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, Day 17: 11, Day 18: 7, Day 19: 8, Day 20: 7,
  DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1171 ->
  3.4891 in 8 epochs, val perplexity 1.23** (see Honest notes —
  moved from the recorded 10.1170 -> 0.8683 in 11 epochs, ppl
  1.00; the example still passes all its asserts)
- `python3 examples/bench_backward.py` — **fused layer 10.9–23.7x;
  plain matmul fwd+bwd 13.9–70.4x; fwd only 26.8–179.7x** (see above)
- `python3 examples/bench_tape_transformer.py` — **tape 0.83x
  on the 1-block TinyGPT, gap 0.0000** (see above)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow 0.70x,
  deep 0.60x** (see above)
- `python3 examples/profile_tape_block.py` — **6.22 ms/step;
  fused GELU 0.33x the composed cost (median)** (see above)
- `python3 examples/profile_tape_deep_mlp.py` — **0.75 ms/step;
  fused layer now 0.67x the composed cost** (see above)
- `python3 examples/profile_backward.py` — **epoch 4.12s, backward
  35.6%** (was 5.16s / 42.8%)
- `python3 examples/profile_train_step.py` — **epoch 4.14s** (was 5.33s)
- `python3 examples/audit_tensor_churn.py` — **105,195
  constructions** (unchanged), detach 51 (unchanged)
- `python3 examples/bench_darkcore.py` — **naive 10.8 MFLOPS,
  rows 4.6–5.1x, C 563x** (baseline fixed, see above)

### Honest notes
- **The fused op now beats its composition — the Day 19 lesson
  confirmed in reverse.** Day 19 showed the fused linear+ReLU
  2.28x *slower* than the composed form and concluded "fusing
  only wins when the backward is fused too". Day 20 fused the
  backward (one C call for both grads) and the fused op is now
  0.67x the composed cost. The deep-MLP tape step fell 2.74–2.91
  -> 0.75 ms/step on that one change, and the deep ratio flipped
  from 2.35–2.52x to 0.60x. The tape now leads on all three
  graphs (transformer 0.83x, shallow 0.70x, deep 0.60x) — but the
  Day 17 lesson still stands: the lead belongs to whichever engine
  got optimised most recently, and it is re-measured every day.
- **`train_tiny_lm.py`'s numbers moved, and the move is not from
  this day's change.** Today it trains 10.1171 -> 3.4891 in 8
  epochs (early stopping, best val 0.2076), val perplexity 1.23 —
  vs the recorded 10.1170 -> 0.8683 in 11 epochs, ppl 1.00.
  The example still passes all its own asserts (train loss down
  by more than half, ppl < 5, reloaded model generates
  byte-identically). Before reporting this as a regression I ran
  the training in-process with the C matmul paths on vs off
  (`tensor._C_AVAILABLE` toggles `__matmul__` and `matmul_t`
  together): the two histories are **bit-identical** (same 8
  epochs, same losses to the last digit), and the op-level probe
  shows the new C forward/backward are bit-identical to the
  Python loops on the probed shapes. So Day 20's change cannot
  be the cause — and the pure-Python run gives epoch 8 too, so
  the shift predates Day 20: some earlier pure-Python change
  (Days 14–17: `_accum` ownership, the scalar fast path, shared
  grads, the `__init__` fast path) moved the trajectory by ~1e-6
  in epoch 1, and Adam + early stopping amplified it into a
  different stopping epoch. The recorded Day 10–19 numbers no
  longer reproduce; today's numbers are the measured ones, and
  the A/B probe is the evidence that this day's work is innocent.
  (The probe script lives in /tmp, not committed — it was a
  one-off diagnostic, not a library test.)
- The bench_darkcore baseline is a second instance of the same
  lesson as the Day 17 tape reversal: a change to what an op
  *means* silently changes what a benchmark *measures*. The
  bench's "naive" row was the C kernel for one run before anyone
  noticed — caught because 1947 MFLOPS for a Python loop is
  impossible on its face. The fix (force the Python loops for
  that one row) is in, and the ratios are meaningful again.
- The tape-block step (6.22 ms/step) is slightly above Day 19's
  5.23–5.90 range with no tape change this day that touches the
  block — shared-VM variation, reported as-is, not a regression
  claim. The transformer ratio (0.83x, one run) is in the same
  spirit: one run, not a range.

### Bugs fixed during Day 20
1. Bench bug (found by re-running after slice 2):
   `bench_darkcore.py`'s "naive" row measured `x @ y`, which
   now goes through the C `matmul_fwd` kernel — the baseline
   was the C kernel, not the Python loop. Fixed by forcing the
   Python loops for that row (same toggle as
   `bench_backward.py`); naive is back to ~10.8 MFLOPS and the
   ratios are meaningful again.
2. Test bug: `_fused_grads` compared `out.tolist()` (nested
   rows for a 2-d CoreTensor) against a flat list — flattened
   the output in the helper.
3. Test bug: the zero-size `matmul_fwd` case passed an empty
   array for `b`, which needs 6 elements for a (3, 2) operand —
   `a` is the empty one ((0, 3)), `b` is full.
4. Test-file slip (caught before running): the MHA spy
   assertions counted only the out-projection matmuls and
   missed each head's SDPA `weights @ v` — the expected call
   lists now include both, in forward order and in reverse
   (backward) order.
5. Edit slip (caught by py_compile): an edit joined two lines
   in `bench_backward.py` (`total = sum(sizes)` + the next
   print) — restored the newline before running.

### Day 21 — next tasks (Month 6 — optimise, profile-guided)
1. `_reduce_grad` is the new top sink (0.537s own, 29,244 calls
   per epoch): profile which shapes dominate (same-shape
   pass-through vs the (m,n)+(n,) row reduction, 8,844/epoch)
   and try a C row-reduction or a cheaper same-shape path +
   re-profile the epoch.
2. `Tensor.__init__` inside backward: 57,102 calls (0.406s own)
   — audit which backward closures build the most grad Tensors
   and whether the C grad arrays can be accumulated without a
   Tensor wrapper (the Day 14 `_accum` ownership rule decides
   what is safe).
3. Tape: the transformer block's backward is still 52.2% of the
   tape step (3.25 ms/step) — profile which tape records
   dominate now (matmul 9, layernorm 2, softmax 1, GELU 1) and
   pick the next C kernel for the biggest one.
4. Re-profile the tiny-LM epoch after 1–2 and report whether
   backward's share of the epoch moved.
5. Write Day 21 entry in this file. Keep each slice to its own small commit.

### Day 22 — next tasks (Month 6 — optimise, profile-guided)
1. `narrow._bw` is the new top construction site (6,432 grad
   Tensors/epoch, 53.3% of the backward constructions): its grad
   is a scatter into a zeroed list — try `_from_raw` there
   (the list comp stays, `__init__` goes) + re-audit.
2. Fused tape GELU backward is the biggest remaining Python
   branch in the tape block (0.166 ms in isolation, 4.2% of a
   3.94 ms step): try a C `gelu_grads` kernel (one call, analytic
   derivative from the saved tanh) + re-profile the tape block.
3. Forward is now the majority of the epoch (1.97s of 3.66s):
   profile the forward phase alone (which forward ops dominate
   now that backward is 28.6%) and pick the next target.
4. Re-profile the tiny-LM epoch after 1–2 and report whether
   backward's share of the epoch moved.
5. Write Day 22 entry in this file. Keep each slice to its own small commit.

## Day 21 — 2026-12-06 — v0.1.0-day21 (Month 6 — C row-reduction, _from_raw, tape C mul grads)

### Built
- `examples/profile_reduce_grad.py`: profiles `_reduce_grad`
  by shape case (same-shape / row-reduce / scalar-sum, with
  counts + time per case and the dominant shapes) and
  `Tensor.__init__` inside backward, labelled by op (same
  labelling as `audit_tensor_churn.py`). Same setup as
  `profile_backward.py` (story corpus, seq_len 8, d_model 16,
  2 blocks, batch 8, 51 batches/epoch).
- C row-reduction (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `reduce_rows(g, rows, cols)`
  kernel returning the column sums as bytes — double
  accumulation in row order, the same order as the Python
  loop in `Tensor._reduce_grad`, stored as float32.
  `reduce_rows_c` wrapper + export; `Tensor._reduce_grad`'s
  (m, n) -> (n,) branch uses it when the C core is built
  (the Python double loop stays as the fallback).
- `Tensor._from_raw(data, shape)` in `darklearn/tensor.py`:
  builds a Tensor that takes ownership of a fresh
  `array('f')` — no type dispatch, no copy, no shape
  validation, no fresh no-op lambda per call (a shared
  module-level `_noop_backward` instead). A grad is a leaf
  value, never a graph node (`requires_grad` False,
  `_prev` empty). Used by the C-path backward closures
  (matmul_t / mul / matmul grads — the C arrays are fresh,
  so ownership transfer is safe), the scalar closures (a
  fresh `array('f', ...)` C copy replaces `list(...)`), the
  mul/div Python-fallback grads, the `_accum` copy-on-write
  copy, and the layer_norm / sum / reshape / neg grads.
  The docstring states the contract: never pass a live array
  (e.g. another Tensor's `_data`) — the Tensor would alias it
  and a later in-place accumulation would corrupt the owner.
  The Python-fallback paths keep `Tensor(...)`.
- Tape C paths (`darklearn/darkcore.py`): the `OP_MUL`
  backward reuses `mul_grads_c` when both operands already
  have the output's shape (a broadcast operand keeps the
  Python expansion + reduction), and `_reduce_grad_into`'s
  row case reuses `reduce_rows_c` into a pooled buffer
  (slice assignment = C memcpy; the buffer is fully
  overwritten, so `acquire_dirty` is correct). Both mirror
  the matmul branch: the C arrays are fresh, `_accum`
  copies them, nothing pooled is involved for mul.
- `examples/profile_tape_block.py`: isolated per-op backward
  timing for every remaining Python branch at the block's
  shapes (layernorm / softmax / GELU / gather / transpose /
  tanh / add / mul, plus a matmul control whose grads are
  already C) — median of 30 reps after 5 warm-up, fresh tape
  each, leaves built before the timer like the GELU helper.
- `examples/bench_backward.py`: row-reduce section (C vs
  Python A/B by toggling `tensor._C_AVAILABLE`).
- README "Performance" section updated to the Day 21 numbers.
  `__version__` bumped to `0.1.0-day21`.
- `tests/test_day21.py`: 12 new tests.

### Measured results (2026-12-06, Python 3.12.3, gcc 13.3, local VM)
- **Profile — `_reduce_grad` by case** (29,244 calls/epoch):
  same-shape **20,400 (69.8%, 0.006s)** — free, as designed;
  row-reduce **8,442 (28.9%, 0.339s)** — the whole cost;
  scalar-sum 402 (1.4%, 0.010s). Dominant row-reduce shapes:
  (8, 16) -> (16,) 7,236 calls, (8, 64) -> (64,) 804,
  (8, 384) -> (384,) 402.
- **Profile — `Tensor.__init__` inside backward** (before the
  fixes): **37,035 of 105,093** constructions; matmul_t /
  mul / matmul C-path grads 27,738 (75%), layer_norm /
  softmax 1,608 each.
- **C row-reduction** (isolated, `_reduce_grad` vs the kernel):
  (8, 16) **29.9x**, (8, 64) **80.2x**, (8, 384) **107.5x**.
  Full `(x + b).sum()` op (`bench_backward.py`): 1.10x /
  1.29x / 1.40x — the forward + accumulation dominate the op,
  so the kernel ratio is not the op ratio. In the profiler
  the row-reduce case fell 0.339s -> **0.039s** per epoch.
- **`Tensor._from_raw`** (isolated): **0.42 vs 1.33 us/call**
  (3.2x). Audit after the fix: **69,048** constructions/epoch
  (was 105,195, **-34%**); `Tensor.__init__` inside backward
  **12,060** (was 37,035); the remaining top site is
  `narrow._bw` at 6,432 (53.3%). Detach 51, `_flatten` 504,
  graph nodes 45,126 — all unchanged.
- **Tape per-op backward** (before the C paths, median of 30):
  gelu (8, 64) 0.275 ms, mul (8, 64) 0.254 ms, tanh (8, 64)
  0.214 ms, add (8, 64) 0.140 ms, layernorm (8, 16) 0.069 ms,
  gather 0.058 ms, transpose 0.051 ms, matmul (C grads)
  0.042 ms, softmax (8, 8) 0.035 ms. Each timing includes the
  `(y*y).sum()` loss backward (~0.04 ms), so the incremental
  op cost is ~0.04 ms less than the tabled number.
- **Tape C paths** (`profile_tape_block.py`, 30 steps):
  tape step **3.94 ms/step** (was 4.97 in the same script
  before the change, 6.22 on Day 20); backward **1.13 ms/step
  (28.8%, was 2.19 / 44.0%)**, forward 2.45 ms (62.3%),
  leaves 0.12 ms, step 0.23 ms. Isolated mul backward
  0.254 -> **0.036 ms** (7x). The biggest remaining Python
  branch is now the fused GELU backward at 0.166 ms (4.2%
  of the step) — the Day 22 lead.
- **Tape vs Tensor** (`bench_tape_transformer.py`,
  `bench_tape_vs_tensor.py`, one run each): 1-block TinyGPT
  **0.86x** (tape 3.86 vs Tensor 4.49 ms/step; Day 20: 0.83x),
  shallow MLP **0.87x** (Day 20: 0.70x), deep MLP **0.71x**
  (Day 20: 0.60x). First loss 10.3822 and final loss 0.1136
  identical on both engines, gap 0.0000, on all three graphs.
- **Re-profile, tiny-LM epoch** (`profile_backward.py`):
  forward 1.97s (53.7%), `loss.backward()` **1.05s (28.6%)**,
  clip+step 0.65s, full epoch **3.66s** (Day 20: 4.12s).
  `profile_train_step.py`: forward 1.81s (49.8%),
  backward+clip+step 1.83s (50.2%), full epoch **3.64s**
  (Day 20: 4.14s). **Backward's share fell below forward's
  for the first time** (35.6% -> 28.6%). cProfile on backward
  only: `_reduce_grad` is 0.116s cumulative (was 0.622s);
  `Tensor.__init__` inside backward is 21,006 calls in the
  profiled region (was 57,102 on Day 20 — the profiled
  region counts only the backward-phase constructions).

### Test results (2026-12-06, Python 3.12.3, local VM)
- `python3 tests/test_day21.py` — **12/12 PASS**:
  `test_c_reduce_rows_matches`,
  `test_reduce_grad_uses_c_kernel`,
  `test_reduce_grad_gradcheck`,
  `test_reduce_grad_other_cases_unchanged`,
  `test_from_raw_matches_init`,
  `test_from_raw_c_paths_used`,
  `test_from_raw_grads_parity_and_gradcheck`,
  `test_from_raw_copy_on_write_still_holds`,
  `test_tape_mul_c_matches_python`,
  `test_tape_mul_uses_c_kernel`,
  `test_tape_reduce_rows_uses_c`,
  `test_tape_mul_gradcheck`
- Full suite: **166/166 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, Day 17: 11, Day 18: 7, Day 19: 8, Day 20: 7,
  Day 21: 12, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **trains, checkpoints,
  reloads, generates** (unchanged behaviour; greedy still
  drifts to "the modelmodelmodel..." as on Day 20 — the
  8-token-window model, not a regression)
- `python3 examples/bench_backward.py` — **row-reduce 1.10–1.40x
  full-op, 30–107x isolated; fused SGD 163–778x; accum 142–768x**
  (see above)
- `python3 examples/bench_tape_transformer.py` — **tape 0.86x
  on the 1-block TinyGPT, gap 0.0000** (see above)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow 0.87x,
  deep 0.71x** (see above)
- `python3 examples/profile_tape_block.py` — **3.94 ms/step;
  backward 28.8%; mul backward 0.036 ms** (see above)
- `python3 examples/profile_backward.py` — **epoch 3.66s, backward
  28.6%** (was 4.12s / 35.6%)
- `python3 examples/profile_train_step.py` — **epoch 3.64s** (was 4.14s)
- `python3 examples/profile_reduce_grad.py` — **row-reduce 0.039s
  (was 0.339s); __init__ in backward 12,060** (see above)
- `python3 examples/audit_tensor_churn.py` — **69,048
  constructions** (was 105,195), detach 51 (unchanged)

### Honest notes
- The tape-vs-Tensor ratios moved *up* from Day 20 (0.83x ->
  0.86x, 0.70x -> 0.87x, 0.60x -> 0.71x) on single runs — but
  the Tensor engine also got faster this day (the C
  row-reduction and `_from_raw` are Tensor-engine wins: Tensor
  6.06 -> 4.49 ms/step on the transformer bench), so the lead
  narrows even as both engines speed up. The Day 17 lesson
  stands: the lead belongs to whichever engine got optimised
  most recently, and the ratios are single runs, not ranges.
- The row-reduction kernel's 30–107x is the isolated kernel
  ratio, not a training speedup: the full op is 1.10–1.40x
  because the forward list comp and the accumulation dominate
  it. The epoch effect is the 8,442 calls x ~0.035 ms saved —
  roughly 0.3s of the 0.46s epoch improvement, the rest from
  `_from_raw`.
- The audit and the profile script first disagreed by 3,165
  constructions (69,048 vs 72,213). The gap was real work, not
  a counting bug: the profile run happened *before* the mul/div
  Python-fallback paths were switched to `_from_raw`, and those
  paths build 3,216 grad Tensors per epoch. After the switch
  both harnesses agree (68,997 vs 69,048). The remaining 51 is
  also real: the audit runs the full Trainer epoch, which
  divides the loss by `accum_steps` (one extra `div_scalar`
  node per batch); the profile loop calls `loss.backward()`
  directly. Both numbers are correct for the loop they measure.
- The profile script first missed `narrow._bw` (6,432) and
  `__getitem__._bw` (804) in its backward table: it matched
  frames named exactly `_bw`, but narrow's closures are named
  `_bw1`/`_bw2`. The audit labels by qualname substring, so it
  counted them. Fixed the same day (`startswith("_bw")`) —
  the two breakdowns now agree, and `narrow._bw` is the top
  remaining construction site (Day 22's first task).
- The per-op tape table includes the `(y*y).sum()` loss
  backward in every row (~0.04 ms after the C mul path), so
  the tabled backward times overstate each op's own cost by
  that much. The matmul control row (0.017–0.042 ms) is the
  scale for it.

### Bugs fixed during Day 21
1. Test bug: `test_from_raw_c_paths_used` passed nested lists
   to `_close` (it takes flat lists) — flattened the grads.
2. Test bug: the parity test added `0.5 * a` (2, 3) to a (2, 2)
   matmul_t result — a shape error in the test, not the code.
   The loss is now the matmul_t sum plus a separate `(a * 0.5)`
   sum, so both paths are still exercised.
3. Profile-script bug (found by cross-checking the audit):
   `counted_init` matched only frames named exactly `_bw`,
   missing narrow's `_bw1`/`_bw2` closures (6,432 + 804
   constructions). Fixed to `startswith("_bw")`; the audit
   and the profile script now agree on the breakdown.
4. Measurement slip (caught by the direct A/B): the first
   isolated row-reduction timing ran with `_C_AVAILABLE` True
   on both sides, so the "Python" number was the C kernel.
   Re-ran with the toggle off for the Python side: 29.9x /
   80.2x / 107.5x are the corrected ratios.
5. Push notes: push (1/7) was interrupted by a service restart
   mid-call; the head stayed at Day 20's `a39b1118`, so the
   push had not landed and was safely retried — it then
   succeeded as `bf1b352e` (same pattern as Days 6/12/14/15/
   16/18).

## Day 22 — 2026-12-07 — v0.1.0-day22 (Month 6 — narrow `_from_raw`,
C GELU grads, forward profile)

### Built
- `Tensor.narrow` backward via `_from_raw`
  (`darklearn/tensor.py`): `_bw1` / `_bw2` build the grad
  scatter as a zeroed `array("f", bytes(4 * numel))` directly
  and wrap it with `Tensor._from_raw` — the scatter loops stay,
  only the `Tensor.__init__` call goes. The array is fresh, so
  `_accum` may take ownership of it (Day 14 rule).
- C GELU grads (`darklearn/_darkcore.c` + `darklearn/darkcore.py`):
  new `gelu_grads(g, x, t, n, c, a)` kernel returning the analytic
  derivative `g * (0.5*(1+t) + 0.5*x*(1-t^2)*c*(1+3*a*x^2))` in
  one call — the constants come in from Python (`_GELU_C` /
  `_GELU_A`), so the kernel keeps no copy of them. `gelu_grads_c`
  wrapper + export (also added `gelu_grads_c` to
  `darklearn/__init__.py`; the same edit put the previously
  missing `reduce_rows_c` into `darkcore.__all__`).
  `Tape.backward`'s OP_GELU branch uses it when the C core is
  built — the C array is fresh, so `_accum` copies it and no
  pool buffer is needed (same as the matmul branch). The Python
  loop stays as the fallback.
- `examples/profile_forward.py`: forward-phase profiler
  (per-batch phase timers + cProfile enabled only around
  forward+loss, filtered forward-machinery view), mirroring
  `examples/profile_backward.py`.
- `examples/bench_backward.py`: GELU section (C vs Python A/B by
  toggling `darkcore.C_AVAILABLE`; the loss is `gelu(a).sum()` so
  only the GELU backward differs — see Bugs fixed).
- README "Performance" section updated to the Day 22 numbers.
  `__version__` bumped to `0.1.0-day22`.
- `tests/test_day22.py`: 6 new tests.

### Measured results (2026-12-07, Python 3.12.3, gcc 13.3, local VM)
- **Audit — after the narrow fix:** **62,616** constructions/epoch
  (was 69,048, **-6,432** — exactly the `bw:Tensor.narrow` site,
  gone from the table); detach 51, `_flatten` 504, graph nodes
  45,126 — all unchanged otherwise.
- **C GELU grads** (`bench_backward.py`, forward+backward per call,
  same-process A/B): (8,16) 0.084 vs 0.095 ms Python (**1.13x**);
  (8,64) 0.230 vs 0.355 (**1.55x**); (64,64) 1.746 vs 2.764
  (**1.58x**). The kernel matches the Python formula to 1.6e-08.
  Isolated GELU backward (per-op table): **0.038 ms** (Day 21:
  0.166 ms); fused GELU in isolation 0.347 ms total (forward
  0.286 + backward 0.061) vs composed 1.072 ms — **0.32x**
  (Day 20: 0.33x, Day 18: 0.31x — consistent).
- **Tape-block profile** (`profile_tape_block.py`, 30 steps):
  **4.08 ms/step** (Day 21: 3.94); leaves 0.17 ms (4.2%),
  forward 2.53 ms (62.0%), backward **1.14 ms (28.0%**,
  Day 21: 1.13 / 28.8%), step 0.24 ms. The biggest remaining
  Python branch is now **tanh at 0.106 ms** (2.6% of the step),
  then layernorm 0.070, mul 0.064; gelu 0.038.
- **Forward profile** (`profile_forward.py`, one epoch,
  3.63s): forward + loss **2.04s (56.0%**, Day 21: 1.97s /
  53.7%), `loss.backward()` 0.96s (26.3%), clip+step 0.64s
  (17.7%). cProfile on forward only (3.296s under the
  profiler): top own-time sink is **`_broadcast_add` —
  0.554s over 16,029 calls**, the (m, n) + (n,) bias-add
  expansion; then `Tensor.__init__` 0.442s own over 47,889
  forward constructions (76% of the epoch's total) and
  `__add__` 0.320s own over 13,215 calls. `GELU.forward`
  0.585s cumulative over 804 calls (its tanh is a Python
  loop); `narrow` 0.388s cumulative over 6,432 calls;
  `layer_norm` 0.296s cumulative over 1,608 calls.
  TransformerBlock.forward is 2.483s cumulative over 804
  calls; MultiHeadAttention.forward 1.111s; Linear.forward
  0.863s over 4,422 calls.
- **Re-profile, tiny-LM epoch** (`profile_backward.py`):
  forward 2.16s (54.5%), `loss.backward()` **1.10s (27.7%)**,
  clip+step 0.70s, full epoch **3.96s** (Day 21: 3.66s).
  `profile_train_step.py`: forward 2.12s (54.7%),
  backward+clip+step 1.76s (45.3%), full epoch **3.88s**
  (Day 21: 3.64s). cProfile on backward only: the top sink is
  now the scalar-mul `_bw` (**0.191s own, 4,020 calls** — the
  `[float(gv) * s for gv in ...]` list comp); `Tensor.__init__`
  inside backward is **14,574** calls (was 21,006 — exactly
  the 6,432 narrow grads slice 1 removed); `narrow._bw2`
  is 0.172s cumulative over 6,432 calls (the scatter loops
  remain); `softmax._bw` 0.170s and `layer_norm._bw` 0.159s
  over 1,608 calls each.
- **Tape vs Tensor, 1-block TinyGPT**
  (`bench_tape_transformer.py`, 3 runs): Tensor 8.30 /
  6.40 / 6.35 ms/step, tape 4.68 / 5.55 / 5.90 ms/step —
  ratios **0.56x, 0.87x, 0.93x** (Day 21: 0.86x, one run).
  First loss 10.3822 and final loss 0.1136 identical on both
  engines, gap 0.0000, 28 records/step. **MLP benches**
  (`bench_tape_vs_tensor.py`, one run each): shallow **0.92x**
  (tape 0.41 vs Tensor 0.44 ms/step; Day 21: 0.87x), deep
  **0.80x** (tape 0.94 vs Tensor 1.18 ms/step; Day 21: 0.71x).
  Both 0.3624 -> 0.0000 / 1.4102 -> 0.0001, gap 0.0000.

### Test results (2026-12-07, Python 3.12.3, local VM)
- `python3 tests/test_day22.py` — **6/6 PASS**:
  `test_narrow_backward_uses_from_raw`,
  `test_narrow_grads_parity_and_gradcheck`,
  `test_narrow_fanout_no_aliasing`, `test_c_gelu_grads_matches`,
  `test_gelu_backward_uses_c_kernel`,
  `test_c_gelu_grads_gradcheck`
- Full suite: **172/172 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, Day 17: 11, Day 18: 7, Day 19: 8, Day 20: 7,
  Day 21: 12, Day 22: 6, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1171 ->
  3.4891 in 8 epochs, val perplexity 1.23** (same as Day 20)
- `python3 examples/bench_backward.py` — **GELU fwd+bwd
  1.13–1.58x; fused layer 9.6–16.1x; plain matmul fwd+bwd
  26.8–87.6x; mul 1.75–1.79x; accum 170–787x; row-reduce
  1.23–1.53x full-op** (see above)
- `python3 examples/bench_tape_transformer.py` — **tape
  0.56x / 0.87x / 0.93x on the 1-block TinyGPT, gap 0.0000**
  (see above)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow 0.92x,
  deep 0.80x** (see above)
- `python3 examples/profile_tape_block.py` — **4.08 ms/step;
  backward 28.0%; GELU backward 0.038 ms; biggest branch now
  tanh 0.106 ms** (see above)
- `python3 examples/profile_forward.py` — **epoch 3.63s,
  forward 56.0%; top sink `_broadcast_add` 0.554s** (see above)
- `python3 examples/profile_backward.py` — **epoch 3.96s,
  backward 27.7%** (was 3.66s / 28.6%)
- `python3 examples/profile_train_step.py` — **epoch 3.88s**
  (was 3.64s)
- `python3 examples/audit_tensor_churn.py` — **62,616
  constructions** (was 69,048), detach 51 (unchanged)

### Honest notes
- The first transformer-bench run gave **0.56x** — a
  Tensor-side outlier (8.30 ms/step vs 6.35–6.40 on the two
  repeats), not a GELU win: the repeats give 0.87x / 0.93x,
  in line with Day 21's 0.86x. The C GELU grads did not move
  the transformer ratio outside noise, consistent with the
  tape-block profile (step 3.94 -> 4.08 ms/step, backward flat
  at 1.13 -> 1.14 ms/step). One ~0.13 ms saving is inside the
  step timer's run-to-run variation. The range is reported,
  not the cherry-picked 0.56x.
- The epoch is slower in absolute terms than Day 21 (3.96s
  vs 3.66s) while the VM is slower today across every bench
  (tape step 3.94 -> 4.08, Tensor transformer 4.49 ->
  6.35–6.40 ms/step). Do not quote 3.96s as a regression — the
  split is the controlled comparison (forward 53.7% -> 54.5%,
  backward 28.6% -> 27.7%), and it is flat.
- The GELU bench's 1.13–1.58x is the forward+backward op
  ratio, not the backward ratio: the forward's Python tanh
  loop dominates the op. The backward-only win is the isolated
  0.166 -> 0.038 ms. A C GELU forward (or C tanh) is the
  Day 23 lead for the forward side.
- The two GELU backward numbers (0.038 ms per-op table vs
  0.061 ms GELU section) are different harnesses: the per-op
  table's backward includes the `(y*y).sum()` loss backward,
  the GELU section times the op alone. Both are down ~4x from
  Day 21's 0.166 ms; neither is quoted as the backward alone.

### Bugs fixed during Day 22
1. Test-file slip (caught before running): the
   `if __name__ == "__main__"` block in `test_day22.py` sat
   before the slice-2 test defs, so the names were not defined
   when it ran — moved to the end of the file.
2. Test bug: my first narrow parity test multiplied a (2, 2)
   narrow by a (3, 1) narrow — not a valid broadcast (the row
   broadcast needs a 1-d operand) — rewrote with two valid
   narrows and hand-computed grads.
3. Bench-design fix (caught before running): the first GELU
   bench draft used `(a.gelu() * a.gelu()).sum()`, whose mul
   backward also switches with `C_AVAILABLE` — the loss is now
   `a.gelu().sum()`, whose sum backward has no C kernel, so
   only the GELU backward differs between the two sides.

### Push notes
- Push (1/5) was interrupted by a service restart mid-call;
  the head stayed at Day 21's `d448cafc`, so the push had not
  landed and was safely retried — it then succeeded as
  `0ba6b283` (same pattern as Days 6/12/14/15/16/18/21).
- Push (3/5) took ~20 min to return (the call itself was slow);
  the commit landed on the first attempt — no retry, no duplicate.

### Day 23 — next tasks (Month 6 — optimise, profile-guided)
1. Forward's top sink is `_broadcast_add` (0.554s own, 16,029
   calls — the (m, n) + (n,) bias-add expansion): try a C
   broadcast-add kernel (or a fused add-bias) + re-profile the
   forward phase.
2. `GELU.forward` is 0.585s cumulative (its tanh is a Python
   loop): try a C tanh or a fused GELU forward (same shape as
   the tape's fused GELU) + re-profile.
3. `__getitem__._bw2` is the same shape as narrow (804 calls,
   scatter into a zeroed list via `Tensor.__init__`): same
   `_from_raw` treatment + re-audit.
4. Backward's top sink is now the scalar-mul `_bw` (0.191s own,
   4,020 calls — the `[float(gv) * s for gv in ...]` list comp):
   try a C scalar-mul grad kernel + re-profile the backward phase.
5. Re-profile the tiny-LM epoch after 1–2 and report whether
   forward's share of the epoch moved.
6. Write Day 23 entry in this file. Keep each slice to its own small commit.

## Day 23 — 2026-12-08 — v0.1.0-day23 (Month 6 — C broadcast-add, fused Tensor GELU, getitem _from_raw, C scalar grads — and the tape's lead is gone again)

### Built
- C broadcast-op kernel (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `broadcast_op(a, b, rows, cols, op)`
  returning `out[i] = a[i] OP b[i % cols]` in one call — op 0=add,
  1=sub, 2=mul, double arithmetic stored as float32. `rows=1`,
  `cols=n` is the same-shape case; `rows=m`, `cols=n` is the
  (m, n) + (n,) bias-add case. `broadcast_op_c` wrapper + export.
  `Tensor.__add__` / `__sub__` use it for same-shape and for the
  bias-add case (their backward never needs the expanded lists —
  it reduces the grad only — so skipping `_broadcast_add` is
  safe); `__mul__` uses it for same-shape only (the broadcast
  mul backward reads the expanded lists, and a bench may toggle
  `_C_AVAILABLE` off between forward and backward, so the C
  forward must not drop what the fallback needs). Division is
  deliberately not an op: Python float division by zero raises
  ZeroDivisionError, C would return inf.
- Fused `Tensor.gelu()` (`darklearn/tensor.py`): one graph node
  instead of the seven composed ops, exact-tanh GELU
  (`0.5*x*(1+tanh(c*(x+a*x^3)))`). C forward via new `gelu_fwd`
  kernel (returns out and the saved tanh in one call; needs
  libm — `scripts/build_c.py` now links `-lm`); backward is the
  analytic derivative from the saved `t` and the live input —
  the Day 22 `gelu_grads` C kernel when built, the Python loop
  otherwise. The saved `t` is always an `array('f')` in both
  paths, so a bench toggling `_C_AVAILABLE` between forward and
  backward still works. `gelu_fwd_c` wrapper + export.
  `nn.GELU.forward` is `x.gelu()` now.
- `Tensor.__getitem__` backward via `_from_raw`
  (`darklearn/tensor.py`): `_bw1` / `_bw2` build the grad scatter
  as a zeroed `array('f')` directly and wrap it with
  `Tensor._from_raw` — the same treatment narrow got on Day 22.
- C scalar grads (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `scalar_grad(g, s, n, op)` kernel
  returning `g*s` (op 0) or `g/s` (op 1) in one call.
  `scalar_grad_c` wrapper + export; `__mul__`'s `mul_scalar`
  backward and `__truediv__`'s `div_scalar` backward use it.
  Dividing by a zero scalar keeps the Python path on purpose
  (the forward raises ZeroDivisionError before backward ever
  runs; the kernel would return inf).
- `examples/bench_backward.py`: broadcast-add (forward only),
  fused Tensor GELU, and scalar-mul sections (same-process A/B
  by toggling `tensor._C_AVAILABLE`).
- Audit baselines in `examples/audit_tensor_churn.py` updated to
  the Day 23 numbers; README "Performance" section updated to
  the Day 23 numbers (including the flipped tape verdict — see
  Honest notes). `__version__` bumped to `0.1.0-day23`.
- `tests/test_day23.py`: 13 new tests.

### Measured results (2026-12-08, Python 3.12.3, gcc 13.3, local VM)
- **C broadcast-add** (`bench_backward.py`, forward only,
  same-process A/B): (8,16) **8.28x**, (8,64) **12.39x**,
  (8,384) **30.81x** vs the Python expansion list + zip comp.
- **Fused Tensor GELU** (`bench_backward.py`, forward+backward
  per call, same-process A/B): (8,16) **3.22x**, (8,64)
  **5.33x**, (64,64) **6.09x** vs the Python loops. Matches the
  composed GELU to 3e-8.
- **C scalar grads** (`bench_backward.py`, forward+backward per
  call, same-process A/B): (8,64) **1.88x**, (32,32) **1.42x**,
  (64,64) **1.48x**. Modest, as expected — the forward list comp
  and the Tensor construction remain.
- **Audit** (`audit_tensor_churn.py`): **54,576**
  constructions/epoch (was 62,616, **-8,040, -12.8%**), detach
  51, `_flatten` 504, graph nodes **39,498** (was 45,126 —
  the fused GELU removed 5,628 nodes: 804 calls x 7 ops).
  `op:gelu` 804 appears; `mul_scalar` fell 4,020 -> 1,608
  (GELU's `0.5 * x` is gone); `bw:Tensor.__getitem__` is gone
  from the table. The top remaining backward construction site
  is `bw:Tensor.softmax` (1,608).
- **Re-profile, tiny-LM epoch** (`profile_forward.py`):
  forward **1.00s (42.4%**, Day 22: 2.04s / 56.0%),
  `loss.backward()` **0.71s (30.3%)**, clip+step 0.65s
  (27.3%), full epoch **2.36s** (Day 22: 3.63s).
  `profile_backward.py`: forward 1.00s (42.8%), backward
  **0.70s (29.9%)**, clip+step 0.64s, full epoch **2.34s**
  (Day 22: 3.96s). `profile_train_step.py`: forward 1.01s
  (40.9%), backward+clip+step 1.46s (59.1%), full epoch
  **2.46s** (Day 22: 3.88s). **Forward fell below half the
  epoch for the first time.** `_broadcast_add` is gone from
  the forward top 18 (was 0.554s own); `__add__` is 0.040s
  own now. cProfile on backward only: the top sink is now
  the same-shape `__mul__._bw` (0.168s cumulative, 2,010
  calls); the scalar-mul `_bw` is 0.048s cumulative over
  804 calls (was 0.191s own over 4,020 — the GELU
  composition no longer uses it).
- **Tape-block profile** (`profile_tape_block.py`, 30 steps):
  **3.98 ms/step** (Day 22: 4.08); leaves 0.16 ms (3.9%),
  forward 2.50 ms (62.7%), backward **1.09 ms (27.5%**,
  Day 22: 1.14 / 28.0%), step 0.23 ms. Fused GELU in
  isolation (median): composed 1.067 ms vs fused **0.254 ms
  (0.24x)** — forward 0.217 + backward 0.037 ms.
- **Tape vs Tensor, 1-block TinyGPT**
  (`bench_tape_transformer.py`, 3 runs): Tensor 2.42
  ms/step (run 1), tape 3.96 ms/step — ratios **1.39x,
  1.55x, 1.64x** (Day 22: 0.56–0.93x). **MLP benches**
  (`bench_tape_vs_tensor.py`, 3 runs): shallow **1.28–1.35x**
  (Day 22: 0.92x), deep **0.97–1.29x** (Day 22: 0.80x).
  First loss 10.3822 and final loss 0.1136 identical on
  both engines, gap 0.0000, on all three graphs.
  **The tape is slower again on the transformer and the
  shallow MLP, ~parity on the deep one.**
- **Row-reduce re-measured** (`profile_reduce_grad.py`):
  8,442 calls, **0.091s** per epoch (Day 21: 0.039s) —
  same call count, so this is shared-VM variation, not a
  regression; the kernel is unchanged. `Tensor.__init__`
  inside backward is 3,216 calls in the profiled region.

### Test results (2026-12-08, Python 3.12.3, local VM)
- `python3 tests/test_day23.py` — **13/13 PASS**:
  `test_c_broadcast_op_matches`,
  `test_broadcast_add_forward_and_grads`,
  `test_broadcast_add_uses_c_kernel`,
  `test_broadcast_add_python_path_parity`,
  `test_tensor_gelu_forward_matches_composed`,
  `test_tensor_gelu_grads`, `test_tensor_gelu_uses_c_kernel`,
  `test_nn_gelu_uses_tensor_gelu`,
  `test_getitem_backward_uses_from_raw`,
  `test_getitem_grads_parity_and_gradcheck`,
  `test_c_scalar_grad_matches`,
  `test_scalar_grad_backward_uses_c_kernel`,
  `test_scalar_grads_parity_and_gradcheck`
- Full suite: **185/185 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, Day 17: 11, Day 18: 7, Day 19: 8, Day 20: 7,
  Day 21: 12, Day 22: 6, Day 23: 13, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **trains, checkpoints,
  reloads, generates** (unchanged behaviour; greedy still
  drifts to "the modelmodelmodel..." as on Day 20 — the
  8-token-window model, not a regression)
- `python3 examples/trainer_lite.py` — **loss 0.2364 -> 0.0008** (unchanged)
- `python3 examples/train_val_split.py` — **train and val loss
  both decreased** (unchanged)
- `python3 examples/train_bpe.py` — **vocab 320** (unchanged)
- `python3 examples/embed_sentence.py` — **21 tokens -> (21, 16)** (unchanged)
- `python3 examples/bench_backward.py` — **broadcast-add
  8.3–30.8x; fused Tensor GELU 3.2–6.1x; scalar-mul 1.4–1.9x**
  (see above)
- `python3 examples/bench_tape_transformer.py` — **tape
  1.39–1.64x slower on the 1-block TinyGPT, gap 0.0000** (see above)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow
  1.28–1.35x, deep 0.97–1.29x** (see above)
- `python3 examples/profile_tape_block.py` — **3.98 ms/step;
  fused GELU 0.24x the composed cost** (see above)
- `python3 examples/profile_forward.py` — **epoch 2.36s,
  forward 42.4%** (was 3.63s / 56.0%)
- `python3 examples/profile_backward.py` — **epoch 2.34s,
  backward 29.9%** (was 3.96s / 27.7%)
- `python3 examples/profile_train_step.py` — **epoch 2.46s**
  (was 3.88s)
- `python3 examples/profile_reduce_grad.py` — **row-reduce
  0.091s (Day 21: 0.039s — VM variation, same call count);
  __init__ in backward 3,216** (see above)
- `python3 examples/audit_tensor_churn.py` — **54,576
  constructions** (was 62,616), detach 51 (unchanged)

### Honest notes
- **The tape's lead is gone again — the Day 17 lesson, in
  reverse.** Days 18–22 reported the tape leading (0.83–0.93x
  on the transformer) and framed it as an engine advantage.
  Day 23's four slices are all Tensor-engine wins — the C
  broadcast-add, the fused GELU, the getitem `_from_raw`,
  the C scalar grads — and the Tensor engine is ~2.6x faster
  on the transformer bench than on Day 22 (2.42 vs 6.35–6.40
  ms/step) while the tape barely moved (3.96 vs 4.68–5.90
  ms/step across Day 22's runs). The tape is now slower on
  the transformer (1.39–1.64x) and the shallow MLP
  (1.28–1.35x), ~parity on the deep one (0.97–1.29x). The
  lead belongs to whichever engine got optimised most
  recently — the numbers are re-measured every day rather
  than assumed, and the README carries the flipped ratios.
- The epoch halved again (3.96s -> 2.36s) but do not quote it
  as one speedup: the four slices each attacked a different
  forward/backward cost, and the absolute times move with
  the shared VM. The controlled numbers are the per-op A/B
  ratios and the phase split (forward 56.0% -> 42.4%).
- The row-reduce 0.039s -> 0.091s move is reported as
  measured, not hidden: the kernel did not change this day
  and the call count is identical (8,442), so it is VM
  variation. The same caution applies to the epoch
  absolute (2.36s vs 2.34s vs 2.46s across the three profile
  scripts — different harnesses, same direction).
- The fused GELU's pure-Python win is real even without C:
  one node instead of seven removes 5,628 graph nodes per
  epoch from the audit — that is a construction win, not a
  kernel win, and it shows up with the C core unbuilt too.
  (Not re-measured unbuilt this day; the claim is the node
  count, not a time.)

### Bugs fixed during Day 23
1. Test bug: `gradcheck` takes `(func, tensor)` — my first
   broadcast-add gradcheck passed them in the other order.
   Fixed the call.
2. Test bug: the broadcast-add gradcheck input was built
   without `requires_grad=True`, so its `.grad` was None
   after backward. Fixed by passing `requires_grad=True`
   (same fix as the Day 15 gradcheck tests).
3. Bench-design fix (caught before running): the first GELU
   bench draft reused the tape-GELU loss shape; the Tensor
   section now uses `a.gelu().sum()` with the
   `tensor._C_AVAILABLE` toggle, so only the Tensor GELU
   differs between the two sides.
4. Push notes: push (1/6) was interrupted by a service
   restart mid-call; the head stayed at Day 22's `9f0ca319`,
   so the push had not landed and was safely retried — it
   then succeeded as `80e97060` (same pattern as Days
   6/12/14/15/16/18/21/22). Push (4/6) was interrupted the
   same way; the head stayed at `f7482df6` and the retry
   landed as `ce047595`. Push (2/6) took ~113 min to return
   (the call itself was slow); the commit landed on the
   first attempt — no retry, no duplicate.

### Day 24 — next tasks (Month 6 — optimise, profile-guided)
1. `softmax._bw` is the new top backward construction site
   (1,608 calls/epoch): its grad is built via `Tensor(...)`
   — try the `_from_raw` treatment there (same shape as
   narrow/getitem) + re-audit.
2. `gather_rows._bw` is the same shape (402 calls): same
   `_from_raw` treatment + re-audit.
3. The same-shape `__mul__._bw` is the new top backward sink
   (0.168s cumulative, 2,010 calls): profile which mul sites
   dominate and whether the C `mul_grads` path already covers
   them (the broadcast cases keep the Python path).
4. Tape: the transformer block's forward is now 62.7% of the
   tape step (2.50 ms/step) — profile which tape forward ops
   dominate (matmul 9, layernorm 2, GELU 1) and pick the next
   C kernel for the biggest one.
5. Re-profile the tiny-LM epoch after 1–2 and report whether
   forward's share of the epoch moved.
6. Write Day 24 entry in this file. Keep each slice to its own small commit.

### Day 25 — next tasks (Month 6 — optimise, profile-guided)
1. Forward's top own-time sink is now `layer_norm` (0.400s own,
   1,608 calls — the Python mean/var loops): try a C layer_norm
   forward (or a C mean/var) + re-profile the forward phase.
2. `softmax._bw` is the #2 backward sink (0.200s cumulative,
   1,608 calls — the Jacobian Python loops; only the construction
   went on Day 24): try a C softmax-grad kernel + re-profile the
   backward phase.
3. `narrow._bw2` is the top backward sink (0.214s cumulative,
   6,432 calls — the scatter loops remain): try a C scatter for
   the narrow grad + re-profile.
4. Tape: the biggest remaining Python forward branch is the fused
   GELU forward (0.204 ms) and the biggest backward branch is
   tanh (0.143 ms) — try a C tanh forward / C tape GELU forward
   (reuse `gelu_fwd_c`) + re-profile the tape block.
5. Re-profile the tiny-LM epoch after 1–2 and report whether
   forward's share of the epoch moved.
6. Write Day 25 entry in this file. Keep each slice to its own small commit.

## Day 24 — 2026-12-09 — v0.1.0-day24 (Month 6 — softmax/gather _from_raw, C broadcast mul grads, C tape elementwise forward)

### Built
- `Tensor.softmax._bw` via `_from_raw` (`darklearn/tensor.py`):
  the Jacobian loops stay, but the grad list is converted with
  `array("f", g_flat)` and wrapped with `Tensor._from_raw`
  instead of going through `Tensor.__init__` — the same
  treatment narrow (Day 22) and getitem (Day 23) got. The array
  is fresh, so `_accum` may take ownership of it (Day 14 rule).
- `Tensor.gather_rows._bw` via `_from_raw`
  (`darklearn/tensor.py`): the grad scatter is built as a zeroed
  `array("f", bytes(4 * numel))` directly (the `+=` scatter loops
  stay) and wrapped with `Tensor._from_raw`.
- C broadcast mul grads (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `mul_grads_broadcast(g, a, b,
  rows, cols)` kernel returning `(G * B, column sums of G * A)`
  in one call — grad_b accumulates in double in row order per
  column and is stored as float32 once at the end (the same
  rounding as the Python reduce loop, which sums Python floats
  and converts once; rounding per row would have drifted from
  it). `mul_grads_broadcast_c` wrapper + export (also added to
  `darklearn/__init__.py`). `Tensor.__mul__._bw` uses it for
  the (m, n) * (n,) broadcast — the LayerNorm gamma case. The
  reversed (n,) * (m, n) orientation keeps the Python path.
  `examples/profile_backward.py` gains a `mul_sites()` section
  that counts `__mul__` calls by shape case over one epoch
  (same-shape / broadcast / reversed / scalar).
- C tape elementwise forward (`darklearn/darkcore.py`): new
  `_elementwise_c(a, b, op)` helper — same-shape, scalar
  (cols=1), (m, n) OP (n,), and the reversed orientation with
  swapped operands for the commutative ops, all via the Day 23
  `broadcast_op_c` kernel. `CoreTensor.__add__` / `__mul__` /
  `__sub__` use it; div keeps the Python path (no div op in
  the kernel) and the reversed row-minus-matrix sub does too.
  Safe because the tape backward recomputes its expansions
  from the live operand arrays (`_expand_into`) — unlike
  `Tensor.__mul__`, whose Python-fallback backward reads the
  forward's expanded lists. `broadcast_op_c`'s docstring now
  states the general kernel contract instead of the Tensor-only
  one.
- `examples/bench_backward.py`: broadcast-mul section (C vs
  Python A/B by toggling `tensor._C_AVAILABLE`).
- Audit baselines in `examples/audit_tensor_churn.py` updated to
  the Day 24 numbers; README "Performance" section updated to
  the Day 24 numbers (including the tape ratios — see Honest
  notes). `__version__` bumped to `0.1.0-day24`.
- `tests/test_day24.py`: 9 new tests.

### Measured results (2026-12-09, Python 3.12.3, gcc 13.3, local VM)
- **Audit** (`audit_tensor_churn.py`): **50,958**
  constructions/epoch (was 54,576, **-3,618, -6.6%**), detach
  51, `_flatten` 504, graph nodes 39,498 — unchanged.
  After slices 1–2 alone it was 52,566 (-2,010, exactly the
  softmax + gather_rows backward sites, both gone from the
  table); the broadcast mul kernel removed a further 1,608 —
  the row-reduce `Tensor(...)` constructions its Python path
  built (`direct:Tensor._reduce_grad` fell 8,844 -> 7,236).
  The top remaining backward construction site is
  `bw:Tensor.log` / `bw:Tensor.exp` / `bw:Tensor.cat` (402
  each); `layer_norm._bw` builds its grad the same list-comp
  way but is not labelled as a separate site in the audit.
- **Mul sites** (`profile_backward.py`, one epoch): broadcast
  (m,n)*(n,) **1,608**, scalar 1,608, same-shape 402 — the
  broadcast was the only mul case the C kernels did not cover,
  and it was the whole of the backward sink (the audit's
  op:mul 2,010 = 1,608 broadcast + 402 same-shape).
- **C broadcast mul grads** (`bench_backward.py`,
  forward+backward per call, same-process A/B): (8,16) **1.70x**,
  (8,64) **2.07x**, (8,384) **2.10x** vs the Python list comps
  + row reduction. Modest per call — the forward list comp and
  the Tensor construction remain — but it removes the whole
  backward sink (see below).
- **Re-profile, tiny-LM epoch** (`profile_backward.py`):
  forward 1.51s (48.3%), `loss.backward()` **0.72s (23.1%)**,
  clip+step 0.89s, full epoch **3.13s** (Day 23: 2.36s).
  `profile_forward.py`: forward 1.45s (46.7%), backward
  **0.75s (24.1%)**, clip+step 0.91s, full epoch **3.10s**
  (Day 23: 2.36s). `profile_train_step.py`: forward 1.15s
  (38.7%), backward+clip+step 1.82s (61.3%), full epoch
  **2.97s** (Day 23: 2.46s). Backward's share fell 30.3% ->
  24.1%; the mul `_bw` fell out of the backward top 18
  entirely (was 0.229s cumulative over 2,010 calls). The new
  top sink is `narrow._bw2` — **0.214s cumulative over 6,432
  calls** (the scatter loops remain) — then `softmax._bw`
  0.200s (the Jacobian loops; only the construction went).
  Forward's top own-time sink is now `layer_norm` — **0.400s
  own over 1,608 calls** (the Python mean/var loops).
- **Tape-block profile** (`profile_tape_block.py`, 30 steps):
  **3.36 ms/step** (Day 23: 3.98, this morning before slice
  4: 5.51); leaves 0.17 ms (4.9%), forward **1.44 ms/step
  (42.9%**, was 3.50 / 63.6%), backward **1.45 ms/step
  (43.0%)**, step 0.31 ms. Backward is now the bigger phase.
  Per-op forward: add 0.170 -> **0.024 ms (7.1x)**, mul 0.176
  -> **0.024 ms (7.3x)**. The biggest remaining Python
  forward branch is the fused GELU forward (0.204 ms) and
  the biggest backward branch is still tanh (0.143 ms).
- **Tape vs Tensor, 1-block TinyGPT**
  (`bench_tape_transformer.py`, 3 runs): Tensor 3.10–3.20
  ms/step, tape 3.23–3.26 ms/step — ratios **1.02x, 1.04x,
  1.05x** (Day 23: 1.39–1.64x). First loss 10.3822 and final
  loss 0.1136 identical on both engines, gap 0.0000.
  **MLP benches** (`bench_tape_vs_tensor.py`): shallow
  **1.21x** (tape 0.29 vs Tensor 0.24 ms/step; Day 23:
  1.28–1.35x), deep **1.22–1.29x** (tape 0.84 vs Tensor
  0.66–0.69 ms/step; Day 23: 0.97–1.29x). Both 0.3624 ->
  0.0000 / 1.4102 -> 0.0001, gap 0.0000. **The tape is ~at
  parity on the transformer now, still slower on both MLPs.**

### Test results (2026-12-09, Python 3.12.3, local VM)
- `python3 tests/test_day24.py` — **9/9 PASS**:
  `test_softmax_backward_uses_from_raw`,
  `test_softmax_grads_parity_and_gradcheck`,
  `test_gather_rows_backward_uses_from_raw`,
  `test_gather_rows_grads_parity_and_gradcheck`,
  `test_c_mul_grads_broadcast_matches`,
  `test_mul_broadcast_backward_uses_c_kernel`,
  `test_mul_broadcast_grads_parity_and_gradcheck`,
  `test_tape_elementwise_forward_uses_c`,
  `test_tape_elementwise_forward_parity_and_gradcheck`
- Full suite: **194/194 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, Day 17: 11, Day 18: 7, Day 19: 8, Day 20: 7,
  Day 21: 12, Day 22: 6, Day 23: 13, Day 24: 9, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **trains, checkpoints,
  reloads, generates** (unchanged behaviour; greedy still
  drifts to "the model predict predict predict..." as on Day 20
  — the 8-token-window model, not a regression)
- `python3 examples/bench_backward.py` — **broadcast mul
  1.70–2.10x** (see above)
- `python3 examples/bench_tape_transformer.py` — **tape
  1.02–1.05x on the 1-block TinyGPT, gap 0.0000** (see above)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow 1.21x,
  deep 1.22–1.29x** (see above)
- `python3 examples/profile_tape_block.py` — **3.36 ms/step;
  forward 42.9%, backward 43.0%; add/mul forward ~7x** (see above)
- `python3 examples/profile_forward.py` — **epoch 3.10s,
  forward 46.7%, backward 24.1%** (was 2.36s / 42.4% / 30.3%)
- `python3 examples/profile_backward.py` — **epoch 3.13s,
  backward 23.1%** (was 2.36s / 29.9%)
- `python3 examples/profile_train_step.py` — **epoch 2.97s**
  (was 2.46s)
- `python3 examples/audit_tensor_churn.py` — **50,958
  constructions** (was 54,576), detach 51 (unchanged)

### Honest notes
- The epoch is slower in absolute terms than Day 23 (3.10s vs
  2.36s) while the VM is slower today across every bench — the
  split is the controlled comparison (backward 30.3% ->
  24.1%), and it moved the right way. Forward's share rose
  (42.4% -> 46.7%) because backward fell faster, not because
  forward got slower — the forward absolute grew with the VM,
  the backward absolute barely did (0.70s -> 0.75s).
- The transformer ratio improved from 1.39–1.64x to 1.02–1.05x
  on the C tape elementwise forward, but the Tensor engine's
  absolute step time also moved (2.42 -> 3.10–3.20 ms/step) on
  the slower VM — the ratio is the comparison, and it is three
  runs, not one. The tape is at parity on the transformer, not
  ahead of it: 1.02x is still slower, and the MLPs (1.21x,
  1.22–1.29x) did not move outside their Day 23 ranges — the
  elementwise forward is a transformer-block win (7 adds + 2
  muls per block step), not a general tape win.
- The audit number moved twice during the day (52,566 after
  slices 1–2, 50,958 at the end) and both are recorded: the
  extra 1,608 is the row-reduce `Tensor(...)` constructions
  the broadcast mul kernel removed — the kernel returns the
  (n,) grad directly, so `_reduce_grad` is the free
  same-shape pass-through on both sides instead of building
  a reduced Tensor. The README carries the final number with
  the split-out attribution.
- The tape-block step (3.36 ms/step) is below both Day 23's
  3.98 and this morning's 5.51 — the 5.51 was the slow-VM
  baseline for the same day, so the honest per-op claim is
  the isolated add/mul forward (~7x each), not the step
  ratio. The forward phase (3.50 -> 1.44 ms/step) is the
  step-level number, measured by the same script before and
  after slice 4 on the same day.

### Bugs fixed during Day 24
1. Test bug: `test_gather_rows_grads_parity_and_gradcheck`
   gathered rows [0, 2] from a (2, 3) reshape (only 2 rows) —
   IndexError. Fixed to [1, 0, 1] (still exercises a repeated
   row).
2. Test bug: my first `mul_grads_broadcast` hand case gave `b`
   one element for cols=3 — the kernel needs `cols` elements.
   Fixed the case (b = [5, 5, 5], gb = [2, 3, 4]).
3. Test bug (caught before running): the tape spy test's
   hand-computed `b.grad` was [3.0, 5.0] — it missed the -2
   per column from the `- b` term. The code was right; the
   expectation is now [1.0, 3.0] with the arithmetic shown.
4. C bug (caught by reading the Python reduce loop before
   testing): the first `mul_grads_broadcast` draft rounded
   grad_b to float32 after every row. The Python path sums
   Python floats and converts once, so the kernel now
   accumulates grad_b in double per column and stores once
   at the end — the same rounding as the Python loop and as
   `reduce_rows_c`.

## Day 25 — 2026-12-10 — v0.1.0-day25 (Month 6 — C layer_norm forward, C softmax grads, C narrow scatter, C tape tanh / GELU forward, bit-identity fixes)

### Built
- C `layer_norm` forward (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `layer_norm_fwd(x, rows, cols,
  eps)` kernel returning (out, x_hat, inv_std) bytes;
  `layer_norm_fwd_c` wrapper + export.
  `Tensor.layer_norm` forward uses it when `_C_AVAILABLE`;
  the backward is unchanged (it reads the saved x_hat /
  inv_std). The 1-d case is rows=1. Forward bit-identical to
  the Python loops; grads bit-identical too (after the fix
  below — the saved values are float32 in both paths).
- C softmax grads (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `softmax_grads(g, s, rows,
  cols, dim)` kernel; `softmax_grads_c` wrapper + export.
  `Tensor.softmax._bw` uses it (dim 1 row-wise, 0
  column-wise; 1-d is rows=1, cols=numel, dim=1). Grads
  bit-identical on both dims (after the fix below).
- C narrow scatter (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `narrow_grad(g, rows, cols,
  dim, start, length)` kernel; `narrow_grad_c` wrapper +
  export. `Tensor.narrow._bw1` / `_bw2` use it (1-d is
  rows=1, cols=numel, dim=1). A plain copy, so grads are
  bit-identical to the Python scatter.
- C tape tanh forward + C tape GELU forward
  (`darklearn/_darkcore.c` + `darklearn/darkcore.py`): new
  `tanh_fwd(x, n)` kernel; `tanh_fwd_c` wrapper + export.
  `CoreTensor.tanh()` forward uses it; `CoreTensor.gelu()`
  forward reuses the Day 23 `gelu_fwd_c` kernel (the same
  kernel `Tensor.gelu` uses). Both backwards unchanged.
  Values and grads bit-identical to the Python paths.
- Bit-identity fixes (found by the probe, see Honest notes):
  the saved `layer_norm` x_hat / inv_std are now float32 in
  BOTH paths (the Python path kept them as doubles); the
  `mul_grads_broadcast` kernel now rounds each grad_b product
  to float32 before the double sum (matching the Python path,
  which rounds the products when it stores them in an
  `array('f')` and only then sums them in `_reduce_grad`);
  `Tensor.softmax._bw`'s dot and `Tensor.layer_norm`'s
  mean/var now use plain `+=` loops, not `sum()` — CPython
  3.12's `sum()` is Neumaier-compensated and differs from a
  naive add by 1 ulp (see Bugs fixed, items 4–6).
- `examples/bench_backward.py`: `_time_layer_norm` (forward
  only), `_time_softmax` (forward+backward), `_time_narrow`
  (forward+backward) helpers + sections.
- README "Performance" section updated to the Day 25 numbers
  (epoch paragraph, four new kernel bullets, tape-ratios
  paragraph — the pre-fix numbers in it were corrected to
  the final numbers after the fixes below, and the two
  rounding claims that turned out wrong were corrected too).
  `__version__` bumped to `0.1.0-day25`; the four new
  wrappers added to the imports and `__all__` in
  `darklearn/__init__.py`.
- `tests/test_day25.py`: 13 new tests (9 for the four slices
  + 4 bit-identity pins — see Test results).

### Measured results (2026-12-10, Python 3.12.3, gcc 13.3, local VM)
- **C layer_norm forward** (`bench_backward.py`, forward
  only, same-process A/B): (8,16) **6.10x**, (8,64)
  **17.62x**, (8,384) **55.40x** vs the Python loops. The
  (8,384) C time bounces 0.020–0.071 ms across runs while
  the Python side is steady at ~1.1–1.5 ms, so that ratio is
  **18–55x depending on the run** — the kernel is near the
  timer floor at that size; report the range, not one
  number. (An earlier isolated run gave 8.21x / 25.31x /
  20.60x.)
- **C softmax grads** (`bench_backward.py`, forward+backward
  per call): (8,16) **1.46x**, (8,64) **1.61x**, (8,384)
  **1.73x** — the forward's Python loops dominate the op, so
  the backward-only win is bigger than the op ratio.
- **C narrow scatter** (`bench_backward.py`, forward+backward
  per call): (8,16) **1.29x**, (8,64) **1.61x**, (8,384)
  **1.85x** — modest, because the forward list comp and the
  Tensor construction remain. In the profiler `narrow._bw2`
  fell 0.214s -> **0.034s** cumulative over 6,432 calls.
- **Re-profile, tiny-LM epoch** (`profile_forward.py`):
  forward **0.90s (44.8%)**, `loss.backward()` **0.46s
  (23.2%)**, clip+step 0.64s, full epoch **2.00s** (Day 24:
  3.10s — but the VM was slow on Day 24, so the shares are
  the controlled comparison: forward 46.7% -> 44.8%,
  backward 24.1% -> 23.2%).
  `profile_backward.py`: forward 0.95s (45.6%), backward
  0.47s (22.6%), clip+step 0.66s, full epoch **2.08s** (Day
  24: 3.13s). `profile_train_step.py`: forward 0.89s
  (38.1%), backward+clip+step 1.44s (61.9%), full epoch
  **2.33s** (Day 24: 2.97s). `layer_norm` is gone from the
  forward top 18 (was 0.400s own); the new top backward sink
  is `layer_norm._bw` — **0.165s cumulative over 1,608
  calls** (the Python mean_dy / mean_dy_xh loops) — then
  `matmul_t._bw` 0.129s / 6,030, `__add__._bw` 0.091s /
  11,607, `__getitem__._bw2` 0.062s / 804, `__sub__` scalar
  `_bw` 0.052s / 804, `__matmul__._bw` 0.036s / 3,216,
  `narrow._bw2` 0.034s / 6,432, `exp._bw` 0.029s / 402.
  `softmax._bw` is gone from the backward top 18 entirely.
  Forward filtered view: `narrow` 0.331s cumulative / 6,432
  calls; `softmax` forward 0.165s cumulative (0.078s own) /
  1,608 calls; `matmul_t` 0.160s cumulative.
- **Audit** (`audit_tensor_churn.py`): **50,958**
  constructions (unchanged — the four slices changed loop
  costs, not construction counts), detach 51, `_flatten`
  504, graph nodes 39,498. `BASELINE_INIT` left unchanged.
- **_reduce_grad reconciliation**
  (`profile_reduce_grad.py`): same-shape **18,792** calls,
  row-reduce **6,834**, scalar-sum **402**, total **26,028**
  — 3,216 fewer than Day 21's 29,244 (20,400 same-shape +
  8,442 row-reduce + 402 scalar). The fused GELU (Day 23)
  removed 3,216 same-shape calls (the composed GELU's add +
  mul, 2 grads each x 804 calls); the broadcast mul kernel
  (Day 24) moved 1,608 grad_b reductions from row-reduce to
  the same-shape pass-through. Net: same-shape 20,400 ->
  18,792, row-reduce 8,442 -> 6,834. (Day 24's own profile
  run showing 8,442 row-reduce calls was measured before its
  slice 3 landed that day — mid-day ordering; Day 24's own
  audit already showed 7,236 constructions for that site =
  6,834 + 402. Today's profile and audit agree.) Day 25
  changed no `_reduce_grad` counts.
- **Tape-block profile** (`profile_tape_block.py`, 30 steps):
  **2.51 ms/step** (Day 24: 3.36); leaves 0.16 ms, forward
  **0.99 ms/step** (was 1.44), backward **1.13 ms/step**
  (was 1.45), step 0.24 ms/step. Fused GELU in isolation:
  forward **0.026 ms** (was 0.217 on Day 23), backward
  0.037 ms, fused/composed **0.14x** (was 0.24x). Per-op
  table (fwd / bwd ms): tanh 0.027 / **0.108** (still the
  biggest backward branch, 4.3% of the step); layernorm
  0.074 / 0.046; gelu 0.026 / 0.037; mul 0.022 / 0.035; add
  0.022 / 0.034; gather 0.027 / 0.033; transpose 0.026 /
  0.026; softmax 0.041 / 0.022; matmul 0.013 / 0.017.
- **Tape vs Tensor** (`bench_tape_transformer.py` /
  `bench_tape_vs_tensor.py`, 3 runs each): transformer
  **1.18–1.34x** (Day 24: 1.02–1.05x — the tape is slower
  again; the Tensor engine gained more today because its
  layer_norm forward, softmax grads and narrow scatter are
  all in the transformer's hot path); shallow MLP
  **0.99–1.13x**; deep MLP **1.19–1.20x**. First loss
  10.3822 -> final 0.1136 identical on both engines, gap
  0.0000, all three graphs.
- `bench_darkcore.py`: rows ~4.98x, C ~700x vs naive at
  n=128. `bench_dataloader.py`: seq 16 batch 8
  shuffled+batch_fn 179,253 windows/s; batch 32 plain
  300,456.

### Test results (2026-12-10, Python 3.12.3, local VM)
- `python3 tests/test_day25.py` — **13/13 PASS**:
  `test_c_layer_norm_fwd_matches`,
  `test_layer_norm_forward_uses_c_kernel`,
  `test_c_softmax_grads_matches`,
  `test_softmax_backward_uses_c_kernel`,
  `test_c_narrow_grad_matches`,
  `test_narrow_backward_uses_c_kernel`,
  `test_c_tanh_fwd_matches`,
  `test_tape_tanh_forward_uses_c`,
  `test_tape_gelu_forward_uses_c`,
  `test_mul_grads_broadcast_bit_identical`,
  `test_layer_norm_c_python_bit_identical`,
  `test_softmax_grads_bit_identical`,
  `test_layer_norm_bit_identical_adversarial`
- Full suite: **207/207 PASS** (194 + 13 new), no failures
  in any test file. `python3 -m py_compile` passes on all
  of darklearn/tests/examples/scripts.
- `examples/train_mlp.py` — loss **0.3624 -> 0.0000**.
  `examples/tiny_gpt.py` — loss 11.2851 -> 0.0001
  (unchanged). `examples/generate_text.py` — greedy
  reproduces "the model learns to predict the next token".
  `examples/train_tiny_lm.py` — **10.1170 -> 0.4000 in 12
  epochs, val perplexity 1.00 after restore** (see Honest
  notes — the move is explained and the paths are now
  bit-identical). `examples/train_tiny_lm_long.py` OK.
  `examples/trainer_lite.py` — 0.2364 -> 0.0008.
  `examples/train_val_split.py` OK. `examples/train_bpe.py`
  — vocab 320. `examples/embed_sentence.py` OK.

### Honest notes
- The tape ratio flipped back (1.02–1.05x -> 1.18–1.34x)
  because the Tensor engine gained more today: its
  layer_norm forward, softmax grads and narrow scatter are
  all in the transformer's hot path. The lead flips whenever
  the other engine gets optimised most recently (the Day 19
  lesson, still true) — the tape is slower again, not ahead.
- The `train_tiny_lm.py` move (Days 20–24: 10.1171 ->
  3.4891 in 8 epochs, ppl 1.23; today: 10.1170 -> 0.4000 in
  12 epochs, ppl 1.00) is now fully explained — and fixed.
  A probe that runs the example twice in one process (C
  paths on, then off) first showed the C-off run exploding
  at epoch 15 (train 7.4056) and failing the example's
  assert, while C-on stopped at epoch 11 (train 0.4188).
  Bisecting step by step (first differing step: 36 of 42;
  first differing graph node, in `backward()` execution
  order: the mask-add's grad, written by `softmax._bw`)
  found three separate 1-ulp C-vs-Python rounding
  differences, each fixed and pinned by an exact-equality
  test (see Bugs fixed 4–6). After the fixes the probe
  shows **bit-identical histories**: all 42 steps identical
  (loss + every param grad), and the full runs agree on
  every training line (12 epochs, best=0.0003, train
  10.1170 -> 0.4000, ppl 1.00, val_perplexity
  1.000250047857813) — the probe's `identical histories?`
  still prints False only because it also compares the
  wall-clock "trained in" line (6.3s C vs 63.3s Python; the
  C core is ~10x faster on this example). The C-on
  trajectory itself moved once during the fixes (11 epochs
  / 0.4188 -> 12 epochs / 0.4000 after the mul fix) — that
  is the same Adam + early-stopping chaos, not a bug: a 1
  ulp change is enough to flip the stopping epoch, which is
  why bit-identity across the toggle is the standard, not
  "close".
- The (8,384) layer_norm ratio (18–55x across runs) is a
  timer-floor artefact: the C time bounces 0.020–0.071 ms
  while Python is steady at ~1.1–1.5 ms. Report the range,
  not a single number.
- The audit count did not move (50,958) — the four slices
  changed loop costs, not construction counts. The
  `_reduce_grad` reconciliation above is the accounting for
  the 3,216-call drop since Day 21.
- /tmp was wiped between turns again (the probe files
  vanished mid-day, exactly the AGENTS.md lesson); the
  probes were recreated under `~/workspace/`
  (`day25_probe.py`, `day25_probe4.py`, `day25_bench.txt`)
  so they survive. They are one-off probes, not committed.

### Bugs fixed during Day 25
1. C bug (same class as Day 17's `matmul_t` bug — count the
   `O`s against the object args): `softmax_grads` used
   `"OOOnnl"` (3 O's, 2 objects) -> fixed to `"OOnnl"`.
2. C bug (same class): `narrow_grad` used `"OOnnlnn"` (2
   O's, 1 object) -> fixed to `"Onnlnn"`. Both were caught
   by running the code, not by review; the C core was
   rebuilt cleanly after each fix.
3. Test bug: the constant-row `inv_std` expectation (~316)
   needed tol=1e-3, not 1e-5, because float32 rounding at
   that magnitude is ~3e-5.
4. C-vs-Python rounding (probe finding 1): the C
   `layer_norm_fwd` kernel stores the saved x_hat / inv_std
   as float32, but the Python forward kept them as doubles
   — a ~1e-7 difference that flipped the tiny-LM trajectory
   (C-on 11 epochs / 0.4188 vs C-off exploding at epoch 15
   / 7.4056). The saved values are now float32 in both
   paths, so the op is bit-identical across the toggle
   (pinned by `test_layer_norm_c_python_bit_identical` and
   `test_layer_norm_bit_identical_adversarial`).
5. C-vs-Python rounding (probe finding 2, a Day 24 claim
   corrected): the `mul_grads_broadcast` kernel summed the
   double grad_b products and stored once — Day 24's comment
   said that matched the Python loop, but the Python path
   rounds each product to float32 when it stores the product
   list in an `array('f')` and only then sums it in
   `_reduce_grad`, so the two differed by ~1 ulp on the
   LayerNorm gamma grads (params 9, 11, 25 in the one-step
   probe). The kernel now rounds each product to float32
   before the double sum (pinned by
   `test_mul_grads_broadcast_bit_identical`, which compares
   against the Python path's exact computation and asserts
   exact equality across the toggle).
6. C-vs-Python rounding (probe finding 3, the subtlest):
   CPython 3.12's `sum()` uses Neumaier compensated
   summation, which differs from a naive sequential add by 1
   ulp on some inputs — verified directly (the step-36
   softmax row: `sum()` -0.01583155058378715 vs loop
   -0.015831550583787154) — and the catastrophic
   cancellation in `s*(g-dot)` (g and dot agree to ~11
   digits on a peaked softmax row) amplifies that 1 ulp
   into a ~6e-6 relative grad difference. The C kernels add
   naively, so `Tensor.softmax._bw`'s dot and
   `Tensor.layer_norm`'s mean/var now use plain `+=` loops,
   not `sum()` — naive on every Python version (3.11's
   `sum()` was naive, 3.12's is not), so the paths stay
   bit-identical wherever the library runs. Pinned by
   `test_softmax_grads_bit_identical` (the real step-36
   rows, hardcoded) and the layer_norm adversarial test.
   The other `sum()` calls in the engine (`Tensor.sum`,
   `mean`, `softmax` forward, `log_softmax`,
   `layer_norm._bw`, `clip_grad_norm_`) have no C kernel on
   the other side, so they keep `sum()` — the mismatch only
   matters where a C kernel must match the Python path.
7. Test bug (mine): the mul-grads parity test used unrounded
   double operands (the real path uses float32 operands) and
   the wrong module alias (`tm` — the file imports it as
   `tensor_mod`). Fixed both.
8. Probe bug (mine): the history probe compared the
   "trained in Xs" wall-clock line, so it reported False
   even with identical training histories. The training
   lines are compared separately now (every training line
   appears twice — once per run).

### Day 26 — next tasks (Month 6 — optimise, profile-guided)
1. `layer_norm._bw` is the new top backward sink (0.165s
   cumulative, 1,608 calls — the Python mean_dy /
   mean_dy_xh loops): try a C layer_norm grad kernel +
   re-profile the backward phase.
2. `matmul_t._bw` is 0.129s cumulative over 6,030 calls
   (the grad loops are already C — look at the per-call
   overhead: the `_from_raw` / `_accum` around the kernel)
   + re-profile.
3. `softmax` forward Python loops (0.078s own, 1,608
   calls): try a C softmax forward + re-profile the forward
   phase.
4. Tape: tanh backward is still the biggest Python branch
   (0.108 ms, 4.3% of the step): try a C tanh grad kernel +
   re-profile the tape block.
5. Re-profile the tiny-LM epoch after 1–3 and report
   whether forward's / backward's share moved.
6. Write Day 26 entry in this file. Keep each slice to its
   own small commit.

## Day 26 — 2026-12-11 — v0.1.0-day26 (Month 6 — C layer_norm grads, fused matmul_t grads, C softmax forward, C tape tanh grads)

### Built
- C `layer_norm` grads (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `layer_norm_grads(g, x_hat,
  inv_std, rows, cols)` kernel returning
  `dx = inv * (dy - mean(dy) - x_hat * mean(dy*x_hat))` per row
  in one call — both means accumulated in double in element
  order, the per-element formula in double, stored as float32.
  `layer_norm_grads_c` wrapper + export;
  `Tensor.layer_norm._bw` uses it when the C core is built.
  The Python path's two `sum()` calls became plain `+=` loops
  (the Day 25 fix, applied here because the backward now has a
  C kernel to match — it kept `sum()` only because it had none
  until today). The saved x_hat / inv_std are float32 in both
  paths since Day 25, so the op is bit-identical across the
  toggle. The Python loops stay as the fallback.
- Fused `matmul_t` grads (`darklearn/_darkcore.c`): the
  `matmul_t_grads` kernel used to compute the two grads in two
  strided passes (grad_a read B strided by k; grad_b read G
  strided by n — at the epoch's dominant head shape
  (8, 16) @ (384, 16).T that is 49k strided reads for grad_b
  alone). It now accumulates both grads in one fused i, j, k2
  pass over double buffers (one read of G per (i, j), both
  operands row-sequential, G hoisted out of the inner loop);
  the per-element summation order is unchanged (grad_a terms
  in j ascending, grad_b terms in i ascending), so the double
  sums are identical term by term and the results are
  bit-identical to the two-pass kernel. Zero-size shapes
  return empty grads (the accumulator mallocs guard them).
  `matmul_t_grads_c`'s docstring records the change; the
  Python loops in `matmul_t._bw` stay as the fallback.
- C softmax forward (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `softmax_fwd(x, rows, cols,
  dim)` kernel returning `exp(x_i - m) / sum_j exp(x_j - m)`
  per slice — max-subtracted, the exps held in a double
  scratch buffer (one slice at a time) so each exp() is
  computed once, the total accumulated in double in slice
  order with plain sequential adds, the division in double,
  stored as float32. `softmax_fwd_c` wrapper + export;
  `Tensor.softmax` forward uses it when `_C_AVAILABLE`. The
  Python path's `total = sum(exps)` became a plain loop (the
  Day 25 fix, same reason as layer_norm above — the forward
  kept `sum()` only because it had no C kernel until today).
  The backward reads the live output, so it works unchanged
  on either path. Zero-size inputs return empty bytes (a
  `rows > 0 && cols > 0` guard — the slice-max read would
  otherwise go out of bounds).
- C tape tanh grads (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py`): new `tanh_grads(g, out, n)` kernel
  returning `g * (1 - out^2)` in one call, computed in double
  and stored as float32. `tanh_grads_c` wrapper + export;
  `Tape.backward`'s OP_TANH branch uses it when the C core is
  built — the C array is fresh, so `_accum` copies it (same as
  the matmul / GELU branches), no pool buffer is needed. The
  Python loop stays as the fallback.
- `examples/bench_backward.py`: LayerNorm forward+backward and
  softmax forward-only sections (same-process A/B by toggling
  `tensor._C_AVAILABLE`); the softmax fwd+bwd docstring now
  notes both halves are C.
- README "Performance" section updated to the Day 26 numbers
  (epoch paragraph, four new kernel bullets, tape-ratios
  paragraph). `__version__` bumped to `0.1.0-day26`; the four
  new wrappers added to the imports and `__all__` in
  `darklearn/__init__.py`.
- `tests/test_day26.py`: 14 new tests.

### Measured results (2026-12-11, Python 3.12.3, gcc 13.3, local VM)
- **C layer_norm grads** (`bench_backward.py`,
  forward+backward per call, same-process A/B): (8,16)
  **3.58x**, (8,64) **5.93x**, (8,384) **7.69x** vs the Python
  loops — the forward is the Day 25 C kernel on both sides, so
  this is the backward ratio. Grads bit-identical on all
  probed shapes. LayerNorm forward-only re-measured at
  6.80x / 17.02x / 55.68x (Day 25: 6.10x / 17.62x / 18–55x —
  the (8,384) ratio is at the timer floor, as Day 25 noted).
- **Fused matmul_t grads** (probe
  `~/workspace/day26_probe_matmul_t.py`, per call): kernel
  (8,16)@(16,16) 0.0052 -> **0.0029 ms (1.8x)**;
  (8,16)@(384,16) 0.1133 -> **0.0394 ms (2.9x)**;
  (8,64)@(16,64) 0.0155 -> **0.0073 ms (2.1x)**. Full `_bw`
  0.0064 -> 0.0041, 0.1128 -> 0.0417, 0.0164 -> 0.0086 ms.
  `bench_backward.py` matmul_t forward+backward per call:
  **21.95x / 78.17x / 94.79x** (Day 17: 11.75x / 24.11x /
  24.63x; Day 19: 24–87x) vs the Python loops. In the
  profiler `matmul_t._bw` fell 0.129s -> **0.083s**
  cumulative over 6,030 calls per epoch (the kernel itself
  0.037s own).
- **C softmax forward** (`bench_backward.py`, same-process
  A/B): forward only (8,16) **4.71x**, (8,64) **8.34x**,
  (8,384) **11.57x** vs the Python loops; forward+backward
  per call **2.60x / 4.78x / 5.80x** (Day 25: 1.46–1.73x
  for the grads alone — the forward is C now too). Forward
  values bit-identical on both dims, including a peaked row.
- **C tape tanh grads** (`profile_tape_block.py`, per-op
  table): tanh backward **0.035 ms** (Day 25: 0.108 ms,
  ~3x); the fused GELU is 0.16x the composed cost in
  isolation (Day 25: 0.14x — same ballpark).
- **Re-profile, tiny-LM epoch** (`profile_forward.py`):
  forward **0.84s (46.1%)**, `loss.backward()` **0.33s
  (18.3%)**, clip+step 0.65s (35.7%), full epoch **1.83s**
  (Day 25: 2.00s). `profile_backward.py`: forward 0.89s
  (47.3%), backward **0.33s (17.7%)**, clip+step 0.66s,
  full epoch **1.88s** (Day 25: 2.08s).
  `profile_train_step.py`: forward 0.80s (39.8%),
  backward+clip+step 1.21s (60.2%), full epoch **2.01s**
  (Day 25: 2.33s). Backward's share fell 23.2% -> 18.3%.
  cProfile on backward only: the top sink is now
  `_reduce_grad` — **0.147s cumulative over 26,028 calls**
  — then `__add__._bw` 0.132s / 11,607, `matmul_t._bw`
  0.083s / 6,030, `narrow._bw2` 0.062s / 804.
  `layer_norm._bw` and `softmax._bw` are gone from the
  backward top 18 entirely. Forward's top sink is now
  `narrow` — **0.376s cumulative over 6,432 calls** (the
  forward list comp). `Tensor.__init__` inside backward is
  8,544 calls in the profiled region.
- **Tape-block profile** (`profile_tape_block.py`, 30 steps):
  **2.26 ms/step** (Day 25: 2.51); leaves 0.12 ms (5.4%),
  forward **0.89 ms/step (39.5%)**, backward **1.01 ms/step
  (45.0%)**, step 0.23 ms. The per-op backward table is now
  flat: layernorm 0.045 ms (2.0% of the step), gelu 0.037,
  tanh 0.035, mul 0.034, add 0.033, gather 0.032,
  transpose 0.026, softmax 0.022, matmul 0.017 — no single
  branch dominates any more.
- **Tape vs Tensor, 1-block TinyGPT**
  (`bench_tape_transformer.py`, 3 runs): Tensor 1.80
  ms/step, tape 2.53 ms/step — ratios **1.25x, 1.41x,
  1.65x** (Day 25: 1.18–1.34x). **MLP benches**
  (`bench_tape_vs_tensor.py`, one run each): shallow
  **1.11x** (tape 0.23 vs Tensor 0.20 ms/step; Day 25:
  0.99–1.13x), deep **1.16x** (tape 0.63 vs Tensor 0.54
  ms/step; Day 25: 1.19–1.20x). First loss 10.3822 and
  final loss 0.1136 identical on both engines, gap
  **0.0000**, on all three graphs. **The tape is slower
  again on all three graphs.**
- **Audit** (`audit_tensor_churn.py`): **50,958**
  constructions (unchanged — Day 26 changed loop costs,
  not construction counts), detach 51, `_flatten` 504,
  graph nodes 39,498. `profile_reduce_grad.py`:
  same-shape 18,792, row-reduce 6,834 (0.032s), scalar-sum
  402, total 26,028 — unchanged from Day 25.
- **Tape backward** (`bench_backward.py`): (32,32) 0.73 ms
  vs the 4.83 ms Day 13 baseline (**6.62x**). Fused SGD
  re-measured at 18.7x / 20.8x (same ballpark).

### Test results (2026-12-11, Python 3.12.3, local VM)
- `python3 tests/test_day26.py` — **14/14 PASS**:
  `test_c_layer_norm_grads_matches`,
  `test_layer_norm_backward_uses_c_kernel`,
  `test_layer_norm_grads_bit_identical`,
  `test_layer_norm_gradcheck`,
  `test_c_softmax_fwd_matches`,
  `test_softmax_forward_uses_c_kernel`,
  `test_softmax_fwd_bit_identical`,
  `test_softmax_fwd_gradcheck`,
  `test_c_tanh_grads_matches`,
  `test_tape_tanh_backward_uses_c_kernel`,
  `test_tape_tanh_grads_bit_identical`,
  `test_tape_tanh_gradcheck`,
  `test_matmul_t_grads_fused_bit_identical`,
  `test_matmul_t_grads_fused_zero_size`
- Full suite: **221/221 PASS** (Day 1: 7, Day 2: 7, Day 4: 7,
  Day 5: 4, Day 6: 7, Day 7: 7, Day 8: 11, Day 9: 8, Day 10: 8,
  Day 11: 4, Day 12: 9, Day 13: 3, Day 14: 6, Day 15: 12,
  Day 16: 13, Day 17: 11, Day 18: 7, Day 19: 8, Day 20: 7,
  Day 21: 12, Day 22: 6, Day 23: 13, Day 24: 9, Day 25: 13,
  Day 26: 14, DarkCore: 8)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 ->
  0.4000 in 12 epochs, val perplexity 1.00** (identical to Day 25)
- `python3 examples/bench_backward.py` — **layer_norm fwd+bwd
  3.58–7.69x; softmax fwd only 4.71–11.57x, fwd+bwd 2.60–5.80x;
  matmul_t fwd+bwd 21.95–94.79x; tape backward 6.62x vs Day 13
  baseline** (see above)
- `python3 examples/bench_tape_transformer.py` — **tape
  1.25–1.65x on the 1-block TinyGPT, gap 0.0000** (see above)
- `python3 examples/bench_tape_vs_tensor.py` — **shallow 1.11x,
  deep 1.16x** (see above)
- `python3 examples/profile_tape_block.py` — **2.26 ms/step;
  tanh backward 0.035 ms; per-op table flat** (see above)
- `python3 examples/profile_forward.py` — **epoch 1.83s,
  forward 46.1%, backward 18.3%** (was 2.00s / 44.8% / 23.2%)
- `python3 examples/profile_backward.py` — **epoch 1.88s,
  backward 17.7%** (was 2.08s / 22.6%)
- `python3 examples/profile_train_step.py` — **epoch 2.01s**
  (was 2.33s)
- `python3 examples/profile_reduce_grad.py` — **26,028 calls,
  row-reduce 0.032s** (unchanged counts)
- `python3 examples/audit_tensor_churn.py` — **50,958
  constructions** (unchanged), detach 51 (unchanged)

### Honest notes
- **Slice 2's finding is that the wrapper was innocent.**
  The Day 25 plan said to look at the `_from_raw` / `_accum`
  overhead around the `matmul_t` kernel. The probe measured
  it: the wrapper is ~1 us per call (0.0008–0.0013 ms) while
  the kernel is 81–100% of the `_bw` call — so there was
  nothing to shave in the wrapper. The real cost was the
  kernel's strided reads (grad_b read G with a 384-float
  stride at the head shape), and the fused one-pass kernel is
  the fix (2.9x at that shape). The probe file is kept at
  `~/workspace/day26_probe_matmul_t.py` (one-off, not
  committed) so the measurement can be re-run.
- **The tape is slower again on all three graphs — the Day 17
  lesson, still true.** The Tensor engine gained more today
  (its C layer_norm grads, C softmax forward and the fused
  `matmul_t` grads are all in the transformer's hot path; its
  step is 1.80 ms/step, was 2.42 on Day 23) while the tape's
  one remaining named branch (tanh backward) only saved
  ~0.07 ms/step. The tape's per-op backward table is now flat
  — the biggest branch is 2.0% of the step — so single-op C
  kernels are exhausted as a tape lever; the next tape win
  would need fewer records per block or a fused forward, not
  another kernel. The README carries the flipped ratios.
- **Clip+step is now the biggest phase after forward.**
  0.65s (35.7% of the epoch) vs backward's 0.33s (18.3%) —
  backward has been squeezed below the optimizer step. The
  epoch is 1.83s and the split is forward 46.1% / backward
  18.3% / clip+step 35.7%. That is the Day 27 lead, not a
  Day 26 claim.
- **`train_tiny_lm.py` is bit-identical to Day 25** (12 epochs,
  train 10.1170 -> 0.4000, ppl 1.00, same checkpoint meta) —
  the four new C paths and the two `sum()` -> plain-loop
  changes did not move the trajectory at all. That is the
  bit-identity standard (Day 25) doing its job across the
  toggle: the C-on run trains exactly the run the Python
  path would train.
- The (8,384) layer_norm forward ratio (55.68x) is at the
  timer floor, as Day 25 noted (18–55x across runs) — report
  the range, not one number. The same caution applies to the
  epoch absolutes (1.83s vs 1.88s vs 2.01s across the three
  profile scripts — different harnesses, same direction).

### Bugs fixed during Day 26
1. Test bug: the `layer_norm_grads` reference used unrounded
   double operands (the kernel reads float32 buffers) and
   differed by ~1 ulp — fixed to float32-rounded inputs (the
   same class as Day 25's test bug 7).
2. Test bug: the fused `matmul_t` zero-size case passed an
   empty grad where m*n = 6 elements are required (k=0 does
   not make the grad empty) — fixed to 6 zeros.
3. Test-file slip (caught before running): the tape tanh
   gradcheck draft carried a dead helper function around the
   numeric check — removed, the test now calls the check
   directly.
4. C guard (caught by reading the kernel before testing):
   `softmax_fwd` reads `row[0]` / `x[c]` for the slice max,
   which is out of bounds when rows or cols is 0 — added a
   `rows > 0 && cols > 0` guard so zero-size inputs return
   empty bytes.

### Day 27 — next tasks (Month 6 — optimise, profile-guided)
1. Clip+step is 0.65s (35.7% of the epoch), bigger than
   backward now: profile what `clip_grad_norm_` / `zero_grad`
   / the SGD step cost and pick the top one.
2. Forward's top sink is now `narrow` (0.376s cumulative,
   6,432 calls — the forward list comp): try a C narrow
   forward + re-profile the forward phase.
3. `_reduce_grad` is the new top backward sink (0.147s
   cumulative, 26,028 calls): profile its per-call cost and
   whether the same-shape pass-through can skip work.
4. Tape: the per-op backward table is flat (biggest branch
   2.0% of the step) — assess whether a fused tape forward
   (e.g. fewer records per block) is the next lever, or
   report that single-op kernels are exhausted.
5. Re-profile the tiny-LM epoch after 1–2 and report whether
   forward's / backward's / clip+step's shares moved.
6. Write Day 27 entry in this file. Keep each slice to its
   own small commit.

## Day 27 — 2026-12-12 — v0.1.0-day27 (Month 6 — C Adam step, C clip, C narrow forward, _reduce_grad _from_raw)

### Built
- C Adam/AdamW step (`darklearn/_darkcore.c` +
  `darklearn/darkcore.py` + `darklearn/optim.py`): new
  `adam_step(p, g, m, v, lr, b1, b2, bc1, bc2, eps, wd,
  decoupled)` kernel, one call per param. Day 26 made
  clip+step (0.65s, 35.7% of the epoch) the lead; the probe
  (`~/workspace/day27_probe.py`, epoch param shapes, 51 steps)
  split it: Adam loop 0.446s (~70%), clip 0.080s, zero_grad
  ~0. Moments are `array('d')` now instead of lists — the
  same float64 values, so params AND moments are bit-identical
  to the Python loop; `state_dict` still returns plain lists
  and old checkpoints load unchanged. AdamW's decoupled decay
  is stored float32 first, exactly like the Python order.
  Python loops stay as the fallback.
- C `clip_grad_norm_` (`clip_grads` kernel): one call for all
  grad buffers — norm + in-place scale. The sum of squares is
  Neumaier-compensated in element order, matching CPython
  3.12's `sum()` (Day 25 lesson): a naive C sum differs by
  ~1 ulp on adversarial magnitudes and would move the scale,
  hence the trajectory, across the toggle. Verified exact vs
  `sum()` on 200 adversarial trials before wiring it in.
- C narrow forward (`narrow_fwd` kernel) + `Tensor._new_raw`:
  narrow was forward's top sink (0.376s cumulative, 6,432
  calls/epoch — list-comp slice + `__init__` copy). The slice
  is now one C memcpy-style copy and the output takes
  ownership via `_new_raw` (graph node recorded, no dispatch,
  no second copy). Plain float32 copies, bit-identical
  forward and backward. Python list comps stay as fallback.
- `_reduce_grad` via `_from_raw` + C scalar sum (`sum_all`,
  Neumaier): the same-shape pass-through was already free
  (18,792 calls, 0.005s — Day 27 profile confirms slice 3's
  question: nothing to skip there); the row-reduce branch
  built its grad through `__init__`, copying the fresh C
  array again (6,834 constructions/epoch), and the scalar
  branch was a Python generator sum (402 calls at
  0.025 ms/call, the priciest case per call).
- `examples/bench_backward.py`: narrow forward-only and
  clip+Adam sections (same-process A/B by toggling
  `tensor._C_AVAILABLE` / `optim._C_AVAILABLE`); the narrow
  fwd+bwd section relabelled (both halves are C now).
- README "Performance" updated to the Day 27 numbers.
  `__version__` bumped to `0.1.0-day27`; four new wrappers
  exported (`adam_step_c`, `clip_grads_c`, `narrow_fwd_c`,
  `sum_all_c`).
- `tests/test_day27.py`: 10 new tests.

### Measured results (2026-12-12, Python 3.12.3, gcc 13.3, local VM)
- **Clip+step split** (probe, 51 steps, epoch param shapes):
  Adam 0.446 -> **0.015s**, clip 0.081 -> **0.002s**,
  clip+step 0.512 -> **0.017s**; zero_grad ~0 throughout.
  `bench_backward.py` clip + Adam step: **35.94x** vs the
  Python loops (0.326 vs 11.723 ms/step, same-process A/B).
- **C narrow forward** (`bench_backward.py`, forward only):
  (8,16) **3.84x**, (16,16) **6.66x**, (8,384) **50.62x** vs
  the list comp; forward+backward **2.12x / 2.86x / 4.66x**.
  Narrow is gone from the forward top 18 (was 0.376s
  cumulative).
- **`_reduce_grad`** (`profile_reduce_grad.py`, 26,028 calls,
  same split): row-reduce 0.028 -> **0.012s**/epoch, scalar
  0.010 -> **0.001s**, same-shape 0.005s (unchanged, free).
  In the backward profile `_reduce_grad` fell 0.147s ->
  **0.036s** cumulative. Row-reduce isolation: 0.0021 ->
  0.0012 ms/call at (8,16).
- **Re-profile, tiny-LM epoch** (`profile_forward.py`):
  forward **0.72s (68.6%)**, backward **0.30s (29.0%)**,
  clip+step **0.03s (2.4%)**, full epoch **1.05s** (Day 26:
  1.83s, clip+step 35.7%). `profile_backward.py`: forward
  0.80s (70.9%), backward 0.30s (26.9%), clip+step 0.02s,
  epoch **1.12s** (Day 26: 1.88s). `profile_train_step.py`:
  forward 0.66s (59.8%), backward+clip+step 0.44s, epoch
  **1.11s** (Day 26: 2.01s). Forward's top sink is now
  `_new` machinery (0.297s cumulative, 33,015 calls) and
  `__mul__` (0.269s cumulative, 3,618 calls); backward's is
  the topo-sort `build` (0.094s cumulative), then
  `matmul_t._bw` (0.083s) and `narrow._bw2` (0.075s, mostly
  the `narrow_grad_c` wrapper's own 0.050s).
- **Audit** (`audit_tensor_churn.py`): **37,290**
  constructions (was 50,958 — narrow forward -6,432,
  `_reduce_grad` -7,236), detach 51, `_flatten` 504. The
  audit's `_new` graph-node count (33,066) undercounts
  narrow now that it builds via `_new_raw`; constructions
  is the real metric.
- **Tape** (`profile_tape_block.py`): **2.26 ms/step**
  (unchanged; forward 0.90, backward 1.01, per-op table
  flat, biggest branch layernorm 0.045 ms = 2.0%).
  `bench_tape_transformer.py`: Tensor 1.24 ms/step, tape
  2.24 — ratio **1.80x** (Day 26: 1.25–1.65x), gap 0.0000.
  MLP benches: shallow **1.11x**, deep **1.18x**.

### Test results (2026-12-12, Python 3.12.3, local VM)
- `python3 tests/test_day27.py` — **10/10 PASS**:
  `test_adam_c_python_bit_identical`,
  `test_adam_step_uses_c_kernel`,
  `test_adam_state_roundtrip_and_zero_size`,
  `test_clip_c_python_bit_identical`, `test_clip_uses_c_kernel`,
  `test_narrow_fwd_c_python_bit_identical`,
  `test_narrow_fwd_uses_c_kernel`,
  `test_reduce_grad_c_python_bit_identical`,
  `test_sum_all_matches_python_sum`,
  `test_reduce_grad_bad_target_still_raises`
- Full suite: **231/231 PASS** (Day 26's 221 + Day 27's 10;
  every `tests/test_*.py` run individually, all green —
  after the `_reduce_grad` guard fix below)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000**
  (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001**
  (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces
  the sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 ->
  0.4000 in 12 epochs, val perplexity 1.00, checkpoint meta
  identical to Day 26** — bit-identical trajectory across
  all four new C paths (Adam, clip, narrow, scalar sum)
- `python3 examples/bench_backward.py` — **clip+Adam 35.94x;
  narrow fwd 3.84–50.62x, fwd+bwd 2.12–4.66x** (see above)
- `python3 examples/profile_forward.py` — **epoch 1.05s,
  forward 68.6%, backward 29.0%, clip+step 2.4%**
- `python3 examples/profile_backward.py` — **epoch 1.12s,
  backward 26.9%, clip+step 2.2%**
- `python3 examples/profile_train_step.py` — **epoch 1.11s**
- `python3 examples/profile_reduce_grad.py` — **26,028
  calls, row-reduce 0.012s, scalar 0.001s**
- `python3 examples/audit_tensor_churn.py` — **37,290
  constructions** (was 50,958)
- `python3 examples/profile_tape_block.py` — **2.26 ms/step**
  (unchanged)
- `python3 examples/bench_tape_transformer.py` — **tape
  1.80x, gap 0.0000**; `bench_tape_vs_tensor.py` — **shallow
  1.11x, deep 1.18x**

### Honest notes
- **Clip+step is solved; forward is the epoch now.** 0.65s
  (35.7%) -> 0.03s (~2%) in one day, epoch 1.83s -> ~1.05s.
  What remains is forward machinery: `_new` (0.297s
  cumulative) + `__init__` (35,829 calls) + `__mul__`
  (0.269s cumulative over only 3,618 calls — worth a look:
  which mul case still runs Python loops?). Backward's top
  is now the topo-sort `build`, not any op.
- **Tape assessment (Day 27 task 4): single-op C kernels are
  exhausted.** The per-op table is flat (biggest branch
  2.0% of the step), the step is unchanged at 2.26 ms, and
  the transformer ratio worsened to 1.80x because the Tensor
  engine keeps gaining. The tape's remaining cost is
  per-record overhead over 28 records/step. A fused block
  forward / fewer records is the only real lever left, and
  it is a bigger design change than a daily slice — the
  Tensor engine is the fast path; the tape stays the
  correctness/reference engine unless that design work is
  chosen deliberately.
- Commit numbering today drifted (slices pushed as
  (1/6)...(5/6), then the guard fix made it 7, then docs
  split made 8). The commits themselves are in order; only
  the denominators in the early messages are stale.

### Bugs fixed during Day 27
1. Real bug (caught by `test_day21.py` in the full suite):
   `_reduce_grad`'s row-reduce via `_from_raw` skips
   `__init__`'s shape validation, so a (2, 2) -> (3,)
   reduction stopped raising ValueError and returned a
   2-element array labelled (3,). The branch now checks
   `cols == target_shape[0]` explicitly; pinned by
   `test_reduce_grad_bad_target_still_raises` on both paths.
2. Test-code slip (cleaned before pushing): the first clip
   bit-identity test rebuilt adversarial grads with tangled
   rng resets — replaced with a deterministic helper.

### Day 28 — next tasks (Month 6 — optimise, profile-guided)
1. Forward machinery is the epoch now: profile `_new` /
   `__init__` (33,015 / 35,829 calls) — can the common ops
   build via `_new_raw` like narrow does?
2. `__mul__` is 0.269s cumulative over 3,618 forward calls:
   which mul case (broadcast/scalar/same-shape) still runs
   Python loops in the forward?
3. Backward's top sink is the topo-sort `build` (0.094s
   cumulative, 63,516 calls in the profiled region): profile
   its per-call cost.
4. `narrow_grad_c` wrapper own-time is 0.050s over 6,432
   calls (the `array.frombytes` copy): assess a bytes-free
   return or in-place scatter.
5. Re-profile the tiny-LM epoch after 1–2 and report whether
   forward's share moved.
6. Write Day 28 entry in this file. Keep each slice to its
   own small commit.

## Day 28 — 2026-12-13 — v0.1.0-day28 (Month 6 — forward machinery: _new ownership, C mul forward, scalar_op fix, in-place narrow scatter, iterative build)

### Built
- Profile script `examples/profile_forward_machinery.py`
  (slice 1): `_new` call counts by site (33,015/epoch, add
  11,607, matmul_t 6,030), `__mul__` forward by case
  (broadcast 68.43 ms, scalar 19.92 ms, same-shape 7.80 ms),
  topo `build` profile (63,516 calls, 0.073s own), the
  `narrow_grad_c` wrapper vs raw C call (0.4–1.1 us/call —
  Day 27's "0.050s own" was cProfile inflation), and
  `_new(list)` vs `_new_raw(array)` isolated (5.8 vs 1.1 us).
- `Tensor._new` takes ownership of fresh arrays (slice 2):
  array arguments to `_new` go straight to `_new_raw`
  instead of through `__init__` (which copied the array);
  list arguments still copy (the caller may reuse them).
  Verified by grep that every array argument is a fresh
  C-kernel result; the other `._new(` hits are `Tape._new`,
  a different method.
- C `__mul__` forward (slice 3): broadcast (m,n)*(n,) and
  reversed (n,)*(m,n) via `_broadcast_op_c`; scalar mul via
  the broadcast kernel at first (rows=n, cols=1);
  `_broadcast_add` skipped on the C paths; the Python
  backward computes its expansion lists lazily (toggle-safe).
  `examples/bench_backward.py` docstrings updated for the
  mul sections.
- Scalar-op fix (slice 3b, the day's real bug — see below):
  new C kernel `scalar_op` (`darklearn/_darkcore.c`) taking
  `s` as a double (parse `"Odnl"`, mirroring `scalar_grad`),
  op 0=add / 1=sub / 2=mul, computed in double and stored
  float32 — matching the Python list comps exactly.
  Python wrapper `scalar_op_c` in `darklearn/darkcore.py`
  (same shape as `scalar_grad_c`); wired into the scalar
  `__mul__` / `__add__` / `__sub__` forwards. Division is
  not an op (Python raises ZeroDivisionError, C would return
  inf); `s - a` keeps the Python path. `broadcast_op_c`'s
  docstring corrected — it matches the list comps only for
  float32 tensor operands, not for a scalar operand. The
  tape needs no fix: it wraps scalars into 0-d float32
  tensors first, so both its paths read the same value.
- In-place narrow scatter (slice 5): new C kernel
  `narrow_scatter_into` (`dst` writable buffer, pattern from
  `darkcore_accum`) + wrapper `narrow_scatter_into_c`;
  `narrow._bw1` / `_bw2` now scatter into the caller's
  zeroed array instead of allocating a bytes object and
  copying it back with `frombytes`. Same loops as
  `narrow_grad`, plain float32 copies, bit-identical.
- Iterative topo `build` (slice 4): `Tensor.backward`'s
  recursive graph walk is an explicit `(node, done)` marker
  stack; parents pushed reversed so pop order matches
  recursion exactly. Grads and topo order verified identical
  to the recursive version.
- README "Performance" updated to the Day 28 numbers.
  `__version__` bumped to `0.1.0-day28`; two new wrappers
  exported (`scalar_op_c`, `narrow_scatter_into_c`).
- `tests/test_day28.py`: 16 new tests.

### Measured results (2026-12-13, Python 3.12.3, gcc 13.3, local VM)
- **Profile** (`profile_forward_machinery.py`): `__mul__`
  forward 96.16 -> **24.71 ms/epoch** (broadcast 68.43 ->
  10.22 ms, scalar 19.92 -> 10.77 ms, same-shape 7.80 ->
  3.73 ms); `_new(list,128)` 5.8 us vs `_new_raw(same
  array)` 1.1 us isolated.
- **`_new` ownership** (isolated): `_new` on a fresh array
  6.0 -> **1.5 us/call** (n=128), 80.8 -> **2.2 us/call**
  (n=3072).
- **Mul benches** (`bench_backward.py`): broadcast mul
  fwd+bwd **3.78–7.46x** (Day 27: 4.24–7.89x), scalar mul
  **0.91–2.65x** (Day 27: 2.31–2.64x — the (32,32) 0.91x
  cell is VM noise at ~0.4 ms absolute); narrow fwd+bwd
  **1.40–4.50x**; clip + Adam step **42.97x**.
- **Re-profile, tiny-LM epoch** (`profile_forward.py`):
  full epoch **1.20s**; `profile_train_step.py`: forward
  **0.76s (63.3%)**, backward+clip+step **0.44s**, epoch
  **1.21s**; `profile_backward.py`: epoch **1.40s**. The
  absolutes are up from Day 27's 1.05s because the shared
  VM ran slower today (the same run read 1.28–1.40s) — the
  phase split is the comparable number. Forward's top sink
  is still `_new` machinery; backward's is still the
  topo-sort `build`, then `matmul_t._bw` and `narrow._bw2`.
- **Audit** (`audit_tensor_churn.py`): **8,799**
  `Tensor.__init__` calls (was 37,290 — `_new` ownership
  removed 28,491), `_new` graph nodes unchanged at 33,066,
  detach 51, `_flatten` 504. The remaining top sites are
  SDPA 1,608, getitem 804, CrossEntropyLoss 804, sub 804,
  sum 804 — the ops that still build through `__init__`.
- **Iterative build** (probes `~/workspace/day28_probe_build.py`,
  `day28_probe_build2.py`): grads identical across builds,
  iterative 1.3734 ms vs recursive 1.5814 ms on a ~1,000-node
  backward (**1.15x**); topo orders match by op label at
  n_iter 1–10; a 2,000-node chain no longer hits
  RecursionError.
- **Tape** (`profile_tape_block.py`): **3.30 ms/step**
  (forward 1.28, backward 1.52 — the absolute moved with
  the slower VM; the ratio is the comparable number).
  `bench_tape_transformer.py`: Tensor 1.31 ms/step, tape
  3.00 — ratio **2.28x** (Day 27: 1.80x), gap 0.0000. MLP
  benches: shallow **1.26x**, deep **1.37x** (Day 27:
  1.11x / 1.18x). The tape fell further behind because Day
  28 optimised Tensor's forward machinery with no tape-side
  change.

### Test results (2026-12-13, Python 3.12.3, local VM)
- `python3 tests/test_day28.py` — **16/16 PASS**:
  `test_new_takes_ownership_of_fresh_array`,
  `test_new_list_still_copies`,
  `test_new_array_grads_parity_and_gradcheck`,
  `test_mul_forward_uses_c_kernel`,
  `test_mul_forward_parity_and_gradcheck`,
  `test_mul_toggle_between_forward_and_backward`,
  `test_mul_zero_size`, `test_c_scalar_op_matches`,
  `test_scalar_forward_uses_scalar_op`,
  `test_scalar_forward_parity_nonexact`,
  `test_c_narrow_scatter_into_matches`,
  `test_narrow_backward_uses_scatter_into`,
  `test_narrow_scatter_into_bit_identical`,
  `test_build_deep_chain_no_recursion`,
  `test_build_fanout_grads`,
  `test_build_order_matches_recursive`
- Full suite: **247/247 PASS** (Day 27's 231 + Day 28's 16;
  every `tests/test_*.py` run individually, all green —
  after the Day 25 spy-test fix below)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000**
  (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001**
  (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces
  the sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 ->
  0.4000 in 12 epochs, val perplexity 1.00, checkpoint meta
  identical to Days 25–27** — the trajectory is restored
  bit-identical after the scalar-op fix (see below)
- `python3 examples/bench_backward.py` — **broadcast mul
  3.78–7.46x, scalar mul 0.91–2.65x, narrow fwd+bwd
  1.40–4.50x, clip+Adam 42.97x** (see above)
- `python3 examples/profile_forward.py` — **epoch 1.20s**
- `python3 examples/profile_backward.py` — **epoch 1.40s**
- `python3 examples/profile_train_step.py` — **epoch 1.21s,
  forward 63.3%, backward+clip+step 36.7%**
- `python3 examples/profile_forward_machinery.py` — **mul
  forward 24.71 ms/epoch**
- `python3 examples/audit_tensor_churn.py` — **8,799
  constructions** (was 37,290)
- `python3 examples/profile_tape_block.py` — **3.30 ms/step**
- `python3 examples/bench_tape_transformer.py` — **tape
  2.28x, gap 0.0000**; `bench_tape_vs_tensor.py` — **shallow
  1.26x, deep 1.37x**

### Honest notes
- **A real 1-ulp bug, caught by the trajectory.** After
  slices 2–4, `train_tiny_lm.py` moved from 10.1170 ->
  0.4000 in 12 epochs to 10.1171 -> 2.0903 in 17. The
  bisection probes (`~/workspace/day28_probe_tinytlm.py`,
  `day28_probe_stages.py`, `day28_probe_kernels.py`) pinned
  it: the recursive backward was innocent (grads max diff
  0.0), the C backward kernels were innocent (0/200
  differing), and the diff sat in the SDPA scores — `q @
  k.T * (1/sqrt(8))`, where the scalar is not exactly
  representable in float32. Slice 3's first version had
  routed scalar mul through `broadcast_op_c`, which reads
  the scalar from a float32 buffer. The fix (`scalar_op`,
  `s` as a double) restores the trajectory bit-identical,
  and the one-batch probe is now 0.000e+00 across C,
  recursive-build and pure-Python. The Day 25 bit-identity
  standard is what caught this — a 1-ulp forward difference
  is a bug here, not noise.
- **The VM ran slower today.** Epoch absolutes (1.20–1.40s
  vs Day 27's 1.05s) and the tape block (3.30 vs 2.26
  ms/step) both moved up together; the phase splits and the
  tape/Tensor ratios are the numbers that compare. The
  `_new` and mul wins are real (isolated A/B + the audit
  count), the epoch absolute is not a regression.
- **Tape assessment (Day 28 task 4, unchanged):** single-op
  C kernels are exhausted as a tape lever. Day 28 widened
  the gap (2.28x) by optimising Tensor's forward with no
  tape-side change. A fused block forward / fewer records
  is still the only real lever, and it is a bigger design
  change than a daily slice — the Tensor engine is the fast
  path; the tape stays the correctness/reference engine
  unless that design work is chosen deliberately.
- Commit numbering drifted again (slices pushed as (1/6),
  (2/6), then the scalar-op fix made it 7, the spy-test fix
  made it 8). The commits themselves are in order; only
  the denominators in the early messages are stale.

### Bugs fixed during Day 28
1. Real bug (caught by the `train_tiny_lm` trajectory, fixed
   same day): scalar mul/add/sub forwards routed through
   `broadcast_op_c` rounded a non-exact Python scalar to
   float32 first, differing by 1 ulp from the Python list
   comps (SDPA's `1/sqrt(8)`). New `scalar_op` kernel takes
   `s` as a double; pinned by
   `test_scalar_forward_parity_nonexact` (exact equality at
   s = 1/sqrt(8)) and `test_c_scalar_op_matches`.
2. Test-code slip (caught by the full suite, fixed same
   day): `test_mul_forward_uses_c_kernel` (Day 28) expected
   the scalar mul to call `broadcast_op_c` — the fix moved
   it to `scalar_op_c`, so the spy expectation was updated
   to the two broadcast calls only.
3. Test-code slip (caught by the full suite, fixed same
   day): `test_narrow_backward_uses_c_kernel` (Day 25)
   spied on `_narrow_grad_c`, which slice 5 stopped
   calling — the test now spies on
   `_narrow_scatter_into_c` with the same grad assertions,
   and the dead `_narrow_grad_c` import was removed from
   `tensor.py` (the kernel stays as public darkcore API,
   tested directly).

### Day 30 — next tasks (Month 6 — optimise, profile-guided)
1. Forward's top sink is still `_new` machinery (0.070s own over
   33,015 calls + `_new_raw` 0.051s over 39,447): profile what
   `_new` / `_new_raw` still costs per call now that the array
   copy is gone — the `any(...)` requires_grad scan, the tuple
   construction, or the `_backward` assignment?
2. `__add__` (11,607 calls, 0.202s cumulative) is the biggest op
   forward — the bias-add case is C and the 0-d case is C now;
   re-profile its cases and see what still runs Python.
3. Backward's remaining sinks are small (`_reduce_grad` 0.040s,
   `matmul_t_grads_c` 0.054s cumulative per epoch): profile the
   backward phase again and pick the next target, or report that
   the phase is flat.
4. Tape: decision recorded Day 29 — no further tape speed work in
   the daily cadence; revisit only on a deliberate design decision.
5. Re-profile the tiny-LM epoch after 1–2 and report whether
   forward's share moved.
6. Write Day 30 entry in this file. Keep each slice to its own small commit.

## Day 29 — 2026-12-14 — v0.1.0-day29 (Month 6 — the __init__ churn is gone: 8,799 -> 204, C zero-d add/sub, topo skips constants, tape decision)

### Built
- Profile (`examples/profile_forward_machinery.py`): two new
  sections — `__add__` / `__sub__` forward by case (same-shape /
  bias / 0-d-operand / reversed / other, count + time) and
  `_new` list vs fresh-array by op. The 0-d case is the only
  Python path left in add/sub: **804 calls / 41.42 ms per epoch
  (41.2% of add/sub time)** — CrossEntropyLoss's
  `row - Tensor([m])` and `shifted - log_sum`; bias 6,834 /
  35.87 ms and same-shape 4,773 / 23.15 ms are already C, and
  there is no reversed/other case in the epoch. The `_new`
  list-builders are **4,524 calls/epoch** (sum/sub/getitem 804
  each, gather_rows/exp/log/neg/reshape 402 each, div_scalar/cat
  51 each) vs 28,491 already array.
- `_new_raw` for the remaining list-builders
  (`darklearn/tensor.py`): `__getitem__` (the 2-d row slice is
  already a fresh `array('f')` copy — passed straight to `_new`;
  the 1-d case builds a 1-element array), `sum()` (1-element
  array), `reshape()` (an array slice copy, never `self._data`
  itself — `_new_raw` takes ownership), `gather_rows`,
  `exp` / `log` / `neg` / `div` forwards (the list comps stay;
  only the `__init__` dispatch goes), and the `exp` / `log` /
  `cat` backward grads via `_from_raw` (the `cat` dim=1
  scatter too). The backward grad arrays are fresh, so the
  Day 14 ownership rule holds.
- C 0-d broadcast add/sub (`darklearn/tensor.py` +
  `darklearn/darkcore.py`): `__add__` / `__sub__` route a ()
  Tensor operand through `broadcast_op_c` with cols=1 (the
  kernel reads b[0] for every element); `__add__`'s reversed
  () case swaps operands (add commutes), while `() - vector`
  keeps the Python path (sub does not commute, the kernel's
  operand order is fixed). The () operand is a float32 Tensor,
  not a Python scalar, so there is no Day 28 1-ulp issue — both
  paths compute float32(a) OP float32(b) in double and store
  float32 (`broadcast_op_c`'s docstring records the exemption,
  same as the tape's). Backward only reduces the grad, so
  skipping `_broadcast_add` is safe (Day 23 reasoning).
- nn.py constants via `_from_raw` (`darklearn/nn.py`): the
  SDPA causal mask, CrossEntropyLoss's scalar max and one-hot
  mask, and the sinusoidal positions are built straight from
  fresh arrays — all constants (no grad, no parents), so
  `_from_raw` gives exactly the right object, and
  `array("f", ...)` converts in C exactly as `__init__`'s fast
  path did (values bit-identical).
- Topo build skips non-requiring subtrees
  (`darklearn/tensor.py`): `backward()`'s iterative walk now
  skips a node that does not require grad — such a node has no
  ancestor that does (requires_grad propagates forward at
  construction), and every `_bw` closure guards its accumulation
  on the parent's requires_grad (audited: all 32 closures in
  the file), so the subtree's backward is a no-op. Pinned by a
  probe (`~/workspace/day29_probe_build.py`): old walk vs new
  walk on identical graphs, **0 grad mismatches over all 876
  nodes/batch**, topo 876 -> 820 (56 constant leaves dropped
  per batch), 0 non-requiring nodes with a grad set.
- Tape decision (README): the tape stays the
  correctness/reference engine — see Honest notes.
- `examples/bench_backward.py`: zero-d section (C vs Python
  A/B by toggling `tensor._C_AVAILABLE`); audit baselines
  updated to the Day 29 count. `__version__` bumped to
  `0.1.0-day29`.
- `tests/test_day29.py`: 15 new tests.

### Measured results (2026-12-14, Python 3.12.3, gcc 13.3, local VM)
- **Audit** (`audit_tensor_churn.py`): **204**
  constructions/epoch (was 8,799 — slice 2: 3,822, slice 3:
  3,018, slice 4: 204), detach 51, `_flatten` 504, graph nodes
  33,066 — unchanged. The remaining 204 are the DataLoader
  batches (102) and the per-batch root grad (51) + its detach
  (51): user data loading and one unavoidable copy per batch.
  The `__init__` churn the audit was built to find is gone.
- **C zero-d add/sub**: forward-only isolated (probe
  `~/workspace/day29_probe_zerod.py`): **9.88x**, bit-identical
  (0.0040 vs 0.0393 ms/call at (384,)); the full
  forward+backward op (`bench_backward.py`): **0.94x / 1.41x /
  1.78x** at (16,) / (64,) / (384,) — the fixed sum/backward
  overhead dominates the op at tiny sizes (the (16,) cell is
  the same pattern as Day 14's C matmul grads at (8,16): the C
  call overhead eats the gain). The epoch effect is the 804
  calls x ~0.037 ms saved in the forward.
- **Topo skip** (probe): topo 876 -> **820** nodes/batch; grads
  bit-identical across all 876 nodes; per-batch forward+backward
  13.08 ms (old) vs 13.16 ms (new) — **1.006x, within noise**.
  The walk was 0.073s own per epoch; 6% of that is ~0.005s on
  a ~1s epoch, below the timer noise. Reported as a cleanup
  with a proof, not a speedup claim.
- **Re-profile, tiny-LM epoch** (`profile_forward.py`):
  forward **0.60s (62.3%)**, `loss.backward()` **0.34s
  (35.0%)**, clip+step 0.03s (2.7%), full epoch **0.96s**
  (Day 28: 1.20s). `profile_backward.py`: forward 0.59s
  (63.0%), backward **0.32s (34.2%)**, clip+step 0.03s, epoch
  **0.94s** (Day 28: 1.40s). `profile_train_step.py`: forward
  0.55s (57.5%), backward+clip+step 0.41s (42.5%), epoch
  **0.96s** (Day 28: 1.21s). The phase split is flat (forward
  ~62%, backward ~35%); the epoch absolute moved with the VM
  (Day 28 was the slow-VM day), so it is not quoted as a
  speedup. Forward's top sink is still `_new` machinery
  (0.070s own over 33,015 calls + `_new_raw` 0.051s over
  39,447); backward's top is `matmul_t_grads_c` (0.054s) and
  `_reduce_grad` (0.040s) — both small.
- **Tape** (`profile_tape_block.py`): **2.55 ms/step** (leaves
  0.19, forward 0.97, backward 1.15, step 0.24); the per-op
  backward table is still flat — biggest branch layernorm
  **0.044 ms (1.7% of the step)**.
  `bench_tape_transformer.py`: Tensor 1.15 ms/step, tape 2.27
  — ratio **1.97x** (Day 28: 2.28x), gap 0.0000. MLP benches:
  shallow **1.23x**, deep **1.69x** (Day 28: 1.26x / 1.37x).
- **DarkCore bench** (`bench_darkcore.py`): rows 5.37x, C 595x
  vs naive at n=128.

### Test results (2026-12-14, Python 3.12.3, local VM)
- `python3 tests/test_day29.py` — **15/15 PASS**:
  `test_getitem_forward_uses_new_raw`,
  `test_sum_reshape_gather_rows_use_new_raw`,
  `test_exp_log_neg_cat_backward_uses_from_raw`,
  `test_converted_ops_gradcheck`,
  `test_zero_d_sub_uses_c_kernel`,
  `test_zero_d_parity_c_vs_python`, `test_zero_d_gradcheck`,
  `test_zero_d_zero_size`, `test_sdpa_mask_uses_from_raw`,
  `test_cross_entropy_uses_from_raw`,
  `test_sinusoidal_values`,
  `test_sdpa_causal_and_ce_values`,
  `test_build_skips_constant_subtree`,
  `test_build_nonrequiring_root`,
  `test_build_fanout_with_constant`
- Full suite: **262/262 PASS** (Day 28's 247 + Day 29's 15;
  every `tests/test_*.py` run individually, all green)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 ->
  0.4000 in 12 epochs, val perplexity 1.00, checkpoint meta
  identical to Days 25–28** — the trajectory is bit-identical
  across all five slices (the Day 25 standard)
- `python3 examples/bench_backward.py` — **zero-d full-op
  0.94–1.78x (forward-only 9.88x isolated); clip+Adam
  ~43x; broadcast mul 3.78–7.46x** (see above)
- `python3 examples/profile_forward.py` — **epoch 0.96s,
  forward 62.3%, backward 35.0%** (was 1.20s)
- `python3 examples/profile_backward.py` — **epoch 0.94s,
  backward 34.2%** (was 1.40s)
- `python3 examples/profile_train_step.py` — **epoch 0.96s**
  (was 1.21s)
- `python3 examples/profile_forward_machinery.py` — **zero-d
  804 calls / 41.42 ms; _new list 4,524 vs array 28,491**
  (see above)
- `python3 examples/audit_tensor_churn.py` — **204
  constructions** (was 8,799)
- `python3 examples/profile_tape_block.py` — **2.55 ms/step;
  biggest backward branch 1.7%** (see above)
- `python3 examples/bench_tape_transformer.py` — **tape
  1.97x, gap 0.0000**; `bench_tape_vs_tensor.py` — **shallow
  1.23x, deep 1.69x**

### Honest notes
- **The `__init__` churn is gone, and the audit has nothing
  left to find.** Day 13's audit counted 195,708
  `Tensor.__init__` calls per epoch; Day 29 counts 204, and
  all of them are either user data loading (DataLoader batches,
  102) or the one root-grad copy per batch (51 + its detach,
  51). Every construction the library itself built per op is
  now a `_new_raw` / `_from_raw` ownership transfer. The audit
  script stays as the regression check (its baseline is now
  204), but the churn story that started Month 6 is closed —
  the remaining costs are per-call machinery (`_new` /
  `_new_raw` at 0.070s + 0.051s own), not construction counts.
- **The zero-d numbers need both halves reported.** The
  forward alone is 9.88x (isolated probe, bit-identical), but
  the full forward+backward op is 0.94–1.78x because the sum
  node, the backward dispatch and `zero_grad` dominate the op
  at these sizes. Quoting only the 9.88x would be the same
  mistake as quoting a kernel ratio as a training speedup
  (Days 13/21). Both numbers are in the bench and in this
  entry.
- **The topo skip is a cleanup, not a speedup.** Topo drops
  876 -> 820 nodes/batch with 0 grad mismatches, but the batch
  time is 1.006x — noise. The value is removing no-op work
  from the walk with a proof, not the ~0.005s/epoch it saves.
- **Tape decision (Day 29 task 4, decided): the tape stays
  the correctness/reference engine.** Re-measured today: block
  2.55 ms/step, biggest backward branch 1.7% of the step,
  transformer ratio 1.97x. A fused block forward is the only
  remaining tape lever and it is a design change, not a daily
  slice — it would replace the tape's per-op records with one
  fused block record, which also weakens the tape's role as an
  independent implementation that must agree with Tensor op by
  op (the 0.0000 gap is the check that both engines implement
  the same maths). So no further tape speed work in the daily
  cadence; revisit only if a use case needs the tape itself to
  be fast. The README carries the decision.
- **Push notes:** push (1/8) was interrupted twice by service
  restarts mid-call; the head stayed at Day 28's `3f5704a79`
  both times, so nothing had landed and the third attempt
  succeeded as `eb5caa55` (same pattern as Days
  6/12/14/15/16/18/21/22/23). Push (6/8) was interrupted once
  the same way; the head stayed at `a361ff79` and the retry
  landed as `9eebce86`. No duplicate commits resulted.
- **Bugs fixed during Day 29**
1. Test-design fix (caught before running): the SDPA-mask spy
   assertion first matched any (3, 3) `_from_raw` call holding
   -1e9 — the scores+mask add output also holds ≈-1e9 values.
   The test now asserts the exact mask data (0 on/below the
   diagonal, -1e9 above it).
2. Test-design fix (caught before running): the CE scalar-max
   assertion first matched any () call holding 3.0 — the row-1
   exp sum is also 3.0. The test now asserts the *first* ()
   call is (3.0,) (row 0's max, which precedes that sum) plus
   the one-hot mask and row 1's (0.5,) max.

## Day 30 — 2026-12-15 — v0.1.0-day30 (Month 6 — C unary exp/log/neg/tanh, array-first sigmoid/pow/clamp/max)

### Built
- C unary elementwise kernels (`darklearn/_darkcore.c`):
  `unary_fwd(x, n, op)` — op 0=exp, 1=log, 2=neg, 3=tanh, one
  call, computed in double, stored as float32 (the same
  rounding as the Python list comps) — and `unary_grads(g, v,
  n, op)` — the one grad each backward needs. The grads
  recompute from the saved INPUT (`g*exp(x)`, `g/x`,
  `-g`, `g*(1-tanh(x)^2)`), not from the stored float32
  output: see Honest notes for why. Error behaviour matches
  the Python path exactly: log raises ValueError ("math
  domain error") for x <= 0, as `math.log` does; exp raises
  OverflowError ("math range error") only when `math.exp`
  itself overflows the double (x > ~709) — a finite result
  above float32 range saturates to inf, as `array('f', ...)`
  does (the kernel stores INFINITY explicitly rather than
  casting an out-of-range double to float). Zero-size inputs
  return empty bytes. Both registered in the method table.
- `unary_fwd_c` / `unary_grads_c` wrappers in
  `darklearn/darkcore.py` (op validated 0–3, C-unavailable
  raises) + exports from `darklearn`; `__version__` bumped to
  `0.1.0-day30`.
- `Tensor.exp` / `log` / `__neg__` / `tanh` in
  `darklearn/tensor.py` go through the kernels when built
  (imports added to the try block with None fallbacks); the
  Python list comps stay as the fallback, and a bench
  toggling `_C_AVAILABLE` between forward and backward still
  works (the grads read the saved input, never the output —
  the gelu pattern, Day 23). `tanh`'s backward grad is built
  with `_from_raw` now (the old `Tensor(g, ...)` list
  construction); values are the same.
- Array-first for the remaining list-built forwards
  (`darklearn/tensor.py`): `sigmoid` / `pow` / `clamp` /
  `max` pass a fresh `array('f')` to `_new` (Day 29 exp
  treatment) instead of routing the list through `__init__`.
  Sigmoid's backward still closes over the float64 list —
  the Day 30 exp lesson: reading the stored float32 output
  would move the grad by 1 ulp. `pow` / `clamp` / `max`
  backwards read `self._data`, so no closure is affected.
- `examples/bench_backward.py`: unary section — forward +
  backward of `(x.<op>()).sum()` for exp/log/neg/tanh at
  (8,16) / (8,64) / (8,384), C vs Python in one process;
  the log input is shifted to (0.5, 1.5) before timing
  (`Tensor.rand` gives [0, 1), and log raises on a
  non-positive value on both paths).
- README Performance section: Day 30 epoch line + a C-unary
  bullet (per-op ratios, both 1-ulp traps, the flat epoch).
- `tests/test_day30.py`: 13 new tests.

### Measured results (2026-12-15, Python 3.12.3, gcc 13.3, local VM)
- **C unary ops** (`bench_backward.py`, forward+backward per
  call, same-process A/B): exp **2.11x / 2.91x / 3.27x**,
  log **2.55x / 3.47x / 5.62x**, neg **1.71x / 2.38x /
  2.73x**, tanh **2.21x / 2.63x / 3.80x** at (8,16) /
  (8,64) / (8,384).
- **Epoch, tiny-LM** (`profile_forward.py`): forward **0.61s
  (60.8%)**, `loss.backward()` **0.36s (36.1%)**, clip+step
  0.03s (3.1%), full epoch **1.00s** (Day 29: 0.96s);
  (`profile_train_step.py`): forward 0.60s (56.5%),
  backward+clip+step 0.46s (43.5%), epoch **1.06s**;
  (`profile_backward.py`): forward 0.59s (61.4%), backward
  0.34s (35.5%), epoch ~0.96s. The phase split is flat vs
  Day 29 (forward ~62%, backward ~35%); the absolute moved
  with the VM, so it is not quoted as a speedup.
- **Audit** (`audit_tensor_churn.py`): **204**
  constructions/epoch (unchanged from the Day 29 baseline
  204), detach 51, `_flatten` 504, graph nodes 33,066 —
  sigmoid/pow/clamp/max are not in the epoch path, and
  exp/log/neg already used arrays, so no count moves.
- **Forward machinery** (`profile_forward_machinery.py`):
  exp 402 calls / 0.89 ms, log 402 / 1.88 ms, neg 402 /
  1.61 ms per epoch — the unary ops are only ~4.4 ms of the
  epoch's forward `_new` time, on small per-row shapes
  (CrossEntropyLoss works row by row: 402 ≈ 51 batches × 8
  rows), so the 1.7–5.6x per-op win is real but small
  against the epoch. The forward profile's biggest single
  own-time is now the `any(...)` genexpr in `_new_raw`
  (0.095s over 39,447 calls) — the Day 31 lead.
- **Backward profile** (`profile_backward.py`): no single
  big sink left — `backward()` itself 0.145s own (the walk),
  `matmul_t._bw` 0.042s, `_from_raw` 0.076s over 48,960
  calls, `narrow._bw2` 0.077s over 804 calls.
- **Tape** (`bench_tape_transformer.py`): Tensor 1.15 ms/step
  (unchanged), tape 2.39x, gap **0.0000** (Day 29: 1.97x);
  `bench_tape_vs_tensor.py` deep MLP **1.31x** (Day 29:
  1.69x), gap 0.0000. Both ratios moved with the VM; the
  Day 29 decision (tape stays the correctness/reference
  engine) stands.
- **Other bench sections re-measured**: zero-d sub 1.06x /
  1.34x / 1.90x at (16,) / (64,) / (384,) (Day 29: 0.94x /
  1.41x / 1.78x — same ballpark); clip+Adam **42.43x**
  (Day 29: ~43x).

### Test results (2026-12-15, Python 3.12.3, local VM)
- `python3 tests/test_day30.py` — **13/13 PASS**:
  `test_unary_fwd_c_matches_python`,
  `test_unary_grads_c_matches_python`,
  `test_unary_fwd_errors`, `test_unary_zero_size`,
  `test_unary_forward_uses_c_kernel`,
  `test_unary_backward_uses_c_kernel`,
  `test_unary_c_python_parity`,
  `test_unary_grads_recompute_from_input`,
  `test_unary_tensor_errors`, `test_unary_gradcheck`,
  `test_max_gradcheck`,
  `test_sigmoid_pow_clamp_max_use_new_raw`,
  `test_sigmoid_values_unchanged`
- Full suite: **275/275 PASS** (Day 29's 262 + Day 30's 13;
  every `tests/test_*.py` run individually, all rc=0)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000** (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001** (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 ->
  0.4000 in 12 epochs (best=0.0003), val perplexity 1.00,
  checkpoint epoch 12, extra val_perplexity
  1.000250047857813** — the trajectory is bit-identical to
  Days 25–29 (the Day 25 standard)
- `python3 examples/bench_backward.py` — **unary 1.71–5.62x;
  zero-d 1.06–1.90x; clip+Adam 42.43x** (see above)
- `python3 examples/profile_forward.py` — **epoch 1.00s,
  forward 60.8%, backward 36.1%** (was 0.96s)
- `python3 examples/profile_train_step.py` — **epoch 1.06s**
  (was 0.96s)
- `python3 examples/profile_backward.py` — **epoch ~0.96s,
  backward 35.5%** (was 0.94s)
- `python3 examples/audit_tensor_churn.py` — **204
  constructions** (unchanged)
- `python3 examples/profile_forward_machinery.py` — **exp/log/
  neg 402 calls each, ~4.4 ms total; _new list 0 for all
  three (all array)** (see above)
- `python3 examples/bench_tape_transformer.py` — **tape
  2.39x, gap 0.0000**; `bench_tape_vs_tensor.py` — **deep
  1.31x, gap 0.0000**

### Honest notes
- **The grads recompute from the input — and the first version
  did not.** The first `unary_grads` read the saved output
  (`g*out`, `g*(1-out^2)`), like the tape's `tanh_grads` does,
  and `train_tiny_lm` moved: 12 epochs / 0.4000 -> 11 /
  0.5588. The old Python closures closed over the forward's
  float64 list, so reading the stored float32 output moves
  the grad by 1 ulp — and 1 ulp per grad compounds over 11
  epochs into a different stopping epoch. The kernel now
  recomputes `exp(x)` / `tanh(x)` from the input in double
  (same libm call on the same float32 input), and the
  trajectory is back to 12 epochs / 0.4000 bit-identically.
  The recompute costs one extra transcendental evaluation
  per element in backward — the bench says the C path is
  still 1.7–5.6x faster than the Python list comps, so the
  trade is worth it. Pinned by
  `test_unary_grads_recompute_from_input`, which compares the
  grad against the old float64-list formula directly.
- **exp does not raise above float32 range — it saturates to
  inf.** The first kernel raised OverflowError for any exp
  result above FLT_MAX, on the assumption that
  `array('f', ...)` raises too. It does not:
  `array('f', [2.7e43])` is `array('f', [inf])`. The test
  caught it (`test_unary_tensor_errors` failed on the Python
  path: exp(100) returned inf, the C path raised). The kernel
  now raises only where `math.exp` itself overflows the
  double (x > ~709) and stores INFINITY explicitly for finite
  results above FLT_MAX. Same class of mistake as Day 28's
  scalar rounding — an assumed equivalence between the C
  kernel and the Python path that was not true — caught by
  the test before anything was pushed.
- **The epoch did not get faster, and that is the honest
  result.** The unary ops are 402 small per-row calls each
  (~4.4 ms of forward `_new` time); a 2–5x win on 4.4 ms is
  ~3 ms on a ~1s epoch, below the VM's run-to-run variation
  (0.94–1.06s across the three profilers today). The win is
  in the ops themselves (the bench), not in the epoch — the
  same distinction as Days 13/14/21. The remaining forward
  cost is per-call machinery (`_new_raw`'s `any(...)`
  genexpr at 0.095s own is now the top single sink), which
  is the Day 31 lead.
- **Push notes:** push (1/8) was interrupted by a service
  restart mid-call; the head stayed at Day 29's `0eed14cc`,
  so nothing had landed and the retry succeeded as
  `7257139d` — except the retry first failed because the
  restart had wiped the /tmp manifest file; manifests now
  live in `~/workspace/.darklearn-push/` (persistent). Same
  pattern as Days 6/12/14/15/16/18/21/22/23. No duplicate
  commits resulted.

### Bugs fixed during Day 30
1. Real bug (caught by test, before push): the first
   `unary_fwd` raised OverflowError for exp(100) — the
   Python path returns inf (`array('f')` saturates). Fixed
   in the kernel: raise only when `exp()` itself overflows
   the double (`isinf` check), store INFINITY explicitly
   for finite results above FLT_MAX.
2. Real bug (caught by the trajectory check, before push):
   the first `unary_grads` read the stored float32 output
   for the exp/tanh grads, moving `train_tiny_lm` 12
   epochs/0.4000 -> 11/0.5588. Fixed by recomputing the
   grads from the saved input in double, on both the C and
   Python paths.
3. Test-design fix (caught before running): the tanh
   Python-fallback grad first used `tv ** 2` — `pow()` can
   differ from `tv * tv` by 1 ulp. The fallback now uses an
   explicit loop with `tv * tv`, the old formula exactly.

### Day 31 — next tasks (Month 6 — optimise, profile-guided)
1. `_new_raw` / `_new` requires check: the `any(getattr(p,
   "requires_grad", False) for p in parents)` genexpr is now
   the forward profile's biggest single own-time (0.095s over
   39,447 calls) — try a faster path for the common 1–2 parent
   arities (direct attribute reads, no generator) + re-profile.
2. `Tensor._from_raw` in backward: 0.076s own over 48,960 calls
   in `profile_backward.py` — measure what a slimmer grad
   construction (fewer attribute writes per call) saves.
3. `narrow._bw2`: 0.077s own over 804 calls — the biggest
   per-call backward closure left; profile what it spends the
   time on (the in-place scatter is Day 28; the remaining cost
   may be the `_reduce_grad` + `_from_raw` around it).
4. Re-check the tape ratios (transformer 2.39x, deep MLP 1.31x
   today vs 1.97x / 1.69x on Day 29 — both moved with the VM);
   no tape speed work unless a use case needs it (Day 29
   decision stands).
5. Write Day 31 entry in this file. Keep each slice to its own small commit.

## Day 31 — 2026-12-16 — v0.1.0-day31 (Month 6 — per-call machinery)

### Built
- `_any_requires(parents)` in `darklearn/tensor.py`: the
  requires-grad check in `_new` / `_new_raw` was
  `any(getattr(p, "requires_grad", False) for p in parents)` — a
  generator built per op, the Day 30 forward profile's biggest
  single own-time (0.095s over 39,447 `_new_raw` calls; today's
  pre-change profile: genexpr 0.082s + `any` 0.015s). Every op
  passes 1 or 2 parents (only `cat` passes more), so the common
  arities read `.requires_grad` directly; parents are always
  Tensors, so no `getattr` default is needed, and `bool()` keeps
  a real bool even if a user assigned a truthy value.
- `_new_raw` builds the graph node directly (`object.__new__` +
  each attribute written once) instead of via `_from_raw`, whose
  leaf defaults (requires_grad=False, _prev=(), _op="",
  _backward=_noop_backward) were then all overwritten — half the
  attribute writes on the hottest constructor were thrown away.
  `_from_raw` stays for grad leaves, where the defaults are final.
- `narrow` / `__getitem__` / `gather_rows` backwards: the closure
  is defined before `out` exists (it reads `out` at backward
  time) and passed straight to `_new`/`_new_raw` — no placeholder
  `lambda: None` built and overwritten — shape/numel are captured
  locals instead of `self.shape` / the `self.numel` property (a
  `_numel` loop) per backward call, and the zeroed grad array is
  `array("f", [0.0]) * numel`.
- `examples/bench_backward.py`: machinery section — the
  pre-Day-31 genexpr reproduced inline vs `_any_requires`, plus
  current `_new_raw` / `_from_raw` / narrow fwd+bw costs.
- `tests/test_day31.py`: 14 new tests. `__version__` bumped to
  `0.1.0-day31`. README Performance: Day 31 entry.

### Measured results (2026-12-16, Python 3.12.3, local VM)
- **Requires check**: 327 -> **122 ns** (1 parent), 388 ->
  **162 ns** (2 parents) isolated, helper call included;
  in-bench (`bench_backward.py`, lambda wrapper included)
  323 -> 149 ns / 388 -> 192 ns.
- **`_new_raw`**: 1,252 ns/call pre-Day-31 -> 939 after slice 1
  -> **~760 ns** after direct construction (fresh 2-element
  array allocation included; bench section: ~733 ns).
  `_from_raw` ~626 ns in-bench.
- **Zeroed grad array**: `array("f", [0.0]) * n` 354 vs 427 ns
  at n=128, 377 vs 467 ns at n=256 against
  `array("f", bytes(4*n))` (slower at n=64, not an epoch shape).
- **narrow fwd+bw** (8,16)->(8,4): 14.13 -> **13.85 us**
  isolated; ~16.6 us in the bench section's loop form.
- **Epoch, tiny-LM**: pre-change baseline measured this morning
  **0.85s** (`profile_forward.py`: forward 0.53s 61.8%,
  backward 0.30s 35.2%); after: **0.83s** (forward 0.55s
  66.7%, backward 0.25s 30.2%) and `profile_backward.py`
  **0.85s** (forward 63.8%, backward 33.3%). Flat within VM
  variation — the win is quoted per call, not per epoch. In
  cProfile the genexpr/`any` are gone from the forward top 18
  and `_new_raw` cumulative fell 0.192s -> 0.127s (own 0.087s
  over 39,447 calls, now including the helper).
- **Backward profile**: `backward()` itself 0.127s own (the
  walk) is still the top sink; getitem `_bw2` 0.056s own over
  804 calls (the Python scatter loop over 384-wide rows — the
  remaining cost there is the loop, not machinery);
  `_from_raw` 0.025s own over 48,960 calls; narrow `_bw2`
  0.015s own over 6,432 calls.
- **Audit** (`audit_tensor_churn.py`): **204** constructions/
  epoch (unchanged), detach 51, `_flatten` 504, graph nodes
  33,066.
- **Tape** (Day 31 task 4 re-check): transformer ratio
  **2.24x** (Tensor 1.00 ms/step, tape 2.24), deep MLP
  **1.28x**, final-loss gaps **0.0000** both. Day 30: 2.39x /
  1.31x; Day 29: 1.97x / 1.69x — ratios move with the VM, the
  Day 29 decision (tape stays the correctness/reference
  engine, no tape speed work in the daily cadence) stands.

### Test results (2026-12-16, Python 3.12.3, local VM)
- `python3 tests/test_day31.py` — **14/14 PASS**:
  `test_any_requires_arities`,
  `test_any_requires_returns_real_bool`,
  `test_requires_propagation_through_ops`,
  `test_new_raw_direct_construction`,
  `test_from_raw_defaults_unchanged`,
  `test_new_list_path_still_works`,
  `test_narrow_backward_is_the_real_closure`,
  `test_narrow_values_and_grads_c`,
  `test_narrow_values_and_grads_python`,
  `test_narrow_no_grad_cases`, `test_narrow_gradcheck`,
  `test_machinery_gradcheck_ops`,
  `test_getitem_backward_machinery`,
  `test_gather_rows_backward_machinery`
- Full suite: **289/289 PASS** (Day 30's 275 + Day 31's 14;
  every `tests/test_*.py` run individually, no failures —
  re-run after slice 6 as well)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000**
  (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001**
  (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces the
  sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 ->
  0.4000 in 12 epochs (best=0.0003), val perplexity 1.00,
  checkpoint extra val_perplexity 1.000250047857813** — the
  trajectory is bit-identical to Days 25–30 (the Day 25
  standard), checked twice (after slice 5 and slice 6)
- `python3 examples/profile_forward.py` — **epoch 0.83s,
  forward 66.7%, backward 30.2%** (pre-change today: 0.85s)
- `python3 examples/profile_backward.py` — **epoch 0.85s,
  backward 33.3%**
- `python3 examples/audit_tensor_churn.py` — **204
  constructions** (unchanged)
- `python3 examples/bench_tape_transformer.py` — **tape
  2.24x, gap 0.0000**; `bench_tape_vs_tensor.py` — **deep
  1.28x, gap 0.0000**

### Honest notes
- **Correction: Day 30's "`narrow._bw2`: 0.077s own over 804
  calls" was misattributed.** The 804-call `_bw2` is
  `__getitem__`'s row backward (CrossEntropyLoss gathers one
  row per position: 51 batches x 8 rows x 2 blocks); narrow's
  own `_bw2` runs 6,432 calls/epoch. Both got the same
  machinery treatment today (slices 3 and 6), and the comment
  in `narrow` now records the correction. The remaining
  getitem `_bw2` cost (0.056s own / 804) is its Python scatter
  loop over 384-wide rows — a C scatter (the narrow kernel
  already exists: `narrow_scatter_into` with rows=8, cols=384,
  dim=0, start=r, length=1 is exactly a row scatter) is the
  obvious Day 32 slice, not more machinery.
- **The epoch did not measurably move, and that is the honest
  result.** Same-morning A/B: 0.85s before, 0.83–0.85s after.
  The per-call wins are real (~200 ns x 39,447 `_new_raw`
  calls ≈ 8 ms, plus the requires check on the `_new` list
  path), but ~10 ms on a ~0.85s epoch is inside this VM's
  run-to-run variation. Quoting the 2.7x requires-check or
  1.65x `_new_raw` ratios as an epoch speedup would be the
  Day 13/21 mistake again.
- `__slots__` for Tensor was probed and not taken: construction
  287 -> 270 ns in isolation (~6%), against breaking arbitrary
  attribute assignment on Tensor instances — not worth it for
  the remaining machinery cost. Recorded so it is not
  re-probed blindly.
- **Push notes:** all 8 pushes approved and landed first try
  today (no service-restart interruptions, unlike Days
  6/12/14/15/16/18/21/22/23/29/30). Head before Day 31:
  `6ec65044` (Day 30), verified against the sync record.

### Bugs fixed during Day 31
1. Test bug (caught before push): gradcheck lambdas returned
   non-scalar Tensors — `gradcheck` needs a scalar; fixed to
   `(t.narrow(...) * 2).sum()` forms.
2. Comment correction (slice 6): the `_bw2` attribution above;
   the slice-3 commit message repeats Day 30's wording, this
   entry and the code comment carry the correction.

### Day 32 — next tasks (Month 6 — optimise, profile-guided)
1. `__getitem__` row backward via the existing C scatter
   (`narrow_scatter_into`, dim=0 length=1) instead of the
   Python loop — 0.056s own over 804 calls is now backward's
   biggest per-call closure; Python loop stays the fallback.
2. `backward()` walk itself: 0.127s own per epoch — profile
   what the topo walk + dispatch spends it on (list append/pop
   are 0.020s/0.015s); measure before changing anything.
3. `_reduce_grad`: 0.015s own over 26,028 calls — check the
   same-shape fast path for removable attribute work.
4. Re-check tape ratios; no tape speed work unless a use case
   needs it (Day 29 decision stands).
5. Write Day 32 entry in this file. Keep each slice to its own
   small commit.

## Day 32 — 2026-12-17 — v0.1.0-day32 (Month 6 — backward loops)

### Built
- `__getitem__` row backward via the existing C scatter
  (`darklearn/tensor.py`): a row scatter is exactly
  `narrow(dim=0, start=r, length=1)`'s backward, so `_bw2`
  reuses `narrow_scatter_into_c` instead of the Python loop
  over cols (384 wide at the CrossEntropy site: 0.058s own
  over 804 calls/epoch this morning, backward's biggest
  per-call closure). Bit-identical float32 copies; Python
  loop stays the fallback; the 1-d element backward keeps
  its single Python assignment.
- `Tensor.backward` topo walk without marker tuples: the
  stack holds bare nodes, a node is pushed a second time as
  its own post-order marker and `expanded`-set membership
  tells the marker pop from a first pop (unambiguous — a
  duplicate popped before its marker would need a cycle;
  the marker pop discards from `expanded` so later
  duplicates fall through to `visited`). Sets hold Tensors
  (identity hash, no `id()` calls), 1–2 parents push
  directly (no `reversed()` iterator), locals bound for
  append/pop. Dispatch skips the shared `_noop_backward`
  by identity — a replaced `_backward` still runs (the
  Day 28 topo probe caught a `_prev`-based skip during
  development; identity is the correct check).
- `_reduce_grad` same-shape identity inlined/dropped:
  add/sub inline the shape check (broadcast cases still
  call `_reduce_grad`, `_shared=True` unchanged); mul's C
  grads are fresh and already target-shape, so the identity
  call and the `_shared=True` marking both go — a second
  accumulation no longer pays a copy-on-write copy for a
  grad nobody else references.
- `examples/bench_backward.py`: getitem row section
  (C scatter vs Python loop, same toggle) + backward walk
  section (old tuple walk vs new, topo asserted identical
  before timing).
- `tests/test_day32.py`: 16 new tests. `__version__` bumped
  to `0.1.0-day32`. README Performance: Day 32 entry.

### Measured results (2026-12-17, Python 3.12.3, gcc 13.3, local VM)
- **getitem row fwd+bw** (`bench_backward.py`, same-process
  A/B): (8,16) 0.015 vs 0.016 ms (**1.09x**), (8,64)
  0.019 vs 0.025 (**1.33x**), (8,384) 0.044 vs 0.090
  (**2.04x**). In the backward profile the 804-call
  getitem `_bw2` is gone from the top list (was 0.058s own
  this morning).
- **Backward walk**: 118.1 -> **91.4 us** on a 243-node
  graph in-bench (**1.29x**; prototype 124 -> 96 us).
  `backward()` own time in cProfile 0.165s -> 0.126s
  (profile-inflated absolutes, same script both times).
  Topo order identical to the recursive build on 60 random
  DAGs (tests) and 200 in the prototype.
- **`_reduce_grad` calls/epoch**: **26,028 -> 7,236**,
  same-shape 18,792 -> **0** (`profile_reduce_grad.py`);
  every remaining call is a real row-reduce (6,834) or
  scalar-sum (402).
- **Epoch, tiny-LM**: baseline this morning 0.85s
  (`profile_backward.py`: forward 63.7%, backward 33.3%);
  after: 0.99s / 0.90s (audit, counters on) / **0.79s**
  (`profile_forward.py`: forward 63.9%, backward 32.8%).
  The VM moved more than the changes did — no epoch
  speedup claimed, wins quoted per call (same honesty rule
  as Days 30/31).
- **Audit**: **204** constructions/epoch (unchanged),
  detach 51, `_flatten` 504, graph nodes 33,066.
- **Tape** (Day 32 task 4): transformer **2.24x**, deep
  MLP **1.23x**, final-loss gaps **0.0000** both. Day 29
  decision stands.

### Test results (2026-12-17, Python 3.12.3, local VM)
- `python3 tests/test_day32.py` — **16/16 PASS**:
  `test_getitem_row_grad_exact`,
  `test_getitem_row_c_python_bit_identical`,
  `test_getitem_row_negative_and_accumulation`,
  `test_getitem_row_backward_uses_c_scatter`,
  `test_getitem_row_gradcheck`,
  `test_getitem_element_1d_unchanged`,
  `test_walk_topo_matches_recursive_random_dags`,
  `test_walk_diamond_grads`,
  `test_walk_deep_chain_no_recursion`,
  `test_walk_cat_many_parents`,
  `test_walk_non_requiring_subtree_skipped`,
  `test_add_same_shape_aliasing_copy_on_write`,
  `test_broadcast_add_sub_reduce_still_works`,
  `test_sub_same_shape_grads`,
  `test_mul_c_grad_not_marked_shared`,
  `test_mul_broadcast_grads_unchanged`
- Full suite: **305/305 PASS** (Day 31's 289 + Day 32's 16;
  every `tests/test_*.py` run individually, all rc=0)
- `python3 examples/train_mlp.py` — **loss 0.3624 -> 0.0000**
  (unchanged)
- `python3 examples/tiny_gpt.py` — **loss 11.2851 -> 0.0001**
  (unchanged)
- `python3 examples/generate_text.py` — **greedy reproduces
  the sentence** (unchanged)
- `python3 examples/train_tiny_lm.py` — **train 10.1170 ->
  0.4000 in 12 epochs (best=0.0003), val perplexity 1.00,
  checkpoint extra val_perplexity 1.000250047857813** —
  bit-identical to Days 25–31
- `python3 examples/bench_backward.py` — **getitem
  1.09–2.04x; walk 118.1 -> 91.4 us (1.29x)**
- `python3 examples/profile_reduce_grad.py` — **7,236
  calls, same-shape 0** (was 26,028 / 18,792)
- `python3 examples/profile_forward.py` — **epoch 0.79s,
  forward 63.9%, backward 32.8%**; forward own-time top:
  `_new_raw` 0.088s/39,447, `narrow` 0.060s/6,432,
  `matmul_t` 0.057s/6,030, `__add__` 0.039s/11,607,
  `_new` 0.028s/33,015

### Honest notes
- **The epoch number cannot be quoted today.** Same script,
  same day: 0.85s before, 0.79–0.99s after depending on
  the run. The per-call wins are measured in-process
  (getitem 2.04x at the epoch shape, walk 1.29x,
  18,792 fewer `_reduce_grad` calls) and are worth roughly
  15–25 ms/epoch together — inside this VM's variation.
- **Leaf-skip by `_prev` was wrong, identity is right.**
  The first dispatch skip (`if node._prev`) broke Day 28's
  topo-order test, whose probe replaces leaf `_backward`s
  and expects them to run. Skipping only the shared
  `_noop_backward` by identity keeps that contract; leaves
  built by `__init__` (fresh lambda each) still pay the
  call — there are few of them in the epoch graph.
- **Push notes:** push (1/7) was interrupted by a service
  restart mid-call; head was still Day 31's `b47ecc8e`
  (verified via list_commits), so nothing had landed and
  the retry succeeded as `3cfe514d`. Same pattern as
  Days 6/12/14/15/16/18/21/22/23/29/30. No duplicates.

### Bugs fixed during Day 32
1. Test-caught (before push): dispatch leaf-skip by
   `_prev` broke `test_build_order_matches_recursive`
   (Day 28) — replaced with the `_noop_backward` identity
   check (see Honest notes).
2. Prototype bug (before code): the first tuple-free walk
   appended expanded nodes twice (duplicate pops also hit
   the `expanded` branch) — fixed by discarding from
   `expanded` on the marker pop; pinned by the random-DAG
   topo test.

### Day 33 — next tasks (Month 6 — optimise, profile-guided)
1. `_new` dispatch: 0.028s own over 33,015 calls — callers
   already holding a fresh array could call `_new_raw`
   directly and skip the isinstance branch; count which
   call sites those are before changing anything.
2. `narrow` forward machinery: 0.060s own over 6,432
   calls — the C slice is ~3 us of the ~9 us/call; profile
   the Python around it (validation, closure creation).
3. `gather_rows` backward scatter-add (402 calls/epoch,
   Python double loop; narrow's scatter overwrites, so
   this needs its own C kernel or a proof it is not worth
   one) + `cat` backward (51 calls, 0.021s own).
4. Re-check tape ratios; no tape speed work unless a use
   case needs it (Day 29 decision stands).
5. Write Day 33 entry in this file. Keep each slice to its
   own small commit.
