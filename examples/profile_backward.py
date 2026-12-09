"""Profile the backward phase alone (Day 18, Month 6 — profile first).

Day 17 left backward at 63.2% of the epoch (4.15s of 6.57s) after
the C ``matmul_t`` forward + the ``__init__`` fast path moved the
bottleneck off forward. This script answers "where does backward's
time go now that ``matmul_t._bw`` is C?" — measurement only, it
changes no training code.

Same setup as ``profile_train_step.py`` (story corpus, seq_len 8,
d_model 16, 2 TransformerBlocks, batch 8, 51 batches/epoch).

Two views, both printed:

1. Phase timings in one epoch, timed per batch and accumulated:
   forward+loss, ``loss.backward()``, and clip+step separately
   (the Day 13 script could only report backward+clip+step as one
   number — the full step minus the forward-only pass).
2. ``cProfile`` enabled only around ``loss.backward()`` (enabled /
   disabled per batch, so forward is not in the profile) — top
   functions by cumulative time, plus a filtered view of the
   backward machinery (``_bw`` closures, ``_accum``,
   ``_reduce_grad``) with their call counts.

    python3 examples/profile_backward.py

Takes ~1 minute (one epoch is ~7s on this VM). Nothing here
changes the model or the training code.
"""

import cProfile
import pstats
import sys
import time
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from darklearn import (
    Adam, BPETokenizer, CosineAnnealingLR, CrossEntropyLoss, DataLoader,
    TextDataset, clip_grad_norm_, split_dataset,
)
from darklearn.trainer import Trainer
from train_tiny_lm_long import TinyGPT, lm_batch

HERE = Path(__file__).resolve().parent
SEQ_LEN = 8
STRIDE = 4


def build():
    """Same setup as Day 11: story corpus, BPE vocab 384, 80/20 split."""
    text = (HERE / "darklearn_story.txt").read_text()
    tok = BPETokenizer()
    tok.train(text, vocab_size=384)
    ids = tok.encode(text)
    ds = TextDataset.from_token_ids(ids, seq_len=SEQ_LEN, stride=STRIDE)
    train_ds, val_ds = split_dataset(ds, val_fraction=0.2, seed=0)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, seed=0)
    print(f"corpus: {len(text)} chars -> {len(ids)} tokens, "
          f"vocab {tok.vocab_size}")
    print(f"train windows: {len(train_ds)}  val windows: {len(val_ds)}  "
          f"batches/epoch: {len(train_loader)}")
    return tok, train_loader


def fresh_trainer(tok):
    model = TinyGPT(tok)
    opt = Adam(model.parameters(), lr=0.05)
    sched = CosineAnnealingLR(opt, T_max=10, eta_min=0.005)
    trainer = Trainer(model, CrossEntropyLoss(), opt, scheduler=sched,
                      max_grad_norm=1.0, batch_fn=lm_batch)
    return trainer


def phase_timings(trainer, train_loader):
    """One epoch with per-batch timers on each phase (seconds)."""
    model, loss_fn = trainer.model, trainer.loss_fn
    opt = trainer.optimizer
    model.train()
    opt.zero_grad()
    fwd_s = bwd_s = step_s = 0.0
    n = 0
    for xb, yb in train_loader:
        x, y = lm_batch((xb, yb))
        t0 = time.perf_counter()
        loss = loss_fn(model(x), y)
        fwd_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        loss.backward()
        bwd_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        step_s += time.perf_counter() - t0
        n += 1
    return fwd_s, bwd_s, step_s, n


def profile_backward(trainer, train_loader):
    """cProfile enabled only around loss.backward(), per batch."""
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
    stats.print_stats(18)
    return out.getvalue()


def filtered_backward_machinery(profile_text):
    """Lines of the profile that are the backward machinery itself:
    per-op ``_bw`` closures, ``_accum``, ``_reduce_grad``."""
    keep = ("_bw", "_accum", "_reduce_grad", "backward", "Tensor.sum",
            "Tensor.__", "clip_grad")
    lines = [ln for ln in profile_text.splitlines()
             if any(k in ln for k in keep)]
    return "\n".join(lines)


def mul_sites(trainer, train_loader):
    """Count ``__mul__`` calls in one epoch, by shape case.

    Day 24: the same-shape ``__mul__._bw`` is the backward phase's
    top sink (0.229s cumulative over 2,010 calls in the Day 24
    baseline), and the same-shape C kernel (``mul_grads``, Day 19)
    already covers part of it — this answers which sites dominate
    and whether the C path covers them. The counting wrapper only
    records shapes; the training code itself is untouched.
    """
    from collections import Counter

    from darklearn import Tensor

    counts = Counter()
    orig_mul = Tensor.__mul__

    def counting_mul(self, other):
        if isinstance(other, Tensor):
            if self.shape == other.shape:
                counts["same-shape"] += 1
            elif (len(self.shape) == 2 and len(other.shape) == 1
                    and self.shape[1] == other.shape[0]):
                counts["broadcast (m,n)*(n,)"] += 1
            elif (len(other.shape) == 2 and len(self.shape) == 1
                    and other.shape[1] == self.shape[0]):
                counts["broadcast (n,)*(m,n)"] += 1
            else:
                counts[f"other {self.shape}*{other.shape}"] += 1
        else:
            counts["scalar"] += 1
        return orig_mul(self, other)

    model, loss_fn = trainer.model, trainer.loss_fn
    model.train()
    trainer.optimizer.zero_grad()
    Tensor.__mul__ = counting_mul
    try:
        for xb, yb in train_loader:
            x, y = lm_batch((xb, yb))
            loss = loss_fn(model(x), y)
            loss.backward()
            trainer.optimizer.zero_grad()
    finally:
        Tensor.__mul__ = orig_mul
    return counts


def main():
    tok, train_loader = build()
    trainer = fresh_trainer(tok)

    print("\\n== mul sites, one epoch (which __mul__ calls, by case) ==")
    for case, n in mul_sites(fresh_trainer(tok), train_loader).most_common():
        print(f"  {case:>24}: {n}")

    print("\n== phase breakdown, one epoch, per-batch timers ==")
    fwd_s, bwd_s, step_s, n = phase_timings(trainer, train_loader)
    total = fwd_s + bwd_s + step_s
    print(f"  batches: {n}")
    print(f"  forward + loss:       {fwd_s:8.2f}s  ({100 * fwd_s / total:5.1f}%)")
    print(f"  loss.backward():      {bwd_s:8.2f}s  ({100 * bwd_s / total:5.1f}%)")
    print(f"  clip + step + zero:   {step_s:8.2f}s  ({100 * step_s / total:5.1f}%)")
    print(f"  full epoch:           {total:8.2f}s")

    print("\n== cProfile: loss.backward() only, top 18 by cumulative time ==")
    text = profile_backward(fresh_trainer(tok), train_loader)
    print(text)
    print("== same profile, backward machinery only "
          "(_bw / _accum / _reduce_grad) ==")
    print(filtered_backward_machinery(text))
    print("OK — backward profile complete. No code was changed by "
          "this script.")


if __name__ == "__main__":
    main()
