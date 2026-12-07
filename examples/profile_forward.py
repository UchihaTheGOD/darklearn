"""Profile the forward phase alone (Day 22, Month 6 — profile first).

Day 21 left backward at 28.6% of the epoch (1.05s of 3.66s) after
the C row-reduction + ``_from_raw`` moved the bottleneck off
backward — forward is now the majority (1.97s, 53.7%). This script
answers "where does forward's time go now that backward is 28.6%?"
— measurement only, it changes no training code.

Same setup as ``profile_backward.py`` (story corpus, seq_len 8,
d_model 16, 2 TransformerBlocks, batch 8, 51 batches/epoch).

Two views, both printed:

1. Phase timings in one epoch, timed per batch and accumulated:
   forward+loss, ``loss.backward()``, and clip+step separately
   (the split that says whether forward is still the majority).
2. ``cProfile`` enabled only around the forward+loss (enabled /
   disabled per batch, so backward is not in the profile) — top
   functions by cumulative time, plus a filtered view of the
   forward machinery (the op forwards, ``Tensor.__init__``,
   ``_flatten``, the loss) with their call counts.

    python3 examples/profile_forward.py

Takes ~1 minute (one epoch is ~4s on this VM). Nothing here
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


def profile_forward(trainer, train_loader):
    """cProfile enabled only around the forward+loss, per batch."""
    model, loss_fn = trainer.model, trainer.loss_fn
    model.train()
    trainer.optimizer.zero_grad()
    pr = cProfile.Profile()
    for xb, yb in train_loader:
        x, y = lm_batch((xb, yb))
        pr.enable()
        loss = loss_fn(model(x), y)
        pr.disable()
        loss.backward()
        trainer.optimizer.zero_grad()
    out = StringIO()
    stats = pstats.Stats(pr, stream=out).sort_stats("cumulative")
    stats.print_stats(18)
    return out.getvalue()


def filtered_forward_machinery(profile_text):
    """Lines of the profile that are the forward machinery itself:
    the op forwards, the loss, ``Tensor.__init__`` / ``_flatten``."""
    keep = ("forward", "matmul_t", "__matmul__", "layer_norm", "softmax",
            "gather", "narrow", "tanh", "gelu", "Embedding", "Linear",
            "CrossEntropyLoss", "Tensor.__init__", "_flatten",
            "Tensor.sum", "Tensor.__")
    lines = [ln for ln in profile_text.splitlines()
             if any(k in ln for k in keep)]
    return "\n".join(lines)


def main():
    tok, train_loader = build()
    trainer = fresh_trainer(tok)

    print("\n== phase breakdown, one epoch, per-batch timers ==")
    fwd_s, bwd_s, step_s, n = phase_timings(trainer, train_loader)
    total = fwd_s + bwd_s + step_s
    print(f"  batches: {n}")
    print(f"  forward + loss:       {fwd_s:8.2f}s  ({100 * fwd_s / total:5.1f}%)")
    print(f"  loss.backward():      {bwd_s:8.2f}s  ({100 * bwd_s / total:5.1f}%)")
    print(f"  clip + step + zero:   {step_s:8.2f}s  ({100 * step_s / total:5.1f}%)")
    print(f"  full epoch:           {total:8.2f}s")

    print("\n== cProfile: forward+loss only, top 18 by cumulative time ==")
    text = profile_forward(fresh_trainer(tok), train_loader)
    print(text)
    print("== same profile, forward machinery only "
          "(op forwards / loss / __init__ / _flatten) ==")
    print(filtered_forward_machinery(text))
    print("OK — forward profile complete. No code was changed by "
          "this script.")


if __name__ == "__main__":
    main()
